"""
project_archive.py — Portable Project Save, Load & Inspection Engine (With and Without Results)
for Adriti Maritime Studio v0.27.0.

Supports two project formats seamlessly:
1. ``.amsproj`` (Self-contained ZIP bundle — portable maritime engineering archive):
   - Always bundles ``manifest.json``, ``project_config.yaml`` (including Studio 3 ``blade_studio`` inputs),
     self-contained Hull CAD / mesh assets under ``assets/``, and parametric ``study.json`` definitions.
   - When ``include_results=True``, also bundles Tow-Tank CFD results (``hydro/``, ``checks/``, ``mesh/``,
     ``solver/``, ``post/``, ``sweep/``, ``refine/``, ``report/``), 3D Propulsor certification results & CAD
     deliverables (``blade_design/``), and Parametric Study outputs (``studies/``).
   - When ``include_results=False`` (Setup Only), omits all simulation/synthesis outputs for lightweight sharing.
2. ``.yaml`` / ``.yml`` (Lightweight YAML project configuration):
   - Embeds Studio 3 ``blade_studio`` inputs alongside full Studio 1/2/4 configuration.
   - Supports both ``include_results=True`` (restores CFD + ``BladeDesignResult`` from ``work_dir``) and
     ``include_results=False`` (loads setup into a clean run directory without touching old run files on disk).
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import stat
import tempfile
from pathlib import PureWindowsPath
from uuid import uuid4

from hullres.progress import atomic_write_text
from hullres.runqueue import safe_name
import shutil
import time
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import yaml

from hullres import studies as st_mod
from hullres.blade.spec import BladeDesignResult

from . import __version__

if TYPE_CHECKING:
    from .session import StudioSession

ARCHIVE_EXTS = {".amsproj", ".zip"}
HEAVY_FLUENT_SUFFIXES = {".h5", ".cas", ".dat", ".msh"}

RESULT_SUBDIRS = (
    "hydro",
    "checks",
    "mesh",
    "solver",
    "post",
    "sweep",
    "refine",
    "report",
    "blade_design",
    "blade_client_baseline",
    "mrf_selfprop",
    "exported_reports",
    "project_reports",
    "fossen_python",
)


def _is_archive_path(p: Path) -> bool:
    return p.suffix.lower() in ARCHIVE_EXTS


def _is_heavy_fluent_binary(fp: Path, *, allow_mesh_h5: bool = False) -> bool:
    low = fp.name.lower()
    if any(p.lower() == "rollback" or p.lower().endswith("_workflow_files") for p in fp.parts):
        return True
    if low.endswith(".msh.h5"):
        return not allow_mesh_h5
    if low.endswith((".cas.h5", ".dat.h5", ".flprj", ".ip", ".pmdb")):
        return True
    return fp.suffix.lower() in HEAVY_FLUENT_SUFFIXES and fp.stat().st_size > 2 * 1024 * 1024


def _clean_synthesized_prop_ref(cfg: Dict[str, Any]) -> None:
    """Strip runtime-injected open-water tables/files when saving or loading WITHOUT results,
    while preserving ``source: synthesized_blade`` so Phase 1 synthesizes a fresh blade."""
    prop = cfg.get("propeller")
    if isinstance(prop, dict):
        ow = prop.get("open_water")
        if isinstance(ow, dict) and str(ow.get("source") or "") in ("synthesized_blade", "synthesized", "designed_blade"):
            for k in ("table", "file", "csv_file", "radial_loading", "synthesized_summary"):
                if k == "table" and ow.get("measured"):
                    continue  # Client measurements are inputs, including in setup-only projects.
                ow.pop(k, None)
        prop.pop("synthesized_D_model_m", None)
        if prop.get("radial_load_csv"):
            prop.pop("radial_load_csv", None)


@contextlib.contextmanager
def _atomic_bundle(out_path: Path):
    """Publish only a fully closed archive on the same volume as the target."""
    with tempfile.TemporaryDirectory(prefix=".studio-save-", dir=out_path.parent) as temp:
        pending = Path(temp) / "bundle.zip"
        with zipfile.ZipFile(pending, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            yield archive
        pending.replace(out_path)


def _archive_members(zf: zipfile.ZipFile) -> list[str]:
    """Reject ambiguous or escaping names before writing any files."""
    names = []
    seen = set()
    for entry in zf.infolist():
        name = entry.filename.rstrip("/")
        parts = name.split("/")
        windows = PureWindowsPath(name)
        if (windows.anchor or "\\" in name or stat.S_ISLNK(entry.external_attr >> 16)
                or any(part in ("", ".", "..") or ":" in part or part.endswith((" ", "."))
                       or PureWindowsPath(part).is_reserved() for part in parts)):
            raise ValueError(f"Invalid project archive path: {name}")
        if name.casefold() in seen:
            raise ValueError(f"Duplicate project archive path: {name}")
        if name in ("manifest.json", "project_config.yaml") and entry.file_size > 32 * 1024 ** 2:
            raise ValueError("Project manifest or configuration is too large.")
        seen.add(name.casefold())
        names.append(entry.filename)
    return names


def _setup_workspace(session: "StudioSession") -> None:
    root = session.prj.base_dir / "runs"
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=safe_name(session.prj.project_name) + "_",
                                suffix="_clean_setup", dir=root))
    session.prj.cfg["work_dir"] = path.relative_to(session.prj.base_dir).as_posix()
    session.prj.cfg.setdefault("database", {})["path"] = session.prj.cfg["work_dir"] + "/index.sqlite"
    session._live_telemetry = session._empty_live_telemetry()
    session._disk_telem_cache = (None, {})
    session.last_progress = {}
    session.last_job = None


def _check_bundle_config(cfg: dict, folder: Path) -> None:
    if not isinstance(cfg, dict) or not isinstance(cfg.get("hull"), dict):
        raise ValueError("Invalid project configuration.")
    if cfg.get("work_dir", "work_dir") != "work_dir":
        raise ValueError("The archive must use its own work directory.")
    cfg["work_dir"] = "work_dir"
    cfg.setdefault("database", {})["path"] = "work_dir/index.sqlite"
    ow = (cfg.get("propeller") or {}).get("open_water") or {}
    for section, key in ((cfg["hull"], "file"), (cfg["hull"], "mesh_file"),
                         (ow, "file"), (ow, "csv_file")):
        if section.get(key):
            asset = (folder / str(section[key])).resolve()
            if not asset.is_relative_to(folder / "assets") or not asset.is_file():
                raise ValueError(f"Invalid or missing project asset: {section[key]}")
    cfg["hull"].setdefault("file", None)
    cfg["hull"].setdefault("mesh_file", None)


def _extract_blade_studio_meta(session: "StudioSession") -> Dict[str, Any]:
    return {
        "inputs": copy.deepcopy(dict(session.blade_inputs)),
        "provenance_anchor": copy.deepcopy(session._provenance_anchor),
        "design_scale": float(session._design_scale or 1.0),
        "model_disk_cfd": list(session._model_disk_cfd) if session._model_disk_cfd is not None else None,
        "pinned_client_blade": copy.deepcopy(session.pinned_client_blade)
        if getattr(session, "pinned_client_blade", None) is not None
        else None,
    }


def _apply_blade_studio_meta(session: "StudioSession", cfg: Dict[str, Any]) -> bool:
    bs = cfg.get("blade_studio")
    if not isinstance(bs, dict):
        session.pinned_client_blade = None
        session.pinned_client_blade_result = None
        return False
    inp = bs.get("inputs")
    if isinstance(inp, dict) and inp:
        merged = session._default_blade_inputs()
        merged.update(inp)
        session.blade_inputs = merged
    if bs.get("design_scale") is not None:
        with contextlib.suppress(Exception):
            session._design_scale = max(float(bs["design_scale"]), 1.0)
    if isinstance(bs.get("model_disk_cfd"), (list, tuple)) and len(bs["model_disk_cfd"]) == 3:
        with contextlib.suppress(Exception):
            session._model_disk_cfd = [float(x) for x in bs["model_disk_cfd"]]
    if isinstance(bs.get("pinned_client_blade"), dict) and bs["pinned_client_blade"]:
        session.pinned_client_blade = copy.deepcopy(bs["pinned_client_blade"])
    else:
        session.pinned_client_blade = None
        session.pinned_client_blade_result = None
    return True


def _try_load_blade_result_from_dir(blade_dir: Path) -> Optional[BladeDesignResult]:
    res_json = blade_dir / "propeller_design_result.json"
    if not res_json.is_file():
        return None
    try:
        raw = json.loads(res_json.read_text(encoding="utf-8"))
        return BladeDesignResult.from_dict(raw, base_dir=blade_dir)
    except Exception:
        return None


def inspect_project_file(path: str | Path, root: Path) -> Dict[str, Any]:
    """Inspect a saved ``.amsproj`` archive or ``.yaml`` project file without mutating session state."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Project file not found: {p}")

    if _is_archive_path(p):
        with zipfile.ZipFile(p, "r") as zf:
            names = set(_archive_members(zf))
            if "manifest.json" in names:
                man = json.loads(zf.read("manifest.json").decode("utf-8"))
            elif "project_config.yaml" in names:
                cfg = yaml.safe_load(zf.read("project_config.yaml").decode("utf-8")) or {}
                man = {"project_name": cfg.get("project_name", p.stem), "include_results": any(n.startswith("work_dir/post/") or n.startswith("work_dir/blade_design/") for n in names)}
            else:
                raise ValueError(f"{p.name} is not a valid Adriti Studio (.amsproj) archive")

            has_cfd = bool(man.get("has_cfd_results")) or ("work_dir/post/resistance_results.json" in names) or ("work_dir/sweep/sweep_results.json" in names)
            has_blade = bool(man.get("has_blade_results")) or ("work_dir/blade_design/propeller_design_result.json" in names)
            has_studies = bool(man.get("has_studies")) or any(n.startswith("studies/") and n.endswith("study.json") for n in names)
            return {
                "path": str(p),
                "filename": p.name,
                "format": "amsproj",
                "file_size_bytes": p.stat().st_size,
                "project_name": str(man.get("project_name") or p.stem),
                "studio_version": str(man.get("studio_version") or __version__),
                "saved_at": man.get("saved_at"),
                "include_results_saved": bool(man.get("include_results", has_cfd or has_blade)),
                "has_hull_cad": bool(man.get("has_hull_cad", any(n.startswith("assets/hull/") for n in names))),
                "hull_name": man.get("hull_name"),
                "has_cfd_results": has_cfd,
                "has_blade_results": has_blade,
                "has_studies": has_studies,
                "has_any_results": bool(has_cfd or has_blade),
                "summary": man.get("summary") or {},
            }

    # Plain YAML project file inspection
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "hull" not in cfg:
        raise ValueError(f"{p.name} is not a valid hull/propulsion project YAML file")
    wd_raw = Path(str(cfg.get("work_dir") or "runs/wigley_demo"))
    if wd_raw.is_absolute():
        wd = wd_raw
    elif (p.parent / wd_raw).exists():
        wd = p.parent / wd_raw
    elif p.parent.name.lower() == "demos" and (p.parent.parent / wd_raw).exists():
        wd = p.parent.parent / wd_raw
    else:
        wd = root / wd_raw
    wd = wd.resolve()

    has_cfd = (wd / "post" / "resistance_results.json").is_file() or (wd / "sweep" / "sweep_results.json").is_file() or (wd / "refine" / "refinement_results.json").is_file()
    has_blade = (wd / "blade_design" / "propeller_design_result.json").is_file()
    st_root = st_mod.study_root(wd)
    has_studies = bool(st_mod.list_studies(st_root)) if st_root.is_dir() else False
    hull_f = (cfg.get("hull") or {}).get("file")

    summary: Dict[str, Any] = {}
    if (wd / "post" / "resistance_results.json").is_file():
        with contextlib.suppress(Exception):
            r_d = json.loads((wd / "post" / "resistance_results.json").read_text(encoding="utf-8"))
            summary["rt_N"] = (r_d.get("full_ship") or {}).get("R_total") or r_d.get("R_T_N")
            summary["speed_ms"] = (r_d.get("speed") or {}).get("V")
    if has_blade:
        with contextlib.suppress(Exception):
            b_d = json.loads((wd / "blade_design" / "propeller_design_result.json").read_text(encoding="utf-8"))
            g_s = (b_d.get("geometry_running") or {}).get("summary") or b_d.get("geometry_running") or {}
            summary["blade_Z"] = g_s.get("Z")
            summary["blade_D_m"] = g_s.get("D_m")
            pw = (b_d.get("bem3d_steady") or {}).get("P_D_W") or (b_d.get("lifting_line") or {}).get("P_D_W")
            if pw is not None:
                pw_f = float(pw)
                if math.isfinite(pw_f):
                    summary["blade_pd_kW"] = round(pw_f / 1000.0, 2)

    return {
        "path": str(p),
        "filename": p.name,
        "format": "yaml",
        "file_size_bytes": p.stat().st_size,
        "project_name": str(cfg.get("project_name") or p.stem),
        "studio_version": __version__,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)),
        "include_results_saved": bool(has_cfd or has_blade),
        "has_hull_cad": bool(hull_f),
        "hull_name": Path(str(hull_f)).name if hull_f else None,
        "has_cfd_results": has_cfd,
        "has_blade_results": has_blade,
        "has_studies": has_studies,
        "has_any_results": bool(has_cfd or has_blade),
        "summary": summary,
    }


def save_project_bundle(
    session: "StudioSession",
    path: Optional[str | Path] = None,
    *,
    include_results: bool = True,
    include_raw_fluent_h5: bool = False,
    include_mesh_h5: bool = False,
) -> Dict[str, Any]:
    """Save the active Studio project as either a self-contained ``.amsproj`` archive or ``.yaml`` file,
    with or without CFD / Propulsor / Study results.
    """
    with session._lock:
        target_raw = path
        if not target_raw:
            if getattr(session, "project_archive_path", None) is not None:
                target_raw = session.project_archive_path
            elif session.prj.config_path is not None:
                target_raw = session.prj.config_path
            else:
                raise ValueError("No project file set; choose a destination path (.amsproj or .yaml).")

        out_path = Path(str(target_raw)).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        session.require_idle()
        wd_cur = session.work_dir()
        if include_results:
            from .session import _json_safe

            for sub, result in (("blade_design", session.blade_result),
                                ("blade_client_baseline", session.pinned_client_blade_result)):
                if result is not None:
                    atomic_write_text(wd_cur / sub / "propeller_design_result.json",
                                      json.dumps(_json_safe(result.as_dict()), indent=2, allow_nan=False))

        # Case A: Portable .amsproj (ZIP) Bundle
        if _is_archive_path(out_path):
            cfg = session.prj.to_cfg()
            cfg["project_name"] = str(cfg.get("project_name") or out_path.stem)
            cfg["blade_studio"] = _extract_blade_studio_meta(session)
            if not include_results:
                cfg["blade_studio"].pop("provenance_anchor", None)
                _clean_synthesized_prop_ref(cfg)

            hull_src: Optional[Path] = None
            if session.prj.hull is not None and getattr(session.prj.hull, "path", None):
                hp = Path(str(session.prj.hull.path))
                if hp.is_file():
                    hull_src = hp
            elif (cfg.get("hull") or {}).get("file"):
                hp_c = Path(str(cfg["hull"]["file"]))
                if not hp_c.is_absolute():
                    hp_c = (session.prj.base_dir / hp_c) if (session.prj.base_dir / hp_c).is_file() else (session.root / hp_c)
                if hp_c.is_file():
                    hull_src = hp_c.resolve()

            mesh_src: Optional[Path] = None
            if (cfg.get("hull") or {}).get("mesh_file"):
                mp_c = Path(str(cfg["hull"]["mesh_file"]))
                if not mp_c.is_absolute():
                    mp_c = (session.prj.base_dir / mp_c) if (session.prj.base_dir / mp_c).is_file() else (session.root / mp_c)
                if mp_c.is_file():
                    mesh_src = mp_c.resolve()

            ow_csv_src: Optional[Path] = None
            ow_cfg = ((cfg.get("propeller") or {}).get("open_water") or {})
            if ow_cfg.get("csv_file") or ow_cfg.get("file"):
                cp_c = Path(str(ow_cfg.get("csv_file") or ow_cfg.get("file")))
                if not cp_c.is_absolute():
                    cp_c = (session.prj.base_dir / cp_c) if (session.prj.base_dir / cp_c).is_file() else (session.root / cp_c)
                if cp_c.is_file() and (include_results or ow_cfg.get("source") != "synthesized_blade"):
                    ow_csv_src = cp_c.resolve()

            cfg.setdefault("hull", {})["file"] = f"assets/hull/{hull_src.name}" if hull_src else None
            cfg["hull"]["mesh_file"] = f"assets/mesh/{mesh_src.name}" if mesh_src else None
            for key in ("file", "csv_file"):
                if ow_cfg.get(key):
                    ow_cfg[key] = f"assets/propeller/{ow_csv_src.name}" if ow_csv_src else None
            cfg["work_dir"] = "work_dir"
            cfg.setdefault("database", {})["path"] = "work_dir/index.sqlite"

            has_cfd_bundled = False
            has_blade_bundled = False
            has_studies_bundled = False

            summary_info: Dict[str, Any] = {
                "lwl_m": round(float(session.prj.L), 4) if session.prj.full is not None else None,
                "draft_m": round(float(session.prj.draft), 4) if session.prj.full is not None else None,
                "speed_ms": round(float(session.prj.speed_ms), 4),
            }

            files_written = 0
            with _atomic_bundle(out_path) as zf:
                if hull_src is not None:
                    zf.write(hull_src, f"assets/hull/{hull_src.name}")
                    files_written += 1
                if mesh_src is not None:
                    zf.write(mesh_src, f"assets/mesh/{mesh_src.name}")
                    files_written += 1
                if ow_csv_src is not None:
                    zf.write(ow_csv_src, f"assets/propeller/{ow_csv_src.name}")
                    files_written += 1

                # Bundle study definitions (always) and study results (only when include_results=True)
                st_root = st_mod.study_root(wd_cur)
                if st_root.is_dir():
                    for sdir in st_mod.list_studies(st_root):
                        sjson = sdir / "study.json"
                        if not sjson.is_file():
                            continue
                        has_studies_bundled = True
                        if include_results:
                            for dirpath, dirnames, filenames in os.walk(sdir):
                                dirnames[:] = [d for d in dirnames if d not in ("__pycache__",)]
                                for fn in sorted(filenames):
                                    fp = Path(dirpath) / fn
                                    if not include_raw_fluent_h5 and _is_heavy_fluent_binary(fp, allow_mesh_h5=include_mesh_h5):
                                        continue
                                    rel = fp.relative_to(st_root).as_posix()
                                    if not fp.resolve().is_relative_to(st_root.resolve()):
                                        continue
                                    zf.write(fp, f"studies/{rel}")
                                    files_written += 1
                        else:
                            zf.write(sjson, f"studies/{sdir.name}/study.json")
                            files_written += 1

                # Bundle Tow-Tank CFD & 3D Propulsor results ONLY when include_results=True
                if include_results and wd_cur.is_dir():
                    for sub in RESULT_SUBDIRS:
                        sub_dir = wd_cur / sub
                        if not sub_dir.is_dir():
                            continue
                        for dirpath, dirnames, filenames in os.walk(sub_dir):
                            dirnames[:] = [
                                d for d in dirnames
                                if d not in ("__pycache__", "rollback") and not d.lower().endswith("_workflow_files")
                            ]
                            for fn in sorted(filenames):
                                fp = Path(dirpath) / fn
                                if not fp.resolve().is_relative_to(wd_cur.resolve()):
                                    continue
                                if not include_raw_fluent_h5 and _is_heavy_fluent_binary(fp, allow_mesh_h5=include_mesh_h5):
                                    continue
                                rel_w = fp.relative_to(wd_cur).as_posix()
                                zf.write(fp, f"work_dir/{rel_w}")
                                files_written += 1
                                if rel_w in ("post/resistance_results.json", "sweep/sweep_results.json", "refine/refinement_results.json"):
                                    has_cfd_bundled = True
                                if rel_w == "blade_design/propeller_design_result.json":
                                    has_blade_bundled = True

                    if has_cfd_bundled and (wd_cur / "post" / "resistance_results.json").is_file():
                        with contextlib.suppress(Exception):
                            rd = json.loads((wd_cur / "post" / "resistance_results.json").read_text(encoding="utf-8"))
                            summary_info["rt_N"] = (rd.get("full_ship") or {}).get("R_total") or rd.get("R_T_N")
                    if has_blade_bundled and session.blade_result is not None:
                        g_run = session.blade_result.geometry_running
                        summary_info["blade_Z"] = int(g_run.Z)
                        summary_info["blade_D_m"] = round(float(g_run.D_m), 3)
                        bem_d = session.blade_result.bem3d_steady or {}
                        ll_d = session.blade_result.lifting_line or {}
                        pw = bem_d.get("P_D_W") or ll_d.get("P_D_W")
                        if pw is not None:
                            summary_info["blade_pd_kW"] = round(float(pw) / 1000.0, 2)

                zf.writestr("project_config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
                from .session import _json_safe

                manifest = _json_safe({
                    "format": "adriti_maritime_project",
                    "format_version": "1.0",
                    "studio_version": __version__,
                    "project_name": cfg["project_name"],
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "include_results": bool(include_results),
                    "include_raw_fluent_h5": bool(include_raw_fluent_h5),
                    "has_hull_cad": hull_src is not None,
                    "hull_name": hull_src.name if hull_src is not None else None,
                    "has_cfd_results": has_cfd_bundled,
                    "has_blade_results": has_blade_bundled,
                    "has_studies": has_studies_bundled,
                    "files_count": files_written + 2,
                    "summary": summary_info,
                })
                zf.writestr("manifest.json", json.dumps(manifest, indent=2, allow_nan=False))


            session.project_archive_path = out_path
            session.prj.dirty = False
            session.prj.add_recent(out_path)
            mode_lbl = "with results" if include_results else "setup only (without results)"
            session._append_log_unlocked(
                f"[project] Saved portable archive {out_path.name} ({mode_lbl}, {out_path.stat().st_size / 1024.0:,.1f} KB)"
            )
            return {
                "saved_path": str(out_path),
                "format": "amsproj",
                "include_results": bool(include_results),
                "file_size_bytes": out_path.stat().st_size,
                "manifest": manifest,
                "state": session.snapshot(),
            }

        # Case B: Plain YAML Project File (.yaml / .yml)
        cfg = session.prj.to_cfg()
        cfg["blade_studio"] = _extract_blade_studio_meta(session)
        if not include_results:
            _clean_synthesized_prop_ref(cfg)
            cfg["blade_studio"].pop("provenance_anchor", None)
            cfg["work_dir"] = f"runs/{safe_name(out_path.stem)}_{uuid4().hex[:10]}_setup"
            cfg.setdefault("database", {})["path"] = cfg["work_dir"] + "/index.sqlite"
        else:
            # YAML refers to the original result set even when saved into a different folder.
            cfg["work_dir"] = str(wd_cur)
            cfg.setdefault("database", {})["path"] = str(session.db_path())
        for key in ("file", "mesh_file"):
            if (cfg.get("hull") or {}).get(key):
                cfg["hull"][key] = str(session._reroot_portable_path(cfg["hull"][key]))
        saved_yaml = atomic_write_text(out_path, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        session.prj.cfg["work_dir"] = str(wd_cur)
        session.prj.cfg.setdefault("database", {})["path"] = str(session.db_path())
        session.prj.cfg["hull"].update({key: cfg["hull"].get(key) for key in ("file", "mesh_file")})
        session.prj.config_path = out_path
        session.prj.dirty = False
        session.prj.add_recent(out_path)
        session.project_archive_path = None
        mode_lbl = "with results link" if include_results else "setup only (clean work_dir)"
        session._append_log_unlocked(f"[project] Saved YAML configuration {saved_yaml.name} ({mode_lbl})")
        return {
            "saved_path": str(saved_yaml),
            "format": "yaml",
            "include_results": bool(include_results),
            "file_size_bytes": saved_yaml.stat().st_size,
            "state": session.snapshot(),
        }


def load_project_bundle(
    session: "StudioSession",
    path: str | Path,
    *,
    include_results: bool = True,
    extract_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load a saved ``.amsproj`` archive or ``.yaml`` project file into ``session``,
    either WITH all saved CFD/Propulsor/Study results or WITHOUT results (Setup Only).
    """
    src_path = Path(str(path)).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Project file not found: {src_path}")

    with session.project_transition():
        if _is_archive_path(src_path):
            suffix_dir = "workspace" if include_results else "setup_only"
            parent = Path(extract_dir).resolve() if extract_dir else src_path.parent
            parent.mkdir(parents=True, exist_ok=True)

            man: Dict[str, Any] = {}
            with zipfile.ZipFile(src_path, "r") as zf:
                names = _archive_members(zf)
                if "project_config.yaml" not in names:
                    raise ValueError(f"{src_path.name} is missing project_config.yaml")
                if "manifest.json" in names:
                    man = json.loads(zf.read("manifest.json").decode("utf-8"))

                ws_dir = Path(tempfile.mkdtemp(prefix=safe_name(src_path.stem) + "_",
                                               suffix="_" + suffix_dir, dir=parent)).resolve()
                for member in names:
                    if member.endswith("/"):
                        continue
                    if not include_results:
                        # Skip all CFD & Propulsor result payloads and study design run outputs!
                        if member.startswith("work_dir/"):
                            continue
                        if member.startswith("studies/") and not member.endswith("/study.json"):
                            continue
                    target_rel = ("work_dir_studies/" + member[len("studies/"):]) if member.startswith("studies/") else member
                    dest = (ws_dir / target_rel).resolve()
                    if not dest.is_relative_to(ws_dir):
                        raise ValueError(f"Project entry escapes workspace: {member}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as f_in, open(dest, "xb") as f_out:
                        shutil.copyfileobj(f_in, f_out)

            cfg_file = ws_dir / "project_config.yaml"
            cfg_loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            _check_bundle_config(cfg_loaded, ws_dir)
            if not include_results:
                _clean_synthesized_prop_ref(cfg_loaded)
            atomic_write_text(cfg_file, yaml.safe_dump(cfg_loaded, sort_keys=False, allow_unicode=True))
            (ws_dir / "work_dir").mkdir(parents=True, exist_ok=True)

            # Preserve user recent_projects list so internal extracted _workspace/project_config.yaml never pollutes recents
            prev_recents = list(session.prj.recent() or [])
            session.prj.open(cfg_file, load_hull=False)
            _load_hull_fast_with_mesh_companion(session, base_dir=ws_dir)
            session.prj.settings.setValue("recent_projects", prev_recents[:12])
            session.project_archive_path = src_path
            session.prj.add_recent(src_path)
            session.prj.dirty = False

            has_saved_bs = _apply_blade_studio_meta(session, session.prj.cfg)
            session.preview_pareto_geom = None
            session.blade_rans_report = None
            session.rans_live_samples.clear()
            session._hull_check_summary = None
            session._cfd_res_cache = (None, {})
            session._disk_telem_cache = (None, {})
            session._live_telemetry = session._empty_live_telemetry()
            session._blade_ser_cache = (None, {})
            session.active_study_dir = None
            session._studies_dirty = True

            if include_results:
                bd_path = session.work_dir() / "blade_design"
                b_res = _try_load_blade_result_from_dir(bd_path)
                session.blade_result = b_res
                cb_res = _try_load_blade_result_from_dir(session.work_dir() / "blade_client_baseline")
                session.pinned_client_blade_result = cb_res
                if b_res is not None:
                    session.active_candidate_id = "CERTIFIED_WINNER" if bool(b_res.converged) else "DESIGN_SELECTED"
                    if getattr(b_res, "cfd_openwater", None):
                        session.blade_rans_report = dict(b_res.cfd_openwater)
                    elif (bd_path / "rans_signoff_report.json").is_file():
                        with contextlib.suppress(Exception):
                            session.blade_rans_report = json.loads((bd_path / "rans_signoff_report.json").read_text(encoding="utf-8"))
                elif not has_saved_bs:
                    session.populate_blade_from_run_or_hull()
                sp_disk_a = session.work_dir() / "post" / "spiral_summary.json"
                pw_disk_a = session.work_dir() / "post" / "powering.json"
                if sp_disk_a.is_file():
                    with contextlib.suppress(Exception):
                        session._spiral_state = json.loads(sp_disk_a.read_text(encoding="utf-8"))
                else:
                    session._spiral_state = {"available": False, "status": "idle", "steps": []}
                _restore_saved_anchors(session, b_res, sp_disk_a.is_file() or pw_disk_a.is_file())
                if not man.get("include_results", True):
                    session._append_log_unlocked(
                        f"[project] Opened setup-only archive {src_path.name} (no simulation results were stored in this archive)."
                    )
                else:
                    session._append_log_unlocked(
                        f"[project] Opened archive {src_path.name} WITH results "
                        f"(CFD={bool((session.work_dir() / 'post' / 'resistance_results.json').is_file())}, "
                        f"Propulsor={b_res is not None})"
                    )
            else:
                session.blade_result = None
                session.pinned_client_blade_result = None
                session.active_candidate_id = "CERTIFIED_WINNER"
                session._spiral_state = {"available": False, "status": "idle", "steps": []}
                session._provenance_anchor = {"blade_hull_hash": None, "selfprop_hull_hash": None, "selfprop_blade_hash": None}
                if not has_saved_bs:
                    session.populate_blade_from_run_or_hull()
                session._append_log_unlocked(f"[project] Opened archive {src_path.name} WITHOUT results (clean setup-only workspace)")

            session._apply_project_fossen_defaults_unlocked()
            return session.snapshot()

        # Case B: Plain YAML Project File (.yaml / .yml)
        session.prj.open(src_path, load_hull=False)
        yaml_base = (
            src_path.parent.parent
            if src_path.parent.name.lower() == "demos" and not (src_path.parent / "examples").is_dir()
            else src_path.parent
        )
        _load_hull_fast_with_mesh_companion(session, base_dir=yaml_base)
        ow_y = ((session.prj.cfg.get("propeller") or {}).get("open_water") or {})
        for ow_k in ("file", "csv_file"):
            ow_raw = ow_y.get(ow_k)
            if ow_raw and not Path(str(ow_raw)).is_absolute():
                if not (src_path.parent / str(ow_raw)).is_file():
                    cand_ow = (yaml_base / str(ow_raw)) if (yaml_base / str(ow_raw)).is_file() else (session.root / str(ow_raw))
                    if cand_ow.is_file():
                        try:
                            ow_y[ow_k] = cand_ow.resolve().relative_to(yaml_base.resolve()).as_posix()
                        except ValueError:
                            ow_y[ow_k] = str(cand_ow.resolve())
        session.project_archive_path = None
        has_saved_bs = _apply_blade_studio_meta(session, session.prj.cfg)
        session.preview_pareto_geom = None
        session.blade_rans_report = None
        session.rans_live_samples.clear()
        session._hull_check_summary = None
        session._cfd_res_cache = (None, {})
        session._disk_telem_cache = (None, {})
        session._blade_ser_cache = (None, {})
        session.active_study_dir = None
        session._studies_dirty = True

        if include_results:
            bd_path = session.work_dir() / "blade_design"
            b_res = _try_load_blade_result_from_dir(bd_path)
            session.blade_result = b_res
            cb_res = _try_load_blade_result_from_dir(session.work_dir() / "blade_client_baseline")
            session.pinned_client_blade_result = cb_res
            if cb_res is not None and session.pinned_client_blade is None:
                session.pinned_client_blade = session._extract_blade_summary_from_result_unlocked(cb_res)
            if b_res is not None:
                session.active_candidate_id = "CERTIFIED_WINNER" if bool(b_res.converged) else "DESIGN_SELECTED"
                if getattr(b_res, "cfd_openwater", None):
                    session.blade_rans_report = dict(b_res.cfd_openwater)
                elif (bd_path / "rans_signoff_report.json").is_file():
                    with contextlib.suppress(Exception):
                        session.blade_rans_report = json.loads((bd_path / "rans_signoff_report.json").read_text(encoding="utf-8"))
            elif not has_saved_bs:
                session.populate_blade_from_run_or_hull()
            sp_disk_y = session.work_dir() / "post" / "spiral_summary.json"
            pw_disk_y = session.work_dir() / "post" / "powering.json"
            if sp_disk_y.is_file():
                with contextlib.suppress(Exception):
                    session._spiral_state = json.loads(sp_disk_y.read_text(encoding="utf-8"))
            else:
                session._spiral_state = {"available": False, "status": "idle", "steps": []}
            _restore_saved_anchors(session, b_res, sp_disk_y.is_file() or pw_disk_y.is_file())
            session._append_log_unlocked(
                f"[project] Opened YAML project {src_path.name} WITH results "
                f"(Propulsor={b_res is not None})"
            )
        else:
            # Point active session work_dir to a fresh un-populated directory so existing run files on disk stay untouched!
            _setup_workspace(session)
            _clean_synthesized_prop_ref(session.prj.cfg)
            session.prj.dirty = False
            session.blade_result = None
            session.active_candidate_id = "CERTIFIED_WINNER"
            session._spiral_state = {"available": False, "status": "idle", "steps": []}
            session._provenance_anchor = {"blade_hull_hash": None, "selfprop_hull_hash": None, "selfprop_blade_hash": None}
            if not has_saved_bs:
                session.populate_blade_from_run_or_hull()
            session._append_log_unlocked(f"[project] Opened YAML project {src_path.name} WITHOUT results (clean setup-only mode)")

        session._apply_project_fossen_defaults_unlocked()
        return session.snapshot()


def _restore_saved_anchors(session, blade, has_selfprop: bool) -> None:
    stored = (session.prj.cfg.get("blade_studio") or {}).get("provenance_anchor") or {}
    if blade is not None:
        if isinstance(stored, dict) and any(stored.values()):
            session._provenance_anchor.update(stored)
        elif session._cfd_summary_matches_live(session._read_cfd_results_summary()):
            session._anchor_provenance_unlocked(anchor_blade=True, anchor_selfprop=has_selfprop)
        if session._is_client_blade():
            session.active_candidate_id = "CLIENT_IMPORTED"
    if not has_selfprop:
        for key in ("selfprop_hull_hash", "selfprop_blade_hash"):
            session._provenance_anchor[key] = None

def _load_hull_fast_with_mesh_companion(session: "StudioSession", *, base_dir: Optional[Path] = None) -> None:
    """Load ``hull.file`` into ``session.prj``, accelerating heavy B-Rep ``.step/.iges`` hulls via ``hull.mesh_file``
    when an exact companion watertight ``.stl`` mesh is configured on disk while preserving ``hull.file`` metadata."""
    h_cfg = session.prj.cfg.setdefault("hull", {})
    hf_raw = h_cfg.get("file")
    if not hf_raw:
        return
    hp_res: Optional[Path] = None
    if base_dir is not None and not Path(str(hf_raw)).is_absolute() and (base_dir / str(hf_raw)).is_file():
        hp_res = (base_dir / str(hf_raw)).resolve()
    else:
        cand_h = session._reroot_portable_path(hf_raw, want_dir=False)
        if cand_h.is_file():
            hp_res = cand_h
    if hp_res is None or not hp_res.is_file():
        return

    mf_raw = h_cfg.get("mesh_file")
    mp_res: Optional[Path] = None
    if mf_raw:
        if base_dir is not None and not Path(str(mf_raw)).is_absolute() and (base_dir / str(mf_raw)).is_file():
            mp_res = (base_dir / str(mf_raw)).resolve()
        else:
            cand_m = session._reroot_portable_path(mf_raw, want_dir=False)
            if cand_m.is_file():
                mp_res = cand_m

    is_cad_brep = hp_res.suffix.lower() in (".step", ".stp", ".iges", ".igs", ".brep")
    if is_cad_brep and mp_res is not None and mp_res.is_file():
        # Preserve CAD scale parity (cad_units_scale -> units_scale during STL proxy load, then restore)
        orig_u = h_cfg.get("units_scale", 1.0)
        cad_u = h_cfg.get("cad_units_scale", orig_u)
        h_cfg["units_scale"] = cad_u
        session.prj.load_hull(mp_res, preserve_config=True)
        h_cfg["units_scale"] = orig_u
        h_cfg["file"] = str(hp_res)
        h_cfg["mesh_file"] = str(mp_res)
        if session.prj.hull is not None:
            session.prj.hull.path = hp_res
            session.prj.hull.kind = hp_res.suffix.lstrip(".").lower()
        session.prj.dirty = False
    else:
        h_cfg["file"] = str(hp_res)
        if mp_res is not None and mp_res.is_file():
            h_cfg["mesh_file"] = str(mp_res)
        session.prj.load_hull(hp_res, preserve_config=True)
        session.prj.dirty = False


def clear_loaded_results(session: "StudioSession") -> Dict[str, Any]:
    """Detach any loaded CFD & 3D Propulsor results from the active session while keeping 100% of setup inputs."""
    with session._lock:
        session.require_idle()
        _setup_workspace(session)
        session.preview_pareto_cand = None
        session.pinned_client_blade = None
        session.pinned_client_blade_result = None
        session.active_candidate_id = "DESIGN_SELECTED"
        _clean_synthesized_prop_ref(session.prj.cfg)
        session.blade_result = None
        session.preview_pareto_geom = None
        session.blade_rans_report = None
        session.rans_live_samples.clear()
        session._cfd_res_cache = (None, {})
        session._blade_ser_cache = (None, {})
        session._spiral_state = {"available": False, "status": "idle", "steps": []}
        session._provenance_anchor = {"blade_hull_hash": None, "selfprop_hull_hash": None, "selfprop_blade_hash": None}
        session.active_study_dir = None
        session._studies_dirty = True
        session._append_log_unlocked("[project] Cleared loaded CFD & Propulsor results (setup preserved in clean workspace).")
        return session.snapshot()
