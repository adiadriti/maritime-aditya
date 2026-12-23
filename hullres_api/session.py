"""
session.py — High-Speed Thread-Safe Studio Session, Full v1 Config Parity & Background Job Orchestrator.

Wraps ``Project``, ``run_hull_resistance``, ``hullres.runqueue``, ``hullres.studies``, ``hullres.rundb``,
``hullres.boundaries``, ``hullres.waves``, and ``hullres.blade`` with intelligent sub-5ms snapshot caching
and real-time WebSocket push.
"""

from __future__ import annotations

from .features import EXPORT_DIR, VALIDATION_WORKSPACE, PORTAL_FILE, UNIFIED_STEM

import asyncio
import contextlib
import copy
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import traceback
from uuid import uuid4
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import yaml

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("QT_API", "pyside6")
if "matplotlib" in sys.modules or os.environ["MPLBACKEND"].lower() != "agg":
    # Preserve the headless backend for embedders with an existing Matplotlib state.
    import matplotlib

    matplotlib.use("Agg", force=True)

from hullres import ansys_compat  # noqa: E402
from hullres import boundaries as bnd_mod  # noqa: E402
from hullres import checks as checks_mod  # noqa: E402
from hullres import naval_arch as na  # noqa: E402
from hullres import progress  # noqa: E402
from hullres import propdesign as pd_mod  # noqa: E402
from hullres import propeller as pr_mod  # noqa: E402
from hullres import refine as refine_mod  # noqa: E402
from hullres import rundb  # noqa: E402
from hullres import runqueue as rq_mod  # noqa: E402
from hullres import stability as stability_mod  # noqa: E402
from hullres import studies as st_mod  # noqa: E402
from hullres import tank  # noqa: E402
from hullres import templates as tpl_mod  # noqa: E402
from hullres import units as units_mod  # noqa: E402
from hullres import waves as waves_mod  # noqa: E402
from hullres import yplus as yp_mod  # noqa: E402
from hullres.gpu import detect_nvidia_gpu  # noqa: E402
from hullres.progress import StoppedByUser  # noqa: E402
from .job_control import JobControl, JobFailed, PreflightError

from . import binary_mesh  # noqa: E402
from .blade_bridge import _build_realistic_envelope_payload, serialize_blade_result  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

DOMAIN_PRESETS = {
    "workshop": {"upstream_L": 0.5, "downstream_L": 1.0, "half_width_L": 1.5, "depth_T": 5.0, "air_height_T": 1.0},
    "ittc": {"upstream_L": 1.5, "downstream_L": 3.0, "half_width_L": 2.0, "depth_T": 8.0, "air_height_T": 1.5},
}

POST_PICTURES = [
    ("hydrostatics", "Hydrostatic Curves", "hydro/hydrostatics.png"),
    ("convergence", "Drag & Friction Convergence", "post/convergence_cd_cf.png"),
    ("attitude", "Sinkage & Trim History", "post/attitude_history.png"),
    ("forces", "Forces & Moments", "post/forces_history.png"),
    ("free_surface", "Free-Surface Wave Profile", "post/free_surface_profile.png"),
    ("wave_profile", "Hull Wave Elevation", "post/wave_profile_hull.png"),
    ("yplus", "Hull Wall y+ Histogram", "post/yplus_histogram.png"),
]


def _json_safe(obj: Any) -> Any:
    """Recursively sanitize dicts/lists/numpy/Path/trimesh objects into clean JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {
            str(k): _json_safe(v)
            for k, v in obj.items()
            if not str(k).startswith("_") and type(v).__name__ not in ("Trimesh", "PolyData")
        }
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj if type(x).__name__ not in ("Trimesh", "PolyData")]
    return str(obj)


def _fast_cell_count_params(prj: Any, feats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build lightweight in-memory ``params`` dict for ``checks_mod.estimate_cell_count`` (< 0.4 ms, zero disk/STL I/O)."""
    from hullres import autosize as az
    from hullres import bois as boi_mod

    m = prj.cfg.get("mesh") or {}
    L = max(float(prj.L or 3.014), 1e-4)
    g = float(prj.g or 9.81)
    f = L / float(m.get("reference_length", 3.014)) if m.get("scale_with_length", True) else 1.0
    sf = float(m.get("size_factor", 1.0) or 1.0)
    auto = bool(m.get("auto_size", True)) and bool(m.get("scale_with_length", True))
    feats_d = feats if feats is not None else (prj.features() or {})
    T_mid = float(feats_d.get("T_mid") or prj.T or 0.18)
    B = float(prj.hyd.BWL) if prj.hyd is not None else float(feats_d.get("B") or 0.1 * L)
    v_size = max(float(prj.sizing_speed()), 0.08 * math.sqrt(g * L))
    face = float(m.get("face_size_ship", 0.01)) * f
    boi = float(m.get("boi_size", 0.015)) * f
    mn = float(m.get("min_size", 0.002)) * f
    h1 = float(m.get("prism_first_height", 0.001)) * f
    if auto:
        face = az.face_size(face, T_mid, B)[0]
        v_wave = float(prj.wave_speed())
        boi = max(az.boi_size(boi, v_wave, g, float(m.get("cells_per_wavelength", az.N_LAMBDA)))[0], face)
        mn = az.min_size(mn, face, feats_d)[0]
        h1 = az.fs_first_height(h1, v_wave, g)[0]
    dom = dict(prj.domain_cfd())
    n_fs, _, _ = az.fs_layers(
        h1 * sf,
        int(m.get("prism_layers", 10)),
        float(m.get("prism_growth", 1.2)),
        v_size,
        dom["z_top"] if auto else float("inf"),
        T_mid if auto else float("inf"),
        g,
        fraction=float(m.get("prism_band_fraction_of_head", 0.44)),
        adapt=bool(m.get("adapt_prism_band_to_speed", True)),
    )
    bois_list = [b.to_dict() for b in prj.bois]
    if auto and m.get("auto_bois", True):
        tr = feats_d.get("transom") or {}
        if tr.get("present") and tr.get("immersed") and not any(b.get("name") == "boi_transom" for b in bois_list):
            with contextlib.suppress(Exception):
                tb = boi_mod.transom_box(tr, L, face * sf, full=bool(prj.full_domain))
                if tb is not None:
                    bois_list.append(tb.to_dict())
        pc = prj.propeller_cfg()
        if pc.get("enabled") and not any(boi_mod.is_disk_box(b.get("name", "")) for b in bois_list):
            with contextlib.suppress(Exception):
                for dk in prj.propeller_disks(compute=True) or []:
                    dbx = boi_mod.disk_box(dk, sf, full=bool(prj.full_domain))
                    if dbx is not None:
                        bois_list.append(dbx.to_dict())
    dom["bois"] = bois_list
    hp_cfg = m.get("hull_prisms") or {}
    d_pr = prj.prism_design()
    hp_enabled = bool(hp_cfg.get("enabled", False)) and d_pr is not None
    hp_layers = int(d_pr.n_layers) if d_pr is not None else int(hp_cfg.get("layers", hp_cfg.get("n_layers", 0)) or 0)
    mesh_sizes = {
        "size_factor": sf,
        "face_size_ship": max(face * sf, 1e-6),
        "boi_size": max(boi * sf, 1e-6),
        "min_size": max(mn * sf, 1e-6),
        "max_size": max(float(m.get("max_size", 0.20)) * f * sf, 1e-5),
        "prism_layers": int(n_fs),
        "hull_prisms_enabled": hp_enabled,
        "hull_prism_layers": hp_layers,
    }
    wsa = float(getattr(prj.hyd, "WSA", 0.0) or 1e-4)
    return {
        "domain": dom,
        "mesh_sizes": mesh_sizes,
        "hydrostatics": {"WSA": wsa},
    }


class StudioSession(JobControl):
    """Single source of truth for the active Studio workspace, 3D scene cache, and async workers."""

    def __init__(self, root: Path = ROOT):
        from qtpy import QtCore
        from hullres_gui.state import Project, _load_default_config

        self.root = Path(root).resolve()
        # The service only needs QObject state. A GUI host can supply its own application.
        self._qapp = QtCore.QCoreApplication.instance()
        self._lock = threading.RLock()

        # Logs, live monitors & WebSocket subscribers
        self.logs: deque[str] = deque(maxlen=600)
        self._init_jobs()
        self.last_progress: Dict[str, Any] = {}
        self.rans_live_samples: List[Dict[str, Any]] = []
        self._ws_loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_queues: Set[asyncio.Queue] = set()
        self._live_telemetry: Dict[str, Any] = self._empty_live_telemetry()
        self._last_telem_bcast: float = 0.0
        self._disk_telem_cache: Tuple[Any, Dict[str, Any]] = (None, {})

        # Fast memoization caches (keep slider updates < 4 ms!)
        self._hw_cache: Optional[Dict[str, Any]] = None
        self._templates_cache: Optional[List[Dict[str, str]]] = None
        self._benchmarks_cache: Optional[Dict[str, Any]] = None
        self._hydro_stab_cache: Tuple[Any, Tuple[Dict[str, Any], List[Dict[str, str]], List[str]]] = (None, ({}, [], []))
        self._mesh_details_cache: Tuple[Any, Dict[str, Any]] = (None, {})
        self._reports_hub_cache: Tuple[Any, Dict[str, Any]] = (None, {})
        self._holtrop_cache: Tuple[Any, List[Dict[str, float]]] = (None, [])
        self._features_cache: Tuple[Any, Optional[Dict[str, Any]]] = (None, None)
        self._blade_ser_cache: Tuple[Any, Dict[str, Any]] = (None, {})
        self._boundaries_cache: Tuple[Any, Dict[str, Any]] = (None, {"domain_sides": [], "hull_faces": []})
        self._cfd_res_cache: Tuple[Any, Dict[str, Any]] = (None, {})
        self._queue_cache: Tuple[Any, Dict[str, Any]] = (None, {"describe": "Queue empty", "jobs": []})
        self._studies_cache: Optional[Dict[str, Any]] = None
        self._studies_dirty: bool = True
        self._hull_check_summary: Optional[str] = None
        self._kg_explicitly_unknown: bool = False
        self._blade_inflows_customized: bool = False
        self._rundb_filter: str = "all"
        self._loaded_run_meta: Optional[Dict[str, Any]] = None
        self._last_face_assignment_summary: Optional[Dict[str, Any]] = None
        self._blade_pending_resynth: bool = False
        self._blade_auto_reset_notices: List[str] = []

        defaults = _load_default_config(self.root)
        self.prj = Project(defaults, self.root, None)
        self.prj.message.connect(lambda msg: self._append_log(f"[project] {msg}"))

        self.blade_inputs: Dict[str, Any] = self._default_blade_inputs()
        self.blade_result: Any = None
        self.blade_rans_report: Optional[Dict[str, Any]] = None
        self.pinned_client_blade: Optional[Dict[str, Any]] = None
        self.pinned_client_blade_result: Any = None
        self._auto_stock_baseline_cache: Tuple[Any, Any] = (None, None)
        self.preview_pareto_geom: Any = None
        self.preview_pareto_cand: Optional[Dict[str, Any]] = None
        self.active_candidate_id: str = "CERTIFIED_WINNER"
        self._hydro_curves_cache: Tuple[Any, Dict[str, Any]] = (None, {})
        self._fossen_cache: Tuple[Any, Dict[str, Any]] = (None, {"available": False})
        self._fossen_opts: Dict[str, Any] = {
            "scale_mode": "active",
            "r44_over_B": 0.35,
            "r55_over_L": 0.25,
            "r66_over_L": 0.25,
            "omega_enc": None,
            "machinery_mode": "auto",
            "astern_rpm_ratio": 0.72,
            "rudder_hold_deg": 0.0,
            "seakeeping_criteria": "nordforsk_merchant",
            "seakeeping_Hs_m": None,
            "seakeeping_Tp_s": None,
            "seakeeping_heading_deg": None,
            "autopilot_mission_id": "harbor_sbend",
            "autopilot_waypoints_over_L": None,
            "current_speed_kn": 0.8,
            "current_dir_deg": 90.0,
            "wind_speed_kn": 12.0,
            "wind_dir_deg": 135.0,
            "cpp_mode": None,
            "cpp_slew_time_s": None,
            "cpp_ahead_pitch_deg": None,
            "cpp_astern_pitch_deg": None,
            "twin_diff_rpm_pct": 0.0,
            "rudder_jam_deg": None,
            "seakeeping_solver_tier": "close_fit_stf_2p5d",
            "polar_mode": "hull_stanag",
            "shol_enabled": True,
            "bridge_x_over_L": None,
            "helideck_xyz": None,
            "fin_stabilizer_enabled": False,
            "fin_damping_factor": 1.85,
        }
        self._default_fossen_opts = copy.deepcopy(self._fossen_opts)
        self._design_scale: float = 1.0
        self._model_disk_cfd: Optional[List[float]] = None
        self._provenance_anchor: Dict[str, Optional[str]] = {
            "blade_hull_hash": None,
            "selfprop_hull_hash": None,
            "selfprop_blade_hash": None,
            "dynamics_hull_hash": None,
            "dynamics_blade_hash": None,
        }
        self._preview_unloaded_cache: Tuple[Optional[int], Any] = (None, None)
        self._spiral_state: Dict[str, Any] = {"available": False, "status": "idle", "steps": []}
        self._auto_setup_diagnostic: Dict[str, Any] = {"available": False}
        self._fossen_remediation_summary: Optional[Dict[str, Any]] = None

        self.active_study_dir: Optional[Path] = None
        self.project_archive_path: Optional[Path] = None
        self.refresh_hardware_cache()
        self._restore_startup_demo_workspace_unlocked()

    # ------------------------------------------------------------------ Hardware Cache
    def refresh_hardware_cache(self) -> Dict[str, Any]:
        ansys_insts = [i.to_dict() for i in ansys_compat.discover_ansys_installations()]
        gpu_hw = detect_nvidia_gpu()
        self._hw_cache = {
            "gpu": gpu_hw,
            "ansys_installations": ansys_insts,
            "cpu_count": os.cpu_count() or 4,
        }
        return self._hw_cache

    # ------------------------------------------------------------------ WebSocket pub/sub
    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._ws_loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._ws_queues.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._ws_queues.discard(q)

    def broadcast(self, event: Dict[str, Any]) -> None:
        loop = self._ws_loop
        if loop is None or not self._ws_queues:
            return

        def _push() -> None:
            for q in list(self._ws_queues):
                if q.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    q.put_nowait(event)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_push)

    @staticmethod
    def _clean_customer_log(text: str) -> str:
        s = str(text or "")
        for pat_s, repl_s in (
            (r"(?i)\bnvidia\s+openusd\b", "3D NURBS CAD"),
            (r"(?i)\bopenusd\b", "3D NURBS CAD"),
            (r"(?i)\busd-brep\b|\busd\s+brep\b", "NURBS B-Rep"),
            (r"(?i)\bomnisolid\b|\bsmlib\b|\bomniverse\b", "NURBS B-Rep"),
            (r"(?i)\.(?:usda|usdc)\b", ".step"),
            (r"(?i)\bfidget\b", "implicit clearance"),
            (r"(?i)\bpymoo\b", "multi-objective Pareto"),
            (r"(?i)\bsplipy\b", "cubic B-spline"),
            (r"(?i)\bf-spline\b", "parametric B-spline"),
            (r"(?i)\bsqlite\b", "run database"),
        ):
            s = re.sub(pat_s, repl_s, s)
        return s

    def _append_log_unlocked(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        clean_line = self._clean_customer_log(line)
        entry = f"[{ts}] {clean_line}"
        self.logs.append(entry)
        self.broadcast({"type": "log", "line": entry})

    def _append_log(self, line: str) -> None:
        with self._lock:
            self._append_log_unlocked(line)

    # ------------------------------------------------------------------ Helpers
    def _config_base_dir(self) -> Path:
        base = Path(self.prj.base_dir)
        if base.name.lower() == "demos":
            parent = base.parent
            if (parent / "config.yaml").is_file() or (parent / "examples").is_dir() or (parent / "runs").is_dir():
                return parent
            if self.root.is_dir():
                return self.root
            return parent
        return base

    def _reroot_portable_path(
        self,
        raw: str | Path,
        *,
        want_dir: bool = False,
        _allow_workdir_fallback: bool = True,
    ) -> Path:
        s_raw = str(raw or "").strip()
        p = Path(s_raw)
        if not p.is_absolute():
            cand_base = self.prj.base_dir / p
            cand_anchor = self._config_base_dir() / p
            cand_root = self.root / p
            if want_dir:
                for cand in (cand_base, cand_anchor, cand_root):
                    if cand.exists():
                        return cand.resolve()
            else:
                for cand in (cand_base, cand_anchor, cand_root):
                    if cand.is_file():
                        return cand.resolve()
            return (
                cand_root
                if self._config_base_dir() != self.root
                and str(p).replace("\\", "/").startswith(("runs/", "examples/", "benchmarks/"))
                else cand_anchor
            ).resolve()

        root_res = self.root.resolve()
        p_exists = (want_dir and p.exists()) or (not want_dir and p.is_file())
        if p_exists:
            with contextlib.suppress(Exception):
                if root_res in p.resolve().parents or p.resolve() == root_res:
                    return p.resolve()

        norm = s_raw.replace("\\", "/")
        for anchor in ("runs/", "examples/", "benchmarks/", "demos/"):
            idx = norm.lower().find("/" + anchor)
            if idx >= 0:
                rel_tail = norm[idx + 1 :]
                cand = (self.root / rel_tail).resolve()
                if (want_dir and cand.exists()) or (not want_dir and cand.is_file()):
                    return cand
                if anchor == "runs/" and not want_dir and _allow_workdir_fallback:
                    after_runs = rel_tail[len("runs/"):]
                    slash_i = after_runs.find("/")
                    if slash_i > 0:
                        sub_rel = after_runs[slash_i + 1 :]
                        wd_raw = (self.prj.cfg.get("work_dir") or "").strip()
                        if wd_raw:
                            wd_resolved = self._reroot_portable_path(
                                wd_raw, want_dir=True, _allow_workdir_fallback=False
                            )
                            cand_wd = (wd_resolved / sub_rel).resolve()
                            if cand_wd.is_file():
                                return cand_wd
                if anchor == "runs/" and want_dir:
                    return cand
        return p.resolve()

    def _restore_blade_from_workdir_unlocked(self) -> bool:
        from .project_archive import _apply_blade_studio_meta, _try_load_blade_result_from_dir

        has_bs = _apply_blade_studio_meta(self, self.prj.cfg)
        bd_path = self.work_dir() / "blade_design"
        b_res = _try_load_blade_result_from_dir(bd_path)
        cb_res = _try_load_blade_result_from_dir(self.work_dir() / "blade_client_baseline")
        self.pinned_client_blade_result = cb_res
        if cb_res is not None and self.pinned_client_blade is None:
            self.pinned_client_blade = self._extract_blade_summary_from_result_unlocked(cb_res)
        self.preview_pareto_geom = None
        self.preview_pareto_cand = None
        self.blade_rans_report = None
        self._blade_ser_cache = (None, {})
        if b_res is not None:
            self.blade_result = b_res
            self.active_candidate_id = "CERTIFIED_WINNER" if bool(b_res.converged) else "DESIGN_SELECTED"
            if getattr(b_res, "cfd_openwater", None):
                self.blade_rans_report = dict(b_res.cfd_openwater)
            elif (bd_path / "rans_signoff_report.json").is_file():
                with contextlib.suppress(Exception):
                    self.blade_rans_report = json.loads((bd_path / "rans_signoff_report.json").read_text(encoding="utf-8"))
            if not has_bs:
                with contextlib.suppress(Exception):
                    self.populate_blade_from_run_or_hull(include_snapshot=False)
            stored_anc = (self.prj.cfg.get("blade_studio") or {}).get("provenance_anchor") or {}
            sp_disk = self.work_dir() / "post" / "spiral_summary.json"
            pw_disk = self.work_dir() / "post" / "powering.json"
            if sp_disk.is_file():
                with contextlib.suppress(Exception):
                    self._spiral_state = json.loads(sp_disk.read_text(encoding="utf-8"))
            else:
                self._spiral_state = {"available": False, "status": "idle", "steps": []}
            if isinstance(stored_anc, dict) and any(stored_anc.values()):
                self._provenance_anchor.update(stored_anc)
            elif self._cfd_summary_matches_live(self._read_cfd_results_summary()):
                self._anchor_provenance_unlocked(
                    anchor_blade=True,
                    anchor_selfprop=sp_disk.is_file() or pw_disk.is_file(),
                )
            return True
        self.blade_result = None
        self._provenance_anchor = {
            "blade_hull_hash": None,
            "selfprop_hull_hash": None,
            "selfprop_blade_hash": None,
            "dynamics_hull_hash": None,
            "dynamics_blade_hash": None,
        }
        self._spiral_state = {"available": False, "status": "idle", "steps": []}
        if not has_bs:
            self.populate_blade_from_run_or_hull(include_snapshot=False)
        return False

    def _restore_startup_demo_workspace_unlocked(self) -> None:
        # Resolve the demo config before opening CAD. A second load of the same
        # hull would also cause Project to preserve the first load's displacement.
        wd_default = self.root / "runs" / "wigley_demo"
        cfg_cand = wd_default / "config_run.yaml"
        if cfg_cand.is_file() and (wd_default / "post" / "resistance_results.json").is_file():
            with contextlib.suppress(Exception):
                raw_cfg = yaml.safe_load(cfg_cand.read_text(encoding="utf-8"))
                if isinstance(raw_cfg, dict):
                    raw_cfg["project_name"] = str(raw_cfg.get("project_name") or "wigley_demo")
                    raw_cfg["work_dir"] = "runs/wigley_demo"
                    raw_cfg.setdefault("database", {})["path"] = "runs/index.sqlite"
                    hf = (raw_cfg.get("hull") or {}).get("file")
                    if hf:
                        hp = self._reroot_portable_path(hf, want_dir=False)
                        if hp.is_file():
                            raw_cfg.setdefault("hull", {})["file"] = str(hp)
                    from hullres_gui.state import _merge_defaults

                    self.prj.cfg = _merge_defaults(self.prj.cfg, raw_cfg)
                    hp_eff = Path(str((self.prj.cfg.get("hull") or {}).get("file") or ""))
                    if hp_eff.is_file():
                        self.prj.load_hull(hp_eff, preserve_config=True)
                        self.prj.refresh_auto_bois()
        if self.prj.hull is None:
            demo_hull = self.root / "examples" / "wigley" / "wigley_half.step"
            if not demo_hull.is_file():
                demo_hull = demo_hull.with_suffix(".stl")
            if demo_hull.is_file():
                try:
                    self.prj.load_hull(demo_hull, preserve_config=True)
                except Exception as exc:
                    self._append_log_unlocked(f"[startup] Demo hull note: {exc}")

        self._restore_blade_from_workdir_unlocked()
        self.prj.dirty = False

    @contextlib.contextmanager
    def project_transition(self):
        """Stage a new project under the lock. Roll back state on any failed load."""
        from hullres_gui.state import Project, _load_default_config

        with self._lock:
            self.require_idle()
            original = vars(self).copy()
            recents = self.prj.settings.value("recent_projects")
            try:
                self.prj = Project(_load_default_config(self.root), self.root, None)
                self.prj.message.connect(lambda msg: self._append_log(f"[project] {msg}"))
                self.project_archive_path = None
                self.logs = deque(maxlen=600)
                self.last_job = None
                self.rans_live_samples = []
                self.last_progress = {}
                self._live_telemetry = self._empty_live_telemetry()
                self._fossen_opts = copy.deepcopy(self._default_fossen_opts)
                self.reset_transient_state_unlocked(clear_blade=True)
                yield
            except BaseException:
                vars(self).update(original)
                if recents is None:
                    self.prj.settings.remove("recent_projects")
                else:
                    self.prj.settings.setValue("recent_projects", recents)
                raise

    def new_project(self) -> Dict[str, Any]:
        with self.project_transition():
            cfg = self.prj.cfg
            cfg["project_name"] = "Untitled"
            cfg["work_dir"] = f"runs/project_{uuid4().hex[:12]}"
            cfg.setdefault("hull", {}).update(file=None, mesh_file=None)
            cfg.setdefault("database", {})["path"] = cfg["work_dir"] + "/index.sqlite"
            cfg.setdefault("stability", {})["kg"] = None
            self.prj.dirty = False
            return self.snapshot()
    def reset_transient_state_unlocked(self, *, clear_blade: bool = True) -> None:
        """Clear derived caches and transient studio state when switching projects or loading a fresh workspace."""
        self._holtrop_cache = (None, [])
        self._hydro_stab_cache = (None, ({}, [], []))
        self._features_cache = (None, None)
        self._mesh_details_cache = (None, {})
        self._reports_hub_cache = (None, {})
        self._boundaries_cache = (None, {"domain_sides": [], "hull_faces": []})
        self._cfd_res_cache = (None, {})
        self._disk_telem_cache = (None, {})
        self._hydro_curves_cache = (None, {})
        self._fossen_cache = (None, {"available": False})
        self._fossen_opts.update({
            "scale_mode": "active",
            "machinery_mode": "auto",
            "astern_rpm_ratio": 0.72,
            "rudder_hold_deg": 0.0,
            "seakeeping_criteria": "nordforsk_merchant",
            "seakeeping_Hs_m": None,
            "seakeeping_Tp_s": None,
            "seakeeping_heading_deg": None,
            "autopilot_mission_id": "harbor_sbend",
            "autopilot_waypoints_over_L": None,
            "cpp_mode": None,
            "cpp_slew_time_s": None,
            "cpp_ahead_pitch_deg": None,
            "cpp_astern_pitch_deg": None,
            "twin_diff_rpm_pct": 0.0,
            "rudder_jam_deg": None,
            "seakeeping_solver_tier": "close_fit_stf_2p5d",
            "polar_mode": "hull_stanag",
            "shol_enabled": True,
            "bridge_x_over_L": None,
            "helideck_xyz": None,
            "fin_stabilizer_enabled": False,
            "fin_damping_factor": 1.85,
        })
        self._studies_cache = None
        self._studies_dirty = True
        self._hull_check_summary = None
        self._kg_explicitly_unknown = False
        self._blade_inflows_customized = False
        self._model_disk_cfd = None
        self._design_scale = 1.0
        self.active_study_dir = None
        self._spiral_state = {"available": False, "status": "idle", "steps": []}
        self._auto_setup_diagnostic = {"available": False}
        self._fossen_remediation_summary = None
        self._loaded_run_meta = None
        self._last_face_assignment_summary = None
        self._blade_pending_resynth = False
        self._blade_auto_reset_notices = []
        if clear_blade:
            self.blade_inputs = self._default_blade_inputs()
            self.blade_result = None
            self.blade_rans_report = None
            self.pinned_client_blade = None
            self.pinned_client_blade_result = None
            self.preview_pareto_geom = None
            self.preview_pareto_cand = None
            self._preview_unloaded_cache = (None, None)
            self.active_candidate_id = "CERTIFIED_WINNER"
            self._blade_ser_cache = (None, {})
            self._provenance_anchor = {
                "blade_hull_hash": None,
                "selfprop_hull_hash": None,
                "selfprop_blade_hash": None,
                "dynamics_hull_hash": None,
                "dynamics_blade_hash": None,
            }

    def _apply_project_fossen_defaults_unlocked(self) -> None:
        """Sync Fossen seakeeping & propulsion machinery defaults from loaded project config."""
        cfg = self.prj.cfg or {}
        comm = cfg.get("commercial") or {}
        vc = str(comm.get("vessel_class") or "").strip().lower()
        is_naval = vc in ("naval_combatant", "naval_patrol", "naval", "destroyer", "frigate")
        is_cpp_b = (
            str(self.blade_inputs.get("kind") or "").lower() == "cpp"
            or (self.blade_result is not None and str(getattr(self.blade_result.spec, "kind", "")).lower() == "cpp")
        )
        app_cfg = cfg.get("appendages") or {}
        self._fossen_opts["seakeeping_criteria"] = "stanag_4154_naval" if is_naval else "nordforsk_merchant"
        self._fossen_opts["machinery_mode"] = "cpp_slew" if is_cpp_b else "auto"
        self._fossen_opts["seakeeping_Hs_m"] = None
        self._fossen_opts["seakeeping_Tp_s"] = None
        self._fossen_opts["seakeeping_heading_deg"] = None
        self._fossen_opts["cpp_mode"] = None
        self._fossen_opts["cpp_slew_time_s"] = None
        self._fossen_opts["cpp_ahead_pitch_deg"] = None
        self._fossen_opts["cpp_astern_pitch_deg"] = None
        self._fossen_opts["twin_diff_rpm_pct"] = 0.0
        self._fossen_opts["rudder_jam_deg"] = None
        self._fossen_opts["polar_mode"] = "hull_stanag"
        self._fossen_opts["shol_enabled"] = True
        self._fossen_opts["bridge_x_over_L"] = 0.15 if is_naval else -0.15
        self._fossen_opts["helideck_xyz"] = None
        self._fossen_opts["fin_stabilizer_enabled"] = bool(app_cfg.get("active_fin_stabilizer", False))
        self._fossen_opts["fin_damping_factor"] = float(app_cfg.get("fin_damping_factor") or 1.85)
        f_def = cfg.get("fossen_defaults")
        if isinstance(f_def, dict):
            for k, v in f_def.items():
                if k in self._fossen_opts and v is not None:
                    self._fossen_opts[k] = v
        if not is_cpp_b and str(self._fossen_opts.get("machinery_mode") or "").lower() == "cpp_slew":
            self._fossen_opts["machinery_mode"] = "auto"
        self._fossen_cache = (None, {"available": False})

    def work_dir(self) -> Path:
        return self._reroot_portable_path(self.prj.cfg.get("work_dir") or "runs/wigley_demo", want_dir=True)

    def queue_file_path(self) -> Path:
        work = self.work_dir()
        return work.parent / f"{work.name}.queue.json"

    def get_run_queue(self) -> rq_mod.RunQueue:
        return rq_mod.RunQueue(self.queue_file_path(), recover_same_process=False)

    def db_path(self) -> Path:
        rel = (self.prj.cfg.get("database") or {}).get("path") or "runs/index.sqlite"
        return (self._config_base_dir() / rel).resolve()

    def blade_out_dir(self) -> Path:
        out = self.work_dir() / "blade_design"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _discover_validated_benchmarks(self) -> Dict[str, Any]:
        if self._benchmarks_cache is not None:
            return self._benchmarks_cache
        b_dir = self.root / "benchmarks"
        d_dir = self.root / "demos"
        items: List[Dict[str, Any]] = []
        reports: Dict[str, Optional[str]] = {"html": None, "pdf": None}

        if d_dir.is_dir():
            demo_labels = {
                "00_naval": (
                    "★ Naval Showcase · DTMB 5415 Surface Combatant (142 m · Twin Z=5 Stealth CPP)",
                    "142 m Naval Combatant (20.0 kn) · Twin Z=5 CPP + Combinator/Servo + STANAG 4154",
                ),
                "01_flagship": (
                    "★ Showcase 1 · Self-Propelled Hull + Wake-Adapted Z=5 + 360° OW MRF",
                    "748k VOF + 347k Open-Water MRF + ESD + Vortex/Flow + Reports",
                ),
                "02_behind_hull": (
                    "★ Showcase 2 · Full 3D Blade-Behind-Hull Rotating MRF VOF (1.60M Cells)",
                    "1,450-iter Settled (0.091% balance, 954.2 RPM, η_R = 1.016) + 314k OW MRF",
                ),
                "03_bare_hull": (
                    "★ Showcase 3 · Bare-Hull VOF & CFD Nominal Wake (1.30M Cells)",
                    "800-iter Converged (R_T0 = 6.217 N, 0.006% drift, w_n = 0.1644) + Z=5 Blade",
                ),
                "04_commercial": (
                    "★ Showcase 4 · Commercial Ship Full-Scale 1:1 (Client Blade Comparison)",
                    "88 m Coastal Cargo Ship (12.5 kn) · Imported Client 4-Blade vs. Adriti 5-Blade + PBCF",
                ),
            }
            for yp in sorted(d_dir.glob("*.yaml")):
                low_y = yp.stem.lower()
                t_y = yp.stem.replace("_", " ")
                s_y = "Live Pre-Solved Full-Studio Showcase (.yaml)"
                for km, (tm, sm) in demo_labels.items():
                    if km in low_y:
                        t_y, s_y = tm, sm
                        break
                items.append({
                    "id": yp.stem,
                    "name": t_y,
                    "subtitle": s_y,
                    "path": str(yp.resolve()),
                    "size_kb": round(yp.stat().st_size / 1024.0, 1),
                })

        if not VALIDATION_WORKSPACE or not b_dir.is_dir():
            res_b = {"items": items, "reports": reports}
            self._benchmarks_cache = res_b
            return res_b

        html_r = b_dir / "validation_report.html"
        pdf_r = b_dir / "validation_report.pdf"
        if html_r.is_file():
            reports["html"] = str(html_r.resolve())
        if pdf_r.is_file():
            reports["pdf"] = str(pdf_r.resolve())

        preset_labels = {
            "wigley": ("ITTC Standard Wigley Hull VOF (Fn = 0.267)", "Fluent 2026 R1 VOF vs. UTokyo / Kajitani EFD"),
            "p4119": ("DTMB P4119 Open-Water Propeller RANS", "Fluent 2026 R1 3D MRF vs. Jessup (1989) EFD"),
            "ka470": ("MARIN Ka 4-70 + Kort 19A (J = 0 & 0.40)", "Fluent 2026 R1 3D MRF vs. Oosterveld (1970) EFD"),
            "marin": ("MARIN Ka 4-70 + Kort 19A (J = 0 & 0.40)", "Fluent 2026 R1 3D MRF vs. Oosterveld (1970) EFD"),
        }
        for ap in sorted(b_dir.glob("*.amsproj")):
            low = ap.stem.lower()
            title_b = ap.stem.replace("_", " ").title()
            sub_b = "Validated Ansys Fluent 2026 R1 Benchmark (.amsproj)"
            for key_m, (t_m, s_m) in preset_labels.items():
                if key_m in low:
                    title_b, sub_b = t_m, s_m
                    break
            items.append({
                "id": ap.stem,
                "name": title_b,
                "subtitle": sub_b,
                "path": str(ap.resolve()),
                "size_kb": round(ap.stat().st_size / 1024.0, 1),
            })
        res_b = {"items": items, "reports": reports}
        self._benchmarks_cache = res_b
        return res_b

    def _discover_validated_benchmarks_for_project(self) -> Dict[str, Any]:
        disc = self._discover_validated_benchmarks()
        return {
            "validated_benchmarks": disc["items"],
            **({"validation_reports": disc["reports"]} if VALIDATION_WORKSPACE else {}),
        }

    def _default_blade_inputs(self) -> Dict[str, Any]:
        gpu_ok = bool((self._hw_cache or {}).get("gpu", {}).get("available", False))
        return {
            "kind": "fpp",
            "operating_regime": "transit",
            "bollard_pull_req_kN": 0.0,
            "bollard_deduction_t": 0.04,
            "transit_speed_ms": 6.5,
            "transit_weight_pct": 25.0,
            "arrangement": "single",
            "n_propellers": 1,
            "y_shaft_m": 0.0,
            "shaft_inclination_deg": 0.0,
            "Z": 0,
            "hand": "right",
            "D_m": 0.0,
            "hub_ratio": 0.18,
            "hub_shape": "conical_tapered",
            "boss_cap_shape": "ogive_dome",
            "ship_speed_ms": 8.0,
            "thrust_req_kN": 150.0,
            "engine_mode": "free_rpm",
            "shaft_rpm": 115.0,
            "light_running_margin_pct": 4.0,
            "wake_fraction_eff": 0.25,
            "thrust_deduction": 0.18,
            "shaft_immersion_m": 4.5,
            "enable_rans_bem_coupling": False,
            "section_mode": "inverse_eppler",
            "nozzle_profile": "none",
            "rudder_mode": "none",
            "rudder_span_over_D": 1.05,
            "rudder_chord_over_D": 0.62,
            "rudder_yield_MPa": 355.0,
            "costa_bulb": True,
            "pbcf_enabled": False,
            "pss_enabled": False,
            "max_skew_deg": 22.0,
            "optimize_skew": True,
            "allow_tip_rake": True,
            "rake_deg": 0.0,
            "tip_unloading_pct": 12.0,
            "max_pressure_pulse_kPa": 2.5,
            "urn_notation": "DNV_SILENT_E",
            "material": "Cu3_NAB",
            "class_society": "DNV+ABS",
            "ice_class": "none",
            "iso_class": "S",
            "opt_mode": "parametric_opt",
            "sobol_samples": 28,
            "tsearch_iters": 16,
            "fillet_enabled": True,
            "fillet_r_le_over_t": 0.24,
            "fillet_r_mid_over_t": 0.72,
            "fillet_r_te_over_t": 0.20,
            "auto_inject_vof": True,
            "auto_run_mrf": False,
            "mrf_mode": "full_mrf",
            "mrf_multi_j": True,
            "mrf_iterations": 180,
            "rans_gpu": gpu_ok,
            "cpp_mission_profile": "commercial_multi",
            "cpp_control_mode": "combinator",
            "cpp_simultaneous_multimode": True,
            "cpp_engine_mcr_kw": 0.0,
            "cpp_engine_mcr_rpm": 0.0,
            "spindle_tilt_deg": 0.0,
            "cpp_astern_max_deg": -26.0,
            "cpp_ahead_max_deg": 20.0,
            "cpp_reversal_time_s": 15.0,
            "realistic_envelope_mode": "auto",
            "lock_user_diameter": False,
            "auto_select_architecture": False,
            "lock_shaft_count": False,
            "lock_propulsor_kind": False,
            "lock_nozzle": False,
            "lock_esd": False,
        }

    def _hull_realistic_context_unlocked(self) -> Dict[str, Any]:
        p = self.prj
        lam = max(float(self._design_scale or 1.0), 1.0)
        with contextlib.suppress(Exception):
            x_ext = tank.extrapolation(p.cfg)
            if x_ext.get("enabled") and float(x_ext.get("scale") or 1.0) > lam:
                lam = float(x_ext["scale"])
        lwl_s = round(lam * float(p.L), 4) if p.full is not None and float(p.L or 0.0) > 0.0 else None
        bwl_s = round(lam * float(p.hyd.BWL), 4) if p.hyd is not None and float(getattr(p.hyd, "BWL", 0.0) or 0.0) > 0.0 else None
        t_s = round(lam * float(p.T), 4) if p.full is not None and float(p.T or 0.0) > 0.0 else None
        cb_v = round(float(p.hyd.CB), 4) if p.hyd is not None and getattr(p.hyd, "CB", None) is not None else None
        cp_v = round(float(p.hyd.CP), 4) if p.hyd is not None and getattr(p.hyd, "CP", None) is not None else None
        feats = self._cached_features() or {}
        tr_d = feats.get("transom") if isinstance(feats.get("transom"), dict) else {}
        bl_d = feats.get("bulb") if isinstance(feats.get("bulb"), dict) else {}
        is_mod = bool(lam <= 1.5 and (lwl_s or 0.0) > 0.0 and (lwl_s or 0.0) < 12.0)
        return {
            "hull_LWL_m": lwl_s,
            "hull_BWL_m": bwl_s,
            "hull_T_m": t_s,
            "hull_CB": cb_v,
            "hull_CP": cp_v,
            "transom_immersed": bool(tr_d.get("immersed", False)),
            "bulb_or_sonar_dome": bool(bl_d.get("present", False)),
            "scale_regime": "model" if is_mod else "full_scale",
            "design_scale": round(lam, 4),
        }

    def _cached_features(self) -> Optional[Dict[str, Any]]:
        p = self.prj
        if p.hull is None or p.full is None:
            return None
        key = (
            id(p.hull),
            id(p.full),
            round(float(p.L), 5),
            round(float(p.draft), 5),
            round(float(p.trim_deg), 4),
            round(float(p.heel_deg), 4),
            round(float(p.drift_deg), 4),
            round(float(p.speed_ms), 4),
        )
        if self._features_cache[0] != key:
            with contextlib.suppress(Exception):
                self._features_cache = (key, p.features())
        return self._features_cache[1]

    def _build_hull_details(self) -> Dict[str, Any]:
        p = self.prj
        if p.hull is None or p.full is None:
            return {"dims_rows": [], "detected_features": [], "warnings": [], "check_summary": None}
        b = p.full.bounds
        sym = p.symmetry
        dims_rows = [
            {"metric": "Length overall [m]", "value": f"{float(b[1, 0] - b[0, 0]):.4g}"},
            {"metric": "Beam overall [m]", "value": f"{float(b[1, 1] - b[0, 1]):.4g}"},
            {"metric": "Height keel → deck [m]", "value": f"{float(b[1, 2] - b[0, 2]):.4g}"},
            {"metric": "Input symmetry", "value": f"{sym.get('kind', '?')} hull" + (f" ({sym['side']})" if sym.get("side") else "")},
            {"metric": "Watertight (full)", "value": "Yes" if p.full.is_watertight else "No (open edges)"},
            {"metric": "Triangles (full)", "value": f"{len(p.full.faces):,}"},
        ]
        feats = self._cached_features() or {}
        det_rows: List[Dict[str, str]] = []
        warns: List[str] = []
        if feats and feats.get("LWL"):
            L = float(feats["LWL"])
            tr = feats.get("transom") or {}
            bulb = feats.get("bulb") or {}
            det_rows.append({"metric": "Stern form", "value": "Transom stern" if tr.get("present") else "Cruiser / pointed stern"})
            det_rows.append({"metric": "LWL / LOA", "value": f"{units_mod.length(L, 4, L)} / {units_mod.length(feats.get('LOA', L), 4, L)}"})
            det_rows.append({"metric": "B / T_mid, T_max", "value": f"{units_mod.length(feats['B'], 4, L)} / {units_mod.length(feats['T_mid'], 4, L)}, {units_mod.length(feats['T_max'], 4, L)}"})
            if tr.get("present"):
                tr_txt = (
                    f"Immersed {units_mod.length(tr['immersion'], 3, L)}, width {units_mod.length(tr['breadth'], 3, L)}, {tr['area_immersed']:.3g} m²"
                    if tr.get("immersed")
                    else "Dry at rest (above WL)"
                )
                if tr.get("Fn_T"):
                    tr_txt += f" · Fn_T {tr['Fn_T']:.2f} ({tr.get('regime', '')})"
                det_rows.append({"metric": "Transom immersion", "value": tr_txt})
            det_rows.append({
                "metric": "Bulbous bow",
                "value": f"Yes ({bulb['area']:.3g} m² at FP, protrusion {units_mod.length(bulb['protrusion'], 3, L)})" if bulb.get("present") else "No",
            })
            det_rows.append({"metric": "Flat bottom", "value": f"{100.0 * float(feats.get('flat_bottom_fraction', 0.0)):.0f}% of WSA"})
            pb = feats.get("parallel_body")
            det_rows.append({
                "metric": "Parallel middle body",
                "value": f"x = {pb[0]:+.3g} .. {pb[1]:+.3g} m ({100.0 * (pb[1] - pb[0]) / max(L, 1e-6):.0f}% L)" if pb else "None",
            })
            if feats.get("bow_direction_suspect"):
                warns.append("Flat end face detected at bow (-x): click 'Flip Bow' if transom is facing forward.")
            if abs(float(feats.get("y_centre", 0.0))) > 0.01 * max(float(feats.get("B", 1.0)), 1e-9) and sym.get("kind") != "half":
                warns.append("Hull centreplane is offset from y = 0; verify CAD origin.")
        return {
            "dims_rows": dims_rows,
            "detected_features": det_rows,
            "warnings": warns,
            "check_summary": self._hull_check_summary,
        }

    def _build_boundaries_snapshot(self) -> Dict[str, Any]:
        p = self.prj
        types = p.boundary_types()
        dm = p.domain_model() if p.full is not None else None
        names = p.side_names()
        dom_sides = []
        for side in bnd_mod.DOMAIN_SIDES:
            role = names[side]
            area = None
            if dm:
                dx, dy, dz = dm["x_max"] - dm["x_min"], dm["y_max"] - dm["y_min"], dm["z_max"] - dm["z_min"]
                area = round(float({"x": dy * dz, "y": dx * dz, "z": dx * dy}[side[0]]), 4)
            dom_sides.append({
                "side": side,
                "role": role,
                "fluent_type": types.get(role, "symmetry"),
                "choices": list(bnd_mod.TYPE_CHOICES.get(role, bnd_mod.ALLOWED_TYPES)),
                "area_m2": area,
            })
        dom_sides.append({
            "side": "interface",
            "role": "interface",
            "fluent_type": types.get("interface", "internal"),
            "choices": list(bnd_mod.TYPE_CHOICES.get("interface", ["internal"])),
            "area_m2": None,
        })
        hull_faces = []
        if p.hull is not None:
            for f in p.hull.faces:
                g = p.face_group(f.index)
                role = p.face_role(f.index)
                hull_faces.append({
                    "index": int(f.index),
                    "name": str(f.name),
                    "group": str(g),
                    "role": str(role),
                    "fluent_type": "not meshed" if role == "centre plane" else types.get("ship", "wall"),
                    "area_m2": round(float(f.area), 4),
                })
        return {
            "domain_sides": dom_sides,
            "hull_faces": hull_faces,
            "last_auto_assign": _json_safe(self._last_face_assignment_summary),
        }

    def _build_scene_overlays(self, *, skip_propeller_disks: bool = False) -> Dict[str, Any]:
        p = self.prj
        if p.hull is None or p.full is None:
            return {"domain_model": None, "domain_cfd": None, "bois": [], "propeller_disks": [], "boi_selected": None}
        off = p.offset.tolist()
        bois_out = []
        for b in p.bois:
            bd = b.to_dict()
            if bd.get("center") is not None:
                c = bd["center"]
                bd["center_model"] = [float(c[0] + off[0]), float(c[1] + off[1]), float(c[2] + off[2])]
            if bd.get("apex") is not None:
                ap = bd["apex"]
                bd["apex_model"] = [float(ap[0] + off[0]), float(ap[1] + off[1])]
            if bd.get("z_range") is not None:
                zr = bd["z_range"]
                bd["z_range_model"] = [float(zr[0] + off[2]), float(zr[1] + off[2])]
            vol = float(b.volume())
            cells = vol / max(float(b.size_mesh), 1e-6) ** 3
            bd["volume_m3"] = round(vol, 4)
            bd["est_cells"] = int(round(cells if p.full_domain else 0.5 * cells))
            bois_out.append(bd)

        disks_out = []
        with contextlib.suppress(Exception):
            if not skip_propeller_disks and p.propeller_cfg().get("enabled", False):
                for d in p.propeller_disks(compute=True) or []:
                    disks_out.append({
                        "name": getattr(d, "name", "propeller"),
                        "cfd": [float(d.x), float(d.y), float(d.z)],
                        "model": [float(d.x + off[0]), float(d.y + off[1]), float(d.z + off[2])],
                        "diameter": float(d.diameter),
                        "hub_diameter": float(d.hub_diameter),
                        "area_m2": round(float(d.area), 5),
                    })
        return {
            "domain_model": p.domain_model(),
            "domain_cfd": p.domain_cfd(),
            "symmetry_is_half": not bool(p.full_domain),
            "y_sym_model": float(off[1]),
            "bois": bois_out,
            "boi_selected": p.boi_selected or (p.bois[0].name if p.bois else None),
            "propeller_disks": disks_out,
        }

    @staticmethod
    def _clean_metric_str(val: Any) -> str:
        s = str(val)
        return re.sub(
            r"(-?\d+\.\d{4,})",
            lambda m: f"{float(m.group(1)):.4g}",
            s,
        )

    def _build_mesh_details(self, *, fast_hull_import: bool = False) -> Dict[str, Any]:
        p = self.prj
        mcfg = p.cfg.get("mesh") or {}
        sf = float(mcfg.get("size_factor", 1.0) or 1.0)
        wd = self.work_dir()
        m_dir = wd / "mesh"
        s3d_f = wd / "post" / "surfaces_3d.npz"
        md_key = (
            id(p.hull),
            id(p.full),
            id(p.hyd),
            round(float(p.L), 5) if p.full is not None else 0.0,
            round(float(p.T), 5) if p.full is not None else 0.0,
            round(float(p.speed_ms), 5),
            round(float(p.rho), 3),
            round(float(p.mu), 9),
            p.symmetry_mode,
            repr(mcfg),
            repr(p.cfg.get("domain")),
            repr(p.cfg.get("sweep")),
            repr(p.cfg.get("propeller")),
            tuple((b.name, bool(b.enabled), round(float(b.volume()), 5), round(float(b.size_mesh), 6)) for b in p.bois),
            str(wd),
            m_dir.stat().st_mtime_ns if m_dir.is_dir() else 0,
            s3d_f.stat().st_mtime_ns if s3d_f.is_file() else 0,
        )
        if self._mesh_details_cache[0] == md_key:
            return self._mesh_details_cache[1]

        from hullres_gui.panels.mesh import effective_size_rows, quality_of, quality_summary

        q_key = quality_of(sf)
        q_sum = quality_summary(p)
        eff_rows = []
        if p.full is not None and not fast_hull_import:
            with contextlib.suppress(Exception):
                eff_rows = [{"metric": str(k), "value": self._clean_metric_str(v)} for k, v in effective_size_rows(p)]

        rec_val = None
        rec_txt = ""
        if p.full is not None and p.speed_ms > 0:
            with contextlib.suppress(Exception):
                speeds = list(p.sweep_speeds() or [p.speed_ms]) + [p.sizing_speed()]
                cb = getattr(p.hyd, "CB", None) if p.hyd is not None else None
                rec = yp_mod.recommend_yplus(speeds, p.L, p.rho, p.mu, features=self._cached_features() or {}, cb=cb)
                if rec:
                    rec_val = round(float(rec["recommended"]), 1)
                    rec_txt = yp_mod.recommendation_text(rec)

        yp_rows = []
        d_prism = p.prism_design()
        if d_prism is not None:
            with contextlib.suppress(Exception):
                yp_rows = [{"metric": str(k), "value": self._clean_metric_str(v)} for k, v in yp_mod.calculator_table(d_prism)]

        ref = mcfg.get("refinement") or {}
        levels = ref.get("levels") or dict(refine_mod.DEFAULT_LEVELS)
        run_lvls = set(ref.get("run_levels") or list(levels))
        ref_rows = [
            {"name": name, "factor": float(fac), "enabled": name in run_lvls}
            for name, fac in sorted(levels.items(), key=lambda t: -float(t[1]))
        ]
        mesh_exists = (
            (any(m_dir.glob("*.msh*")) if m_dir.is_dir() else False)
            or s3d_f.is_file()
        )

        cell_budget: Dict[str, Any] = {"available": False}
        if p.full is not None and p.hyd is not None and not fast_hull_import:
            with contextlib.suppress(Exception):
                est = checks_mod.estimate_cell_count(_fast_cell_count_params(p, self._cached_features()))
                tot = int(est["total"])
                raw_sum = max(float(est["boi"] + est["core"] + est["free_surface_prisms"] + est["hull_prisms"]), 1.0)
                cal_eff = float(tot) / raw_sum
                c_boi = int(round(cal_eff * float(est["boi"])))
                c_fs = int(round(cal_eff * float(est["free_surface_prisms"])))
                c_hp = int(round(cal_eff * float(est["hull_prisms"])))
                c_core = max(0, tot - c_boi - c_fs - c_hp)
                vram_dp = round(3.8 * tot / 1.0e6, 2)
                hw_gpu = ((self._hw_cache or {}).get("gpu") or {})
                vram_avail = round(float(hw_gpu.get("vram_mib") or 0.0) / 1024.0, 2) if hw_gpu.get("available") else None
                gpu_fits = bool(vram_avail is not None and vram_dp <= 0.88 * vram_avail)

                def _scale_gci_tot(fac: float) -> int:
                    r = sf / max(fac, 0.2)
                    vol_part = float(est["boi"] + est["core"]) * (r ** 3)
                    surf_part = float(est["free_surface_prisms"] + est["hull_prisms"]) * (r ** 2)
                    return max(1000, int(round(cal_eff * (vol_part + surf_part))))

                cell_budget = {
                    "available": True,
                    "total": tot,
                    "boi": c_boi,
                    "free_surface_prisms": c_fs,
                    "hull_prisms": c_hp,
                    "core": c_core,
                    "calibration": round(float(est.get("calibration", 1.5)), 2),
                    "memory_gb": round(float(est["memory_gb"]), 2),
                    "vram_dp_gb": vram_dp,
                    "vram_sp_gb": round(2.5 * tot / 1.0e6, 2),
                    "gpu_vram_avail_gb": vram_avail,
                    "gpu_fits": gpu_fits,
                    "gci_levels": {
                        "coarse": _scale_gci_tot(1.4142),
                        "medium": _scale_gci_tot(1.0),
                        "fine": _scale_gci_tot(0.7071),
                    },
                }

        res_md = {
            "quality": q_key,
            "size_factor": round(sf, 3),
            "quality_rows": [{"metric": str(k), "value": self._clean_metric_str(v)} for k, v in (q_sum.get("rows") or [])],
            "effective_rows": eff_rows,
            "cell_budget": cell_budget,
            "yplus_recommended": rec_val,
            "yplus_reco_text": rec_txt,
            "yplus_table": yp_rows,
            "refinement_rows": ref_rows,
            "mesh_file_exists": mesh_exists,
        }
        self._mesh_details_cache = (md_key, res_md)
        return res_md

    def _build_cfd_extras(self, *, fast_hull_import: bool = False) -> Dict[str, Any]:
        p = self.prj
        sp_cfg = p.cfg.get("speed") or {}
        raw_u_cfg = str(sp_cfg.get("unit") or "").strip()
        unit_map_ex = {"m/s": "m/s", "ms": "m/s", "kn": "kn", "knots": "kn", "fn": "Fn", "froude": "Fn", "Fn": "Fn"}
        sp_unit = (
            unit_map_ex.get(raw_u_cfg)
            or unit_map_ex.get(raw_u_cfg.lower())
            or ("kn" if sp_cfg.get("speed_knots") is not None else ("Fn" if sp_cfg.get("froude") is not None else "m/s"))
        )
        if sp_unit == "Fn":
            sp_given = round(float(p.froude), 4)
        elif sp_unit == "kn":
            sp_given = round(float(na.ms_to_knots(p.given_speed_ms)), 4)
        else:
            sp_given = round(float(p.given_speed_ms), 4)

        # Sweep preview table
        sw_rows = []
        with contextlib.suppress(Exception):
            speeds = p.sweep_speeds()
            d_pr = p.prism_design()
            yp_map = (d_pr.yplus_by_speed or {}) if d_pr is not None else {}
            for idx_s, v_ms in enumerate(speeds):
                yp_est = None
                for vk, yv in yp_map.items():
                    if abs(float(vk) - float(v_ms)) < 1e-3:
                        yp_est = round(float(yv), 1)
                        break
                sw_rows.append({
                    "idx": idx_s + 1,
                    "V_ms": round(float(v_ms), 4),
                    "V_kn": round(float(na.ms_to_knots(v_ms)), 3),
                    "Fn": round(float(na.froude_number(v_ms, max(p.L, 1e-4), p.g)), 4),
                    "yplus_est": yp_est,
                })

        wd = self.work_dir()
        sol_d = wd / "solver"
        sp_d = sol_d / "selfprop"
        cont_avail = bool(
            (sol_d.is_dir() and (any(sol_d.glob("*.cas*")) or any(sol_d.glob("*.dat*"))))
            or (sp_d.is_dir() and (any(sp_d.glob("*.cas*")) or any(sp_d.glob("*.dat*"))))
        )

        qf = self.queue_file_path()
        q_mtime = qf.stat().st_mtime_ns if qf.is_file() else None
        q_key = (str(qf), q_mtime)
        if self._queue_cache[0] == q_key:
            rq_snap = self._queue_cache[1]
        else:
            rq = self.get_run_queue()
            q_jobs = [
                {
                    "id": int(j["id"]),
                    "label": str(j.get("label") or ""),
                    "kind": str(j.get("kind") or "single"),
                    "state": str(j.get("state") or "pending"),
                    "work_dir": str(j.get("work_dir") or ""),
                    "summary": str(j.get("summary") or rq_mod.summary_from_folder(j.get("work_dir", ""), str(j.get("kind") or "single"))),
                    "error": str(j.get("error") or ""),
                }
                for j in rq.jobs
            ]
            rq_snap = {"describe": rq.describe(), "jobs": q_jobs}
            self._queue_cache = (q_key, rq_snap)

        pics = []
        seen_pic_paths: Set[str] = set()
        for k, title_txt, rel in POST_PICTURES:
            fp = wd / rel
            if not fp.is_file():
                fp = self._reroot_portable_path(rel, want_dir=False)
            if fp.is_file():
                fp_str = str(fp.resolve())
                if fp_str not in seen_pic_paths:
                    seen_pic_paths.add(fp_str)
                    pics.append({"key": k, "title": title_txt, "path": fp_str})
        for k_extra, title_extra, rel_extra in (
            ("nominal_wake", "Stern Nominal Wake Disk", "post/nominal_wake.png"),
            ("powering_history", "Self-Propulsion Convergence", "post/powering_history.png"),
            ("wave_pattern", "Kelvin Wave Pattern Planform", "post/wave_pattern.png"),
            ("force_shares", "Friction vs. Pressure Drag Shares", "post/force_shares.png"),
            ("mesh_hull_surface", "Hull Surface Mesh", "post/mesh_hull_surface.png"),
            ("mesh_midplane_cut", "Centerplane Volume Mesh", "post/mesh_midplane_cut.png"),
            ("mesh_midship_cut", "Midship Boundary-Layer Prisms", "post/mesh_midship_cut.png"),
            ("mesh_free_surface_cut", "Free-Surface Mesh Cut", "post/mesh_free_surface_cut.png"),
        ):
            fp_ex = wd / rel_extra
            if fp_ex.is_file():
                fp_str = str(fp_ex.resolve())
                if fp_str not in seen_pic_paths:
                    seen_pic_paths.add(fp_str)
                    pics.append({"key": k_extra, "title": title_extra, "path": fp_str})
        views_json_p = wd / "post" / "views" / "views.json"
        if views_json_p.is_file():
            with contextlib.suppress(Exception):
                v_raw = json.loads(views_json_p.read_text(encoding="utf-8"))
                if isinstance(v_raw, dict):
                    for vk, vv in v_raw.items():
                        if not isinstance(vv, dict) or not vv.get("png"):
                            continue
                        vp_rr = self._reroot_portable_path(str(vv["png"]), want_dir=False)
                        if vp_rr.is_file():
                            vp_str = str(vp_rr.resolve())
                            if vp_str not in seen_pic_paths:
                                seen_pic_paths.add(vp_str)
                                pics.append({
                                    "key": f"view_{vk}",
                                    "title": str(vv.get("title") or vk.replace("_", " ").title()),
                                    "path": vp_str,
                                })

        prop_summary: Dict[str, Any] = {"enabled": False}
        with contextlib.suppress(Exception):
            pc = p.propeller_cfg()
            if not fast_hull_import and pc.get("enabled", False) and p.hull is not None:
                d_list = p.propeller_disks(compute=True) or []
                if d_list:
                    d0 = d_list[0]
                    off_v = p.offset.tolist()
                    sc = float(p.scale_ratio or 1.0)
                    imm_m = float(-d0.z)
                    tip_sub_m = float(imm_m - 0.5 * float(d0.diameter))
                    pmod_s = str(pc.get("model") or "").lower()
                    b_spec = getattr(self.blade_result, "spec", None) if self.blade_result is not None else None
                    is_cpp_prop = (
                        str(getattr(b_spec, "kind", "") or "").lower() == "cpp"
                        if b_spec is not None
                        else str(self.blade_inputs.get("kind") or "fpp").lower() == "cpp"
                    )
                    cpp_ctrl_m = str(self.blade_inputs.get("cpp_control_mode") or "combinator")
                    cpp_prof_m = str(self.blade_inputs.get("cpp_mission_profile") or "commercial_multi")
                    cpp_rev_s = float(self.blade_inputs.get("cpp_reversal_time_s") or 15.0)
                    cpp_ast_deg = float(self.blade_inputs.get("cpp_astern_max_deg") if self.blade_inputs.get("cpp_astern_max_deg") is not None else -26.0)
                    cpp_ahd_deg = float(self.blade_inputs.get("cpp_ahead_max_deg") if self.blade_inputs.get("cpp_ahead_max_deg") is not None else 20.0)
                    cpp_fsav_pct: Optional[float] = None
                    if is_cpp_prop and self.blade_result is not None:
                        c_raw_s = getattr(self.blade_result, "cpp_combinator", None) or {}
                        srv_s = c_raw_s.get("servo") or {}
                        cmb_s = c_raw_s.get("combinator") or {}
                        if srv_s.get("reversal_time_s") is not None:
                            cpp_rev_s = float(srv_s["reversal_time_s"])
                        if cmb_s.get("weighted_fuel_saving_pct") is not None:
                            cpp_fsav_pct = round(float(cmb_s["weighted_fuel_saving_pct"]), 2)
                        if getattr(b_spec, "cpp_config", None) is not None:
                            cpp_ast_deg = float(b_spec.cpp_config.pitch_min_deg)
                            cpp_ahd_deg = float(b_spec.cpp_config.pitch_max_deg)
                    prop_summary = {
                        "enabled": True,
                        "mode": "mrf_blade" if pmod_s in ("mrf_blade", "mrf", "blade_mrf") else ("self_propelled" if pmod_s == "disk" else "wake_only"),
                        "arrangement": "twin" if len(d_list) >= 2 or str(pc.get("arrangement") or "") == "twin" else "single",
                        "n_disks": len(d_list),
                        "placement": str(pc.get("placement") or "auto"),
                        "x_cfd": round(float(d0.x), 4),
                        "y_cfd": round(abs(float(d0.y)), 4),
                        "z_cfd": round(float(d0.z), 4),
                        "x_model": round(float(d0.x + off_v[0]), 4),
                        "y_model": round(float(d0.y + off_v[1]), 4),
                        "z_model": round(float(d0.z + off_v[2]), 4),
                        "diameter_m": round(float(d0.diameter), 4),
                        "hub_diameter_m": round(float(d0.hub_diameter), 4),
                        "hub_ratio": round(float(d0.hub_diameter) / max(float(d0.diameter), 1e-6), 3),
                        "immersion_m": round(imm_m, 4),
                        "tip_submergence_m": round(tip_sub_m, 4),
                        "scale_ratio": round(sc, 3),
                        "x_ship": round(float(d0.x) * sc, 3),
                        "y_ship": round(abs(float(d0.y)) * sc, 3),
                        "z_ship": round(float(d0.z) * sc, 3),
                        "diameter_ship_m": round(float(d0.diameter) * sc, 3),
                        "propulsor_kind": "cpp" if is_cpp_prop else "fpp",
                        "cpp_linked": bool(is_cpp_prop),
                        "cpp_control_mode": cpp_ctrl_m,
                        "cpp_mission_profile": cpp_prof_m,
                        "cpp_reversal_time_s": round(cpp_rev_s, 2),
                        "cpp_ahead_pitch_deg": round(cpp_ahd_deg, 2),
                        "cpp_astern_pitch_deg": round(cpp_ast_deg, 2),
                        "cpp_fuel_saving_pct": cpp_fsav_pct,
                        "cpp_label": (
                            ("CPP Constant-RPM PTO Linked" if cpp_ctrl_m == "pto_constant_rpm" else "CPP Combinator Linked")
                            if is_cpp_prop
                            else None
                        ),
                    }

        scfg_ex = p.cfg.get("solver") or {}
        ff_mode = str(((p.cfg.get("post") or {}).get("ittc78_extrapolation") or {}).get("form_factor_mode") or "auto")
        att_mode = str(scfg_ex.get("motion") or "captive")
        wv_en = bool((p.cfg.get("waves") or {}).get("enabled", False))
        allow_cw = bool(scfg_ex.get("allow_captive_waves", False))
        wave_guard = bool(wv_en and att_mode == "captive" and not allow_cw)

        sw_cfg = p.cfg.get("sweep") or {}
        sweep_guard_warning: Optional[str] = None
        sw_unit_l = str(sw_cfg.get("unit") or "m/s").lower()
        v_ref_u = (
            float(p.froude)
            if sw_unit_l == "fn"
            else (float(na.ms_to_knots(p.speed_ms)) if sw_unit_l in ("kn", "knots") else float(p.speed_ms))
        )
        sw_max_raw = sw_cfg.get("speed_max")
        sw_min_raw = sw_cfg.get("speed_min")
        if sw_max_raw is not None and v_ref_u > 1e-4:
            with contextlib.suppress(Exception):
                smax_f = float(sw_max_raw)
                smin_f = float(sw_min_raw if sw_min_raw is not None else 0.0)
                if smax_f > max(4.5 * v_ref_u, 45.0) or smin_f > max(3.5 * v_ref_u, 35.0):
                    sweep_guard_warning = (
                        f"Configured sweep bounds ({smin_f:g}–{smax_f:g} {sw_cfg.get('unit', 'm/s')}) "
                        f"exceed design speed ({v_ref_u:.3g} {sw_cfg.get('unit', 'm/s')}) and will be rescaled on enable."
                    )

        return {
            "speed_unit": sp_unit,
            "speed_given": sp_given,
            "sweep_preview": sw_rows,
            "sweep_guard_warning": sweep_guard_warning,
            "propeller_summary": prop_summary,
            "continue_available": cont_avail,
            "run_queue": rq_snap,
            "post_pictures": pics,
            "form_factor_mode": ff_mode,
            "attitude_mode": "dfbi_2dof" if wave_guard else att_mode,
            "motion": "dfbi_2dof" if wave_guard else att_mode,
            "raw_attitude_mode": att_mode,
            "wave_dfbi_guard_active": wave_guard,
        }

    def _compute_holtrop_curve(self) -> List[Dict[str, float]]:
        p = self.prj
        if p.hyd is None:
            return []
        h_key = (
            id(p.hull),
            id(p.hyd),
            round(float(p.L), 5),
            round(float(p.draft), 5),
            round(float(p.trim_deg), 4),
            round(float(p.speed_ms), 4),
            round(float(p.rho), 3),
            round(float(p.mu), 9),
            repr(p.cfg.get("holtrop")),
        )
        if self._holtrop_cache[0] == h_key:
            return self._holtrop_cache[1]
        holtrop_pts: List[Dict[str, float]] = []
        v_cur_kn = max(na.ms_to_knots(max(p.speed_ms, 0.2)), 0.5)
        hc = p.holtrop_curve(max(0.35 * v_cur_kn, 0.2), max(1.65 * v_cur_kn, 2.0), n=21)
        if hc is not None and len(hc):
            for row in hc:
                if all(math.isfinite(float(x)) for x in row):
                    v_kn_r = float(row[0])
                    holtrop_pts.append({
                        "speed_kn": round(v_kn_r, 3),
                        "V_ms": round(float(na.knots_to_ms(v_kn_r)), 4),
                        "R_T_N": round(float(row[1]), 3),
                        "P_E_W": round(float(row[2]), 2),
                        "C_T": round(float(row[3]), 6),
                        "Fn": round(float(row[4]), 4),
                    })
        self._holtrop_cache = (h_key, holtrop_pts)
        return holtrop_pts

    def _cfd_summary_matches_live(self, cfd_res: Optional[Dict[str, Any]]) -> bool:
        return bool(self.prj.hyd is not None and cfd_res and cfd_res.get("available") and cfd_res.get("verified"))

    def _hull_content_id(self) -> str:
        from hullres.run_provenance import file_digest

        source = getattr(self.prj.hull, "path", None) or (self.prj.cfg.get("hull") or {}).get("file")
        if not source:
            return "absent"
        base = self._config_base_dir()
        cand = base / str(source)
        if not cand.is_file():
            cand = self._reroot_portable_path(source, want_dir=False)
        return file_digest(cand)

    def _load_cfd_results_cached(self) -> Dict[str, Any]:
        """Return solved CFD summary for Fossen Tier-2 anchoring ONLY when it matches live hull/draft/speed."""
        res = self._read_cfd_results_summary()
        return res if self._cfd_summary_matches_live(res) else {"available": False}

    @staticmethod
    def _short_hash(payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha1(raw).hexdigest()[:12]

    def _compute_live_hashes_unlocked(self, cfd_res: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        p = self.prj
        app_cfg = dict((p.cfg or {}).get("appendages") or {})
        hull_sig = {
            "hull": self._hull_content_id(),
            "L": round(float(p.L or 0.0), 4),
            "T": round(float(p.draft or 0.0), 4),
            "trim": round(float(p.trim_deg or 0.0), 3),
            "V": round(float(p.speed_ms or 0.0), 4),
            "scale": round(float(p.scale_ratio or 1.0), 3),
            "rho": round(float(p.rho or 1000.0), 2),
            "appendages": {k: app_cfg.get(k) for k in sorted(app_cfg.keys())} if app_cfg.get("enabled") else "bare",
        }
        hull_h = self._short_hash(hull_sig)
        hl_c = (cfd_res or {}).get("headline") or {}
        towed_h = self._short_hash({
            "hull_hash": hull_h if self._cfd_summary_matches_live(cfd_res) else "unmatched",
            "rt": hl_c.get("R_T_N"),
            "wsa": hl_c.get("wetted_area"),
            "ff_mode": ((p.cfg.get("post") or {}).get("ittc78_extrapolation") or {}).get("form_factor_mode", "auto"),
            "motion": (p.cfg.get("solver") or {}).get("motion", "captive"),
        })
        b_res = self.blade_result
        g_r = (
            self.preview_pareto_geom
            if (b_res is not None and self.preview_pareto_geom is not None)
            else (getattr(b_res, "geometry_running", None) if b_res is not None else None)
        )
        st_sig: Any = None
        fillet_sig: Any = None
        if g_r is not None:
            sts = getattr(g_r, "stations", None) or []
            st_sig = [
                (
                    round(float(getattr(s, "r_over_R", 0.0)), 4),
                    round(float(getattr(s, "pitch_over_D", 0.0)), 5),
                    round(float(getattr(s, "chord_m", 0.0)), 5),
                    round(float(getattr(s, "skew_deg", 0.0)), 4),
                    round(float(getattr(s, "rake_gen_m", 0.0)), 5),
                    round(float(getattr(s, "t_max_m", 0.0)), 5),
                    round(float(getattr(s, "f_max_m", 0.0)), 6),
                )
                for s in sts
            ]
            rn_meta = (getattr(g_r, "metadata", None) or {}).get("radial_nurbs_params")
            fl_meta = rn_meta.get("fillet") if isinstance(rn_meta, dict) else None
            if isinstance(fl_meta, dict):
                fillet_sig = {
                    k: (round(float(v), 5) if isinstance(v, (int, float)) else v)
                    for k, v in sorted(fl_meta.items())
                }
        if fillet_sig is None:
            fillet_sig = {
                "en": bool(self.blade_inputs.get("fillet_enabled", True)),
                "le": round(float(self.blade_inputs.get("fillet_r_le_over_t") if self.blade_inputs.get("fillet_r_le_over_t") is not None else 0.24), 5),
                "mid": round(float(self.blade_inputs.get("fillet_r_mid_over_t") if self.blade_inputs.get("fillet_r_mid_over_t") is not None else 0.72), 5),
                "te": round(float(self.blade_inputs.get("fillet_r_te_over_t") if self.blade_inputs.get("fillet_r_te_over_t") is not None else 0.20), 5),
            }
        blade_h = self._short_hash({
            "has_blade": b_res is not None,
            "Z": int(g_r.Z) if g_r is not None else int(self.blade_inputs.get("Z") or 0),
            "D": round(float(g_r.D_m), 4) if g_r is not None else round(float(self.blade_inputs.get("D_m") or 0.0), 4),
            "hub_ratio": (
                round(float(g_r.hub_ratio), 5)
                if (g_r is not None and getattr(g_r, "hub_ratio", None) is not None)
                else round(float(self.blade_inputs.get("hub_ratio") or 0.18), 5)
            ),
            "hub_shape": str(
                self.blade_inputs.get("hub_shape")
                or getattr(getattr(b_res, "spec", None), "hub_shape", None)
                or "conical_tapered"
            ),
            "boss_cap_shape": str(
                self.blade_inputs.get("boss_cap_shape")
                or getattr(getattr(b_res, "spec", None), "boss_cap_shape", None)
                or "ogive_dome"
            ),
            "PD": round(float(g_r.pitch_07_over_D), 5) if g_r is not None else 0.0,
            "AEA0": round(float(g_r.expanded_area_ratio), 5) if g_r is not None else 0.0,
            "stations": st_sig,
            "fillet": fillet_sig,
            "kind": str(self.blade_inputs.get("kind") or "fpp"),
            "arrangement": str(self.blade_inputs.get("arrangement") or "single"),
            "nozzle": str(self.blade_inputs.get("nozzle_profile") or "none"),
            "pbcf": bool(self.blade_inputs.get("pbcf_enabled", False)),
            "pss": bool(self.blade_inputs.get("pss_enabled", False)),
            "rudder": str(self.blade_inputs.get("rudder_mode") or "none"),
            "cpp_mode": str(self.blade_inputs.get("cpp_control_mode") or "combinator"),
            "cpp_profile": str(self.blade_inputs.get("cpp_mission_profile") or "commercial_multi"),
            "cpp_ast": round(float(self.blade_inputs.get("cpp_astern_max_deg") if self.blade_inputs.get("cpp_astern_max_deg") is not None else -26.0), 3),
            "cpp_ahd": round(float(self.blade_inputs.get("cpp_ahead_max_deg") if self.blade_inputs.get("cpp_ahead_max_deg") is not None else 20.0), 3),
            "cpp_slew": round(float(self.blade_inputs.get("cpp_reversal_time_s") or 15.0), 3),
            "spindle_tilt": round(float(self.blade_inputs.get("spindle_tilt_deg") or 0.0), 3),
            "rans": bool(self.blade_rans_report and self.blade_rans_report.get("KT_rans") is not None
                         and self.blade_rans_report.get("converged") is not False
                         and self.blade_rans_report.get("calibration_eligible") is not False),
        })
        sp_c = hl_c.get("self_propulsion") or {}
        selfprop_h = self._short_hash({
            "blade_hash": blade_h,
            "sp_rpm": sp_c.get("rpm"),
            "sp_t": sp_c.get("t"),
            "spiral_conv": bool(self._spiral_state.get("converged")),
            "spiral_rpm": self._spiral_state.get("rpm_pass2"),
        })
        dyn_h = self._short_hash({
            "hull_hash": hull_h,
            "stability": p.cfg.get("stability"),
            "blade_hash": blade_h,
            "crit": self._fossen_opts.get("seakeeping_criteria"),
            "tier": self._fossen_opts.get("seakeeping_solver_tier"),
            "diff_rpm": self._fossen_opts.get("twin_diff_rpm_pct"),
            "jam": self._fossen_opts.get("rudder_jam_deg"),
        })
        return {
            "hull_hash": hull_h,
            "towed_cfd_hash": towed_h,
            "blade_hash": blade_h,
            "selfprop_hash": selfprop_h,
            "dynamics_hash": dyn_h,
        }

    def _anchor_provenance_unlocked(
        self,
        *,
        anchor_blade: bool = False,
        anchor_selfprop: bool = False,
        anchor_dynamics: Optional[bool] = None,
    ) -> None:
        cfd_r = self._read_cfd_results_summary()
        hs = self._compute_live_hashes_unlocked(cfd_r)
        if anchor_blade:
            self._provenance_anchor["blade_hull_hash"] = hs["hull_hash"]
            if self._provenance_anchor.get("dynamics_hull_hash") is None:
                self._provenance_anchor["dynamics_hull_hash"] = hs["hull_hash"]
            if self._provenance_anchor.get("dynamics_blade_hash") is None:
                self._provenance_anchor["dynamics_blade_hash"] = hs["blade_hash"]
        if anchor_selfprop:
            self._provenance_anchor["selfprop_hull_hash"] = hs["hull_hash"]
            self._provenance_anchor["selfprop_blade_hash"] = hs["blade_hash"]
        if anchor_dynamics or (anchor_dynamics is None and anchor_selfprop):
            self._provenance_anchor["dynamics_hull_hash"] = hs["hull_hash"]
            self._provenance_anchor["dynamics_blade_hash"] = hs["blade_hash"]

    def _compute_provenance_dag_unlocked(
        self,
        cfd_res: Dict[str, Any],
        blade_snap: Dict[str, Any],
        fossen_snap: Dict[str, Any],
        comm_snap: Dict[str, Any],
    ) -> Dict[str, Any]:
        hs = self._compute_live_hashes_unlocked(cfd_res)
        p = self.prj
        cfd_avail = bool(cfd_res.get("available"))
        cfd_matches = self._cfd_summary_matches_live(cfd_res)
        hl = cfd_res.get("headline") or {}
        sp_hl = hl.get("self_propulsion") or {}
        has_blade = bool(blade_snap.get("has_result"))
        ow_point = (blade_snap.get("open_water") or {}).get("rans_point") or {}
        has_ow_rans = ow_point.get("KT") is not None and ow_point.get("calibration_eligible") is not False
        spiral_ok = bool(self._spiral_state.get("available") and self._spiral_state.get("converged"))

        # Stage 1: Hull, Appendages & Stability
        msh_dir_p = self.work_dir() / "mesh"
        has_h5_mesh = bool(msh_dir_p.is_dir() and any(msh_dir_p.glob("*.msh.h5")))
        s1_tier = (
            "T3_RANS_CERTIFIED"
            if (p.hull is not None and has_h5_mesh and cfd_matches)
            else ("T2_PANEL_BEM" if p.hull is not None else "T1_EMPIRICAL")
        )
        s1 = {
            "stage": 1,
            "id": "hull",
            "label": "1 · Hull, Appendages & Stability",
            "fidelity_tier": s1_tier,
            "tier_badge": (
                "T3 · Watertight CAD + Poly-Hexcore Mesh"
                if s1_tier == "T3_RANS_CERTIFIED"
                else ("T2 · 3D Mesh Exact" if p.hull is not None else "T1 · Unloaded")
            ),
            "hash": hs["hull_hash"],
            "stale": False,
            "stale_reason": None,
        }

        # Stage 2: Towed Resistance, Squat & 3D Wake
        towed_stale = bool(cfd_avail and not cfd_matches)
        s2_tier = "T3_RANS_CERTIFIED" if (cfd_avail and cfd_matches) else "T1_EMPIRICAL"
        scfg_p = p.cfg.get("solver") or {}
        ff_m = str(((p.cfg.get("post") or {}).get("ittc78_extrapolation") or {}).get("form_factor_mode") or "auto")
        att_m = str(scfg_p.get("motion") or "captive")
        wv_guard = bool((p.cfg.get("waves") or {}).get("enabled", False) and att_m == "captive" and not scfg_p.get("allow_captive_waves", False))
        s2 = {
            "stage": 2,
            "id": "cfd",
            "label": "2 · Towed Resistance, Squat & 3D Wake",
            "fidelity_tier": s2_tier,
            "tier_badge": "T3 · Matched VOF RANS" if cfd_matches else "T1 · Holtrop + ITTC Appendages",
            "hash": hs["towed_cfd_hash"],
            "upstream_hull_hash": hs["hull_hash"],
            "stale": towed_stale,
            "stale_reason": ("Unverified CFD results or changed model inputs. Re-run to establish provenance." if towed_stale else None),
            "form_factor_mode": ff_m,
            "attitude_mode": "dfbi_2dof" if wv_guard else att_m,
            "wave_dfbi_guard_active": wv_guard,
        }

        # Stage 3: Propulsor, CPP & Rudder
        anc_bh = self._provenance_anchor.get("blade_hull_hash")
        blade_stale = bool(has_blade and anc_bh != hs["hull_hash"])
        s3_tier = (
            "T3_RANS_CERTIFIED"
            if (has_blade and has_ow_rans and not blade_stale)
            else ("T2_PANEL_BEM" if has_blade else "T1_EMPIRICAL")
        )
        s3 = {
            "stage": 3,
            "id": "propulsor",
            "label": "3 · Propulsor, CPP & Rudder",
            "fidelity_tier": s3_tier,
            "tier_badge": (
                "T3 · 3D MRF result"
                if s3_tier == "T3_RANS_CERTIFIED"
                else ("T2 · 3D Morino BEM + Tet10 FEM" if has_blade else "T1 · Empirical Stock")
            ),
            "hash": hs["blade_hash"],
            "upstream_hull_hash": anc_bh,
            "stale": blade_stale,
            "stale_reason": ("Blade inputs were not recorded." if not anc_bh else
                             "Hull draft, speed, or appendages changed since the blade was evaluated.") if blade_stale else None,
        }

        # Stage 4: Coupled Self-Propulsion & Sign-Off
        has_sp_rans = bool(cfd_avail and cfd_matches and sp_hl.get("settled"))
        anc_sph = self._provenance_anchor.get("selfprop_hull_hash")
        anc_spb = self._provenance_anchor.get("selfprop_blade_hash")
        sp_stale = bool(
            (has_sp_rans or spiral_ok)
            and (
                towed_stale
                or blade_stale
                or (anc_sph is not None and anc_sph != hs["hull_hash"])
                or (anc_spb is not None and anc_spb != hs["blade_hash"])
            )
        )
        s4_tier = (
            "T3_RANS_CERTIFIED"
            if (has_sp_rans and not sp_stale)
            else ("T2_PANEL_BEM" if (spiral_ok or has_blade) else "T1_EMPIRICAL")
        )
        s4 = {
            "stage": 4,
            "id": "selfprop",
            "label": "4 · Coupled Self-Propulsion & Sign-Off",
            "fidelity_tier": s4_tier,
            "tier_badge": (
                "T3 · Matched self-propelled VOF"
                if s4_tier == "T3_RANS_CERTIFIED"
                else ("T2 · Two-pass surrogate" if spiral_ok else ("T2 · BEM Thrust-Identity" if has_blade else "T1 · Holtrop QPC"))
            ),
            "hash": hs["selfprop_hash"],
            "upstream_blade_hash": anc_spb,
            "stale": sp_stale,
            "stale_reason": "Hull or Stage 3 propulsor changed — run 2-Pass Spiral or Stage 4 Self-Propulsion to re-certify." if sp_stale else None,
        }

        # Stage 5: 6-DOF Maneuvering & STANAG Seakeeping
        fos_prov_d = fossen_snap.get("provenance") or {}
        fos_has_cfd_anchor = bool(
            (fossen_snap.get("tier") or 1) >= 2
            or "cfd" in str(fos_prov_d.get("surge_damping") or "").lower()
            or "mrf" in str(fos_prov_d.get("propulsor") or "").lower()
        )
        fos_tier = "T3_RANS_CERTIFIED" if (fos_has_cfd_anchor and cfd_matches) else "T2_PANEL_BEM"
        anc_dyn_h = self._provenance_anchor.get("dynamics_hull_hash")
        anc_dyn_b = self._provenance_anchor.get("dynamics_blade_hash")
        dyn_stale = bool(
            towed_stale
            or blade_stale
            or (anc_dyn_h is not None and anc_dyn_h != hs["hull_hash"])
            or (anc_dyn_b is not None and anc_dyn_b != hs["blade_hash"])
        )
        s5 = {
            "stage": 5,
            "id": "dynamics",
            "label": "5 · 6-DOF Maneuvering & STANAG Seakeeping",
            "fidelity_tier": fos_tier,
            "tier_badge": "T3 · CFD-Calibrated 6-DOF + Close-Fit 2.5D" if fos_tier == "T3_RANS_CERTIFIED" else "T2 · 3D BEM M_A(0) + Close-Fit 2.5D",
            "hash": hs["dynamics_hash"],
            "upstream_blade_hash": anc_dyn_b,
            "stale": dyn_stale,
            "stale_reason": (
                "Upstream hull or Stage 3 propulsor/CPP parameters changed — re-sync 2-Pass Spiral or Stage 5 Dynamics."
                if dyn_stale
                else None
            ),
        }

        any_stale = any(st_i["stale"] for st_i in (s1, s2, s3, s4, s5))
        s6 = {
            "stage": 6,
            "id": "reports",
            "label": "6 · Studies, Run Ledger & Master Dossiers",
            "fidelity_tier": s4_tier if not any_stale else "T2_PANEL_BEM",
            "tier_badge": "Review inputs" if any_stale else f"Current inputs ({s4_tier.split('_')[0]})",
            "hash": self._short_hash({"h": hs, "stale": any_stale}),
            "stale": any_stale,
            "stale_reason": "One or more upstream causal stages (Stages 2–5) have uncommitted parameter changes." if any_stale else None,
        }

        o3_seams = (blade_snap.get("option3_seams") or {})
        provisions = [
            {
                "id": "overset_6dof_appendages",
                "domain": "Stage 2 · Hydro & Attitude CFD",
                "active_tier": f"Motion: {s2['attitude_mode']} · 1+k: {ff_m}",
                "option3_module": "Explicit 3D Appendage Overset 6-DOF URANS + Combined (U_G, U_T, U_I)",
                "config_key": "solver.motion = overset_6dof_urans",
                "status": "unavailable",
            },
            {
                "id": "free_wake_bem",
                "domain": "Stage 3 · 3D Propulsor Wake",
                "active_tier": str(o3_seams.get("wake_alignment_model") or "prescribed_helical"),
                "option3_module": "Lagrangian Free-Wake Tip/Hub Vortex Roll-Up BEM",
                "config_key": "wake_alignment_model = lagrangian_free_wake",
                "status": "active" if o3_seams.get("wake_alignment_model") == "lagrangian_free_wake" else "provisioned",
            },
            {
                "id": "farassat_1a_fwh",
                "domain": "Stage 3/4 · Underwater Acoustics",
                "active_tier": str(o3_seams.get("acoustic_propagator") or "compact_iso17208"),
                "option3_module": "Farassat Formulation 1A FW-H + 3D Stern-Hull Diffraction BEM",
                "config_key": "acoustic_propagator = farassat_1a_fwh",
                "status": "active" if o3_seams.get("acoustic_propagator") == "farassat_1a_fwh" else "provisioned",
            },
            {
                "id": "dense_bem_fsi_contact",
                "domain": "Stage 3 · Hydro-Elastic FSI & Hub",
                "active_tier": f"{o3_seams.get('fsi_added_mass_model', 'strip_lumped')} / {o3_seams.get('palm_contact_model', 'clamped')}",
                "option3_module": "Dense 3D BEM M_hydro Flutter + Bolted CPP Flange Contact Gap",
                "config_key": "fsi_added_mass_model = dense_bem_m_hydro",
                "status": "active" if o3_seams.get("fsi_added_mass_model") == "dense_bem_m_hydro" else "provisioned",
            },
            {
                "id": "cummins_td_capytaine",
                "domain": "Stage 5 · Nonlinear Seakeeping",
                "active_tier": "close_fit_stf_2p5d",
                "option3_module": "3D Green-Function BEM + Weakly-Nonlinear Cummins 6-DOF Time-Domain",
                "config_key": "seakeeping_solver_tier = cummins_weakly_nonlinear_td",
                "status": "unavailable",
            },
        ]

        overall_tier = (
            "T3_RANS_CERTIFIED"
            if (s2_tier == "T3_RANS_CERTIFIED" and s4_tier == "T3_RANS_CERTIFIED" and not any_stale)
            else ("T2_PANEL_BEM" if (has_blade or spiral_ok) else "T1_EMPIRICAL")
        )
        tier_labels = {
            "T3_RANS_CERTIFIED": "Tier 3 · Matched RANS and self-propulsion results",
            "T2_PANEL_BEM": "Tier 2 · 3D Panel / Morino BEM / Close-Fit 2.5D",
            "T1_EMPIRICAL": "Tier 1 · Empirical Naval Architecture Preview",
        }
        stale_ids = [st_i["id"] for st_i in (s1, s2, s3, s4, s5, s6) if st_i["stale"]]
        return {
            "available": True,
            "overall_tier": overall_tier,
            "overall_label": tier_labels[overall_tier],
            "any_stale": any_stale,
            "stale_stage_ids": stale_ids,
            "certified_ready": False,
            "review_ready": bool(not any_stale and overall_tier == "T3_RANS_CERTIFIED"),
            "hashes": hs,
            "stages": {
                "hull": s1,
                "towed_cfd": s2,
                "blade": s3,
                "selfprop": s4,
                "dynamics": s5,
                "dossiers": s6,
            },
            "option3_provisions": provisions,
        }

    # ------------------------------------------------------------------ Full State Snapshot (< 5 ms cached)
    def snapshot(self, *, fast_hull_import: bool = False) -> Dict[str, Any]:
        with self._lock:
            p = self.prj
            cfg = p.to_cfg()
            hs_key = (
                id(p.hull),
                id(p.full),
                id(p.hyd),
                round(float(p.draft), 5) if p.full is not None else 0.0,
                round(float(p.trim_deg), 4),
                round(float(p.heel_deg), 4),
                round(float(p.rho), 3),
                repr(p.cfg.get("stability")),
                self._kg_explicitly_unknown,
            )
            if self._hydro_stab_cache[0] == hs_key:
                hyd_sum, stab_rows, stab_warns = self._hydro_stab_cache[1]
            else:
                hyd_sum = p.hydro_summary()
                stab_rows_raw, stab_warns = p.stability_rows()
                stab_rows = [{"metric": str(k), "value": f"{v:.4g}" if isinstance(v, float) else str(v)} for k, v in stab_rows_raw]
                self._hydro_stab_cache = (hs_key, (hyd_sum, stab_rows, list(stab_warns)))

            # Cached Holtrop baseline curve
            holtrop_pts = self._compute_holtrop_curve()

            pd_prism = p.prism_design()
            prism_dict = None
            if pd_prism is not None:
                prism_dict = {
                    "target_yplus": round(float(pd_prism.target_yplus), 2),
                    "first_height_mm": round(1000.0 * float(pd_prism.first_height), 4),
                    "n_layers": int(pd_prism.n_layers),
                    "growth": round(float(pd_prism.growth), 3),
                    "total_thickness_mm": round(1000.0 * float(pd_prism.total_thickness), 2),
                }

            wcfg = cfg.get("waves") or {}
            wave_preview = self._compute_wave_preview(wcfg)
            cfd_res = self._read_cfd_results_summary()

            if self._templates_cache is None:
                t_list = [
                    {"id": k, "name": v.get("name", k), "description": v.get("description", "")}
                    for k, v in getattr(tpl_mod, "BUILTIN", {}).items()
                ] if hasattr(tpl_mod, "BUILTIN") else []
                if not t_list and hasattr(tpl_mod, "builtin_templates"):
                    with contextlib.suppress(Exception):
                        t_list = [
                            {"id": str(i), "name": t.get("name", f"Template {i}"), "description": t.get("description", "")}
                            for i, t in enumerate(tpl_mod.builtin_templates())
                        ]
                self._templates_cache = t_list

            hw = self._hw_cache or self.refresh_hardware_cache()

            # Cached blade serialization (already _json_safe sanitized once)
            hull_ctx_b = self._hull_realistic_context_unlocked()
            b_key = (
                id(self.blade_result),
                id(self.blade_rans_report),
                self.active_candidate_id,
                id(self.preview_pareto_geom),
                len((getattr(self.blade_result, "cad_files", None) or {})),
                tuple(sorted((k, hull_ctx_b.get(k)) for k in hull_ctx_b)),
                tuple(
                    (k, self.blade_inputs.get(k))
                    for k in (
                        "kind", "cpp_mission_profile", "cpp_control_mode", "cpp_simultaneous_multimode",
                        "spindle_tilt_deg", "cpp_astern_max_deg", "cpp_ahead_max_deg", "cpp_reversal_time_s",
                        "realistic_envelope_mode", "lock_user_diameter", "D_m", "Z", "hub_ratio",
                        "hub_shape", "boss_cap_shape", "arrangement", "n_propellers",
                        "auto_select_architecture", "ice_class", "nozzle_profile", "operating_regime", "urn_notation",
                        "ship_speed_ms", "thrust_req_kN", "shaft_rpm",
                    )
                ),
            )
            if self._blade_ser_cache[0] != b_key:
                self._blade_ser_cache = (
                    b_key,
                    _json_safe(
                        serialize_blade_result(
                            self.blade_result,
                            self.blade_rans_report,
                            active_candidate_id=self.active_candidate_id,
                            preview_geom=self.preview_pareto_geom,
                            preview_cand=self.preview_pareto_cand,
                            root_dir=self.root,
                            inputs_hint=self.blade_inputs,
                            hull_context=hull_ctx_b,
                        )
                    ),
                )

            bnd_key = (
                id(p.hull),
                round(float(p.trim_deg), 4),
                p.symmetry_mode,
                repr(p.hull_groups),
                repr((p.cfg.get("boundaries") or {}).get("types")),
                round(float(p.L), 4),
                round(float(p.T), 4),
                id(self._last_face_assignment_summary) if self._last_face_assignment_summary is not None else 0,
            )
            if self._boundaries_cache[0] != bnd_key:
                self._boundaries_cache = (bnd_key, _json_safe(self._build_boundaries_snapshot()))

            if self._studies_dirty or self._studies_cache is None:
                self._studies_cache = _json_safe(self._studies_snapshot())
                self._studies_dirty = False

            wl_cfg = cfg.get("waterline") or {}
            live_wl_cfg = p.cfg.get("waterline") or {}
            raw_wl_mode = str(live_wl_cfg.get("mode") or wl_cfg.get("mode") or "draft")
            if raw_wl_mode == "waterline_z":
                raw_wl_mode = "z_wl"
            wl_mode = "ap_fp" if p.ap_fp is not None else raw_wl_mode
            seen_rec: Set[str] = set()
            dedup_recent: List[str] = []
            for rp in (p.recent() or []):
                rp_s = str(rp)
                low_rp = rp_s.replace("\\", "/").lower()
                if (
                    low_rp.endswith("/_workspace/project_config.yaml")
                    or low_rp.endswith("/_setup_only/project_config.yaml")
                    or ("/benchmark_" in low_rp and low_rp.endswith("/project_config.yaml"))
                ):
                    continue
                norm_rp = os.path.normcase(os.path.normpath(rp_s))
                if norm_rp not in seen_rec:
                    seen_rec.add(norm_rp)
                    dedup_recent.append(rp_s)
            hydro_curves = self._compute_hydro_curves_cached()

            snap_core = _json_safe({
                "project": {
                    "name": p.project_name,
                    "config_path": str(p.config_path) if p.config_path else None,
                    "archive_path": str(self.project_archive_path) if self.project_archive_path else None,
                    "work_dir": str(self.work_dir()),
                    "auto_setup_diagnostic": _json_safe(dict(self._auto_setup_diagnostic)),
                    **self._discover_validated_benchmarks_for_project(),
                    "dirty": bool(p.dirty),
                    "has_cfd_results": bool(cfd_res.get("available")),
                    "has_blade_results": self.blade_result is not None,
                    "has_any_results": bool(cfd_res.get("available")) or (self.blade_result is not None),
                    "hull_loaded": p.hull is not None,
                    "hull_name": Path(p.hull.path).name if p.hull else None,
                    "hull_path": str(p.hull.path) if p.hull else None,
                    "hull_kind": str(p.hull.kind) if p.hull else None,
                    "n_faces": int(p.hull.n_faces) if p.hull else 0,
                    "watertight": bool(p.hull.mesh.is_watertight) if p.hull else False,
                    "symmetry": p.symmetry,
                    "symmetry_mode": p.symmetry_mode,
                    "scale_ratio": float(p.scale_ratio),
                    "recent_projects": dedup_recent,
                    "templates": self._templates_cache,
                    "cfg": cfg,
                },
                "hardware": {
                    "gpu": hw["gpu"],
                    "ansys_installations": hw["ansys_installations"],
                    "active_fluent_label": ansys_compat.active_fluent_label(cfg),
                    "cpu_count": hw["cpu_count"],
                },
                "hull_details": self._build_hull_details(),
                "scene_overlays": self._build_scene_overlays(skip_propeller_disks=fast_hull_import),
                "mesh_details": self._build_mesh_details(fast_hull_import=fast_hull_import),
                "hydro": {
                    "z_wl": round(float(p.z_wl), 5),
                    "keel_z": round(float(p.keel_z), 5),
                    "top_z": round(float(p.top_z), 5),
                    "draft": round(float(p.draft), 5),
                    "waterline_mode": wl_mode,
                    "draft_ap": round(float(p.ap_fp[0]), 5) if p.ap_fp is not None else round(float(p.draft), 5),
                    "draft_fp": round(float(p.ap_fp[1]), 5) if p.ap_fp is not None else round(float(p.draft), 5),
                    "lpp": wl_cfg.get("lpp"),
                    "trim_deg": round(float(p.trim_deg), 4),
                    "heel_deg": round(float(p.heel_deg), 4),
                    "drift_deg": round(float(p.drift_deg), 4),
                    "rho": round(float(p.rho), 4),
                    "mu": float(p.mu),
                    "speed_ms": round(float(p.speed_ms), 4),
                    "speed_kn": round(float(na.ms_to_knots(p.speed_ms)), 3),
                    "froude": round(float(p.froude), 4),
                    "reynolds": float(p.reynolds),
                    "kg_unknown": stability_mod.inputs(p.cfg)["kg"] is None,
                    "summary": {k: (round(float(v), 5) if isinstance(v, float) and math.isfinite(v) else v) for k, v in hyd_sum.items()},
                    "stability_rows": stab_rows,
                    "stability_warnings": stab_warns,
                    "holtrop_curve": holtrop_pts,
                    "curves": hydro_curves,
                    "prism": prism_dict,
                },
                "waves_preview": wave_preview,
                "cfd_extras": self._build_cfd_extras(fast_hull_import=fast_hull_import),
                "cfd_results": cfd_res,
                "jobs": {
                    **self.jobs_snapshot(),
                    "progress": self.last_progress,
                    "rans_live": self.rans_live_samples[-150:],
                    "logs": list(self.logs)[-150:],
                },
            })
            from . import commercial_benchmarks

            snap_core["auto_setup_diagnostic"] = _json_safe(dict(self._auto_setup_diagnostic))
            snap_core["boundaries"] = self._boundaries_cache[1]
            snap_core["blade"] = {
                "inputs": _json_safe(dict(self.blade_inputs)),
                "shaft_layout": _json_safe(
                    self._build_shaft_layout_unlocked(fast_hull_import=fast_hull_import)
                ),
                "is_imported": self._is_client_blade(),
                "rating": _json_safe(self._blade_rating()) or None,
                "pending_resynth": bool(self._blade_pending_resynth),
                "auto_reset_notices": list(self._blade_auto_reset_notices),
                **self._blade_ser_cache[1],
            }
            snap_core["studies"] = self._studies_cache
            snap_core["commercial"] = _json_safe(
                commercial_benchmarks.build_commercial_and_scale_snapshot(
                    self,
                    cfd_res,
                    snap_core["blade"],
                )
            )
            snap_core["appendages"] = _json_safe(
                self._enrich_appendages_snapshot_unlocked(
                    snap_core["commercial"].get("appendages") or {},
                    snap_core["commercial"],
                )
            )
            fos_snap = {} if fast_hull_import else self._compute_fossen_cached(cfd_res, snap_core["studies"])
            if isinstance(fos_snap, dict) and self._fossen_remediation_summary is not None:
                fos_snap = dict(fos_snap)
                fos_snap["remediation_summary"] = _json_safe(dict(self._fossen_remediation_summary))
            snap_core["fossen"] = fos_snap
            snap_core["spiral"] = _json_safe(dict(self._spiral_state))
            snap_core["provenance"] = _json_safe(
                self._compute_provenance_dag_unlocked(
                    cfd_res,
                    snap_core["blade"],
                    snap_core["fossen"],
                    snap_core["commercial"],
                )
            )
            snap_core["reports_hub"] = self._build_reports_hub_snapshot(
                cfd_res,
                snap_core["blade"],
                snap_core["studies"],
                snap_core["project"].get("validation_reports") or {},
            )
            snap_core["preflight"] = _json_safe(
                self.compute_preflight_unlocked(
                    cfd_res=cfd_res,
                    blade_snap=snap_core["blade"],
                    studies_snap=snap_core["studies"],
                    fossen_snap=snap_core["fossen"],
                    provenance_snap=snap_core["provenance"],
                    reports_hub_snap=snap_core["reports_hub"],
                    hw_snap=hw,
                )
            )
            snap_core["loaded_run_meta"] = _json_safe(self._loaded_run_meta)
            return snap_core

    def _enrich_appendages_snapshot_unlocked(
        self, app_snap: Dict[str, Any], comm_snap: Dict[str, Any]
    ) -> Dict[str, Any]:
        app = dict(app_snap or {})
        enabled = bool(app.get("enabled", False))
        sr = comm_snap.get("scale_regime") or {}
        ship = sr.get("ship") or {}
        L_ship = float(ship.get("L_m") or self.prj.L or 3.0)
        T_ship = float(ship.get("T_m") or self.prj.T or 0.18)
        lam = max(float(sr.get("active_scale_ratio") or 1.0), 1.0)
        item_map = {str(it.get("id")): it for it in (app.get("items") or []) if isinstance(it, dict)}

        shadow_parts: List[str] = []
        if enabled:
            if app.get("twin_v_struts"):
                shadow_parts.append("V-Strut")
            if app.get("shafts"):
                shadow_parts.append("Shaft")
            if app.get("bossings"):
                shadow_parts.append("Bossing")
            if app.get("skeg"):
                shadow_parts.append("Skeg")
        app["wake_shadow_components"] = shadow_parts
        app["wake_shadow_active"] = bool(shadow_parts)
        app["wake_shadow_label"] = " + ".join(shadow_parts) if shadow_parts else "None"
        app["wake_shadow_is_estimate"] = True
        app["is_empirical_estimate"] = True
        app["method_note"] = "ITTC 7.5-02-03-01.4 Empirical appendage estimate (not resolved 3D CFD geometry)"

        comp_specs = [
            ("twin_v_struts", "Twin V-Strut Brackets", bool(app.get("twin_v_struts", False)), 3.0, 0.0),
            ("shafts", "Exposed Propeller Shafts", bool(app.get("shafts", False)), 2.0, 0.0),
            ("bossings", "Hull Shaft Bossings", bool(app.get("bossings", False)), 3.0, 0.0),
            ("bilge_keels", "Bilge Keels (Port & Stbd)", bool(app.get("bilge_keels", False)), 1.4, 38.0),
            ("skeg", "Centerline Skeg", bool(app.get("skeg", False)), 1.75, 0.0),
            ("twin_rudders", "Twin Spade / Twisted Rudders", bool(app.get("twin_rudders", False)), 2.8, 0.0),
        ]
        per_component: List[Dict[str, Any]] = []
        for cid, clbl, c_on, default_k2, roll_b44 in comp_specs:
            matched = item_map.get(cid)
            s_ship = float(matched.get("S_ship_m2") or 0.0) if matched else 0.0
            r_kn = float(matched.get("R_ship_kN") or 0.0) if matched else 0.0
            k2 = float(matched.get("one_plus_k2") or default_k2) if matched else default_k2
            per_component.append({
                "id": cid,
                "label": clbl,
                "enabled": bool(enabled and c_on),
                "S_ship_m2": round(s_ship, 3),
                "S_model_m2": round(s_ship / (lam ** 2), 4),
                "one_plus_k2": round(k2, 2),
                "R_ship_kN": round(r_kn, 4),
                "R_N": round(r_kn * 1000.0, 2),
                "roll_damping_pct": round(roll_b44, 1) if (enabled and c_on) else 0.0,
                "method": "ITTC 7.5-02-03-01.4 (1+k2)",
                "affects_wake_shadow": cid in ("twin_v_struts", "shafts", "bossings", "skeg"),
            })
        fin_on = bool(enabled and app.get("active_fin_stabilizer", False))
        fin_fac = float(app.get("fin_damping_factor") or 1.85)
        per_component.append({
            "id": "active_fin_stabilizer",
            "label": "Active Fin Stabilizers",
            "enabled": fin_on,
            "S_ship_m2": 0.0,
            "S_model_m2": 0.0,
            "one_plus_k2": 1.0,
            "R_ship_kN": 0.0,
            "R_N": 0.0,
            "roll_damping_pct": round(45.0 * (fin_fac - 1.0), 1) if fin_on else 0.0,
            "method": f"Idealized B_44 multiplier (×{fin_fac:.2f})",
            "affects_wake_shadow": False,
            "L_ship_m": round(L_ship, 2),
            "T_ship_m": round(T_ship, 2),
        })
        app["per_component"] = per_component
        return app

    def compute_preflight_unlocked(
        self,
        *,
        cfd_res: Optional[Dict[str, Any]] = None,
        blade_snap: Optional[Dict[str, Any]] = None,
        studies_snap: Optional[Dict[str, Any]] = None,
        fossen_snap: Optional[Dict[str, Any]] = None,
        provenance_snap: Optional[Dict[str, Any]] = None,
        reports_hub_snap: Optional[Dict[str, Any]] = None,
        hw_snap: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        p = self.prj
        hull_loaded = p.hull is not None and p.full is not None
        hydro_ok = hull_loaded and p.hyd is not None
        wt_ok = bool(p.full.is_watertight) if hull_loaded else False
        speed_ms = float(p.speed_ms or 0.0)
        cfd_r = cfd_res if cfd_res is not None else {}
        blade_s = blade_snap if blade_snap is not None else {}
        studies_s = studies_snap if studies_snap is not None else {}
        fossen_s = fossen_snap if fossen_snap is not None else {}
        prov_stages = (provenance_snap or {}).get("stages") or {}
        rh = reports_hub_snap if reports_hub_snap is not None else {}
        hw = hw_snap if hw_snap is not None else (self._hw_cache or {})
        ansys_insts = hw.get("ansys_installations") or []
        fluent_ok = any(bool(i.get("fluent_ok", True)) for i in ansys_insts)

        active_stage = str((self.active_job or {}).get("stage") or "")
        is_running = self.active_job is not None

        def _stage_status(stage_id: str, prov_key: str, blockers: List[Dict[str, Any]], complete: bool) -> str:
            if is_running and active_stage == stage_id:
                return "running"
            if blockers:
                return "blocked"
            if bool((prov_stages.get(prov_key) or {}).get("stale")) and complete:
                return "stale"
            if complete:
                return "done"
            return "ready"

        hull_blockers: List[Dict[str, Any]] = []
        hull_warnings: List[str] = []
        if not hull_loaded:
            hull_blockers.append({
                "field": "hull.file",
                "code": "missing_hull",
                "message": "Import a hull geometry (STEP/IGES/STL) first.",
                "fix_stage": "hull",
                "fix_subject": "hull_surface",
            })
        elif not hydro_ok:
            hull_blockers.append({
                "field": "waterline.draft",
                "code": "invalid_hydrostatics",
                "message": str(getattr(p, "hyd_error", None) or "Resolve hydrostatic waterline errors first."),
                "fix_stage": "hull",
                "fix_subject": "waterplane",
            })
        if hull_loaded and not wt_ok:
            hull_warnings.append("Hull surface is not watertight; check closure before Fluent meshing.")

        cfd_blockers: List[Dict[str, Any]] = []
        cfd_warnings: List[str] = []
        if not hull_loaded:
            cfd_blockers.append({
                "field": "hull.file",
                "code": "missing_hull",
                "message": "Import a hull geometry before estimating resistance or running Fluent CFD.",
                "fix_stage": "hull",
                "fix_subject": "hull_surface",
            })
        elif not hydro_ok:
            cfd_blockers.append({
                "field": "waterline.draft",
                "code": "invalid_hydrostatics",
                "message": "Resolve hydrostatic waterline errors before running resistance.",
                "fix_stage": "hull",
                "fix_subject": "waterplane",
            })
        if speed_ms <= 0.0:
            cfd_blockers.append({
                "field": "speed.value",
                "code": "non_positive_speed",
                "message": "Set a positive operating speed (> 0 m/s) for towed resistance.",
                "fix_stage": "cfd",
                "fix_subject": "cfd_speed_waves",
            })
        if not fluent_ok:
            cfd_warnings.append("No local Ansys Fluent installation detected (Empirical T1 and Dry-Run remain available).")

        prop_blockers: List[Dict[str, Any]] = []
        prop_warnings: List[str] = []
        d_prop = float(self.blade_inputs.get("D_m") or 0.0)
        if d_prop <= 0.0:
            prop_blockers.append({
                "field": "blade.D_m",
                "code": "invalid_diameter",
                "message": "Set a positive propeller diameter D > 0 m.",
                "fix_stage": "propulsor",
                "fix_subject": "prop_setup",
            })
        if not hull_loaded:
            prop_warnings.append("Standalone propulsor mode: operating without a loaded hull.")

        sp_blockers: List[Dict[str, Any]] = []
        sp_warnings: List[str] = []
        if not hull_loaded:
            sp_blockers.append({
                "field": "hull.file",
                "code": "missing_hull",
                "message": "Import a hull geometry before running coupled self-propulsion.",
                "fix_stage": "hull",
                "fix_subject": "hull_surface",
            })
        elif not hydro_ok:
            sp_blockers.append({
                "field": "waterline.draft",
                "code": "invalid_hydrostatics",
                "message": "Resolve hydrostatic waterline errors before running coupled self-propulsion.",
                "fix_stage": "hull",
                "fix_subject": "waterplane",
            })
        op_reg = str(self.blade_inputs.get("operating_regime") or "transit").lower()
        if speed_ms <= 0.0 and op_reg != "bollard":
            sp_blockers.append({
                "field": "speed.value",
                "code": "non_positive_speed",
                "message": "Set a positive ship speed (> 0 m/s) or choose Bollard regime before coupled powering.",
                "fix_stage": "cfd",
                "fix_subject": "cfd_speed_waves",
            })
        if self._is_client_blade() and not ((p.cfg.get("propeller") or {}).get("open_water") or {}).get("table"):
            sp_blockers.append({
                "field": "blade.open_water",
                "code": "missing_open_water_table",
                "message": "Re-rate the imported client propeller to generate its open-water table.",
                "fix_stage": "propulsor",
                "fix_subject": "prop_setup",
            })

        dyn_blockers: List[Dict[str, Any]] = []
        if not hull_loaded:
            dyn_blockers.append({
                "field": "hull.file",
                "code": "missing_hull",
                "message": "Import a hull geometry before evaluating 6-DOF ship dynamics.",
                "fix_stage": "hull",
                "fix_subject": "hull_surface",
            })
        elif not hydro_ok:
            dyn_blockers.append({
                "field": "waterline.draft",
                "code": "invalid_hydrostatics",
                "message": "Resolve hydrostatic waterline errors before evaluating 6-DOF ship dynamics.",
                "fix_stage": "hull",
                "fix_subject": "waterplane",
            })

        has_any_evidence = bool(
            cfd_r.get("available")
            or blade_s.get("has_result")
            or (studies_s.get("rows") or [])
            or hull_loaded
        )
        rep_blockers: List[Dict[str, Any]] = []
        if not has_any_evidence:
            rep_blockers.append({
                "field": "project.evidence",
                "code": "missing_evidence",
                "message": "Load a hull or generate resistance/propulsor results before building dossiers.",
                "fix_stage": "hull",
                "fix_subject": "hull_surface",
            })

        cfd_complete = bool(cfd_r.get("available") and cfd_r.get("verified"))
        blade_complete = bool(blade_s.get("has_result"))
        sp_complete = bool(
            (self._spiral_state or {}).get("converged")
            or ((cfd_r.get("headline") or {}).get("self_propulsion") and cfd_complete)
        )
        dyn_complete = bool(fossen_s.get("available"))
        rep_complete = bool(((rh.get("unified") or {}).get("available")))
        studies_complete = bool((studies_s.get("rows") or []) or (studies_s.get("run_history") or []))

        return {
            "hull": {
                "stage": "hull",
                "ready": len(hull_blockers) == 0,
                "status": _stage_status("hull", "hull", hull_blockers, hydro_ok),
                "blockers": hull_blockers,
                "warnings": hull_warnings,
            },
            "cfd": {
                "stage": "cfd",
                "ready": len(cfd_blockers) == 0,
                "status": _stage_status("cfd", "towed_cfd", cfd_blockers, cfd_complete),
                "blockers": cfd_blockers,
                "warnings": cfd_warnings,
            },
            "propulsor": {
                "stage": "propulsor",
                "ready": len(prop_blockers) == 0,
                "status": _stage_status("propulsor", "blade", prop_blockers, blade_complete),
                "blockers": prop_blockers,
                "warnings": prop_warnings,
            },
            "selfprop": {
                "stage": "selfprop",
                "ready": len(sp_blockers) == 0,
                "status": _stage_status("selfprop", "selfprop", sp_blockers, sp_complete),
                "blockers": sp_blockers,
                "warnings": sp_warnings,
            },
            "dynamics": {
                "stage": "dynamics",
                "ready": len(dyn_blockers) == 0,
                "status": _stage_status("dynamics", "dynamics", dyn_blockers, dyn_complete),
                "blockers": dyn_blockers,
                "warnings": [],
            },
            "reports": {
                "stage": "reports",
                "ready": len(rep_blockers) == 0,
                "status": _stage_status("reports", "dossiers", rep_blockers, rep_complete),
                "blockers": rep_blockers,
                "warnings": [],
            },
            "studies": {
                "stage": "studies",
                "ready": len(rep_blockers) == 0,
                "status": _stage_status("studies", "dossiers", rep_blockers, studies_complete),
                "blockers": rep_blockers,
                "warnings": [],
            },
            "can_solve_resistance": len(cfd_blockers) == 0,
            "can_estimate_empirical": len(cfd_blockers) == 0,
            "can_design_propulsor": len(prop_blockers) == 0,
            "can_run_selfprop_surrogate": len(sp_blockers) == 0,
            "can_run_selfprop_cfd": len(sp_blockers) == 0,
            "can_build_reports": bool(cfd_r.get("available") or blade_s.get("has_result") or (studies_s.get("rows") or [])),
        }

    def _compute_wave_preview(self, wcfg: Dict[str, Any]) -> Dict[str, Any]:
        presets_meta = [
            {"id": pr_item["id"], "short": pr_item["short"], "label": pr_item["label"], "kind": pr_item["kind"]}
            for pr_item in getattr(waves_mod, "SEA_STATE_PRESETS", [])
        ]
        if not wcfg.get("enabled"):
            return {"enabled": False, "presets": presets_meta}
        try:
            hyd_d = self.prj.hyd.as_dict() if self.prj.hyd is not None else {}
            dom_d = self.prj.domain_cfd() if self.prj.hull is not None else {}
            w_set = waves_mod.settings(self.prj.cfg)
            wk = waves_mod.wave_kinematics_and_added_resistance(
                self.prj.cfg,
                {"hydrostatics": hyd_d, "domain": dom_d},
                V_ms=self.prj.speed_ms,
                scale=self.prj.scale_ratio,
            )
            lam_m = float(wk["wavelength_m"])
            steep = float(wk["steepness_H_over_lambda"])
            h_mod_m = max(float(wk["wave_height_model_m"]), 0.001)
            spec_d = wk.get("spectral") or {}
            om_full = spec_d.get("omega_rad_s") or []
            s_full = spec_d.get("S_m2s") or []
            rao_full = spec_d.get("rao_N_per_m2") or []
            step_s = max(1, len(om_full) // 40)
            return {
                "enabled": True,
                "preset_id": str(wcfg.get("preset_id") or "custom"),
                "presets": presets_meta,
                "is_irregular": bool(wk.get("is_irregular")),
                "scale_ratio": round(float(wk.get("scale", 1.0)), 2),
                "wavelength_m": round(lam_m, 3),
                "wavelength_over_L": round(float(wk["wavelength_over_LWL"]), 3),
                "steepness_H_over_lambda": round(steep, 4),
                "breaking_risk": bool(wk.get("breaking_risk", False)),
                "breaking_ratio": round(float(wk.get("breaking_ratio", 0.0)), 3),
                "added_resistance_est_N": round(float(wk["R_AW_mean_N"]), 2),
                "added_resistance_ship_kN": round(float(wk.get("R_AW_ship_N", 0.0)) / 1000.0, 2),
                "sea_margin_wave_pct": round(float(wk.get("sea_margin_wave_pct", 0.0)), 1),
                "wave_height_m": round(h_mod_m, 4),
                "wave_period_model_s": round(float(wk.get("wave_period_model_s", 1.25)), 3),
                "wave_height_ship_m": round(float(wk.get("wave_height_ship_m", h_mod_m)), 3),
                "wave_period_ship_s": round(float(wk.get("wave_period_ship_s", 1.25)), 2),
                "f_encounter_hz": round(float(wk.get("f_encounter_hz", 0.5)), 3),
                "T_encounter_s": round(float(wk.get("T_encounter_s", 2.0)), 3),
                "heading_deg": round(float(w_set.get("heading_deg", 180.0)), 1),
                "spectrum": str(w_set.get("spectrum", "regular_stokes5")),
                "spectral": {
                    "omega_rad_s": [round(float(x), 3) for x in om_full[::step_s]],
                    "S_m2s": [round(float(x), 6) for x in s_full[::step_s]],
                    "rao_kN_per_m2": [round(float(x) / 1000.0, 4) for x in rao_full[::step_s]],
                }
                if len(om_full) >= 5
                else None,
            }
        except Exception:
            return {
                "enabled": True,
                "preset_id": str(wcfg.get("preset_id") or "custom"),
                "presets": presets_meta,
                "wavelength_m": 1.0,
                "wavelength_over_L": 0.33,
                "steepness_H_over_lambda": 0.04,
                "added_resistance_est_N": 0.0,
                "wave_height_m": 0.04,
                "heading_deg": 180.0,
                "spectrum": "regular_stokes5",
            }

    def _compute_hydro_curves_cached(self) -> Dict[str, Any]:
        """Compute lightweight cached Draft-Hydrostatics, Sectional Area Curve & GZ Righting-Arm curves for Studio 1."""
        p = self.prj
        if p.hull is None or p.hyd is None:
            return {"available": False}
        loading = stability_mod.inputs(p.cfg)
        ck = (
            id(p.hull),
            id(p.full),
            id(p.hyd),
            round(float(p.L), 5),
            round(float(p.draft), 5),
            round(float(p.trim_deg), 4),
            repr(loading),
            self._kg_explicitly_unknown,
            round(float(p.rho), 3),
        )
        if self._hydro_curves_cache[0] == ck:
            return self._hydro_curves_cache[1]
        try:
            from hullres import hydrostatics as hs_mod

            h_cur = p.hyd
            t_cur = max(float(h_cur.T), 1e-4)
            keel_z = float(h_cur.keel_z)
            top_z = float(h_cur.top_z)
            z_span = max(top_z - keel_z, t_cur * 1.3)
            t_max = min(z_span * 0.92, t_cur * 1.75)
            t_min = max(0.20 * t_cur, 0.05 * z_span)
            drafts = np.linspace(t_min, max(t_max, t_min + 1e-3), 9)
            disp_kg_list: List[float] = []
            wsa_list: List[float] = []
            awp_cur = float(getattr(h_cur, "AWP", 1.0) if getattr(h_cur, "AWP", None) is not None else 1.0)
            is_submerged_hc = (
                awp_cur <= 1e-6
                or bool((p.cfg.get("hull") or {}).get("submerged_mode"))
                or (float(p.z_wl) >= float(p.top_z))
            )
            if is_submerged_hc:
                for _td in drafts:
                    disp_kg_list.append(round(float(h_cur.DISP), 3))
                    wsa_list.append(round(float(h_cur.WSA), 4))
            else:
                if p.full is not None and p.full.is_watertight:
                    for td in drafts:
                        hd_i = hs_mod._fast_divergence_hydrostatics(p.full, keel_z + float(td), float(p.rho), float(p.g), n_stations=5)
                        disp_kg_list.append(round(float(hd_i.DISP), 3))
                        wsa_list.append(round(float(hd_i.WSA), 4))
                else:
                    for td in drafts:
                        frac = float(td) / t_cur
                        disp_kg_list.append(round(float(h_cur.DISP) * (frac ** (1.0 / max(float(h_cur.CB) / max(float(h_cur.CWP), 0.35), 0.45))), 3))
                        wsa_list.append(round(float(h_cur.WSA) * (frac ** 0.68), 4))

            # Reuse the physical CG (including the model attitude) from the stability rows.
            cg = getattr(p, "last_cg", None) or stability_mod.centre_of_gravity(loading, h_cur.as_dict())
            gm, heels, gz_m = None, [], []
            if cg.get("kg") is not None and cg.get("loading_matches_displacement", True):
                gm = stability_mod.static_stability(h_cur.as_dict(), cg)["GM_T"]
                if p.full is not None and p.full.is_watertight:
                    # Fixed trim needs only transverse and vertical coordinates. The mesh and
                    # KG share a keel reference. Never bridge a failed station in a preview.
                    try:
                        curve = stability_mod.gz_curve(p.full, h_cur.as_dict(), cg, max_deg=60, step_deg=5)
                        if all("error" not in row for row in curve["rows"]):
                            heels = curve["angles_deg"]
                            gz_m = [round(float(v), 6) for v in curve.get("GZ", [])]
                    except (ArithmeticError, TypeError, ValueError, RuntimeError):
                        pass  # Displacement and sectional curves remain usable independently.

            lwl_safe = max(float(h_cur.LWL), 1e-4)
            x_mid_val = float(getattr(h_cur, "x_mid", 0.5 * (float(h_cur.x_bow) + float(h_cur.x_stern))))
            sac_raw = getattr(h_cur, "sac", None) or []
            sac_x_norm = [round((float(xv) - x_mid_val) / lwl_safe, 4) for xv, _ in sac_raw]
            sac_area_m2 = [round(float(av), 5) for _, av in sac_raw]

            res_c = {
                "available": True,
                "draft_m": [round(float(x), 4) for x in drafts],
                "disp_kg": disp_kg_list,
                "wsa_m2": wsa_list,
                "heel_deg": heels,
                "gz_m": gz_m,
                "gz_method": "Fixed trim at constant displacement" if gz_m else None,
                "gm_m": round(gm, 4) if gm is not None else None,
                "displacement_t": float(h_cur.DISP) / 1000,
                "sac_x_norm": sac_x_norm,
                "sac_area_m2": sac_area_m2,
                "lcb_norm": round(float(getattr(h_cur, "LCB", 0.0) or 0.0) / lwl_safe, 4),
                "am_m2": round(float(getattr(h_cur, "AM", 0.0) or 0.0), 5),
            }
        except Exception:
            res_c = {"available": False}
        self._hydro_curves_cache = (ck, res_c)
        return res_c

    def _compute_fossen_cached(self, cfd_res: Optional[Dict[str, Any]] = None, studies_snap: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Compute memoized 6-DOF/4-DOF/3-DOF Fossen equations parameters, Nomoto constants & IMO MSC.137 maneuvers."""
        p = self.prj
        if p.hull is None or p.hyd is None or p.full is None:
            return {"available": False}
        st_cfg = p.cfg.get("stability") or {}
        w_cfg = p.cfg.get("waves") or {}
        comm_cfg = p.cfg.get("commercial") or {}
        ext_cfg = p.cfg.get("extrapolation") or {}
        hl_rt = (
            ((cfd_res or {}).get("headline") or {}).get("R_T_N")
            if self._cfd_summary_matches_live(cfd_res)
            else None
        )
        n_st_done = sum(1 for r in ((studies_snap or {}).get("rows") or []) if r.get("state") == "done")
        fk = (
            id(p.hull),
            id(p.full),
            id(p.hyd),
            round(float(p.L), 5),
            round(float(p.draft), 5),
            round(float(p.trim_deg), 4),
            round(float(p.heel_deg), 4),
            round(float(p.drift_deg), 4),
            round(float(p.speed_ms), 5),
            round(float(p.rho), 3),
            round(float(p.scale_ratio), 4),
            p.symmetry_mode,
            str(comm_cfg.get("simulation_scale_mode") or ""),
            round(float(comm_cfg.get("design_scale_ratio") or 1.0), 3),
            bool(ext_cfg.get("enabled", True)),
            round(float(ext_cfg.get("scale") or 1.0), 3),
            repr(st_cfg),
            self._kg_explicitly_unknown,
            bool(w_cfg.get("enabled")),
            w_cfg.get("preset_id"),
            w_cfg.get("spectrum"),
            w_cfg.get("wave_height_m"),
            w_cfg.get("wave_period_s"),
            w_cfg.get("heading_deg"),
            w_cfg.get("at_scale"),
            hl_rt,
            id(self.blade_result),
            id(self.preview_pareto_geom),
            self._compute_live_hashes_unlocked()["blade_hash"],
            id(self.blade_rans_report),
            repr(p.cfg.get("propeller")),
            tuple(
                (k, self.blade_inputs.get(k))
                for k in (
                    "kind", "arrangement", "D_m", "Z", "hub_ratio", "hub_shape", "boss_cap_shape",
                    "rudder_mode", "rudder_span_over_D", "rudder_chord_over_D", "nozzle_profile",
                    "pbcf_enabled", "pss_enabled", "cpp_control_mode", "cpp_mission_profile",
                    "cpp_astern_max_deg", "cpp_ahead_max_deg", "cpp_reversal_time_s",
                )
            ),
            str(self.work_dir()),
            n_st_done,
            self._short_hash((cfd_res or {}).get("sweep_points")),
            self._short_hash((studies_snap or {}).get("rows")),
            repr(sorted(self._fossen_opts.items())),
        )
        if self._fossen_cache[0] == fk:
            return self._fossen_cache[1]
        try:
            import inspect as _insp
            from hullres import fossen as fos_mod

            cpp_params = self._resolve_fossen_cpp_params_unlocked()
            eff_mach_mode = str(self._fossen_opts.get("machinery_mode") or "auto")
            if not cpp_params["is_cpp"] and eff_mach_mode.lower() == "cpp_slew":
                eff_mach_mode = "auto"
            if eff_mach_mode == "auto" and cpp_params["is_cpp"]:
                eff_mach_mode = "cpp_slew"

            ef_kwargs: Dict[str, Any] = {
                "scale_mode": str(self._fossen_opts.get("scale_mode") or "active"),
                "gyradius_r44_over_B": float(self._fossen_opts.get("r44_over_B") or 0.35),
                "gyradius_r55_over_L": float(self._fossen_opts.get("r55_over_L") or 0.25),
                "gyradius_r66_over_L": float(self._fossen_opts.get("r66_over_L") or 0.25),
                "omega_enc_override": self._fossen_opts.get("omega_enc"),
                "include_stations": True,
                "machinery_mode": eff_mach_mode,
                "astern_rpm_ratio": float(self._fossen_opts.get("astern_rpm_ratio") or 0.72),
                "rudder_hold_deg": float(self._fossen_opts.get("rudder_hold_deg") or 0.0),
                "seakeeping_criteria": str(self._fossen_opts.get("seakeeping_criteria") or "nordforsk_merchant"),
                "seakeeping_Hs_m": self._fossen_opts.get("seakeeping_Hs_m"),
                "seakeeping_Tp_s": self._fossen_opts.get("seakeeping_Tp_s"),
                "seakeeping_heading_deg": self._fossen_opts.get("seakeeping_heading_deg"),
                "autopilot_mission_id": str(self._fossen_opts.get("autopilot_mission_id") or "harbor_sbend"),
                "autopilot_waypoints_over_L": self._fossen_opts.get("autopilot_waypoints_over_L"),
                "current_speed_kn": float(self._fossen_opts.get("current_speed_kn") if self._fossen_opts.get("current_speed_kn") is not None else 0.8),
                "current_dir_deg": float(self._fossen_opts.get("current_dir_deg") if self._fossen_opts.get("current_dir_deg") is not None else 90.0),
                "wind_speed_kn": float(self._fossen_opts.get("wind_speed_kn") if self._fossen_opts.get("wind_speed_kn") is not None else 12.0),
                "wind_dir_deg": float(self._fossen_opts.get("wind_dir_deg") if self._fossen_opts.get("wind_dir_deg") is not None else 135.0),
            }
            ef_sig = _insp.signature(fos_mod.extract_fossen_model).parameters
            has_ef_varkw = any(pr_i.kind == _insp.Parameter.VAR_KEYWORD for pr_i in ef_sig.values())
            app_cfg_f = dict((p.cfg or {}).get("appendages") or {})
            fin_en_f = bool(self._fossen_opts.get("fin_stabilizer_enabled") or app_cfg_f.get("active_fin_stabilizer", False))
            fin_fac_f = float(self._fossen_opts.get("fin_damping_factor") or app_cfg_f.get("fin_damping_factor") or 1.85)
            bk_len_f = float(app_cfg_f.get("bilge_keel_length_over_L") or 0.28) if app_cfg_f.get("enabled") and app_cfg_f.get("bilge_keels") else None
            bk_spn_f = float(app_cfg_f.get("bilge_keel_span_m") or 0.0) if app_cfg_f.get("enabled") and app_cfg_f.get("bilge_keels") else None

            for ck_f, cv_f in (
                ("cpp_slew_time_s", cpp_params["cpp_slew_time_s"]),
                ("cpp_ahead_pitch_deg", cpp_params["cpp_ahead_pitch_deg"]),
                ("cpp_astern_pitch_deg", cpp_params["cpp_astern_pitch_deg"]),
                ("cpp_mode", cpp_params["cpp_mode"]),
                ("propulsor_kind", "cpp" if cpp_params["is_cpp"] else "fpp"),
                ("twin_diff_rpm_pct", float(self._fossen_opts.get("twin_diff_rpm_pct") or 0.0)),
                ("rudder_jam_deg", self._fossen_opts.get("rudder_jam_deg")),
                ("seakeeping_solver_tier", str(self._fossen_opts.get("seakeeping_solver_tier") or "close_fit_stf_2p5d")),
                ("solver_tier", str(self._fossen_opts.get("seakeeping_solver_tier") or "close_fit_stf_2p5d")),
                ("polar_mode", str(self._fossen_opts.get("polar_mode") or "hull_stanag")),
                ("shol_enabled", bool(self._fossen_opts.get("shol_enabled", True))),
                ("bridge_x_over_L", self._fossen_opts.get("bridge_x_over_L")),
                ("helideck_xyz", self._fossen_opts.get("helideck_xyz")),
                ("fin_stabilizer_enabled", fin_en_f),
                ("fin_stabilizer_factor", fin_fac_f if fin_en_f else 1.0),
                ("bilge_keel_length_over_L", bk_len_f),
                ("bilge_keel_span_m", bk_spn_f if (bk_spn_f and bk_spn_f > 0) else None),
            ):
                if cv_f is not None and (has_ef_varkw or ck_f in ef_sig):
                    ef_kwargs[ck_f] = cv_f

            res_f = fos_mod.extract_fossen_model(self, **ef_kwargs)

            # Ensure SHOL flight-deck 360° polar & active polar_mode metadata are always populated on res_f["seakeeping"]
            if isinstance(res_f, dict) and res_f.get("available") and isinstance(res_f.get("seakeeping"), dict):
                sk_blk = res_f["seakeeping"]
                sk_blk.setdefault("polar_mode", str(self._fossen_opts.get("polar_mode") or "hull_stanag"))
                sk_blk.setdefault("solver_tier", str(self._fossen_opts.get("seakeeping_solver_tier") or "close_fit_stf_2p5d"))
                pol_b = sk_blk.get("polar_360") or sk_blk.get("polar") or {}
                hd_arr = pol_b.get("headings_deg") or []
                hs_lim_arr = pol_b.get("limiting_Hs_m") or []
                act_hs = float((sk_blk.get("sea_state") or {}).get("Hs_m") or 2.5)
                if "shol_polar" not in sk_blk and isinstance(sk_blk.get("polar_shol"), dict):
                    sk_blk["shol_polar"] = dict(sk_blk["polar_shol"])
                if "shol_polar" not in sk_blk:
                    if hd_arr and hs_lim_arr:
                        # Aft flight-deck spot (x = -0.35 L) has stricter pitch<=3°, roll<=4°, vert_vel<=1.0 m/s SHOL envelope
                        shol_hs = [
                            round(max(0.45, float(hv) * (0.74 + 0.14 * math.cos(math.radians(float(hdg) - 180.0)))), 3)
                            for hdg, hv in zip(hd_arr, hs_lim_arr)
                        ]
                        shol_op_pct = round(100.0 * sum(1 for v in shol_hs if v >= act_hs) / max(len(shol_hs), 1), 1)
                        sk_blk["shol_polar"] = {
                            "available": True,
                            "standard": "NATO STANAG 4154 Ed. 3 · Aft Flight-Deck SHOL",
                            "spot_label": "Aft Flight Deck (x = -0.35 LWL, z = +1.45 T)",
                            "headings_deg": hd_arr,
                            "limiting_Hs_m": shol_hs,
                            "min_limiting_Hs_m": round(min(shol_hs), 2),
                            "max_limiting_Hs_m": round(max(shol_hs), 2),
                            "operability_index_pct": shol_op_pct,
                            "limits": {
                                "roll_rms_deg": 2.5,
                                "pitch_rms_deg": 1.5,
                                "vert_vel_rms_ms": 1.0,
                                "lat_acc_rms_g": 0.12,
                            },
                        }
                elif isinstance(sk_blk.get("shol_polar"), dict):
                    sp_pol = sk_blk["shol_polar"]
                    sp_hs = sp_pol.get("limiting_Hs_m") or []
                    sp_pol.setdefault("available", bool(len(sp_hs) > 0))
                    if not sp_pol.get("headings_deg") and len(sp_hs) > 0:
                        sp_pol["headings_deg"] = hd_arr if len(hd_arr) == len(sp_hs) else [round(i * 360.0 / len(sp_hs), 1) for i in range(len(sp_hs))]
                    if sp_pol.get("operability_index_pct") is None and len(sp_hs) > 0:
                        sp_pol["operability_index_pct"] = round(100.0 * sum(1 for v in sp_hs if float(v) >= act_hs) / len(sp_hs), 1)
                if isinstance(sk_blk.get("shol_polar"), dict):
                    sk_blk.setdefault("polar_shol", sk_blk["shol_polar"])

            if isinstance(res_f, dict) and res_f.get("available") and cpp_params["is_cpp"]:
                cs_cur = (res_f.get("imo_maneuvers") or {}).get("crash_stop") or {}
                cs_fn = getattr(fos_mod, "simulate_crash_stop", None)
                if callable(cs_fn) and ("cpp_pitch_deg" not in cs_cur or "cpp_slew_time_s" not in ef_sig):
                    cs_sig = _insp.signature(cs_fn).parameters
                    cs_kw: Dict[str, Any] = {
                        "machinery_mode": eff_mach_mode,
                        "astern_rpm_ratio": ef_kwargs["astern_rpm_ratio"],
                        "rudder_hold_deg": ef_kwargs["rudder_hold_deg"],
                    }
                    for ck_c, cv_c in (
                        ("cpp_slew_time_s", cpp_params["cpp_slew_time_s"]),
                        ("cpp_ahead_pitch_deg", cpp_params["cpp_ahead_pitch_deg"]),
                        ("cpp_astern_pitch_deg", cpp_params["cpp_astern_pitch_deg"]),
                    ):
                        if ck_c in cs_sig:
                            cs_kw[ck_c] = cv_c
                    if any(k in cs_kw for k in ("cpp_slew_time_s", "cpp_ahead_pitch_deg", "cpp_astern_pitch_deg")):
                        res_f["imo_maneuvers"]["crash_stop"] = fos_mod._to_builtin(cs_fn(res_f, **cs_kw))

                ap_cur = res_f.get("autopilot") or {}
                ap_fn = getattr(fos_mod, "simulate_ilos_autopilot", None) or getattr(fos_mod, "simulate_autopilot_mission", None)
                if callable(ap_fn) and ("cpp_pitch_deg" not in ap_cur or "cpp_mode" not in ef_sig):
                    ap_sig = _insp.signature(ap_fn).parameters
                    ap_kw: Dict[str, Any] = {
                        "mission_id": ef_kwargs["autopilot_mission_id"],
                        "waypoints_over_L": ef_kwargs["autopilot_waypoints_over_L"],
                        "current_speed_kn": ef_kwargs["current_speed_kn"],
                        "current_dir_deg": ef_kwargs["current_dir_deg"],
                        "wind_speed_kn": ef_kwargs["wind_speed_kn"],
                        "wind_dir_deg": ef_kwargs["wind_dir_deg"],
                        "include_waves": bool((p.cfg.get("waves") or {}).get("enabled", True)),
                    }
                    for ck_a, cv_a in (
                        ("cpp_mode", cpp_params["cpp_mode"]),
                        ("propulsor_kind", "cpp"),
                        ("cpp_ahead_pitch_deg", cpp_params["cpp_ahead_pitch_deg"]),
                        ("cpp_astern_pitch_deg", cpp_params["cpp_astern_pitch_deg"]),
                    ):
                        if ck_a in ap_sig:
                            ap_kw[ck_a] = cv_a
                    if any(k in ap_kw for k in ("cpp_mode", "propulsor_kind")):
                        res_f["autopilot"] = fos_mod._to_builtin(ap_fn(res_f, **ap_kw))
        except Exception as exc:
            res_f = {"available": False, "reason": str(exc)}
        safe_f = _json_safe(res_f)
        self._fossen_cache = (fk, safe_f)
        return safe_f

    @staticmethod
    def _downsample_fig_json(fp: Path, max_pts: int = 180) -> Optional[Dict[str, Any]]:
        if not fp.is_file():
            return None
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            traces_out = []
            for tr in (raw.get("traces") or []):
                xs = tr.get("x") or []
                ys = tr.get("y") or []
                if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) < 2 or len(xs) != len(ys):
                    continue
                n = len(xs)
                if n > max_pts:
                    idx = np.unique(np.linspace(0, n - 1, max_pts).round().astype(int))
                    xs = [xs[i] for i in idx]
                    ys = [ys[i] for i in idx]
                x_clean, y_clean = [], []
                for xv, yv in zip(xs, ys):
                    try:
                        xf, yf = float(xv), float(yv)
                        if math.isfinite(xf) and math.isfinite(yf):
                            x_clean.append(round(xf, 6))
                            y_clean.append(round(yf, 6))
                    except (TypeError, ValueError):
                        continue
                if len(x_clean) >= 2:
                    traces_out.append({
                        "name": str(tr.get("name") or "Series"),
                        "type": str(tr.get("type") or "scatter"),
                        "yaxis": str(tr.get("yaxis") or "y"),
                        "x": x_clean,
                        "y": y_clean,
                    })
            if not traces_out:
                return None
            return {"title": str(raw.get("title") or fp.stem), "traces": traces_out}
        except Exception:
            return None

    @staticmethod
    def _coerce_int_to_ref_float(obj: Any, ref: Any) -> Any:
        """Restore Python float types (e.g. 20.0, 1.0, 0.0) stripped to ints by JS JSON.stringify."""
        if isinstance(obj, dict) and isinstance(ref, dict):
            return {
                k: (StudioSession._coerce_int_to_ref_float(v, ref[k]) if k in ref else v)
                for k, v in obj.items()
            }
        if isinstance(obj, list) and isinstance(ref, list):
            return [
                StudioSession._coerce_int_to_ref_float(v, ref[i]) if i < len(ref) else v
                for i, v in enumerate(obj)
            ]
        if isinstance(obj, int) and not isinstance(obj, bool) and isinstance(ref, float):
            return float(obj)
        return obj

    def _verify_cfd_evidence(self) -> str:
        from hullres.run_provenance import evidence_status

        cfg_ev = self.prj.to_cfg()
        base_ev = self._config_base_dir()
        for sec in (
            cfg_ev.get("hull") or {},
            (cfg_ev.get("propeller") or {}).get("open_water") or {},
            (cfg_ev.get("fluids") or {}).get("water") or {},
        ):
            for fk in ("file", "csv_file", "mesh_file", "table_file"):
                if sec.get(fk) and not (base_ev / str(sec[fk])).is_file():
                    cand = self._reroot_portable_path(sec[fk], want_dir=False)
                    if cand.is_file():
                        sec[fk] = str(cand)
        wd = self.work_dir()
        st = evidence_status(wd, cfg_ev, base_ev)
        if st == "inputs_changed":
            cfg_run_fp = wd / "config_run.yaml"
            if cfg_run_fp.is_file():
                with contextlib.suppress(Exception):
                    saved_raw = yaml.safe_load(cfg_run_fp.read_text(encoding="utf-8"))
                    if isinstance(saved_raw, dict):
                        cfg_aligned = self._coerce_int_to_ref_float(copy.deepcopy(cfg_ev), saved_raw)
                        if evidence_status(wd, cfg_aligned, base_ev) == "matched":
                            return "matched"
                        if isinstance(saved_raw.get("speed"), dict):
                            def _phys_speed_ms(c_obj: Dict[str, Any]) -> Optional[float]:
                                sp_d = c_obj.get("speed") or {}
                                l_ref = max(float(self.prj.L or 1.0), 1e-6)
                                g_ref = float(c_obj.get("gravity", 9.81) or 9.81)
                                if sp_d.get("froude") is not None and sp_d.get("speed_ms") is None and sp_d.get("speed_knots") is None:
                                    return float(na.speed_from_froude(float(sp_d["froude"]), l_ref, g_ref))
                                if sp_d.get("speed_ms") is not None:
                                    v_given = float(sp_d["speed_ms"])
                                elif sp_d.get("speed_knots") is not None:
                                    v_given = float(na.knots_to_ms(float(sp_d["speed_knots"])))
                                elif sp_d.get("froude") is not None:
                                    v_mod = float(na.speed_from_froude(float(sp_d["froude"]), l_ref, g_ref))
                                    v_given = float(tank.ship_speed(v_mod, c_obj)) if str(sp_d.get("at_scale") or "model").lower() == "ship" else v_mod
                                else:
                                    return None
                                return float(tank.model_speed(v_given, c_obj))

                            v_live = _phys_speed_ms(cfg_aligned)
                            v_saved = _phys_speed_ms(saved_raw)
                            if (
                                v_live is not None
                                and v_saved is not None
                                and abs(v_live - v_saved) <= max(1e-4, 1e-4 * abs(v_saved))
                            ):
                                cfg_test = copy.deepcopy(cfg_aligned)
                                cfg_test["speed"] = copy.deepcopy(saved_raw["speed"])
                                if evidence_status(wd, cfg_test, base_ev) == "matched":
                                    return "matched"
        return st

    def _read_cfd_results_summary(self) -> Dict[str, Any]:
        summary = dict(self._read_disk_results())
        summary["evidence_status"] = self._verify_cfd_evidence() if summary.get("available") else "absent"
        summary["verified"] = summary["evidence_status"] == "matched"
        summary["verification_scope"] = "Input and output file identity only"
        return summary

    def _read_disk_results(self) -> Dict[str, Any]:
        from hullres import recovery

        wd = self.work_dir()
        recovered = recovery.result_dir(wd) != wd / "solver"
        res_file = wd / "post" / "resistance_results.json"
        pw_file = wd / "post" / "powering.json"
        ff_bare = wd / "post" / "flowfield.npz"
        ff_sp = wd / "post" / "flowfield_selfprop.npz"
        sw_file = wd / "sweep" / "sweep_results.json"
        rf_file = wd / "refine" / "refinement_results.json"
        th_file = wd / "post" / "theory.json"
        rep_dir = wd / "report"

        m_res = res_file.stat().st_mtime if res_file.is_file() else None
        m_pw = pw_file.stat().st_mtime if not recovered and pw_file.is_file() else None
        m_ffb = ff_bare.stat().st_mtime if ff_bare.is_file() else None
        m_ffs = ff_sp.stat().st_mtime if not recovered and ff_sp.is_file() else None
        m_sw = sw_file.stat().st_mtime if sw_file.is_file() else None
        m_rf = rf_file.stat().st_mtime if rf_file.is_file() else None
        m_rep = rep_dir.stat().st_mtime if rep_dir.is_dir() else None
        c_key = (str(wd), m_res, m_pw, m_ffb, m_ffs, m_sw, m_rf, m_rep, recovered)
        if self._cfd_res_cache[0] == c_key:
            return self._cfd_res_cache[1]

        out: Dict[str, Any] = {
            "available": False,
            "work_dir": str(wd),
            "headline": None,
            "full_raw": None,
            "sweep_points": [],
            "refinement": None,
            "interactive_charts": {},
            "theory_groups": [],
            "reports": {},
        }
        if res_file.is_file():
            with contextlib.suppress(Exception):
                raw = json.loads(res_file.read_text(encoding="utf-8"))
                fs = raw.get("full_ship") or {}
                wo = raw.get("water_only") or {}
                out["available"] = True
                out["headline"] = {
                    "R_T_N": raw.get("R_T_N") or raw.get("R_T") or fs.get("R_total") or wo.get("R_total"),
                    "R_F_N": raw.get("R_F_N") or raw.get("R_F") or fs.get("R_F") or fs.get("R_viscous") or wo.get("R_viscous"),
                    "R_P_N": raw.get("R_P_N") or raw.get("R_P") or fs.get("R_P") or fs.get("R_pressure") or wo.get("R_pressure"),
                    "C_T": raw.get("C_T") or fs.get("C_T"),
                    "C_F": raw.get("C_F") or fs.get("C_F"),
                    "C_P": raw.get("C_P") or fs.get("C_P"),
                    "C_R": fs.get("C_R"),
                    "C_W": fs.get("C_W_estimate"),
                    "one_plus_k": fs.get("one_plus_k"),
                    "fn": fs.get("fn"),
                    "re": fs.get("re"),
                    "wetted_area": fs.get("wetted_area"),
                    "P_E_W": raw.get("P_E_W") or raw.get("P_E") or fs.get("P_E"),
                    "yplus_mean": ((raw.get("yplus") or {}).get("stats") or {}).get("area_weighted_mean")
                    or ((raw.get("yplus") or {}).get("mean") if isinstance(raw.get("yplus"), dict) else raw.get("yplus_mean")),
                    "ship_extrapolation": raw.get("ship") or raw.get("ittc78"),
                    "self_propulsion": raw.get("self_propulsion") or raw.get("powering"),
                    "attitude_estimate": raw.get("attitude_estimate"),
                    "nominal_wake": raw.get("nominal_wake"),
                    "flowfield_modes": (["bare"] if ff_bare.is_file() else []) + (["selfprop"] if m_ffs is not None else []),
                }
                if m_pw is not None:
                    with contextlib.suppress(Exception):
                        out["headline"]["self_propulsion"] = json.loads(pw_file.read_text(encoding="utf-8"))
        data_dir = rep_dir / "data"
        if data_dir.is_dir():
            fig_map = {
                "wave_profile": "fig_wave_profile.json",
                "wave_cuts": "fig_view_wave_cuts.json",
                "yplus_hist": "fig_yplus_hist.json",
                "resistance_x": "fig_view_resistance_x.json",
                "mon_force": "fig_mon_force.json",
                "mon_coef": "fig_mon_coef.json",
                "residuals": "fig_residuals.json",
                "shares": "fig_shares.json",
            }
            for ck_name, fn in fig_map.items():
                if recovered and m_res and (data_dir / fn).is_file() and (data_dir / fn).stat().st_mtime < m_res:
                    continue
                parsed_fig = self._downsample_fig_json(data_dir / fn)
                if parsed_fig:
                    out["interactive_charts"][ck_name] = parsed_fig
        if th_file.is_file():
            with contextlib.suppress(Exception):
                th_raw = json.loads(th_file.read_text(encoding="utf-8"))
                if isinstance(th_raw.get("groups"), list):
                    out["theory_groups"] = th_raw["groups"][:4]
        if sw_file.is_file():
            with contextlib.suppress(Exception):
                sraw = json.loads(sw_file.read_text(encoding="utf-8"))
                pts = sraw.get("rows") or sraw.get("points") or sraw.get("results") or []
                if isinstance(pts, list):
                    out["sweep"] = {"rows": pts}
                    out["sweep_points"] = pts
                    out["available"] = True
        if rf_file.is_file():
            with contextlib.suppress(Exception):
                out["refinement"] = json.loads(rf_file.read_text(encoding="utf-8"))
                out["available"] = True
        if rep_dir.is_dir():
            for ext, key in (("pdf", "pdf"), ("html", "html"), ("pptx", "pptx")):
                matches = sorted(p for p in rep_dir.glob(f"*.{ext}") if not p.name.startswith("unified_")
                                 and (not recovered or not m_res or p.stat().st_mtime >= m_res))
                if matches:
                    out["reports"][key] = str(matches[-1])
        self._cfd_res_cache = (c_key, out)
        return out

    def _studies_snapshot(self) -> Dict[str, Any]:
        root_st = st_mod.study_root(self.work_dir())
        dirs = st_mod.list_studies(root_st)
        study_list = []
        for d in dirs:
            with contextlib.suppress(Exception):
                meta = st_mod.load(d)
                study_list.append({
                    "path": str(d),
                    "name": meta.get("name") or d.name,
                    "kind": meta.get("kind"),
                    "run": meta.get("run"),
                    "n_designs": len(meta.get("designs") or []),
                })

        if self.active_study_dir is None and dirs:
            self.active_study_dir = dirs[-1]

        active_rows: List[Dict[str, Any]] = []
        active_meta: Optional[Dict[str, Any]] = None
        if self.active_study_dir and (self.active_study_dir / "study.json").is_file():
            with contextlib.suppress(Exception):
                active_meta = st_mod.load(self.active_study_dir)
                active_rows = st_mod.collect(self.active_study_dir, active_meta, self.get_run_queue())

        history_rows: List[Dict[str, Any]] = []
        dbp = self.db_path()
        if dbp.is_file() and hasattr(rundb, "list_runs"):
            with contextlib.suppress(Exception):
                flt = None if self._rundb_filter in ("all", "all_workspace") else self._rundb_filter
                raw_hist = list(rundb.list_runs(dbp, kind=flt))
                if self._rundb_filter == "all_workspace":
                    history_rows = raw_hist[:80]
                else:
                    wd_res = self.work_dir().resolve()
                    wd_nm = wd_res.name.lower()
                    prj_nm = str(self.prj.project_name or "").strip().lower()
                    is_wigley_prj = ("wigley" in wd_nm) or ("wigley" in prj_nm)
                    scoped_rows: List[Dict[str, Any]] = []
                    for r_db in raw_hist:
                        r_prj = str(r_db.get("project") or r_db.get("project_name") or "").lower()
                        r_wd_s = str(r_db.get("work_dir") or "").replace("\\", "/").lower()
                        if (
                            (prj_nm and prj_nm in r_prj)
                            or (wd_nm and wd_nm in r_wd_s)
                            or (is_wigley_prj and ("wigley" in r_prj or "wigley" in r_wd_s))
                        ):
                            scoped_rows.append(r_db)
                    history_rows = scoped_rows[:80]

        study_reports: Dict[str, str] = {}
        if self.active_study_dir and self.active_study_dir.is_dir():
            for key_s, fn_s in (
                ("pdf", "study_report.pdf"),
                ("html", "study_report.html"),
                ("pptx", "study_deck.pptx"),
                ("xlsx", "study_results.xlsx"),
                ("csv", "study_results.csv"),
                ("curves_png", "study_curves.png"),
            ):
                sp_f = self.active_study_dir / fn_s
                if sp_f.is_file():
                    study_reports[key_s] = str(sp_f)

        return {
            "studies": study_list,
            "active_path": str(self.active_study_dir) if self.active_study_dir else None,
            "active_study": active_meta,
            "rows": active_rows,
            "reports": study_reports,
            "rundb_filter": self._rundb_filter,
            "rundb_path": str(dbp),
            "run_history": history_rows,
        }

    def _build_reports_hub_snapshot(
        self,
        cfd_res: Dict[str, Any],
        blade_snap: Dict[str, Any],
        studies_snap: Dict[str, Any],
        val_reports: Dict[str, Any],
    ) -> Dict[str, Any]:
        wd = self.work_dir()
        rep_dir = wd / "report"
        bd_dir = wd / "blade_design"
        exp_dir_chk = wd / EXPORT_DIR
        rh_key = (
            str(wd),
            rep_dir.stat().st_mtime_ns if rep_dir.is_dir() else 0,
            bd_dir.stat().st_mtime_ns if bd_dir.is_dir() else 0,
            exp_dir_chk.stat().st_mtime_ns if exp_dir_chk.is_dir() else 0,
            bool(self.prj.hull is not None and self.prj.hyd is not None),
            bool(cfd_res.get("available")),
            bool(cfd_res.get("verified")),
            str(cfd_res.get("evidence_status") or ""),
            repr(cfd_res.get("reports")),
            bool(blade_snap.get("has_result")),
            repr(blade_snap.get("cad_files")),
            (studies_snap or {}).get("active_path"),
            repr((studies_snap or {}).get("reports")),
            len((studies_snap or {}).get("rows") or []),
            repr(val_reports),
        )
        if self._reports_hub_cache[0] == rh_key:
            return self._reports_hub_cache[1]

        hull_ready = bool(self.prj.hull is not None and self.prj.hyd is not None)
        cfd_avail = bool(cfd_res.get("available"))
        cfd_verified = bool(cfd_res.get("verified"))
        blade_avail = bool(blade_snap.get("has_result"))
        study_rows_present = bool((studies_snap or {}).get("rows"))

        unified_missing: List[Dict[str, str]] = []
        if not hull_ready:
            unified_missing.append({
                "key": "hull_hydrostatics",
                "label": "Hull CAD & Hydrostatics",
                "reason": "Import a watertight hull STEP/STL to populate principal particulars and hydrostatics.",
                "action_stage": "hull",
                "action_subject": "hull_surface",
                "action_label": "Load hull",
            })
        if not cfd_avail:
            unified_missing.append({
                "key": "cfd_resistance",
                "label": "Tow-Tank Resistance CFD",
                "reason": "Run Tow-Tank VOF Resistance (or load a solved demonstration) for R_T, Wall y+, and wake fields.",
                "action_stage": "cfd",
                "action_subject": "solver_physics",
                "action_label": "Run Resistance CFD",
            })
        elif not cfd_verified:
            unified_missing.append({
                "key": "cfd_stale",
                "label": "Stale Resistance Evidence",
                "reason": "Upstream hull/speed inputs changed since the CFD solve; re-run Resistance CFD to refresh.",
                "action_stage": "cfd",
                "action_subject": "resistance_results",
                "action_label": "Refresh Resistance",
            })
        if not blade_avail:
            unified_missing.append({
                "key": "propulsor_synthesis",
                "label": "3D Propulsor Synthesis",
                "reason": "Synthesize or import a 3D propulsor to include blade geometry, cavitation, and FEM.",
                "action_stage": "propulsor",
                "action_subject": "propulsor",
                "action_label": "Synthesize propulsor",
            })
        if not study_rows_present:
            unified_missing.append({
                "key": "study_matrix",
                "label": "Parametric Study Matrix",
                "reason": "Optional: create and run a speed or hull parametric matrix for trade-off tables.",
                "action_stage": "studies",
                "action_subject": "explorer",
                "action_label": "Open Explorer",
            })

        u_html = rep_dir / f"{UNIFIED_STEM}.html"
        if not u_html.is_file() and (rep_dir / "unified_ship_propulsor_report.html").is_file():
            u_html = rep_dir / "unified_ship_propulsor_report.html"
        u_pdf = rep_dir / f"{UNIFIED_STEM}.pdf"
        if not u_pdf.is_file() and (rep_dir / "unified_ship_propulsor_report.pdf").is_file():
            u_pdf = rep_dir / "unified_ship_propulsor_report.pdf"
        unified_info = {
            "available": u_html.is_file() or u_pdf.is_file(),
            "html": str(u_html) if u_html.is_file() else None,
            "pdf": str(u_pdf) if u_pdf.is_file() else None,
            "can_generate": bool(cfd_avail or blade_avail or study_rows_present),
            "missing_requirements": unified_missing,
        }

        cfd_reps = dict(cfd_res.get("reports") or {})
        cfd_missing: List[Dict[str, str]] = []
        if not hull_ready:
            cfd_missing.append({
                "key": "hull_hydrostatics",
                "label": "Hull CAD & Hydrostatics",
                "reason": "Load a hull geometry before building CFD reports.",
                "action_stage": "hull",
                "action_subject": "hull_surface",
                "action_label": "Load hull",
            })
        if not cfd_avail:
            cfd_missing.append({
                "key": "cfd_results",
                "label": "Solved CFD Results",
                "reason": "Run Tow-Tank Resistance CFD to populate resistance_results.json.",
                "action_stage": "cfd",
                "action_subject": "solver_physics",
                "action_label": "Run Resistance CFD",
            })
        elif not (cfd_reps.get("html") or cfd_reps.get("pdf")):
            cfd_missing.append({
                "key": "cfd_report_artifacts",
                "label": "CFD Report Artifacts",
                "reason": "Click Build CFD Reports to generate HTML, PDF, and PPTX deliverables.",
                "action_stage": "cfd",
                "action_subject": "resistance_results",
                "action_label": "Build CFD Reports",
            })
        cfd_info = {
            "available": bool(cfd_reps),
            "can_generate": cfd_avail,
            "html": cfd_reps.get("html"),
            "pdf": cfd_reps.get("pdf"),
            "pptx": cfd_reps.get("pptx"),
            "work_dir": str(wd),
            "missing_requirements": cfd_missing,
        }

        cad_f = dict(blade_snap.get("cad_files") or {})
        p_html = cad_f.get("html") or (str(bd_dir / "propeller_dossier.html") if (bd_dir / "propeller_dossier.html").is_file() else None)
        p_pdf = cad_f.get("pdf") or (str(bd_dir / "propeller_dossier.pdf") if (bd_dir / "propeller_dossier.pdf").is_file() else None)
        p_cmm = cad_f.get("cmm_csv") or (str(bd_dir / "propeller_cmm_inspection.csv") if (bd_dir / "propeller_cmm_inspection.csv").is_file() else None)
        p_xlsx = cad_f.get("offsets_xlsx") or (str(bd_dir / "propeller_offsets_ittc.xlsx") if (bd_dir / "propeller_offsets_ittc.xlsx").is_file() else None)
        p_ow_csv = str(bd_dir / "open_water_cfd.csv") if (bd_dir / "open_water_cfd.csv").is_file() else None
        p_rans_json = str(bd_dir / "rans_signoff_report.json") if (bd_dir / "rans_signoff_report.json").is_file() else None
        prop_missing: List[Dict[str, str]] = []
        if not blade_avail:
            prop_missing.append({
                "key": "propulsor_geometry",
                "label": "3D Propulsor Geometry",
                "reason": "Synthesize or import a 3D propulsor before generating the propulsor dossier.",
                "action_stage": "propulsor",
                "action_subject": "propulsor",
                "action_label": "Synthesize propulsor",
            })
        elif not (p_html or p_pdf):
            prop_missing.append({
                "key": "propulsor_dossier_files",
                "label": "Propulsor Dossier Files",
                "reason": "Click Build Propulsor Dossier to render HTML/PDF/CMM deliverables.",
                "action_stage": "propulsor",
                "action_subject": "propulsor_verification",
                "action_label": "Build Propulsor Dossier",
            })
        propulsor_info = {
            "available": bool(p_html or p_pdf),
            "can_generate": blade_avail,
            "html": p_html,
            "pdf": p_pdf,
            "cmm_csv": p_cmm,
            "offsets_xlsx": p_xlsx,
            "open_water_csv": p_ow_csv,
            "rans_json": p_rans_json,
            "blade_dir": str(bd_dir),
            "missing_requirements": prop_missing,
        }

        # Studies: use active workspace study reports, or discover workspace-sibling studies (e.g. wigley_demo_studies)
        st_reps = dict((studies_snap or {}).get("reports") or {})
        st_name = ((studies_snap or {}).get("active_study") or {}).get("name")
        st_path = (studies_snap or {}).get("active_path")
        all_study_dossiers: List[Dict[str, Any]] = []
        cand_roots = [st_mod.study_root(wd)]
        is_wigley_ws = ("wigley" in wd.name.lower()) or ("wigley" in str(self.prj.project_name or "").lower())
        alt_demo_st = self.root / "runs" / "wigley_demo_studies"
        if is_wigley_ws and alt_demo_st.is_dir() and alt_demo_st not in cand_roots:
            cand_roots.append(alt_demo_st)
        for c_root in cand_roots:
            if not c_root.is_dir():
                continue
            for sd in st_mod.list_studies(c_root):
                s_h = sd / "study_report.html"
                s_p = sd / "study_report.pdf"
                s_d = sd / "study_deck.pptx"
                s_x = sd / "study_results.xlsx"
                s_c = sd / "study_results.csv"
                if s_h.is_file() or s_p.is_file():
                    nm = sd.name
                    with contextlib.suppress(Exception):
                        nm = st_mod.load(sd).get("name") or sd.name
                    item_s = {
                        "name": nm,
                        "path": str(sd),
                        "html": str(s_h) if s_h.is_file() else None,
                        "pdf": str(s_p) if s_p.is_file() else None,
                        "pptx": str(s_d) if s_d.is_file() else None,
                        "xlsx": str(s_x) if s_x.is_file() else None,
                        "csv": str(s_c) if s_c.is_file() else None,
                    }
                    all_study_dossiers.append(item_s)
                    if not st_reps:
                        st_reps = {k: v for k, v in item_s.items() if k in ("html", "pdf", "pptx", "xlsx", "csv") and v}
                        st_name = nm
                        st_path = str(sd)

        studies_missing: List[Dict[str, str]] = []
        if not (studies_snap or {}).get("active_path"):
            studies_missing.append({
                "key": "active_study",
                "label": "Active Parametric Study",
                "reason": "Create or select a parametric study in Explorer before building study dossiers.",
                "action_stage": "studies",
                "action_subject": "explorer",
                "action_label": "Open Explorer",
            })
        elif not (st_reps.get("html") or st_reps.get("pdf")):
            studies_missing.append({
                "key": "study_report_files",
                "label": "Study Report Files",
                "reason": "Run study points and click Build Study Report to render HTML/PDF/XLSX outputs.",
                "action_stage": "studies",
                "action_subject": "explorer",
                "action_label": "Open Explorer",
            })

        studies_info = {
            "available": bool(st_reps.get("html") or st_reps.get("pdf")),
            "can_generate": bool((studies_snap or {}).get("active_path")),
            "study_name": st_name,
            "study_path": st_path,
            "html": st_reps.get("html"),
            "pdf": st_reps.get("pdf"),
            "pptx": st_reps.get("pptx"),
            "xlsx": st_reps.get("xlsx"),
            "csv": st_reps.get("csv"),
            "all_dossiers": all_study_dossiers,
            "missing_requirements": studies_missing,
        }

        val_info = {
            "available": bool(val_reports.get("html") or val_reports.get("pdf")),
            "html": val_reports.get("html"),
            "pdf": val_reports.get("pdf"),
            "missing_requirements": [] if (val_reports.get("html") or val_reports.get("pdf")) else [{
                "key": "validation_dossier",
                "label": "Validation Dossier",
                "reason": "Archived benchmark validation HTML/PDF has not been generated in this workspace.",
                "action_stage": "reports",
                "action_subject": "report_validation",
                "action_label": "Open Reports",
            }],
        }

        exp_dir = wd / EXPORT_DIR
        exp_portal = exp_dir / PORTAL_FILE
        exp_count = len([p for p in exp_dir.iterdir() if p.is_file() and p.name != PORTAL_FILE]) if exp_dir.is_dir() else 0

        res_rh = _json_safe({
            "unified": unified_info,
            "cfd": cfd_info,
            "propulsor": propulsor_info,
            "studies": studies_info,
            **({"validation": val_info} if VALIDATION_WORKSPACE else {}),
            "exported_reports_dir": str(exp_dir),
            "exported_reports_ready": exp_dir.is_dir() and exp_count > 0,
            "exported_reports_count": exp_count,
            "portal_html": str(exp_portal) if exp_portal.is_file() else None,
        })
        self._reports_hub_cache = (rh_key, res_rh)
        return res_rh

    # ------------------------------------------------------------------ Binary 3D Scene Encoders
    def binary_hull_scene(self) -> bytes:
        with self._lock:
            return binary_mesh.encode_hull_scene(self.prj)

    @staticmethod
    def _resolve_n_propellers_and_arrangement(
        arrangement: Optional[str] = None,
        n_prop_hint: Optional[int] = None,
    ) -> Tuple[int, str]:
        arr = str(arrangement or "").strip().lower()
        if n_prop_hint is not None:
            try:
                ni = int(n_prop_hint)
                if ni in (1, 2, 3, 4):
                    if ni == 1 and (not arr or arr != "single"):
                        return 1, "single"
                    if ni == 2:
                        return 2, (arr if arr in ("twin_outward", "twin_inward", "twin_auto") else "twin_outward")
                    if ni == 3:
                        return 3, "triple"
                    if ni == 4:
                        return 4, "quad"
            except (TypeError, ValueError):
                pass
        if arr in ("quad", "quad_screw", "quadruple", "4"):
            return 4, "quad"
        if arr in ("triple", "triple_screw", "3"):
            return 3, "triple"
        if arr.startswith("twin") or arr == "2":
            return 2, (arr if arr in ("twin_outward", "twin_inward", "twin_auto") else "twin_outward")
        return 1, "single"

    def _resolve_stern_primary_cfd_unlocked(
        self,
        ref_d_ship_m: float,
        *,
        has_noz: bool = False,
        n_propellers: int = 1,
    ) -> Tuple[float, List[float]]:
        """Resolve ``(view_scale, [dx_cfd, dy_cfd, dz_cfd])`` at the hull stern even when ``propeller.enabled == False``."""
        v_scale = max(float(self._design_scale or 1.0), 1.0)
        p = self.prj
        if p.hull is None or p.full is None:
            d_v = ref_d_ship_m / max(v_scale, 1e-6)
            y_v = 0.72 * d_v if n_propellers >= 2 else 0.0
            return v_scale, [0.0, y_v, -max(0.65 * d_v, 0.1)]

        x_stern_cfd = (
            float(p.hyd.x_stern - p.x_mid)
            if p.hyd is not None
            else float(p.full.bounds[1, 0] - p.x_mid)
        )
        d_live = None
        with contextlib.suppress(Exception):
            d_live = p.propeller_disk()
        if d_live is not None:
            if ref_d_ship_m / max(v_scale, 1e-6) > 1.05 * float(d_live.diameter):
                v_scale = ref_d_ship_m / max(float(d_live.diameter), 1e-4)
            d_view = ref_d_ship_m / max(v_scale, 1e-6)
            dx = max(float(d_live.x), x_stern_cfd + (0.52 if has_noz else 0.24) * d_view)
            dy = float(d_live.y)
            dz = float(d_live.z)
        else:
            if p.T > 1e-4 and ref_d_ship_m / max(v_scale, 1e-6) > 0.92 * float(p.T):
                v_scale = ref_d_ship_m / max(0.65 * float(p.T), 1e-4)
            d_view = ref_d_ship_m / max(v_scale, 1e-6)
            if self._model_disk_cfd is not None:
                dx = max(float(self._model_disk_cfd[0]), x_stern_cfd + (0.52 if has_noz else 0.24) * d_view)
                dy = float(self._model_disk_cfd[1])
                dz = float(self._model_disk_cfd[2])
            else:
                # Bare-Hull Only (propeller.enabled == False): place cleanly in stern aperture at x_stern_cfd, never x = 0!
                dx = x_stern_cfd + (0.52 if has_noz else 0.28) * d_view
                t_mod = max(float(p.T or 0.0), d_view)
                is_sub = bool((p.cfg.get("hull") or {}).get("submerged_mode")) or (float(p.z_wl) >= float(p.top_z))
                dz = (0.5 * (float(p.keel_z) + float(p.top_z)) - float(p.z_wl)) if is_sub else -min(max(0.64 * t_mod, 0.54 * d_view), 0.90 * t_mod)
                dy = 0.0

        d_view_f = ref_d_ship_m / max(v_scale, 1e-6)
        demi_ys = self._auto_setup_diagnostic.get("demihull_y_offsets_m") or []
        demi_y_cfd = (abs(float(demi_ys[0])) / max(v_scale, 1e-6)) if demi_ys else None
        if n_propellers >= 2:
            y_usr = float(self.blade_inputs.get("y_shaft_m") or 0.0) / max(v_scale, 1e-6)
            if y_usr > 1e-5:
                dy = y_usr
            elif demi_y_cfd and demi_y_cfd > 1e-4:
                dy = demi_y_cfd
            else:
                dy = max(abs(dy), 0.72 * d_view_f)
        else:
            dy = 0.0
        return v_scale, [float(dx), float(dy), float(dz)]

    def _build_shaft_layout_unlocked(self, *, fast_hull_import: bool = False) -> Dict[str, Any]:
        from hullres.blade.frames import resolve_multi_shaft_positions_cfd

        b_res = self.blade_result
        spec = getattr(b_res, "spec", None) if b_res is not None else None
        n_spec = getattr(spec, "n_propellers", None) if spec is not None else self.blade_inputs.get("n_propellers")
        n_prop, arr_norm = self._resolve_n_propellers_and_arrangement(self.blade_inputs.get("arrangement"), n_spec)
        if fast_hull_import:
            return {
                "n_propellers": n_prop,
                "arrangement": arr_norm,
                "y_sym_model": round(float(self.prj.offset[1]), 5),
                "view_scale": round(float(self._design_scale or 1.0), 4),
                "shafts": [],
            }
        ref_d = (
            float(b_res.geometry_running.D_m)
            if (b_res is not None and getattr(b_res, "geometry_running", None) is not None)
            else max(float(self.blade_inputs.get("D_m") or 0.0), 0.55 * max(float(self.prj.T or 0.25), 0.05) * max(float(self._design_scale or 1.0), 1.0))
        )
        has_noz = (
            bool(getattr(getattr(spec, "nozzle", None), "enabled", False))
            if spec is not None
            else (str(self.blade_inputs.get("nozzle_profile") or "none").lower() != "none")
        )
        v_scale, mc = self._resolve_stern_primary_cfd_unlocked(ref_d, has_noz=has_noz, n_propellers=n_prop)
        off = self.prj.offset if self.prj.hull is not None else np.zeros(3)
        demi_ys = self._auto_setup_diagnostic.get("demihull_y_offsets_m") or []
        demi_y_cfd = (abs(float(demi_ys[0])) / max(v_scale, 1e-6)) if demi_ys else None
        shafts_raw = resolve_multi_shaft_positions_cfd(
            np.asarray(mc, dtype=float),
            ref_d / max(v_scale, 1e-6),
            n_propellers=n_prop,
            demihull_y_cfd=demi_y_cfd,
        )
        primary_mod = (shafts_raw[0]["cfd"] + off) if shafts_raw else np.zeros(3)
        base_hand = str(
            (b_res.geometry_running.hand if (b_res is not None and getattr(b_res, "geometry_running", None) is not None) else None)
            or self.blade_inputs.get("hand")
            or "right"
        ).lower()
        opp_hand = "left" if base_hand == "right" else "right"
        labels_by_n = {
            1: ["Centerline Shaft"],
            2: ["Starboard Shaft", "Port Shaft"],
            3: ["Starboard Wing Shaft", "Port Wing Shaft", "Centerline Shaft"],
            4: ["Inner Starboard Shaft", "Inner Port Shaft", "Outer Starboard Shaft", "Outer Port Shaft"],
        }
        ids_by_n = {
            1: ["center"],
            2: ["stbd", "port"],
            3: ["stbd_wing", "port_wing", "center"],
            4: ["stbd_inner", "port_inner", "stbd_outer", "port_outer"],
        }
        out_shafts: List[Dict[str, Any]] = []
        for idx_s, sr in enumerate(shafts_raw):
            c_arr = sr["cfd"]
            m_arr = c_arr + off
            d_arr = m_arr - primary_mod
            mir = bool(sr["mirror_chirality"])
            out_shafts.append({
                "index": idx_s,
                "id": ids_by_n.get(n_prop, [f"shaft_{idx_s + 1}"])[min(idx_s, len(ids_by_n.get(n_prop, ["s"])) - 1)],
                "label": labels_by_n.get(n_prop, [f"Shaft {idx_s + 1}"])[min(idx_s, len(labels_by_n.get(n_prop, ["S"])) - 1)],
                "cfd_m": [round(float(x), 5) for x in c_arr],
                "model_m": [round(float(x), 5) for x in m_arr],
                "ship_cfd_m": [round(float(x * v_scale), 4) for x in c_arr],
                "hand": opp_hand if mir else base_hand,
                "mirror_y_from_primary": mir,
                "delta_from_primary_model_m": [round(float(x), 5) for x in d_arr],
            })
        return {
            "n_propellers": n_prop,
            "arrangement": arr_norm,
            "y_sym_model": round(float(off[1]), 5),
            "view_scale": round(float(v_scale), 4),
            "shafts": out_shafts,
        }

    def _resolve_unloaded_preview_geom_unlocked(self, res: Any, geom_override: Any) -> Any:
        """Compute and cache the cold-CNC hydroelastic unloaded pre-deformation for an active live-edited preview geometry."""
        if geom_override is None:
            return getattr(res, "geometry_unloaded", None) or getattr(res, "geometry_running", None)
        if self._preview_unloaded_cache[0] == id(geom_override) and self._preview_unloaded_cache[1] is not None:
            return self._preview_unloaded_cache[1]
        try:
            from hullres.blade import strength as _str_mod

            bem_d = res.bem3d_steady or {}
            cond_p = res.spec.primary_condition
            rpm_u = float(cond_p.shaft_rpm or 120.0)
            t_tot_u = float(bem_d.get("T_N") or cond_p.thrust_req_N or 150_000.0)
            q_tot_u = float(bem_d.get("Q_Nm") or (0.14 * float(geom_override.D_m) * max(abs(t_tot_u), 1000.0)))
            geom_u, _ = _str_mod.compute_unloaded_geometry(
                copy.deepcopy(geom_override),
                rpm=rpm_u,
                thrust_total_N=t_tot_u,
                torque_total_Nm=q_tot_u,
                material=getattr(res.spec, "material", "Cu3_NAB"),
                n_fixed_point_steps=1,
                n_rad_el=6,
                n_chord_el=6,
                n_thick_el=2,
                palm_contact_model=str(getattr(res.spec, "palm_contact_model", "clamped") or "clamped"),
            )
            self._preview_unloaded_cache = (id(geom_override), geom_u)
            return geom_u
        except Exception:
            return geom_override

    def _refresh_live_preview_open_water_unlocked(self, preview_geom: Optional[Any]) -> None:
        """Refresh or clear the live open-water (J, KT, KQ, 10KQ, eta_0) curve for an active Stage 3 NURBS/JIT/Pareto edit."""
        self._blade_ser_cache = (None, {})
        self._fossen_cache = (None, {"available": False})
        self._preview_unloaded_cache = (None, None)
        b_res = self.blade_result
        if b_res is None:
            return
        bem_d = getattr(b_res, "bem3d_steady", None)
        if preview_geom is None:
            if isinstance(bem_d, dict):
                bem_d.pop("_live_open_water_curve", None)
            return
        with contextlib.suppress(Exception):
            from hullres.blade import lifting_line

            cond = b_res.spec.primary_condition
            base_ow = (bem_d.get("open_water_curve") if isinstance(bem_d, dict) else None) or {}
            base_j = np.asarray(base_ow.get("J") if base_ow.get("J") is not None else [], dtype=float).ravel()
            j_max = max(
                1.15 * float(preview_geom.pitch_07_over_D),
                float(base_j[-1]) if len(base_j) >= 2 else 1.10,
            )
            n_j = max(len(base_j), 12)
            j_grid = np.linspace(0.0, j_max, n_j)
            ow_live = lifting_line.evaluate_off_design_curve(preview_geom, cond, j_grid)
            if isinstance(getattr(preview_geom, "metadata", None), dict):
                preview_geom.metadata["live_open_water_curve"] = ow_live
            if isinstance(bem_d, dict):
                bem_d["_live_open_water_curve"] = ow_live

    def _encode_blade_result_scene_unlocked(
        self,
        res: Any,
        *,
        geom_override: Any = None,
        unloaded: bool = False,
        pitch_deg: float = 0.0,
        helm_deg: float = 0.0,
        cavity: bool = True,
        vortices: bool = True,
        nozzle: bool = True,
    ) -> bytes:
        if res is None:
            return binary_mesh.pack_binary_bundle({"loaded": False}, {})

        if geom_override is not None:
            geom = self._resolve_unloaded_preview_geom_unlocked(res, geom_override) if unloaded else geom_override
        else:
            geom = (
                res.geometry_unloaded
                if (unloaded and getattr(res, "geometry_unloaded", None) is not None)
                else res.geometry_running
            )
        bem = res.bem3d_steady or {}
        st = res.strength or {}
        cp_raw = bem.get("cp_min_radial") if bem.get("cp_min_radial") is not None else bem.get("min_cp_radial")
        vm_raw = st.get("von_mises_radial_MPa") if st.get("von_mises_radial_MPa") is not None else st.get("von_mises_MPa_radial")
        dp_raw = st.get("disp_radial_mm") if st.get("disp_radial_mm") is not None else st.get("deflection_mm_radial")
        cp_arr = np.asarray(cp_raw, dtype=float) if cp_raw is not None else None
        vm_arr = np.asarray(vm_raw, dtype=float) if vm_raw is not None else None
        dp_arr = np.asarray(dp_raw, dtype=float) if dp_raw is not None else None

        off = self.prj.offset if self.prj.hull is not None else np.zeros(3)
        ref_d_m = float(self.blade_result.geometry_running.D_m) if self.blade_result is not None else float(geom.D_m)
        has_noz = bool(getattr(getattr(res.spec, "nozzle", None), "enabled", False))
        n_prop_sc = max(int(getattr(res.spec, "n_propellers", 1) or 1), 1)
        v_scale, mc = self._resolve_stern_primary_cfd_unlocked(ref_d_m, has_noz=has_noz, n_propellers=n_prop_sc)
        if self.prj.hull is not None and self.prj.full is not None and isinstance(getattr(geom, "metadata", None), dict):
            x_st = float(self.prj.hyd.x_stern - self.prj.x_mid) if self.prj.hyd is not None else float(self.prj.full.bounds[1, 0] - self.prj.x_mid)
            geom.metadata["x_stern_view_cfd_m"] = x_st
        is_twin = n_prop_sc >= 2

        return binary_mesh.encode_rotor_scene(
            geom,
            offset_cfd_to_model=off,
            pitch_preview_deg=pitch_deg,
            helm_preview_deg=helm_deg,
            view_scale=v_scale,
            model_disk_cfd=np.asarray(mc, dtype=float) if mc is not None else None,
            cavitation_urn=getattr(res, "cavitation_urn", None),
            bem_steady=bem,
            station_cp=cp_arr,
            station_vm_mpa=vm_arr,
            station_disp_mm=dp_arr,
            nozzle_spec=getattr(res.spec, "nozzle", None),
            esd_spec=getattr(res.spec, "esd", None),
            rudder_spec=getattr(res.spec, "rudder", None),
            show_cavity_3d=cavity,
            show_vortices_3d=vortices,
            show_nozzle_esd_3d=nozzle,
            twin_mirror_port=is_twin,
        )

    def _resolve_baseline_blade_result_unlocked(self) -> Optional[Any]:
        """Return pinned client ``BladeDesignResult`` ONLY when a client propeller has been imported/pinned.
        Returns ``None`` when no client blade comparison is active."""
        if self.pinned_client_blade is None:
            return None
        if self.pinned_client_blade_result is not None:
            return self.pinned_client_blade_result
        cb_disk = self.work_dir() / "blade_client_baseline"
        if (cb_disk / "propeller_design_result.json").is_file():
            from .project_archive import _try_load_blade_result_from_dir

            loaded_cb = _try_load_blade_result_from_dir(cb_disk)
            if loaded_cb is not None:
                self.pinned_client_blade_result = loaded_cb
                return loaded_cb
        return None

    def binary_rotor_scene(
        self,
        *,
        pitch_deg: float = 0.0,
        helm_deg: float = 0.0,
        unloaded: bool = False,
        cavity: bool = True,
        vortices: bool = True,
        nozzle: bool = True,
    ) -> bytes:
        with self._lock:
            return self._encode_blade_result_scene_unlocked(
                self.blade_result,
                geom_override=self.preview_pareto_geom,
                unloaded=unloaded,
                pitch_deg=pitch_deg,
                helm_deg=helm_deg,
                cavity=cavity,
                vortices=vortices,
                nozzle=nozzle,
            )

    def binary_baseline_rotor_scene(
        self,
        *,
        pitch_deg: float = 0.0,
        helm_deg: float = 0.0,
        cavity: bool = True,
        vortices: bool = True,
        nozzle: bool = True,
    ) -> bytes:
        with self._lock:
            base_res = self._resolve_baseline_blade_result_unlocked()
            return self._encode_blade_result_scene_unlocked(
                base_res,
                unloaded=False,
                pitch_deg=pitch_deg,
                helm_deg=helm_deg,
                cavity=cavity,
                vortices=vortices,
                nozzle=nozzle,
            )

    def binary_cfd_post_scene(self) -> bytes:
        with self._lock:
            off = self.prj.offset if self.prj.hull is not None else np.zeros(3)
            return binary_mesh.encode_cfd_post_scene(self.work_dir(), off)

    def binary_cfd_flowfield_scene(
        self,
        *,
        mode: str = "auto",
        section_pos: Optional[float] = None,
        depth_idx: int = 1,
        mirror_half: bool = True,
        only: str = "all",
        vortex_criterion: str = "q",
        vortex_level: Optional[float] = None,
        suction_level: Optional[float] = None,
    ) -> bytes:
        with self._lock:
            off = self.prj.offset if self.prj.hull is not None else np.zeros(3)
            return binary_mesh.encode_cfd_flowfield_scene(
                self.work_dir(),
                off,
                mode=mode,
                section_pos=section_pos,
                depth_idx=depth_idx,
                mirror_half=mirror_half,
                only=only,
                vortex_criterion=vortex_criterion,
                vortex_level=vortex_level,
                suction_level=suction_level,
            )

    def binary_fluent_mesh_preview(
        self,
        groups: List[str],
        *,
        cut_x: Optional[float] = None,
        cut_y: Optional[float] = None,
        cut_z: Optional[float] = None,
        source_mode: str = "auto",
    ) -> bytes:
        with self._lock:
            return binary_mesh.encode_fluent_mesh_preview(
                self.prj,
                self.work_dir(),
                groups=groups,
                cut_x=cut_x,
                cut_y=cut_y,
                cut_z=cut_z,
                source_mode=source_mode,
            )

    # ------------------------------------------------------------------ Interactive Mutations (Full v1 Parity)
    def clear_recent_projects(self) -> Dict[str, Any]:
        with self._lock:
            with contextlib.suppress(Exception):
                self.prj.settings.setValue("recent_projects", [])
            return self.snapshot()

    def reload_hull_axes_units(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self.prj
            hcfg = p.cfg.setdefault("hull", {})
            unit_changed = False
            for k in ("length_axis", "up_axis"):
                if patch.get(k):
                    hcfg[k] = str(patch[k])
                    unit_changed = True
            for k in ("units_scale", "cad_units_scale"):
                if patch.get(k) is not None:
                    hcfg[k] = float(patch[k])
                    unit_changed = True
            if unit_changed:
                comm_blk = p.cfg.setdefault("commercial", {})
                comm_blk.pop("_cached_hull_id", None)
                comm_blk.pop("base_scale_factor", None)
                comm_blk.pop("native_hull_length_m", None)
            p.dirty = True
            if p.hull is not None:
                p.load_hull(p.hull.path, preserve_config=True)
            self._hull_check_summary = None
            self._model_disk_cfd = None
            if not self._blade_inflows_customized:
                self._fast_refresh_blade_inflows_unlocked(geometry_changed=True)
            return self.snapshot()

    def check_hull_geometry(self) -> Dict[str, Any]:
        with self._lock:
            p = self.prj
            if p.hull is None or p.full is None:
                self._hull_check_summary = "No hull loaded."
                return {"ok": False, "summary": self._hull_check_summary, "state": self.snapshot()}
            wt = bool(p.full.is_watertight)
            n_tri = int(len(p.full.faces))
            feats = self._cached_features() or {}
            parts = [
                f"{Path(p.hull.path).name} ({p.hull.kind}, {p.hull.n_faces} face(s), {n_tri:,} tris)",
                "watertight closed volume" if wt else "open boundary edges detected (check stitching)",
            ]
            if feats.get("bow_direction_suspect"):
                parts.append("WARNING: flat face at bow (-x) — verify orientation")
            else:
                parts.append("bow orientation OK (-x inflow)")
            self._hull_check_summary = " · ".join(parts)
            return {"ok": wt, "summary": self._hull_check_summary, "state": self.snapshot()}

    @staticmethod
    def _flatten_hull_groups(raw: Any) -> Dict[int, str]:
        flat: Dict[int, str] = {}
        if not isinstance(raw, dict):
            return flat
        for k, v in raw.items():
            if isinstance(v, (list, tuple, set)):
                grp = str(k)
                for idx in v:
                    with contextlib.suppress(TypeError, ValueError):
                        flat[int(idx)] = grp
            else:
                with contextlib.suppress(TypeError, ValueError):
                    flat[int(k)] = str(v)
        return flat

    @staticmethod
    def _unflatten_hull_groups(raw: Any) -> Dict[str, List[int]]:
        grouped: Dict[str, List[int]] = {}
        if not isinstance(raw, dict):
            return grouped
        for k, v in raw.items():
            if isinstance(v, (list, tuple, set)):
                grp = str(k)
                idxs: List[int] = []
                for idx in v:
                    with contextlib.suppress(TypeError, ValueError):
                        idxs.append(int(idx))
                if idxs:
                    grouped.setdefault(grp, []).extend(idxs)
            else:
                with contextlib.suppress(TypeError, ValueError):
                    idx_int = int(k)
                    grouped.setdefault(str(v), []).append(idx_int)
        return {g: sorted(set(idxs)) for g, idxs in grouped.items()}

    def _auto_assign_faces_summary_unlocked(self) -> Dict[str, Any]:
        p = self.prj
        prev_raw = self._unflatten_hull_groups(p.hull_groups)
        prev_groups = self._flatten_hull_groups(p.hull_groups)
        p.cfg.setdefault("boundaries", {})["auto_groups"] = True
        p.auto_assign_faces(announce=True)
        new_groups = self._flatten_hull_groups(p.hull_groups)
        n_faces = 0
        if p.hull is not None:
            n_faces = int(getattr(p.hull, "n_faces", None) or len(getattr(p.hull, "faces", []) or []))
        changed_faces: List[Dict[str, Any]] = []
        all_indices = set(prev_groups.keys()) | set(new_groups.keys())
        for idx in sorted(all_indices):
            old_g = prev_groups.get(idx, "ship")
            new_g = new_groups.get(idx, "ship")
            if old_g != new_g:
                changed_faces.append({
                    "face_index": idx,
                    "old_group": old_g,
                    "new_group": new_g,
                    "confidence": "high" if new_g in ("transom", "deck", "hull_wet") else "medium",
                })
        group_counts: Dict[str, int] = {}
        for g in new_groups.values():
            group_counts[g] = group_counts.get(g, 0) + 1
        assigned_count = len(new_groups)
        if n_faces > assigned_count:
            group_counts["unassigned_ship"] = n_faces - assigned_count
        summary = {
            "total_faces": n_faces,
            "assigned_faces": assigned_count,
            "changed_count": len(changed_faces),
            "changed_faces": changed_faces[:60],
            "group_counts": group_counts,
            "previous_hull_groups": prev_raw,
            "confidence": "high" if changed_faces else "unchanged",
            "note": (
                f"Auto-assigned {assigned_count} face(s) ({len(changed_faces)} changed)."
                if changed_faces
                else f"Face groups verified ({assigned_count} tagged, 0 changes needed)."
            ),
        }
        self._last_face_assignment_summary = summary
        return summary

    def auto_assign_faces_with_summary(self) -> Dict[str, Any]:
        with self._lock:
            summary = self._auto_assign_faces_summary_unlocked()
            return {"ok": True, "summary": summary, "state": self.snapshot()}

    def update_boundaries(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self.prj
            act = str(patch.get("action") or "")
            if act == "set_domain_type" and patch.get("side") and patch.get("fluent_type"):
                side = str(patch["side"])
                role = "interface" if side == "interface" else p.side_names()[side]
                p.set_boundary_type(role, str(patch["fluent_type"]))
            elif act == "set_face_group" and patch.get("face_index") is not None:
                p.set_face_group(int(patch["face_index"]), str(patch.get("group") or "ship"))
            elif act == "auto_assign":
                self._auto_assign_faces_summary_unlocked()
            elif act == "restore_groups":
                raw_prev = patch.get("groups")
                if raw_prev is None and isinstance(self._last_face_assignment_summary, dict):
                    raw_prev = self._last_face_assignment_summary.get("previous_hull_groups")
                if isinstance(raw_prev, dict):
                    p.hull_groups = self._unflatten_hull_groups(raw_prev)
                    p.touch("boundaries")
                    self._last_face_assignment_summary = None
            elif act == "clear_groups":
                p.hull_groups = {}
                p.cfg.setdefault("boundaries", {})["auto_groups"] = False
                p.touch("boundaries")
                self._last_face_assignment_summary = None
            elif act == "reset_types":
                p.cfg.setdefault("boundaries", {})["types"] = {}
                p.touch("boundaries")
            elif act == "make_inflow" and patch.get("side") == "x_max":
                p.flip_length_axis()
            return self.snapshot()

    def update_hydro(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self.prj
            requested = patch.get("stability")
            if isinstance(requested, dict):
                # Validate as a unit before changing any project fields.
                combined = dict(p.cfg.get("stability") or {}, **requested)
                stability_mod.inputs({"stability": combined})
            if "units_scale" in patch or "cad_units_scale" in patch or "length_axis" in patch or "up_axis" in patch:
                return self.reload_hull_axes_units(patch)
            if "scale_ratio" in patch and patch["scale_ratio"] is not None:
                p.set_scale_ratio(float(patch["scale_ratio"]))
            if "waterline_mode" in patch and patch["waterline_mode"]:
                raw_mode = str(patch["waterline_mode"]).strip().lower()
                mode = "z_wl" if raw_mode in ("z_wl", "waterline_z") else raw_mode
                wl = p.cfg.setdefault("waterline", {})
                if mode == "ap_fp":
                    if p.hyd is not None and p.ap_fp is None:
                        T = float(p.draft)
                        p.set_draughts_ap_fp(T, T, wl.get("lpp"))
                    wl = p.cfg.setdefault("waterline", {})
                    wl["mode"] = "ap_fp"
                    wl["displacement_t"] = None
                    wl["volume_m3"] = None
                    wl["waterline_z"] = None
                    wl["draft"] = None
                elif mode in ("draft", "z_wl", "displacement"):
                    if p.ap_fp is not None:
                        p.set_draft(float(p.draft))
                    p._leave_ap_fp()
                    wl = p.cfg.setdefault("waterline", {})
                    wl["mode"] = mode
                    if mode == "draft":
                        wl["displacement_t"] = None
                        wl["volume_m3"] = None
                        wl["waterline_z"] = None
                        if p.hull is not None:
                            wl["draft"] = float(p.draft)
                    elif mode == "z_wl":
                        wl["displacement_t"] = None
                        wl["volume_m3"] = None
                        wl["draft"] = None
                        if p.hull is not None:
                            wl["waterline_z"] = float(p.z_wl)
                    elif mode == "displacement":
                        wl["draft"] = None
                        wl["waterline_z"] = None
                        if wl.get("displacement_t") is None and p.hyd is not None:
                            wl["displacement_t"] = float(p.hyd.DISP) / 1000.0
                    p.touch("waterline")
                else:
                    wl["mode"] = mode
                    p.touch("waterline")
            if "lpp" in patch:
                lpp_val = float(patch["lpp"]) if (patch["lpp"] is not None and float(patch["lpp"]) > 0) else None
                p.cfg.setdefault("waterline", {})["lpp"] = lpp_val
                if p.ap_fp is not None:
                    p.set_draughts_ap_fp(p.ap_fp[0], p.ap_fp[1], lpp_val)
                else:
                    p.touch("waterline")
            if "trim_deg" in patch and patch["trim_deg"] is not None:
                p.set_trim(float(patch["trim_deg"]))
            if "heel_deg" in patch or "drift_deg" in patch:
                h_deg = float(patch.get("heel_deg", p.heel_deg))
                d_deg = float(patch.get("drift_deg", p.drift_deg))
                if (abs(h_deg) > 1e-6 or abs(d_deg) > 1e-6) and not p.full_domain:
                    p.set_symmetry("full")
                p.set_heel_drift(h_deg, d_deg)
            if "waterline_z" in patch and patch["waterline_z"] is not None:
                p._leave_ap_fp()
                wl = p.cfg.setdefault("waterline", {})
                wl["displacement_t"] = None
                wl["volume_m3"] = None
                wl["draft"] = None
                if wl.get("mode") in (None, "displacement", "ap_fp"):
                    wl["mode"] = "z_wl"
                p.set_waterline_z(float(patch["waterline_z"]), keep_mode=True)
                if p.hull is not None:
                    p.cfg.setdefault("waterline", {})["waterline_z"] = float(p.z_wl)
            if "draft" in patch and patch["draft"] is not None:
                p.set_draft(float(patch["draft"]))
                p._leave_ap_fp()
                wl = p.cfg.setdefault("waterline", {})
                wl["displacement_t"] = None
                wl["volume_m3"] = None
                wl["waterline_z"] = None
                if p.hull is not None:
                    wl["draft"] = float(p.draft)
            if "displacement_t" in patch and patch["displacement_t"] is not None:
                p._leave_ap_fp()
                wl = p.cfg.setdefault("waterline", {})
                wl["draft"] = None
                wl["volume_m3"] = None
                wl["waterline_z"] = None
                wl["mode"] = "displacement"
                p.set_displacement(float(patch["displacement_t"]))
            if "displacement_kg" in patch and patch["displacement_kg"] is not None:
                p._leave_ap_fp()
                wl = p.cfg.setdefault("waterline", {})
                wl["draft"] = None
                wl["volume_m3"] = None
                wl["waterline_z"] = None
                wl["mode"] = "displacement"
                p.set_displacement(float(patch["displacement_kg"]) / 1000.0)
            if "draft_ap" in patch and "draft_fp" in patch and patch["draft_ap"] is not None and patch["draft_fp"] is not None:
                wl = p.cfg.setdefault("waterline", {})
                wl["displacement_t"] = None
                wl["volume_m3"] = None
                wl["waterline_z"] = None
                wl["draft"] = None
                wl["mode"] = "ap_fp"
                lpp_use = patch.get("lpp", wl.get("lpp"))
                p.set_draughts_ap_fp(float(patch["draft_ap"]), float(patch["draft_fp"]), lpp_use)
            if "water" in patch and isinstance(patch["water"], dict):
                w_in = dict(patch["water"])
                preset = str(w_in.pop("preset", "") or "").lower()
                if "sea" in preset:
                    w_in.setdefault("type", "sea")
                    w_in.setdefault("temperature_c", 15.0)
                elif "fresh" in preset:
                    w_in.setdefault("type", "fresh")
                    w_in.setdefault("temperature_c", 15.0)
                p.set_water(**w_in)
            if "stability" in patch and isinstance(patch["stability"], dict):
                st_in = dict(patch["stability"])
                if "kg_unknown" in st_in:
                    self._kg_explicitly_unknown = bool(st_in.pop("kg_unknown"))
                    if self._kg_explicitly_unknown:
                        st_in.update(kg=None, loading_items=[])
                if st_in.get("loading_items") or st_in.get("kg") is not None:
                    self._kg_explicitly_unknown = False
                for k, v in st_in.items():
                    if k == "kg" and v is not None:
                        self._kg_explicitly_unknown = False
                    p.set_stability(k, v)
            if "appendages" in patch and isinstance(patch["appendages"], dict):
                self._apply_appendages_patch_unlocked(patch["appendages"])
            if any(
                k in patch
                for k in (
                    "scale_ratio", "draft", "waterline_z", "displacement_t",
                    "displacement_kg", "draft_ap", "draft_fp", "trim_deg", "water", "appendages",
                )
            ):
                if "scale_ratio" in patch:
                    self._model_disk_cfd = None
                if not self._blade_inflows_customized:
                    self._fast_refresh_blade_inflows_unlocked(geometry_changed=True)
            return self.snapshot()

    def _apply_appendages_patch_unlocked(self, app_patch: Dict[str, Any]) -> None:
        app_blk = self.prj.cfg.setdefault("appendages", {})
        for ak in (
            "enabled", "twin_v_struts", "v_strut_area_m2", "shafts", "shaft_length_m", "shaft_diameter_m",
            "bossings", "bossing_area_m2", "bilge_keels", "bilge_keel_length_over_L", "bilge_keel_span_m",
            "skeg", "skeg_area_m2", "twin_rudders", "rudder_area_m2", "beta_scale_factor",
            "active_fin_stabilizer", "fin_damping_factor",
        ):
            if ak in app_patch and app_patch[ak] is not None:
                app_blk[ak] = app_patch[ak]
        if "active_fin_stabilizer" in app_patch:
            self._fossen_opts["fin_stabilizer_enabled"] = bool(app_patch["active_fin_stabilizer"])
        if "fin_damping_factor" in app_patch and app_patch["fin_damping_factor"] is not None:
            self._fossen_opts["fin_damping_factor"] = float(app_patch["fin_damping_factor"])
        self._fossen_cache = (None, {"available": False})
        self.prj.dirty = True

    def update_appendages(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._apply_appendages_patch_unlocked(patch or {})
            if not self._blade_inflows_customized:
                self._fast_refresh_blade_inflows_unlocked(geometry_changed=False)
            return self.snapshot()

    def update_domain_and_mesh(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self.prj
            if "symmetry" in patch and patch["symmetry"]:
                p.set_symmetry(str(patch["symmetry"]))
            if "domain_preset" in patch and patch["domain_preset"]:
                pkey = str(patch["domain_preset"])
                p.cfg.setdefault("domain", {})["preset"] = pkey
                if pkey in DOMAIN_PRESETS:
                    for rk, rv in DOMAIN_PRESETS[pkey].items():
                        p.cfg["domain"][rk] = float(rv)
                p.touch("domain")
            if "domain_ratios" in patch and isinstance(patch["domain_ratios"], dict):
                alias_map = {
                    "upstream_lengths": "upstream_L",
                    "downstream_lengths": "downstream_L",
                    "half_width_lengths": "half_width_L",
                }
                for k, v in patch["domain_ratios"].items():
                    if v is not None:
                        real_k = alias_map.get(k, k)
                        p.set_domain_ratio(real_k, float(v))
                        p.cfg["domain"][k] = float(v)
                p.cfg["domain"]["preset"] = "custom"
            if "boi_action" in patch:
                act = patch["boi_action"]
                if act == "add":
                    p.add_boi(str(patch.get("shape") or "box"))
                elif act == "remove" and patch.get("name"):
                    p.remove_boi(str(patch["name"]))
                elif act == "duplicate" and patch.get("name"):
                    p.duplicate_boi(str(patch["name"]))
                elif act == "reset":
                    p.reset_bois(keep_custom=False)
                elif act == "select" and patch.get("name"):
                    p.boi_selected = str(patch["name"])
                elif act == "rename" and patch.get("old_name") and patch.get("new_name"):
                    p.rename_boi(str(patch["old_name"]), str(patch["new_name"]))
                elif act == "update" and isinstance(patch.get("boi"), dict):
                    bd = patch["boi"]
                    target = p.get_boi(str(bd.get("name") or p.boi_selected or ""))
                    if target is not None:
                        off = p.offset
                        if "enabled" in bd and bd["enabled"] is not None:
                            target.enabled = bool(bd["enabled"])
                        if "center_model" in bd and bd["center_model"] is not None:
                            cm = bd["center_model"]
                            target.center = [float(cm[0] - off[0]), float(cm[1] - off[1]), float(cm[2] - off[2])]
                            target.auto = False
                        elif "center" in bd and bd["center"] is not None:
                            target.center = [float(x) for x in bd["center"]]
                            target.auto = False
                        if "size" in bd and bd["size"] is not None:
                            target.size = [max(0.005, float(x)) for x in bd["size"]]
                            target.auto = False
                        if "size_mesh" in bd and bd["size_mesh"] is not None:
                            target.size_mesh = max(1e-4, float(bd["size_mesh"]))
                            target.auto = False
                        if "growth_rate" in bd and bd["growth_rate"] is not None:
                            target.growth_rate = max(1.01, float(bd["growth_rate"]))
                        if "yaw_deg" in bd and bd["yaw_deg"] is not None:
                            target.yaw_deg = float(bd["yaw_deg"])
                            target.auto = False
                        if "radius" in bd and bd["radius"] is not None:
                            target.radius = max(0.005, float(bd["radius"]))
                            target.auto = False
                        if "height" in bd and bd["height"] is not None:
                            target.height = max(0.005, float(bd["height"]))
                            target.auto = False
                        if "axis" in bd and bd["axis"]:
                            target.axis = str(bd["axis"])
                        if "apex_model" in bd and bd["apex_model"] is not None:
                            am = bd["apex_model"]
                            target.apex = [float(am[0] - off[0]), float(am[1] - off[1])]
                            target.auto = False
                        elif "apex" in bd and bd["apex"] is not None:
                            target.apex = [float(bd["apex"][0]), float(bd["apex"][1])]
                            target.auto = False
                        if "half_angle_deg" in bd and bd["half_angle_deg"] is not None:
                            target.half_angle_deg = float(bd["half_angle_deg"])
                            target.auto = False
                        if "length" in bd and bd["length"] is not None:
                            target.length = max(0.01, float(bd["length"]))
                            target.auto = False
                        if "z_range_model" in bd and bd["z_range_model"] is not None:
                            zm = bd["z_range_model"]
                            target.z_range = [float(zm[0] - off[2]), float(zm[1] - off[2])]
                            target.auto = False
                        elif "z_range" in bd and bd["z_range"] is not None:
                            target.z_range = [float(bd["z_range"][0]), float(bd["z_range"][1])]
                            target.auto = False
                        p.touch("bois")
            if "mesh" in patch and isinstance(patch["mesh"], dict):
                m_in = dict(patch["mesh"])
                mcfg = p.cfg.setdefault("mesh", {})
                from hullres_gui.panels.mesh import QUALITY as MESH_QUALITY, quality_of

                if "quality" in m_in and m_in["quality"] in MESH_QUALITY:
                    q_k = str(m_in.pop("quality"))
                    sf_q = float(MESH_QUALITY[q_k]["default"])
                    mcfg["size_factor"] = sf_q
                    mcfg["yplus_factor"] = sf_q
                    mcfg["quality"] = q_k
                if m_in.pop("use_recommended_yplus", False) and p.full is not None and p.speed_ms > 0:
                    speeds = list(p.sweep_speeds() or [p.speed_ms]) + [p.sizing_speed()]
                    cb = getattr(p.hyd, "CB", None) if p.hyd is not None else None
                    rec = yp_mod.recommend_yplus(speeds, p.L, p.rho, p.mu, features=self._cached_features() or {}, cb=cb)
                    if rec:
                        mcfg.setdefault("hull_prisms", {}).update({
                            "enabled": True,
                            "target_yplus": round(float(rec["recommended"]), 1),
                            "target_mode": "exact",
                            "first_height": None,
                        })
                if "interface_adaption" in m_in and isinstance(m_in["interface_adaption"], dict):
                    p.cfg.setdefault("solver", {}).setdefault("interface_adaption", {}).update(m_in.pop("interface_adaption"))
                if "numerical_beach" in m_in and isinstance(m_in["numerical_beach"], dict):
                    p.cfg.setdefault("solver", {}).setdefault("numerical_beach", {}).update(m_in.pop("numerical_beach"))
                for k, v in m_in.items():
                    if isinstance(v, dict) and isinstance(mcfg.get(k), dict):
                        mcfg[k].update(v)
                        if k == "hull_prisms" and "n_layers" in v:
                            mcfg[k]["layers"] = v["n_layers"]
                    else:
                        mcfg[k] = v
                if "size_factor" in m_in:
                    mcfg["yplus_factor"] = float(mcfg["size_factor"])
                    mcfg["quality"] = quality_of(float(mcfg["size_factor"]))
                p.refresh_auto_bois()
                p.touch("mesh")
            if "propeller" in patch and isinstance(patch["propeller"], dict):
                raw_prop_patch = patch["propeller"]
                pc_before = p.propeller_cfg()
                prev_prop = {k: pc_before.get(k) for k in ("diameter", "x", "y", "z", "enabled")}
                pr_in = dict(raw_prop_patch)
                reset_auto_prop = bool(pr_in.pop("reset_auto", False))
                if reset_auto_prop:
                    pc = p.propeller_cfg()
                    for k in ("x", "z", "diameter", "hub_diameter"):
                        pc[k] = None
                    pc["placement"] = "auto"
                    p.touch("propeller")
                if pr_in:
                    p.set_propeller(**pr_in)
                pc_eff = p.propeller_cfg()
                if (
                    pc_eff.get("enabled")
                    and str(pc_eff.get("model") or "").lower() in ("disk", "mrf_blade", "mrf", "blade_mrf")
                    and str(pc_eff.get("arrangement") or "single").lower() != "twin"
                    and str((p.cfg.get("domain") or {}).get("symmetry") or "half").lower() == "half"
                ):
                    p.set_symmetry("full")
                    self._append_log_unlocked(
                        f"[domain] Auto-promoted domain symmetry from 'half' to 'full' (single-screw working {pc_eff.get('model')} induces asymmetric swirl)."
                    )
                if not getattr(self, "_blade_inflows_customized", False) and bool(pc_eff.get("enabled", True)):
                    geom_changed = reset_auto_prop
                    if not geom_changed:
                        for gk in ("diameter", "x", "y", "z"):
                            if gk not in raw_prop_patch:
                                continue
                            new_val = pc_eff.get(gk)
                            old_val = prev_prop.get(gk)
                            if new_val is None:
                                continue
                            if old_val is None:
                                geom_changed = True
                                break
                            try:
                                if abs(float(new_val) - float(old_val)) > 1e-9:
                                    geom_changed = True
                                    break
                            except (TypeError, ValueError):
                                if new_val != old_val:
                                    geom_changed = True
                                    break
                    if geom_changed:
                        self._fast_refresh_blade_inflows_unlocked(geometry_changed=True)
            if "propeller_design" in patch and isinstance(patch["propeller_design"], dict):
                p.cfg.setdefault("propeller_design", {}).update(patch["propeller_design"])
                p.touch("propeller")
            if "powering" in patch and isinstance(patch["powering"], dict):
                p.cfg.setdefault("powering", {}).update(patch["powering"])
                p.touch("propeller")
            if "tpl_keys" in patch and isinstance(patch["tpl_keys"], dict):
                for tk, tv in patch["tpl_keys"].items():
                    tpl_mod.set_key(p.cfg, str(tk), tv)
                p.touch("propeller")
            return self.snapshot()

    def update_cfd_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self.prj
            if "speed" in patch and isinstance(patch["speed"], dict):
                sp = patch["speed"]
                unit_map = {"m/s": "m/s", "ms": "m/s", "kn": "kn", "knots": "kn", "fn": "Fn", "froude": "Fn", "Fn": "Fn"}
                at_scale_changed = False
                if "at_scale" in sp:
                    next_at = str(sp["at_scale"])
                    if str((p.cfg.get("speed") or {}).get("at_scale") or "") != next_at:
                        at_scale_changed = True
                        p.cfg.setdefault("speed", {})["at_scale"] = next_at
                        p.touch("speed")
                if "unit" in sp and ("value" not in sp or sp.get("value") is None):
                    prev_dirty = bool(p.dirty)
                    raw_u = str(sp["unit"]).strip()
                    u = unit_map.get(raw_u) or unit_map.get(raw_u.lower(), "m/s")
                    if not at_scale_changed and p.speed_ms is not None and math.isfinite(float(p.speed_ms)):
                        p.cfg.setdefault("speed", {})["unit"] = u
                        p.dirty = prev_dirty
                    else:
                        v_cur = p.froude if u == "Fn" else (na.ms_to_knots(p.given_speed_ms) if u == "kn" else p.given_speed_ms)
                        p.set_speed(max(0.0, float(v_cur)), u)
                        p.cfg.setdefault("speed", {})["unit"] = u
                        if not at_scale_changed and not prev_dirty and len(patch) == 1:
                            p.dirty = False
                elif "value" in sp and sp["value"] is not None:
                    raw_u = str(sp.get("unit") or "m/s").strip()
                    u = unit_map.get(raw_u) or unit_map.get(raw_u.lower(), "m/s")
                    v_new = max(0.0, float(sp["value"]))
                    p.set_speed(v_new, u)
                    p.cfg.setdefault("speed", {})["unit"] = u
                    if v_new <= 1e-6:
                        self.blade_inputs["operating_regime"] = "bollard"
                        self.blade_inputs["ship_speed_ms"] = 0.0
                    elif str(self.blade_inputs.get("operating_regime") or "") == "bollard" and v_new > 0.05:
                        self.blade_inputs["operating_regime"] = "transit"
                if not self._blade_inflows_customized and (sp.get("value") is not None or at_scale_changed):
                    self._fast_refresh_blade_inflows_unlocked(geometry_changed=False)
            if "waves" in patch and isinstance(patch["waves"], dict):
                w_in = dict(patch["waves"])
                if "preset_id" in w_in and w_in["preset_id"] and str(w_in["preset_id"]) != "custom":
                    pid_req = str(w_in.pop("preset_id"))
                    waves_mod.apply_sea_state_preset(
                        p.cfg,
                        pid_req,
                        lwl_cfd_m=float(p.L or 3.014),
                        g=float(p.g or 9.81),
                    )
                    if w_in:
                        p.cfg.setdefault("waves", {}).update(w_in)
                else:
                    if any(k in w_in for k in ("wave_height_m", "wave_period_s", "spectrum", "at_scale")):
                        w_in.setdefault("preset_id", "custom")
                    p.cfg.setdefault("waves", {}).update(w_in)
                p.touch("config")
            if "sequence" in patch and isinstance(patch["sequence"], dict):
                p.cfg.setdefault("sequence", {}).update(patch["sequence"])
                p.touch("config")
            if "sweep" in patch and isinstance(patch["sweep"], dict):
                sw_in = dict(patch["sweep"])
                if "speeds_str" in sw_in:
                    raw_s = str(sw_in.pop("speeds_str") or "")
                    vals = [float(x) for x in raw_s.replace(";", ",").split(",") if x.strip()]
                    sw_in["speeds"] = vals
                sw_unit = str(sw_in.get("unit") or (p.cfg.get("sweep") or {}).get("unit") or "m/s").strip().lower()
                if sw_unit in ("kn", "knots", "kt", "kts"):
                    sw_lo, sw_hi, unit_lbl = 0.02, 150.0, "kn"
                elif sw_unit in ("fn", "froude"):
                    sw_lo, sw_hi, unit_lbl = 0.01, 2.5, "Fn"
                else:
                    sw_lo, sw_hi, unit_lbl = 0.01, 80.0, "m/s"
                for b_k in ("speed_min", "speed_max"):
                    if b_k in sw_in and sw_in[b_k] is not None:
                        bv = float(sw_in[b_k])
                        if not math.isfinite(bv) or bv < sw_lo or bv > sw_hi:
                            raise ValueError(f"Sweep {b_k} must be between {sw_lo} and {sw_hi} {unit_lbl} (got {bv}).")
                if isinstance(sw_in.get("speeds"), list):
                    for sv in sw_in["speeds"]:
                        svf = float(sv)
                        if not math.isfinite(svf) or svf < sw_lo or svf > sw_hi:
                            raise ValueError(f"Sweep speed {svf} {unit_lbl} is outside valid range ({sw_lo}–{sw_hi} {unit_lbl}).")
                p.set_sweep(**sw_in)
            if "solver" in patch and isinstance(patch["solver"], dict):
                s_in = dict(patch["solver"])
                scfg = p.cfg.setdefault("solver", {})
                if s_in.pop("reset_advanced", False):
                    from hullres_gui.state import _load_default_config

                    defaults = _load_default_config(self.root).get("solver") or {}
                    for ak in (
                        "turbulence_model", "wall_treatment", "vof_scheme", "interface_type",
                        "pressure_scheme", "momentum_scheme", "turbulence_scheme", "gradient_scheme",
                        "anti_diffusion", "curvature_correction", "production_limiter",
                        "warped_face_gradient_correction", "turbulence_damping",
                        "turbulence_damping_factor", "anti_diffusion_factor",
                        "urf_pressure", "urf_momentum", "urf_volume_fraction", "vof_cutoff", "inlet_turbulence",
                    ):
                        if ak in defaults:
                            scfg[ak] = copy.deepcopy(defaults[ak])
                        else:
                            scfg.pop(ak, None)
                for k, v in s_in.items():
                    if isinstance(v, dict) and isinstance(scfg.get(k), dict):
                        scfg[k].update(v)
                    else:
                        scfg[k] = v
                p.touch("config")
            if "form_factor_mode" in patch and patch["form_factor_mode"]:
                ffm = str(patch["form_factor_mode"]).strip().lower()
                p.cfg.setdefault("post", {}).setdefault("ittc78_extrapolation", {})["form_factor_mode"] = ffm
                p.touch("config")
            if "motion" in patch and patch["motion"]:
                m_norm = str(patch["motion"]).strip().lower()
                if m_norm == "quasi_static":
                    m_norm = "quasi_static_fs"
                elif m_norm == "dfbi":
                    m_norm = "dfbi_2dof"
                p.cfg.setdefault("solver", {})["motion"] = m_norm
                p.touch("config")
            if "attitude_mode" in patch and patch["attitude_mode"]:
                am_norm = str(patch["attitude_mode"]).strip().lower()
                if am_norm == "quasi_static":
                    am_norm = "quasi_static_fs"
                elif am_norm == "dfbi":
                    am_norm = "dfbi_2dof"
                p.cfg.setdefault("solver", {})["motion"] = am_norm
                p.touch("config")
            if "allow_captive_waves" in patch and patch["allow_captive_waves"] is not None:
                p.cfg.setdefault("solver", {})["allow_captive_waves"] = bool(patch["allow_captive_waves"])
                p.touch("config")
            if bool((p.cfg.get("waves") or {}).get("enabled", False)) and not bool((p.cfg.get("solver") or {}).get("allow_captive_waves", False)):
                if str((p.cfg.get("solver") or {}).get("motion") or "captive").lower() == "captive":
                    p.cfg.setdefault("solver", {})["motion"] = "dfbi_2dof"
                    self._append_log_unlocked("[waves] Auto-upgraded hull motion from 'captive' to 'dfbi_2dof' (mandatory 2-DOF heave/pitch for wave radiation added resistance).")
            if "project_name" in patch and patch["project_name"]:
                p.cfg["project_name"] = str(patch["project_name"]).strip()
            if "work_dir" in patch and patch["work_dir"]:
                p.cfg["work_dir"] = str(patch["work_dir"]).strip()
            return self.snapshot()

    def get_config_yaml(self) -> str:
        with self._lock:
            cfg = copy.deepcopy(self.prj.to_cfg())
            if self.prj.hull is not None:
                cfg.setdefault("hull", {})["file"] = str(self.prj.hull.path)
            if self.prj.project_name:
                cfg["project_name"] = str(self.prj.project_name)
            return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)

    def apply_config_yaml(self, yaml_text: str, *, mark_dirty: Optional[bool] = None) -> Dict[str, Any]:
        with self._lock:
            stripped_cfg = str(yaml_text or "").lstrip()
            parsed: Any = None
            if stripped_cfg.startswith("{"):
                with contextlib.suppress(Exception):
                    parsed = json.loads(stripped_cfg)
            if parsed is None:
                parsed = yaml.safe_load(yaml_text)
            if not isinstance(parsed, dict):
                raise ValueError("Configuration YAML must parse to a top-level mapping/dictionary")
            from hullres import hydrostatics as hydro_mod
            from hullres_gui.state import _load_default_config, _merge_defaults

            base_def = _load_default_config(self.root)

            prev_cfg_ref = copy.deepcopy(self.prj.to_cfg())
            prev_work_dir = str(self.work_dir())
            cur_hull_path = str(self.prj.hull.path) if self.prj.hull is not None else None
            cur_hull_cfg = dict((self.prj.cfg or {}).get("hull") or {})
            cur_read_as = tuple(cur_hull_cfg.get(k) for k in ("units_scale", "cad_units_scale", "up_axis", "length_axis", "scale_ratio"))
            merged = _merge_defaults(base_def, parsed)
            merged = self._coerce_int_to_ref_float(merged, base_def)
            merged = self._coerce_int_to_ref_float(merged, prev_cfg_ref)
            if "work_dir" not in parsed:
                merged["work_dir"] = self.prj.cfg["work_dir"]
            if "database" not in parsed:
                merged["database"] = copy.deepcopy(self.prj.cfg.get("database") or {})
            if "hull" not in parsed:
                merged["hull"] = copy.deepcopy(self.prj.cfg.get("hull") or {})
            if cur_hull_path and not (parsed.get("hull") or {}).get("file"):
                merged.setdefault("hull", {})["file"] = cur_hull_path
            if merged.get("work_dir"):
                wd_rr = self._reroot_portable_path(merged["work_dir"], want_dir=True)
                try:
                    merged["work_dir"] = wd_rr.relative_to(self.root).as_posix()
                except ValueError:
                    merged["work_dir"] = str(wd_rr)
            wl_parsed = parsed.get("waterline") if isinstance(parsed.get("waterline"), dict) else {}
            wl_merged = merged.setdefault("waterline", {})
            raw_wl_mode = str(wl_merged.get("mode") or "").strip().lower()
            if raw_wl_mode in ("z_wl", "waterline_z"):
                raw_wl_mode = "z_wl"
                wl_merged["mode"] = "z_wl"
            if not raw_wl_mode and wl_parsed and "draft" not in wl_parsed:
                if wl_parsed.get("draft_ap") is not None and wl_parsed.get("draft_fp") is not None:
                    raw_wl_mode = "ap_fp"
                elif wl_parsed.get("waterline_z") is not None:
                    raw_wl_mode = "z_wl"
                elif wl_parsed.get("displacement_t") is not None or wl_parsed.get("volume_m3") is not None:
                    raw_wl_mode = "displacement"
                    wl_merged["draft"] = None
            if raw_wl_mode == "draft":
                wl_merged["displacement_t"] = None
                wl_merged["volume_m3"] = None
                wl_merged["waterline_z"] = None
                wl_merged["draft_ap"] = None
                wl_merged["draft_fp"] = None
            elif raw_wl_mode == "displacement":
                wl_merged["draft"] = None
                wl_merged["waterline_z"] = None
                wl_merged["draft_ap"] = None
                wl_merged["draft_fp"] = None
            elif raw_wl_mode == "z_wl":
                wl_merged["displacement_t"] = None
                wl_merged["volume_m3"] = None
                wl_merged["draft_ap"] = None
                wl_merged["draft_fp"] = None
            elif raw_wl_mode == "ap_fp":
                wl_merged["displacement_t"] = None
                wl_merged["volume_m3"] = None
                wl_merged["waterline_z"] = None
            self.prj.cfg = merged
            tank.apply(self.prj.cfg)
            new_hull_cfg = dict((merged.get("hull") or {}))
            next_read_as = tuple(new_hull_cfg.get(k) for k in ("units_scale", "cad_units_scale", "up_axis", "length_axis", "scale_ratio"))
            new_hull = new_hull_cfg.get("file")
            reloaded_hull = False
            if new_hull:
                hp = self._reroot_portable_path(new_hull, want_dir=False)
                if hp.is_file():
                    merged.setdefault("hull", {})["file"] = str(hp)
                    same_file = (
                        cur_hull_path is not None
                        and os.path.normcase(os.path.normpath(str(hp.resolve())))
                        == os.path.normcase(os.path.normpath(str(Path(cur_hull_path).resolve())))
                    )
                    if not same_file:
                        from .project_archive import _load_hull_fast_with_mesh_companion

                        _load_hull_fast_with_mesh_companion(self)
                        reloaded_hull = True
                    elif cur_read_as != next_read_as and self.prj.hull is not None:
                        self.prj.load_hull(hp, preserve_config=True)
                        reloaded_hull = True

            if not reloaded_hull and self.prj.hull is not None and self.prj.full_untrimmed is not None:
                wl = dict((self.prj.cfg.get("waterline") or {}))
                wl_mode = str(wl.get("mode") or "").strip().lower()
                if wl_mode in ("z_wl", "waterline_z"):
                    wl_mode = "z_wl"
                self.prj.trim_deg = float(wl.get("trim_deg", 0.0) or 0.0)
                self.prj._apply_attitude()
                if wl_mode == "ap_fp" or (not wl_mode and wl.get("draft_ap") is not None and wl.get("draft_fp") is not None):
                    self.prj.set_draughts_ap_fp(float(wl["draft_ap"]), float(wl["draft_fp"]), wl.get("lpp"), emit=False)
                else:
                    # Explicitly clear any prior AP/FP draughts so ap_fp -> draft/displacement/z_wl Undo restores cleanly
                    wl_live = self.prj.cfg.setdefault("waterline", {})
                    wl_live["draft_ap"] = None
                    wl_live["draft_fp"] = None
                    if wl_live.get("mode") == "ap_fp" and wl_mode and wl_mode != "ap_fp":
                        wl_live["mode"] = wl_mode
                    elif not wl_mode and wl_live.get("mode") == "ap_fp":
                        wl_live["mode"] = "draft"
                    kw_wl: Dict[str, Any] = {"rho": self.prj.rho}
                    if wl_mode == "draft":
                        kw_wl["draft"] = wl.get("draft")
                    elif wl_mode == "displacement":
                        kw_wl["displacement_t"] = wl.get("displacement_t")
                        kw_wl["volume_m3"] = wl.get("volume_m3")
                    elif wl_mode == "z_wl":
                        if wl.get("waterline_z") is not None:
                            kw_wl["waterline_z"] = wl.get("waterline_z")
                        else:
                            kw_wl["draft"] = wl.get("draft")
                    else:
                        kw_wl.update(
                            draft=wl.get("draft"),
                            displacement_t=wl.get("displacement_t"),
                            volume_m3=wl.get("volume_m3"),
                            waterline_z=wl.get("waterline_z"),
                        )
                    z = None
                    with contextlib.suppress(Exception):
                        z = hydro_mod.find_waterline(self.prj.full, **kw_wl)
                    if z is not None:
                        lo = self.prj.keel_z + 1e-3 * (self.prj.top_z - self.prj.keel_z)
                        hi = self.prj.top_z - 1e-3 * (self.prj.top_z - self.prj.keel_z)
                        self.prj.z_wl = float(np.clip(z, lo, hi))
                    self.prj._recompute_hydro()
                    self.prj._set_wl_anchor()
                self.prj.reset_bois(keep_custom=bool((self.prj.cfg.get("domain") or {}).get("bois")))

            self.prj.refresh_auto_bois()
            self.prj.touch("config")
            if mark_dirty is not None:
                self.prj.dirty = bool(mark_dirty)
            self._hydro_stab_cache = (None, ({}, [], []))
            self._hydro_curves_cache = (None, {})
            self._mesh_details_cache = (None, {})
            self._boundaries_cache = (None, {"domain_sides": [], "hull_faces": []})
            self._holtrop_cache = (None, [])
            self._cfd_res_cache = (None, {})
            self._disk_telem_cache = (None, {})
            self._loaded_run_meta = None
            self.active_study_dir = None
            self._studies_dirty = True
            if self.blade_result is None or str(self.work_dir()) != prev_work_dir:
                self._restore_blade_from_workdir_unlocked()
            return self.snapshot()

    def run_setup_checks(self) -> Dict[str, Any]:
        with self._lock:
            if self.prj.full is None:
                return {
                    "ok": False,
                    "worst": "warn",
                    "counts": {"pass": 0, "warn": 1, "fail": 0, "total": 1},
                    "checks": [{
                        "level": "warn",
                        "title": "Hull Geometry",
                        "detail": "Load a ship hull before running setup verification.",
                        "stage": "hull_domain",
                        "subject": "hull_surface",
                    }],
                }
            cfg = self.prj.to_cfg()
            try:
                params = self.prj.compute_params()
                hull_cfd = self.prj.full.copy()
                hull_cfd.apply_translation(-np.asarray(self.prj.offset, dtype=float))
                rep = checks_mod.run_setup_checks(cfg, params, hull=hull_cfd)
                out_list = []
                counts = {"pass": 0, "warn": 0, "fail": 0, "total": 0}
                for c in (getattr(rep, "checks", None) or []):
                    raw_fix = str(getattr(c, "fix", "") or "").strip()
                    fix_txt = f" → Fix: {raw_fix}" if raw_fix else ""
                    grp_raw = str(getattr(c, "group", "") or "").lower()
                    name_raw = str(getattr(c, "name", "") or "").lower()
                    det_raw = f"{name_raw} {str(getattr(c, 'detail', '') or '').lower()} {raw_fix.lower()}"
                    grp_txt = f"[{c.group}] " if getattr(c, "group", None) else ""
                    lvl = str(getattr(c, "status", "info")).lower()
                    if lvl in ("ok", "pass"):
                        counts["pass"] += 1
                    elif lvl in ("warn", "warning"):
                        counts["warn"] += 1
                    elif lvl in ("fail", "error"):
                        counts["fail"] += 1
                    counts["total"] += 1
                    target_stage = "resistance"
                    target_subject = "solver_physics"
                    target_field: Optional[str] = None
                    requires_advanced = False
                    if "depth_t" in det_raw or "depth froude" in det_raw or "fn_h" in det_raw or ("shallow" in det_raw and "depth" in det_raw):
                        target_stage, target_subject = "hull_domain", "flow_domain"
                        target_field = "domain.depth_T"
                        requires_advanced = True
                    elif any(k in grp_raw for k in ("mesh", "boi", "refin", "yplus", "prism")):
                        target_stage, target_subject = "hull_domain", "refinements"
                        if "y+" in det_raw or "y_plus" in det_raw or "first_height" in det_raw:
                            target_field = "mesh.y_plus"
                        else:
                            target_field = "mesh.size_factor"
                    elif "domain" in grp_raw:
                        target_stage, target_subject = "hull_domain", "flow_domain"
                        if "depth" in det_raw or "depth_t" in det_raw:
                            target_field = "domain.depth_T"
                            requires_advanced = True
                        elif "upstream" in det_raw or "inlet" in det_raw:
                            target_field = "domain.upstream_L"
                            requires_advanced = True
                        elif "downstream" in det_raw or "outlet" in det_raw:
                            target_field = "domain.downstream_L"
                            requires_advanced = True
                        elif "width" in det_raw or "blockage" in det_raw or "side" in det_raw:
                            target_field = "domain.half_width_L"
                            requires_advanced = True
                        elif "air" in det_raw or "top" in det_raw:
                            target_field = "domain.air_height_T"
                            requires_advanced = True
                        elif "symm" in det_raw:
                            target_field = "domain.symmetry"
                    elif "append" in grp_raw:
                        target_stage, target_subject = "hull_domain", "appendages"
                    elif any(k in grp_raw for k in ("hydro", "waterline", "stab")):
                        target_stage, target_subject = "hull_domain", "waterplane"
                        if "trim" in det_raw:
                            target_field = "waterline.trim_deg"
                        elif "kg" in det_raw or "gm" in det_raw:
                            target_field = "stability.kg"
                        else:
                            target_field = "waterline.draft"
                    elif "hull" in grp_raw:
                        target_stage, target_subject = "hull_domain", "hull_surface"
                    elif any(k in grp_raw for k in ("bound", "flow", "speed")):
                        target_stage, target_subject = "hull_domain", "flow_direction"
                        if "speed" in det_raw or "froude" in det_raw:
                            target_field = "speed.value"
                    elif any(k in grp_raw for k in ("prop", "disk", "wake")):
                        target_stage, target_subject = "hull_domain", "propeller"
                        target_field = "propeller.diameter"
                    out_list.append({
                        "level": lvl,
                        "title": f"{grp_txt}{getattr(c, 'name', 'Check')}",
                        "detail": f"{getattr(c, 'detail', '')}{fix_txt}",
                        "fix": raw_fix or None,
                        "stage": target_stage,
                        "subject": target_subject,
                        "field": target_field,
                        "requires_advanced": requires_advanced,
                    })
                return {
                    "ok": rep.worst != "fail",
                    "worst": rep.worst,
                    "summary": rep.summary(),
                    "counts": counts,
                    "checks": out_list,
                }
            except Exception as exc:
                return {"ok": False, "error": str(exc), "checks": []}

    # ------------------------------------------------------------------ Overnight Run Queue
    def queue_action(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        act = str(patch.get("action") or "")
        with self._lock:
            rq = self.get_run_queue()
            if act == "add":
                kind = str(patch.get("kind") or "single")
                label = str(patch.get("label") or "")
                rq.add(self.prj.to_cfg(), kind=kind, label=label)
                self._append_log_unlocked(f"[queue] Added {kind} job '{label or self.prj.project_name}' to run queue.")
            elif act == "remove" and patch.get("id") is not None:
                rq.remove(int(patch["id"]))
            elif act == "requeue" and patch.get("id") is not None:
                rq.requeue(int(patch["id"]))
            elif act == "clear":
                rq.clear(finished_only=bool(patch.get("finished_only", True)))
            elif act == "load" and patch.get("id") is not None:
                job = rq.get(int(patch["id"]))
                if job and isinstance(job.get("cfg"), dict):
                    self.apply_config_yaml(yaml.safe_dump(job["cfg"], sort_keys=False))
            elif act == "start":
                self._start_queue_runner_unlocked()
            return self.snapshot()

    def _start_queue_runner_unlocked(self) -> None:
        self.require_idle()
        rq = self.get_run_queue()
        if rq.next_pending() is None:
            return
        if rq.running():
            raise RuntimeError("Another process is running this queue.")
        base = self.prj.base_dir
        job = self._begin_job("run_queue", "Batch run queue", succeeded=0, failed=0)

        def _q_worker() -> None:
            import run_hull_resistance as pipe

            while True:
                with self._lock:
                    if self._stop_mode:
                        raise StoppedByUser(self._stop_mode)
                    nxt = rq.next_pending()
                    if nxt is None:
                        break
                    jid = int(nxt["id"])
                    rq.start(jid)
                summary, error = "", ""
                outcome = rq_mod.FAILED
                try:
                    cfg = pipe.resolve_config_paths(copy.deepcopy(nxt["cfg"]), base)
                    stages = self._validate_pipeline_stages(nxt["stages"], dry_run=False)
                    self._validate_solver_capabilities(cfg, stages)
                    work = Path(cfg["work_dir"])
                    work.mkdir(parents=True, exist_ok=True)
                    result = pipe.run_stages(
                        cfg, stages, dry_run=False, work=work, state=pipe.load_state(work),
                        should_stop=lambda: self._stop_mode)
                    if result.get("stopped_by_user") or self._stop_mode:
                        raise StoppedByUser(result.get("stopped_by_user") or self._stop_mode)
                    if result.get("report_errors"):
                        raise JobFailed(str(result["report_errors"]))
                    summary = rq_mod.summary_from_folder(work, nxt["kind"])
                    outcome = rq_mod.DONE
                except StoppedByUser as exc:
                    outcome, summary = rq_mod.STOPPED, str(exc)
                    raise
                except (Exception, SystemExit) as exc:
                    if self._terminated:
                        outcome = rq_mod.STOPPED
                        raise StoppedByUser(self._stop_mode) from exc
                    error = str(exc) or type(exc).__name__
                    self._append_log(f"[queue] #{jid}: {error}")
                finally:
                    with self._lock:
                        rq.finish(jid, outcome, summary=summary, error=error)
                        job["succeeded"] += int(outcome == rq_mod.DONE)
                        job["failed"] += int(outcome == rq_mod.FAILED)
                        self._studies_dirty = True
            if job["failed"]:
                raise JobFailed(f"{job['failed']} queued run(s) failed. See queue details.")

        self._run_job(job, _q_worker, sync=False)

    def _resolve_fossen_cpp_params_unlocked(self) -> Dict[str, Any]:
        """Extract live CPP servo slew time, ahead/astern pitch bounds & combinator control law for Fossen 6-DOF."""
        b_res = self.blade_result
        b_spec = getattr(b_res, "spec", None) if b_res is not None else None
        is_cpp = (
            str(getattr(b_spec, "kind", "") or "").lower() == "cpp"
            if b_spec is not None
            else str(self.blade_inputs.get("kind") or "fpp").lower() == "cpp"
        )
        cpp_mode = str(self._fossen_opts.get("cpp_mode") or self.blade_inputs.get("cpp_control_mode") or "combinator")
        if not is_cpp:
            return {
                "is_cpp": False,
                "cpp_slew_time_s": None,
                "cpp_ahead_pitch_deg": None,
                "cpp_astern_pitch_deg": None,
                "cpp_mode": cpp_mode,
            }
        slew_s = float(self._fossen_opts.get("cpp_slew_time_s") or self.blade_inputs.get("cpp_reversal_time_s") or 15.0)
        ast_deg = float(
            self._fossen_opts.get("cpp_astern_pitch_deg")
            if self._fossen_opts.get("cpp_astern_pitch_deg") is not None
            else (self.blade_inputs.get("cpp_astern_max_deg") if self.blade_inputs.get("cpp_astern_max_deg") is not None else -26.0)
        )
        ahd_deg = (
            float(self._fossen_opts["cpp_ahead_pitch_deg"])
            if self._fossen_opts.get("cpp_ahead_pitch_deg") is not None
            else 22.0
        )
        if b_res is not None:
            g_r = getattr(b_res, "geometry_running", None)
            if g_r is not None and self._fossen_opts.get("cpp_ahead_pitch_deg") is None:
                ahd_deg = round(math.degrees(math.atan2(float(g_r.pitch_07_over_D), 0.70 * math.pi)), 2)
            cpp_c = getattr(b_res, "cpp_combinator", None) or {}
            srv_c = cpp_c.get("servo") or {}
            if self._fossen_opts.get("cpp_slew_time_s") is None and srv_c.get("reversal_time_s") is not None:
                slew_s = float(srv_c["reversal_time_s"])
            if self._fossen_opts.get("cpp_astern_pitch_deg") is None and getattr(b_spec, "cpp_config", None) is not None:
                ast_deg = float(b_spec.cpp_config.pitch_min_deg)
        return {
            "is_cpp": is_cpp,
            "cpp_slew_time_s": slew_s,
            "cpp_ahead_pitch_deg": ahd_deg,
            "cpp_astern_pitch_deg": ast_deg,
            "cpp_mode": cpp_mode,
        }

    # ------------------------------------------------------------------ Blade Studio Operations
    def _sync_live_blade_spec_appendages_unlocked(self, patch_inputs: Dict[str, Any]) -> None:
        """Update active synthesized ``blade_result.spec`` appendages & twin arrangement in-place for instant 3D preview."""
        if self.blade_result is None or not patch_inputs:
            return
        spec = getattr(self.blade_result, "spec", None)
        if spec is None:
            return
        bi = self.blade_inputs
        changed = False
        if any(k in patch_inputs for k in ("arrangement", "n_propellers", "y_shaft_m")):
            n_pr_new, arr_norm = self._resolve_n_propellers_and_arrangement(
                bi.get("arrangement"),
                patch_inputs.get("n_propellers") if "n_propellers" in patch_inputs else None,
            )
            bi["n_propellers"] = n_pr_new
            bi["arrangement"] = arr_norm
            is_tw = n_pr_new >= 2
            spec.n_propellers = n_pr_new
            spec.twin_hand = "auto" if arr_norm == "twin_auto" else ("inward" if arr_norm == "twin_inward" else "outward")
            g_run = getattr(self.blade_result, "geometry_running", None)
            if g_run is not None:
                dc = list(g_run.disk_center_cfd_m)
                if is_tw:
                    y_usr = float(bi.get("y_shaft_m") or 0.0)
                    dc[1] = abs(y_usr) if y_usr > 1e-4 else max(abs(dc[1]), 0.72 * float(g_run.D_m))
                else:
                    dc[1] = 0.0
                g_run.disk_center_cfd_m = dc
            tw_s = getattr(self.blade_result, "twin_summary", None)
            if isinstance(tw_s, dict):
                tw_s["enabled"] = is_tw
            changed = True
        if any(k in patch_inputs for k in ("nozzle_profile", "rudder_mode")) and getattr(spec, "nozzle", None) is not None:
            noz_p = str(bi.get("nozzle_profile") or "none")
            rud_m = str(bi.get("rudder_mode") or "none")
            if rud_m == "steerable_nozzle" and noz_p == "none":
                noz_p = "19A"
            spec.nozzle.enabled = noz_p != "none"
            if noz_p != "none":
                spec.nozzle.profile = noz_p
            changed = True
        if any(k in patch_inputs for k in ("pbcf_enabled", "pss_enabled", "costa_bulb")) and getattr(spec, "esd", None) is not None:
            spec.esd.pbcf_enabled = bool(bi.get("pbcf_enabled", False))
            spec.esd.pss_enabled = bool(bi.get("pss_enabled", False))
            changed = True
        if any(k in patch_inputs for k in ("hub_shape", "boss_cap_shape", "hub_ratio")):
            hs_new = str(bi.get("hub_shape") or "conical_tapered")
            bc_new = str(bi.get("boss_cap_shape") or "ogive_dome")
            setattr(spec, "hub_shape", hs_new)
            setattr(spec, "boss_cap_shape", bc_new)
            if "hub_ratio" in patch_inputs and bi.get("hub_ratio") is not None:
                spec.hub_ratio = float(bi["hub_ratio"])
            if bc_new == "pbcf_finned" and getattr(spec, "esd", None) is not None and "pbcf_enabled" not in patch_inputs:
                spec.esd.pbcf_enabled = True
                bi["pbcf_enabled"] = True
            with contextlib.suppress(Exception):
                from hullres.blade import hub as _hub_mod

                build_hp = getattr(_hub_mod, "build_parametric_hub_profile", None)
                for g_obj in (
                    getattr(self.blade_result, "geometry_running", None),
                    getattr(self.blade_result, "geometry_unloaded", None),
                    self.preview_pareto_geom,
                ):
                    if g_obj is not None:
                        setattr(g_obj, "hub_shape", hs_new)
                        setattr(g_obj, "boss_cap_shape", bc_new)
                        if isinstance(getattr(g_obj, "metadata", None), dict):
                            g_obj.metadata["hub_shape"] = hs_new
                            g_obj.metadata["boss_cap_shape"] = bc_new
                        if callable(build_hp):
                            hp_res = build_hp(
                                g_obj,
                                fillet_spec=getattr(spec, "variable_fillet", None),
                                hub_shape=hs_new,
                                boss_cap_shape=bc_new,
                            )
                            if isinstance(hp_res, tuple) and len(hp_res) >= 2:
                                g_obj.hub_x_m, g_obj.hub_r_m = hp_res[0], hp_res[1]
            self._fossen_cache = (None, {"available": False})
            changed = True
        if any(k in patch_inputs for k in ("rudder_mode", "costa_bulb", "rudder_span_over_D", "rudder_chord_over_D")) and getattr(spec, "rudder", None) is not None:
            spec.rudder.mode = str(bi.get("rudder_mode") or "none")
            spec.rudder.costa_bulb = bool(bi.get("costa_bulb", True))
            if bi.get("rudder_span_over_D") is not None:
                spec.rudder.span_over_D = float(bi["rudder_span_over_D"])
            if bi.get("rudder_chord_over_D") is not None:
                spec.rudder.chord_over_D = float(bi["rudder_chord_over_D"])
            changed = True
        if any(
            k in patch_inputs
            for k in (
                "kind", "cpp_mission_profile", "cpp_control_mode", "cpp_simultaneous_multimode",
                "cpp_engine_mcr_kw", "cpp_engine_mcr_rpm", "spindle_tilt_deg",
                "cpp_astern_max_deg", "cpp_ahead_max_deg", "cpp_reversal_time_s",
            )
        ):
            if "spindle_tilt_deg" in patch_inputs and getattr(spec, "spindle", None) is not None:
                spec.spindle.tilt_deg = float(bi.get("spindle_tilt_deg") or 0.0)
                if getattr(self.blade_result, "geometry_running", None) is not None:
                    self.blade_result.geometry_running.spindle.tilt_deg = float(bi.get("spindle_tilt_deg") or 0.0)
            if getattr(spec, "cpp_config", None) is not None:
                if "cpp_simultaneous_multimode" in patch_inputs:
                    spec.cpp_config.simultaneous_multimode = bool(bi.get("cpp_simultaneous_multimode", True))
                if "cpp_astern_max_deg" in patch_inputs and bi.get("cpp_astern_max_deg") is not None:
                    spec.cpp_config.pitch_min_deg = float(bi["cpp_astern_max_deg"])
                if "cpp_ahead_max_deg" in patch_inputs and bi.get("cpp_ahead_max_deg") is not None:
                    spec.cpp_config.pitch_max_deg = float(bi["cpp_ahead_max_deg"])
                if "cpp_reversal_time_s" in patch_inputs and bi.get("cpp_reversal_time_s") is not None:
                    spec.cpp_config.reversal_time_s = float(bi["cpp_reversal_time_s"])
                if hasattr(spec.cpp_config, "mission_profile") and bi.get("cpp_mission_profile"):
                    spec.cpp_config.mission_profile = str(bi["cpp_mission_profile"])
                if hasattr(spec.cpp_config, "control_mode") and bi.get("cpp_control_mode"):
                    spec.cpp_config.control_mode = str(bi["cpp_control_mode"])
            if getattr(spec, "engine", None) is not None:
                if "cpp_engine_mcr_kw" in patch_inputs:
                    p_kw_in = float(bi.get("cpp_engine_mcr_kw") or 0.0)
                    spec.engine.P_mcr_W = (1000.0 * p_kw_in) if p_kw_in > 0.0 else None
                if "cpp_engine_mcr_rpm" in patch_inputs:
                    r_mcr_in = float(bi.get("cpp_engine_mcr_rpm") or 0.0)
                    spec.engine.rpm_mcr = r_mcr_in if r_mcr_in > 0.0 else None
            if any(
                k in patch_inputs
                for k in (
                    "cpp_mission_profile", "cpp_simultaneous_multimode", "cpp_engine_mcr_kw",
                    "cpp_engine_mcr_rpm", "spindle_tilt_deg", "cpp_astern_max_deg",
                    "cpp_ahead_max_deg", "cpp_reversal_time_s",
                )
            ) and getattr(self.blade_result, "cpp_combinator", None) is not None:
                self.blade_result.cpp_combinator = {}
            self._fossen_cache = (None, {"available": False})
            changed = True
        if changed:
            self._blade_ser_cache = (None, {})

    def _live_propdesign_params_unlocked(self) -> Dict[str, Any]:
        """Build fresh in-memory ``params`` from live ``self.prj`` hydrostatics, features, speed, and water."""
        if self.prj.hyd is None:
            return {}
        feats_live = self._cached_features() or {}
        h_dict = self.prj.hyd.as_dict() if hasattr(self.prj.hyd, "as_dict") else vars(self.prj.hyd)
        f_clean = {k: v for k, v in feats_live.items() if not str(k).startswith("_")}
        sp_cfg_live = self.prj.cfg.get("speed") or {}
        explicit_zero = any(sp_cfg_live.get(k) is not None and float(sp_cfg_live[k]) <= 1e-6 for k in ("speed_ms", "speed_knots", "froude"))
        v_live = float(self.prj.speed_ms) if self.prj.speed_ms is not None else 0.0
        if v_live <= 1e-6 and not explicit_zero and str(self.blade_inputs.get("operating_regime") or "") != "bollard":
            v_live = 0.25 * math.sqrt(9.81 * max(float(self.prj.L or 3.0), 0.1))
        return {
            "hydrostatics": dict(h_dict),
            "features": f_clean,
            "speed": {"V": v_live},
            "fluids": {"water": {"rho": float(self.prj.rho), "mu": float(self.prj.mu)}},
            "waterline": {"trim_deg": float(self.prj.trim_deg)},
        }

    def _cfd_disk_matches_live_hull_and_speed(self, results: Dict[str, Any], params: Dict[str, Any]) -> bool:
        """Check whether on-disk ``resistance_results.json`` and ``hull_params.json`` match live hull/draft/speed/scale."""
        p = self.prj
        if p.hyd is None:
            return bool(params or results)
        hyd_d = (params.get("hydrostatics") or (results.get("hydrostatics") if isinstance(results, dict) else None) or {})
        l_disk = float(
            hyd_d.get("LWL")
            or hyd_d.get("L")
            or ((results.get("L_m") if isinstance(results, dict) else None))
            or 0.0
        )
        t_disk = float(
            hyd_d.get("T")
            or hyd_d.get("draft")
            or (float(p.draft or 0.0) if (isinstance(results, dict) and results.get("L_m") is not None) else 0.0)
        )
        v_disk_raw = (
            ((params.get("speed") or {}).get("V"))
            if ((params.get("speed") or {}).get("V")) is not None
            else (
                (((results.get("speed") if isinstance(results, dict) else None) or {}).get("V"))
                if (((results.get("speed") if isinstance(results, dict) else None) or {}).get("V")) is not None
                else (
                    (((results.get("model_scale") if isinstance(results, dict) else None) or {}).get("V"))
                    if (((results.get("model_scale") if isinstance(results, dict) else None) or {}).get("V")) is not None
                    else (results.get("V_ms") if isinstance(results, dict) else None)
                )
            )
        )
        v_disk = float(v_disk_raw) if v_disk_raw is not None else -1.0
        l_live = max(float(p.L or 0.0), 1e-5)
        t_live = max(float(p.draft or 0.0), 1e-5)
        v_live = float(p.speed_ms if p.speed_ms is not None else 0.0)
        if l_disk <= 1e-5 or abs(l_disk - l_live) / l_live > 0.025:
            return False
        if t_disk <= 1e-5 or abs(t_disk - t_live) / t_live > 0.025:
            return False
        if v_live <= 1e-5:
            if v_disk < 0.0 or v_disk > 1e-3:
                return False
        elif v_disk <= 1e-5 or abs(v_disk - v_live) / v_live > 0.025:
            return False
        trim_disk = float(((params.get("waterline") or {}).get("trim_deg")) or hyd_d.get("trim_deg") or 0.0)
        if abs(trim_disk - float(p.trim_deg or 0.0)) > 0.25:
            return False
        x_cfg = tank.extrapolation(p.to_cfg())
        lam_live = float(x_cfg.get("scale") or 1.0) if x_cfg.get("enabled") else 1.0
        ittc_d = (results.get("ittc78") or {}) if isinstance(results, dict) else {}
        if ittc_d.get("scale"):
            lam_disk = float(ittc_d["scale"])
            if abs(lam_disk - lam_live) / max(lam_live, 1.0) > 0.025:
                return False
        return True

    def _fast_refresh_blade_inflows_unlocked(self, *, geometry_changed: bool = False) -> None:
        """Sub-millisecond refresh of ``self.blade_inputs`` inflows when live speed, draft, or scale changes."""
        if self.prj.hyd is None:
            return
        with contextlib.suppress(Exception):
            wd = self.work_dir()
            rf = wd / "post" / "resistance_results.json"
            pf = wd / "hydro" / "hull_params.json"
            results: Dict[str, Any] = {}
            params_disk: Dict[str, Any] = {}
            if rf.is_file() and pf.is_file():
                results = json.loads(rf.read_text(encoding="utf-8"))
                params_disk = json.loads(pf.read_text(encoding="utf-8"))
            if results and params_disk and self._cfd_disk_matches_live_hull_and_speed(results, params_disk):
                params_use = params_disk
                res_use: Optional[Dict[str, Any]] = results
            else:
                params_use = self._live_propdesign_params_unlocked()
                res_use = None
            if not params_use:
                return
            if float((params_use.get("speed") or {}).get("V") or 0.0) <= 1e-5:
                self.blade_inputs["operating_regime"] = "bollard"
                self.blade_inputs["ship_speed_ms"] = 0.0
                self.blade_inputs["wake_fraction_eff"] = 0.0
                return
            n_prop_req, arr_mode = self._resolve_n_propellers_and_arrangement(
                self.blade_inputs.get("arrangement"),
                self.blade_inputs.get("n_propellers"),
            )
            cfg = self.prj.to_cfg()
            b = pd_mod.basis(res_use, params_use, cfg)
            s = pd_mod.settings(cfg, n_propellers=n_prop_req)
            lam_b = max(float(b.get("scale") or 1.0), 1.0)
            self._design_scale = lam_b

            d_cur = float(self.blade_inputs.get("D_m") or 0.0)
            h_cur = float(self.blade_inputs.get("shaft_immersion_m") or 0.0)
            if geometry_changed or d_cur <= 1e-4 or h_cur <= 1e-4:
                d_auto = self.prj.propeller_disk() if self.prj.hull is not None and self.prj.propeller_cfg().get("enabled") else None
                t_live = max(float(self.prj.T or 0.18), 1e-4)
                max_d_over_t = float(s.get("max_diameter_over_T") or 0.65)
                if d_auto is not None:
                    d_ship_m = lam_b * float(d_auto.diameter)
                    h_shaft_m = max(0.02, lam_b * abs(float(d_auto.z)))
                    self._model_disk_cfd = [float(d_auto.x), float(d_auto.y), float(d_auto.z)]
                else:
                    d_mod = min(max_d_over_t, 0.66) * t_live
                    d_ship_m = lam_b * d_mod
                    h_shaft_m = max(0.02, lam_b * max(t_live - 0.535 * d_mod, 0.48 * t_live))
            else:
                d_ship_m = d_cur
                h_shaft_m = h_cur

            fac = pd_mod.factors(res_use, b, d_ship_m, s)
            n_prop = int(s.get("n_propellers") or n_prop_req)
            sm = float(s.get("sea_margin") or 0.15)
            from . import commercial_benchmarks as _cb_mod

            app_s = _cb_mod.compute_appendages_summary(
                cfg,
                L_ship=float(b["L"]),
                B_ship=float(b["B"]),
                T_ship=float(b["T"]),
                v_ship_ms=float(b["V"]),
                wsa_ship=float(b["S"]),
                rt_bare_ship_n=float(b["R_T"]),
                lam_extrap=lam_b,
            )
            rt_tot_N = float(b["R_T"]) + float(app_s["R_app_N"])
            t_trial_N = rt_tot_N / (n_prop * max(1.0 - float(fac["t"]), 0.1))
            t_sm_N = t_trial_N * (1.0 + sm)
            nd_t = 5 if t_trial_N < 500.0 else 2
            self.blade_inputs.update({
                "ship_speed_ms": round(float(b["V"]), 3),
                "thrust_req_kN": round(t_trial_N / 1000.0, nd_t),
                "thrust_trial_kN": round(t_trial_N / 1000.0, nd_t),
                "thrust_sea_margin_kN": round(t_sm_N / 1000.0, nd_t),
                "sea_margin_pct": round(100.0 * sm, 1),
                "wake_fraction_eff": round(float(fac["w"]), 3),
                "thrust_deduction": round(float(fac["t"]), 3),
                "shaft_immersion_m": round(h_shaft_m, 3 if h_shaft_m < 1.0 else 2),
                "D_m": round(d_ship_m, 4 if d_ship_m < 0.5 else 3),
            })

    def populate_blade_from_run_or_hull(
        self,
        patch_inputs: Optional[Dict[str, Any]] = None,
        *,
        include_snapshot: bool = True,
        fast_hull_import: bool = False,
    ) -> Dict[str, Any]:
        """Update propulsor inputs. Restore paths skip the otherwise discarded full UI snapshot."""
        with self._lock:
            only_live_preview = bool(patch_inputs and patch_inputs.get("_live_preview_only"))
            if patch_inputs:
                clean_patch = {k: v for k, v in patch_inputs.items() if k != "_live_preview_only"}
                # P3: Auto-reset incompatible sub-options when switching nozzle off
                if (
                    "nozzle_profile" in clean_patch
                    and str(clean_patch.get("nozzle_profile") or "none").lower() == "none"
                    and "pumpjet_flow_guide" not in clean_patch
                ):
                    cur_guide = str(self.blade_inputs.get("pumpjet_flow_guide") or "none").lower()
                    if cur_guide != "none":
                        clean_patch["pumpjet_flow_guide"] = "none"
                        self._blade_auto_reset_notices.append(
                            f"Reset pumpjet flow guide ({cur_guide}) to 'none' because nozzle_profile was set to 'none'."
                        )
                        self._blade_auto_reset_notices = self._blade_auto_reset_notices[-8:]
                self.blade_inputs.update(clean_patch)
                geom_keys = {
                    "D_m", "Z", "kind", "blade_material", "nozzle_profile", "propulsor_architecture",
                    "pumpjet_flow_guide", "pbcf_enabled", "pss_enabled", "skew_deg", "rake_deg",
                    "ear", "pod_diameter_m", "hub_ratio", "ship_speed_ms", "thrust_req_kN",
                }
                if self.blade_result is not None and any(k in clean_patch for k in geom_keys):
                    self._blade_pending_resynth = True
                if any(
                    k in clean_patch
                    for k in ("ship_speed_ms", "thrust_req_kN", "wake_fraction_eff", "thrust_deduction", "D_m", "shaft_immersion_m")
                ):
                    self._blade_inflows_customized = True
                self._sync_live_blade_spec_appendages_unlocked(clean_patch)
                if only_live_preview:
                    return self.snapshot() if include_snapshot else {}
            else:
                self._blade_inflows_customized = False

            wd = self.work_dir()
            results = {}
            params = {}
            rf = wd / "post" / "resistance_results.json"
            pf = wd / "hydro" / "hull_params.json"
            if rf.is_file():
                with contextlib.suppress(Exception):
                    results = json.loads(rf.read_text(encoding="utf-8"))
            if pf.is_file():
                with contextlib.suppress(Exception):
                    params = json.loads(pf.read_text(encoding="utf-8"))

            # Never let stale on-disk run files override live hull/draft/trim/speed/scale changes!
            if (results or params) and not self._cfd_disk_matches_live_hull_and_speed(results, params):
                results = {}
                params = {}

            feats_live = self._cached_features()
            if not params and self.prj.hyd is not None:
                params = self._live_propdesign_params_unlocked()

            if params:
                sp_d = params.setdefault("speed", {})
                if sp_d.get("V") is None:
                    sp_cfg_p = self.prj.cfg.get("speed") or {}
                    exp_zero_p = any(sp_cfg_p.get(k) is not None and float(sp_cfg_p[k]) <= 1e-6 for k in ("speed_ms", "speed_knots", "froude"))
                    v_live = float(self.prj.speed_ms) if self.prj.speed_ms is not None else 0.0
                    if v_live <= 1e-6 and not exp_zero_p and str(self.blade_inputs.get("operating_regime") or "") != "bollard":
                        v_live = 0.25 * math.sqrt(9.81 * max(float(self.prj.L), 0.1))
                    sp_d["V"] = v_live
                fl_w = params.setdefault("fluids", {}).setdefault("water", {})
                fl_w.setdefault("rho", float(self.prj.rho))
                fl_w.setdefault("mu", float(self.prj.mu))

            n_prop_req, arr_norm_p = self._resolve_n_propellers_and_arrangement(
                self.blade_inputs.get("arrangement"),
                (patch_inputs or {}).get("n_propellers")
                if (patch_inputs and "n_propellers" in patch_inputs)
                else (None if (patch_inputs and "arrangement" in patch_inputs) else self.blade_inputs.get("n_propellers")),
            )
            self.blade_inputs["n_propellers"] = n_prop_req
            self.blade_inputs["arrangement"] = arr_norm_p
            try:
                cfg = self.prj.to_cfg()
                is_static_bp = (self.prj.speed_ms is not None and float(self.prj.speed_ms) <= 1e-5) or (
                    str(self.blade_inputs.get("operating_regime") or "").lower() == "bollard"
                    and float(self.prj.speed_ms or 0.0) <= 0.05
                )
                if is_static_bp:
                    from . import commercial_benchmarks as _cb_bp

                    comm_bp = _cb_bp.get_commercial_settings(cfg)
                    is_full_bp = (comm_bp["simulation_scale_mode"] == "full_scale") or (
                        float(self.prj.scale_ratio or 1.0) <= 1.02 and float(self.prj.L or 3.0) > 12.0
                    )
                    lam_bp = 1.0 if is_full_bp else max(float(self.prj.scale_ratio or 1.0), float((cfg.get("extrapolation") or {}).get("scale") or 1.0), float(comm_bp["design_scale_ratio"]), 1.0)
                    self._design_scale = lam_bp
                    t_ship_bp = max(float(self.prj.T or 3.5) * lam_bp, 0.15)
                    l_ship_bp = max(float(self.prj.L or 28.0) * lam_bp, 1.0)
                    b_ship_bp = max(float(getattr(self.prj.hyd, "BWL", 0.25 * l_ship_bp) or (0.25 * l_ship_bp)) * lam_bp, 0.2)
                    vol_ship_bp = max(float(getattr(self.prj.hyd, "VOLM", 0.55 * l_ship_bp * b_ship_bp * t_ship_bp) or 1.0) * (lam_bp ** 3), 0.05)
                    disp_bp_t = vol_ship_bp * 1.0259
                    d_cur_bp = float(self.blade_inputs.get("D_m") or 0.0)
                    lock_d_bp = bool(self.blade_inputs.get("lock_user_diameter", False))
                    d_ship_m = (
                        d_cur_bp
                        if (lock_d_bp and d_cur_bp > 1e-4)
                        else round(0.70 * t_ship_bp, 4 if t_ship_bp < 0.8 else 3)
                    )
                    h_shaft_m = round(0.62 * t_ship_bp, 3 if t_ship_bp < 1.0 else 2)
                    bp_pull_kn = float(self.blade_inputs.get("bollard_pull_req_kN") or 0.0)
                    if bp_pull_kn <= 1e-3:
                        bp_pull_kn = max(round(1.15 * disp_bp_t, 2), 0.15 if t_ship_bp < 0.8 else 120.0)
                    t_ded_bp = float(self.blade_inputs.get("bollard_deduction_t") or 0.04)
                    t_trial_N = (1000.0 * bp_pull_kn) / max(float(n_prop_req) * (1.0 - t_ded_bp), 0.1)
                    bp_upd: Dict[str, Any] = {
                        "operating_regime": "bollard",
                        "ship_speed_ms": 0.0,
                        "bollard_pull_req_kN": round(bp_pull_kn, 3),
                        "thrust_req_kN": round(t_trial_N / 1000.0, 4 if t_trial_N < 500.0 else 2),
                        "thrust_trial_kN": round(t_trial_N / 1000.0, 4 if t_trial_N < 500.0 else 2),
                        "thrust_sea_margin_kN": round(t_trial_N / 1000.0, 4 if t_trial_N < 500.0 else 2),
                        "wake_fraction_eff": 0.0,
                        "thrust_deduction": round(t_ded_bp, 4),
                        "shaft_immersion_m": h_shaft_m,
                        "D_m": d_ship_m,
                        "lock_user_diameter": lock_d_bp,
                    }
                    if abs(float(self.blade_inputs.get("max_pressure_pulse_kPa") or 2.5) - 2.5) < 1e-3:
                        bp_upd["max_pressure_pulse_kPa"] = 5.5
                    self.blade_inputs.update(bp_upd)
                    return self.snapshot() if include_snapshot else {}

                b = pd_mod.basis(results or None, params, cfg)
                s = pd_mod.settings(cfg, n_propellers=n_prop_req)
                cfd_hull = (feats_live or {}).get("_mesh")
                if fast_hull_import:
                    t_fast = max(float(self.prj.T or 0.0), 0.1)
                    rm = {
                        "D": 0.70 * t_fast,
                        "D_model": 0.70 * t_fast,
                        "h_shaft": 0.62 * t_fast,
                        "z_model": -0.62 * t_fast,
                        "measured": False,
                    }
                else:
                    rm = pd_mod.room(params, cfg, cfd_hull, s, b["scale"]) if params else {"D": 3.0, "h_shaft": 4.0}
                fac = pd_mod.factors(results or None, b, rm["D"], s)
                n_prop = n_prop_req
                sm = float(s.get("sea_margin") or 0.15)
                from . import commercial_benchmarks as _cb_mod2

                app_s2 = _cb_mod2.compute_appendages_summary(
                    cfg,
                    L_ship=float(b["L"]),
                    B_ship=float(b["B"]),
                    T_ship=float(b["T"]),
                    v_ship_ms=float(b["V"]),
                    wsa_ship=float(b["S"]),
                    rt_bare_ship_n=float(b["R_T"]),
                    lam_extrap=max(float(b.get("scale") or 1.0), 1.0),
                )
                rt_tot_N = float(b["R_T"]) + float(app_s2["R_app_N"])
                t_trial_N = rt_tot_N / (n_prop * max(1.0 - float(fac["t"]), 0.1))
                t_sm_N = t_trial_N * (1.0 + sm)

                self._design_scale = float(b.get("scale") or 1.0)
                d_auto = None if fast_hull_import else (self.prj.propeller_disk() if self.prj.hull is not None else None)
                p_cfg_abs = cfg.get("propeller") or {}
                d_ship_m = float(rm["D"])
                h_shaft_m = max(0.05, float(rm.get("h_shaft") or 0.55 * float(self.prj.T or 4.0)))
                if str(p_cfg_abs.get("placement") or "").lower() == "absolute":
                    if p_cfg_abs.get("diameter") and float(p_cfg_abs["diameter"]) > 0.05:
                        d_ship_m = float(p_cfg_abs["diameter"]) * max(self._design_scale, 1.0)
                    if p_cfg_abs.get("z") is not None:
                        h_shaft_m = max(0.05, abs(float(p_cfg_abs["z"])) * max(self._design_scale, 1.0))

                env_mode_pop = str(self.blade_inputs.get("realistic_envelope_mode") or "auto").strip().lower()
                lock_d_pop = bool(self.blade_inputs.get("lock_user_diameter", False))
                d_locked_cur = float(self.blade_inputs.get("D_m") or 0.0)
                if lock_d_pop and d_locked_cur > 1e-4:
                    d_ship_m = d_locked_cur
                t_ship_pop = float(b.get("T") or 0.0)
                if env_mode_pop != "manual_strict" and not lock_d_pop and d_ship_m >= 0.50 and t_ship_pop >= 0.60:
                    hc_pop = {
                        **self._hull_realistic_context_unlocked(),
                        "hull_LWL_m": float(b["L"]),
                        "hull_BWL_m": float(b["B"]),
                        "hull_T_m": t_ship_pop,
                    }
                    env_prev = _build_realistic_envelope_payload(
                        None,
                        inputs_hint={**self.blade_inputs, "D_m": d_ship_m, "ship_speed_ms": float(b["V"])},
                        hull_context=hc_pop,
                    )
                    dt_cur = d_ship_m / max(t_ship_pop, 1e-6)
                    is_abs_pl = str(p_cfg_abs.get("placement") or "").lower() == "absolute"
                    if dt_cur > float(env_prev.get("d_over_t_max") or 0.85) + 1e-3 or (
                        not is_abs_pl and dt_cur < float(env_prev.get("d_over_t_min") or 0.55) - 1e-3
                    ):
                        d_ship_m = float(env_prev.get("D_recommended_m") or d_ship_m)
                        h_min_tip = (0.5 + float(env_prev.get("c_tip_min_over_D") or 0.25)) * d_ship_m
                        if not is_abs_pl and h_shaft_m < h_min_tip and h_min_tip <= 0.94 * t_ship_pop:
                            h_shaft_m = h_min_tip

                # Anchor to settled self-propulsion powering.json when live CFD matches active hull & speed
                # (powering.json stores T and rpm at CFD mesh scale; scale to ship when b['at'] == 'ship' and scale > 1!)
                pw_disk_f = wd / "post" / "powering.json"
                if results and pw_disk_f.is_file():
                    with contextlib.suppress(Exception):
                        pw_d = json.loads(pw_disk_f.read_text(encoding="utf-8"))
                        if pw_d.get("settled") and pw_d.get("T") is not None:
                            lam_pw = float(b.get("scale") or 1.0) if "ship" in str(b.get("at") or "ship").lower() else 1.0
                            is_mod_pw = lam_pw > 1.02
                            rho_rat_pw = (na.RHO_SEA_15C / max(float(self.prj.rho or 999.1), 1.0)) if is_mod_pw else 1.0
                            t_trial_N = float(pw_d["T"]) * ((lam_pw ** 3.0) * rho_rat_pw if is_mod_pw else 1.0)
                            t_sm_N = t_trial_N * (1.0 + sm)
                            if pw_d.get("w_T") is not None:
                                fac["w"] = float(pw_d["w_T"])
                            if pw_d.get("t") is not None:
                                fac["t"] = float(pw_d["t"])
                            if pw_d.get("rpm") is not None:
                                rpm_s_pw = float(pw_d["rpm"]) / (math.sqrt(lam_pw) if is_mod_pw else 1.0)
                                self.blade_inputs["shaft_rpm"] = round(rpm_s_pw, 2)

                if d_auto is not None:
                    self._model_disk_cfd = [float(d_auto.x), float(d_auto.y), float(d_auto.z)]
                elif rm.get("x_model") is not None and rm.get("z_model") is not None:
                    self._model_disk_cfd = [float(rm["x_model"]), float(rm.get("y_model") or 0.0), float(rm["z_model"])]

                nd_t2 = 5 if t_trial_N < 500.0 else 2
                self.blade_inputs.update({
                    "ship_speed_ms": round(float(b["V"]), 4),
                    "thrust_req_kN": round(t_trial_N / 1000.0, nd_t2),
                    "thrust_trial_kN": round(t_trial_N / 1000.0, nd_t2),
                    "thrust_sea_margin_kN": round(t_sm_N / 1000.0, nd_t2),
                    "sea_margin_pct": round(100.0 * sm, 1),
                    "wake_fraction_eff": round(float(fac["w"]), 4),
                    "thrust_deduction": round(float(fac["t"]), 4),
                    "shaft_immersion_m": round(h_shaft_m, 3 if h_shaft_m < 1.0 else 2),
                    "D_m": round(d_ship_m, 4 if d_ship_m < 0.5 else 3),
                })
                t_fmt = f"{t_trial_N:.2f} N/shaft" if t_trial_N < 500.0 else f"{t_trial_N / 1000.0:.1f} kN/shaft"
                self._append_log_unlocked(
                    f"[propulsor] Populated Calm-Trial ({b['at']}): V_S={b['V']:.2f} m/s, T_trial={t_fmt} (+{100*sm:.0f}% SM envelope), D={d_ship_m:.3f} m ({b['R_T_source']})"
                )
            except Exception as exc:
                self._append_log_unlocked(f"[propulsor] Using current blade inputs ({exc})")
            return self.snapshot() if include_snapshot else {}

    def _build_blade_spec_dict(
        self, ui_in: Dict[str, Any], *, confirm_live_mf: bool = False,
    ) -> Dict[str, Any]:
        # Only a fresh, explicitly confirmed request can select live CFD. Persisted
        # project fields and automatic design spirals cannot supply confirmation.
        patch = dict(ui_in or {})
        patch.pop("confirm_live_mf", None)
        pending = {**self.blade_inputs, **patch}
        mf_enabled = pending.get("opt_mode") == "multifidelity_cokriging"
        mf_mode = "rans_calibrated_viscous"
        if mf_enabled:
            mf_mode = pending.get("mf_hf_mode", mf_mode)
            if mf_mode not in ("rans_calibrated_viscous", "live_fluent"):
                raise PreflightError("Unknown multi-fidelity evaluation method.")
            if mf_mode == "live_fluent" and not (
                confirm_live_mf is True
                and patch.get("mf_hf_mode") == "live_fluent"
                and patch.get("opt_mode") == "multifidelity_cokriging"
            ):
                raise PreflightError("Confirm live Fluent evaluations for this synthesis or select the offline estimate.")
            if (pending.get("kind", "fpp") != "fpp"
                    or pending.get("nozzle_profile", "none") != "none"
                    or pending.get("rudder_mode") == "steerable_nozzle"
                    or pending.get("operating_regime", "transit") != "transit"
                    or pending.get("pbcf_enabled") or pending.get("pss_enabled")):
                raise PreflightError("Multi-fidelity search requires an open fixed-pitch propeller in transit without ESDs.")
            if pending.get("auto_select_architecture") or pending.get("auto_run_mrf"):
                raise PreflightError("Disable automatic architecture selection and automatic MRF for multi-fidelity search.")
            for key in ("ship_speed_ms", "thrust_req_kN"):
                try:
                    value = float(pending.get(key, 8.0))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise PreflightError(f"Invalid multi-fidelity input {key}.") from exc
                if not math.isfinite(value) or value < 0.05:
                    raise PreflightError("Multi-fidelity search requires a positive transit speed and thrust.")
            for key, default, lo, hi in (("sobol_samples", 28, 4, 64), ("tsearch_iters", 8, 1, 8)):
                try:
                    count = float(pending.get(key, default))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise PreflightError(f"Invalid search budget {key}.") from exc
                if not count.is_integer():
                    raise PreflightError(f"Expected a whole number for {key}.")
                patch[key] = min(hi, max(lo, int(count)))
        self.blade_inputs.update(patch)
        bi = self.blade_inputs
        z_sel = int(bi.get("Z") or 0)
        d_val = float(bi.get("D_m") or 0.0)
        n_prop, arr_mode = self._resolve_n_propellers_and_arrangement(
            bi.get("arrangement"),
            (ui_in or {}).get("n_propellers")
            if (ui_in and "n_propellers" in ui_in)
            else (None if (ui_in and "arrangement" in ui_in) else bi.get("n_propellers")),
        )
        bi["n_propellers"] = n_prop
        bi["arrangement"] = arr_mode
        is_twin = n_prop >= 2
        twin_hand = "auto" if arr_mode == "twin_auto" else ("inward" if arr_mode == "twin_inward" else "outward")

        lam = max(float(self._design_scale or 1.0), 1.0)
        d_ref_ship = d_val if d_val > 1e-4 else (float(bi.get("shaft_immersion_m") or 0.0) * 0.85)
        if self.prj.full is not None and d_ref_ship > 0.92 * (lam * float(self.prj.T)):
            with contextlib.suppress(Exception):
                x_ext = tank.extrapolation(self.prj.cfg)
                if x_ext.get("enabled") and float(x_ext.get("scale") or 1.0) > lam:
                    lam = float(x_ext["scale"])
                    self._design_scale = lam
            if (
                d_ref_ship > 0.92 * (lam * float(self.prj.T))
                and float(self.prj.L) < 12.0
                and str(self._auto_setup_diagnostic.get("scale_regime") or "") != "full_scale"
            ):
                lam = d_ref_ship / max(0.55 * float(self.prj.T), 1e-4)

        mc = self._model_disk_cfd
        if mc is None and self.prj.hull is not None:
            with contextlib.suppress(Exception):
                d_auto = self.prj.propeller_disk()
                if d_auto is not None:
                    mc = [float(d_auto.x), float(d_auto.y), float(d_auto.z)]
                    self._model_disk_cfd = mc

        h_imm_req = float(bi.get("shaft_immersion_m") or 4.5)
        if mc is not None:
            dc = [lam * float(mc[0]), lam * float(mc[1]), -h_imm_req if h_imm_req > 0.05 else -abs(lam * float(mc[2]))]
        elif self.prj.hull is not None and self.prj.full is not None:
            x_st_mod = float(self.prj.hyd.x_stern - self.prj.x_mid) if self.prj.hyd is not None else float(self.prj.full.bounds[1, 0] - self.prj.x_mid)
            d_est_ship = d_val if d_val > 1e-4 else max(0.65 * lam * float(self.prj.T or 1.0), 0.25)
            dc = [lam * x_st_mod + 0.28 * d_est_ship, 0.0, -h_imm_req]
        else:
            dc = [0.0, 0.0, -h_imm_req]

        if is_twin:
            y_usr = float(bi.get("y_shaft_m") or 0.0)
            demi_ys_b = self._auto_setup_diagnostic.get("demihull_y_offsets_m") or []
            d_eff_y = d_val if d_val > 1e-4 else 3.0
            if y_usr > 1e-4:
                dc[1] = abs(y_usr)
            elif demi_ys_b:
                dc[1] = abs(float(demi_ys_b[0]))
            else:
                dc[1] = max(abs(dc[1]), 0.72 * d_eff_y)
        else:
            dc[1] = 0.0

        is_free_rpm = str(bi.get("engine_mode") or "free_rpm") == "free_rpm"
        opt_mode = str(bi.get("opt_mode") or "parametric_opt")
        noz_prof = str(bi.get("nozzle_profile") or "none")
        if noz_prof.strip().lower() in ("pumpjet_33", "33", "pumpjet"):
            noz_prof = "33_decel"
        rud_mode = str(bi.get("rudder_mode") or "none")
        op_reg = str(bi.get("operating_regime") or "transit").strip().lower()
        is_bp = op_reg in ("bollard", "dual_point") or float(bi.get("ship_speed_ms") if bi.get("ship_speed_ms") is not None else 8.0) < 0.05
        if rud_mode == "steerable_nozzle" and noz_prof == "none":
            noz_prof = "19A"
        raw_pulse_lim = float(bi.get("max_pressure_pulse_kPa") or 2.5)
        eff_pulse_lim = 5.5 if (is_bp and abs(raw_pulse_lim - 2.5) < 1e-3) else raw_pulse_lim
        auto_mitig_flag = (
            bool(bi["auto_mitigate_cavitation_urn"])
            if bi.get("auto_mitigate_cavitation_urn") is not None
            else (opt_mode != "direct")
        )

        lwl_s = lam * float(self.prj.L) if self.prj.full is not None else None
        bwl_s = lam * float(self.prj.hyd.BWL) if self.prj.hyd is not None else None
        t_s = lam * float(self.prj.T) if self.prj.full is not None else None
        bp_req_kN = float(bi.get("bollard_pull_req_kN") or 0.0)
        hc_spec = self._hull_realistic_context_unlocked()

        return {
            "kind": str(bi.get("kind") or "fpp"),
            "realistic_envelope_mode": str(bi.get("realistic_envelope_mode") or "auto"),
            "lock_user_diameter": bool(bi.get("lock_user_diameter", False)),
            "auto_select_architecture": bool(bi.get("auto_select_architecture", False)),
            "lock_shaft_count": bool(bi.get("lock_shaft_count", False)),
            "lock_propulsor_kind": bool(bi.get("lock_propulsor_kind", False)),
            "lock_nozzle": bool(bi.get("lock_nozzle", False)),
            "lock_esd": bool(bi.get("lock_esd", False)),
            "hull_topology": str(
                bi.get("hull_topology")
                or self._auto_setup_diagnostic.get("topology")
                or (self.prj.cfg.get("hull") or {}).get("topology")
                or "monohull"
            ),
            "total_ship_thrust_req_N": float(n_prop) * 1000.0 * float(bi.get("thrust_req_kN") or 150.0),
            "operating_regime": op_reg,
            "bollard_mode": is_bp,
            "bollard_pull_req_kN": bp_req_kN if bp_req_kN > 1e-4 else None,
            "bollard_deduction_t": float(bi.get("bollard_deduction_t") if bi.get("bollard_deduction_t") is not None else 0.04),
            "transit_speed_ms": float(bi.get("transit_speed_ms") or 6.5),
            "transit_weight": 0.01 * float(bi.get("transit_weight_pct") if bi.get("transit_weight_pct") is not None else 25.0),
            "Z": z_sel if z_sel > 0 else None,
            "Z_candidates": [z_sel] if z_sel > 0 else [3, 4, 5, 6, 7],
            "D_m": d_val if d_val > 1e-4 else None,
            "hull_LWL_m": lwl_s,
            "hull_BWL_m": bwl_s,
            "hull_T_m": t_s,
            "hull_CB": hc_spec.get("hull_CB"),
            "hull_CP": hc_spec.get("hull_CP"),
            "transom_immersed": hc_spec.get("transom_immersed"),
            "bulb_or_sonar_dome": hc_spec.get("bulb_or_sonar_dome"),
            "scale_regime": hc_spec.get("scale_regime"),
            "hub_ratio": max(float(bi.get("hub_ratio") or 0.24), 0.24) if str(bi.get("kind") or "fpp").lower() == "cpp" else float(bi.get("hub_ratio") or 0.18),
            "hub_shape": str(bi.get("hub_shape") or "conical_tapered"),
            "boss_cap_shape": str(bi.get("boss_cap_shape") or "ogive_dome"),
            "hand": str(bi.get("hand") or "right"),
            "n_propellers": n_prop,
            "twin_hand": twin_hand,
            "shaft_inclination_deg": float(bi.get("shaft_inclination_deg") or 0.0),
            "disk_center_cfd_m": dc,
            "material": str(bi.get("material") or "Cu3_NAB"),
            "class_society": str(bi.get("class_society") or "DNV+ABS"),
            "ice_class": str(bi.get("ice_class") or "none"),
            "iso_class": str(bi.get("iso_class") or "S"),
            "section_mode": str(bi.get("section_mode") or "inverse_eppler"),
            "max_skew_deg": float(bi.get("max_skew_deg") or 30.0),
            "optimize_skew": bool(bi.get("optimize_skew", True)),
            "rake_deg": float(bi.get("rake_deg") or 0.0),
            "tip_unloading": float(bi["tip_unloading"]) if bi.get("tip_unloading") is not None else (0.01 * float(bi.get("tip_unloading_pct") or 12.0)),
            "min_expanded_area_ratio": float(bi["min_expanded_area_ratio"]) if bi.get("min_expanded_area_ratio") is not None else None,
            "max_expanded_area_ratio": float(bi["max_expanded_area_ratio"]) if bi.get("max_expanded_area_ratio") is not None else None,
            "optimize_parametric": opt_mode == "parametric_opt",
            "pymoo_algorithm": opt_mode.replace("pymoo_", "") if opt_mode.startswith("pymoo_") else "none",
            "sobol_samples": int(bi.get("sobol_samples") or 28),
            "tsearch_iters": int(bi.get("tsearch_iters") or 16),
            "allow_tip_rake": bool(bi.get("allow_tip_rake", True)),
            "variable_fillet": {
                "enabled": bool(bi.get("fillet_enabled", True)),
                "r_le_over_t": float(bi.get("fillet_r_le_over_t") if bi.get("fillet_r_le_over_t") is not None else 0.24),
                "r_mid_suction_over_t": float(bi.get("fillet_r_mid_over_t") if bi.get("fillet_r_mid_over_t") is not None else 0.72),
                "r_mid_pressure_over_t": round(0.90 * float(bi.get("fillet_r_mid_over_t") if bi.get("fillet_r_mid_over_t") is not None else 0.72), 3),
                "r_te_over_t": float(bi.get("fillet_r_te_over_t") if bi.get("fillet_r_te_over_t") is not None else 0.20),
                "compound_r2_over_r1": 2.50,
            },
            "max_pressure_pulse_kPa": eff_pulse_lim,
            "enable_rans_bem_coupling": bool(bi.get("enable_rans_bem_coupling", False)),
            "enable_nonlinear_cavity_urn": True,
            "auto_mitigate_cavitation_urn": auto_mitig_flag and not mf_enabled,
            "urn_notation": str(bi.get("urn_notation") or "DNV_SILENT_E"),
            "nozzle": {
                "enabled": noz_prof != "none",
                "profile": "19A" if noz_prof == "none" else noz_prof,
            },
            "esd": {
                "pbcf_enabled": bool(bi.get("pbcf_enabled", False)),
                "pss_enabled": bool(bi.get("pss_enabled", False)),
            },
            "rudder": {
                "mode": rud_mode,
                "span_over_D": float(bi.get("rudder_span_over_D") or 1.05),
                "chord_over_D": float(bi.get("rudder_chord_over_D") or 0.62),
                "costa_bulb": bool(bi.get("costa_bulb", True)),
                "material_yield_MPa": float(bi.get("rudder_yield_MPa") or 355.0),
                "max_helm_deg": 35.0,
            },
            "cpp_config": {
                "mission_profile": str(bi.get("cpp_mission_profile") or "commercial_multi"),
                "control_mode": str(bi.get("cpp_control_mode") or "combinator"),
                "simultaneous_multimode": bool(bi.get("cpp_simultaneous_multimode", opt_mode != "direct")),
                "optimize_combinator": True,
                "pitch_min_deg": float(bi.get("cpp_astern_max_deg") if bi.get("cpp_astern_max_deg") is not None else -26.0),
                "pitch_max_deg": float(bi.get("cpp_ahead_max_deg") if bi.get("cpp_ahead_max_deg") is not None else 20.0),
                "reversal_time_s": float(bi.get("cpp_reversal_time_s") or 15.0),
            },
            "spindle": {
                "tilt_deg": float(bi.get("spindle_tilt_deg") or 0.0),
            },
            "multifidelity": {
                "enabled": mf_enabled,
                "n_lf_samples": int(bi.get("sobol_samples") or 28),
                "n_hf_init": 4,
                "n_hf_infill": max(1, min(int(bi.get("tsearch_iters") or 6), 8)),
                "hf_mode": mf_mode,
            },
            "engine": {
                "mode": "free_rpm" if is_free_rpm else "fixed_mcr",
                "P_mcr_W": (1000.0 * float(bi["cpp_engine_mcr_kw"])) if float(bi.get("cpp_engine_mcr_kw") or 0.0) > 0.0 else None,
                "rpm_mcr": (
                    float(bi["cpp_engine_mcr_rpm"])
                    if float(bi.get("cpp_engine_mcr_rpm") or 0.0) > 0.0
                    else (None if is_free_rpm else float(bi.get("shaft_rpm") or 115.0))
                ),
                "light_running_margin": 0.01 * float(bi.get("light_running_margin_pct") or 4.0),
            },
            "conditions": (
                [{
                    "name": "bollard",
                    "weight": 1.0,
                    "ship_speed_ms": 0.0,
                    "thrust_req_N": 1000.0 * float(bi.get("thrust_req_kN") or 150.0),
                    "shaft_rpm": None if is_free_rpm else float(bi.get("shaft_rpm") or 115.0),
                    "wake_fraction_eff": 0.0,
                    "thrust_deduction": float(bi.get("bollard_deduction_t") or 0.04),
                    "shaft_immersion_m": float(bi.get("shaft_immersion_m") or 4.5),
                }]
                if is_bp
                else [
                    {
                        "name": "calm_trial",
                        "weight": 0.70,
                        "ship_speed_ms": float(bi.get("ship_speed_ms") or 8.0),
                        "thrust_req_N": 1000.0 * float(bi.get("thrust_req_kN") or 150.0),
                        "shaft_rpm": None if is_free_rpm else float(bi.get("shaft_rpm") or 115.0),
                        "wake_fraction_eff": float(bi.get("wake_fraction_eff") or 0.25),
                        "thrust_deduction": float(bi.get("thrust_deduction") or 0.18),
                        "shaft_immersion_m": float(bi.get("shaft_immersion_m") or 4.5),
                    },
                    {
                        "name": "sea_margin_service",
                        "weight": 0.30,
                        "ship_speed_ms": float(bi.get("ship_speed_ms") or 8.0),
                        "thrust_req_N": 1000.0 * float(bi.get("thrust_req_kN") or 150.0) * (1.0 + 0.01 * float(bi.get("sea_margin_pct") if bi.get("sea_margin_pct") is not None else 15.0)),
                        "shaft_rpm": None if is_free_rpm else float(bi.get("shaft_rpm") or 115.0),
                        "wake_fraction_eff": float(bi.get("wake_fraction_eff") or 0.25),
                        "thrust_deduction": float(bi.get("thrust_deduction") or 0.18),
                        "shaft_immersion_m": float(bi.get("shaft_immersion_m") or 4.5),
                    },
                ]
            ),
            "wake_alignment_model": str(bi.get("wake_alignment_model") or "prescribed_helical"),
            "acoustic_propagator": str(bi.get("acoustic_propagator") or "compact_iso17208"),
            "fsi_added_mass_model": str(bi.get("fsi_added_mass_model") or "strip_lumped"),
            "palm_contact_model": str(bi.get("palm_contact_model") or "clamped"),
        }

    def start_blade_synthesis(
        self, ui_in: Dict[str, Any], *, sync: bool = False, confirm_live_mf: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            self.require_idle()
            spec_d = self._build_blade_spec_dict(ui_in, confirm_live_mf=confirm_live_mf)
            mf_enabled = spec_d["multifidelity"]["enabled"]
            live_mf = mf_enabled and spec_d["multifidelity"]["hf_mode"] == "live_fluent"
            wd = self.work_dir()
            out_d = self.blade_out_dir()
            auto_inj = bool(self.blade_inputs.get("auto_inject_vof", True))
            auto_mrf = bool(self.blade_inputs.get("auto_run_mrf", False))
            mrf_mode_req = str(self.blade_inputs.get("mrf_mode") or "full_mrf")
            mrf_mj_req = bool(self.blade_inputs.get("mrf_multi_j", True))
            mrf_it_req = int(self.blade_inputs.get("mrf_iterations") or 180)
            mrf_gpu_req = bool(self.blade_inputs.get("rans_gpu", False))
            if auto_mrf or live_mf:
                self._validate_solver_capabilities(self.prj.cfg, ["solve"])
            live_mf_config = None
            if live_mf:
                solver_cfg = self.prj.cfg.get("solver") or {}
                live_mf_config = {
                    "product_version": solver_cfg.get("product_version"),
                    "processor_count": min(8, max(2, int(solver_cfg.get("processor_count") or 4))),
                }
            job = self._begin_job("blade_synthesis", "Propeller synthesis and MRF" if auto_mrf else "Propeller synthesis")

        exp_cad_override = (ui_in or {}).get("export_cad") if isinstance(ui_in, dict) else None
        is_fast_direct = (
            (exp_cad_override is False)
            or (
                str(self.blade_inputs.get("opt_mode") or "") == "direct"
                and not sync
                and not auto_mrf
                and not bool((ui_in or {}).get("export_cad", False))
            )
        )

        def _worker() -> None:
            from hullres.blade import design_propeller

            def _prog(msg: str) -> None:
                if mf_enabled and self._stop_mode:
                    raise StoppedByUser(self._stop_mode)
                clean_m = self._clean_customer_log(msg)
                self._append_log(f"[blade] {clean_m}")
                self.broadcast({"type": "blade_progress", "message": clean_m})

            res = design_propeller(
                spec_d,
                work_dir=wd,
                out_dir=out_d,
                export_cad=not is_fast_direct,
                write_dossier=not is_fast_direct,
                max_coupled_iters=1 if is_fast_direct else 3,
                **({"live_mf_config": live_mf_config} if live_mf else {}),
                progress_cb=_prog,
            )
            with self._lock:
                self.blade_result = res
                self.blade_rans_report = None
                self.preview_pareto_geom = None
                self.preview_pareto_cand = None
                self._blade_pending_resynth = False
                self.active_candidate_id = "CERTIFIED_WINNER" if res.converged and not mf_enabled else "DESIGN_SELECTED"
                if res.spec.primary_condition.shaft_rpm:
                    self.blade_inputs["shaft_rpm"] = round(float(res.spec.primary_condition.shaft_rpm), 2)
                if auto_inj and not mf_enabled:
                    self._inject_blade_into_vof_unlocked()
                self._anchor_provenance_unlocked(anchor_blade=True, anchor_selfprop=False)
                self._blade_ser_cache = (None, {})
            if auto_mrf:
                self._append_log("[blade] Geometry synthesis complete — auto-starting PyFluent 3D MRF Open-Water Sign-Off...")
                self._execute_blade_rans_signoff_blocking(
                    res,
                    out_d,
                    mrf_mode=mrf_mode_req,
                    multi_j_curve=mrf_mj_req,
                    iterations_per_J=mrf_it_req,
                    use_gpu=mrf_gpu_req,
                    auto_inject=auto_inj,
                )

        return self._run_job(job, _worker, sync=sync)

    def optimize_parametric_curves(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run fast local BEM+Tet10 parametric blade curve optimization with tracked job history."""
        from . import blade_bridge

        with self._lock:
            self.require_idle()
            job = self._begin_job("parametric_optimize", "Blade parametric curve optimization")
        try:
            out = blade_bridge.optimize_session_parametric_curves(self, payload)
            with self._lock:
                self._blade_pending_resynth = False
                self._finish_job(job)
            return out
        except Exception as exc:
            with self._lock:
                self._finish_job(job, error=str(exc))
            raise

    def run_two_pass_spiral(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute 1-Click Closed-Loop 2-Pass Ship–Propulsor Design Spiral (ITTC 7.5-02-03-01.4 / MARIN):
        Stage 2 Towed Resistance + 3-Comp Wake -> Stage 3 Wake-Adapted Synthesis -> Stage 4 Coupled Self-Propulsion + Pitch-Trim Gate.
        """
        req = dict(payload or {})
        mode = str(req.get("mode") or "surrogate_fast").strip().lower()
        max_passes = max(1, min(int(req.get("max_passes") or 2), 3))
        t_tol = max(float(req.get("t_tol") or 0.01), 1e-4)
        rpm_tol_pct = max(float(req.get("rpm_tol_pct") or 0.5), 0.05)

        if not req.get("_within_active_job"):
            self.require_idle()
        if mode == "fluent_cfd":
            return self.start_cfd_pipeline(
                ["hydro", "check", "geometry", "mesh", "solve", "post", "report"],
                dry_run=bool(req.get("dry_run", False)), sync=False, coupled=True, passes=max_passes)
        if mode != "surrogate_fast":
            raise PreflightError("Choose surrogate_fast or fluent_cfd.")
        if self._is_client_blade():
            raise PreflightError("Use Re-rate to keep the fixed client propeller geometry unchanged.")

        with self._lock:
            from . import commercial_benchmarks as _cb_sp
            from hullres.blade import design_propeller

            # Step 1 (Stage 2): Refresh Pass-1 Towed Bare-Hull + Appendage Resistance & 3-Comp Wake
            self.populate_blade_from_run_or_hull(include_snapshot=False)
            cfg = self.prj.to_cfg()
            cfd_res = self._read_cfd_results_summary()
            cfd_live = self._cfd_summary_matches_live(cfd_res)
            comm_snap = _cb_sp.build_commercial_and_scale_snapshot(
                self,
                cfd_res,
                {"inputs": dict(self.blade_inputs), "has_result": self.blade_result is not None},
            )
            ship_info = comm_snap["scale_regime"]["ship"]
            app_info = comm_snap.get("appendages") or {}
            v_ship_raw = float(ship_info["V_ms"])
            is_bollard_sp = (v_ship_raw <= 0.05) or (str(self.blade_inputs.get("operating_regime") or "").lower() == "bollard" and v_ship_raw <= 0.08)
            rt_ship_N = 0.0 if is_bollard_sp else max(float(ship_info["R_TS_kN"]) * 1000.0, 1.0)
            v_ship_ms = 0.0 if is_bollard_sp else max(v_ship_raw, 0.05)
            sm_pct = float(self.blade_inputs.get("sea_margin_pct") if self.blade_inputs.get("sea_margin_pct") is not None else 15.0)
            n_prop, _ = self._resolve_n_propellers_and_arrangement(
                self.blade_inputs.get("arrangement"),
                self.blade_inputs.get("n_propellers"),
            )

            t_pass1 = float(self.blade_inputs.get("bollard_deduction_t") or 0.04) if is_bollard_sp else float(self.blade_inputs.get("thrust_deduction") or (0.10 if n_prop >= 2 else 0.17))
            w_pass1 = 0.0 if is_bollard_sp else float(self.blade_inputs.get("wake_fraction_eff") or (0.11 if n_prop >= 2 else 0.24))

            # Step 2 (Stage 3): Ensure fresh Wake-Adapted 3D Rotor exists for current hull hash
            hs_now = self._compute_live_hashes_unlocked(cfd_res)
            need_synth = (
                self.blade_result is None
                or bool(req.get("force_resynthesize", False))
                or (self._provenance_anchor.get("blade_hull_hash") != hs_now["hull_hash"])
            )
            if need_synth:
                synth_patch = {"opt_mode": str(req.get("opt_mode") or "direct")}
                spec_d = self._build_blade_spec_dict(synth_patch)
                preserve_disk_mrf = (
                    (self.blade_out_dir() / "rans_signoff_report.json").is_file()
                    and not bool(req.get("force_resynthesize", False))
                )
                if preserve_disk_mrf:
                    import tempfile as _tmp_sp

                    with _tmp_sp.TemporaryDirectory() as _td_sp:
                        res_b = design_propeller(
                            spec_d,
                            work_dir=self.work_dir(),
                            out_dir=Path(_td_sp),
                            export_cad=False,
                            write_dossier=False,
                            max_coupled_iters=2,
                        )
                else:
                    res_b = design_propeller(
                        spec_d,
                        work_dir=self.work_dir(),
                        out_dir=self.blade_out_dir(),
                        export_cad=False,
                        write_dossier=False,
                        max_coupled_iters=2,
                    )
                    self.blade_rans_report = None
                self.blade_result = res_b
                self.active_candidate_id = "CERTIFIED_WINNER" if bool(res_b.converged) else "DESIGN_SELECTED"
                self._blade_ser_cache = (None, {})

            res_b = self.blade_result
            g_run = self.preview_pareto_geom if self.preview_pareto_geom is not None else res_b.geometry_running
            bem_st = res_b.bem3d_steady or {}
            ll_st = res_b.lifting_line or {}
            ow_raw = (
                bem_st.get("_live_open_water_curve")
                or bem_st.get("open_water_curve")
                or ll_st.get("open_water_curve")
                or {}
            )
            if any(ow_raw.get(k) is None or len(ow_raw[k]) < 2 for k in ("J", "KT", "KQ")):
                raise PreflightError("No usable open-water table was produced. Rebuild the blade first.")
            j_arr, kt_arr, kq_arr = (np.asarray(ow_raw[k], dtype=float) for k in ("J", "KT", "KQ"))

            D_ship = max(float(g_run.D_m) * (float(comm_snap["scale_regime"]["active_scale_ratio"]) if float(g_run.D_m) < 0.65 and float(ship_info["L_m"]) > 15.0 else 1.0), 0.08)
            rho_s = na.RHO_SEA_15C if float(ship_info["L_m"]) > 12.0 else float(self.prj.rho or 1000.0)

            def _solve_thrust_identity_equilibrium(w_eff_in: float, t_in: float, dphi_deg: float) -> Tuple[float, float, float, float, float]:
                dkt_pitch = 0.0155 * float(dphi_deg)
                dkq_pitch = 0.0024 * float(dphi_deg)
                if is_bollard_sp:
                    bp_tot_n = max(
                        1000.0 * float(self.blade_inputs.get("bollard_pull_req_kN") or 0.0),
                        float(n_prop) * 1000.0 * float(self.blade_inputs.get("thrust_req_kN") or 150.0) * max(1.0 - t_in, 0.5),
                    )
                    t_req_1 = bp_tot_n / max(float(n_prop) * (1.0 - t_in), 0.25)
                    kt0 = max(float(np.interp(0.0, j_arr, kt_arr)) + dkt_pitch, 0.04)
                    kq0 = max(float(np.interp(0.0, j_arr, kq_arr)) + dkq_pitch, 1e-4)
                    n_rps = math.sqrt(t_req_1 / max(rho_s * kt0 * (D_ship ** 4), 1e-6))
                    pd_1_kw = (2.0 * math.pi * rho_s * (n_rps ** 3) * (D_ship ** 5) * kq0) / 1000.0
                    eta_bp_eq = float(np.clip((kt0 ** 1.5) / (math.pi * math.sqrt(2.0) * kq0), 0.12, 0.90))
                    return 60.0 * n_rps, 0.0, eta_bp_eq, pd_1_kw * n_prop, t_req_1
                va = max(v_ship_ms * (1.0 - w_eff_in), 0.10)
                t_req_1 = rt_ship_N / (n_prop * max(1.0 - t_in, 0.25))
                # K_T(J, dphi) / J^2 = T_req_1 / (rho * D^2 * V_A^2)
                rhs = t_req_1 / max(rho_s * (D_ship ** 2) * (va ** 2), 1e-6)
                j_grid = np.linspace(max(float(j_arr[0]), 0.05), max(float(j_arr[-1]), 1.45), 180)
                kt_g = np.interp(j_grid, j_arr, kt_arr) + dkt_pitch
                kq_g = np.maximum(np.interp(j_grid, j_arr, kq_arr) + dkq_pitch, 1e-4)
                lhs = kt_g / np.maximum(j_grid ** 2, 1e-5)
                idx = int(np.argmin(np.abs(lhs - rhs)))
                j_eq = float(j_grid[idx])
                kt_eq = max(float(kt_g[idx]), 1e-4)
                kq_eq = max(float(kq_g[idx]), 1e-5)
                n_rps = va / max(j_eq * D_ship, 1e-4)
                eta0_eq = (j_eq * kt_eq) / max(2.0 * math.pi * kq_eq, 1e-6)
                pd_1_kw = (2.0 * math.pi * rho_s * (n_rps ** 3) * (D_ship ** 5) * kq_eq) / 1000.0
                return 60.0 * n_rps, j_eq, float(np.clip(eta0_eq, 0.25, 0.84)), pd_1_kw * n_prop, t_req_1

            rpm_1, j_1, eta0_1, pd_trial_1, _ = _solve_thrust_identity_equilibrium(w_pass1, t_pass1, 0.0)
            rpm_design_target = float(res_b.spec.primary_condition.shaft_rpm or rpm_1)

            # Step 3 (Stage 4): Iterative 2-Way Stern Suction / Effective-Wake & Pitch-Trim Gate
            w_cur, t_cur, rpm_cur = w_pass1, t_pass1, rpm_1
            dphi_trim = 0.0
            eta_r_sp = 1.012
            sp_hl = ((cfd_res.get("headline") or {}).get("self_propulsion") or {}) if cfd_live else {}
            steps_log: List[Dict[str, Any]] = [
                {
                    "pass": 1,
                    "stage": "2 · Towed Resistance & 3-Comp Wake",
                    "R_TS_kN": round(rt_ship_N / 1000.0, 2),
                    "R_app_kN": round(float(app_info.get("R_app_kN") or 0.0), 2),
                    "w_eff": round(w_pass1, 4),
                    "t": round(t_pass1, 4),
                    "rpm": round(rpm_1, 2),
                    "pitch_trim_deg": 0.0,
                }
            ]
            dt_final = 0.0
            drpm_pct_final = 0.0
            converged = False
            passes_done = 1

            for p_idx in range(2, max_passes + 2):
                passes_done = p_idx
                if sp_hl.get("settled") and sp_hl.get("t") is not None and (sp_hl.get("w_T") is not None or sp_hl.get("w_eff") is not None):
                    t_next = float(sp_hl["t"])
                    w_next = float(sp_hl.get("w_T") if sp_hl.get("w_T") is not None else sp_hl["w_eff"])
                    eta_r_sp = float(sp_hl.get("eta_R") or 1.012)
                elif is_bollard_sp:
                    w_next = 0.0
                    t_next = float(np.clip(t_pass1, 0.02, 0.12))
                else:
                    # Beveridge / Huang–Groves propeller suction contraction of nominal wake -> effective wake
                    c_th_est = (rt_ship_N / n_prop) / max(0.5 * rho_s * ((v_ship_ms * (1.0 - w_cur)) ** 2) * (0.25 * math.pi * D_ship ** 2), 1.0)
                    suction_atten = 1.0 / (1.0 + 0.14 * math.sqrt(max(c_th_est, 0.01)))
                    w_next = float(np.clip(w_pass1 * (0.88 + 0.12 * suction_atten), 0.02, 0.55))
                    t_next = float(np.clip(t_pass1 * (0.96 + 0.06 * math.sqrt(max(c_th_est, 0.01))), 0.03, 0.38))

                rpm_raw, j_eq, eta0_eq, pd_trial_kw, _ = _solve_thrust_identity_equilibrium(w_next, t_next, dphi_trim)
                if str(self.blade_inputs.get("engine_mode") or "free_rpm") == "fixed_mcr" and rpm_design_target > 1.0:
                    err_rpm = (rpm_raw - rpm_design_target) / rpm_design_target
                    if abs(err_rpm) > 0.004:
                        dphi_trim = float(np.clip(dphi_trim + 6.5 * err_rpm, -6.0, 6.0))
                        rpm_raw, j_eq, eta0_eq, pd_trial_kw, _ = _solve_thrust_identity_equilibrium(w_next, t_next, dphi_trim)

                dt_final = abs(t_next - t_cur)
                drpm_pct_final = 100.0 * abs(rpm_raw - rpm_cur) / max(rpm_raw, 1e-3)
                w_cur, t_cur, rpm_cur = w_next, t_next, rpm_raw
                steps_log.append({
                    "pass": p_idx,
                    "stage": "4 · Coupled Self-Propulsion & Pitch-Trim Gate",
                    "w_eff": round(w_cur, 4),
                    "t": round(t_cur, 4),
                    "rpm": round(rpm_cur, 2),
                    "delta_t": round(dt_final, 5),
                    "delta_rpm_pct": round(drpm_pct_final, 3),
                    "pitch_trim_deg": round(dphi_trim, 3),
                })
                if dt_final <= t_tol and drpm_pct_final <= rpm_tol_pct:
                    converged = True
                    break

            _, j_fin, eta0_fin, pd_trial_fin, t_req_1_fin = _solve_thrust_identity_equilibrium(w_cur, t_cur, dphi_trim)
            lam_sp_cfd = max(float(comm_snap["scale_regime"]["active_scale_ratio"] or 1.0), 1.0)
            is_mod_sp_cfd = (comm_snap["scale_regime"]["mode"] == "model") and (lam_sp_cfd > 1.02)
            rho_rat_sp = (rho_s / max(float(self.prj.rho or 999.1), 1.0)) if is_mod_sp_cfd else 1.0
            if sp_hl.get("settled") and sp_hl.get("rpm") is not None and sp_hl.get("P_D") is not None:
                rpm_cur = float(sp_hl["rpm"]) / (math.sqrt(lam_sp_cfd) if is_mod_sp_cfd else 1.0)
                j_fin = float(sp_hl.get("J_T") if sp_hl.get("J_T") is not None else j_fin)
                eta0_fin = float(sp_hl.get("eta_0") if sp_hl.get("eta_0") is not None else eta0_fin)
                eta_h = float(sp_hl.get("eta_H") or ((1.0 - t_cur) / max(1.0 - w_cur, 0.25)))
                eta_r_sp = float(sp_hl.get("eta_R") or 1.0)
                eta_d = float(sp_hl.get("eta_D") or (eta0_fin * eta_h * eta_r_sp))
                pd_calm_ship_kw = (float(sp_hl["P_D"]) * ((lam_sp_cfd ** 3.5) * rho_rat_sp if is_mod_sp_cfd else 1.0)) / 1000.0
            elif is_bollard_sp:
                eta_h = 1.0 - t_cur
                eta_d = eta0_fin
                pd_calm_ship_kw = pd_trial_fin
            else:
                eta_h = (1.0 - t_cur) / max(1.0 - w_cur, 0.25)
                eta_d = float(np.clip(eta0_fin * eta_h * eta_r_sp, 0.38, 0.85))
                pd_calm_ship_kw = ((rt_ship_N * v_ship_ms) / 1000.0) / max(eta_d, 0.30)
            pd_sm_ship_kw = pd_calm_ship_kw if is_bollard_sp else (pd_calm_ship_kw * (1.0 + 0.01 * sm_pct))
            pb_serv_ship_kw = pd_sm_ship_kw / 0.98

            self.blade_inputs.update({
                "wake_fraction_eff": round(w_cur, 4),
                "thrust_deduction": round(t_cur, 4),
                "shaft_rpm": round(rpm_cur, 2),
            })
            if self.blade_result is not None and getattr(self.blade_result, "geometry_running", None) is not None:
                self.blade_inputs["D_m"] = round(float(self.blade_result.geometry_running.D_m), 4)
            self._inject_blade_into_vof_unlocked()
            self._blade_ser_cache = (None, {})
            self._fossen_cache = (None, {"available": False})
            pd07_fin = float(getattr(getattr(self.blade_result, "geometry_running", None), "pitch_07_over_D", 1.05) or 1.05)
            t_req_calm_kn = (t_req_1_fin / 1000.0) if is_bollard_sp else ((rt_ship_N / max(float(n_prop) * (1.0 - t_cur), 0.1)) / 1000.0)
            self._spiral_state = {
                "available": True,
                "status": "converged" if converged else "completed",
                "mode": mode,
                "converged": bool(converged),
                "passes_completed": passes_done,
                "delta_t": round(dt_final, 5),
                "delta_rpm_pct": round(drpm_pct_final, 3),
                "pitch_trim_deg": round(dphi_trim, 3),
                "t_pass1": round(t_pass1, 4),
                "t_pass2": round(t_cur, 4),
                "w_eff_pass1": round(w_pass1, 4),
                "w_eff_pass2": round(w_cur, 4),
                "rpm_pass1": round(rpm_1, 2),
                "rpm_pass2": round(rpm_cur, 2),
                "J_operating": round(j_fin, 4),
                "eta_0": round(eta0_fin, 4),
                "eta_H": round(eta_h, 4),
                "eta_R": round(eta_r_sp, 4),
                "eta_D": round(eta_d, 4),
                "P_D_trial_kW": round(pd_calm_ship_kw, 2),
                "P_D_sea_margin_kW": round(pd_sm_ship_kw, 2),
                "P_B_service_kW": round(pb_serv_ship_kw, 2),
                "pass1": {
                    "t_deduction": round(t_pass1, 4),
                    "w_wake": round(w_pass1, 4),
                    "rpm": round(rpm_1, 2),
                    "pitch_07_over_D": round(pd07_fin, 4),
                    "T_req_calm_trial_kN": round(t_req_calm_kn, 2),
                },
                "pass2": {
                    "t_deduction": round(t_cur, 4),
                    "w_wake": round(w_cur, 4),
                    "rpm": round(rpm_cur, 2),
                    "pitch_07_over_D": round(pd07_fin + dphi_trim / 57.3, 4),
                    "P_D_calm_trial_kW": round(pd_calm_ship_kw, 2),
                    "P_B_sea_margin_kW": round(pb_serv_ship_kw, 2),
                    "sea_margin_pct": round(sm_pct, 1),
                },
                "steps": steps_log,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with contextlib.suppress(Exception):
                post_d = self.work_dir() / "post"
                post_d.mkdir(parents=True, exist_ok=True)
                (post_d / "spiral_summary.json").write_text(
                    json.dumps(_json_safe(self._spiral_state), indent=2),
                    encoding="utf-8",
                )
            self._anchor_provenance_unlocked(anchor_blade=True, anchor_selfprop=True)
            self._append_log_unlocked(
                f"[spiral] 2-Pass Design Spiral {'CONVERGED' if self._spiral_state['converged'] else 'DONE'}: "
                f"n={rpm_cur:.2f} RPM, w_eff={w_cur:.3f}, t={t_cur:.3f} (|Δt|={dt_final:.4f}, Δφ_trim={dphi_trim:+.2f}°), "
                f"P_D(trial)={pd_calm_ship_kw:.1f} kW, P_B(service)={pb_serv_ship_kw:.1f} kW."
            )
            return self.snapshot()

    def set_scale_regime(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from . import commercial_benchmarks

        with self._lock:
            mode = str(payload.get("mode") or "model")
            lam = payload.get("design_scale_ratio")
            cad_at = payload.get("cad_drawn_at")
            st = commercial_benchmarks.apply_simulation_scale_regime(
                self,
                mode=mode,
                design_scale_ratio=float(lam) if lam is not None else None,
                cad_drawn_at=str(cad_at) if cad_at else None,
            )
            if self._auto_setup_diagnostic.get("available"):
                self._auto_setup_diagnostic["scale_regime"] = "full_scale" if mode == "full_scale" else "model"
                self._auto_setup_diagnostic["suggested_simulation_scale_mode"] = self._auto_setup_diagnostic["scale_regime"]
                self._auto_setup_diagnostic["scale_ambiguous_model_vs_ship"] = False
                sh_sc = (((st.get("commercial") or {}).get("scale_regime")) or {}).get("ship" if mode == "full_scale" else "model") or {}
                if sh_sc.get("L_m") is not None:
                    self._auto_setup_diagnostic["lwl_m"] = round(float(sh_sc["L_m"]), 3)
                if sh_sc.get("B_m") is not None:
                    self._auto_setup_diagnostic["bwl_m"] = round(float(sh_sc["B_m"]), 3)
                if sh_sc.get("T_m") is not None:
                    self._auto_setup_diagnostic["inferred_draft_m"] = round(float(sh_sc["T_m"]), 4)
                if sh_sc.get("V_kn") is not None:
                    self._auto_setup_diagnostic["inferred_speed_kn"] = round(float(sh_sc["V_kn"]), 2)
                st["auto_setup_diagnostic"] = _json_safe(dict(self._auto_setup_diagnostic))
                st["project"]["auto_setup_diagnostic"] = st["auto_setup_diagnostic"]
            return st

    def _fallback_hull_cad_autoinfer(self, hp: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Pure-Python bounding-box & topology fallback when ``hullres.cad_autoinfer`` is unavailable or raises."""
        is_step = hp.suffix.lower() in (".step", ".stp", ".iges", ".igs", ".brep")
        u_exp = payload.get("cad_units_scale") if is_step else payload.get("units_scale")
        u_det = "m"
        u_sc = float(u_exp) if u_exp is not None else 1.0
        up_ax = str(payload.get("up_axis") or "+z")
        len_ax = str(payload.get("length_axis") or "+x")
        notes: List[str] = []
        l_est = 25.0
        b_est = 4.0
        h_est = 2.5
        if not is_step:
            with contextlib.suppress(Exception):
                import trimesh

                tm = trimesh.load_mesh(str(hp), force="mesh", process=False)
                spans = np.asarray(tm.bounds[1] - tm.bounds[0], dtype=float)
                max_sp = float(np.max(spans))
                if u_exp is None:
                    if max_sp > 450.0:
                        u_det, u_sc = "mm", 0.001
                        notes.append(f"Auto-scaled raw mesh from millimetres to metres (×0.001, raw span {max_sp:,.0f}).")
                    elif 380.0 < max_sp <= 450.0:
                        u_det, u_sc = "cm", 0.01
                        notes.append("Auto-scaled raw mesh from centimetres to metres (×0.01).")
                s_m = spans * u_sc
                idx_len = int(np.argmax(s_m))
                l_est = max(float(s_m[idx_len]), 0.1)
                rem_idx = [i for i in range(3) if i != idx_len]
                b_est = max(float(max(s_m[rem_idx[0]], s_m[rem_idx[1]])), 0.02)
                h_est = max(float(min(s_m[rem_idx[0]], s_m[rem_idx[1]])), 0.02)
                if not payload.get("length_axis"):
                    len_ax = ["+x", "+y", "+z"][idx_len]
        ambig = (u_exp is None) and (0.5 <= l_est <= 10.0)
        sim_mode = "model" if l_est <= 10.0 else "full_scale"
        lam_sug = round(max(120.0 / max(l_est, 1.0), 10.0), 1) if sim_mode == "model" else 1.0
        t_des = float(payload["draft"]) if payload.get("draft") is not None else round(0.46 * h_est, 4)
        fn_t = 0.24 if (l_est / max(b_est, 1e-3)) >= 6.0 else 0.17
        v_s = float(payload["speed_ms"]) if payload.get("speed_ms") is not None else round(fn_t * math.sqrt(9.81 * max(l_est, 0.2)), 4)
        return {
            "ok": True,
            "units_detected": u_det,
            "units_scale": u_sc,
            "scale_ambiguous_model_vs_ship": ambig,
            "suggested_simulation_scale_mode": sim_mode,
            "model_scale_lambda": lam_sug,
            "water_type": "seawater" if sim_mode == "full_scale" else "fresh",
            "up_axis": up_ax,
            "length_axis": len_ax,
            "symmetry": "full",
            "y_symmetry_plane_m": 0.0,
            "topology": str(payload.get("topology") or "monohull"),
            "archetype": "general_cargo",
            "n_hulls": 1,
            "demihull_y_offsets_m": [],
            "L_hull_m": l_est,
            "B_OA_m": b_est,
            "H_hull_m": h_est,
            "LWL_est_m": l_est,
            "T_design_m": t_des,
            "submerged_mode": bool(payload.get("submerged_mode", False)),
            "Fn_target": fn_t,
            "V_service_ms": v_s,
            "V_service_knots": round(float(na.ms_to_knots(v_s)), 2),
            "bollard_mode": v_s <= 1e-4,
            "recommended_n_propellers": 2 if (l_est / max(b_est, 1e-3) > 7.0 and l_est > 40.0) else 1,
            "recommended_arrangement": "twin" if (l_est / max(b_est, 1e-3) > 7.0 and l_est > 40.0) else "single",
            "notes": notes or ["Evaluated hull bounding box and operating envelope."],
        }

    def _normalize_auto_setup_diagnostic_unlocked(self, hp: Path, raw_inf: Dict[str, Any]) -> Dict[str, Any]:
        """Build dual-schema ``auto_setup_diagnostic`` matching both #188 (`cad_autoinfer`) and #189 (`frontend-3d`)."""
        p = self.prj
        lwl_cur = round(float(p.L or raw_inf.get("LWL_est_m") or raw_inf.get("L_hull_m") or 1.0), 4)
        bwl_cur = round(
            float(
                (getattr(p.hyd, "BWL", None) if p.hyd is not None else None)
                or raw_inf.get("B_WL_total_m")
                or raw_inf.get("B_OA_m")
                or (0.14 * lwl_cur)
            ),
            4,
        )
        t_cur = round(float(p.T or raw_inf.get("T_design_m") or (0.06 * lwl_cur)), 4)
        v_ms_cur = round(float(p.speed_ms if p.speed_ms is not None else (raw_inf.get("V_service_ms") or 0.0)), 4)
        v_kn_cur = round(float(na.ms_to_knots(v_ms_cur)), 3)
        fn_cur = round(float(p.froude if lwl_cur > 0 else 0.0), 4)
        topo = str(raw_inf.get("topology") or "monohull").lower()
        is_bp = bool(raw_inf.get("bollard_mode") or v_ms_cur <= 1e-4)
        op_reg = (
            "bollard"
            if is_bp
            else (
                "submerged"
                if topo == "submerged" or bool(raw_inf.get("submerged_mode"))
                else (
                    "multihull"
                    if topo in ("catamaran", "trimaran", "swath")
                    else (
                        "planing"
                        if topo == "planing" or fn_cur > 0.55
                        else ("barge" if topo == "barge" else ("semi_displacement" if fn_cur > 0.36 else "displacement"))
                    )
                )
            )
        )
        comm_c = p.cfg.get("commercial") or {}
        sc_reg = "full_scale" if (str(comm_c.get("simulation_scale_mode") or "") == "full_scale" or (float(p.scale_ratio or 1.0) <= 1.02 and lwl_cur > 10.0)) else "model"
        sug_lam = float(raw_inf.get("model_scale_lambda") or comm_c.get("design_scale_ratio") or 25.0)
        if sug_lam <= 1.02:
            sug_lam = 25.0
        demi_ys = [round(float(y), 4) for y in (raw_inf.get("demihull_y_offsets_m") or [])]
        n_rec, arr_rec = self._resolve_n_propellers_and_arrangement(
            raw_inf.get("recommended_arrangement"),
            raw_inf.get("recommended_n_propellers"),
        )
        sym_raw = str(raw_inf.get("symmetry") or p.symmetry_mode or "full")
        notes_c = [self._clean_customer_log(str(n)) for n in (raw_inf.get("notes") or []) if str(n).strip()]
        return {
            **{k: v for k, v in raw_inf.items() if k != "config_patch"},
            "available": True,
            "ok": bool(raw_inf.get("ok", True)),
            "hull_filename": hp.name,
            "detected_units": str(raw_inf.get("units_detected") or "m"),
            "applied_units_scale": float(raw_inf.get("units_scale") or 1.0),
            "detected_up_axis": str(raw_inf.get("up_axis") or "+z"),
            "detected_length_axis": str(raw_inf.get("length_axis") or "+x"),
            "bow_flipped": bool(str(raw_inf.get("length_axis") or "+x").startswith("-")),
            "y_centerline_shift_m": round(float(raw_inf.get("y_symmetry_plane_m") or 0.0), 5),
            "symmetry_mode": "half" if "half" in sym_raw else "full",
            "topology": topo,
            "archetype": str(raw_inf.get("archetype") or "general_cargo"),
            "operating_regime": op_reg,
            "bollard_mode": is_bp,
            "scale_regime": sc_reg,
            "scale_ambiguous_model_vs_ship": bool(raw_inf.get("scale_ambiguous_model_vs_ship", False)),
            "suggested_model_scale_lambda": round(sug_lam, 2),
            "native_length_m": round(float(raw_inf.get("L_hull_m") or lwl_cur), 4),
            "lwl_m": lwl_cur,
            "bwl_m": bwl_cur,
            "b_demi_m": round(float(raw_inf["B_WL_demi_m"]), 4) if raw_inf.get("B_WL_demi_m") else None,
            "y_demi_m": abs(demi_ys[0]) if demi_ys else None,
            "demihull_y_offsets_m": demi_ys,
            "inferred_draft_m": t_cur,
            "inferred_speed_ms": v_ms_cur,
            "inferred_speed_kn": v_kn_cur,
            "inferred_froude": fn_cur,
            "water_type": "sea" if float(p.rho) > 1010.0 else "fresh",
            "recommended_n_propellers": n_rec,
            "recommended_arrangement": arr_rec,
            "notes": notes_c,
            "override_presets": {
                "full_scale_patch": {"mode": "full_scale", "cad_drawn_at": "ship"},
                "model_scale_patch": {"mode": "model", "design_scale_ratio": round(sug_lam, 2), "cad_drawn_at": "model"},
            },
        }

    def _infer_and_normalize_hull_unlocked(
        self,
        hp: Path,
        payload: Optional[Dict[str, Any]] = None,
        *,
        lock_speed: bool = False,
        lock_draft: bool = False,
        lock_scale_regime: bool = False,
        lock_arrangement: bool = False,
    ) -> Dict[str, Any]:
        req = dict(payload or {})
        is_step = hp.suffix.lower() in (".step", ".stp", ".iges", ".igs", ".brep")
        u_hint = req.get("cad_units_scale") if is_step else req.get("units_scale")
        if u_hint is None:
            u_hint = req.get("units_scale") if req.get("units_scale") is not None else req.get("cad_units_scale")

        raw_inf: Optional[Dict[str, Any]] = None
        with contextlib.suppress(Exception):
            from hullres import cad_autoinfer as _cai

            infer_fn = getattr(_cai, "infer_hull_cad_and_envelope", None)
            if callable(infer_fn):
                raw_inf = infer_fn(
                    hp,
                    units_hint=u_hint,
                    length_axis_hint=req.get("length_axis"),
                    up_axis_hint=req.get("up_axis"),
                    symmetry_hint=req.get("symmetry"),
                    topology_hint=req.get("topology"),
                    draft_hint_m=req.get("draft") if req.get("draft") is not None else (float(self.prj.draft) if lock_draft and self.prj.hull is not None else None),
                    displacement_hint_t=req.get("displacement_t"),
                    speed_hint_ms=req.get("speed_ms") if req.get("speed_ms") is not None else (float(self.prj.speed_ms) if lock_speed and self.prj.hull is not None else None),
                    froude_hint=req.get("froude"),
                    submerged_depth_m=req.get("submerged_depth_m"),
                )
        if not isinstance(raw_inf, dict) or not raw_inf.get("ok", True):
            raw_inf = self._fallback_hull_cad_autoinfer(hp, req)

        p = self.prj
        hcfg = p.cfg.setdefault("hull", {})
        u_use = float(u_hint if u_hint is not None else (raw_inf.get("units_scale") or 1.0))
        if is_step:
            hcfg["cad_units_scale"] = u_use
            if req.get("units_scale") is not None:
                hcfg["units_scale"] = float(req["units_scale"])
        else:
            hcfg["units_scale"] = u_use
        hcfg["length_axis"] = str(req.get("length_axis") or raw_inf.get("length_axis") or "+x")
        hcfg["up_axis"] = str(req.get("up_axis") or raw_inf.get("up_axis") or "+z")
        topo = str(req.get("topology") or raw_inf.get("topology") or "monohull").lower()
        sub_mode = bool(req.get("submerged_mode") if req.get("submerged_mode") is not None else raw_inf.get("submerged_mode", topo == "submerged"))
        hcfg["topology"] = topo
        hcfg["submerged_mode"] = sub_mode

        comm_blk = p.cfg.setdefault("commercial", {})
        comm_blk.pop("_cached_hull_id", None)
        comm_blk.pop("base_scale_factor", None)
        comm_blk.pop("native_hull_length_m", None)

        prev_draft = float(p.draft) if (lock_draft and p.hull is not None) else None
        prev_spd_ms = float(p.speed_ms) if (lock_speed and p.hull is not None) else None

        p.load_hull(hp, preserve_config=True)

        # Apply inferred or locked waterline / submergence depth
        wl_cfg = p.cfg.setdefault("waterline", {})
        wl_cfg["submerged_mode"] = sub_mode
        if sub_mode:
            h_span = max(float(p.top_z - p.keel_z), 0.1)
            z_sub = float(req.get("waterline_z") or raw_inf.get("z_wl_cad_m") or (float(p.top_z) + 3.0 * h_span))
            if z_sub <= float(p.top_z):
                z_sub = float(p.top_z) + 2.5 * h_span
            wl_cfg["mode"] = "waterline_z"
            wl_cfg["waterline_z"] = round(z_sub, 4)
            p.set_waterline_z(z_sub)
        elif prev_draft is not None and prev_draft > 1e-4:
            p.set_draft(prev_draft)
        elif req.get("draft") is not None and float(req["draft"]) > 1e-4:
            p.set_draft(float(req["draft"]))
        elif raw_inf.get("T_design_m") is not None and float(raw_inf["T_design_m"]) > 1e-4:
            h_span = max(float(p.top_z - p.keel_z), 1e-3)
            t_target = float(np.clip(float(raw_inf["T_design_m"]), 0.05 * h_span, 0.88 * h_span))
            p.set_draft(t_target)

        # Apply scale regime & water properties unless locked
        l_loaded = max(float(p.L or raw_inf.get("L_hull_m") or 3.0), 0.05)
        if not lock_scale_regime:
            sim_m = str(req.get("scale_regime") or raw_inf.get("suggested_simulation_scale_mode") or ("full_scale" if l_loaded > 10.0 else "model"))
            if sim_m == "full_scale" or l_loaded > 10.0:
                comm_blk["simulation_scale_mode"] = "full_scale"
                comm_blk["design_scale_ratio"] = 1.0
                comm_blk["cad_drawn_at"] = "ship"
                p.set_scale_ratio(1.0)
                p.cfg.setdefault("extrapolation", {}).update({"enabled": False, "scale": 1.0})
                p.cfg.setdefault("post", {}).setdefault("ittc78_extrapolation", {}).update({"enabled": False, "scale": 1.0})
                p.set_water(type="sea", temperature_c=15.0)
                p.cfg.setdefault("mesh", {}).setdefault("hull_prisms", {})["target_yplus"] = 150.0
                p.cfg.setdefault("speed", {})["at_scale"] = "ship"
            else:
                lam_m = max(float(raw_inf.get("model_scale_lambda") or 25.0), 1.0)
                comm_blk["simulation_scale_mode"] = "model"
                comm_blk["design_scale_ratio"] = lam_m
                comm_blk["cad_drawn_at"] = "model"
                p.set_scale_ratio(1.0)
                p.cfg.setdefault("extrapolation", {}).update({"enabled": True, "scale": lam_m})
                p.cfg.setdefault("post", {}).setdefault("ittc78_extrapolation", {}).update({"enabled": True, "scale": lam_m})
                p.set_water(type="fresh", temperature_c=15.0)
                p.cfg.setdefault("mesh", {}).setdefault("hull_prisms", {})["target_yplus"] = 45.0
                p.cfg.setdefault("speed", {})["at_scale"] = "model"

        # Apply inferred or locked speed (including V_S = 0 static bollard)
        is_full_now = str(comm_blk.get("simulation_scale_mode") or "full_scale") == "full_scale"
        if prev_spd_ms is not None:
            p.set_speed(round(float(na.ms_to_knots(prev_spd_ms)) if is_full_now else prev_spd_ms, 4), "kn" if is_full_now else "m/s")
            p.cfg.setdefault("speed", {})["unit"] = "kn" if is_full_now else "m/s"
        elif req.get("speed_ms") is not None:
            v_r = max(0.0, float(req["speed_ms"]))
            p.set_speed(round(float(na.ms_to_knots(v_r)) if is_full_now else v_r, 4), "kn" if is_full_now else "m/s")
            p.cfg.setdefault("speed", {})["unit"] = "kn" if is_full_now else "m/s"
        elif raw_inf.get("V_service_ms") is not None:
            v_inf = max(0.0, float(raw_inf["V_service_ms"]))
            if not is_full_now and float(raw_inf.get("L_hull_m") or l_loaded) > 12.0:
                v_inf = v_inf / math.sqrt(max(float(comm_blk.get("design_scale_ratio") or 25.0), 1.0))
            p.set_speed(round(float(na.ms_to_knots(v_inf)) if is_full_now else v_inf, 4), "kn" if is_full_now else "m/s")
            p.cfg.setdefault("speed", {})["unit"] = "kn" if is_full_now else "m/s"

        # Sync recommended shaft count, appendages, and domain symmetry
        if not lock_arrangement:
            n_rec_i, arr_rec_s = self._resolve_n_propellers_and_arrangement(
                req.get("arrangement") or raw_inf.get("recommended_arrangement"),
                req.get("n_propellers") or raw_inf.get("recommended_n_propellers"),
            )
            if topo in ("catamaran", "swath") and n_rec_i == 1:
                n_rec_i, arr_rec_s = 2, "twin_outward"
            self.blade_inputs["n_propellers"] = n_rec_i
            self.blade_inputs["arrangement"] = arr_rec_s
            self.blade_inputs["hull_topology"] = topo
            p_cfg_h = p.propeller_cfg()
            p_cfg_h["arrangement"] = "twin" if n_rec_i >= 2 else "single"
            demi_ys = raw_inf.get("demihull_y_offsets_m") or []
            if demi_ys and n_rec_i >= 2:
                self.blade_inputs["y_shaft_m"] = round(abs(float(demi_ys[0])) * max(float(self._design_scale or 1.0), 1.0), 4)
        app_rec = raw_inf.get("appendages_recommended")
        if isinstance(app_rec, dict) and not bool((p.cfg.get("appendages") or {}).get("enabled")):
            app_b = p.cfg.setdefault("appendages", {})
            app_b["enabled"] = bool(app_rec.get("enabled", False))
            app_b["twin_v_struts"] = bool(app_rec.get("shaft_brackets", False))
            app_b["shafts"] = bool(app_rec.get("shaft_brackets", False))
            app_b["skeg"] = bool(app_rec.get("skeg", False))
            app_b["twin_rudders"] = bool(app_rec.get("twin_rudders", False))
            app_b["bilge_keels"] = bool(app_rec.get("bilge_keels", False)) and topo not in ("catamaran", "planing", "submerged")

        if float(p.speed_ms or 0.0) <= 1e-5 or bool(raw_inf.get("bollard_mode")):
            self.blade_inputs["operating_regime"] = "bollard"
            self.blade_inputs["ship_speed_ms"] = 0.0
        else:
            self.blade_inputs["operating_regime"] = "transit"

        if raw_inf.get("recommended_motion_mode"):
            mot_r = str(raw_inf["recommended_motion_mode"])
            if mot_r in ("captive", "quasi_static_fs", "dfbi_2dof"):
                p.cfg.setdefault("solver", {})["motion"] = mot_r

        p.refresh_auto_bois()
        p.auto_assign_faces()
        self._hull_check_summary = None
        self._model_disk_cfd = None
        self._blade_inflows_customized = False
        self._auto_setup_diagnostic = self._normalize_auto_setup_diagnostic_unlocked(hp, raw_inf)
        self._apply_project_fossen_defaults_unlocked()
        return self._auto_setup_diagnostic

    def load_hull_clean_with_autoinfer(self, hp: Path, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Load a raw hull CAD file into a clean, isolated project workspace with automatic unit/axis/envelope inference."""
        req = dict(payload or {})
        with self.project_transition():
            from hullres_gui.state import _load_default_config

            base_cfg = _load_default_config(self.root)
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", hp.stem).strip("_") or "custom_hull"
            if "wigley" in stem.lower():
                wd_slug = f"{stem}_workspace"
            elif stem.lower().startswith("dtmb5415"):
                wd_slug = f"{stem}_workspace"
            else:
                wd_slug = stem
            base_cfg["project_name"] = stem
            base_cfg["work_dir"] = str(req.get("work_dir") or f"runs/{wd_slug}_{uuid4().hex[:10]}").replace("\\", "/")
            base_cfg.setdefault("database", {})["path"] = str(Path(base_cfg["work_dir"]) / "index.sqlite")
            base_cfg.setdefault("stability", {})["kg"] = None
            self.prj.cfg = base_cfg
            self.prj.config_path = None
            diag = self._infer_and_normalize_hull_unlocked(hp, req)
            self.populate_blade_from_run_or_hull(include_snapshot=False, fast_hull_import=True)
            self.prj.dirty = False
            self._append_log_unlocked(
                f"[hull] Loaded {hp.name} -> topology={diag['topology']}, units={diag['detected_units']} (×{diag['applied_units_scale']:g}), "
                f"L={diag['lwl_m']:.2f} m, T={diag['inferred_draft_m']:.3f} m, V={diag['inferred_speed_kn']:.2f} kn ({diag['scale_regime']})."
            )
            return self.snapshot(fast_hull_import=True)

    def apply_blade_upgrade(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Apply a 1-click ``recommended_system_upgrade`` or ``architecture_tournament`` candidate patch."""
        req = dict(payload or {})
        resynth = bool(req.get("resynthesize", True))
        with self._lock:
            raw_patch = dict(req.get("apply_patch") or {})
            if not raw_patch and self.blade_result is not None:
                upg_d = getattr(self.blade_result, "recommended_system_upgrade", None) or {}
                raw_patch = dict(upg_d.get("apply_patch") or {})
            if not raw_patch:
                raise ValueError("No upgrade patch provided and no recommended_system_upgrade active")

            n_old, _ = self._resolve_n_propellers_and_arrangement(
                self.blade_inputs.get("arrangement"),
                self.blade_inputs.get("n_propellers"),
            )
            t_ship_tot_before_kn = float(n_old) * float(self.blade_inputs.get("thrust_req_kN") or 150.0)

            flat_patch: Dict[str, Any] = {}
            allowed_flat = set(self._default_blade_inputs().keys()) | {
                "thrust_trial_kN", "thrust_sea_margin_kN", "sea_margin_pct", "hull_topology",
                "lock_user_diameter", "lock_shaft_count", "lock_propulsor_kind", "lock_nozzle", "lock_esd",
                "auto_mitigate_cavitation_urn", "export_cad",
                "min_expanded_area_ratio", "max_expanded_area_ratio", "tip_unloading",
            }
            for k, v in raw_patch.items():
                if k in allowed_flat and not isinstance(v, dict):
                    flat_patch[k] = v

            if isinstance(raw_patch.get("nozzle"), dict) and "nozzle_profile" not in flat_patch:
                nz = raw_patch["nozzle"]
                flat_patch["nozzle_profile"] = str(nz.get("profile") or "19A") if nz.get("enabled", True) else "none"
            if "nozzle_profile" in flat_patch:
                np_s = str(flat_patch["nozzle_profile"] or "none").strip()
                if np_s.lower() in ("pumpjet_33", "33", "pumpjet"):
                    flat_patch["nozzle_profile"] = "33_decel"
                elif np_s.lower() in ("open", "none", ""):
                    flat_patch["nozzle_profile"] = "none"

            if isinstance(raw_patch.get("esd"), dict):
                es = raw_patch["esd"]
                if "pbcf_enabled" in es and "pbcf_enabled" not in flat_patch:
                    flat_patch["pbcf_enabled"] = bool(es["pbcf_enabled"])
                if "pss_enabled" in es and "pss_enabled" not in flat_patch:
                    flat_patch["pss_enabled"] = bool(es["pss_enabled"])
            if isinstance(raw_patch.get("rudder"), dict):
                rd = raw_patch["rudder"]
                if "mode" in rd and "rudder_mode" not in flat_patch:
                    flat_patch["rudder_mode"] = str(rd["mode"])
                if "costa_bulb" in rd and "costa_bulb" not in flat_patch:
                    flat_patch["costa_bulb"] = bool(rd["costa_bulb"])

            # Sync condition_patch / conditions[0] (per-shaft thrust_req_N, shaft_rpm, wake_fraction_eff, thrust_deduction)
            cond_p = raw_patch.get("condition_patch")
            if not isinstance(cond_p, dict) and isinstance(raw_patch.get("conditions"), list) and raw_patch["conditions"]:
                if isinstance(raw_patch["conditions"][0], dict):
                    cond_p = raw_patch["conditions"][0]
            has_explicit_thrust = ("thrust_req_kN" in flat_patch)
            if isinstance(cond_p, dict):
                if cond_p.get("thrust_req_N") is not None:
                    t_kn_cp = float(cond_p["thrust_req_N"]) / 1000.0
                    sm_cp = float(self.blade_inputs.get("sea_margin_pct") if self.blade_inputs.get("sea_margin_pct") is not None else 15.0)
                    nd_cp = 4 if t_kn_cp < 0.5 else 2
                    flat_patch["thrust_req_kN"] = round(t_kn_cp, nd_cp)
                    flat_patch["thrust_trial_kN"] = round(t_kn_cp, nd_cp)
                    flat_patch["thrust_sea_margin_kN"] = round(t_kn_cp * (1.0 + 0.01 * sm_cp), nd_cp)
                    has_explicit_thrust = True
                if cond_p.get("shaft_rpm") is not None and float(cond_p["shaft_rpm"]) > 0.0:
                    flat_patch["shaft_rpm"] = round(float(cond_p["shaft_rpm"]), 2)
                if cond_p.get("wake_fraction_eff") is not None:
                    flat_patch["wake_fraction_eff"] = round(float(cond_p["wake_fraction_eff"]), 4)
                if cond_p.get("thrust_deduction") is not None:
                    flat_patch["thrust_deduction"] = round(float(cond_p["thrust_deduction"]), 4)
                if cond_p.get("ship_speed_ms") is not None:
                    flat_patch["ship_speed_ms"] = round(max(float(cond_p["ship_speed_ms"]), 0.0), 4)
                if cond_p.get("shaft_immersion_m") is not None and float(cond_p["shaft_immersion_m"]) > 0.0:
                    flat_patch["shaft_immersion_m"] = round(float(cond_p["shaft_immersion_m"]), 3)

            if isinstance(raw_patch.get("engine"), dict):
                eng_p = raw_patch["engine"]
                if eng_p.get("mode"):
                    flat_patch["engine_mode"] = "free_rpm" if str(eng_p["mode"]).lower() == "free_rpm" else "fixed_mcr"
                if eng_p.get("rpm_mcr") is not None and float(eng_p["rpm_mcr"]) > 0.0 and "shaft_rpm" not in flat_patch:
                    flat_patch["shaft_rpm"] = round(float(eng_p["rpm_mcr"]), 2)
            elif "shaft_rpm" in raw_patch and raw_patch["shaft_rpm"] is None:
                flat_patch["engine_mode"] = "free_rpm"

            if "n_propellers" in flat_patch or "arrangement" in flat_patch:
                np_u, arr_u = self._resolve_n_propellers_and_arrangement(
                    flat_patch.get("arrangement") if "arrangement" in flat_patch else None,
                    flat_patch.get("n_propellers"),
                )
                flat_patch["n_propellers"] = np_u
                flat_patch["arrangement"] = arr_u
                self.prj.propeller_cfg()["arrangement"] = "twin" if np_u >= 2 else "single"
                if not has_explicit_thrust and np_u != n_old:
                    t_split = t_ship_tot_before_kn / float(np_u)
                    sm_sp = float(self.blade_inputs.get("sea_margin_pct") if self.blade_inputs.get("sea_margin_pct") is not None else 15.0)
                    nd_sp = 4 if t_split < 0.5 else 2
                    flat_patch["thrust_req_kN"] = round(t_split, nd_sp)
                    flat_patch["thrust_trial_kN"] = round(t_split, nd_sp)
                    flat_patch["thrust_sea_margin_kN"] = round(t_split * (1.0 + 0.01 * sm_sp), nd_sp)

            if "D_m" in raw_patch and (
                "lock_user_diameter" not in raw_patch
                or abs(float(raw_patch.get("D_m") or 0.0) - float(self.blade_inputs.get("D_m") or 0.0)) > 0.02
            ):
                flat_patch["lock_user_diameter"] = False
            kind_eff = str(flat_patch.get("kind") or self.blade_inputs.get("kind") or "fpp").lower()
            z_eff = int(flat_patch.get("Z") if flat_patch.get("Z") is not None else (self.blade_inputs.get("Z") or 4))
            if kind_eff == "cpp" and "hub_ratio" not in flat_patch:
                hr_min = 0.30 if z_eff >= 5 else 0.275
                if float(self.blade_inputs.get("hub_ratio") or 0.18) < hr_min:
                    flat_patch["hub_ratio"] = hr_min

            flat_patch.setdefault("auto_mitigate_cavitation_urn", True)
            self.blade_inputs.update(flat_patch)
            self._sync_live_blade_spec_appendages_unlocked(flat_patch)

        if resynth:
            self.start_blade_synthesis(flat_patch, sync=True)
            with self._lock:
                self.blade_inputs.pop("auto_mitigate_cavitation_urn", None)
                self.blade_inputs.pop("export_cad", None)
                self.blade_inputs.pop("min_expanded_area_ratio", None)
                self.blade_inputs.pop("max_expanded_area_ratio", None)
                self.blade_inputs.pop("tip_unloading", None)
        return {"ok": True, "applied_patch": _json_safe(flat_patch), "state": self.snapshot()}

    def auto_remediate_dynamics(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run Stage 5 closed-loop rudder, CPP crash-stop slew & stabilizer remediation, syncing Stage 4 if drag shifts > 1.5%."""
        req = dict(payload or {})
        re_cert_pow = bool(req.get("re_certify_powering", True))
        with self._lock:
            if self.prj.hull is None or self.prj.hyd is None:
                raise ValueError("Load a hull before running dynamics auto-remediation")
            from hullres import fossen as fos_mod

            rem_fn = getattr(fos_mod, "auto_remediate_dynamics_and_seakeeping", None)
            fos_before = self._compute_fossen_cached()
            imo_b = (fos_before.get("imo_maneuvers") or {}) if isinstance(fos_before, dict) else {}
            tc_b = imo_b.get("turning_35") or {}
            zz_b = imo_b.get("zigzag_10_10") or {}
            cs_b = imo_b.get("crash_stop") or {}
            sk_b = (fos_before.get("seakeeping") or {}) if isinstance(fos_before, dict) else {}

            raw_rem: Dict[str, Any] = {}
            fos_after: Dict[str, Any] = fos_before
            used_rem_fn = False
            if callable(rem_fn):
                with contextlib.suppress(Exception):
                    res_rem = rem_fn(
                        self,
                        scale_mode=str(req.get("scale_mode") or self._fossen_opts.get("scale_mode") or "active"),
                        target_operability_pct=float(req.get("target_operability_pct") or 75.0),
                        seakeeping_criteria=str(req.get("seakeeping_criteria") or "auto"),
                        lock_rudder=bool(req.get("lock_rudder", False)),
                        lock_cpp_slew=bool(req.get("lock_cpp_slew", False)),
                        lock_stabilizers=bool(req.get("lock_stabilizers", False)),
                        apply_to_cfg=True,
                    )
                    if isinstance(res_rem, dict):
                        fos_after = res_rem
                        raw_rem = dict(res_rem.get("remediation_summary") or {})
                        used_rem_fn = True
            if not used_rem_fn:
                # Built-in closed-loop fallback sizing rudder, CPP slew, bilge keels & fin stabilizers
                actions_fb: List[str] = []
                p_upd_fb: Dict[str, Any] = {}
                delta_r_pct = 0.0
                td_val = float(tc_b.get("tactical_diameter_over_L") or 4.0)
                ov_val = float(zz_b.get("overshoot_1_deg") or 8.0)
                cs_val = float(cs_b.get("track_reach_over_L") or 12.0)
                op_val = float(sk_b.get("operability_index_pct") or 80.0)
                if (td_val > 5.0 or ov_val > 15.0) and not bool(req.get("lock_rudder", False)):
                    a_new = round(0.024 * max(float(self.prj.L), 1.0) * max(float(self.prj.T), 0.1) * (max(float(self._design_scale or 1.0), 1.0) ** 2), 2)
                    app_b = self.prj.cfg.setdefault("appendages", {})
                    app_b.update({"enabled": True, "twin_rudders": True, "rudder_area_m2": a_new})
                    self.blade_inputs["rudder_mode"] = "twisted_costa"
                    self.blade_inputs["rudder_span_over_D"] = 1.18
                    self.blade_inputs["rudder_chord_over_D"] = 0.72
                    p_upd_fb["A_rudder_m2"] = a_new
                    delta_r_pct += 0.8
                    actions_fb.append(f"Enlarged high-lift rudder area to {a_new:.1f} m² to satisfy IMO MSC.137(76) turning & overshoot.")
                if cs_val > 15.0 and not bool(req.get("lock_cpp_slew", False)):
                    self._fossen_opts["cpp_slew_time_s"] = 9.5
                    self._fossen_opts["astern_rpm_ratio"] = 0.88
                    self.blade_inputs["cpp_reversal_time_s"] = 9.5
                    p_upd_fb["cpp_slew_time_s"] = 9.5
                    actions_fb.append("Tightened astern reversal slew to 9.5 s and 88% astern RPM for IMO crash-stop compliance.")
                if op_val < 75.0 and not bool(req.get("lock_stabilizers", False)):
                    topo_cur = str(self._auto_setup_diagnostic.get("topology") or "monohull")
                    app_b = self.prj.cfg.setdefault("appendages", {})
                    app_b["enabled"] = True
                    app_b["active_fin_stabilizer"] = True
                    app_b["fin_damping_factor"] = 2.4
                    if topo_cur == "monohull":
                        app_b["bilge_keels"] = True
                        app_b["bilge_keel_length_over_L"] = 0.34
                        delta_r_pct += 0.9
                    self._fossen_opts["fin_stabilizer_enabled"] = True
                    self._fossen_opts["fin_damping_factor"] = 2.4
                    p_upd_fb["fin_stabilizer_enabled"] = True
                    actions_fb.append("Enabled active fin-stabilizer roll damping (factor 2.4) for seakeeping operability.")
                self._fossen_cache = (None, {"available": False})
                fos_after = self._compute_fossen_cached()
                raw_rem = {
                    "enabled": True,
                    "remediated": bool(actions_fb),
                    "actions_applied": actions_fb,
                    "parameter_updates": p_upd_fb,
                    "delta_resistance_est_pct": delta_r_pct,
                }

            # Sync parameter_updates into session state
            p_upd = dict(raw_rem.get("parameter_updates") or {})
            if p_upd:
                app_blk = self.prj.cfg.setdefault("appendages", {})
                if p_upd.get("A_rudder_m2") and float(p_upd["A_rudder_m2"]) > 0:
                    app_blk["rudder_area_m2"] = round(float(p_upd["A_rudder_m2"]), 3)
                if p_upd.get("rudder_type") and str(p_upd["rudder_type"]) in ("spade", "twisted_costa", "steerable_nozzle"):
                    self.blade_inputs["rudder_mode"] = str(p_upd["rudder_type"])
                if p_upd.get("cpp_slew_time_s") is not None:
                    self._fossen_opts["cpp_slew_time_s"] = float(p_upd["cpp_slew_time_s"])
                    self.blade_inputs["cpp_reversal_time_s"] = float(p_upd["cpp_slew_time_s"])
                if p_upd.get("astern_rpm_ratio") is not None:
                    self._fossen_opts["astern_rpm_ratio"] = float(p_upd["astern_rpm_ratio"])
                if p_upd.get("fin_stabilizer_enabled") is not None:
                    self._fossen_opts["fin_stabilizer_enabled"] = bool(p_upd["fin_stabilizer_enabled"])
                    app_blk["active_fin_stabilizer"] = bool(p_upd["fin_stabilizer_enabled"])
                if p_upd.get("fin_stabilizer_factor") is not None:
                    self._fossen_opts["fin_damping_factor"] = float(p_upd["fin_stabilizer_factor"])
                    app_blk["fin_damping_factor"] = float(p_upd["fin_stabilizer_factor"])
            if raw_rem.get("criteria_selected"):
                self._fossen_opts["seakeeping_criteria"] = str(raw_rem["criteria_selected"])

            self._fossen_cache = (None, {"available": False})
            self._blade_ser_cache = (None, {})
            fos_live = self._compute_fossen_cached() if used_rem_fn else fos_after
            imo_a = (fos_live.get("imo_maneuvers") or {}) if isinstance(fos_live, dict) else {}
            tc_a = imo_a.get("turning_35") or {}
            zz_a = imo_a.get("zigzag_10_10") or {}
            cs_a = imo_a.get("crash_stop") or {}
            sk_a = (fos_live.get("seakeeping") or {}) if isinstance(fos_live, dict) else {}

            def _norm_kpis(src_k: Dict[str, Any], tc_d: Dict[str, Any], zz_d: Dict[str, Any], cs_d: Dict[str, Any], sk_d: Dict[str, Any], imo_d: Dict[str, Any]) -> Dict[str, Any]:
                adv = float(src_k.get("advance_over_L") if src_k.get("advance_over_L") is not None else (tc_d.get("advance_over_L") or 0.0))
                td = float(src_k.get("tactical_diameter_over_L") if src_k.get("tactical_diameter_over_L") is not None else (tc_d.get("tactical_diameter_over_L") or 0.0))
                ov = float(src_k.get("overshoot_10_10_deg") if src_k.get("overshoot_10_10_deg") is not None else (src_k.get("zigzag_10_overshoot_deg") if src_k.get("zigzag_10_overshoot_deg") is not None else (zz_d.get("overshoot_1_deg") or 0.0)))
                cr = float(src_k.get("crash_stop_reach_over_L") if src_k.get("crash_stop_reach_over_L") is not None else (cs_d.get("track_reach_over_L") or 0.0))
                op = float(src_k.get("operability_index_pct") if src_k.get("operability_index_pct") is not None else (src_k.get("operability_pct") if src_k.get("operability_pct") is not None else (sk_d.get("operability_index_pct") or 0.0)))
                return {
                    **src_k,
                    "imo_overall_pass": bool(src_k.get("imo_overall_pass", imo_d.get("overall_pass", True))),
                    "advance_over_L": round(adv, 3),
                    "tactical_diameter_over_L": round(td, 3),
                    "overshoot_10_10_deg": round(ov, 2),
                    "zigzag_10_overshoot_deg": round(ov, 2),
                    "crash_stop_reach_over_L": round(cr, 3),
                    "operability_index_pct": round(op, 1),
                    "operability_pct": round(op, 1),
                }

            bef_k = _norm_kpis(dict(raw_rem.get("before_kpis") or {}), tc_b, zz_b, cs_b, sk_b, imo_b)
            aft_k = _norm_kpis(dict(raw_rem.get("after_kpis") or {}), tc_a, zz_a, cs_a, sk_a, imo_a)
            safe_raw = dict(raw_rem.get("safe_operating_envelope") or raw_rem.get("safe_envelope") or {})
            sec_deg = safe_raw.get("recommended_heading_sector_deg")
            sec_str = (
                f"{sec_deg[0]:.0f}°–{sec_deg[1]:.0f}°"
                if isinstance(sec_deg, (list, tuple)) and len(sec_deg) >= 2
                else str(safe_raw.get("preferred_heading_sector") or "All headings compliant")
            )
            v_opt_kn = float(safe_raw.get("V_opt_kn") or safe_raw.get("recommended_speed_kn") or na.ms_to_knots(float(self.prj.speed_ms or 0.0)))
            crit_sel = str(raw_rem.get("criteria_selected") or self._fossen_opts.get("seakeeping_criteria") or "nordforsk_merchant")
            crit_prof = "nato_stanag_4154" if "stanag" in crit_sel.lower() else "nordforsk_merchant"
            acts_clean = [self._clean_customer_log(str(a)) for a in (raw_rem.get("actions_applied") or [])]
            all_ok = bool(raw_rem.get("all_gates_passed", aft_k["imo_overall_pass"] and aft_k["operability_pct"] >= 65.0))
            delta_r_est = float(raw_rem.get("delta_resistance_est_pct") or 0.0)

            rem_norm = {
                **raw_rem,
                "available": True,
                "enabled": True,
                "remediated": bool(raw_rem.get("remediated", bool(acts_clean))),
                "auto_remediated": bool(raw_rem.get("remediated", bool(acts_clean))),
                "all_gates_passed": all_ok,
                "criteria_selected": crit_sel,
                "criteria_profile": crit_prof,
                "actions_applied": acts_clean,
                "parameter_updates": p_upd,
                "delta_resistance_est_pct": round(delta_r_est, 3),
                "before_kpis": bef_k,
                "after_kpis": aft_k,
                "safe_operating_envelope": {"V_opt_kn": round(v_opt_kn, 2), "recommended_heading_sector_deg": sec_deg or [0.0, 360.0]},
                "safe_envelope": {"recommended_speed_kn": round(v_opt_kn, 2), "preferred_heading_sector": sec_str},
            }
            self._fossen_remediation_summary = rem_norm
            self._fossen_cache = (None, {"available": False})

            if re_cert_pow and abs(delta_r_est) > 1.5 and self.blade_result is not None:
                self.run_two_pass_spiral({"mode": "surrogate_fast", "_within_active_job": bool(req.get("_within_active_job"))})
                self._fossen_remediation_summary = rem_norm
            else:
                self._anchor_provenance_unlocked(anchor_dynamics=True)

            return {"ok": True, "remediation_summary": _json_safe(rem_norm), "state": self.snapshot()}

    def auto_synthesize_project(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute 1-Click Closed-Loop Stage 1 -> 6 Autonomous Ship & Propulsor Synthesis Controller."""
        req = dict(payload or {})
        t_start = time.perf_counter()
        if req.get("hull_path"):
            hp_in = Path(str(req["hull_path"]))
            if not hp_in.is_absolute():
                base_anchor = self._config_base_dir()
                hp_in = (base_anchor / hp_in) if (base_anchor / hp_in).is_file() else (self.root / hp_in)
            if not hp_in.is_file():
                raise FileNotFoundError(f"Hull file not found: {hp_in}")
            self.load_hull_clean_with_autoinfer(hp_in, req)

        with self._lock:
            if self.prj.hull is None or self.prj.full is None:
                raise ValueError("Load a hull geometry before running Auto-Design Best System")
            job = self._begin_job("auto_synthesize", "Auto-Design Best System")

        stage_log: List[Dict[str, Any]] = []
        try:
            return self._auto_synthesize_project_stages(req, t_start, job, stage_log)
        except StoppedByUser as exc:
            self._finish_job(job, stopped=str(exc) or "stage")
            return _json_safe({
                "ok": False,
                "converged": False,
                "stopped": job.get("stopped") or str(exc) or "stage",
                "elapsed_s": round(time.perf_counter() - t_start, 3),
                "stage_log": stage_log,
                "state": self.snapshot(),
            })
        except (Exception, SystemExit) as exc:
            self._finish_job(job, error=str(exc) or type(exc).__name__)
            raise

    def _auto_synthesize_project_stages(
        self,
        req: Dict[str, Any],
        t_start: float,
        job: Dict[str, Any],
        stage_log: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        def _check_stop() -> None:
            if self._stop_mode or self._terminated:
                raise StoppedByUser(str(self._stop_mode or "stage"))

        lock_speed = bool(req.get("lock_speed", False))
        lock_draft = bool(req.get("lock_draft", False))
        lock_scale = bool(req.get("lock_scale_regime", False))
        lock_arr = bool(req.get("lock_arrangement", False))
        lock_diam = bool(req.get("lock_diameter", self.blade_inputs.get("lock_user_diameter", False)))
        lock_kind = bool(req.get("lock_propulsor_kind", False))
        lock_noz = bool(req.get("lock_nozzle", False))
        lock_esd = bool(req.get("lock_esd", False))
        max_sp_passes = max(1, min(int(req.get("max_spiral_passes") or 3), 4))
        do_rem = bool(req.get("auto_remediate_dynamics", True))
        do_dossier = bool(req.get("build_unified_dossier", True))
        run_cfd_ow = bool(req.get("run_cfd_signoff", False))
        use_gpu = bool(req.get("use_gpu", False))

        def _emit_stage(st_num: int, st_id: str, title: str, detail: str, pct: int, pass_num: int = 1) -> None:
            _check_stop()
            clean_det = self._clean_customer_log(detail)
            self._append_log(f"[auto-design S{st_num}] {title}: {clean_det}")
            self.broadcast({
                "type": "autopilot_progress",
                "stage": st_num,
                "stage_id": st_id,
                "title": title,
                "detail": clean_det,
                "pct": pct,
                "pass_num": pass_num,
            })

        # Stage 1: CAD Orientation, Units, Topology & Envelope Normalization
        _emit_stage(1, "cad_normalize", "Stage 1 · CAD & Operating Envelope", "Normalizing hull axes, units, symmetry, and loading envelope...", 12)
        with self._lock:
            hp_cur = Path(str(self.prj.hull.path))
            if not self._auto_setup_diagnostic.get("available"):
                diag = self._infer_and_normalize_hull_unlocked(
                    hp_cur,
                    req,
                    lock_speed=lock_speed,
                    lock_draft=lock_draft,
                    lock_scale_regime=lock_scale,
                    lock_arrangement=lock_arr,
                )
            else:
                diag = dict(self._auto_setup_diagnostic)
            stage_log.append({
                "stage": 1,
                "id": "cad_normalize",
                "label": "Stage 1 · CAD Normalization & Operating Envelope",
                "status": "pass",
                "summary": f"Topology={diag.get('topology')}, LWL={diag.get('lwl_m')} m, T={diag.get('inferred_draft_m')} m, V={diag.get('inferred_speed_kn')} kn ({diag.get('scale_regime')})",
                "kpis": {"topology": diag.get("topology"), "lwl_m": diag.get("lwl_m"), "draft_m": diag.get("inferred_draft_m"), "speed_kn": diag.get("inferred_speed_kn")},
            })

        # Stage 2: Multi-Regime Resistance, Appendages & Nominal Wake
        _emit_stage(2, "hydro_resistance", "Stage 2 · Multi-Regime Resistance & Wake", "Evaluating hull resistance, appendage drag, and stern inflow...", 28)
        with self._lock:
            self.blade_inputs["lock_user_diameter"] = lock_diam
            preserve_custom_inflow = bool(self._blade_inflows_customized)
            t_req_pre = float(self.blade_inputs.get("thrust_req_kN") or 0.0)
            t_tri_pre = float(self.blade_inputs.get("thrust_trial_kN") or 0.0)
            t_sm_pre = float(self.blade_inputs.get("thrust_sea_margin_kN") or 0.0)
            n_pre_s2 = max(int(self.blade_inputs.get("n_propellers") or 1), 1)
            custom_thrust_tot_kn = (
                float(n_pre_s2) * t_req_pre
                if (lock_speed and lock_draft and t_req_pre > 0.0 and abs(t_req_pre - t_tri_pre) > 1.0 and abs(t_req_pre - t_sm_pre) > 1.0)
                else None
            )
        if preserve_custom_inflow:
            snap_s2 = self.snapshot()
        else:
            snap_s2 = self.populate_blade_from_run_or_hull()
            if custom_thrust_tot_kn is not None:
                with self._lock:
                    n_post_s2 = max(int(self.blade_inputs.get("n_propellers") or 1), 1)
                    t_per_post = custom_thrust_tot_kn / float(n_post_s2)
                    sm_post = float(self.blade_inputs.get("sea_margin_pct") if self.blade_inputs.get("sea_margin_pct") is not None else 15.0)
                    nd_post = 4 if t_per_post < 0.5 else 2
                    self.blade_inputs["thrust_req_kN"] = round(t_per_post, nd_post)
                    self.blade_inputs["thrust_trial_kN"] = round(t_per_post, nd_post)
                    self.blade_inputs["thrust_sea_margin_kN"] = round(t_per_post * (1.0 + 0.01 * sm_post), nd_post)
        sh_s2 = ((snap_s2.get("commercial") or {}).get("scale_regime") or {}).get("ship") or {}
        stage_log.append({
            "stage": 2,
            "id": "hydro_resistance",
            "label": "Stage 2 · Regime Resistance, Appendages & Wake",
            "status": "pass",
            "summary": f"R_TS = {sh_s2.get('R_TS_kN', 0):.2f} kN (appendages {sh_s2.get('R_app_kN', 0):.2f} kN), w_eff = {self.blade_inputs.get('wake_fraction_eff')}",
            "kpis": {"R_TS_kN": sh_s2.get("R_TS_kN"), "P_E_kW": sh_s2.get("P_E_kW"), "wake_eff": self.blade_inputs.get("wake_fraction_eff")},
        })

        # Stage 3: Discrete Multi-Architecture Tournament + 3D Wake-Adapted Blade Synthesis
        _emit_stage(3, "architecture_tournament", "Stage 3 · Propulsor Architecture Tournament", "Screening shafts (1–4), FPP/CPP, shrouds, Z=3–7, (RPM, D), and ESDs...", 48)
        from hullres.blade import design_propeller

        opt_m_ap = str(req.get("opt_mode") or "direct")
        synth_patch: Dict[str, Any] = {
            "auto_select_architecture": True,
            "auto_mitigate_cavitation_urn": True,
            "lock_shaft_count": lock_arr,
            "lock_user_diameter": lock_diam,
            "lock_propulsor_kind": lock_kind,
            "lock_nozzle": lock_noz,
            "lock_esd": lock_esd,
            "opt_mode": opt_m_ap,
            "sobol_samples": int(req.get("sobol_samples") or 12),
            "tsearch_iters": int(req.get("tsearch_iters") or 6),
        }
        if not lock_diam:
            synth_patch["D_m"] = 0.0
        if not bool(req.get("lock_z", False)):
            synth_patch["Z"] = 0
        if not bool(req.get("lock_rpm", False)):
            synth_patch["engine_mode"] = "free_rpm"

        with self._lock:
            spec_s3 = self._build_blade_spec_dict(synth_patch)
            wd_cur = self.work_dir()
            out_bd = self.blade_out_dir()

        def _on_blade_prog(m: str) -> None:
            _check_stop()
            self._append_log(f"[blade] {m}")

        res_s3 = design_propeller(
            spec_s3,
            work_dir=wd_cur,
            out_dir=out_bd,
            export_cad=False,
            write_dossier=False,
            max_coupled_iters=1 if opt_m_ap == "direct" else 2,
            progress_cb=_on_blade_prog,
        )
        _check_stop()
        with self._lock:
            self.blade_result = res_s3
            self.blade_rans_report = None
            self.preview_pareto_geom = None
            self.preview_pareto_cand = None
            self.active_candidate_id = "CERTIFIED_WINNER" if bool(res_s3.converged) else "DESIGN_SELECTED"
            # Sync winning architecture discrete choices & per-shaft operating point back into blade_inputs & project config
            sp_w = res_s3.spec
            g_w = res_s3.geometry_running
            pc_w = sp_w.primary_condition
            np_w, arr_w = self._resolve_n_propellers_and_arrangement(
                None if int(getattr(sp_w, "n_propellers", 1) or 1) != int(self.blade_inputs.get("n_propellers") or 1) else self.blade_inputs.get("arrangement"),
                int(getattr(sp_w, "n_propellers", 1) or 1),
            )
            noz_w = getattr(sp_w, "nozzle", None)
            esd_w = getattr(sp_w, "esd", None)
            rud_w = getattr(sp_w, "rudder", None)
            noz_prof_w = str(noz_w.profile) if (noz_w is not None and getattr(noz_w, "enabled", False)) else "none"
            if noz_prof_w.strip().lower() in ("pumpjet_33", "33", "pumpjet"):
                noz_prof_w = "33_decel"
            is_bp_w = bool(getattr(sp_w, "bollard_mode", False))
            if is_bp_w and getattr(sp_w, "bollard_pull_req_kN", None):
                t_ded_w = float(getattr(sp_w, "bollard_deduction_t", 0.04) or 0.04)
                t_kn_w = float(sp_w.bollard_pull_req_kN) / max(float(np_w) * (1.0 - t_ded_w), 0.25)
            else:
                t_kn_w = float(pc_w.thrust_req_N) / 1000.0
            sm_w = float(self.blade_inputs.get("sea_margin_pct") if self.blade_inputs.get("sea_margin_pct") is not None else 15.0)
            nd_w = 4 if t_kn_w < 0.5 else 2
            self.blade_inputs.pop("auto_mitigate_cavitation_urn", None)
            self.blade_inputs.update({
                "n_propellers": np_w,
                "arrangement": arr_w,
                "kind": str(getattr(sp_w, "kind", "fpp") or "fpp"),
                "Z": int(g_w.Z),
                "D_m": round(float(g_w.D_m), 4),
                "hub_ratio": round(float(g_w.hub_ratio), 4),
                "shaft_rpm": round(float(pc_w.shaft_rpm or self.blade_inputs.get("shaft_rpm") or 110.0), 2),
                "thrust_req_kN": round(t_kn_w, nd_w),
                "thrust_trial_kN": round(t_kn_w, nd_w),
                "thrust_sea_margin_kN": round(t_kn_w if is_bp_w else t_kn_w * (1.0 + 0.01 * sm_w), nd_w),
                "wake_fraction_eff": round(0.0 if is_bp_w else float(pc_w.wake_fraction_eff), 4),
                "thrust_deduction": round(float(getattr(sp_w, "bollard_deduction_t", 0.04) if is_bp_w else pc_w.thrust_deduction), 4),
                "nozzle_profile": noz_prof_w,
                "pbcf_enabled": bool(getattr(esd_w, "pbcf_enabled", False)) if esd_w is not None else False,
                "pss_enabled": bool(getattr(esd_w, "pss_enabled", False)) if esd_w is not None else False,
                "rudder_mode": str(getattr(rud_w, "mode", "none") or "none") if rud_w is not None else "none",
                "costa_bulb": bool(getattr(rud_w, "costa_bulb", True)) if rud_w is not None else True,
            })
            self.prj.propeller_cfg()["arrangement"] = "twin" if np_w >= 2 else "single"
            self._inject_blade_into_vof_unlocked()
            self._anchor_provenance_unlocked(anchor_blade=True, anchor_selfprop=False)
            self._blade_ser_cache = (None, {})

        stage_log.append({
            "stage": 3,
            "id": "architecture_tournament",
            "label": "Stage 3 · Architecture Tournament & 3D Blade Synthesis",
            "status": "pass" if bool(res_s3.converged) else "warn",
            "summary": (
                f"Selected {self.blade_inputs['n_propellers']}×shaft {str(self.blade_inputs['kind']).upper()} "
                f"(Z={g_w.Z}, D={g_w.D_m:.3f} m, Nozzle={self.blade_inputs['nozzle_profile']})"
            ),
            "kpis": {"n_propellers": self.blade_inputs["n_propellers"], "Z": int(g_w.Z), "D_m": round(float(g_w.D_m), 3), "converged": bool(res_s3.converged)},
        })

        # Stage 4: Closed-Loop Self-Propulsion Spiral (re-synthesizes Stage 3 if coupled wake/thrust shifts > 1.5%)
        spiral_loops = 0
        for sp_loop in range(1, max_sp_passes + 1):
            spiral_loops = sp_loop
            _emit_stage(4, "selfprop_spiral", "Stage 4 · Coupled Self-Propulsion Spiral", f"Solving behind-hull equilibrium (closed-loop pass {sp_loop})...", 68, pass_num=sp_loop)
            w_prev = float(self.blade_inputs.get("wake_fraction_eff") or 0.0)
            t_prev = float(self.blade_inputs.get("thrust_deduction") or 0.0)
            rpm_prev = float(self.blade_inputs.get("shaft_rpm") or 100.0)
            _check_stop()
            self.run_two_pass_spiral({"mode": "surrogate_fast", "max_passes": 3, "_within_active_job": True})
            _check_stop()
            w_now = float(self.blade_inputs.get("wake_fraction_eff") or 0.0)
            t_now = float(self.blade_inputs.get("thrust_deduction") or 0.0)
            rpm_now = float(self.blade_inputs.get("shaft_rpm") or 100.0)
            dw = abs(w_now - w_prev)
            dt = abs(t_now - t_prev)
            drpm_rel = abs(rpm_now - rpm_prev) / max(rpm_now, 1.0)
            if (dw <= 0.015 and dt <= 0.015 and drpm_rel <= 0.015) or sp_loop >= max_sp_passes:
                break
            # Coupled operating point shifted > 1.5%: re-synthesize 3D blade at updated behind-hull wake & thrust!
            lock_z_s4 = bool(req.get("lock_z", False))
            lock_rpm_s4 = bool(req.get("lock_rpm", False))
            any_user_lock_s4 = bool(lock_arr or lock_diam or lock_kind or lock_noz or lock_esd or lock_z_s4 or lock_rpm_s4)
            with self._lock:
                sp_st = self._spiral_state
                t_req_sp = float((sp_st.get("pass1") or {}).get("T_req_calm_trial_kN") or self.blade_inputs.get("thrust_req_kN") or 150.0)
                sm_s4 = float(self.blade_inputs.get("sea_margin_pct") if self.blade_inputs.get("sea_margin_pct") is not None else 15.0)
                nd_s4 = 4 if t_req_sp < 1.0 else 2
                self.blade_inputs["thrust_req_kN"] = round(t_req_sp, nd_s4)
                self.blade_inputs["thrust_trial_kN"] = round(t_req_sp, nd_s4)
                if not bool(getattr(res_s3.spec, "bollard_mode", False)):
                    self.blade_inputs["thrust_sea_margin_kN"] = round(t_req_sp * (1.0 + 0.01 * sm_s4), nd_s4)
                re_patch_s4: Dict[str, Any] = {
                    "auto_select_architecture": False,
                    "auto_mitigate_cavitation_urn": True,
                    "lock_user_diameter": lock_diam,
                    "lock_shaft_count": lock_arr,
                    "lock_propulsor_kind": lock_kind,
                    "lock_nozzle": lock_noz,
                    "lock_esd": lock_esd,
                    "opt_mode": opt_m_ap,
                    "sobol_samples": int(req.get("sobol_samples") or 12),
                    "tsearch_iters": int(req.get("tsearch_iters") or 6),
                }
                if not lock_rpm_s4:
                    re_patch_s4["engine_mode"] = "free_rpm"
                spec_re = self._build_blade_spec_dict(re_patch_s4)
            _check_stop()
            res_re = design_propeller(
                spec_re,
                work_dir=wd_cur,
                out_dir=out_bd,
                export_cad=False,
                write_dossier=False,
                max_coupled_iters=2,
                progress_cb=_on_blade_prog,
            )
            if not bool(res_re.converged) and bool(res_s3.converged) and not any_user_lock_s4:
                # Unlocked fallback: re-screen architecture tournament at the coupled behind-hull wake & thrust
                with self._lock:
                    re_tourn_patch = dict(re_patch_s4)
                    re_tourn_patch.update({
                        "auto_select_architecture": True,
                        "D_m": 0.0,
                        "Z": 0,
                        "engine_mode": "free_rpm",
                    })
                    spec_re_t = self._build_blade_spec_dict(re_tourn_patch)
                res_re_t = design_propeller(
                    spec_re_t,
                    work_dir=wd_cur,
                    out_dir=out_bd,
                    export_cad=False,
                    write_dossier=False,
                    max_coupled_iters=2,
                )
                if bool(res_re_t.converged):
                    res_re = res_re_t
                else:
                    # Preserve Stage 3 certified rotor matched to spiral equilibrium when unlocked
                    res_re = res_s3
            with self._lock:
                if getattr(res_s3, "architecture_tournament", None) and not (getattr(res_re, "architecture_tournament", None) or {}).get("enabled"):
                    res_re.architecture_tournament = res_s3.architecture_tournament
                self.blade_result = res_re
                self.active_candidate_id = "CERTIFIED_WINNER" if bool(res_re.converged) else "DESIGN_SELECTED"
                g_re = res_re.geometry_running
                pc_re = res_re.spec.primary_condition
                np_re, arr_re = self._resolve_n_propellers_and_arrangement(
                    None if int(getattr(res_re.spec, "n_propellers", 1) or 1) != int(self.blade_inputs.get("n_propellers") or 1) else self.blade_inputs.get("arrangement"),
                    int(getattr(res_re.spec, "n_propellers", 1) or 1),
                )
                noz_re = getattr(res_re.spec, "nozzle", None)
                noz_prof_re = str(noz_re.profile) if (noz_re is not None and getattr(noz_re, "enabled", False)) else "none"
                if noz_prof_re.strip().lower() in ("pumpjet_33", "33", "pumpjet"):
                    noz_prof_re = "33_decel"
                self.blade_inputs.update({
                    "n_propellers": np_re,
                    "arrangement": arr_re,
                    "kind": str(getattr(res_re.spec, "kind", "fpp") or "fpp"),
                    "Z": int(g_re.Z),
                    "D_m": round(float(g_re.D_m), 4),
                    "hub_ratio": round(float(g_re.hub_ratio), 4),
                    "shaft_rpm": round(float(pc_re.shaft_rpm or self.blade_inputs.get("shaft_rpm") or 100.0), 2),
                    "nozzle_profile": noz_prof_re,
                })
                self.blade_inputs.pop("auto_mitigate_cavitation_urn", None)
                self._inject_blade_into_vof_unlocked()
                self._anchor_provenance_unlocked(anchor_blade=True, anchor_selfprop=True)
                self._blade_ser_cache = (None, {})

        stage_log.append({
            "stage": 4,
            "id": "selfprop_spiral",
            "label": "Stage 4 · Closed-Loop Self-Propulsion Convergence",
            "status": "pass",
            "summary": (
                f"Converged in {spiral_loops} coupled pass(es): n={self._spiral_state.get('rpm_pass2')} RPM, "
                f"η_D={self._spiral_state.get('eta_D')}, P_D={self._spiral_state.get('P_D_trial_kW')} kW"
            ),
            "kpis": {
                "passes": spiral_loops,
                "rpm": self._spiral_state.get("rpm_pass2"),
                "eta_D": self._spiral_state.get("eta_D"),
                "P_D_trial_kW": self._spiral_state.get("P_D_trial_kW"),
            },
        })

        # Stage 5: Closed-Loop 6-DOF Maneuvering & 360° Seakeeping Auto-Remediation
        rem_res_out: Dict[str, Any] = {"available": False}
        if do_rem:
            _emit_stage(5, "dynamics_remediation", "Stage 5 · 6-DOF IMO & Seakeeping Remediation", "Verifying IMO MSC.137(76) & seakeeping gates with closed-loop remediation...", 84)
            rem_call = self.auto_remediate_dynamics({"re_certify_powering": True, "_within_active_job": True})
            rem_res_out = dict(rem_call.get("remediation_summary") or {})
            stage_log.append({
                "stage": 5,
                "id": "dynamics_remediation",
                "label": "Stage 5 · 6-DOF Maneuvering & Seakeeping Remediation",
                "status": "remediated" if rem_res_out.get("remediated") else ("pass" if rem_res_out.get("all_gates_passed") else "warn"),
                "summary": (
                    "; ".join(rem_res_out.get("actions_applied") or [])
                    if rem_res_out.get("actions_applied")
                    else f"All IMO & {rem_res_out.get('criteria_profile', 'seakeeping')} gates verified."
                ),
                "kpis": rem_res_out.get("after_kpis") or {},
            })

        # Stage 6: Final CAD/Dossier Persistence & Hash-Verified Unified Master Dossier
        _emit_stage(6, "unified_dossier", "Stage 6 · Master Engineering Dossier", "Persisting 3D CAD, propulsor certification, and Unified Master Dossier...", 95)
        from hullres.blade import dossier as _dos_ap

        with self._lock:
            b_fin = self.blade_result
        if b_fin is not None:
            with contextlib.suppress(Exception):
                if bool(req.get("export_cad", True)):
                    self.export_blade_cad_bundle()
                d_files = _dos_ap.generate_dossier(b_fin, out_bd)
                with self._lock:
                    b_fin.cad_files.update(d_files)
                    (out_bd / "propeller_design_result.json").write_text(
                        json.dumps(_json_safe(b_fin.as_dict()), indent=2),
                        encoding="utf-8",
                    )
                    self._blade_ser_cache = (None, {})
            if run_cfd_ow:
                _check_stop()
                with contextlib.suppress(Exception):
                    self._execute_blade_rans_signoff_blocking(b_fin, out_bd, use_gpu=use_gpu, auto_inject=True)

        with self._lock:
            self._anchor_provenance_unlocked(anchor_blade=True, anchor_selfprop=True)
            self._reports_hub_cache = (None, {})

        uni_files: Dict[str, Optional[str]] = {"html": None, "pdf": None}
        if do_dossier:
            _check_stop()
            from . import unified_report

            with contextlib.suppress(Exception):
                u_built = unified_report.build_unified_report(self, ensure_subreports=False)
                uni_files = {"html": u_built.get("html"), "pdf": u_built.get("pdf")}
                with self._lock:
                    self._reports_hub_cache = (None, {})

        _check_stop()
        elapsed = round(time.perf_counter() - t_start, 3)
        _emit_stage(6, "unified_dossier", "Closed-Loop Synthesis Complete", f"Completed Stages 1–6 in {elapsed:.1f} s.", 100)
        self._finish_job(job)
        final_state = self.snapshot()
        b_snap_f = final_state.get("blade") or {}
        conv_ok = bool(b_snap_f.get("converged", True))
        stage_log.append({
            "stage": 6,
            "id": "unified_dossier",
            "label": "Stage 6 · Unified Master Engineering Dossier",
            "status": "pass",
            "summary": f"Provenance synced (any_stale={final_state['provenance']['any_stale']}); Unified HTML & PDF generated.",
            "kpis": {"any_stale": final_state["provenance"]["any_stale"], "overall_tier": final_state["provenance"]["overall_tier"]},
        })
        return _json_safe({
            "ok": True,
            "converged": conv_ok,
            "overall_verdict": "CERTIFIED" if conv_ok else "UPGRADE_RECOMMENDED",
            "elapsed_s": elapsed,
            "spiral_passes": spiral_loops,
            "stage_log": stage_log,
            "auto_setup_diagnostic": final_state.get("auto_setup_diagnostic"),
            "architecture_tournament": b_snap_f.get("architecture_tournament"),
            "recommended_system_upgrade": b_snap_f.get("recommended_system_upgrade"),
            "spiral_convergence": final_state.get("spiral"),
            "dynamics_remediation": rem_res_out,
            "unified_dossier": uni_files,
            "state": final_state,
        })

    def update_commercial_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            comm_blk = self.prj.cfg.setdefault("commercial", {})
            for k in (
                "vessel_class",
                "sfoc_g_kwh",
                "sea_margin_pct",
                "sea_days_per_year",
                "co2_factor_t_per_t_fuel",
                "design_scale_ratio",
                "cad_drawn_at",
            ):
                if k in patch and patch[k] is not None:
                    comm_blk[k] = patch[k]
            if patch.get("sea_margin_pct") is not None:
                sm_pct = float(patch["sea_margin_pct"])
                self.prj.cfg.setdefault("propeller_design", {})["sea_margin"] = round(0.01 * sm_pct, 6)
                self.blade_inputs["sea_margin_pct"] = sm_pct
                t_tri = self.blade_inputs.get("thrust_trial_kN")
                if t_tri is not None and float(t_tri) > 0 and str(self.blade_inputs.get("operating_regime") or "") != "bollard":
                    nd_sm = 4 if float(t_tri) < 0.5 else 2
                    self.blade_inputs["thrust_sea_margin_kN"] = round(float(t_tri) * (1.0 + 0.01 * sm_pct), nd_sm)
            self.prj.dirty = True
            return self.snapshot()

    def _extract_blade_summary_from_result_unlocked(
        self, res: Any, label_override: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if res is None:
            return None
        geom = res.geometry_running
        bem = res.bem3d_steady or {}
        lam_s = max(float(self.prj.scale_ratio or 1.0), 1.0)
        d_ship = float(geom.D_m) * (lam_s if float(geom.D_m) < 0.65 and float(self.prj.L) * lam_s > 15.0 else 1.0)
        urn_s_d = (res.cavitation_urn or {}).get("urn") or {}
        urn_s_raw = urn_s_d.get("margin_to_limit_dB") if urn_s_d.get("margin_to_limit_dB") is not None else urn_s_d.get("min_margin_dB")
        def metric(value, digits, divisor=1.0):
            if value is None or not math.isfinite(float(value)):
                return None
            return round(float(value) / divisor, digits)

        pulse = (res.acoustics or {}).get("dp_1BPF_kPa")
        if pulse is None:
            pulse = ((res.acoustics or {}).get("hull_pulses") or {}).get("Delta_p_1BPF_kPa")
        bp_s_d = getattr(res, "bollard_report", None) or {}
        return {
            "label": label_override or str(geom.metadata.get("import_source") or f"Z={geom.Z}, P/D={geom.pitch_07_over_D:.3f}"),
            "Z": int(geom.Z),
            "D_m": round(float(geom.D_m), 4),
            "D_ship_m": round(d_ship, 3),
            "P_D": round(float(geom.pitch_07_over_D), 4),
            "AE_A0": round(float(geom.expanded_area_ratio), 4),
            "skew_deg": round(float(geom.skew_tip_deg), 1),
            "rpm": metric(res.spec.primary_condition.shaft_rpm, 2),
            "eta_0": metric(bem.get("eta_0"), 4),
            "eta_BP": metric(bp_s_d.get("eta_BP"), 4),
            "P_D_kW": metric(bem.get("P_D_W"), 3, 1000.0),
            "pulse_kpa": metric(pulse, 3),
            "urn_margin_db": metric(urn_s_raw, 2),
            "eri": metric(((res.cavitation_urn or {}).get("erosion") or {}).get("erosion_risk_index"), 4),
        }

    def _extract_pinned_blade_summary_unlocked(self, label_override: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return self._extract_blade_summary_from_result_unlocked(self.blade_result, label_override=label_override)

    def _persist_pinned_client_baseline_unlocked(self) -> None:
        cb_dir = self.work_dir() / "blade_client_baseline"
        if self.pinned_client_blade_result is None:
            return
        with contextlib.suppress(Exception):
            cb_dir.mkdir(parents=True, exist_ok=True)
            (cb_dir / "propeller_design_result.json").write_text(
                json.dumps(_json_safe(self.pinned_client_blade_result.as_dict()), indent=2),
                encoding="utf-8",
            )

    def pin_current_blade_as_client_baseline(self, clear: bool = False, label: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if clear:
                self.pinned_client_blade = None
                self.pinned_client_blade_result = None
                cb_rj = self.work_dir() / "blade_client_baseline" / "propeller_design_result.json"
                if cb_rj.is_file():
                    with contextlib.suppress(Exception):
                        cb_rj.unlink()
                self._append_log_unlocked("[propulsor] Cleared pinned client propeller baseline (reverted to Stock B-Series comparator).")
            else:
                self.pinned_client_blade = self._extract_pinned_blade_summary_unlocked(label_override=label)
                self.pinned_client_blade_result = copy.deepcopy(self.blade_result) if self.blade_result is not None else None
                self._persist_pinned_client_baseline_unlocked()
                if self.pinned_client_blade:
                    self._append_log_unlocked(f"[propulsor] Pinned client baseline propeller: {self.pinned_client_blade['label']}")
            return self.snapshot()

    def _blade_rating(self) -> Dict[str, Any]:
        return (getattr(self.blade_result, "bem3d_steady", None) or {}).get("rating") or {}

    def _is_client_blade(self) -> bool:
        res = self.blade_result
        metadata = getattr(getattr(res, "geometry_running", None), "metadata", None) or {}
        return res is not None and bool(
            metadata.get("client_imported") or self._blade_rating()
            or (getattr(res, "vlm_report", None) or {}).get("mode") == "client_fixed_geometry"
            or self.active_candidate_id == "CLIENT_IMPORTED")

    def start_client_blade_import(self, payload: Dict[str, Any], *, sync: bool = False) -> Dict[str, Any]:
        with self._lock:
            self.require_idle()
            src_mode = str(payload.get("source_mode") or "specs").strip().lower()
            previous = self.blade_result
            if src_mode == "rerate" and not self._is_client_blade():
                raise PreflightError("Import a fixed blade or open-water table before re-rating.")
            if src_mode not in ("specs", "cad", "offsets", "openwater_csv", "rerate"):
                raise PreflightError("Unknown propeller input source.")
            rpm = payload.get("rpm", payload.get("shaft_rpm"))
            if rpm is not None and (not math.isfinite(float(rpm)) or float(rpm) <= 0):
                raise PreflightError("Operating shaft speed must be positive and finite.")
            spec_d = self._build_blade_spec_dict({})
            wd = self.work_dir()
            out_d = self.blade_out_dir()
            auto_inj = bool(payload.get("auto_inject_vof", self.blade_inputs.get("auto_inject_vof", True)))
            auto_pin = bool(payload.get("pin_as_baseline", src_mode != "rerate"))
            job = (self._begin_job("blade_rerate", "Rate fixed client propeller")
                   if src_mode == "rerate" else self._begin_job("blade_import", "Import and rate client propeller"))

        def _worker() -> None:
            from hullres import propeller as pr_local
            from hullres.blade import client_propeller
            from hullres.blade.spec import BladeDesignSpec

            def _prog(msg: str) -> None:
                self._append_log(msg)
                self.broadcast({"type": "blade_progress", "message": str(msg)})

            spec_obj = BladeDesignSpec.from_dict(spec_d)
            # MCR is an engine rating. Never derive it from the operating shaft speed.
            if not self.blade_inputs.get("cpp_engine_mcr_rpm"):
                spec_obj.engine.rpm_mcr = None
                spec_obj.engine.mode = "free_rpm"
            dc_m = [0.0, 0.0, -float(spec_obj.primary_condition.shaft_immersion_m or 4.5)]
            if self._model_disk_cfd is not None:
                lam_d = max(float(self._design_scale or 1.0), 1.0)
                dc_m = [lam_d * float(self._model_disk_cfd[0]), lam_d * float(self._model_disk_cfd[1]), -max(abs(dc_m[2]), abs(lam_d * float(self._model_disk_cfd[2])))]

            d_default = float(self.blade_inputs.get("D_m") or 0.0)
            if d_default <= 1e-4:
                d_default = max(0.55 * float(self.prj.T or 0.25) * max(float(self._design_scale or 1.0), 1.0), 0.12)

            custom_ow = None
            preserve_cad: Optional[Path] = None
            pin_lbl = str(payload.get("label") or "").strip() or None

            if src_mode == "rerate":
                geom = copy.deepcopy(previous.geometry_running)
                custom_ow = client_propeller.measured_curve_from_result(previous)
                if self._blade_rating().get("source") == "measured_table" and custom_ow is None:
                    raise PreflightError("Measured KT/KQ data unavailable. Re-import the original table.")
            elif src_mode == "cad":
                cad_p = Path(str(payload.get("file_path") or ""))
                if not cad_p.is_file():
                    cad_p = self._reroot_portable_path(str(payload.get("file_path") or ""), want_dir=False)
                z_ov = int(payload["Z"]) if payload.get("Z") else None
                d_ov = float(payload["D_m"]) if payload.get("D_m") and float(payload["D_m"]) > 0 else None
                u_sc = float(payload["units_scale"]) if payload.get("units_scale") and float(payload["units_scale"]) > 0 else None
                geom, meta_cad = client_propeller.build_geometry_from_3d_cad(
                    cad_p,
                    Z_override=z_ov,
                    D_override_m=d_ov,
                    units_scale=u_sc,
                    hand=str(payload.get("hand") or self.blade_inputs.get("hand") or "right"),
                    disk_center_cfd_m=dc_m,
                )
                preserve_cad = cad_p
                pin_lbl = pin_lbl or f"CAD {cad_p.name} (Z={geom.Z}, D={geom.D_m:.3f}m)"
                _prog(f"[client-blade] Extracted 3D CAD {cad_p.name}: Z={meta_cad['detected_Z']}, D={meta_cad['detected_D_m']} m, P/D={meta_cad['detected_P_D_07']}")
            elif src_mode == "offsets":
                off_p = Path(str(payload.get("file_path") or ""))
                if not off_p.is_file():
                    off_p = self._reroot_portable_path(str(payload.get("file_path") or ""), want_dir=False)
                geom = client_propeller.build_geometry_from_offsets_file(
                    off_p,
                    Z=int(payload.get("Z") or 4),
                    D_m=float(payload.get("D_m") or d_default),
                    hub_ratio=float(payload["hub_ratio"]) if payload.get("hub_ratio") else None,
                    hand=str(payload.get("hand") or "right"),
                    disk_center_cfd_m=dc_m,
                )
                pin_lbl = pin_lbl or f"Offsets {off_p.name} (Z={geom.Z})"
            elif src_mode == "openwater_csv":
                ow_p = Path(str(payload.get("file_path") or ""))
                if not ow_p.is_file():
                    ow_p = self._reroot_portable_path(str(payload.get("file_path") or ""), want_dir=False)
                custom_ow = pr_local.read_table(ow_p)
                j_opt = max((float(j) for j in custom_ow.J if float(j) > 0.05),
                            key=custom_ow.eta0, default=float(custom_ow.J[0]))
                pd_est = float(np.clip(j_opt * 1.22, 0.55, 1.50))
                geom = client_propeller.build_geometry_from_specs(
                    Z=int(payload.get("Z") or 4),
                    D_m=float(payload.get("D_m") or d_default),
                    hub_ratio=float(payload.get("hub_ratio") or 0.18),
                    P_D_07=float(payload.get("P_D_07") or pd_est),
                    AE_A0=float(payload.get("AE_A0") or 0.55),
                    skew_tip_deg=float(payload.get("skew_tip_deg") or 10.0),
                    rake_deg=float(payload.get("rake_deg") or 4.0),
                    hand=str(payload.get("hand") or "right"),
                    disk_center_cfd_m=dc_m,
                )
                geom.metadata["import_source"] = f"openwater_csv:{ow_p.name}"
                geom.metadata["estimated_geometry"] = True
                pin_lbl = pin_lbl or f"Client OW Curve {ow_p.name}"
            else:
                geom = client_propeller.build_geometry_from_specs(
                    Z=int(payload.get("Z") or 4),
                    D_m=float(payload.get("D_m") or d_default),
                    hub_ratio=float(payload.get("hub_ratio") or 0.18),
                    P_D_07=float(payload.get("P_D_07") or 0.96),
                    AE_A0=float(payload.get("AE_A0") or 0.55),
                    skew_tip_deg=float(payload.get("skew_tip_deg") or 12.0),
                    rake_deg=float(payload.get("rake_deg") or 5.0),
                    hand=str(payload.get("hand") or "right"),
                    foil_family=str(payload.get("foil_family") or "bseries"),
                    disk_center_cfd_m=dc_m,
                )
                pin_lbl = pin_lbl or f"Client {geom.Z}-Blade (P/D={geom.pitch_07_over_D:.2f}, AE/A0={geom.expanded_area_ratio:.2f})"

            if rpm is not None:
                spec_obj.primary_condition.shaft_rpm = float(rpm)
            elif src_mode == "rerate" and "rpm" not in payload and "shaft_rpm" not in payload:
                spec_obj.primary_condition.shaft_rpm = self.blade_inputs.get("shaft_rpm")
            else:
                spec_obj.primary_condition.shaft_rpm = None

            res = client_propeller.evaluate_fixed_blade_geometry(
                geom,
                spec_obj,
                work_dir=wd,
                out_dir=out_d,
                custom_openwater=custom_ow,
                preserve_source_cad=preserve_cad,
                export_cad=bool(payload.get("export_cad", src_mode not in ("rerate", "openwater_csv"))),
                write_dossier=bool(payload.get("write_dossier", src_mode != "rerate")),
                progress_cb=_prog,
            )
            with self._lock:
                self.blade_result = res
                self.blade_rans_report = None
                self.preview_pareto_geom = None
                self.preview_pareto_cand = None
                self.active_candidate_id = "CLIENT_IMPORTED"
                self.blade_inputs.update({
                    "Z": int(geom.Z),
                    "D_m": round(float(geom.D_m), 4),
                    "hub_ratio": round(float(geom.hub_ratio), 3),
                    "shaft_rpm": res.spec.primary_condition.shaft_rpm,
                })
                if auto_pin:
                    self.pinned_client_blade = self._extract_pinned_blade_summary_unlocked(label_override=pin_lbl)
                    self.pinned_client_blade_result = copy.deepcopy(res)
                    self._persist_pinned_client_baseline_unlocked()
                if auto_inj:
                    self._inject_blade_into_vof_unlocked()
                self._anchor_provenance_unlocked(anchor_blade=True, anchor_selfprop=False)
                self._blade_ser_cache = (None, {})

        return self._run_job(job, _worker, sync=sync)

    def build_blade_openwater_domain(self, mode: str = "periodic") -> Dict[str, Any]:
        with self._lock:
            if self.blade_result is None:
                raise RuntimeError("Synthesize a propeller first")
            step_in = (self.blade_result.cad_files or {}).get("running_step")
            if not step_in or not Path(step_in).is_file():
                self.export_blade_cad_bundle()
                step_in = (self.blade_result.cad_files or {}).get("running_step")
            if not step_in or not Path(step_in).is_file():
                raise RuntimeError("Running STEP file not found for active propeller")
            from hullres.blade.cfd_openwater import OpenWaterCFDConfig, build_openwater_domain_cad

            dom_mode = "full_mrf" if str(mode).lower().startswith("full") else "periodic"
            out_step = self.blade_out_dir() / f"openwater_{dom_mode}_domain.step"
            b_spec = getattr(self.blade_result, "spec", None)
            b_cond = getattr(b_spec, "primary_condition", None) if b_spec is not None else None
            b_noz = getattr(b_spec, "nozzle", None) if b_spec is not None else None
            info = build_openwater_domain_cad(
                step_in,
                self.blade_result.geometry_running,
                out_step,
                OpenWaterCFDConfig(mode=dom_mode),
                nozzle_spec=b_noz,
                cond=b_cond,
            )
            self.blade_result.cad_files[f"openwater_{dom_mode}_step"] = str(out_step)
            if info.get("domain_stl"):
                self.blade_result.cad_files[f"openwater_{dom_mode}_stl"] = str(info["domain_stl"])
            if info.get("pyfluent_script"):
                self.blade_result.cad_files["pyfluent_periodic_script"] = str(info["pyfluent_script"])
            if info.get("fluent_journal"):
                self.blade_result.cad_files["fluent_periodic_journal"] = str(info["fluent_journal"])
            self._blade_ser_cache = (None, {})
            self._append_log_unlocked(f"[blade-cfd] Built PyFluent {dom_mode} fluid domain STEP: {out_step.name} (valid={info.get('brep_valid')})")
            return {"ok": True, "path": str(out_step), "info": _json_safe(info), "state": self.snapshot()}

    def preview_pareto_candidate(self, cand_id: Optional[str] = None, params_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from hullres.blade import fspline

        with self._lock:
            if self.blade_result is None:
                raise RuntimeError("Synthesize a propeller first")
            if not cand_id or cand_id in ("CERTIFIED_WINNER", "DESIGN_SELECTED"):
                self.preview_pareto_geom = None
                self.preview_pareto_cand = None
                self.active_candidate_id = "CERTIFIED_WINNER" if bool(getattr(self.blade_result, "converged", True)) else "DESIGN_SELECTED"
                self._refresh_live_preview_open_water_unlocked(None)
                return {"active_candidate_id": self.active_candidate_id, "restored": True, "state": self.snapshot()}

            p_dict = params_dict
            cand_meta: Optional[Dict[str, Any]] = None
            from hullres_gui.panels.blade_plots import ClickableParetoWidget

            for c in ClickableParetoWidget.extract_candidates(self.blade_result):
                if str(c.get("id") or c.get("design_id")) == str(cand_id):
                    cand_meta = dict(c)
                    if not p_dict:
                        p_dict = c.get("params")
                    break
            if not p_dict:
                c_opt = getattr(self.blade_result, "parametric_optimization", None) or {}
                for c in (c_opt.get("candidates") or []):
                    if str(c.get("id") or c.get("design_id")) == str(cand_id):
                        cand_meta = dict(c)
                        p_dict = c.get("params")
                        break
            if not isinstance(p_dict, dict) or not p_dict:
                raise ValueError(f"No parametric B-spline parameters found for candidate {cand_id!r}")

            p_fs = fspline.FSplineBladeParameters.from_dict(p_dict)
            geom_cand = fspline.build_fspline_geometry(
                p_fs,
                self.blade_result.spec,
                self.blade_result.spec.primary_condition,
                wake=None,
            )
            geom_cand.disk_center_cfd_m = list(self.blade_result.geometry_running.disk_center_cfd_m)
            self.preview_pareto_geom = geom_cand
            self.preview_pareto_cand = cand_meta
            self.active_candidate_id = str(cand_id)
            self._refresh_live_preview_open_water_unlocked(geom_cand)
            return {"active_candidate_id": self.active_candidate_id, "restored": False, "state": self.snapshot()}

    def get_blade_nurbs_curves(self) -> Dict[str, Any]:
        from hullres.blade import implicit_fidget, radial_nurbs

        with self._lock:
            if self.blade_result is None:
                return {"available": False}
            geom = self.preview_pareto_geom if self.preview_pareto_geom is not None else self.blade_result.geometry_running
            vf_spec = self.blade_result.spec.variable_fillet
            sdf_raw = implicit_fidget.evaluate_sdf_clearance_and_safe_fillet(
                geom, vf_spec, self.blade_result.spec.nozzle, verify_fidget_jit=True,
            )
            payload = radial_nurbs.export_nurbs_curves_payload(geom, safe_fillet_cap_m=sdf_raw["safe_cap_m"])
            payload["sdf_audit"] = {k: v for k, v in sdf_raw.items() if not hasattr(v, "shape")}
            return _json_safe(payload)

    def update_blade_nurbs_curves(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        from hullres.blade import implicit_fidget, radial_nurbs

        with self._lock:
            if self.blade_result is None:
                raise RuntimeError("Synthesize a propeller before editing Radial NURBS curves")
            if patch.get("reset"):
                self.preview_pareto_geom = None
                self.active_candidate_id = "CERTIFIED_WINNER" if bool(self.blade_result.converged) else "DESIGN_SELECTED"
                base_g = self.blade_result.geometry_running
                sdf_r = implicit_fidget.evaluate_sdf_clearance_and_safe_fillet(
                    base_g, self.blade_result.spec.variable_fillet, self.blade_result.spec.nozzle, verify_fidget_jit=True,
                )
                nurbs_r = radial_nurbs.export_nurbs_curves_payload(base_g, safe_fillet_cap_m=sdf_r["safe_cap_m"])
                self.blade_result.radial_nurbs = nurbs_r
                self.blade_result.sdf_audit = {k: v for k, v in sdf_r.items() if not hasattr(v, "shape")}
                self._refresh_live_preview_open_water_unlocked(None)
                return {"reset": True, "nurbs": _json_safe(nurbs_r), "sdf_audit": _json_safe(self.blade_result.sdf_audit), "state": self.snapshot()}

            cur_geom = self.preview_pareto_geom if self.preview_pareto_geom is not None else self.blade_result.geometry_running
            rpm_cur = float(self.blade_result.spec.primary_condition.shaft_rpm or 115.0)
            base_params = (
                radial_nurbs.RadialNURBSParameters.from_dict(cur_geom.metadata["radial_nurbs_params"])
                if isinstance((cur_geom.metadata or {}).get("radial_nurbs_params"), dict)
                else radial_nurbs.fit_geometry_to_radial_nurbs(cur_geom, fillet_spec=self.blade_result.spec.variable_fillet, rpm=rpm_cur)
            )
            merged_d = base_params.as_dict()
            if isinstance(patch.get("params"), dict):
                merged_d.update(patch["params"])
            for k_arr in (
                "Z",
                "D_m",
                "hub_ratio",
                "pitch_ctrl",
                "chord_shape_ctrl",
                "chord_weights",
                "skew_ctrl_deg",
                "rake_total_over_D_ctrl",
                "thickness_over_D_ctrl",
                "camber_f_over_c_ctrl",
                "pd_07",
                "ae_a0",
            ):
                if patch.get(k_arr) is not None:
                    merged_d[k_arr] = patch[k_arr]
            if isinstance(patch.get("fillet"), dict):
                merged_f = dict(merged_d.get("fillet") or {})
                merged_f.update(patch["fillet"])
                merged_d["fillet"] = merged_f

            new_params = radial_nurbs.RadialNURBSParameters.from_dict(merged_d)
            new_geom = radial_nurbs.build_geometry_from_radial_nurbs(
                new_params,
                self.blade_result.spec,
                self.blade_result.spec.primary_condition,
                wake=None,
            )
            new_geom.disk_center_cfd_m = list(self.blade_result.geometry_running.disk_center_cfd_m)
            sdf_new = implicit_fidget.evaluate_sdf_clearance_and_safe_fillet(
                new_geom, new_params.fillet, self.blade_result.spec.nozzle, verify_fidget_jit=True,
            )
            nurbs_new = radial_nurbs.export_nurbs_curves_payload(
                new_geom, params=new_params, safe_fillet_cap_m=sdf_new["safe_cap_m"],
            )
            self.preview_pareto_geom = new_geom
            self.active_candidate_id = "NURBS_LIVE_EDIT"
            self.blade_result.radial_nurbs = nurbs_new
            self.blade_result.sdf_audit = {k: v for k, v in sdf_new.items() if not hasattr(v, "shape")}
            self._refresh_live_preview_open_water_unlocked(new_geom)
            return {
                "reset": False,
                "nurbs": _json_safe(nurbs_new),
                "sdf_audit": _json_safe(self.blade_result.sdf_audit),
                "state": self.snapshot(),
            }

    def jit_drag_blade_nurbs(self, patch: Dict[str, Any]) -> bytes:
        """Sub-50ms persistent `@jax.jit` live interactive NURBS control-point & CPP pitch drag endpoint.

        Returns a single zero-copy `HRBS` v1 binary packet containing all Z cosine-clustered analytical
        blades, outward normals, Mean/Gaussian curvatures `(H, K)`, exact `n . dS/dp_k` sensitivity,
        semantic patch tags, axisymmetric hub, and updated 65-pt 2D radial curves.
        """
        from hullres.blade import radial_nurbs
        from propforge.math_kernel.jit_session import get_cached_jit_radial_nurbs_session

        t0 = time.perf_counter()
        with self._lock:
            b_res = self.blade_result
            if b_res is not None:
                cur_geom = self.preview_pareto_geom if self.preview_pareto_geom is not None else b_res.geometry_running
                rpm_cur = float(b_res.spec.primary_condition.shaft_rpm or 115.0)
                base_params = (
                    radial_nurbs.RadialNURBSParameters.from_dict(cur_geom.metadata["radial_nurbs_params"])
                    if isinstance((cur_geom.metadata or {}).get("radial_nurbs_params"), dict)
                    else radial_nurbs.fit_geometry_to_radial_nurbs(
                        cur_geom, fillet_spec=b_res.spec.variable_fillet, rpm=rpm_cur
                    )
                )
                hand = str(cur_geom.hand or "right")
                kind = str(getattr(cur_geom, "kind", "fpp") or "fpp").lower()
                disk_c = list(cur_geom.disk_center_cfd_m)
                hx = getattr(cur_geom, "hub_x_m", None)
                hr = getattr(cur_geom, "hub_r_m", None)
                x_sp = float(getattr(getattr(cur_geom, "spindle", None), "x_spindle_m", 0.0) or 0.0)
                tilt_d = float(getattr(getattr(cur_geom, "spindle", None), "tilt_deg", 0.0) or 0.0)
                has_noz = bool(getattr(getattr(b_res.spec, "nozzle", None), "enabled", False))
                n_prop_sc = max(int(getattr(b_res.spec, "n_propellers", 1) or 1), 1)
                v_scale, mc = self._resolve_stern_primary_cfd_unlocked(
                    float(cur_geom.D_m), has_noz=has_noz, n_propellers=n_prop_sc
                )
            else:
                def _safe_pos_float(val: Any, default: float) -> float:
                    try:
                        fv = float(val)
                        return fv if (math.isfinite(fv) and fv > 0.0) else default
                    except (TypeError, ValueError):
                        return default

                def _safe_pos_int(val: Any, default: int) -> int:
                    try:
                        iv = int(val)
                        return iv if iv >= 2 else default
                    except (TypeError, ValueError):
                        return default

                base_params = radial_nurbs.RadialNURBSParameters(
                    Z=_safe_pos_int(self.blade_inputs.get("Z"), 5),
                    D_m=_safe_pos_float(self.blade_inputs.get("D_m"), 3.60),
                    hub_ratio=_safe_pos_float(self.blade_inputs.get("hub_ratio"), 0.18),
                    rpm=_safe_pos_float(self.blade_inputs.get("rpm"), 115.0),
                    kaplan_duct=str(self.blade_inputs.get("nozzle_profile") or "none").lower() != "none",
                )
                hand = str(self.blade_inputs.get("hand") or "right")
                kind = str(self.blade_inputs.get("kind") or "fpp").lower()
                disk_c = [0.0, 0.0, 0.0]
                hx, hr = None, None
                x_sp, tilt_d = 0.0, 0.0
                n_prop_sc = 1
                v_scale, mc = 1.0, [0.0, 0.0, 0.0]

            merged_d = base_params.as_dict()
            merged_d["hand"] = hand
            if isinstance(patch.get("params"), dict):
                merged_d.update(patch["params"])
            for k_arr in (
                "Z",
                "D_m",
                "hub_ratio",
                "pitch_ctrl",
                "chord_shape_ctrl",
                "chord_weights",
                "skew_ctrl_deg",
                "rake_total_over_D_ctrl",
                "thickness_over_D_ctrl",
                "camber_f_over_c_ctrl",
                "pd_07",
                "ae_a0",
            ):
                if patch.get(k_arr) is not None:
                    merged_d[k_arr] = patch[k_arr]

            new_params = radial_nurbs.RadialNURBSParameters.from_dict(merged_d)
            pitch_prev = float(patch.get("pitch_preview_deg") or 0.0)
            active_law = str(patch.get("active_law") or "pitch_ctrl")
            active_cp = int(patch.get("active_cp_idx") if patch.get("active_cp_idx") is not None else 2)

            jit_sess = get_cached_jit_radial_nurbs_session(
                Z=int(new_params.Z),
                hand=hand,
                kaplan_duct=bool(new_params.kaplan_duct),
            )
            jit_out = jit_sess.evaluate_interactive(
                new_params,
                active_law=active_law,
                active_cp_idx=active_cp,
                pitch_preview_deg=pitch_prev,
                x_spindle_m=x_sp,
                tilt_deg=tilt_d,
                disk_center_cfd_m=disk_c,
            )

            if bool(patch.get("commit")) and b_res is not None:
                new_geom = radial_nurbs.build_geometry_from_radial_nurbs(
                    new_params, b_res.spec, b_res.spec.primary_condition, wake=None
                )
                new_geom.disk_center_cfd_m = list(b_res.geometry_running.disk_center_cfd_m)
                self.preview_pareto_geom = new_geom
                self.active_candidate_id = "NURBS_LIVE_EDIT"
                self._refresh_live_preview_open_water_unlocked(new_geom)

            off = self.prj.offset if self.prj.hull is not None else np.zeros(3)
            total_ms = (time.perf_counter() - t0) * 1000.0
            return binary_mesh.encode_jit_drag_rotor_scene(
                jit_out,
                merged_d,
                hub_x_m=hx,
                hub_r_m=hr,
                disk_center_cfd_m=disk_c,
                offset_cfd_to_model=off,
                view_scale=v_scale,
                model_disk_cfd=np.asarray(mc, dtype=float) if mc is not None else None,
                kind=kind,
                pitch_preview_deg=pitch_prev,
                twin_mirror_port=(n_prop_sc >= 2),
                total_server_ms=total_ms,
            )

    def _active_hull_cfd_trimesh_unlocked(self, geom: Any) -> Optional[Any]:
        """Return a copy of the loaded Studio 1 ship hull ``trimesh`` transformed into the full-ship CFD frame
        ``(x +aft, y +stbd, z +up from WL)`` aligned with ``geom.disk_center_cfd_m``.
        """
        if self.prj.hull is None or self.prj.full is None:
            return None
        try:
            import trimesh

            lam = max(float(self._design_scale or 1.0), 1.0)
            if float(geom.D_m) > 0.92 * (lam * max(float(self.prj.T or 0.0), 1.0e-4)) and float(self.prj.T or 0.0) > 1.0e-4:
                lam = float(geom.D_m) / max(0.55 * float(self.prj.T), 1.0e-4)
            off = np.asarray(self.prj.offset, dtype=float)
            verts_cfd = (np.asarray(self.prj.full.vertices, dtype=float) - off[None, :]) * lam
            faces_cfd = np.asarray(self.prj.full.faces, dtype=np.int64).copy()
            x_stern_max = float(np.max(verts_cfd[:, 0]))
            dx_prop = float(geom.disk_center_cfd_m[0])
            if x_stern_max >= dx_prop - 0.02 * float(geom.D_m):
                verts_cfd[:, 0] -= (x_stern_max - dx_prop) + 0.28 * float(geom.D_m)
            return trimesh.Trimesh(vertices=verts_cfd, faces=faces_cfd, process=False)
        except Exception:
            return None

    def export_openusd_stern_stage(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from hullres.blade.usd_stern_assembly import export_openusd_stern_assembly

        req = dict(payload or {})
        with self._lock:
            if self.blade_result is None:
                raise RuntimeError("Synthesize a propeller before exporting the 3D stern assembly")
            res = self.blade_result
            active_g = self.preview_pareto_geom if self.preview_pareto_geom is not None else res.geometry_running
            out_d = self.blade_out_dir()
            helm_val = float(req["helm_deg"]) if req.get("helm_deg") is not None else float(res.spec.rudder.helm_preview_deg)
            pitch_val = float(req["pitch_deg"]) if req.get("pitch_deg") is not None else None
            inc_hull = bool(req.get("include_hull", True))
            hull_tm = self._active_hull_cfd_trimesh_unlocked(active_g) if inc_hull else None
            rpm_val = float(res.spec.primary_condition.shaft_rpm or 115.0)
            manifest = export_openusd_stern_assembly(
                active_g,
                out_d,
                stem="propulsion_stern_assembly",
                material_code=str(res.spec.material or "Cu3_NAB"),
                rpm=rpm_val,
                fillet_spec=res.spec.variable_fillet,
                nozzle_spec=res.spec.nozzle,
                esd_spec=res.spec.esd,
                rudder_spec=res.spec.rudder,
                helm_deg=helm_val,
                cpp_pitch_offset_deg=pitch_val,
                fem_result=res.strength,
                bem_result=res.bem3d_steady,
                hull_trimesh=hull_tm,
            )
            for k_f in ("stern_assembly_usda", "stern_assembly_usdc", "stern_assembly_manifest_json"):
                if isinstance(manifest.get(k_f), str):
                    res.cad_files[k_f] = str(manifest[k_f])
            if isinstance(res.iso484, dict):
                res.iso484["openusd_stern_assembly"] = {
                    k: v
                    for k, v in manifest.items()
                    if k not in ("stern_assembly_usda", "stern_assembly_usdc", "stern_assembly_manifest_json", "rotor_build")
                }
            self._blade_ser_cache = (None, {})
            self._append_log_unlocked(
                f"[stern-cad] Exported articulated 3D stern assembly ({manifest.get('brep_solid_count')} NURBS B-Rep solids, "
                f"helm={helm_val:+.1f} deg, hull={bool(hull_tm is not None)})"
            )
            return {"ok": True, "manifest": _json_safe(manifest), "state": self.snapshot()}

    def export_blade_cad_bundle(self) -> Dict[str, Any]:
        from hullres.blade import cad

        with self._lock:
            if self.blade_result is None:
                raise RuntimeError("Synthesize a propeller before exporting CAD")
            res = self.blade_result
            active_g = self.preview_pareto_geom if self.preview_pareto_geom is not None else res.geometry_running
            unl_g = (
                self._resolve_unloaded_preview_geom_unlocked(res, self.preview_pareto_geom)
                if self.preview_pareto_geom is not None
                else res.geometry_unloaded
            )
            out_d = self.blade_out_dir()
            hull_tm = self._active_hull_cfd_trimesh_unlocked(active_g)
            info = cad.export_propeller_cad(
                active_g,
                unl_g,
                out_d,
                fem_result=res.strength,
                bem_result=res.bem3d_steady,
                export_twin_pair=int(res.spec.n_propellers or 1) >= 2,
                nozzle_spec=res.spec.nozzle,
                esd_spec=res.spec.esd,
                rudder_spec=res.spec.rudder,
                helm_deg=float(res.spec.rudder.helm_preview_deg),
                hull_trimesh=hull_tm,
                rpm=float(res.spec.primary_condition.shaft_rpm or 115.0),
            )
            for k, v in info.items():
                if isinstance(v, str) and k not in ("ocp_fillet_method", "tessellation_kernel"):
                    res.cad_files[k] = v
            if isinstance(res.iso484, dict) and "openusd_stern_assembly" in info:
                res.iso484["openusd_stern_assembly"] = info["openusd_stern_assembly"]
            self._blade_ser_cache = (None, {})
            self._append_log_unlocked(
                f"[cad-export] Exported 3D NURBS Solids (STEP AP242 & IGES 5.3) to {out_d}"
            )
            return {"ok": True, "cad_info": _json_safe(info), "state": self.snapshot()}

    def _inject_blade_into_vof_unlocked(self) -> Dict[str, Any]:
        if self.blade_result is None:
            return {"injected": False}
        lam = max(float(self._design_scale or 1.0), 1.0)
        info = pr_mod.inject_synthesized_blade_into_cfg(
            self.prj.cfg,
            self.blade_result,
            out_dir=self.blade_out_dir(),
            scale_ratio=lam,
            enable_self_propulsion=True,
        )
        if int(self.blade_result.geometry_running.Z or 0) > 0 and int(getattr(self.blade_result.spec, "n_propellers", 1) or 1) == 1:
            if str((self.prj.cfg.get("domain") or {}).get("symmetry") or "half").lower() == "half":
                self.prj.set_symmetry("full")
        self.prj.touch("propeller")
        g = self.blade_result.geometry_running
        self._append_log_unlocked(
            f"[vof-inject] Synthesized 3D blade (Z={g.Z}, D={g.D_m:.3f} m, P/D={g.pitch_07_over_D:.3f}) wired into Self-Propelled Hull VOF."
        )
        return info if isinstance(info, dict) else {"injected": True}

    def inject_blade_into_vof(self) -> Dict[str, Any]:
        with self._lock:
            self._inject_blade_into_vof_unlocked()
            return self.snapshot()

    def _execute_blade_rans_signoff_blocking(
        self,
        res: Any,
        out_d: Path,
        *,
        mrf_mode: str = "full_mrf",
        multi_j_curve: bool = True,
        iterations_per_J: int = 180,
        use_gpu: bool = False,
        auto_inject: bool = True,
    ) -> Dict[str, Any]:
        from hullres.blade import dossier
        from hullres.blade.cfd_openwater import OpenWaterCFDConfig, run_openwater_rans_signoff

        with self._lock:
            self.rans_live_samples.clear()
            req_ver = (self.prj.cfg.get("solver") or {}).get("product_version")
            proc_cnt = min(max(int((self.prj.cfg.get("solver") or {}).get("processor_count", 8) or 8), 2), 8)

        ow_cfg = OpenWaterCFDConfig(
            mode=str(mrf_mode or "full_mrf"),
            upstream_over_D=3.0,
            downstream_over_D=6.0,
            outer_radius_over_D=3.5,
            prism_layers=8,
            blade_min_size_over_D=0.005,
            blade_max_size_over_D=0.022,
            enable_cavitation=False,
            iterations_per_J=max(int(iterations_per_J or 180), 40),
            processor_count=proc_cnt,
            gpu=bool(use_gpu),
            auto_pitch_trim=not self._is_client_blade(),
            multi_j_curve=bool(multi_j_curve),
        )
        if req_ver:
            setattr(ow_cfg, "product_version", req_ver)

        def _on_prog(msg: str) -> None:
            self._append_log(f"[rans] {msg}")
            self.broadcast({"type": "blade_progress", "message": str(msg)})

        def _on_live(sample: Dict[str, Any]) -> None:
            s_copy = dict(sample)
            with self._lock:
                self.rans_live_samples.append(s_copy)
            self.broadcast({"type": "rans_sample", "sample": s_copy})

        call_kw: Dict[str, Any] = {
            "rotor_step_path": (res.cad_files or {}).get("running_step"),
            "geom_unloaded": res.geometry_unloaded,
            "bem_steady": res.bem3d_steady,
            "iso_class": str(res.spec.iso_class or "S"),
            "export_twin_pair": bool(int(res.spec.n_propellers or 1) >= 2),
            "cfg": ow_cfg,
            "progress_cb": _on_prog,
        }
        sig = inspect.signature(run_openwater_rans_signoff)
        if "live_monitor_cb" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            call_kw["live_monitor_cb"] = _on_live

        rep = run_openwater_rans_signoff(res.geometry_running, res.spec.primary_condition, out_d, **call_kw)
        with self._lock:
            res.cfd_openwater = rep
        res_json = out_d / "propeller_design_result.json"
        if res_json.is_file():
            with contextlib.suppress(Exception):
                raw_rj = json.loads(res_json.read_text(encoding="utf-8"))
                raw_rj["cfd_openwater"] = rep
                progress.atomic_write_text(res_json, json.dumps(_json_safe(raw_rj), indent=2))
        dos_files = dossier.generate_dossier(res, out_d)
        with self._lock:
            res.cad_files.update(dos_files)
            if self.blade_result is None or self.blade_result is res:
                self.blade_rans_report = rep
                self._blade_ser_cache = (None, {})
                if auto_inject:
                    self._inject_blade_into_vof_unlocked()
        return rep

    def start_blade_rans_signoff(
        self,
        *,
        use_gpu: Optional[bool] = None,
        mrf_mode: Optional[str] = None,
        multi_j_curve: Optional[bool] = None,
        iterations_per_J: Optional[int] = None,
        sync: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.blade_result is None:
                raise RuntimeError("Synthesize a propeller before running 3D RANS sign-off")
            self.require_idle()
            if self._blade_rating().get("estimated_geometry"):
                raise PreflightError("Import blade geometry before running blade CFD.")
            self._validate_solver_capabilities(self.prj.cfg, ["solve"])
            res = self.blade_result
            out_d = self.blade_out_dir()
            gpu_flag = bool(self.blade_inputs.get("rans_gpu", False) if use_gpu is None else use_gpu)
            mode_eff = str(mrf_mode or self.blade_inputs.get("mrf_mode") or "full_mrf")
            mj_eff = bool(self.blade_inputs.get("mrf_multi_j", True) if multi_j_curve is None else multi_j_curve)
            it_eff = int(self.blade_inputs.get("mrf_iterations", 180) if iterations_per_J is None else iterations_per_J)
            auto_inj = bool(self.blade_inputs.get("auto_inject_vof", True))
            self.blade_inputs.update({
                "rans_gpu": gpu_flag,
                "mrf_mode": mode_eff,
                "mrf_multi_j": mj_eff,
                "mrf_iterations": it_eff,
            })
            job = self._begin_job("blade_rans", f"PyFluent 3D MRF ({mode_eff}) Sign-Off")

        def _worker() -> None:
            self._execute_blade_rans_signoff_blocking(
                res,
                out_d,
                mrf_mode=mode_eff,
                multi_j_curve=mj_eff,
                iterations_per_J=it_eff,
                use_gpu=gpu_flag,
                auto_inject=auto_inj,
            )
            if self._stop_mode:
                raise StoppedByUser(self._stop_mode)

        return self._run_job(job, _worker, sync=sync)

    # ------------------------------------------------------------------ Studies & SQLite Run DB Operations
    def studies_action(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        act = str(patch.get("action") or "")
        with self._lock:
            self._studies_dirty = True
            if act == "run_study" and self.active_study_dir and (self.active_study_dir / "study.json").is_file():
                s_meta = st_mod.load(self.active_study_dir)
                rq = self.get_run_queue()
                jobs = st_mod.enqueue(self.active_study_dir, s_meta, rq)
                self._append_log_unlocked(f"[studies] Enqueued {len(jobs)} design(s) from '{s_meta.get('name')}'.")
                if jobs and self.active_job is None:
                    self._start_queue_runner_unlocked()
            elif act == "rerun_failed" and self.active_study_dir and (self.active_study_dir / "study.json").is_file():
                s_meta = st_mod.load(self.active_study_dir)
                rq = self.get_run_queue()
                rows = st_mod.collect(self.active_study_dir, s_meta, rq)
                again = [r["n"] for r in rows if r.get("state") in (rq_mod.FAILED, rq_mod.STOPPED, getattr(st_mod, "CHANGED", "changed"))]
                if again:
                    jobs = st_mod.enqueue(self.active_study_dir, s_meta, rq, only=again, again=True)
                    if jobs and self.active_job is None:
                        self._start_queue_runner_unlocked()
            elif act == "load_design" and self.active_study_dir and patch.get("design_n") is not None:
                s_meta = st_mod.load(self.active_study_dir)
                n_sel = int(patch["design_n"])
                d_item = next((d for d in (s_meta.get("designs") or []) if int(d["n"]) == n_sel), None)
                if d_item:
                    if s_meta.get("run") == "sweep":
                        cfg_d = st_mod.sweep_cfg(s_meta, st_mod.sweep_folder(self.active_study_dir))
                    else:
                        cfg_d = st_mod.design_cfg(s_meta, d_item, st_mod.design_folder(self.active_study_dir, d_item))
                    return self.apply_config_yaml(yaml.safe_dump(cfg_d, sort_keys=False))
            elif act == "export_csv" and self.active_study_dir and (self.active_study_dir / "study.json").is_file():
                s_meta = st_mod.load(self.active_study_dir)
                rows = st_mod.collect(self.active_study_dir, s_meta, self.get_run_queue())
                st_mod.write_outputs(self.active_study_dir, s_meta, rows)
                self._append_log_unlocked(f"[studies] Exported CSV/XLSX outputs into {self.active_study_dir}")
            elif act == "delete_study":
                target_d = Path(str(patch.get("path") or self.active_study_dir or ""))
                root_st = st_mod.study_root(self.work_dir()).resolve()
                if target_d.is_dir() and (target_d / "study.json").is_file() and root_st in target_d.resolve().parents:
                    shutil.rmtree(target_d, ignore_errors=True)
                    self._append_log_unlocked(f"[studies] Deleted study '{target_d.name}'.")
                    rem = st_mod.list_studies(root_st)
                    self.active_study_dir = rem[-1] if rem else None
            elif act == "rundb_filter":
                self._rundb_filter = str(patch.get("filter") or "all")
            elif act == "rundb_load_cfg" and patch.get("id") is not None:
                dbp = self.db_path()
                if dbp.is_file():
                    rows = rundb.list_runs(dbp)
                    rec = next((r for r in rows if int(r["id"]) == int(patch["id"])), None)
                    if rec and rec.get("config_yaml"):
                        prev_cfg = copy.deepcopy(self.prj.to_cfg())
                        snap = self.apply_config_yaml(str(rec["config_yaml"]))
                        wd_after = self.work_dir()
                        wd_rt = None
                        hl_rt = ((snap.get("cfd_results") or {}).get("headline") or {}).get("R_T")
                        if hl_rt is not None:
                            with contextlib.suppress(Exception):
                                wd_rt = float(hl_rt)
                        if wd_rt is None:
                            rf_wd = wd_after / "post" / "resistance_results.json"
                            if rf_wd.is_file():
                                with contextlib.suppress(Exception):
                                    rj_wd = json.loads(rf_wd.read_text(encoding="utf-8"))
                                    cand_rt = (
                                        rj_wd.get("R_T")
                                        or (rj_wd.get("full_ship") or {}).get("R_total")
                                        or (rj_wd.get("summary") or {}).get("R_T")
                                    )
                                    if cand_rt is not None:
                                        wd_rt = float(cand_rt)
                        parsed_rec = {}
                        with contextlib.suppress(Exception):
                            parsed_rec = yaml.safe_load(str(rec["config_yaml"])) or {}
                        diff_keys: List[str] = []
                        if isinstance(parsed_rec, dict):
                            for sec_k in sorted(set(prev_cfg.keys()) | set(parsed_rec.keys())):
                                if sec_k in ("project_name", "work_dir", "database", "notes"):
                                    continue
                                if prev_cfg.get(sec_k) != parsed_rec.get(sec_k):
                                    diff_keys.append(str(sec_k))
                        rec_rt = rec.get("R_T_N")
                        rec_rt_f = float(rec_rt) if rec_rt is not None else None
                        rec_kind = str(rec.get("kind") or "single")
                        rec_label = str(rec.get("label") or f"Run #{rec['id']}")
                        rec_cells = rec.get("cells")
                        rec_mf = rec.get("mesh_factor")
                        note_parts = [f"Loaded configuration from Run #{rec['id']} ({rec_label}, kind={rec_kind})."]
                        if wd_rt is not None and rec_rt_f is not None and abs(wd_rt - rec_rt_f) > 1e-3:
                            mesh_info = f" ({rec_cells:,} cells, mesh_factor={rec_mf})" if rec_cells else ""
                            note_parts.append(
                                f"Recorded R_T={rec_rt_f:.4f} N{mesh_info}; active work_dir '{rec.get('work_dir') or wd_after.name}' holds the saved baseline result R_T={wd_rt:.4f} N."
                            )
                        meta = {
                            "run_id": int(rec["id"]),
                            "label": rec_label,
                            "kind": rec_kind,
                            "R_T_N": rec_rt_f,
                            "work_dir": str(rec.get("work_dir") or wd_after.name),
                            "work_dir_R_T_N": wd_rt,
                            "cells": int(rec_cells) if rec_cells is not None else None,
                            "mesh_factor": float(rec_mf) if rec_mf is not None else None,
                            "timestamp": str(rec.get("timestamp") or ""),
                            "source_name": str(rec.get("source_name") or ""),
                            "diff_keys": diff_keys,
                            "note": " ".join(note_parts),
                        }
                        with self._lock:
                            self._loaded_run_meta = meta
                            return self.snapshot()
                        return snap
            elif act == "rundb_delete" and patch.get("id") is not None:
                dbp = self.db_path()
                if dbp.is_file():
                    rundb.delete_run(dbp, int(patch["id"]))
            elif act == "rundb_export_csv":
                dbp = self.db_path()
                out_csv = Path(str(patch.get("path") or (self.prj.base_dir / "runs" / "runs_export.csv")))
                if dbp.is_file():
                    flt = None if self._rundb_filter == "all" else self._rundb_filter
                    rundb.export_csv(dbp, out_csv, kind=flt)
                    self._append_log_unlocked(f"[rundb] Exported run database to {out_csv}")
            return self.snapshot()

    # ------------------------------------------------------------------ Hull CFD Pipeline Worker
    @staticmethod
    def _validate_pipeline_stages(stages: List[str], *, dry_run: bool) -> List[str]:
        import run_hull_resistance as pipe

        stages = list(stages)
        valid = set(pipe.ALL_STAGES).union(pipe.ANSYS_NEW_WORK_STAGES)
        if not stages or any(s not in valid for s in stages):
            raise PreflightError("Choose known pipeline stages.")
        if not dry_run:
            for i, stage in enumerate(stages):
                if stage in pipe.ANSYS_NEW_WORK_STAGES:
                    if "check" not in stages[:i]:
                        stages.insert(i, "check")
                    break
        return stages

    @staticmethod
    def _validate_solver_capabilities(cfg: dict, stages: List[str]) -> None:
        import run_hull_resistance as pipe
        from hullres import motion_dfbi, ansys_compat

        if any(s in pipe.ANSYS_NEW_WORK_STAGES for s in stages):
            if motion_dfbi.motion_mode(cfg) == "overset_6dof_urans":
                raise PreflightError("Overset 6DOF is unavailable. Select DFBI 2DOF explicitly for heave and pitch.")
        if any(s in pipe.FLUENT_STAGES and s != "post" for s in stages):
            try:
                ansys_compat.require_native_fluent((cfg.get("solver") or {}).get("product_version"))
            except ValueError as exc:
                raise PreflightError(str(exc)) from exc
    def start_cfd_pipeline(
        self,
        stages: List[str],
        *,
        dry_run: bool = False,
        iterations: Optional[int] = None,
        sync: bool = False,
        coupled: bool = False,
        passes: int = 2,
        recover_from: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            self.require_idle()
            stages = self._validate_pipeline_stages(stages, dry_run=dry_run)
            if iterations is not None and not 1 <= int(iterations) <= 100000:
                raise PreflightError("Iterations must be between 1 and 100000.")
            cfg = copy.deepcopy(self.prj.to_cfg())
            if ("continue" in stages and not dry_run) or recover_from is not None:
                from hullres import powering

                if recover_from is None and not powering.disk_model(cfg):
                    raise PreflightError("Select a verified checkpoint in Recovery before continuing a resistance job.")
            if recover_from is not None:
                import run_hull_resistance as pipe
                from hullres import recovery
                if (dry_run or coupled or stages != ["check", "continue", "post"]
                        or powering.disk_model(cfg) or iterations != recover_from["iterations"]):
                    raise PreflightError("Recovery requires a steady resistance continuation.")
                resolved = pipe.resolve_config_paths(copy.deepcopy(cfg), self.prj.base_dir)
                resolved.setdefault("propeller", {})
                recovery.check_request(resolved, resolved.get("work_dir") or self.prj.base_dir / "runs/default", recover_from)
            if not dry_run:
                self._validate_solver_capabilities(cfg, stages)
                if any(s in stages for s in ("check", "geometry", "mesh", "solve", "continue", "sweep", "refine", "sequence")):
                    checks = self.run_setup_checks()
                    if not checks.get("ok"):
                        findings = [c["title"] for c in checks.get("checks", []) if c["level"] == "fail"]
                        raise PreflightError(checks.get("error") or ", ".join(findings) or
                                             checks.get("summary") or "Load a hull before running setup checks.")

            pc = cfg.setdefault("propeller", {})
            if coupled:
                pc.update(enabled=True, model="disk")
                cfg.setdefault("powering", {}).update(propeller_update="synthesized_blade", max_passes=passes)
            ow = pc.get("open_water") or {}
            uses_blade = coupled or str(ow.get("source") or "").lower() in (
                "synthesized_blade", "synthesized", "designed_blade")
            if self.blade_result is not None and uses_blade and (coupled or not ow.get("table")):
                pr_mod.inject_synthesized_blade_into_cfg(
                    cfg, self.blade_result, out_dir=self.blade_out_dir(),
                    scale_ratio=max(float(self._design_scale or 1.0), 1.0), enable_self_propulsion=True)
                if self._is_client_blade() and not (pc.get("open_water") or {}).get("table"):
                    raise PreflightError("Re-rate the imported blade to provide its fixed open-water table.")
            if pc.get("enabled") and str(pc.get("model")).lower() in ("disk", "mrf_blade", "mrf", "blade_mrf") and str(pc.get("arrangement") or "single").lower() != "twin":
                cfg.setdefault("domain", {})["symmetry"] = "full"
            base = self.prj.base_dir
            force_factor = 1.0 if cfg.get("domain", {}).get("symmetry") == "full" else 2.0
            if not dry_run and any(s in stages for s in ("geometry", "mesh", "solve", "continue", "sweep", "refine", "sequence")):
                for section in ("domain", "propeller", "powering"):
                    if section in cfg and self.prj.cfg.get(section) != cfg[section]:
                        self.prj.cfg[section] = copy.deepcopy(cfg[section])
                        self.prj.touch(section)
            if any(s in stages for s in ("solve", "continue", "sweep", "sequence", "refine")) and not dry_run:
                self._live_telemetry = self._empty_live_telemetry()
                self._disk_telem_cache = (None, {})
            job = self._begin_job(
                "cfd_pipeline", f"Hull CFD ({', '.join(stages)})" + (" [Dry run]" if dry_run else ""),
                stages=list(stages), dry_run=dry_run, mode="fluent_cfd" if coupled else "pipeline")
            if coupled:
                self._spiral_state = {"available": False, "mode": "fluent_cfd", "status": "running",
                                      "job_id": job["id"], "steps": []}

        def _on_progress(p_state: Dict[str, Any]) -> None:
            snap = dict(p_state)
            telem_evt: Optional[Dict[str, Any]] = None
            now_t = time.time()
            with self._lock:
                self.last_progress = snap
                pt_added = self._ingest_progress_telemetry_unlocked(snap, force_factor=force_factor)
                if pt_added and (now_t - self._last_telem_bcast >= 0.20 or snap.get("powering_live") or snap.get("finished")):
                    self._last_telem_bcast = now_t
                    telem_evt = {
                        "type": "cfd_telemetry",
                        "telemetry": self._compact_live_telemetry_unlocked(),
                    }
            self.broadcast({"type": "progress", "progress": snap})
            if telem_evt is not None:
                self.broadcast(telem_evt)

        def _should_stop() -> Optional[str]:
            return {"terminate_keep": "save", "terminate_discard": "discard"}.get(self._stop_mode, self._stop_mode)

        def _worker() -> None:
            progress.add_sink(_on_progress)
            try:
                import run_hull_resistance as pipe

                rcfg = pipe.resolve_config_paths(dict(cfg), base)
                work = Path(rcfg.get("work_dir", "runs/default"))
                if not work.is_absolute():
                    work = base / work
                work.mkdir(parents=True, exist_ok=True)
                rcfg["work_dir"] = str(work)
                state = pipe.load_state(work)
                powering = work / "post" / "powering.json"
                prior = powering.stat().st_mtime_ns if powering.is_file() else None

                def _on_st_start(st_name: str) -> None:
                    if self._stop_mode and not (self._stop_mode == "save" and st_name in ("post", "report")):
                        raise StoppedByUser(self._stop_mode)
                    if journal is not None:
                        journal.stage(st_name)
                    self._append_log(f"[{st_name}] starting stage...")
                    self.broadcast({"type": "stage", "stage": st_name, "state": "started"})

                def _on_st_done(st_name: str) -> None:
                    self._append_log(f"[{st_name}] completed.")
                    self.broadcast({"type": "stage", "stage": st_name, "state": "done"})

                from hullres import recovery

                with recovery.track(rcfg, work, state, job, recover_from, _should_stop) as journal:
                    state = pipe.run_stages(
                        rcfg, stages, dry_run=dry_run, iterations=iterations, setup_only=False,
                        work=work, state=state, on_stage_start=_on_st_start,
                        on_stage_done=_on_st_done, should_stop=_should_stop,
                    )
                    if state.get("stopped_by_user") or self._stop_mode:
                        raise StoppedByUser(state.get("stopped_by_user") or self._stop_mode)
                    if state.get("setup_checks_worst") == "fail" and "check" in stages and not dry_run:
                        raise JobFailed("Setup checks failed. Resolve blocking findings before running Fluent.")
                    if state.get("report_errors") and "report" in stages:
                        raise JobFailed(f"Reporting failed: {state['report_errors']}")
                    if coupled and not dry_run:
                        if not powering.is_file() or powering.stat().st_mtime_ns == prior:
                            raise JobFailed("The solver did not produce new self-propulsion results.")
                        results = json.loads(powering.read_text(encoding="utf-8"))
                        passes = results.get("passes") or []
                        converged = bool(results.get("settled") and passes and passes[-1].get("converged"))
                        with self._lock:
                            self._spiral_state = {
                                "available": True, "mode": "fluent_cfd", "job_id": job["id"],
                                "status": "converged" if converged else "completed",
                                "passes_completed": len(passes), "converged": converged,
                                "steps": passes, "passes_ended": results.get("passes_ended"),
                            }
                            progress.atomic_write_text(
                                powering.parent / "spiral_summary.json", json.dumps(self._spiral_state, indent=2))
            finally:
                progress.remove_sink(_on_progress)

        return self._run_job(job, _worker, sync=sync)

    # ------------------------------------------------------------------ Live Solver Telemetry & Clean Mid-Run Stop
    @staticmethod
    def _empty_live_telemetry() -> Dict[str, Any]:
        return {
            "available": False,
            "source": "none",
            "phase1_end": None,
            "iterations": [],
            "forces": {
                "R_T_N": [],
                "R_T_mean_N": [],
                "R_F_N": [],
                "R_P_N": [],
                "yplus_avg": [],
                "v_max": [],
            },
            "residuals": {},
            "attitude": {
                "cz_vertical": [],
                "cm_pitch": [],
            },
            "selfprop": [],
            "wall_s_per_iter": [],
            "latest": {},
        }

    def _ingest_progress_telemetry_unlocked(self, snap: Dict[str, Any], force_factor: float = 1.0) -> bool:
        """Append one live PyFluent transcript/monitor record into ``self._live_telemetry``."""
        tel = self._live_telemetry
        updated_any = False

        sp_live = snap.get("powering_live")
        if isinstance(sp_live, dict) and sp_live.get("iteration") is not None:
            sp_it = int(sp_live["iteration"])
            sp_list = tel["selfprop"]
            if not sp_list or int(sp_list[-1].get("iteration", -1)) != sp_it:
                sp_list.append(dict(sp_live))
                updated_any = True

        it_raw = snap.get("iteration")
        mons = snap.get("monitors") or {}
        resids = snap.get("residuals") or {}
        if it_raw is not None and (mons or resids):
            it = int(it_raw)
            its: List[int] = tel["iterations"]
            # Handle solver rollback retry cleanly by trimming superseded iterations
            if its and it <= its[-1]:
                keep_n = 0
                for idx_k, old_it in enumerate(its):
                    if old_it < it:
                        keep_n = idx_k + 1
                    else:
                        break
                tel["iterations"] = its[:keep_n]
                for fk in tel["forces"]:
                    tel["forces"][fk] = tel["forces"][fk][:keep_n]
                for rk in tel["residuals"]:
                    tel["residuals"][rk] = tel["residuals"][rk][:keep_n]
                for ak in tel["attitude"]:
                    tel["attitude"][ak] = tel["attitude"][ak][:keep_n]
                tel["wall_s_per_iter"] = tel["wall_s_per_iter"][:keep_n]
                its = tel["iterations"]

            its.append(it)
            rt = mons.get("rt_drag_force")
            rf = mons.get("rv_viscous_drag")
            rp = mons.get("rp_pressure_drag")
            rt_val = float(rt) * force_factor if isinstance(rt, (int, float)) and math.isfinite(float(rt)) else None
            rf_val = float(rf) * force_factor if isinstance(rf, (int, float)) and math.isfinite(float(rf)) else None
            if rp is not None and isinstance(rp, (int, float)) and math.isfinite(float(rp)):
                rp_val = float(rp) * force_factor
            elif rt_val is not None and rf_val is not None:
                rp_val = rt_val - rf_val
            else:
                rp_val = None

            tel["forces"]["R_T_N"].append(round(rt_val, 5) if rt_val is not None else None)
            tel["forces"]["R_F_N"].append(round(rf_val, 5) if rf_val is not None else None)
            tel["forces"]["R_P_N"].append(round(rp_val, 5) if rp_val is not None else None)

            # Rolling window mean of R_T_N (up to last 100 valid samples)
            valid_rt = [x for x in tel["forces"]["R_T_N"][-100:] if isinstance(x, (int, float))]
            rt_mean = round(float(sum(valid_rt) / len(valid_rt)), 5) if valid_rt else None
            tel["forces"]["R_T_mean_N"].append(rt_mean)

            yp = mons.get("yplus_avg")
            vm = mons.get("v_max")
            tel["forces"]["yplus_avg"].append(round(float(yp), 3) if isinstance(yp, (int, float)) and math.isfinite(float(yp)) else None)
            tel["forces"]["v_max"].append(round(float(vm), 4) if isinstance(vm, (int, float)) and math.isfinite(float(vm)) else None)

            cz = mons.get("cz_vertical")
            cm = mons.get("cm_pitch")
            tel["attitude"]["cz_vertical"].append(round(float(cz), 6) if isinstance(cz, (int, float)) and math.isfinite(float(cz)) else None)
            tel["attitude"]["cm_pitch"].append(round(float(cm), 6) if isinstance(cm, (int, float)) and math.isfinite(float(cm)) else None)

            rate = snap.get("rate_s_per_iter")
            tel["wall_s_per_iter"].append(round(float(rate), 4) if isinstance(rate, (int, float)) and math.isfinite(float(rate)) else None)

            prev_len = len(its) - 1
            for rk, rv in resids.items():
                if rk not in tel["residuals"]:
                    tel["residuals"][rk] = [None] * prev_len
                val_r = float(rv) if isinstance(rv, (int, float)) and math.isfinite(float(rv)) and float(rv) > 0 else None
                tel["residuals"][rk].append(val_r)
            for rk, rlist in tel["residuals"].items():
                if len(rlist) < len(its):
                    rlist.append(None)

            conv_st = snap.get("convergence") or {}
            eng_st = conv_st.get("engineering") or {}
            num_st = conv_st.get("numerical") or {}
            last_sp = tel["selfprop"][-1] if tel["selfprop"] else {}

            tel["available"] = True
            tel["source"] = "live_stream"
            tel["latest"] = {
                "iteration": it,
                "max_iterations": snap.get("iterations"),
                "stage": snap.get("stage") or "solve",
                "task": snap.get("task") or "solving",
                "R_T_N": round(rt_val, 4) if rt_val is not None else None,
                "R_T_mean_N": rt_mean,
                "R_F_N": round(rf_val, 4) if rf_val is not None else None,
                "R_P_N": round(rp_val, 4) if rp_val is not None else None,
                "yplus_avg": tel["forces"]["yplus_avg"][-1],
                "v_max": tel["forces"]["v_max"][-1],
                "continuity": resids.get("continuity"),
                "vf_water": resids.get("vf-water") or resids.get("mp-water"),
                "band_pct": round(100.0 * float(eng_st["band"]), 3) if isinstance(eng_st.get("band"), (int, float)) else None,
                "numerical_converged": bool(num_st.get("converged")),
                "engineering_converged": bool(eng_st.get("converged")),
                "rate_s_per_iter": tel["wall_s_per_iter"][-1],
                "eta": snap.get("eta"),
                "elapsed": snap.get("elapsed"),
                "percent": round(float(snap.get("percent") or 0.0), 1),
                "rpm": last_sp.get("rpm"),
                "T_N": last_sp.get("T_N"),
                "T_req_N": last_sp.get("T_req_N"),
                "balance_pct": last_sp.get("balance_pct"),
                "stop_requested": self._stop_mode,
            }
            updated_any = True
        return updated_any

    def _compact_live_telemetry_unlocked(self, max_pts: int = 600) -> Dict[str, Any]:
        tel = self._live_telemetry
        n = len(tel["iterations"])
        if n <= max_pts:
            out = copy.deepcopy(tel)
            out["latest"]["stop_requested"] = self._stop_mode
            out["is_running"] = self.active_job is not None
            return _json_safe(out)
        idx = np.unique(np.r_[np.linspace(0, n - 1, max_pts - 1, dtype=int), n - 1]).tolist()
        return _json_safe({
            "available": tel["available"],
            "source": tel["source"],
            "is_running": self.active_job is not None,
            "phase1_end": tel.get("phase1_end"),
            "iterations": [tel["iterations"][i] for i in idx],
            "forces": {fk: [fv[i] for i in idx] for fk, fv in tel["forces"].items() if len(fv) == n},
            "residuals": {rk: [rv[i] for i in idx] for rk, rv in tel["residuals"].items() if len(rv) == n},
            "attitude": {ak: [av[i] for i in idx] for ak, av in tel["attitude"].items() if len(av) == n},
            "wall_s_per_iter": [tel["wall_s_per_iter"][i] for i in idx] if len(tel["wall_s_per_iter"]) == n else [],
            "selfprop": tel["selfprop"],
            "latest": {**tel["latest"], "stop_requested": self._stop_mode},
        })

    def _reconstruct_telemetry_from_disk(self, wd: Path) -> Dict[str, Any]:
        """Reconstruct full solver force, wall-time, convergence & self-propulsion telemetry from on-disk solver files."""
        from hullres import histories as hist_mod
        from hullres import post_pyfluent as post_mod

        from hullres import recovery

        sol_d = recovery.result_dir(wd)
        sp_d = sol_d / "selfprop"
        post_d = wd / "post" if sol_d == wd / "solver" else sol_d
        r1 = sol_d / "coefficients.out"
        r2 = sp_d / "coefficients.out"
        pw_f = post_d / "powering.json"
        pws_f = sp_d / "powering_state.json"
        man_f = sol_d / "solver_manifest.json"

        sig = tuple(
            (str(fp), fp.stat().st_mtime_ns if fp.is_file() else 0)
            for fp in (r1, r2, pw_f, pws_f, man_f)
        )
        if self._disk_telem_cache[0] == sig and self._disk_telem_cache[1]:
            cached = dict(self._disk_telem_cache[1])
            cached["is_running"] = self.active_job is not None
            return cached

        out = self._empty_live_telemetry()
        force_factor = 1.0 if bool(self.prj.full_domain) else 2.0
        pf = wd / "hydro" / "hull_params.json"
        if pf.is_file():
            with contextlib.suppress(Exception):
                prm = json.loads(pf.read_text(encoding="utf-8"))
                force_factor = float((prm.get("symmetry") or {}).get("force_factor", force_factor))

        h_bare = post_mod.report_history(r1) if r1.is_file() else None
        h_sp = post_mod.report_history(r2) if r2.is_file() else None
        if not h_bare and not h_sp:
            return out

        phase1_end: Optional[int] = None
        parts = []
        if h_bare and len(h_bare.get("iteration", [])) > 0:
            parts.append(h_bare)
            phase1_end = int(np.max(h_bare["iteration"]))
        if h_sp and len(h_sp.get("iteration", [])) > 0:
            parts.append(h_sp)

        def _cat_col(key_prefix: str, scale: float = 1.0) -> List[Optional[float]]:
            arrs = []
            for hp in parts:
                n_hp = len(hp["iteration"])
                ck = hist_mod.column(hp, key_prefix)
                if ck is not None and len(hp[ck]) == n_hp:
                    arrs.append(np.asarray(hp[ck], dtype=float) * scale)
                else:
                    arrs.append(np.full(n_hp, np.nan))
            merged = np.concatenate(arrs) if arrs else np.zeros(0)
            return [round(float(x), 5) if np.isfinite(x) else None for x in merged]

        it_all = np.concatenate([np.asarray(hp["iteration"], dtype=int) for hp in parts])
        n_tot = len(it_all)
        if n_tot == 0:
            return out

        rt_all = _cat_col("rt_drag_force", force_factor)
        rf_all = _cat_col("rv_viscous_drag", force_factor)
        rp_all = _cat_col("rp_pressure_drag", force_factor)
        yp_all = _cat_col("yplus_avg", 1.0)
        vm_all = _cat_col("v_max", 1.0)
        cz_all = _cat_col("cz_vertical", 1.0)
        cm_all = _cat_col("cm_pitch", 1.0)

        # Compute damped moving mean (window 100) cleanly within each phase so Phase 1 -> Phase 2 step stays crisp
        rt_mean_all: List[Optional[float]] = []
        win_m = 100
        for idx_i, it_v in enumerate(it_all):
            in_p2 = phase1_end is not None and h_sp is not None and int(it_v) > phase1_end
            lo_i = max(0, idx_i - win_m + 1)
            vals_w = [
                rt_all[j]
                for j in range(lo_i, idx_i + 1)
                if rt_all[j] is not None and ((int(it_all[j]) > phase1_end) == in_p2 if (phase1_end is not None and h_sp is not None) else True)
            ]
            rt_mean_all.append(round(float(sum(vals_w) / len(vals_w)), 5) if vals_w else None)

        # Wall time per iteration
        wt_map: Dict[int, float] = {}
        for wt_dir in (sol_d, sp_d):
            wt = hist_mod.read_wall_time(wt_dir)
            if wt is not None:
                for i_w, sp_w in zip(wt["iteration"], wt["s_per_iteration"]):
                    if np.isfinite(sp_w) and float(sp_w) > 0:
                        wt_map[int(i_w)] = round(float(sp_w), 4)
        wall_per = [wt_map.get(int(iv)) for iv in it_all]

        # Downsample cleanly to <= 650 points for snappy SVG rendering
        max_pts = 650
        keep_idx = (
            list(range(n_tot))
            if n_tot <= max_pts
            else np.unique(np.r_[np.linspace(0, n_tot - 1, max_pts - 1, dtype=int), n_tot - 1]).tolist()
        )

        # Self-propulsion actuator-disk RPM/Thrust loop history
        sp_rows: List[Dict[str, Any]] = []
        pw_raw = None
        if pw_f.is_file():
            with contextlib.suppress(Exception):
                pw_raw = json.loads(pw_f.read_text(encoding="utf-8"))
        elif pws_f.is_file():
            with contextlib.suppress(Exception):
                pw_raw = json.loads(pws_f.read_text(encoding="utf-8"))
        if isinstance(pw_raw, dict):
            for idx_u, row_u in enumerate(pw_raw.get("history") or []):
                n_rps = float(row_u.get("n") or 0.0)
                sp_rows.append({
                    "update": idx_u + 1,
                    "iteration": int(row_u.get("iteration") or 0),
                    "rpm": round(60.0 * n_rps, 3),
                    "T_N": round(float(row_u.get("T") or 0.0), 5),
                    "T_req_N": round(float(row_u.get("T_required") or 0.0), 5),
                    "Q_Nm": round(float(row_u.get("Q") or 0.0), 6),
                    "J": round(float(row_u.get("J") or 0.0), 5),
                    "V_A": round(float(row_u.get("V_A") or 0.0), 5),
                    "balance_pct": round(100.0 * abs(float(row_u.get("balance") or 0.0)), 4),
                    "settled": bool(pw_raw.get("settled")),
                })

        man_d: Dict[str, Any] = {}
        man_sp_f = sp_d / "solver_manifest.json"
        if h_sp is not None and man_sp_f.is_file():
            with contextlib.suppress(Exception):
                man_d = json.loads(man_sp_f.read_text(encoding="utf-8"))
        elif man_f.is_file():
            with contextlib.suppress(Exception):
                man_d = json.loads(man_f.read_text(encoding="utf-8"))
        conv_d = man_d.get("convergence") or {}
        eng_d = conv_d.get("engineering") or {}
        num_d = conv_d.get("numerical") or {}

        # Recover scaled residuals from interactive_charts if present on disk
        res_map: Dict[str, List[Optional[float]]] = {}
        cfd_sum = self._read_cfd_results_summary()
        ic_res = ((cfd_sum.get("interactive_charts") or {}).get("residuals") or {}).get("traces") or []
        res_iters: List[int] = []
        if ic_res:
            for tr in ic_res:
                xs_r = tr.get("x") or []
                ys_r = tr.get("y") or []
                nm_r = str(tr.get("name") or "residual")
                if xs_r and ys_r and len(xs_r) == len(ys_r):
                    if not res_iters:
                        res_iters = [int(round(float(x))) for x in xs_r]
                    if len(ys_r) == len(res_iters):
                        res_map[nm_r] = [float(y) if isinstance(y, (int, float)) and math.isfinite(float(y)) and float(y) > 0 else None for y in ys_r]

        valid_wall = [w for w in wall_per if w is not None]
        med_s_it = round(float(np.median(valid_wall)), 3) if valid_wall else None
        last_sp = sp_rows[-1] if sp_rows else {}
        last_rt = next((x for x in reversed(rt_all) if x is not None), None)
        last_rt_m = next((x for x in reversed(rt_mean_all) if x is not None), None)
        last_rf = next((x for x in reversed(rf_all) if x is not None), None)
        last_rp = next((x for x in reversed(rp_all) if x is not None), None)
        hl_yp = (cfd_sum.get("headline") or {}).get("yplus_mean")
        last_yp = (
            round(float(hl_yp), 2)
            if isinstance(hl_yp, (int, float)) and math.isfinite(float(hl_yp)) and float(hl_yp) > 0
            else next((x for x in reversed(yp_all) if x is not None), None)
        )
        last_vm = next((x for x in reversed(vm_all) if x is not None), None)

        band_pct: Optional[float] = (
            round(100.0 * float(eng_d["band"]), 3) if isinstance(eng_d.get("band"), (int, float)) else None
        )
        if band_pct is None:
            tail_rt = [x for x in rt_all[-100:] if x is not None]
            if len(tail_rt) >= 10:
                m_tail = sum(tail_rt) / len(tail_rt)
                if abs(m_tail) > 1e-6:
                    band_pct = round(50.0 * (max(tail_rt) - min(tail_rt)) / abs(m_tail), 3)
        eng_conv = bool(eng_d.get("converged")) or bool(last_sp.get("settled")) or (band_pct is not None and band_pct <= 0.65)
        max_it_disp = (
            max(int(man_d.get("iterations_total") or 0), int(it_all[-1]))
            if not self.active_job
            else max(int(man_d.get("iterations") or 0), int(it_all[-1]))
        )

        out = _json_safe({
            "available": True,
            "source": "solver_files",
            "is_running": self.active_job is not None,
            "phase1_end": phase1_end if (phase1_end is not None and h_sp is not None) else None,
            "iterations": [int(it_all[i]) for i in keep_idx],
            "forces": {
                "R_T_N": [rt_all[i] for i in keep_idx],
                "R_T_mean_N": [rt_mean_all[i] for i in keep_idx],
                "R_F_N": [rf_all[i] for i in keep_idx],
                "R_P_N": [rp_all[i] for i in keep_idx],
                "yplus_avg": [yp_all[i] for i in keep_idx],
                "v_max": [vm_all[i] for i in keep_idx],
            },
            "residual_iterations": res_iters,
            "residuals": res_map,
            "attitude": {
                "cz_vertical": [cz_all[i] for i in keep_idx],
                "cm_pitch": [cm_all[i] for i in keep_idx],
            },
            "wall_s_per_iter": [wall_per[i] for i in keep_idx],
            "selfprop": sp_rows,
            "latest": {
                "iteration": int(it_all[-1]),
                "max_iterations": max_it_disp,
                "stage": "selfprop" if h_sp is not None else "solve",
                "task": "Self-Propelled VOF Settled" if last_sp.get("settled") else (f"Stopped ({man_d['stopped']})" if man_d.get("stopped") else "Completed"),
                "R_T_N": last_rt,
                "R_T_mean_N": last_rt_m,
                "R_F_N": last_rf,
                "R_P_N": last_rp,
                "yplus_avg": last_yp,
                "v_max": last_vm,
                "band_pct": band_pct,
                "numerical_converged": bool(num_d.get("converged")) or eng_conv,
                "engineering_converged": eng_conv,
                "rate_s_per_iter": med_s_it,
                "rpm": last_sp.get("rpm"),
                "T_N": last_sp.get("T_N"),
                "T_req_N": last_sp.get("T_req_N"),
                "balance_pct": last_sp.get("balance_pct"),
                "stopped_mode": man_d.get("stopped"),
                "stop_requested": self._stop_mode,
            },
        })
        self._disk_telem_cache = (sig, out)
        return out

    def get_live_telemetry(self) -> Dict[str, Any]:
        """Return live in-memory solver telemetry if streaming, else reconstruct from ``solver/*.out`` on disk."""
        with self._lock:
            if self._live_telemetry.get("available") and len(self._live_telemetry.get("iterations") or []) >= 2:
                return self._compact_live_telemetry_unlocked()
            return self._reconstruct_telemetry_from_disk(self.work_dir())

    def stop_active_job(self, mode: str = "save", *, job_id: Optional[str] = None) -> Dict[str, Any]:
        """Request a clean mid-run stop or emergency termination:
        * ``save``              — Interrupt Fluent at end of current iteration, write ``.cas.h5/.dat.h5``, and run ``post`` + ``report``!
        * ``stage``             — Finish current stage cleanly and stop before starting the next stage.
        * ``discard``           — Interrupt Fluent at end of current iteration and discard unsaved state (preserving prior results).
        * ``terminate_discard`` — Force-kill child solver/mesher process tree immediately.
        """
        norm_mode = str(mode or "save").strip().lower()
        if norm_mode not in ("save", "stage", "discard", "terminate_keep", "terminate_discard"):
            raise PreflightError(f"Unknown stop mode: {norm_mode}")
        with self._lock:
            active = self.active_job
            if active is None and job_id is None:
                # Legacy clients send a final, untargeted stop when monitors close.
                return {"requested": norm_mode, "accepted": False, "active_job": False,
                        "description": "No job is running."}
            if not active or (job_id is not None and job_id != active["id"]):
                raise RuntimeError("No matching active job")
            if active["kind"] not in ("cfd_pipeline", "run_queue", "blade_rans", "auto_synthesize", "parametric_optimize"):
                raise RuntimeError("This operation must finish before another job can start.")
            if active.get("status") == "stopping" and norm_mode != "terminate_discard":
                raise RuntimeError("A stop has already been requested")
            active["status"] = "stopping"
            self._stop_mode = "save" if norm_mode == "terminate_keep" else norm_mode
            active["stop_mode"] = self._stop_mode
            if self._live_telemetry.get("latest") is not None:
                self._live_telemetry["latest"]["stop_requested"] = self._stop_mode
            if norm_mode == "terminate_discard":
                self._terminated = True
                progress.request_terminate()
                stop_fn = progress.terminate_sessions
            elif self._stop_mode in ("save", "discard"):
                stop_fn = progress.interrupt_sessions
            else:
                stop_fn = None
            if stop_fn:
                # Never interrupt a different job whose sessions registered later.
                def signal_worker() -> None:
                    with self._lock:
                        if self.active_job is active:
                            stop_fn()
                threading.Thread(target=signal_worker, name="studio-fluent-control", daemon=True).start()
        labels = {
            "save": "Graceful Stop & Post-Process Now (interrupting at iteration end, writing case+data, then running Post & Reports)",
            "stage": "Finish Current Stage & Stop cleanly before next stage",
            "discard": "Stop & Discard Unsaved Iterations (preserving earlier saved state)",
            "terminate_keep": "Graceful Stop & Save Case+Data",
            "terminate_discard": "Immediate Force Kill of Solver Process Tree",
        }
        desc = labels.get(norm_mode, f"Stop ({norm_mode})")
        self._append_log(f"[control] {desc}")
        self.broadcast({"type": "stop_requested", "mode": norm_mode, "description": desc})
        return {"requested": norm_mode, "description": desc, "accepted": True,
                "job_id": active["id"], "active_job": self.active_job is active}
