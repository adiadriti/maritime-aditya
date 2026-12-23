"""Core ``Project`` QObject: single source of truth for GUI state, scalar properties, templates, and file I/O."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
from qtpy import QtCore
from qtpy.QtCore import QSettings, Signal

from hullres import bois as boi_mod
from hullres import hydrostatics as hydro
from hullres import naval_arch as na
from hullres import tank
from hullres import templates as tpl

from ..cad import HullModel
from .defaults import MAX_RECENT, _default_config_path, _load_default_config, _merge_defaults
from .domain_sync import DomainSyncMixin
from .hydro_sync import HydroSyncMixin


class Project(QtCore.QObject, HydroSyncMixin, DomainSyncMixin):
    """Single source of truth of the GUI: config dict, loaded hull, hydrostatics, BOIs, boundaries, and file I/O.

    Frames
    ------
    * *model frame*: the hull as loaded, re-oriented (bow -> -x, up +z, metres).
      The viewport draws everything in this frame and the water plane moves.
    * *CFD frame*: model frame translated so the waterline is z = 0 and midship
      x = 0 — the frame of ``hull_params.json``, the domain, the BOIs and the
      propeller disk.  ``offset`` converts: p_model = p_cfd + offset.
    """

    changed = Signal(str)          # 'hull' | 'waterline' | 'domain' | 'bois' | 'boundaries' | 'speed' | 'config' | 'propeller' | 'sweep' | 'project'
    message = Signal(str)          # one-line status / log messages

    def __init__(self, cfg: dict, root: Path, config_path: Optional[Path] = None):
        super().__init__()
        self.root = Path(root)
        self.config_path = Path(config_path) if config_path else None
        self.cfg: dict = cfg
        self.hull: Optional[HullModel] = None
        self.full = None                     # trimesh full hull (attitude applied)
        self.full_untrimmed = None
        self.z_wl: float = 0.0
        self.trim_deg: float = float((cfg.get("waterline", {}) or {}).get("trim_deg", 0.0) or 0.0)
        self.hyd: Optional[hydro.Hydrostatics] = None
        self.bois: List[boi_mod.BOI] = []
        self.boi_selected: Optional[str] = None
        self.hull_groups: Dict[str, List[int]] = {}       # group name -> hull face indices
        self.hyd_error: Optional[str] = None
        self.params: Optional[dict] = None                # last hull_params.json written by the hydro stage
        self.dirty = False
        self.symmetry = {"kind": "?", "side": None}
        self.settings = QSettings("Adriti", "hullres")
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = None
        self.destroyed.connect(lambda *_a: self.cleanup())

    def cleanup(self) -> None:
        """Remove this Project's private scratch directory."""
        td = getattr(self, "_tmp_dir", None)
        self._tmp_dir = None
        if td is not None:
            try:
                td.cleanup()
            except Exception:
                pass

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

    # ------------------------------------------------------------------ properties
    @property
    def water(self) -> dict:
        """The water of the project: fresh or sea water at a temperature (ITTC table), or the values as given."""
        try:
            return tank.water(self.cfg)
        except (ValueError, OSError) as exc:
            w = self.cfg["fluids"]["water"]
            rho, mu = float(w["density"]), float(w["viscosity"])
            return {"type": "own", "temperature_c": w.get("temperature_c"), "density": rho, "viscosity": mu,
                    "kinematic_viscosity": mu / rho, "source": f"values as given ({exc})"}

    @property
    def rho(self) -> float:
        return float(self.water["density"])

    @property
    def mu(self) -> float:
        return float(self.water["viscosity"])

    @property
    def g(self) -> float:
        return float(self.cfg.get("gravity", 9.81))

    @property
    def L(self) -> float:
        return self.hyd.LWL if self.hyd else (float(self.full.bounds[1, 0] - self.full.bounds[0, 0]) if self.full is not None else 1.0)

    @property
    def T(self) -> float:
        return self.hyd.T if self.hyd else 0.1 * self.L

    @property
    def x_mid(self) -> float:
        if self.hyd:
            return self.hyd.x_mid
        return float(0.5 * (self.full.bounds[0, 0] + self.full.bounds[1, 0])) if self.full is not None else 0.0

    @property
    def offset(self) -> np.ndarray:
        """p_model = p_cfd + offset."""
        return np.array([self.x_mid, 0.0, self.z_wl])

    @property
    def keel_z(self) -> float:
        return float(self.full.bounds[0, 2]) if self.full is not None else 0.0

    @property
    def top_z(self) -> float:
        return float(self.full.bounds[1, 2]) if self.full is not None else 1.0

    @property
    def draft(self) -> float:
        return self.z_wl - self.keel_z

    @property
    def given_speed_ms(self) -> float:
        """The speed as entered, in m/s, at the scale it was given for (speed.at_scale)."""
        sp = self.cfg["speed"]
        if sp.get("speed_ms") is not None:
            return float(sp["speed_ms"])
        if sp.get("speed_knots") is not None:
            return na.knots_to_ms(float(sp["speed_knots"]))
        if sp.get("froude") is not None:
            v_mod = na.speed_from_froude(float(sp["froude"]), self.L, self.g)
            return tank.ship_speed(v_mod, self.cfg) if str(sp.get("at_scale") or "model").lower() == "ship" else v_mod
        return 0.0

    @property
    def speed_ms(self) -> float:
        """The speed the model runs at: a ship-scale speed in m/s or knots becomes V / sqrt(lambda) (Froude similarity)."""
        sp = self.cfg["speed"]
        if sp.get("froude") is not None and sp.get("speed_ms") is None and sp.get("speed_knots") is None:
            return na.speed_from_froude(float(sp["froude"]), self.L, self.g)
        return tank.model_speed(self.given_speed_ms, self.cfg)

    def set_speed(self, value: float, unit: str = "m/s") -> None:
        sp = self.cfg["speed"]
        sp["speed_ms"] = sp["speed_knots"] = sp["froude"] = None
        key = {"m/s": "speed_ms", "kn": "speed_knots", "Fn": "froude"}[unit]
        sp[key] = float(value)
        self.touch("speed")

    @property
    def froude(self) -> float:
        return na.froude_number(self.speed_ms, self.L, self.g) if self.L > 0 else 0.0

    @property
    def reynolds(self) -> float:
        return na.reynolds_number(self.speed_ms, self.L, self.rho, self.mu)

    @property
    def symmetry_mode(self) -> str:
        return hydro.symmetry_mode(self.cfg, getattr(self, "full", None))

    @property
    def full_domain(self) -> bool:
        return self.symmetry_mode == "full"

    @property
    def heel_deg(self) -> float:
        return float(self.cfg["hull"].get("heel_deg", 0.0) or 0.0)

    @property
    def drift_deg(self) -> float:
        return float(self.cfg["hull"].get("drift_deg", 0.0) or 0.0)

    @property
    def project_name(self) -> str:
        return str(self.cfg.get("project_name", "hull"))

    @property
    def base_dir(self) -> Path:
        """Folder that relative paths of the project (work_dir, database) refer to."""
        return self.config_path.parent if self.config_path else self.root

    def touch(self, what: str) -> None:
        """Mark the project modified and broadcast the change."""
        self.dirty = True
        self.changed.emit(what)

    # ------------------------------------------------------------------ templates
    def apply_template(self, template: dict) -> None:
        """Apply a template's settings over the project configuration."""
        self.cfg = tpl.apply(template, self.cfg)
        tank.apply(self.cfg)
        self.trim_deg = float((self.cfg.get("waterline", {}) or {}).get("trim_deg", 0.0) or 0.0)
        self._recompute_hydro()
        self.dirty = True
        self.message.emit(f"template '{template.get('name')}' applied")
        for what in ("project", "config", "speed", "waterline", "domain", "mesh", "sweep", "propeller"):
            self.changed.emit(what)

    @property
    def template_folder(self) -> Optional[str]:
        v = self.settings.value("template_folder", "")
        return str(v) if v else None

    def set_template_folder(self, folder: str) -> None:
        self.settings.setValue("template_folder", str(folder))

    # ------------------------------------------------------------------ config in/out
    def to_cfg(self) -> dict:
        cfg = copy.deepcopy(self.cfg)
        cfg.pop("validation", None)
        (cfg.get("post") or {}).pop("experimental_wave_profile", None)
        if self.hull is not None:
            src_wl = self.cfg.get("waterline") or {}
            raw_wl_mode = str(src_wl.get("mode") or "").strip().lower()
            norm_wl_mode = "z_wl" if raw_wl_mode in ("z_wl", "waterline_z") else raw_wl_mode
            mode = "ap_fp" if self.ap_fp is not None else (
                "displacement" if (norm_wl_mode == "displacement" or (src_wl.get("displacement_t") is not None and norm_wl_mode != "draft"))
                else ("z_wl" if norm_wl_mode == "z_wl" else "draft")
            )
            lpp = self.ap_fp[2] if self.ap_fp is not None else src_wl.get("lpp")
            if mode == "displacement":
                disp_t = float(src_wl["displacement_t"]) if src_wl.get("displacement_t") is not None else (
                    float(self.hyd.DISP / 1000.0) if self.hyd is not None else None
                )
                wl_out = {"draft": None, "displacement_t": disp_t, "volume_m3": None, "waterline_z": None,
                          "trim_deg": float(self.trim_deg)}
            elif mode == "z_wl":
                wl_out = {"draft": float(self.draft), "displacement_t": None, "volume_m3": None,
                          "waterline_z": float(self.z_wl), "trim_deg": float(self.trim_deg)}
            else:
                wl_out = {"draft": float(self.draft), "displacement_t": None, "volume_m3": None, "waterline_z": None,
                          "trim_deg": float(self.trim_deg)}
            if "mode" in src_wl or mode != "draft":
                wl_out["mode"] = mode
            if self.ap_fp is not None:
                wl_out.update(draft_ap=self.ap_fp[0], draft_fp=self.ap_fp[1], lpp=lpp)
            elif lpp is not None or "lpp" in src_wl:
                wl_out["lpp"] = lpp
            cfg["waterline"] = wl_out
            fresh = self._default_boi()
            out_b = []
            for b in self.bois:
                d = b.to_dict()
                if d.get("auto"):
                    same = (b.name == fresh.name and np.allclose(b.center, fresh.center, rtol=1e-9, atol=1e-12)
                            and np.allclose(b.size, fresh.size, rtol=1e-9, atol=1e-12) and abs(b.size_mesh - fresh.size_mesh) <= 1e-9 * fresh.size_mesh)
                    d["auto"] = bool(same)
                out_b.append(d)
            cfg["domain"]["bois"] = out_b
            groups = self.hull_group_centroids_cfd()
            if not isinstance(cfg.get("boundaries"), dict):
                cfg["boundaries"] = {}
            cfg["boundaries"]["hull_face_groups"] = groups
            if not isinstance(cfg["boundaries"].get("types"), dict):
                cfg["boundaries"]["types"] = {}
        return cfg

    def save(self, path: Optional[str | Path] = None) -> Path:
        protected = {(self.root / "config.yaml").resolve(), _default_config_path(self.root).resolve()}
        if path is None:
            if self.config_path is None:
                raise ValueError("No project file set; pass a path or use Save As")
            if self.config_path.resolve() in protected:
                raise ValueError("Refusing to overwrite default configuration without an explicit path; use Save As")
        path = Path(path or self.config_path).resolve()
        cfg = self.to_cfg()
        for key in ("file", "mesh_file"):
            v = (cfg.get("hull") or {}).get(key)
            if v:
                try:
                    cfg["hull"][key] = Path(v).resolve().relative_to(path.resolve().parent).as_posix()
                except ValueError:
                    pass
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        self.config_path = path
        self.dirty = False
        self.add_recent(path)
        self.changed.emit("project")
        self.message.emit(f"project saved: {path}")
        return path

    def open(self, path: str | Path, load_hull: bool = True) -> None:
        path = Path(path)
        with open(path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        if not isinstance(cfg, dict) or "hull" not in cfg:
            raise ValueError(f"{path} is not a hull resistance project file")
        defaults = _load_default_config(self.root)
        self.cfg = _merge_defaults(defaults, cfg)
        self.config_path = path
        self.trim_deg = float((self.cfg.get("waterline", {}) or {}).get("trim_deg", 0.0) or 0.0)
        self.hull = None
        self.full = self.full_untrimmed = None
        self.hyd = None
        self.bois = []
        self.hull_groups = {}
        self.params = None
        self.dirty = False
        self.add_recent(path)
        hull_file = self.cfg["hull"].get("file")
        if load_hull and hull_file:
            hp = Path(hull_file)
            if not hp.is_absolute():
                hp = (path.parent / hp) if (path.parent / hp).exists() else (self.root / hp)
            if hp.exists():
                self.load_hull(hp, preserve_config=True)
                self._restore_hull_groups((self.cfg.get("boundaries") or {}).get("hull_face_groups"))
                self.dirty = False
            else:
                self.message.emit(f"hull file not found: {hull_file}")
        if self.hull is None:
            self.changed.emit("hull")
        self.changed.emit("config")
        self.changed.emit("project")
        self.message.emit(f"project opened: {path}")

    def new(self) -> None:
        self.cfg = _load_default_config(self.root)
        self.config_path = None
        self.trim_deg = 0.0
        self.hull = None
        self.full = self.full_untrimmed = None
        self.hyd = None
        self.bois = []
        self.hull_groups = {}
        self.params = None
        self.dirty = False
        for what in ("hull", "waterline", "domain", "bois", "boundaries", "propeller", "sweep", "config", "project"):
            self.changed.emit(what)
        self.message.emit(f"new project (defaults from {_default_config_path(self.root).name})")

    def recent(self) -> List[str]:
        raw = self.settings.value("recent_projects", [])
        if isinstance(raw, str):
            raw = [raw]
        return [p for p in (raw or []) if Path(p).exists()]

    def add_recent(self, path: Path) -> None:
        import os

        target = str(Path(path).resolve())
        target_norm = os.path.normcase(os.path.normpath(target))
        items = [target] + [
            p for p in self.recent() if os.path.normcase(os.path.normpath(str(Path(p).resolve()))) != target_norm
        ]
        self.settings.setValue("recent_projects", items[:MAX_RECENT])
