"""GUI project state subpackage: re-exports ``Project``, sync mixins, and config-default helpers."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

import numpy as np

from .defaults import MAX_RECENT, ROOT, _default_config_path, _load_default_config, _merge_defaults
from .domain_sync import DomainSyncMixin
from .hydro_sync import HydroSyncMixin
from .project import Project as _BaseProject


class Project(_BaseProject):
    """Enhanced ``Project`` supporting off-centerline ``y_mid`` offsets, submerged vehicles (``z_wl >= top_z``),
    static bollard (``V_S = 0``), and collision-free ``runs/<slug>`` workspace isolation across raw hull imports.
    """

    @property
    def offset(self) -> np.ndarray:
        """``p_model = p_cfd + offset`` (includes transverse symmetry-plane ``y_mid`` when non-zero)."""
        y_mid = float(getattr(self.hyd, "y_mid", 0.0) or 0.0) if self.hyd is not None else 0.0
        return np.array([self.x_mid, y_mid, self.z_wl])

    @property
    def T(self) -> float:
        if self.hyd is not None:
            t_hyd = float(getattr(self.hyd, "T", 0.0) or 0.0)
            if t_hyd > 0.0:
                return t_hyd
        if self.full is not None and self.z_wl >= self.top_z:
            return max(float(self.top_z - self.keel_z), 1e-4)
        return super().T

    def wave_speed(self) -> float:
        ws = float(super().wave_speed())
        if ws <= 1e-4:
            return 0.08 * float(np.sqrt(max(float(self.g) * max(float(self.L), 0.1), 1e-4)))
        return ws

    def _is_submerged_allowed(self, z_candidate: Optional[float] = None) -> bool:
        h_cfg = self.cfg.get("hull") or {}
        wl_cfg = self.cfg.get("waterline") or {}
        if bool(h_cfg.get("submerged_mode")) or str(h_cfg.get("topology") or "").lower() == "submerged":
            return True
        if bool(wl_cfg.get("submerged_mode")):
            return True
        if z_candidate is not None and self.full is not None:
            span = max(self.top_z - self.keel_z, 1e-6)
            if float(z_candidate) >= self.top_z + 0.05 * span and str(wl_cfg.get("mode") or "") == "waterline_z":
                return True
        return False

    def set_waterline_z(self, z: float, final: bool = True, anchor: bool = True, *, keep_mode: bool = False) -> None:
        if self.full is not None and self._is_submerged_allowed(z):
            span = max(self.top_z - self.keel_z, 1e-4)
            lo = self.keel_z + 1e-3 * span
            hi = self.top_z + max(1000.0, 100.0 * span)
            self.z_wl = float(np.clip(z, lo, hi))
            if final:
                self._recompute_hydro()
                if anchor:
                    self._set_wl_anchor()
                self.dirty = True
                self.changed.emit("waterline")
                self.changed.emit("domain")
            return
        super().set_waterline_z(z, final=final, anchor=anchor, keep_mode=keep_mode)

    def _new_hull_defaults(self, prev_L: Optional[float]) -> None:
        old_before = str(self.cfg.get("project_name") or "")
        wd_before = str(self.cfg.get("work_dir") or "")
        super()._new_hull_defaults(prev_L)
        if self.hull is not None:
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(self.hull.path).stem).strip("_")
            if stem and "wigley" not in stem.lower():
                self.cfg["project_name"] = stem
                wd_cur = str(self.cfg.get("work_dir") or "")
                wd_name = Path(wd_cur).name if wd_cur else ""
                if not wd_cur or wd_name in ("", "hull", "wigley_demo", old_before) or wd_cur == wd_before:
                    base_parent = Path(wd_cur).parent if (wd_cur and Path(wd_cur).parent != Path(".")) else Path("runs")
                    self.cfg["work_dir"] = (base_parent / stem).as_posix()
                self.changed.emit("project")


__all__ = [
    "Project",
    "_merge_defaults",
    "_default_config_path",
    "_load_default_config",
    "HydroSyncMixin",
    "DomainSyncMixin",
    "MAX_RECENT",
    "ROOT",
]
