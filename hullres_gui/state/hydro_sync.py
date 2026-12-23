"""Hull loading, attitude, waterline, scale/water properties, hydrostatics, stability, and Holtrop."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from hullres import hydrostatics as hydro
from hullres import naval_arch as na
from hullres import stability as stab_mod
from hullres import tank

from ..cad import load_hull as _load_cad_hull


class HydroSyncMixin:
    """Mixin on ``Project`` managing hull loading, attitude, waterline, stability, and Holtrop curves."""

    # ------------------------------------------------------------------ hull
    def load_hull(self, path: str | Path, *, preserve_config: bool = False) -> None:
        path = Path(path)
        reload = self.hull is not None and Path(self.hull.path).resolve() == path.resolve()
        prev = self.cfg["hull"].get("file")
        if prev:
            pp = Path(str(prev))
            prev_path = pp if pp.is_absolute() else (
                (self.base_dir / pp) if ((self.base_dir / pp).exists() or not (self.root / pp).exists()) else (self.root / pp)
            )
        else:
            prev_path = None
        new_hull = False if preserve_config else (not reload and not (prev_path is not None and prev_path.resolve() == path.resolve()))
        live_bois = [b.to_dict() for b in self.bois] if reload and self.bois else None
        live_groups = {g: list(v) for g, v in self.hull_groups.items()} if reload else {}
        n_faces_before = self.hull.n_faces if reload else None
        read_as = tuple(self.cfg["hull"].get(k) for k in ("units_scale", "cad_units_scale", "up_axis", "scale_ratio"))
        anchor_vol = (getattr(self, "_wl_anchor", None) or {}).get("volume")
        keep_vol = ((anchor_vol or self.hyd.VOLM) if (reload and self.hyd is not None and getattr(self, "_read_as", None) == read_as)
                    else None)
        prev_L = self.L if (self.hull is not None and self.hyd is not None) else None
        prev_ratio = (self.draft / max(self.top_z - self.keel_z, 1e-12)) if (self.hull is not None and self.full is not None) else None
        self.hull = _load_cad_hull(path, self.cfg["hull"])
        self._read_as = read_as
        self._features_cache = None
        if new_hull and isinstance(self.cfg.get("stability"), dict):
            self.cfg["stability"].update({"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None})
        self.cfg["hull"]["file"] = str(path)
        self.cfg["hull"]["mesh_file"] = str(path) if self.hull.kind == "mesh" else None
        self._rebuild_full()
        self.hull_groups = live_groups if (reload and self.hull.n_faces == n_faces_before) else {}
        wl = self.cfg.get("waterline", {}) or {}
        z = None
        if keep_vol:
            try:
                z = hydro.find_waterline(self.full, volume_m3=keep_vol)
            except Exception:
                z = None
        if z is None and new_hull:
            z = self._new_hull_waterline(wl, prev_ratio)
        if z is None:
            try:
                z = hydro.find_waterline(self.full, draft=wl.get("draft"), displacement_t=wl.get("displacement_t"),
                                         volume_m3=wl.get("volume_m3"), waterline_z=wl.get("waterline_z"), rho=self.rho)
            except Exception:
                z = self.keel_z + 0.55 * (self.top_z - self.keel_z)
        self.z_wl = float(np.clip(z, self.keel_z + 1e-3 * (self.top_z - self.keel_z), self.top_z - 1e-3 * (self.top_z - self.keel_z)))
        self._recompute_hydro()
        self._set_wl_anchor(keep_vol)
        if not keep_vol and wl.get("draft_ap") is not None and wl.get("draft_fp") is not None:
            self.set_draughts_ap_fp(float(wl["draft_ap"]), float(wl["draft_fp"]), wl.get("lpp"), emit=False)
        if new_hull:
            self._new_hull_defaults(prev_L)
        if live_bois:
            self.cfg["domain"]["bois"] = live_bois
        self.reset_bois(keep_custom=bool(self.cfg["domain"].get("bois")))
        if new_hull and self.auto_groups_on():
            self.auto_assign_faces()
        for n in self.hull.notes:
            self.message.emit(n)
        for what in ("hull", "waterline", "domain", "bois", "boundaries", "propeller", "sweep"):
            self.changed.emit(what)

    def _new_hull_waterline(self, wl: dict, prev_ratio: Optional[float]) -> Optional[float]:
        """Start a different hull at the previous hull's depth fraction (or 50%), never another hull's absolute draught."""
        depth = self.top_z - self.keel_z
        if depth <= 0:
            return None
        r = prev_ratio if (prev_ratio is not None and 0.1 < prev_ratio < 0.9) else 0.5
        self.message.emit(f"new hull: waterline at {100 * r:.0f} % of its depth (draught {r * depth:.4g} m); set the draught or the "
                          "displacement of your loading condition on the Waterline page")
        return self.keel_z + r * depth

    def _new_hull_defaults(self, prev_L: Optional[float]) -> None:
        """Keep Froude number across hull switches while resetting previous hull's BOIs and propeller overrides."""
        L = self.L
        if prev_L and L > 0 and abs(L / prev_L - 1.0) > 1e-6:
            k = (L / prev_L) ** 0.5
            sp = self.cfg.get("speed") or {}
            for key in ("speed_ms", "speed_knots"):
                if sp.get(key) is not None:
                    sp[key] = float(sp[key]) * k
            sw = self.cfg.get("sweep") or {}
            if str(sw.get("unit", "m/s")).lower() in ("m/s", "ms", "kn", "knots"):
                for key in ("speed_min", "speed_max"):
                    if sw.get(key) is not None:
                        sw[key] = float(sw[key]) * k
                if sw.get("speeds"):
                    sw["speeds"] = [float(v) * k for v in sw["speeds"]]
            self.message.emit(f"new hull: speed and sweep scaled by (L/L_before)^0.5 = {k:.4g} to keep the Froude number (Fn {self.froude:.3g})")
        elif not prev_L and L > 0 and not (0.05 <= self.froude <= 0.8):
            self.message.emit(f"new hull: the project's speed {self.speed_ms:.4g} m/s is Fn {self.froude:.3g} for this hull: set the speed on the Waterline page")
        if not isinstance(self.cfg.get("boundaries"), dict):
            self.cfg["boundaries"] = {}
        self.cfg["boundaries"]["auto_groups"] = True
        old = str(self.cfg.get("project_name") or "")
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(self.hull.path).stem).strip("_")
        if stem and old in ("", "hull", "wigley_demo") and "wigley" not in stem.lower():
            self.cfg["project_name"] = stem
            wd = str(self.cfg.get("work_dir") or "")
            if old and Path(wd).name == old:
                self.cfg["work_dir"] = str(Path(wd).with_name(stem)).replace("\\", "/")
            self.message.emit(f"new hull: the project is now called '{stem}' (the mesh, case and report files carry this name)"
                              + (f"; outputs go to {self.cfg['work_dir']}" if old and Path(wd).name == old else ""))
            self.changed.emit("project")
        if (self.cfg.get("domain") or {}).get("bois"):
            self.cfg["domain"]["bois"] = None
            self.message.emit("new hull: bodies of influence rebuilt for this hull")
        p = self.propeller_cfg()
        if (any(p.get(k) is not None for k in ("x", "z", "diameter")) or str(p.get("placement") or "auto") != "auto"
                or abs(float(p.get("y") or 0.0)) > 0.0 or p.get("disks")):
            for k in ("x", "z", "diameter", "hub_diameter"):
                p[k] = None
            p["y"] = 0.0
            p.pop("disks", None)
            p["placement"] = "auto"
            self.message.emit("new hull: the propeller disk is placed from this hull's stern (placement auto)")

    def flip_length_axis(self) -> None:
        """Flip the hull's length axis so the opposite end faces the inflow."""
        ax = self.cfg["hull"].get("length_axis", "+x")
        self.cfg["hull"]["length_axis"] = ("-" if ax.startswith("+") else "+") + ax.lstrip("+-")
        self.dirty = True
        if self.hull is not None:
            self.load_hull(self.hull.path)
        self.message.emit(f"hull turned around: length_axis = {self.cfg['hull']['length_axis']} (bow now faces the inflow)")

    def _rebuild_full(self) -> None:
        full, sym = hydro.make_full_hull(self.hull.mesh)
        self.full_untrimmed = full
        self.symmetry = sym
        self._apply_attitude()

    def attitude_matrix(self) -> np.ndarray:
        """4x4 model-frame transform of the static attitude (trim, and heel/drift in a full domain)."""
        if self.full_untrimmed is None:
            return np.eye(4)
        heel, drift = (self.heel_deg, self.drift_deg) if self.full_domain else (0.0, 0.0)
        R = hydro.attitude_matrix(self.trim_deg, heel, drift)
        if np.allclose(R, np.eye(3)):
            return np.eye(4)
        pivot = 0.5 * (self.full_untrimmed.bounds[0] + self.full_untrimmed.bounds[1])
        Rt, Tm, Tp = np.eye(4), np.eye(4), np.eye(4)
        Rt[:3, :3] = R
        Tm[:3, 3] = -pivot
        Tp[:3, 3] = pivot
        return Tp @ Rt @ Tm

    def _apply_attitude(self) -> None:
        full = self.full_untrimmed.copy()
        M = self.attitude_matrix()
        if not np.allclose(M, np.eye(4)):
            full.apply_transform(M)
        self.full = full
        self._attitude_applied = np.array(M, dtype=float)

    def trim_matrix(self) -> np.ndarray:
        """Kept for the viewport: the 4x4 attitude transform."""
        return self.attitude_matrix()

    # ------------------------------------------------------------------ waterline / attitude
    def _recompute_hydro(self) -> None:
        if self.full is None:
            return
        try:
            self.hyd = hydro.hydrostatics_at(self.full, self.z_wl, self.rho, self.g)
            self.hyd_error = None
        except Exception as exc:
            self.hyd = None
            self.hyd_error = str(exc)

    def set_waterline_z(self, z: float, final: bool = True, anchor: bool = True, *, keep_mode: bool = False) -> None:
        lo = self.keel_z + 1e-3 * (self.top_z - self.keel_z)
        hi = self.top_z - 1e-3 * (self.top_z - self.keel_z)
        self.z_wl = float(np.clip(z, lo, hi))
        if final:
            self._recompute_hydro()
            if anchor:
                self._set_wl_anchor()
                if not keep_mode:
                    wl = self.cfg.setdefault("waterline", {})
                    wl["displacement_t"] = None
                    if wl.get("mode") == "displacement":
                        wl["mode"] = "draft"
                    elif wl.get("mode") == "waterline_z":
                        wl["mode"] = "z_wl"
            self.dirty = True
            self.changed.emit("waterline")
            self.changed.emit("domain")

    def _set_wl_anchor(self, volume: Optional[float] = None) -> None:
        """Record the user-set attitude, waterline, and volume so attitude round-trips stay exact."""
        M = getattr(self, "_attitude_applied", None)
        if self.hyd is None or M is None:
            self._wl_anchor = None
            return
        self._wl_anchor = {"M": np.array(M, dtype=float), "z": float(self.z_wl),
                           "volume": float(volume if volume is not None else self.hyd.VOLM)}

    def _float_at(self, volume: float, awp: Optional[float] = None) -> float:
        """Find the waterline displacing ``volume`` via secant steps from AWP, falling back to bracketing."""
        full = self.full
        keel, top = float(full.bounds[0, 2]), float(full.bounds[1, 2])
        h = top - keel
        lo, hi = keel + 1e-4 * h, top - 1e-4 * h
        tol = 1e-10 * volume
        try:
            z0 = float(np.clip(self.z_wl, lo, hi))
            f0 = hydro.submerged_volume(full, z0) - volume
            if abs(f0) <= tol:
                return z0
            if not awp or awp <= 0:
                raise ValueError("no waterplane area")
            z1 = z0 - f0 / awp
            for _ in range(8):
                if not lo < z1 < hi:
                    raise ValueError("outside the hull")
                f1 = hydro.submerged_volume(full, z1) - volume
                if abs(f1) <= tol:
                    return z1
                if f1 == f0:
                    raise ValueError("no change")
                z0, f0, z1 = z1, f1, z1 - f1 * (z1 - z0) / (f1 - f0)
        except Exception:
            pass
        return hydro.find_waterline(full, volume_m3=volume)

    def _leave_ap_fp(self) -> None:
        wl = self.cfg.setdefault("waterline", {})
        for k in ("draft_ap", "draft_fp"):
            wl[k] = None
        if wl.get("mode") == "ap_fp":
            wl["mode"] = "draft"

    @property
    def ap_fp(self) -> Optional[tuple]:
        """(draught at AP, draught at FP, lpp) while the waterline is given that way, else None."""
        wl = self.cfg.get("waterline") or {}
        if wl.get("draft_ap") is None or wl.get("draft_fp") is None:
            return None
        return float(wl["draft_ap"]), float(wl["draft_fp"]), wl.get("lpp")

    def set_draft(self, draft: float) -> None:
        self._leave_ap_fp()
        wl = self.cfg.setdefault("waterline", {})
        wl["displacement_t"] = None
        if wl.get("mode") == "displacement":
            wl["mode"] = "draft"
        keep_z_wl = wl.get("mode") in ("z_wl", "waterline_z")
        if keep_z_wl:
            wl["mode"] = "z_wl"
        self.set_waterline_z(self.keel_z + draft, keep_mode=keep_z_wl)

    def set_displacement(self, tonnes: float) -> bool:
        try:
            z = hydro.find_waterline(self.full, displacement_t=tonnes, rho=self.rho)
        except ValueError as exc:
            self.message.emit(str(exc))
            return False
        self._leave_ap_fp()
        wl = self.cfg.setdefault("waterline", {})
        wl["displacement_t"] = float(tonnes)
        if wl.get("mode") is not None:
            wl["mode"] = "displacement"
        self.set_waterline_z(z, keep_mode=True)
        return True

    def set_trim(self, deg: float) -> None:
        self._leave_ap_fp()
        self.trim_deg = float(deg)
        self._reapply_attitude()

    def set_draughts_ap_fp(self, t_ap: float, t_fp: float, lpp: Optional[float] = None, emit: bool = True) -> None:
        """Set trim and waterline from aft and forward perpendicular draughts."""
        wl = self.cfg.setdefault("waterline", {})
        if self.full_untrimmed is None:
            wl.update(draft_ap=float(t_ap), draft_fp=float(t_fp), lpp=lpp)
            return
        try:
            info = hydro.draughts_at_perpendiculars(self.full_untrimmed, float(t_ap), float(t_fp), self.rho, self.g, lpp=lpp)
        except ValueError as exc:
            self.message.emit(str(exc))
            return
        wl.update(draft_ap=float(t_ap), draft_fp=float(t_fp), lpp=lpp)
        self.trim_deg = float(info["trim_deg"])
        self._apply_attitude()
        pivot = 0.5 * (self.full_untrimmed.bounds[0] + self.full_untrimmed.bounds[1])
        self.z_wl = float(hydro.waterline_for_draughts(info, pivot, self.attitude_matrix()[:3, :3]))
        self._recompute_hydro()
        self._set_wl_anchor()
        self.dirty = True
        if emit:
            for what in ("hull", "waterline", "domain"):
                self.changed.emit(what)

    # ------------------------------------------------------------------ water and scale
    def set_water(self, **kw) -> None:
        """Fresh or sea water by temperature (type, temperature_c, table_file) or own values (density, viscosity)."""
        w = self.cfg.setdefault("fluids", {}).setdefault("water", {})
        w.update({k: v for k, v in kw.items() if k in ("type", "temperature_c", "table_file", "density", "viscosity")})
        tank.apply(self.cfg)
        self._recompute_hydro()
        self.touch("waterline")
        self.changed.emit("speed")

    @property
    def scale_ratio(self) -> float:
        return tank.scale_ratio(self.cfg)

    def set_scale_ratio(self, lam: float) -> None:
        """Rescale hull, draughts, CG, absolute propeller coordinates, custom BOIs, and model-scale speeds to 1/lam."""
        old, new = self.scale_ratio, float(lam)
        if not new > 0 or abs(new - old) <= 1e-12 * old:
            return
        f = old / new
        wl = self.cfg.setdefault("waterline", {})
        if self.hull is not None:
            wl["draft"] = float(self.draft) * f
            wl["waterline_z"] = wl["volume_m3"] = wl["displacement_t"] = None
        for sec, keys in (
            (wl, ("draft_ap", "draft_fp", "lpp")),
            (self.cfg.setdefault("stability", {}), ("lcg", "kg", "tcg", "tow_height")),
            (self.cfg.setdefault("propeller", {}), ("x", "y", "z", "diameter", "hub_diameter")),
        ):
            for k in keys:
                if sec.get(k) is not None:
                    sec[k] = float(sec[k]) * f
        sp = self.cfg.setdefault("speed", {})
        if str(sp.get("at_scale") or "model") != "ship":
            for k in ("speed_ms", "speed_knots"):
                if sp.get(k) is not None:
                    sp[k] = float(sp[k]) * f ** 0.5
            sw = self.cfg.setdefault("sweep", {})
            if bool(sw.get("enabled")) and str(sw.get("unit", "m/s")).lower() in ("m/s", "kn", "knots"):
                max_cap = 150.0 if str(sw.get("unit", "m/s")).lower() in ("kn", "knots") else 80.0
                for k in ("speed_min", "speed_max"):
                    if sw.get(k) is not None:
                        sw[k] = min(max_cap, max(0.01, float(sw[k]) * f ** 0.5))
                if sw.get("speeds"):
                    sw["speeds"] = [min(max_cap, max(0.01, float(v) * f ** 0.5)) for v in sw["speeds"]]
        for b in self.bois:
            if not getattr(b, "auto", False):
                b.center = [float(c) * f for c in b.center]
                b.size = [float(c) * f for c in b.size]
                b.size_mesh = float(b.size_mesh) * f
        self.cfg["domain"]["bois"] = [b.to_dict() for b in self.bois if not getattr(b, "auto", False)]
        self.cfg.setdefault("hull", {})["scale_ratio"] = new
        self.dirty = True
        if self.hull is not None:
            self.load_hull(self.hull.path)
        self.message.emit(f"scale ratio {old:g} -> {new:g}: the hull and the lengths of its condition are now 1/{new:g} of the ship")
        for what in ("hull", "speed", "sweep", "propeller", "config"):
            self.changed.emit(what)

    def set_heel_drift(self, heel: float, drift: float) -> None:
        self.cfg["hull"]["heel_deg"] = float(heel)
        self.cfg["hull"]["drift_deg"] = float(drift)
        self._reapply_attitude()

    def _reapply_attitude(self) -> None:
        if self.full_untrimmed is None:
            self.touch("hull")
            return
        draft = self.draft
        anchor = getattr(self, "_wl_anchor", None)
        vol = anchor["volume"] if anchor else (self.hyd.VOLM if self.hyd else None)
        awp = float(self.hyd.AWP) if self.hyd else None
        before = getattr(self, "_attitude_applied", None)
        self._apply_attitude()
        M = self._attitude_applied
        z = None
        if before is not None and np.allclose(before[2], M[2]):
            z = self.z_wl
        elif anchor is not None and np.allclose(anchor["M"], M):
            z = anchor["z"]
        elif vol:
            try:
                z = self._float_at(vol, awp)
            except Exception:
                z = None
        self.set_waterline_z(z if z is not None else self.keel_z + draft, anchor=False)
        self.touch("hull")

    # ------------------------------------------------------------------ hydrostatics, stability & Holtrop
    def hydro_summary(self) -> Dict[str, float]:
        if not self.hyd:
            return {}
        h = self.hyd
        V = self.speed_ms
        return {
            "LWL [m]": h.LWL, "BWL [m]": h.BWL, "T [m]": h.T, "LOA [m]": h.LOA, "Freeboard [m]": h.freeboard,
            "Volume [m³]": h.VOLM, "Displacement [t]": h.DISP / 1000.0, "WSA [m²]": h.WSA, "AWP [m²]": h.AWP, "AM [m²]": h.AM,
            "LCB [m fwd]": h.LCB, "LCB [% LWL]": h.LCB_pct, "KB [m]": h.VCB, "LCF [m]": h.LCF,
            "BMT [m]": h.BMT, "BML [m]": h.BML, "KMT [m]": h.KMT, "KML [m]": h.KML, "TPC [t/cm]": h.TPC, "MCT1cm [t·m/cm]": h.MCT1cm,
            "CB": h.CB, "CP": h.CP, "CM": h.CM, "CWP": h.CWP,
            "Speed [m/s]": V, "Speed [kn]": na.ms_to_knots(V), "Fn": self.froude, "Re": self.reynolds,
            "ITTC-57 Cf": na.ittc57_cf(self.reynolds) if self.reynolds > 0 else float("nan"),
        }

    def set_stability(self, key: str, value) -> None:
        """One stability input (lcg, kg, tcg, tow_height; None = automatic / not known)."""
        self.cfg.setdefault("stability", {})[key] = value
        self.touch("stability")

    def stability_rows(self):
        """Live GM and static attitude for the project's CG at this waterline; sets ``last_cg``."""
        self.last_cg = None
        if not self.hyd:
            return [], []
        hyd = self.hyd.as_dict()
        adj = None
        try:
            M = self.attitude_matrix()
            if self.full_untrimmed is not None and not np.allclose(M, np.eye(4)):
                lvl = self.full_untrimmed
                vref = float((getattr(self, "_wl_anchor", None) or {}).get("volume") or self.hyd.VOLM)
                hit = getattr(self, "_level_wl", None)
                if hit is not None and hit[0] is lvl and hit[1] == vref:
                    z_l, mid_l = hit[2]
                else:
                    z_l = hydro.find_waterline(lvl, volume_m3=vref)
                    sec = lvl.section(plane_origin=[0.0, 0.0, z_l], plane_normal=[0.0, 0.0, 1.0])
                    xs = np.asarray(sec.vertices)[:, 0] if sec is not None else np.asarray(lvl.vertices)[:, 0]
                    mid_l = 0.5 * (float(xs.min()) + float(xs.max()))
                    self._level_wl = (lvl, vref, (z_l, mid_l))
                adj = {"attitude_matrix_3x3": M[:3, :3].tolist(), "pivot_rotated_model_frame": [0.0, 0.0, 0.0],
                       "translate": (M[:3, 3] + np.array([-self.hyd.x_mid, 0.0, -self.z_wl])).tolist(),
                       "level_keel_z": float(lvl.bounds[0, 2]), "level_mid_x": mid_l}
        except Exception:
            adj = None
        cg = stab_mod.centre_of_gravity(stab_mod.inputs(self.cfg), hyd, adj)
        self.last_cg = cg
        st = stab_mod.static_stability(hyd, cg, float(self.trim_deg), float(self.cfg["hull"].get("heel_deg", 0.0) or 0.0))
        rows = [("KB [m]", st["KB"]), ("KM_T [m]", st["KM_T"]), ("KM_L [m]", st["KM_L"]),
                ("GM_T [m]", st["GM_T"] if st["GM_T"] is not None else "needs KG"),
                ("GM_L [m]", st["GM_L"] if st["GM_L"] is not None else "needs KG"),
                ("MCT1cm [t·m/cm]", st["MCT1cm"]), ("Trim at rest [deg, bow down +]", st["static_trim_deg"]),
                ("Heel at rest [deg, stbd down +]", st["static_heel_deg"] if st["static_heel_deg"] is not None else "—"),
                ("Moment centre, CFD frame [m]", ", ".join(f"{c:+.4g}" for c in stab_mod.moment_centre(cg)))]
        return rows, list(st["warnings"])

    def holtrop_curve(self, v_min_kn: float, v_max_kn: float, n: int = 25):
        """Holtrop-Mennen R_T and P_E over a speed range."""
        if not self.hyd:
            return None
        h = self.hyd
        try:
            feats = self.features()
        except Exception:
            feats = None
        hm_in = na.holtrop_input(h, feats, self.cfg.get("holtrop"), self.rho, self.mu, self.g)
        ca = bool(self.cfg.get("holtrop", {}).get("include_correlation_allowance", True))
        vs = np.linspace(max(v_min_kn, 0.05), v_max_kn, n)
        rows = []
        for vk in vs:
            r = na.holtrop_resistance(hm_in, na.knots_to_ms(vk), include_correlation_allowance=ca)
            rows.append((vk, r.R_T, r.P_E, r.C_T, na.froude_number(na.knots_to_ms(vk), h.LWL, self.g)))
        return np.array(rows)
