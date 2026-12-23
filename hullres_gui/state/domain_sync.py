"""Symmetry, domain extents, BOI CRUD, boundaries/face-groups, propeller arrangement, sweeps, and mesh sizing."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from hullres import arrangement as arr_mod
from hullres import autosize as az
from hullres import bois as boi_mod
from hullres import boundaries as bnd
from hullres import features as feat
from hullres import hydrostatics as hydro
from hullres import naval_arch as na
from hullres import sweep as sweep_mod
from hullres import yplus as yp_mod
from hullres.wake import PropellerDisk


class DomainSyncMixin:
    """Mixin on ``Project`` managing domain extents, BOIs, boundaries, propellers, sweeps, and mesh parameters."""

    # ------------------------------------------------------------------ symmetry & domain
    def set_symmetry(self, mode: str) -> None:
        """'half', 'full' or 'auto' (chosen from the hull and the flow, hullres.tank.resolve_symmetry)."""
        m = str(mode).lower()
        choice = "full" if m.startswith("full") else ("auto" if m.startswith("auto") else "half")
        before = self.symmetry_mode
        self.cfg["domain"]["symmetry"] = choice
        mode = self.symmetry_mode
        if mode == before:
            self.touch("domain")
            return
        if mode == "half":
            self.cfg["hull"]["heel_deg"] = 0.0
            self.cfg["hull"]["drift_deg"] = 0.0
            self.cfg["mesh"]["midplane_finer"] = getattr(self, "_midplane_finer_before_full", True)
        if mode == "full":
            self._midplane_finer_before_full = bool(self.cfg["mesh"].get("midplane_finer", True))
            self.cfg["mesh"]["midplane_finer"] = False
        if self.full_untrimmed is not None:
            self._reapply_attitude()
        if not self.bois:
            self.reset_bois()
        else:
            for b in self.bois:
                if b.name == "boi_wake" and b.shape == "box":
                    y0, y1 = b.center[1] - 0.5 * b.size[1], b.center[1] + 0.5 * b.size[1]
                    y1 = max(abs(y0), abs(y1))
                    y0 = -y1 if mode == "full" else -0.05 * self.L
                    b.center[1], b.size[1] = 0.5 * (y0 + y1), y1 - y0
        self.message.emit(f"domain symmetry: {mode}" + (" (both sides meshed, heel/drift available)" if mode == "full" else " (symmetry midplane at y = 0)"))
        for what in ("domain", "bois", "boundaries", "hull"):
            self.changed.emit(what)
        self.dirty = True

    def _auto_size(self) -> bool:
        ms = self.cfg.get("mesh") or {}
        return bool(ms.get("auto_size", True)) and bool(ms.get("scale_with_length", True))

    def _speed_range(self):
        try:
            vs = [float(v) for v in (self.sweep_speeds() or [])] + [float(self.speed_ms), float(self.sizing_speed())]
        except Exception:
            vs = [float(self.speed_ms)]
        return min(vs), max(vs)

    def domain_cfd(self) -> dict:
        """Domain box in the CFD frame via ``hullres.autosize.domain_extents``."""
        dom = self.cfg["domain"]
        L, T = self.L, self.T
        if self.full is not None and self.hyd is not None:
            b = self.full.bounds
            ox, oz = float(self.hyd.x_mid), float(self.z_wl)
            bounds = [[float(b[0, 0]) - ox, float(b[0, 1]), float(b[0, 2]) - oz], [float(b[1, 0]) - ox, float(b[1, 1]), float(b[1, 2]) - oz]]
        else:
            bounds = [[-0.5 * L, 0.0, -T], [0.5 * L, 0.0, T]]
        ms = self.cfg.get("mesh") or {}
        scale = L / float(ms.get("reference_length", 3.014)) if ms.get("scale_with_length", True) else 1.0
        face = float(ms.get("face_size_ship", 0.01)) * scale * float(ms.get("size_factor", 1.0) or 1.0)
        out, why = az.domain_extents(dom, L, T, bounds, self._speed_range()[1], self.g, face=face, symmetry=self.symmetry_mode, auto=self._auto_size(),
                                     beach=(self.cfg.get("solver") or {}).get("numerical_beach") or {})
        out["symmetry"] = self.symmetry_mode
        out["derivation"] = why
        return out

    def domain_model(self) -> dict:
        d = self.domain_cfd()
        ox, _, oz = self.offset
        return {"x_min": d["x_in"] + ox, "x_max": d["x_out"] + ox, "y_min": d["y_min"], "y_max": d["y_max"],
                "z_min": d["z_bottom"] + oz, "z_max": d["z_top"] + oz, "z_fs": oz}

    def side_names(self) -> Dict[str, str]:
        return bnd.side_names(self.symmetry_mode)

    def set_domain_ratio(self, key: str, value: float) -> None:
        self.cfg["domain"][key] = float(value)
        self.touch("domain")

    # ------------------------------------------------------------------ BOIs
    def boi_size_default(self) -> float:
        ms = self.cfg["mesh"]
        scale = self.L / float(ms.get("reference_length", 3.014)) if ms.get("scale_with_length", True) else 1.0
        base = float(ms["boi_size"]) * scale
        if not self._auto_size():
            return base
        return az.boi_size(base, self.wave_speed(), self.g, float(ms.get("cells_per_wavelength", az.N_LAMBDA)))[0]

    def wave_speed(self) -> float:
        lo, hi = self._speed_range()
        return sweep_mod.wave_speed(self.cfg, lo, hi)

    def _default_boi(self) -> boi_mod.BOI:
        d = self.domain_cfd()
        return boi_mod.default_box(self.cfg["domain"], self.L, self.T, d["x_in"], d["x_out"], self.boi_size_default(), full=self.full_domain)

    def refresh_auto_bois(self) -> None:
        if self.full is None or not self.bois:
            return
        fresh = self._default_boi()
        changed = False
        for i, b in enumerate(self.bois):
            if getattr(b, "auto", False) and b.name == fresh.name:
                if (b.center, b.size, b.size_mesh) != (fresh.center, fresh.size, fresh.size_mesh):
                    self.bois[i] = fresh
                    changed = True
        if changed:
            self.changed.emit("bois")

    def reset_bois(self, keep_custom: bool = False) -> None:
        if keep_custom and self.cfg["domain"].get("bois"):
            self.bois = [boi_mod.BOI.from_dict(b) for b in self.cfg["domain"]["bois"]]
        else:
            self.bois = [self._default_boi()]
            self.cfg["domain"]["bois"] = None
        self.boi_selected = self.bois[0].name if self.bois else None
        self.changed.emit("bois")

    def add_boi(self, shape: str) -> boi_mod.BOI:
        L, T = self.L, self.T
        n = 1
        while any(b.name == f"boi_{shape}_{n}" for b in self.bois):
            n += 1
        x_stern = self.hyd.x_stern - self.x_mid if self.hyd else 0.5 * L
        size = self.boi_size_default()
        if shape == "box":
            b = boi_mod.BOI(name=f"boi_box_{n}", shape="box", center=[0.0, 0.0, 0.0], size=[1.15 * L, 0.5 * L, 2.2 * T], size_mesh=0.5 * size)
        elif shape == "cylinder":
            b = boi_mod.BOI(name=f"boi_cylinder_{n}", shape="cylinder", center=[-0.5 * L, 0.0, 0.0], radius=0.08 * L, height=2.0 * T, axis="z", size_mesh=0.4 * size)
        else:
            b = boi_mod.BOI(name=f"boi_wedge_{n}", shape="wedge", apex=[x_stern, 0.0], length=1.0 * L, z_range=[-0.6 * T, 0.6 * T], size_mesh=1.5 * size)
        self.bois.append(b)
        self.boi_selected = b.name
        self.touch("bois")
        return b

    def remove_boi(self, name: str) -> None:
        self.bois = [b for b in self.bois if b.name != name]
        if self.boi_selected == name:
            self.boi_selected = self.bois[0].name if self.bois else None
        self.touch("bois")

    def duplicate_boi(self, name: str) -> None:
        src = self.get_boi(name)
        if src is None:
            return
        b = boi_mod.BOI.from_dict(src.to_dict())
        n = 2
        while any(x.name == f"{src.name}_{n}" for x in self.bois):
            n += 1
        b.name = f"{src.name}_{n}"
        self.bois.append(b)
        self.boi_selected = b.name
        self.touch("bois")

    def get_boi(self, name: str) -> Optional[boi_mod.BOI]:
        return next((b for b in self.bois if b.name == name), None)

    def rename_boi(self, old: str, new: str) -> None:
        new = new.strip().replace(" ", "_")
        if not new.startswith("boi"):
            new = "boi_" + new
        if any(b.name == new for b in self.bois):
            self.message.emit(f"BOI name {new} already exists")
            return
        b = self.get_boi(old)
        if b:
            b.name = new
            if self.boi_selected == old:
                self.boi_selected = new
            self.touch("bois")

    # ------------------------------------------------------------------ boundaries
    def boundary_types(self) -> Dict[str, str]:
        return bnd.resolve_types(self.cfg)

    def set_boundary_type(self, name: str, typ: str) -> None:
        if not isinstance(self.cfg.get("boundaries"), dict):
            self.cfg["boundaries"] = {}
        if not isinstance(self.cfg["boundaries"].get("types"), dict):
            self.cfg["boundaries"]["types"] = {}
        if typ == bnd.DEFAULT_TYPES.get(name):
            self.cfg["boundaries"]["types"].pop(name, None)
        else:
            self.cfg["boundaries"]["types"][name] = typ
        self.touch("boundaries")

    def face_group(self, index: int) -> str:
        for g, idx in self.hull_groups.items():
            if index in idx:
                return g
        return "ship"

    def set_face_group(self, index: int, group: str) -> None:
        for idx in self.hull_groups.values():
            if index in idx:
                idx.remove(index)
        group = group.strip().replace(" ", "_")
        if group and group != "ship":
            self.hull_groups.setdefault(group, []).append(index)
        self.hull_groups = {g: v for g, v in self.hull_groups.items() if v}
        self.touch("boundaries")

    FACE_ROLES = {
        "ship": "hull surface",
        "transom": "transom: flat, facing aft, at the stern",
        "deck": "deck: facing up, at the top of the hull",
        "centre plane": "centre plane of a half hull: it lies in the symmetry plane and is not a wall",
    }

    def auto_groups_on(self) -> bool:
        b = self.cfg.get("boundaries")
        return bool(b.get("auto_groups", False)) if isinstance(b, dict) else False

    def detect_face_roles(self) -> Dict[int, str]:
        """Classify each CAD face into 'transom', 'deck', 'centre plane', or 'ship'."""
        out: Dict[int, str] = {}
        if not self.hull or not self.hull.faces:
            return out
        M = self.trim_matrix()
        R = M[:3, :3]
        data = []
        for f in self.hull.faces:
            P = (R @ np.asarray(f.points, dtype=float).T).T + M[:3, 3]
            tri = np.asarray(f.triangles, dtype=int)
            if len(tri) == 0 or len(P) < 3:
                data.append(None)
                continue
            n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
            tot = float(np.linalg.norm(n, axis=1).sum())
            data.append(None if tot <= 0 else {
                "P": P, "lo": P.min(axis=0), "hi": P.max(axis=0),
                "nx": float(np.abs(n[:, 0]).sum() / tot),
                "ny": float(np.abs(n[:, 1]).sum() / tot),
                "nz": float(np.abs(n[:, 2]).sum() / tot),
            })
        pts = [d["P"] for d in data if d is not None]
        if not pts:
            return out
        allp = np.vstack(pts)
        lo, hi = allp.min(axis=0), allp.max(axis=0)
        L, depth = max(float(hi[0] - lo[0]), 1e-9), max(float(hi[2] - lo[2]), 1e-9)
        half = float(hi[1]) <= 1e-3 * L or float(lo[1]) >= -1e-3 * L
        for f, d in zip(self.hull.faces, data):
            role = "ship"
            if d is not None:
                if half and d["ny"] > 0.95 and max(abs(d["lo"][1]), abs(d["hi"][1])) < 1e-3 * L:
                    role = "centre plane"
                elif d["nx"] > 0.9 and (d["hi"][0] - d["lo"][0]) < 0.02 * L and d["hi"][0] > hi[0] - 0.02 * L:
                    role = "transom"
                elif d["nz"] > 0.9 and (d["hi"][2] - d["lo"][2]) < 0.05 * depth and d["lo"][2] > hi[2] - 0.05 * depth:
                    role = "deck"
            out[f.index] = role
        return out

    def auto_assign_faces(self, announce: bool = True) -> Dict[str, List[int]]:
        """Assign 'transom' and 'deck' CAD faces to named wall groups."""
        roles = self.detect_face_roles()
        self.face_roles = roles
        groups: Dict[str, List[int]] = {}
        for idx, role in roles.items():
            if role in ("transom", "deck"):
                groups.setdefault(role, []).append(idx)
        self.hull_groups = groups
        if announce:
            if len(roles) <= 1:
                self.message.emit("hull faces: the file has no separate faces to assign (a mesh file is one surface); the whole hull is the wall 'ship'")
            else:
                n_ship = sum(1 for r in roles.values() if r == "ship")
                parts = [f"{len(v)} {g}" for g, v in groups.items()] + [f"{n_ship} hull surface"]
                cp = sum(1 for r in roles.values() if r == "centre plane")
                self.message.emit("hull faces assigned from their place and direction: " + ", ".join(parts)
                                  + (f", {cp} on the centre plane (not a wall)" if cp else "") + ": check them on the Boundaries page")
        self.touch("boundaries")
        return groups

    def face_role(self, index: int) -> str:
        roles = getattr(self, "face_roles", None)
        if roles is None or (self.hull is not None and len(roles) != len(self.hull.faces)):
            roles = self.face_roles = self.detect_face_roles()
        return roles.get(index, "ship")

    def hull_group_centroids_cfd(self) -> Dict[str, List[List[float]]]:
        """Grouped hull faces in the CFD frame: centroid + bbox min + bbox max (9 floats per face)."""
        out = {}
        if not self.hull:
            return out
        M = self.trim_matrix()
        for g, idx in self.hull_groups.items():
            rows = []
            for i in idx:
                f = self.hull.faces[i]
                P = (M[:3, :3] @ np.asarray(f.points, dtype=float).T).T + M[:3, 3] - self.offset
                c = (M @ np.append(np.asarray(f.centroid, dtype=float), 1.0))[:3] - self.offset
                if not self.full_domain and c[1] < 0:
                    P[:, 1] *= -1.0
                    c[1] = -c[1]
                lo, hi = P.min(axis=0), P.max(axis=0)
                rows.append([float(v) for v in np.concatenate([c, lo, hi])])
            out[g] = rows
        return out

    def _restore_hull_groups(self, saved) -> None:
        """Re-attach saved CFD-frame face groups to freshly loaded hull faces by nearest centroid."""
        self.hull_groups = {}
        if not self.hull or not saved or not isinstance(saved, dict):
            return
        M = self.trim_matrix()
        cents = np.asarray([(M @ np.append(np.asarray(f.centroid, dtype=float), 1.0))[:3] - self.offset for f in self.hull.faces], dtype=float).reshape(-1, 3)
        if not self.full_domain:
            cents[:, 1] = np.abs(cents[:, 1])
        tol = 0.02 * max(float(self.L), 1e-9)
        lost = 0
        for name, rows in saved.items():
            arr = np.asarray(rows, dtype=float)
            if arr.size == 0:
                continue
            arr = arr.reshape(1, -1) if arr.ndim == 1 else arr.reshape(-1, arr.shape[-1])
            g = name[5:] if name.startswith("ship_") else name
            for row in arr:
                d = np.linalg.norm(cents - row[:3], axis=1)
                i = int(np.argmin(d))
                if d[i] < tol and i not in self.hull_groups.get(g, []):
                    self.hull_groups.setdefault(g, []).append(i)
                else:
                    lost += 1
        if self.hull_groups:
            self.changed.emit("boundaries")
        if lost:
            self.message.emit(f"{lost} saved hull face group entr{'y' if lost == 1 else 'ies'} matched no face of the loaded hull")

    # ------------------------------------------------------------------ propeller plane
    def propeller_cfg(self) -> dict:
        if not isinstance(self.cfg.get("propeller"), dict):
            self.cfg["propeller"] = {"enabled": False}
        return self.cfg["propeller"]

    def propeller_auto(self) -> bool:
        return feat.propeller_placement(self.propeller_cfg()) == "auto"

    def features(self) -> Optional[dict]:
        """Detected hull features in the CFD frame, cached per hull/waterline/speed."""
        if self.full is None or self.hyd is None:
            return None
        key = (id(self.full), round(float(self.z_wl), 12), round(float(self.speed_ms), 9))
        c = getattr(self, "_features_cache", None)
        if c is not None and c[0] == key:
            return c[1]
        try:
            wt = bool(self.full.is_watertight)
            f_nrm = np.asarray(self.full.face_normals, dtype=float)
            f_area = np.asarray(self.full.area_faces, dtype=float)
            shift = np.array([-float(self.hyd.x_mid), 0.0, -float(self.z_wl)], dtype=float)
            f_ctr = np.asarray(self.full.triangles_center, dtype=float) + shift
            m = self.full.copy()
            m.apply_translation(shift)
            f = feat.hull_features(
                m, V=self.speed_ms, nu=self.mu / self.rho, half_model=not self.full_domain,
                _watertight=wt, _centers=f_ctr, _normals=f_nrm, _areas=f_area,
            )
            f["_mesh"] = m
        except Exception as exc:
            self.message.emit(f"hull features not computed: {exc}")
            f = None
        self._features_cache = (key, f)
        return f

    def auto_propeller(self) -> Optional[dict]:
        f = self.features()
        if not f:
            return None
        c = getattr(self, "_auto_prop_cache", None)
        key = (id(f), tuple(sorted((k, str(v)) for k, v in self.propeller_cfg().items() if k in ("diameter_over_T", "z_over_T", "hub_ratio"))))
        if c is not None and c[0] == key:
            return c[1]
        try:
            d = feat.default_propeller(f["_mesh"], f, self.propeller_cfg())
        except Exception as exc:
            self.message.emit(f"automatic propeller placement failed: {exc}")
            d = None
        self._auto_prop_cache = (key, d)
        return d

    def propeller_arrangement(self, compute: bool = True):
        """Propeller arrangement as placed by ``hullres.arrangement.build``, cached on inputs."""
        p = self.propeller_cfg()
        if not p.get("enabled", False) or self.full is None:
            return None
        f = self.features()
        key = (id(f), round(float(self.L), 9), round(float(self.T), 9), json.dumps(p, sort_keys=True, default=str))
        c = getattr(self, "_arrangement_cache", None)
        if c is not None and c[0] == key:
            return c[1]
        if not compute:
            return None
        try:
            if arr_mod.kind(p) == "twin" and feat.propeller_placement(p) == "auto":
                self.message.emit("placing the twin propellers under the hull (a few seconds) ...")
            arr = arr_mod.build(self.cfg, self.L, self.T, B=(f or {}).get("B"), feats=f or None, hull=(f or {}).get("_mesh"),
                                log=lambda m: self.message.emit(m))
            if arr is not None and arr.n_propellers >= 2:
                s = max(arr.disks, key=lambda q: q.y)
                self.message.emit(f"twin propellers: shafts at y ±{s.y:.4g} m, D {s.diameter:.4g} m"
                                  + ("; no room under this stern, the pair is behind the hull" if (arr.room or {}).get("no_room_under_hull")
                                     else ", under the hull"))
        except Exception as exc:
            self.message.emit(f"propeller definition: {exc}")
            arr = None
        self._arrangement_cache = (key, arr)
        return arr

    def propeller_disks(self, compute: bool = True) -> List[PropellerDisk]:
        arr = self.propeller_arrangement(compute)
        if arr is None:
            return []
        return [PropellerDisk(x=d.x, z=d.z, diameter=d.diameter, hub_diameter=d.hub_diameter, y=d.y, name=d.name,
                              n_radial=int(d.n_radial), n_circ=int(d.n_circ)) for d in arr.disks]

    def propeller_disk(self) -> Optional[PropellerDisk]:
        disks = self.propeller_disks()
        return disks[0] if disks else None

    def set_propeller(self, **kw) -> None:
        p = self.propeller_cfg()
        p.update(kw)
        if any(kw.get(k) is not None for k in ("x", "z", "diameter")):
            p["placement"] = "absolute"
        if kw.get("x") is not None:
            p["x_over_L_from_fp"] = None
        if kw.get("z") is not None:
            p["z_over_T"] = p["z_over_L"] = None
        if kw.get("diameter") is not None:
            p["diameter_over_T"] = p["diameter_over_L"] = None
        self.touch("propeller")

    # ------------------------------------------------------------------ sweep / sizing / checks
    def sweep_cfg(self) -> dict:
        if not isinstance(self.cfg.get("sweep"), dict):
            self.cfg["sweep"] = {"enabled": False, "unit": "m/s", "speeds": [], "speed_min": 0.5, "speed_max": 2.0, "n_speeds": 5,
                                 "include_design_speed": True, "iterations_per_speed": None, "size_mesh_for_max_speed": True, "reuse_mesh": True}
        return self.cfg["sweep"]

    def sweep_speeds(self) -> List[float]:
        return [] if self.full is None else sweep_mod.speed_list(self.cfg, self.L, self.g, self.speed_ms)

    def sizing_speed(self) -> float:
        return self.speed_ms if self.full is None else sweep_mod.sizing_speed(self.cfg, self.L, self.g, self.speed_ms)

    def set_sweep(self, **kw) -> None:
        self.sweep_cfg().update(kw)
        self.touch("sweep")

    def prism_design(self) -> Optional[yp_mod.PrismDesign]:
        if self.full is None or self.speed_ms <= 0:
            return None
        try:
            speeds = self.sweep_speeds() or [self.speed_ms]
            d = yp_mod.design_from_config(self.cfg, self.sizing_speed(), self.L, self.rho, self.mu, sizing_speeds=speeds)
            hp = self.cfg["mesh"].get("hull_prisms", {}) or {}
            if hp.get("first_height"):
                d.first_height = float(hp["first_height"])
                d.target_yplus = yp_mod.yplus_for_first_height(d.first_height, self.sizing_speed(), self.L, self.rho, self.mu)
                d.total_thickness = na.prism_band_thickness(d.first_height, d.n_layers, d.growth)
            return d
        except Exception as exc:
            self.message.emit(f"prism calculator: {exc}")
            return None

    def compute_params(self, out_dir: Optional[Path] = None) -> dict:
        """Run the hydrostatics stage on the loaded hull and return hull_params."""
        if self.full is None:
            raise RuntimeError("load a hull first")
        if out_dir is None:
            if self._tmp_dir is None or not Path(self._tmp_dir.name).exists():
                self._tmp_dir = tempfile.TemporaryDirectory(prefix="hullres_gui_")
            out_dir = Path(self._tmp_dir.name)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stl = out_dir / "hull_full_model_frame.stl"
        self.full_untrimmed.copy().export(str(stl))
        cfg = self.to_cfg()
        cfg["hull"].update(units_scale=1.0, length_axis="-x", up_axis="+z")
        self.params = hydro.compute_parametric_setup(cfg, stl, out_dir, stability_curves=False)
        return self.params
