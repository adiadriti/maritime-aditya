"""
hydrostatics.py — computed parametric set-up of the water baseline.

Given a hull surface (STL/OBJ/PLY, or an STL tessellated from CAD by the
PyAnsys Geometry stage) this module:

1. maps the hull into the CFD frame (x along ship, bow toward -x, z up),
2. finds the design waterline from a draft, a displacement, or an explicit
   waterline height (even keel, optional static trim),
3. computes NAPA HYD-style hydrostatics at that waterline (T, DISP, VOLM, LCB,
   KB, LCF, WLA/AWP, WSA, BMT, BML, KMT, KML, TPC, MCT, CB, CP, CM, CWP, LWL, BWL),
4. derives the baseline *adjustment* — the rigid transform that puts the
   undisturbed free surface at z = 0 and midship at x = 0 — and the
   parametric domain/mesh/solver quantities every later stage consumes.

Only numpy/scipy/trimesh are needed, so this stage runs on a laptop without any
Ansys licence; it is also the stage a WDB engineer would re-run for every
loading condition.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import trimesh
    from scipy.optimize import brentq
except ImportError as exc:  # pragma: no cover
    raise ImportError("hydrostatics.py needs 'trimesh', 'scipy' and 'shapely': pip install trimesh scipy shapely rtree") from exc

from . import bois as boi_mod
from . import boundaries as bnd
from . import naval_arch as na

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------------------
# Hull frame mapping
# --------------------------------------------------------------------------------------
def _axis_vector(spec: str) -> np.ndarray:
    """'+x' -> [1,0,0], '-z' -> [0,0,-1]."""
    spec = spec.strip().lower()
    sign = -1.0 if spec.startswith("-") else 1.0
    axis = spec.lstrip("+-")
    v = np.zeros(3)
    v[AXIS_INDEX[axis]] = sign
    return v


def frame_rotation(length_axis: str = "+x", up_axis: str = "+z") -> np.ndarray:
    """Rotation matrix R such that  p_cfd = R @ p_model  maps the model's
    ``length_axis`` (pointing from stern to bow) onto -x (bow faces the inflow)
    and the model's ``up_axis`` onto +z.  The third axis follows from the
    right-hand rule so the transform is a proper rotation (no reflection)."""
    e_len = _axis_vector(length_axis)  # stern -> bow in model coordinates
    e_up = _axis_vector(up_axis)
    if abs(np.dot(e_len, e_up)) > 1e-9:
        raise ValueError("length_axis and up_axis must be orthogonal")
    # target: bow -> -x, up -> +z, starboard... y = z × x
    x_cfd_in_model = -e_len
    z_cfd_in_model = e_up
    y_cfd_in_model = np.cross(z_cfd_in_model, x_cfd_in_model)
    R = np.vstack([x_cfd_in_model, y_cfd_in_model, z_cfd_in_model])  # rows = cfd axes in model coords
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    return R


def rotation_matrix_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_matrix_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_matrix_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def attitude_matrix(trim_deg: float = 0.0, heel_deg: float = 0.0, drift_deg: float = 0.0) -> np.ndarray:
    """3x3 rotation of the static attitude in the CFD frame (bow -> -x, +y starboard, z up):
    trim bow-down positive (about y), heel starboard-down positive (about x), drift bow-to-
    starboard positive (about z); applied in that order about a common pivot.

    A right-handed rotation about +y by a positive angle lifts the -x end (the bow), so the
    documented bow-down convention needs the negative angle."""
    R = rotation_matrix_y(-math.radians(trim_deg))
    if abs(heel_deg) > 0:
        R = rotation_matrix_x(-math.radians(heel_deg)) @ R
    if abs(drift_deg) > 0:
        R = rotation_matrix_z(-math.radians(drift_deg)) @ R
    return R


def symmetry_mode(cfg: dict, mesh=None) -> str:
    """'half' or 'full' from domain.symmetry; 'auto' decides from the attitude, the propeller model and the hull
    (``mesh``, when given) — :func:`hullres.tank.resolve_symmetry`."""
    from . import tank

    return tank.resolve_symmetry(cfg, mesh)[0]


# --------------------------------------------------------------------------------------
# Mesh loading / healing
# --------------------------------------------------------------------------------------
def load_hull_mesh(
    path: str | Path,
    units_scale: float = 1.0,
    length_axis: str = "+x",
    up_axis: str = "+z",
) -> "trimesh.Trimesh":
    """Load a hull surface mesh and express it in the CFD frame (metres)."""
    mesh = trimesh.load(str(path), force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{path} did not load as a single triangle mesh")
    mesh = mesh.copy()
    mesh.apply_scale(units_scale)
    R = frame_rotation(length_axis, up_axis)
    T = np.eye(4)
    T[:3, :3] = R
    mesh.apply_transform(T)
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def classify_symmetry(mesh: "trimesh.Trimesh", tol_frac: float = 1e-3, symmetry_hint: Optional[str] = None) -> Dict[str, object]:
    """Decide whether the mesh is a full hull (including off-centerline shifted full hulls) or a half hull."""
    bounds = mesh.bounds
    y_min, y_max = bounds[0, 1], bounds[1, 1]
    length = bounds[1, 0] - bounds[0, 0]
    tol = tol_frac * max(length, 1e-9)
    try:
        from .cad_autoinfer import classify_symmetry_and_centerline

        sym_kind, y_sym_m, _notes = classify_symmetry_and_centerline(mesh, symmetry_hint=symmetry_hint)
        if sym_kind == "full":
            return {"kind": "full", "side": None, "tol": tol, "y_symmetry_m": float(y_sym_m)}
        if sym_kind == "half_port":
            return {"kind": "half", "side": "-y", "tol": tol, "y_symmetry_m": 0.0}
        return {"kind": "half", "side": "+y", "tol": tol, "y_symmetry_m": 0.0}
    except Exception:
        if y_min >= -tol and y_max > tol:
            return {"kind": "half", "side": "+y", "tol": tol, "y_symmetry_m": 0.0}
        if y_max <= tol and y_min < -tol:
            return {"kind": "half", "side": "-y", "tol": tol, "y_symmetry_m": 0.0}
        return {"kind": "full", "side": None, "tol": tol, "y_symmetry_m": 0.0}


def make_full_hull(mesh: "trimesh.Trimesh") -> Tuple["trimesh.Trimesh", Dict[str, object]]:
    """Return a closed full hull (both sides) for the hydrostatics, plus symmetry info."""
    info = classify_symmetry(mesh)
    if info["kind"] == "full":
        full = mesh.copy()
        from .hullcheck import is_sound, repair

        if not is_sound(full):                    # a hole, a pinch (two sides touching) or points a rounding step apart
            from .hullcheck import rebuild_symmetric

            fixed, notes = repair(full)
            if not is_sound(fixed):               # the two sides touch: a symmetric hull is rebuilt from its starboard half
                sym, why = rebuild_symmetric(full)
                if sym is not None:
                    fixed, notes = sym, why
            if is_sound(fixed) or (fixed.is_watertight and not full.is_watertight):
                full = fixed
                info["repaired"] = notes
                print(f"[hydro] the hull surface was repaired: {'; '.join(notes)}")
            elif not full.is_watertight:
                trimesh.repair.fill_holes(full)
        return full, info

    half = mesh.copy()
    if info["side"] == "-y":  # mirror onto +y so the CFD half-domain convention holds
        half.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
        half.invert()
    length = float(half.bounds[1, 0] - half.bounds[0, 0])
    src = half

    def _single_watertight(m) -> bool:
        return bool(m is not None and m.is_watertight and getattr(m, "body_count", 1) == 1)

    def mirrored(plane_tol: float, snap: bool):
        """The half without its centre-plane cap, joined to its mirror image."""
        h = src.copy()
        # Drop faces lying in the centre plane (the cap of a half solid): all three
        # vertices near y = 0 and a normal along +-y. In the snap loop, also catch
        # centre-plane caps up to 1e-3 * length off y = 0 so closed half solids never
        # stay as two disjoint bodies with internal centre-plane walls.
        cap_tol = max(plane_tol, 1e-3 * max(length, 1e-9)) if snap else plane_tol
        v = h.vertices[h.faces]  # (n,3,3)
        on_plane = np.all(np.abs(v[:, :, 1]) < cap_tol, axis=1) & (np.abs(h.face_normals[:, 1]) > 0.99)
        if on_plane.any():
            h.update_faces(~on_plane)
            h.remove_unreferenced_vertices()
        if snap:
            # the edge the cap left open follows the fitted side surface of a sewn CAD solid, off y = 0 by its
            # tolerance: put exactly those vertices on the plane (the hull surface near the stem, which also comes
            # close to the plane, is not touched)
            from trimesh.grouping import group_rows

            es = h.edges_sorted
            open_v = np.unique(es[group_rows(es, require_count=1)])
            vv = np.asarray(h.vertices).copy()
            sel = open_v[np.abs(vv[open_v, 1]) < max(10.0 * plane_tol, cap_tol)]
            vv[sel, 1] = 0.0
            h.vertices = vv
            # a face left with all three vertices on the plane (a sliver along the keel line) would coincide
            # with its own mirror image and leave edges shared by four faces: it encloses nothing, drop it
            flat = np.all(h.vertices[h.faces][:, :, 1] == 0.0, axis=1)
            if flat.any():
                h.update_faces(~flat)
                h.remove_unreferenced_vertices()
        m = h.copy()
        m.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
        m.invert()
        f = trimesh.util.concatenate([h, m])
        f.merge_vertices(merge_tex=True, merge_norm=True)
        if snap:
            f.update_faces(f.nondegenerate_faces())
        trimesh.repair.fix_normals(f)
        if not f.is_watertight:
            trimesh.repair.fill_holes(f)
        return h, m, f

    # exact first (an STL or a clean solid: unchanged); then with the tolerance of a sewn CAD solid, whose
    # centre-plane edge follows a fitted surface to 1e-5 .. 1e-3 of the length
    half, mirror, full = mirrored(1e-7 * max(length, 1e-9), False)
    if not _single_watertight(full):
        for frac in (1e-6, 1e-5, 1e-4, 1e-3):
            h2, m2, f2 = mirrored(frac * max(length, 1e-9), True)
            if _single_watertight(f2):
                half, mirror, full = h2, m2, f2
                info["centre_plane_snap"] = frac * max(length, 1e-9)
                break
    if not _single_watertight(full):
        try:  # last resort: boolean union through manifold3d
            u = trimesh.boolean.union([half, mirror])
            if u is not None and len(u.faces):
                full = u
        except BaseException:
            pass
    info["half_mesh_plus_y"] = half
    return full, info


# --------------------------------------------------------------------------------------
# Section helpers
# --------------------------------------------------------------------------------------
def _triangle_second_moments(tri: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    """Area, ∫x²dA, ∫y²dA and centroid of a planar triangle given as (3,2)."""
    x, y = tri[:, 0], tri[:, 1]
    area = 0.5 * abs((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]))
    ixx = area / 6.0 * (y[0] ** 2 + y[1] ** 2 + y[2] ** 2 + y[0] * y[1] + y[1] * y[2] + y[2] * y[0])  # about x axis (∫y²)
    iyy = area / 6.0 * (x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[0] * x[1] + x[1] * x[2] + x[2] * x[0])  # about y axis (∫x²)
    centroid = tri.mean(axis=0)
    return area, iyy, ixx, centroid


def _fast_x_section_areas(mesh: "trimesh.Trimesh", xs: np.ndarray) -> np.ndarray:
    """Vectorized Green's-theorem cross-section areas at x = xs for a closed oriented triangle mesh."""
    xs_arr = np.asarray(xs, dtype=np.float64).ravel()
    out = np.zeros(len(xs_arr), dtype=np.float64)
    if len(xs_arr) == 0 or len(mesh.faces) == 0:
        return out
    V = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces)]  # (F, 3, 3)
    B = np.roll(V, -1, axis=1)
    vx = V[:, :, 0]
    xmin = vx.min(axis=1)
    xmax = vx.max(axis=1)
    span = max(float(xmax.max() - xmin.min()), 1e-9)

    for k, x_raw in enumerate(xs_arr):
        x = float(x_raw)
        if np.any(vx == x):
            x += 1.37e-11 * span
            if np.any(vx == x):
                x += 2.91e-11 * span
        mask = (xmin < x) & (xmax > x)
        if not np.any(mask):
            continue
        Am = V[mask]
        Bm = B[mask]
        ax, bx = Am[:, :, 0], Bm[:, :, 0]
        up = (ax < x) & (bx > x)
        dn = (ax > x) & (bx < x)
        valid = up.any(axis=1) & dn.any(axis=1)
        if not np.any(valid):
            continue
        if not np.all(valid):
            Am, Bm, up, dn = Am[valid], Bm[valid], up[valid], dn[valid]
        idx = np.arange(len(Am))
        i_up = np.argmax(up, axis=1)
        i_dn = np.argmax(dn, axis=1)
        a_up, b_up = Am[idx, i_up], Bm[idx, i_up]
        t_up = (x - a_up[:, 0]) / (b_up[:, 0] - a_up[:, 0])
        p_up = a_up[:, 1:3] + t_up[:, None] * (b_up[:, 1:3] - a_up[:, 1:3])

        a_dn, b_dn = Am[idx, i_dn], Bm[idx, i_dn]
        t_dn = (x - a_dn[:, 0]) / (b_dn[:, 0] - a_dn[:, 0])
        p_dn = a_dn[:, 1:3] + t_dn[:, None] * (b_dn[:, 1:3] - a_dn[:, 1:3])

        out[k] = 0.5 * abs(float(np.sum(p_dn[:, 0] * p_up[:, 1] - p_up[:, 0] * p_dn[:, 1])))
    return out


def section_area(mesh: "trimesh.Trimesh", origin, normal) -> float:
    """Area enclosed by the section of a closed mesh with a plane."""
    n = np.asarray(normal, dtype=np.float64)
    if abs(abs(n[0]) - 1.0) < 1e-9 and abs(n[1]) < 1e-9 and abs(n[2]) < 1e-9 and mesh.is_watertight:
        return float(_fast_x_section_areas(mesh, np.array([float(origin[0])]))[0])
    sec = mesh.section(plane_origin=origin, plane_normal=normal)
    if sec is None:
        return 0.0
    try:
        p2, _ = sec.to_2D()
        return float(p2.area)
    except BaseException:
        return 0.0


def sectional_area_curve(sub: "trimesh.Trimesh", n_stations: int = 21) -> List[Tuple[float, float]]:
    x0, x1 = float(sub.bounds[0, 0]), float(sub.bounds[1, 0])
    xs = np.linspace(x0, x1, n_stations)
    eps = 1e-6 * (x1 - x0)
    xs_eval = xs.copy()
    if n_stations >= 2:
        xs_eval[0] += eps
        xs_eval[-1] -= eps
    areas = _fast_x_section_areas(sub, xs_eval)
    return [(float(x), float(a)) for x, a in zip(xs, areas)]


# --------------------------------------------------------------------------------------
# Hydrostatics at a waterline
# --------------------------------------------------------------------------------------
@dataclass
class Hydrostatics:
    """NAPA HYD-style upright hydrostatics (full-hull values, SI)."""

    z_wl: float
    T: float
    LWL: float
    BWL: float
    LOA: float
    VOLM: float
    DISP: float
    WSA: float
    AWP: float
    AM: float
    LCB: float      # from midship (x=0 after baseline adjustment), + forward
    LCB_pct: float  # % LWL forward of midship
    VCB: float      # above keel (= KB)
    LCF: float
    BMT: float
    BML: float
    KMT: float
    KML: float
    TPC: float
    MCT1cm: float
    CB: float
    CP: float
    CM: float
    CWP: float
    freeboard: float
    keel_z: float
    top_z: float
    x_bow: float
    x_stern: float
    x_mid: float
    sac: List[Tuple[float, float]] = field(default_factory=list)
    TCB: float = 0.0  # transverse centre of buoyancy, y in the hull frame (0 for an upright symmetric hull)
    T_extreme: Optional[float] = None
    T_mid: Optional[float] = None
    T_fwd: Optional[float] = None
    T_aft: Optional[float] = None
    IT: Optional[float] = None
    IL: Optional[float] = None
    TCF: float = 0.0
    submerged: bool = False
    L_hull: Optional[float] = None
    B_hull: Optional[float] = None
    H_hull: Optional[float] = None
    B_OA: Optional[float] = None
    n_hulls: int = 1
    B_WL_demi: Optional[float] = None
    B_WL_total: Optional[float] = None
    y_demi_m: List[float] = field(default_factory=list)
    CB_demi: Optional[float] = None
    topology: str = "monohull"
    y_symmetry_shift_m: float = 0.0

    def __post_init__(self):
        if self.T_extreme is None:
            self.T_extreme = self.T
        if self.T_mid is None:
            self.T_mid = self.T
        if self.T_fwd is None:
            self.T_fwd = self.T
        if self.T_aft is None:
            self.T_aft = self.T
        if self.IT is None:
            self.IT = self.BMT * self.VOLM
        if self.IL is None:
            self.IL = self.BML * self.VOLM
        if self.L_hull is None:
            self.L_hull = self.LOA
        if self.B_hull is None:
            self.B_hull = self.BWL
        if self.H_hull is None:
            self.H_hull = self.top_z - self.keel_z
        if self.B_OA is None:
            self.B_OA = self.BWL
        if self.B_WL_total is None:
            self.B_WL_total = self.BWL
        if self.B_WL_demi is None:
            self.B_WL_demi = self.BWL / max(int(self.n_hulls), 1)
        if self.CB_demi is None:
            self.CB_demi = self.CB

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["sac"] = [list(s) for s in self.sac]
        return d


HydrostaticsResult = Hydrostatics


def _cap_open_deck_above_wl(full: "trimesh.Trimesh", z_wl: float) -> "trimesh.Trimesh":
    """If ``full`` is an open-deck shell whose open boundary loops lie strictly above ``z_wl``,
    cap each open boundary loop so ``slice_mesh_plane(..., cap=True)`` receives a closed volume."""
    if full.is_watertight:
        return full
    from collections import defaultdict, deque
    from trimesh.grouping import group_rows

    es = full.edges_sorted
    single_idx = group_rows(es, require_count=1)
    if len(single_idx) == 0:
        return full
    directed_open = full.edges[single_idx]
    open_verts = np.unique(directed_open)
    if float(full.vertices[open_verts, 2].min()) <= float(z_wl) + 1e-9:
        return full
    adj = defaultdict(list)
    for a, b in directed_open:
        ia, ib = int(a), int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)
    seen = set()
    new_verts = list(np.asarray(full.vertices, dtype=float))
    new_faces = list(np.asarray(full.faces, dtype=np.int64))
    vert_to_comp = {}
    comp_id = 0
    for v0 in open_verts.tolist():
        if v0 in seen:
            continue
        comp = []
        q = deque([v0])
        seen.add(v0)
        while q:
            u = q.popleft()
            comp.append(u)
            vert_to_comp[u] = comp_id
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    q.append(w)
        c_idx = len(new_verts)
        new_verts.append(np.asarray(full.vertices[comp], dtype=float).mean(axis=0))
        for a, b in directed_open:
            if vert_to_comp.get(int(a)) == comp_id:
                new_faces.append([int(b), int(a), c_idx])
        comp_id += 1
    capped = trimesh.Trimesh(vertices=np.asarray(new_verts, dtype=float), faces=np.asarray(new_faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(capped)
    if not capped.is_watertight:
        trimesh.repair.fill_holes(capped)
    return capped if capped.is_watertight else full


def _fast_divergence_hydrostatics(
    full: "trimesh.Trimesh",
    z_wl: float,
    rho: float,
    g: float = na.G,
    n_stations: int = 21,
) -> Hydrostatics:
    """Exact ~2-5 ms 3D Divergence-Theorem + 2D Green's-Theorem hydrostatics on a closed watertight mesh
    without boolean ``slice_mesh_plane`` / ``earcut`` / ``shapely`` overhead.
    """
    bounds = full.bounds
    keel_z, top_z = float(bounds[0, 2]), float(bounds[1, 2])
    cache = getattr(full, "_fast_hydro_tris_cache", None)
    v_ptr = int(full.vertices.__array_interface__["data"][0]) if len(full.vertices) else 0
    cache_key = (len(full.vertices), len(full.faces), v_ptr, round(keel_z, 9), round(top_z, 9))
    if cache is not None and cache[0] == cache_key:
        V, B, vx, vz, xmin_f, xmax_f, xspan, tri_area, tri_v0, tri_nz6, tri_qsum = cache[1]
    else:
        V = np.asarray(full.vertices, dtype=np.float64)[np.asarray(full.faces)]
        B = np.roll(V, -1, axis=1)
        vx = V[:, :, 0]
        vz = V[:, :, 2]
        xmin_f = vx.min(axis=1) if len(V) else np.empty(0, dtype=np.float64)
        xmax_f = vx.max(axis=1) if len(V) else np.empty(0, dtype=np.float64)
        xspan = max(float(xmax_f.max() - xmin_f.min()), 1e-9) if len(V) else 1.0
        e1 = V[:, 1] - V[:, 0]
        e2 = V[:, 2] - V[:, 0]
        nx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
        ny = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
        nz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        tri_area = 0.5 * np.sqrt(nx * nx + ny * ny + nz * nz)
        tri_v0 = (V[:, 0, 0] * nx + V[:, 0, 1] * ny + V[:, 0, 2] * nz) / 6.0
        tri_nz6 = nz / 6.0
        tri_qsum = 0.25 * (V[:, 0] + V[:, 1] + V[:, 2])
        try:
            full._fast_hydro_tris_cache = (
                cache_key,
                (V, B, vx, vz, xmin_f, xmax_f, xspan, tri_area, tri_v0, tri_nz6, tri_qsum),
            )
        except Exception:
            pass

    zspan = max(top_z - keel_z, 1e-9)
    z = float(z_wl)
    z_step = -1.37e-11 * zspan if (top_z - z) < 1e-6 * zspan else 1.37e-11 * zspan
    for _ in range(6):
        if not np.any(vz == z):
            break
        z += z_step
        z_step *= 1.73

    b0, b1, b2 = vz[:, 0] < z, vz[:, 1] < z, vz[:, 2] < z
    cnt = b0.astype(np.int8) + b1.astype(np.int8) + b2.astype(np.int8)

    strad_tris: List[np.ndarray] = []
    wl_segs: List[np.ndarray] = []

    m3 = cnt == 3
    m1 = cnt == 1
    if np.any(m1):
        T1 = V[m1]
        r1 = np.where(b0[m1], 0, np.where(b1[m1], 1, 2))
        idx = np.arange(len(T1))[:, None]
        cols = (np.arange(3)[None, :] + r1[:, None]) % 3
        T1 = T1[idx, cols]
        v0, v1, v2 = T1[:, 0], T1[:, 1], T1[:, 2]
        t01 = (z - v0[:, 2:3]) / (v1[:, 2:3] - v0[:, 2:3])
        t02 = (z - v0[:, 2:3]) / (v2[:, 2:3] - v0[:, 2:3])
        p01 = v0 + t01 * (v1 - v0)
        p02 = v0 + t02 * (v2 - v0)
        strad_tris.append(np.stack([v0, p01, p02], axis=1))
        wl_segs.append(np.stack([p01[:, :2], p02[:, :2]], axis=1))

    m2 = cnt == 2
    if np.any(m2):
        T2 = V[m2]
        r2 = np.where(~b0[m2], 0, np.where(~b1[m2], 1, 2))
        idx = np.arange(len(T2))[:, None]
        cols = (np.arange(3)[None, :] + r2[:, None]) % 3
        T2 = T2[idx, cols]
        v0, v1, v2 = T2[:, 0], T2[:, 1], T2[:, 2]
        t01 = (z - v0[:, 2:3]) / (v1[:, 2:3] - v0[:, 2:3])
        t02 = (z - v0[:, 2:3]) / (v2[:, 2:3] - v0[:, 2:3])
        p01 = v0 + t01 * (v1 - v0)
        p02 = v0 + t02 * (v2 - v0)
        strad_tris.append(np.stack([p01, v1, v2], axis=1))
        strad_tris.append(np.stack([p01, v2, p02], axis=1))
        wl_segs.append(np.stack([p02[:, :2], p01[:, :2]], axis=1))

    if (not np.any(m3) and not strad_tris) or not wl_segs:
        raise RuntimeError("Submerged volume or waterplane could not be formed at this waterline")

    W = np.vstack(wl_segs)

    # 1 & 2. Exact Wetted Surface Area (WSA), Submerged Volume (VOLM) & 3D Center of Buoyancy (cm3)
    wsa = float(np.sum(tri_area[m3])) if np.any(m3) else 0.0
    if np.any(m3):
        vtet3 = tri_v0[m3] - z * tri_nz6[m3]
        vol_signed = float(np.sum(vtet3))
        mom3 = np.sum(vtet3[:, None] * tri_qsum[m3], axis=0)
        mom3[2] += 0.25 * z * vol_signed
    else:
        vol_signed = 0.0
        mom3 = np.zeros(3, dtype=np.float64)

    if strad_tris:
        S_st = np.vstack(strad_tris)
        se1 = S_st[:, 1] - S_st[:, 0]
        se2 = S_st[:, 2] - S_st[:, 0]
        snx = se1[:, 1] * se2[:, 2] - se1[:, 2] * se2[:, 1]
        sny = se1[:, 2] * se2[:, 0] - se1[:, 0] * se2[:, 2]
        snz = se1[:, 0] * se2[:, 1] - se1[:, 1] * se2[:, 0]
        wsa += 0.5 * float(np.sum(np.sqrt(snx * snx + sny * sny + snz * snz)))
        svtet = (S_st[:, 0, 0] * snx + S_st[:, 0, 1] * sny + (S_st[:, 0, 2] - z) * snz) / 6.0
        sv_sum = float(np.sum(svtet))
        vol_signed += sv_sum
        smom = np.sum(svtet[:, None] * (0.25 * (S_st[:, 0] + S_st[:, 1] + S_st[:, 2])), axis=0)
        smom[2] += 0.25 * z * sv_sum
        mom3 += smom
    else:
        S_st = None

    volm = abs(vol_signed)
    if volm <= 1e-18:
        raise RuntimeError("Submerged volume is zero")
    cm3 = mom3 / vol_signed

    # 3. Exact Waterplane Area (AWP), LCF, ycf, I_T, I_L & extents via 2D Green's theorem
    x1, y1 = W[:, 0, 0], W[:, 0, 1]
    x2, y2 = W[:, 1, 0], W[:, 1, 1]
    dxy = x1 * y2 - x2 * y1
    sgn = 1.0 if float(np.sum(dxy)) >= 0.0 else -1.0
    dxy = sgn * dxy
    awp = 0.5 * float(np.sum(dxy))
    if awp <= 1e-18:
        raise RuntimeError("Waterplane area is zero — check the waterline height")
    lcf = float(np.sum((x1 + x2) * dxy)) / (6.0 * awp)
    ycf = float(np.sum((y1 + y2) * dxy)) / (6.0 * awp)
    iyy_o = float(np.sum((x1 * x1 + x1 * x2 + x2 * x2) * dxy)) / 12.0
    ixx_o = float(np.sum((y1 * y1 + y1 * y2 + y2 * y2) * dxy)) / 12.0
    i_t = ixx_o - awp * ycf * ycf
    i_l = iyy_o - awp * lcf * lcf

    wl_pts = W.reshape(-1, 2)
    x_bow, x_stern = float(wl_pts[:, 0].min()), float(wl_pts[:, 0].max())
    lwl = x_stern - x_bow
    bwl = float(wl_pts[:, 1].max() - wl_pts[:, 1].min())
    x_mid = 0.5 * (x_bow + x_stern)
    T = float(z_wl) - keel_z

    # 4. Exact Midship Area (AM) & Sectional Area Curve (SAC) via Green's ∮ y dz clipped at z_wl (zero full-mesh copies!)
    wet_mask = cnt > 0
    if np.any(wet_mask):
        x0_s = float(min(xmin_f[wet_mask].min(), x_bow))
        x1_s = float(max(xmax_f[wet_mask].max(), x_stern))
    else:
        x0_s, x1_s = x_bow, x_stern
    xs_sac = np.linspace(x0_s, x1_s, n_stations)
    eps_s = 1e-6 * max(x1_s - x0_s, 1e-9)
    xs_eval = xs_sac.copy()
    if n_stations >= 2:
        xs_eval[0] += eps_s
        xs_eval[-1] -= eps_s
    all_x_q = np.concatenate([[x_mid], xs_eval]) + 1.3719283e-11 * xspan
    all_areas = np.zeros(len(all_x_q), dtype=np.float64)

    for k, x_raw in enumerate(all_x_q):
        xq = float(x_raw)
        mk = wet_mask & (xmin_f < xq) & (xmax_f > xq)
        if not np.any(mk):
            continue
        Am = V[mk]
        Bm = B[mk]
        ax, bx = Am[:, :, 0], Bm[:, :, 0]
        up = (ax < xq) & (bx > xq)
        dn = (ax > xq) & (bx < xq)
        val = up.any(axis=1) & dn.any(axis=1)
        if not np.any(val):
            continue
        if not np.all(val):
            Am, Bm, up, dn = Am[val], Bm[val], up[val], dn[val]
        ii = np.arange(len(Am))
        iu = np.argmax(up, axis=1)
        idn = np.argmax(dn, axis=1)
        au, bu = Am[ii, iu], Bm[ii, iu]
        tu = (xq - au[:, 0]) / (bu[:, 0] - au[:, 0])
        pu = au[:, 1:3] + tu[:, None] * (bu[:, 1:3] - au[:, 1:3])
        ad, bd = Am[ii, idn], Bm[ii, idn]
        td_v = (xq - ad[:, 0]) / (bd[:, 0] - ad[:, 0])
        pd_pt = ad[:, 1:3] + td_v[:, None] * (bd[:, 1:3] - ad[:, 1:3])

        z1, z2 = pd_pt[:, 1], pu[:, 1]
        keep = (z1 < z) | (z2 < z)
        if not np.any(keep):
            continue
        p1, p2 = pd_pt[keep].copy(), pu[keep].copy()
        z1, z2 = p1[:, 1], p2[:, 1]
        c1 = z1 > z
        if np.any(c1):
            tc = (z - z1[c1]) / (z2[c1] - z1[c1])
            p1[c1, 0] = p1[c1, 0] + tc * (p2[c1, 0] - p1[c1, 0])
            p1[c1, 1] = z
        c2 = z2 > z
        if np.any(c2):
            tc = (z - z1[c2]) / (z2[c2] - z1[c2])
            p2[c2, 0] = p1[c2, 0] + tc * (p2[c2, 0] - p1[c2, 0])
            p2[c2, 1] = z
        all_areas[k] = abs(0.5 * float(np.sum((p1[:, 0] + p2[:, 0]) * (p2[:, 1] - p1[:, 1]))))

    am = float(all_areas[0])
    sac = [(float(xv), float(av)) for xv, av in zip(xs_sac, all_areas[1:])]

    lcb = x_mid - float(cm3[0])
    vcb = float(cm3[2]) - keel_z
    bmt = i_t / volm
    bml = i_l / volm
    disp = rho * volm
    tpc = rho * awp / 100.0 / 1000.0
    mct = (disp / 1000.0) * bml / (100.0 * max(lwl, 1e-9))

    return Hydrostatics(
        z_wl=float(z_wl), T=T, LWL=lwl, BWL=bwl, LOA=float(bounds[1, 0] - bounds[0, 0]),
        VOLM=volm, DISP=disp, WSA=wsa, AWP=awp, AM=am,
        LCB=lcb, LCB_pct=100.0 * lcb / max(lwl, 1e-9), VCB=vcb, LCF=x_mid - lcf,
        BMT=bmt, BML=bml, KMT=vcb + bmt, KML=vcb + bml, TPC=tpc, MCT1cm=mct,
        CB=volm / max(lwl * bwl * T, 1e-18), CP=volm / (am * lwl) if am > 0 else float("nan"),
        CM=am / (bwl * T) if am > 0 else float("nan"), CWP=awp / max(lwl * bwl, 1e-18),
        freeboard=top_z - float(z_wl), keel_z=keel_z, top_z=top_z,
        x_bow=x_bow, x_stern=x_stern, x_mid=x_mid, sac=sac, TCB=float(cm3[1]),
        IT=i_t, IL=i_l, TCF=ycf,
    )


def _submerged_hydrostatics(full: "trimesh.Trimesh", z_wl: float, rho: float, g: float = na.G, n_stations: int = 21) -> Hydrostatics:
    """Exact 3D Divergence-Theorem hydrostatics for a fully submerged body (``z_wl >= top_z``, ``A_WP = 0``)."""
    bounds = np.asarray(full.bounds, dtype=float)
    keel_z, top_z = float(bounds[0, 2]), float(bounds[1, 2])
    x_bow, x_stern = float(bounds[0, 0]), float(bounds[1, 0])
    l_hull = max(x_stern - x_bow, 1e-9)
    b_hull = max(float(bounds[1, 1] - bounds[0, 1]), 1e-9)
    h_hull = max(top_z - keel_z, 1e-9)
    x_mid = 0.5 * (x_bow + x_stern)

    work_mesh = full.copy()
    if not work_mesh.is_watertight:
        trimesh.repair.fill_holes(work_mesh)
    from .stability import _fast_inclined_buoyancy

    volm, cm3 = _fast_inclined_buoyancy(work_mesh, np.array([0.0, 0.0, 1.0]), top_z + 10.0 * h_hull)
    if volm <= 1e-18:
        volm = float(abs(work_mesh.volume))
        cm3 = np.asarray(work_mesh.center_mass, dtype=float) if volm > 1e-18 else np.array([x_mid, 0.0, 0.5 * (keel_z + top_z)])
    wsa = float(np.sum(work_mesh.area_faces))

    xs_sac = np.linspace(x_bow, x_stern, n_stations)
    eps_s = 1e-6 * l_hull
    xs_eval = xs_sac.copy()
    if n_stations >= 2:
        xs_eval[0] += eps_s
        xs_eval[-1] -= eps_s
    all_areas = _fast_x_section_areas(work_mesh, np.concatenate([[x_mid], xs_eval]))
    am = float(max(all_areas[0], np.max(all_areas[1:]) if len(all_areas) > 1 else 0.0))
    sac = [(float(xv), float(av)) for xv, av in zip(xs_sac, all_areas[1:])]

    lcb = x_mid - float(cm3[0])
    vcb = float(cm3[2]) - keel_z
    disp = rho * volm
    cb = volm / max(l_hull * b_hull * h_hull, 1e-18)
    cp = volm / (am * l_hull) if am > 0 else float("nan")
    cm = am / (b_hull * h_hull) if am > 0 else float("nan")

    return Hydrostatics(
        z_wl=float(z_wl), T=h_hull, LWL=l_hull, BWL=b_hull, LOA=l_hull,
        VOLM=volm, DISP=disp, WSA=wsa, AWP=0.0, AM=am,
        LCB=lcb, LCB_pct=100.0 * lcb / l_hull, VCB=vcb, LCF=0.0,
        BMT=0.0, BML=0.0, KMT=vcb, KML=vcb, TPC=0.0, MCT1cm=0.0,
        CB=cb, CP=cp, CM=cm, CWP=0.0,
        freeboard=top_z - float(z_wl), keel_z=keel_z, top_z=top_z,
        x_bow=x_bow, x_stern=x_stern, x_mid=x_mid, sac=sac, TCB=float(cm3[1]),
        T_extreme=float(z_wl - keel_z), T_mid=h_hull, T_fwd=h_hull, T_aft=h_hull,
        IT=0.0, IL=0.0, TCF=0.0,
        submerged=True, L_hull=l_hull, B_hull=b_hull, H_hull=h_hull,
        B_OA=b_hull, n_hulls=1, B_WL_demi=0.0, B_WL_total=0.0, y_demi_m=[0.0],
        CB_demi=cb, topology="submerged",
    )


def _attach_multihull_topology(hyd: Hydrostatics, full: "trimesh.Trimesh") -> Hydrostatics:
    """Populate multihull demihull beams, offsets, and vessel topology on a surface ``Hydrostatics``."""
    try:
        from .cad_autoinfer import analyze_waterplane_demihulls

        wp = analyze_waterplane_demihulls(full, hyd.z_wl)
        hyd.n_hulls = int(wp["n_hulls"])
        hyd.y_demi_m = [float(v) for v in wp["demihull_y_offsets_m"]]
        hyd.B_OA = float(max(hyd.BWL, wp["B_OA_m"]))
        if hyd.n_hulls >= 2:
            hyd.B_WL_total = float(max(wp["B_WL_total_m"], 1e-6))
            hyd.B_WL_demi = float(max(wp["B_WL_demi_m"], 1e-6))
            hyd.CB_demi = float(hyd.VOLM / max(hyd.LWL * hyd.B_WL_total * hyd.T, 1e-18))
            hyd.topology = "swath" if wp["is_swath"] else ("trimaran" if hyd.n_hulls == 3 else "catamaran")
        else:
            hyd.B_WL_total = float(hyd.BWL)
            hyd.B_WL_demi = float(hyd.BWL)
            hyd.CB_demi = float(hyd.CB)
            if hyd.CB >= 0.84 and hyd.LWL / max(hyd.BWL, 1e-6) <= 4.6:
                hyd.topology = "barge"
            else:
                hyd.topology = "monohull"
    except Exception:
        pass
    return hyd


def hydrostatics_at(full: "trimesh.Trimesh", z_wl: float, rho: float, g: float = na.G, n_stations: int = 21) -> Hydrostatics:
    bounds = full.bounds
    keel_z, top_z = float(bounds[0, 2]), float(bounds[1, 2])
    if z_wl <= keel_z:
        raise ValueError(f"waterline z={z_wl} must lie above keel {keel_z}")
    if z_wl >= top_z - 1e-7 * max(top_z - keel_z, 1.0):
        return _submerged_hydrostatics(full, float(z_wl), rho, g, n_stations=n_stations)

    work_mesh = _cap_open_deck_above_wl(full, z_wl)
    if work_mesh.is_watertight:
        try:
            res_fast = _fast_divergence_hydrostatics(work_mesh, z_wl, rho, g, n_stations=n_stations)
            return _attach_multihull_topology(res_fast, full)
        except Exception:
            pass
    sub = trimesh.intersections.slice_mesh_plane(work_mesh, plane_normal=[0.0, 0.0, -1.0], plane_origin=[0.0, 0.0, z_wl], cap=True)
    if sub is None or sub.volume <= 0:
        raise RuntimeError("Submerged volume could not be formed — is the hull mesh closed?")
    if not sub.is_watertight:
        trimesh.repair.fill_holes(sub)

    volm = float(abs(sub.volume))
    cm3 = sub.center_mass
    # cap faces (waterplane) : normal +-z and all vertices strictly on the waterline plane
    fn = sub.face_normals
    fv = sub.vertices[sub.faces]
    is_cap = (np.abs(fn[:, 2]) > 0.9999) & np.all(np.abs(fv[:, :, 2] - z_wl) < 1e-6 * max(top_z - keel_z, 1e-9), axis=1)
    areas = sub.area_faces
    wsa = float(areas[~is_cap].sum())

    # waterplane properties from the cap triangles (vectorized)
    cap_tris = fv[is_cap][:, :, :2]
    if len(cap_tris) > 0:
        tx0, tx1, tx2 = cap_tris[:, 0, 0], cap_tris[:, 1, 0], cap_tris[:, 2, 0]
        ty0, ty1, ty2 = cap_tris[:, 0, 1], cap_tris[:, 1, 1], cap_tris[:, 2, 1]
        t_area = 0.5 * np.abs((tx1 - tx0) * (ty2 - ty0) - (tx2 - tx0) * (ty1 - ty0))
        awp = float(np.sum(t_area))
        ixx_o = float(np.sum((t_area / 6.0) * (ty0**2 + ty1**2 + ty2**2 + ty0 * ty1 + ty1 * ty2 + ty2 * ty0)))
        iyy_o = float(np.sum((t_area / 6.0) * (tx0**2 + tx1**2 + tx2**2 + tx0 * tx1 + tx1 * tx2 + tx2 * tx0)))
        mx = float(np.sum(t_area * ((tx0 + tx1 + tx2) / 3.0)))
        my = float(np.sum(t_area * ((ty0 + ty1 + ty2) / 3.0)))
    else:
        awp = iyy_o = ixx_o = mx = my = 0.0
    if awp <= 0:
        raise RuntimeError("Waterplane area is zero — check the waterline height")
    lcf = mx / awp
    ycf = my / awp
    i_t = ixx_o - awp * ycf**2          # about the centreline (longitudinal axis through LCF)
    i_l = iyy_o - awp * lcf**2          # about the transverse axis through LCF

    # waterline extents (reuse exact cap boundary vertices when available)
    if len(cap_tris) > 0:
        wl_v = fv[is_cap].reshape(-1, 3)
    else:
        sec = full.section(plane_origin=[0.0, 0.0, z_wl], plane_normal=[0.0, 0.0, 1.0])
        wl_v = sec.vertices if sec is not None else fv[is_cap].reshape(-1, 3)
    x_bow, x_stern = float(wl_v[:, 0].min()), float(wl_v[:, 0].max())  # bow faces -x
    lwl = x_stern - x_bow
    bwl = float(wl_v[:, 1].max() - wl_v[:, 1].min())
    x_mid = 0.5 * (x_bow + x_stern)
    T = z_wl - keel_z

    # Single vectorized pass for x_mid + all SAC stations
    x0_s, x1_s = float(sub.bounds[0, 0]), float(sub.bounds[1, 0])
    xs_sac = np.linspace(x0_s, x1_s, n_stations)
    eps_s = 1e-6 * (x1_s - x0_s)
    xs_eval = xs_sac.copy()
    if n_stations >= 2:
        xs_eval[0] += eps_s
        xs_eval[-1] -= eps_s
    all_areas = _fast_x_section_areas(sub, np.concatenate([[x_mid], xs_eval]))
    am = float(all_areas[0])
    sac = [(float(x), float(a)) for x, a in zip(xs_sac, all_areas[1:])]

    lcb = x_mid - float(cm3[0])                  # + forward: the bow is at -x in the CFD frame
    vcb = float(cm3[2]) - keel_z
    bmt = i_t / volm
    bml = i_l / volm
    disp = rho * volm
    tpc = rho * awp / 100.0 / 1000.0          # tonnes per cm immersion
    mct = (disp / 1000.0) * bml / (100.0 * lwl)  # t·m/cm, with GM_L ≈ BM_L (KG unknown at this stage)

    res_fb = Hydrostatics(
        z_wl=z_wl, T=T, LWL=lwl, BWL=bwl, LOA=float(bounds[1, 0] - bounds[0, 0]),
        VOLM=volm, DISP=disp, WSA=wsa, AWP=awp, AM=am,
        LCB=lcb, LCB_pct=100.0 * lcb / lwl, VCB=vcb, LCF=x_mid - lcf,
        BMT=bmt, BML=bml, KMT=vcb + bmt, KML=vcb + bml, TPC=tpc, MCT1cm=mct,
        CB=volm / (lwl * bwl * T), CP=volm / (am * lwl) if am > 0 else float("nan"),
        CM=am / (bwl * T) if am > 0 else float("nan"), CWP=awp / (lwl * bwl),
        freeboard=top_z - z_wl, keel_z=keel_z, top_z=top_z,
        x_bow=x_bow, x_stern=x_stern, x_mid=x_mid, sac=sac, TCB=float(cm3[1]),
        IT=i_t, IL=i_l, TCF=ycf,
    )
    return _attach_multihull_topology(res_fb, full)


def submerged_volume(full: "trimesh.Trimesh", z_wl: float) -> float:
    top_z = float(full.bounds[1, 2])
    if z_wl >= top_z - 1e-7 * max(top_z - float(full.bounds[0, 2]), 1.0):
        return _submerged_hydrostatics(full, float(z_wl), 1000.0, na.G, n_stations=2).VOLM
    work_mesh = _cap_open_deck_above_wl(full, z_wl)
    if work_mesh.is_watertight:
        try:
            return _fast_divergence_hydrostatics(work_mesh, z_wl, 1000.0, na.G, n_stations=2).VOLM
        except Exception:
            pass
    sub = trimesh.intersections.slice_mesh_plane(work_mesh, plane_normal=[0.0, 0.0, -1.0], plane_origin=[0.0, 0.0, z_wl], cap=True)
    return float(abs(sub.volume)) if sub is not None else 0.0


def find_waterline(full: "trimesh.Trimesh", *, draft: Optional[float] = None, displacement_t: Optional[float] = None,
                   volume_m3: Optional[float] = None, waterline_z: Optional[float] = None, rho: float = na.RHO_SEA_15C,
                   submerged: Optional[bool] = None) -> float:
    """Solve for the waterline height z_wl in the (rotated) model frame (auto-inferring design draft when omitted)."""
    keel_z, top_z = float(full.bounds[0, 2]), float(full.bounds[1, 2])
    h = max(top_z - keel_z, 1e-9)
    if waterline_z is not None:
        return float(waterline_z)
    if submerged:
        return float(top_z + 3.0 * h)
    if draft is not None:
        return keel_z + float(draft)
    target = None
    if volume_m3 is not None:
        target = float(volume_m3)
    elif displacement_t is not None:
        target = float(displacement_t) * 1000.0 / rho
    if target is None:
        from .cad_autoinfer import infer_hull_cad_and_envelope

        inf = infer_hull_cad_and_envelope(full, length_axis_hint="-x", up_axis_hint="+z", symmetry_hint="full")
        return float(inf["z_wl_cad_m"])
    f = lambda z: submerged_volume(full, z) - target  # noqa: E731
    lo, hi = keel_z + 1e-4 * h, top_z - 1e-4 * h
    vol_full = submerged_volume(full, top_z + h)
    if f(hi) < 0:
        if target <= 1.02 * vol_full:
            return float(top_z + 3.0 * h)
        raise ValueError("Target displacement exceeds the hull volume — hull would be fully submerged")
    if f(lo) > 0:
        raise ValueError(f"Target displacement {target:.4g} m^3 is smaller than the volume below the lowest usable waterline "
                         f"({submerged_volume(full, lo):.4g} m^3) — check the displacement, the density and the mesh units")
    return float(brentq(f, lo, hi, xtol=1e-6 * h, maxiter=100))


def draughts_at_perpendiculars(upright: "trimesh.Trimesh", T_ap: float, T_fp: float, rho: float, g: float = 9.81,
                                lpp: Optional[float] = None) -> Dict[str, float]:
    """The trim (deg, bow-down positive) that gives the draughts ``T_ap`` and ``T_fp`` at the aft and forward
    perpendiculars, both measured from the baseline (the horizontal plane through the lowest point of the upright
    hull, which turns with the hull). The perpendiculars are the ends of the upright hull's waterline at the mean
    draught, or ``lpp`` apart about its middle when given. The trim is arcsin((T_fp - T_ap) / Lpp), so the vertical
    draughts at both perpendiculars are exactly the ones given; the waterline follows from
    :func:`waterline_for_draughts` once the hull is turned."""
    T_ap, T_fp = float(T_ap), float(T_fp)
    if not (T_ap > 0 and T_fp > 0):
        raise ValueError(f"draughts at the perpendiculars must be positive (aft {T_ap:g}, forward {T_fp:g})")
    z0 = float(upright.bounds[0, 2])
    T_m = 0.5 * (T_ap + T_fp)
    hyd = hydrostatics_at(upright, z0 + T_m, rho, g)
    L = float(lpp) if lpp else float(hyd.LWL)
    s = (T_fp - T_ap) / L
    if not abs(s) < 0.5:
        raise ValueError(f"draughts aft {T_ap:g} and forward {T_fp:g} over {L:.4g} m give an implausible trim")
    return {"trim_deg": math.degrees(math.asin(s)), "T_mean": T_m, "T_ap": T_ap, "T_fp": T_fp, "lpp": L,
            "x_mid": float(hyd.x_mid), "x_fp": float(hyd.x_mid) - 0.5 * L, "x_ap": float(hyd.x_mid) + 0.5 * L, "baseline_z": z0}


def waterline_for_draughts(info: Dict[str, float], pivot: np.ndarray, R: np.ndarray) -> float:
    """The waterline height of :func:`draughts_at_perpendiculars` after the hull has been turned by ``R`` about
    ``pivot``: the mean draught above the turned baseline at the middle of the perpendiculars."""
    p = np.array([info["x_mid"], 0.0, info["baseline_z"]])
    q = np.asarray(pivot, dtype=float) + np.asarray(R, dtype=float) @ (p - np.asarray(pivot, dtype=float))
    return float(q[2] + info["T_mean"])


# --------------------------------------------------------------------------------------
# Full parametric set-up
# --------------------------------------------------------------------------------------
def compute_parametric_setup(cfg: dict, hull_mesh_path: str | Path, out_dir: str | Path, stability_curves: bool = True) -> dict:
    """Run the complete hydrostatics/baseline stage from the config dict.

    Writes ``hull_params.json`` (consumed by the geometry, meshing, solver and
    post stages) and ``hydrostatics.md``.  Returns the params dict.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from . import tank

    hull_cfg = dict(cfg.get("hull") or {})
    wl_cfg = dict(cfg.get("waterline") or {})
    fl = cfg["fluids"]
    water = tank.water(cfg)                      # fresh / sea water by temperature, or the values as given
    rho_w, mu_w = float(water["density"]), float(water["viscosity"])
    g = float(cfg.get("gravity", 9.81))
    lam = tank.scale_ratio(cfg)                  # ship / model: the file is read at 1/lambda of its size

    # Universal CAD Auto-Normalizer: resolve 'auto' or missing units/axes/draft/speed and guard unscaled mm/km meshes
    raw_u = hull_cfg.get("units_scale", 1.0)
    raw_len_ax = hull_cfg.get("length_axis", "+x")
    raw_up_ax = hull_cfg.get("up_axis", "+z")
    sp_cfg_in = dict(cfg.get("speed") or {})
    need_auto_units = raw_u is None or str(raw_u).strip().lower() in ("", "auto")
    need_auto_axes = (
        raw_len_ax is None or str(raw_len_ax).strip().lower() in ("", "auto")
        or raw_up_ax is None or str(raw_up_ax).strip().lower() in ("", "auto")
        or bool(hull_cfg.get("auto_orient", False))
    )
    need_auto_wl = all(wl_cfg.get(k) is None for k in ("draft", "displacement_t", "volume_m3", "waterline_z", "draft_ap"))
    need_auto_sp = all(sp_cfg_in.get(k) is None for k in ("speed_ms", "speed_knots", "froude"))

    auto_diag: Optional[Dict[str, Any]] = None
    try:
        from .cad_autoinfer import infer_hull_cad_and_envelope

        u_hint = None if need_auto_units else (raw_u if bool(hull_cfg.get("lock_units", False)) or float(raw_u) != 1.0 else None)
        auto_diag = infer_hull_cad_and_envelope(
            hull_mesh_path,
            units_hint=u_hint,
            length_axis_hint=None if need_auto_axes else str(raw_len_ax),
            up_axis_hint=None if need_auto_axes else str(raw_up_ax),
            symmetry_hint=hull_cfg.get("symmetry"),
            topology_hint=hull_cfg.get("topology"),
            draft_hint_m=wl_cfg.get("draft"),
            displacement_hint_t=wl_cfg.get("displacement_t"),
            speed_hint_ms=sp_cfg_in.get("speed_ms"),
            froude_hint=sp_cfg_in.get("froude"),
            submerged_depth_m=wl_cfg.get("submerged_depth_m"),
        )
    except Exception:
        auto_diag = None

    if need_auto_units and auto_diag is not None:
        eff_units_scale = float(auto_diag["units_scale"])
    elif not bool(hull_cfg.get("lock_units", False)) and float(raw_u) == 1.0 and auto_diag is not None and auto_diag["units_scale"] != 1.0:
        eff_units_scale = float(auto_diag["units_scale"])
    else:
        eff_units_scale = float(raw_u)

    eff_len_ax = str(auto_diag["length_axis"]) if (need_auto_axes and auto_diag is not None) else str(raw_len_ax or "+x")
    eff_up_ax = str(auto_diag["up_axis"]) if (need_auto_axes and auto_diag is not None) else str(raw_up_ax or "+z")

    mesh = load_hull_mesh(hull_mesh_path, units_scale=eff_units_scale * tank.length_factor(cfg),
                          length_axis=eff_len_ax, up_axis=eff_up_ax)
    full, sym = make_full_hull(mesh)
    y_sym_shift = float(sym.get("y_symmetry_m") or 0.0)
    if not full.is_watertight:
        print("WARNING: full hull mesh is not watertight; volumes may be unreliable")

    # optional static attitude: trim (deg, bow-down positive) about the y axis, and —
    # in a full domain only — heel about x and drift about z, all through the
    # bounding-box centre of the upright hull (the geometry stage uses the same pivot)
    mesh_for_sym = mesh.copy()
    if abs(y_sym_shift) > 1e-12:
        mesh_for_sym.apply_translation([0.0, -y_sym_shift, 0.0])
    symmetry, symmetry_why = tank.resolve_symmetry(cfg, mesh_for_sym)
    cfg = {**cfg, "domain": {**(cfg.get("domain") or {}), "symmetry": symmetry}}     # every rule below sees the resolved domain
    trim_deg = float(wl_cfg.get("trim_deg", 0.0) or 0.0)
    heel_deg = float(hull_cfg.get("heel_deg", 0.0) or 0.0)
    drift_deg = float(hull_cfg.get("drift_deg", 0.0) or 0.0)
    if symmetry == "half" and (abs(heel_deg) > 1e-9 or abs(drift_deg) > 1e-9):
        raise ValueError("heel_deg / drift_deg need domain.symmetry: full (a half domain assumes a symmetric flow)")
    pivot = 0.5 * (full.bounds[0] + full.bounds[1])
    level = full.copy()                          # the level hull: LCG and KG are measured on it
    draughts = None                              # draughts at the perpendiculars: they set the trim and the waterline
    if wl_cfg.get("draft_ap") is not None and wl_cfg.get("draft_fp") is not None:
        draughts = draughts_at_perpendiculars(full, float(wl_cfg["draft_ap"]), float(wl_cfg["draft_fp"]), rho_w, g,
                                              lpp=wl_cfg.get("lpp"))
        trim_deg = draughts["trim_deg"]
    R_att = attitude_matrix(trim_deg, heel_deg, drift_deg)
    if not np.allclose(R_att, np.eye(3)):
        Rt = np.eye(4)
        Rt[:3, :3] = R_att
        Tm = trimesh.transformations.translation_matrix(-pivot)
        Tp = trimesh.transformations.translation_matrix(pivot)
        full.apply_transform(Tp @ Rt @ Tm)

    if draughts is not None:
        z_wl = waterline_for_draughts(draughts, pivot, R_att)
    elif need_auto_wl and auto_diag is not None:
        if auto_diag.get("submerged_mode"):
            z_wl = float(full.bounds[1, 2]) + 3.0 * float(full.bounds[1, 2] - full.bounds[0, 2])
        else:
            z_wl = float(full.bounds[0, 2]) + float(auto_diag["T_design_m"]) * tank.length_factor(cfg)
    else:
        z_wl = find_waterline(full, draft=wl_cfg.get("draft"), displacement_t=wl_cfg.get("displacement_t"),
                              volume_m3=wl_cfg.get("volume_m3"), waterline_z=wl_cfg.get("waterline_z"),
                              rho=rho_w, submerged=wl_cfg.get("submerged"))
    hyd = hydrostatics_at(full, z_wl, rho_w, g)
    hyd.y_symmetry_shift_m = -y_sym_shift
    if abs(y_sym_shift) > 1e-12:
        hyd.TCB = float(hyd.TCB) - y_sym_shift
        hyd.TCF = float(hyd.TCF) - y_sym_shift
        if hyd.y_demi_m and hyd.n_hulls >= 2:
            hyd.y_demi_m = [round(float(yv - y_sym_shift), 5) for yv in hyd.y_demi_m]
    hyd.T_extreme = float(z_wl - hyd.keel_z)
    if draughts is not None:
        hyd.T_mid = float(draughts["T_mean"])
        hyd.T_fwd = float(draughts["T_fp"])
        hyd.T_aft = float(draughts["T_ap"])
    elif abs(trim_deg) >= 1e-6 and not hyd.submerged:
        level_keel_z = float(level.bounds[0, 2])
        q0 = pivot + R_att @ (np.array([pivot[0], 0.0, level_keel_z]) - pivot)
        n_base = R_att @ np.array([0.0, 0.0, 1.0])
        nz = float(n_base[2]) if abs(float(n_base[2])) > 1e-9 else 1.0

        def _t_at_x(x_pos: float) -> float:
            z_base = float(q0[2] - (n_base[0] * (x_pos - q0[0]) + n_base[1] * (0.0 - q0[1])) / nz)
            return float(z_wl - z_base)

        hyd.T_mid = _t_at_x(hyd.x_mid)
        hyd.T_fwd = _t_at_x(hyd.x_bow)
        hyd.T_aft = _t_at_x(hyd.x_stern)

    # ---- speed & numbers (including V = 0 static bollard & auto-inferred service speed) --
    sp = cfg.get("speed") or {}
    if "speed_ms" in sp and sp["speed_ms"] is not None:
        V = tank.model_speed(float(sp["speed_ms"]), cfg)
    elif "speed_knots" in sp and sp["speed_knots"] is not None:
        V = tank.model_speed(na.knots_to_ms(float(sp["speed_knots"])), cfg)
    elif "froude" in sp and sp["froude"] is not None:
        V = na.speed_from_froude(float(sp["froude"]), hyd.LWL, g)
    elif auto_diag is not None:
        V = float(auto_diag["V_service_ms"]) * (1.0 / math.sqrt(lam) if lam > 1.0 + 1e-9 else 1.0)
    else:
        V = na.speed_from_froude(0.24, hyd.LWL, g)
    L = hyd.LWL
    fn = na.froude_number(V, L, g)
    re = na.reynolds_number(V, L, rho_w, mu_w)
    cf57 = na.ittc57_cf(re) if re > 100.0 else 0.0
    # the sweep decides the sizing speed: the free-surface band and the hull prism
    # layers (y+) are computed for the highest speed that will run on this mesh
    from . import sweep as sweep_mod
    from . import yplus as yp_mod

    sweep_speeds = sweep_mod.speed_list(cfg, L, g, V)
    V_size_raw = sweep_mod.sizing_speed(cfg, L, g, V)
    # Static bollard (V_size == 0): size boundary layer & domain using propeller slipstream velocity
    if V_size_raw <= 1e-6:
        d_est = max(0.55 * float(hyd.T), 0.08 * L, 0.05)
        V_size = max(math.sqrt(0.12 * g * L), 1.8 * d_est)
    else:
        V_size = V_size_raw

    # ---- baseline adjustment: transform model -> CFD frame --------------------------
    # p_cfd = R_frame p_model (already applied to mesh) ; then attitude ; then translate
    dx, dy, dz = -hyd.x_mid, -y_sym_shift, (-(0.5 * (hyd.keel_z + hyd.top_z)) if (hyd.submerged and (z_wl - hyd.top_z) > 2.0 * max(hyd.H_hull or hyd.T, 1e-6)) else -z_wl)
    single_phase_sub = bool(
        (hyd.submerged and (z_wl - hyd.top_z) > 2.0 * max(hyd.H_hull or hyd.T, 1e-6))
        or ((cfg.get("solver") or {}).get("single_phase_submerged", False) and hyd.submerged)
    )
    T_adjust = np.eye(4)
    T_adjust[0, 3], T_adjust[1, 3], T_adjust[2, 3] = dx, dy, dz
    hull_cfd_bounds = full.bounds + np.array([[dx, dy, dz], [dx, dy, dz]])
    adj = full.copy()                            # the hull in the CFD frame: bow at -x, midship x = 0, centered y = 0
    adj.apply_transform(T_adjust)

    # ---- what is found on the hull: transom, bulb, flat bottom, scale, waves ------------
    # every size, plane, check and view that depends on the shape of the hull reads this record
    from . import autosize as az
    from . import features as feat_mod

    speeds_all = [float(v) for v in (sweep_speeds or [])] + [float(V), float(V_size)]
    V_lo, V_hi = min(speeds_all), max(speeds_all)
    try:
        feats = feat_mod.hull_features(adj, V=V, V_min=V_lo, V_max=V_hi, nu=mu_w / rho_w, g=g,
                                       z_wl=float(z_wl + dz), half_model=(symmetry != "full"))
    except Exception as exc:
        print(f"WARNING: hull features not measured ({exc}); the length-scaled defaults are used")
        feats = None

    # ---- mesh sizes: the workshop values scaled with L, tightened by the hull and the speeds ----
    dom = cfg["domain"]
    T_draft = hyd.T
    ms = cfg["mesh"]
    ref_L = float(ms.get("reference_length", 3.014))
    scale = L / ref_L if ms.get("scale_with_length", True) else 1.0
    size_factor = float(ms.get("size_factor", 1.0))        # refinement study: 1.41 coarse, 1 medium, 0.71 fine
    iso = scale * size_factor
    auto = bool(ms.get("auto_size", True)) and bool(ms.get("scale_with_length", True))
    T_mid = float((feats or {}).get("T_mid") or T_draft)
    why: Dict[str, str] = {}
    face_b, boi_b, min_b, h1_b = ms["face_size_ship"] * scale, ms["boi_size"] * scale, ms["min_size"] * scale, ms["prism_first_height"] * scale
    if auto:
        face_b, why["face_size_ship"] = az.face_size(face_b, T_mid, hyd.BWL)
        raw_vw = sweep_mod.wave_speed(cfg, V_lo, V_hi)
        V_wave = raw_vw if raw_vw > 1e-6 else V_size            # guard V = 0 bollard while preserving waves_sized_for: lowest
        boi_b, why["boi_size"] = az.boi_size(boi_b, V_wave, g, float(ms.get("cells_per_wavelength", az.N_LAMBDA)))
        boi_b = max(boi_b, face_b)
        min_b, why["min_size"] = az.min_size(min_b, face_b, feats)
        h1_b, why["prism_first_height"] = az.fs_first_height(h1_b, V_wave, g, feats=feats, n_layers=int(ms["prism_layers"]), growth=float(ms["prism_growth"]))
    else:
        why.update({k: "length-scaled workshop value (mesh.auto_size off)" for k in ("face_size_ship", "boi_size", "min_size", "prism_first_height")})

    # ---- domain: the user's ratios, widened where the waves or the deck ask for it ------
    dext, dom_why = az.domain_extents(dom, L, T_draft, hull_cfd_bounds.tolist(), V_hi, g, face=face_b * size_factor, symmetry=symmetry, auto=auto,
                                      beach=(cfg.get("solver") or {}).get("numerical_beach") or {})
    x_in, x_out, y_min, y_max, z_bot, z_top = dext["x_in"], dext["x_out"], dext["y_min"], dext["y_max"], dext["z_bottom"], dext["z_top"]

    # ---- the propellers (one on the centre line, or a twin pair): placed from the stern unless the user gave a position ----
    prop_cfg = cfg.get("propeller", {}) or {}
    propeller = None
    arr = None
    if prop_cfg.get("enabled", False):
        from . import arrangement as arr_mod

        arr = arr_mod.build(cfg, L, T_draft, B=float(hyd.BWL), feats=feats, hull=adj if (feats or hyd.n_hulls >= 2 or hyd.submerged) else None, hyd=hyd.as_dict())
        first = arr.first
        propeller = {k: v for k, v in first.as_dict().items()} | {"enabled": True, "placement": arr.placement, "rule": arr.rule}
        if arr.room:
            propeller["room"] = arr.room
        pmod_hyd = str(prop_cfg.get("model") or "none").lower()
        if symmetry == "half" and pmod_hyd in ("disk", "mrf_blade", "mrf", "blade_mrf") and not arr.allows_half():
            raise ValueError(
                f"A single-screw working propeller (propeller.model: {prop_cfg.get('model')}) induces asymmetric swirl and cannot run "
                "in a half domain; set domain.symmetry: full (or auto)"
            )
    modelled = [d.as_dict() for d in (arr.modelled(symmetry) if arr else [])]
    twin = bool(arr and arr.n_propellers >= 2)

    # ---- bodies of influence: the wave-zone box, the user's own, and what the hull asks for ----
    bois = boi_mod.resolve_bois(cfg, L, T_draft, x_in, x_out, boi_b)
    if auto and ms.get("auto_bois", True):
        have = {b.name for b in bois}
        for d in az.auto_bois(feats, modelled or propeller, face_b, boi_b, V_hi, g, full=(symmetry == "full")):
            if d["name"] not in have:
                bois.append(boi_mod.BOI.from_dict(d))
                have.add(d["name"])
    pmod_boi = str(prop_cfg.get("model") or "none").lower()
    if propeller and pmod_boi in ("disk", "mrf_blade", "mrf", "blade_mrf"):
        # working disk or 3D MRF rotor: cylindrical refinement from inflow plane through near slipstream
        pw = cfg.get("powering") or {}
        bois = [b for b in bois if not boi_mod.is_disk_box(b.name)]
        is_mrf_b = pmod_boi in ("mrf_blade", "mrf", "blade_mrf")
        for i, dk in enumerate(modelled or [propeller]):
            Dp = float(dk["diameter"])
            th = float(pw.get("thickness_over_D") or 0.05) * Dp
            x0 = float(dk["x"]) - (float(pw.get("inflow_offset_over_D") or 0.5) + 0.1) * Dp
            x1 = float(dk["x"]) + (0.75 * Dp if is_mrf_b else 0.35 * Dp)
            sz_b = max(0.035 * Dp, 0.45 * face_b) if is_mrf_b else (th / 3.0)
            bois.append(boi_mod.BOI(
                name=boi_mod.disk_box_name(i, float(dk.get("y") or 0.0), twin), shape="cylinder",
                center=[0.5 * (x0 + x1), float(dk.get("y") or 0.0), float(dk["z"])],
                radius=0.65 * Dp, height=x1 - x0, axis="x", size_mesh=sz_b, auto=True,
                rule="3D MRF propeller slipstream & inflow refinement cylinder" if is_mrf_b else
                     "the working propeller disk: three cells across its thickness, from the inflow plane to behind it"))
    if auto:                                     # the wave-zone box reaches above the bow wave
        hd_hi = az.head(V_hi, g)
        for b in bois:
            if b.name == "boi_wake" and b.shape == "box" and getattr(b, "auto", True):
                top = b.center[2] + 0.5 * b.size[2]
                want = min(max(top, 1.2 * hd_hi), max(top, z_top))
                if want > top + 1e-12:
                    lo = b.center[2] - 0.5 * b.size[2]
                    b.center[2], b.size[2] = 0.5 * (lo + want), want - lo
    if abs(size_factor - 1.0) > 1e-9:            # refinement level: every BOI target size scales with the level
        for b in bois:
            if not boi_mod.is_disk_box(b.name):                 # the disk needs three cells across its thickness at every quality
                b.size_mesh = float(b.size_mesh) * size_factor
    default_box = boi_mod.default_box(dom, L, T_draft, x_in, x_out, boi_b * size_factor, full=(symmetry == "full"))
    boi_box = boi_mod.legacy_box_dict(bois, fallback=default_box)
    band_box = boi_mod.legacy_box_dict([default_box])      # the midplane_finer band follows the hull, not the BOIs
    # the smallest size of the mesh bounds every refinement box (the surface mesh's minimum and the hexcore's smallest
    # cell): a box asking for less is not given it.  The first live self-propelled run (12 November 2026) had the disk's
    # 2.45 mm box meshed at the hull's 15 mm: one cell across the disk, which then carried 2.1 times its load.
    min_size_run = min_b * size_factor
    boi_min = min((float(b.size_mesh) for b in bois if getattr(b, "size_mesh", None)), default=None)
    if boi_min is not None and boi_min < min_size_run * (1 - 1e-9):
        why["min_size"] = (f"{why.get('min_size', 'the hull rule')}; lowered from {min_size_run:.4g} m to the smallest refinement box "
                           f"({boi_min:.4g} m), which the mesh's minimum would otherwise override")
        min_size_run = boi_min
    sizes = {
        "min_size": min_size_run, "max_size": ms["max_size"] * iso,
        "face_size_ship": face_b * size_factor, "boi_size": boi_b * size_factor,
        "prism_first_height": h1_b * size_factor,
        "prism_layers": int(ms["prism_layers"]), "prism_growth": float(ms["prism_growth"]),
        "growth_rate": float(ms.get("growth_rate", 1.2)),
        "curvature_normal_angle": float(ms.get("curvature_normal_angle", 18.0)),
        "size_factor": size_factor,
    }
    head = na.dynamic_head_height(V_size, g)
    n_fs, band, why["prism_layers"] = az.fs_layers(sizes["prism_first_height"], sizes["prism_layers"], sizes["prism_growth"], V_size,
                                                    z_top if auto else float("inf"), T_mid if auto else float("inf"), g,
                                                    fraction=float(ms.get("prism_band_fraction_of_head", 0.44)),     # 0.44: the workshop stack / stagnation rise
                                                    adapt=bool(ms.get("adapt_prism_band_to_speed", True)))
    sizes["prism_layers"] = int(n_fs)
    sizes["prism_band_thickness"] = band
    # ---- hull prism layers from the y+ calculator (sized at V_size) -------------------
    hp = ms.get("hull_prisms", {}) or {}
    # a fixed first height rebuilds the whole design (layer count, last height, transition ratio,
    # y+ at every sweep speed) instead of patching three fields of the auto-sized one
    prism_design = yp_mod.design_from_config(cfg, V_size, L, rho_w, mu_w, sizing_speeds=sweep_speeds or [V],
                                             first_height=float(hp["first_height"]) if hp.get("first_height") else None,
                                             surface_size=sizes["face_size_ship"])
    why["hull_prisms"] = "; ".join(prism_design.rules) if getattr(prism_design, "rules", None) else "configured values"
    sizes.update({
        "hull_prisms_enabled": bool(hp.get("enabled", False)),
        "hull_prism_first_height": prism_design.first_height,
        "hull_prism_layers": int(prism_design.n_layers),
        "hull_prism_growth": float(prism_design.growth),
        "hull_prism_target_yplus": float(prism_design.target_yplus),
    })
    sizes = {k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in sizes.items()}
    sizes["working_unit"] = working_unit_for(sizes["min_size"])
    sizes["auto_size"] = auto
    sizes["derivation"] = why                    # the rule that set each size
    sizes["cells_per_wavelength_lowest_speed"] = float(az.wavelength(max(V_lo, 1e-3), g) / sizes["boi_size"]) if V_lo > 1e-6 else 0.0
    sizes["cells_per_wavelength_top_speed"] = float(az.wavelength(max(V_hi, 1e-3), g) / sizes["boi_size"]) if V_hi > 1e-6 else 0.0
    sizes["wave_sizing_speed"] = float(sweep_mod.wave_speed(cfg, V_lo, V_hi))

    # ---- empirical baseline (regime-adaptive superset of Holtrop-Mennen) -------------
    hm_cfg = cfg.get("holtrop") or {}
    hm_in = na.holtrop_input(hyd, feats, hm_cfg, rho_w, mu_w, g)
    if hasattr(na, "empirical_resistance"):
        hm = na.empirical_resistance(
            hm_in,
            V,
            hyd=hyd.as_dict(),
            feats=feats,
            cfg=cfg,
            include_correlation_allowance=bool(hm_cfg.get("include_correlation_allowance", False)),
        )
    else:
        hm = na.holtrop_resistance(
            hm_in,
            V,
            include_correlation_allowance=bool(hm_cfg.get("include_correlation_allowance", False)),
        )

    full_domain = symmetry == "full"
    params = {
        "source_mesh": str(hull_mesh_path),
        "source_mesh_units_scale": eff_units_scale,
        "auto_setup_diagnostic": auto_diag,
        "symmetry": {"input_kind": sym["kind"], "input_side": sym["side"], "domain": symmetry,
                     "y_symmetry_m": y_sym_shift,
                     "force_factor": 1.0 if full_domain else 2.0, "why": symmetry_why,
                     "note": "full domain: forces and areas are the whole ship; half domain: Fluent values are doubled"},
        "fluids": {"water": {"rho": rho_w, "mu": mu_w, "type": water["type"], "temperature_c": water.get("temperature_c"),
                             "source": water["source"]}, "air": fl["air"]},
        "scale": {"ratio": lam, "speed_at": str((cfg.get("speed") or {}).get("at_scale") or "model"),
                  "V_ship": V * math.sqrt(lam), "L_ship": float(hyd.LWL) * lam},
        "gravity": g,
        "speed": {"V": V, "knots": na.ms_to_knots(V), "Fn": fn, "Re": re, "Cf_ittc57": cf57,
                  "bollard_mode": bool(V <= 1e-6),
                  "kelvin_half_angle_deg": na.KELVIN_HALF_ANGLE_DEG, "transverse_wavelength": na.transverse_wavelength(V, g),
                  "dynamic_head": na.dynamic_head_height(V, g), "sizing_speed": V_size, "sizing_dynamic_head": head},
        "sweep": {"enabled": bool(sweep_speeds), "speeds": sweep_speeds, "sizing_speed": V_size},
        "hydrostatics": hyd.as_dict(),
        "baseline_adjustment": {
            "description": "Apply to the model AFTER frame rotation: rotate the attitude (trim about +y, heel about x, drift about z) through the pivot, then translate so midship -> x=0, centerline -> y=0, and waterline -> z=0",
            "frame_rotation_rows_cfd_axes_in_model": frame_rotation(eff_len_ax, eff_up_ax).tolist(),
            "length_axis": eff_len_ax, "up_axis": eff_up_ax,
            "trim_deg": trim_deg, "heel_deg": heel_deg, "drift_deg": drift_deg,
            "pivot_rotated_model_frame": pivot.tolist(),
            "attitude_matrix_3x3": R_att.tolist(),
            "translate": [dx, dy, dz],
            "matrix_4x4": T_adjust.tolist(),
            "waterline_z_in_rotated_model_frame": z_wl,
            "draughts_at_perpendiculars": draughts,
            "hull_bounds_cfd_frame": hull_cfd_bounds.tolist(),
        },
        "domain": {"symmetry": symmetry, "x_in": x_in, "x_out": x_out, "y_min": y_min, "y_max": y_max, "z_bottom": z_bot, "z_top": z_top,
                   "free_surface_z": 0.0, "single_phase_submerged": single_phase_sub,
                   "boi": boi_box, "bois": [b.to_dict() for b in bois],
                   "midplane_finer_band_z": [band_box["z_min"], band_box["z_max"]],
                   "midplane_finer": bool(ms.get("midplane_finer", True)) and not full_domain and not single_phase_sub,
                   "derivation": dom_why},
        "features": feats,
        "boundaries": {"types": bnd.resolve_types(cfg),
                       "hull_face_groups": {k: v.tolist() for k, v in bnd.hull_face_groups(cfg).items()}},
        "mesh_sizes": sizes,
        "prism_design": prism_design.as_dict(),
        "propeller": propeller,
        **(arr.as_params() if arr else {}),
        "reference_values": {"area": hyd.WSA if full_domain else hyd.WSA / 2.0,
                             "area_note": "full wetted area (full domain)" if full_domain else "half-hull wetted area for the half-model report definitions",
                             "density": rho_w, "velocity": max(V, 1e-3) if V <= 1e-6 else V, "length": L},
        "holtrop_mennen": hm.as_dict(),
        "turbulence": {"intensity": float(cfg["solver"]["turbulence"]["intensity"]),
                       "length_scale": float(cfg["solver"]["turbulence"]["length_scale_L"]) * L},
    }
    # the adjusted full hull (CFD frame) for reference, plots and the heeled hydrostatics
    adj.export(str(out_dir / "hull_cfd_frame_full.stl"))
    # centre of gravity and stability: GM, the attitude at rest, the righting-arm and hydrostatic curves.
    # LCG and KG are fixed to the ship: the level hull's keel and midship move with the attitude.
    from . import stability as stab_mod

    ba = params["baseline_adjustment"]
    if np.allclose(R_att, np.eye(3)):
        ba["level_keel_z"], ba["level_mid_x"] = float(hyd.keel_z), float(hyd.x_mid)
    else:
        ba["level_keel_z"] = float(level.bounds[0, 2])
        try:
            z_lvl = find_waterline(level, volume_m3=hyd.VOLM)
            sec_l = level.section(plane_origin=[0.0, 0.0, z_lvl], plane_normal=[0.0, 0.0, 1.0])
            xs_l = np.asarray(sec_l.vertices)[:, 0] if sec_l is not None else np.asarray(level.vertices)[:, 0]
            ba["level_mid_x"] = 0.5 * (float(xs_l.min()) + float(xs_l.max()))
        except Exception:
            ba["level_mid_x"] = float(pivot[0])
    stab_hyd, stab_mesh, stab_adj, frame = hyd.as_dict(), adj, ba, None
    if abs(heel_deg) > 1e-9 or abs(drift_deg) > 1e-9:
        # a modelled heel or drift is a condition of the run, not of the ship: the stability values are
        # those of the hull at its trim only, re-floated at the same displacement
        try:
            R_t = attitude_matrix(trim_deg, 0.0, 0.0)
            th = level.copy()
            if not np.allclose(R_t, np.eye(3)):
                Rt4 = np.eye(4)
                Rt4[:3, :3] = R_t
                th.apply_transform(trimesh.transformations.translation_matrix(pivot) @ Rt4 @ trimesh.transformations.translation_matrix(-pivot))
            z_t = find_waterline(th, volume_m3=hyd.VOLM)
            hyd_t = hydrostatics_at(th, z_t, rho_w, g)
            tr_t = [-float(hyd_t.x_mid), 0.0, -float(z_t)]
            th.apply_transform(trimesh.transformations.translation_matrix(tr_t))
            th.export(str(out_dir / "hull_stability_frame.stl"))
            stab_hyd, stab_mesh = hyd_t.as_dict(), th
            stab_adj = {"attitude_matrix_3x3": R_t.tolist(), "pivot_rotated_model_frame": pivot.tolist(), "translate": tr_t,
                        "level_keel_z": ba["level_keel_z"], "level_mid_x": ba["level_mid_x"]}
            frame = {"note": f"the hull at its trim only (the modelled heel {heel_deg:g} deg and drift {drift_deg:g} deg removed), "
                             "re-floated at the same displacement", "hydrostatics": stab_hyd, "adjustment": stab_adj}
        except Exception as exc:
            print(f"WARNING: stability on the trim-only hull failed ({exc}); the values are for the hull as modelled")
    stab = stab_mod.compute(cfg, stab_hyd, stab_mesh if stability_curves else None, rho_w, g, adj=stab_adj)
    if frame:
        stab["frame"] = frame
    if stability_curves:
        try:
            stab["figures"] = stab_mod.figures(stab, stab_hyd, out_dir)
        except Exception as exc:
            print(f"WARNING: stability figures not drawn: {exc}")
    params["stability"] = stab
    (out_dir / "hull_params.json").write_text(json.dumps(params, indent=2, default=float), encoding="utf-8")
    (out_dir / "hydrostatics.md").write_text(hydrostatics_markdown(params) + autosize_markdown(params), encoding="utf-8")
    return params


def autosize_markdown(params: dict) -> str:
    """What was found on the hull and the rule that set each size, for hydrostatics.md and the reports."""
    from . import units

    f = params.get("features") or {}
    if not f:
        return ""
    L = float(f.get("LWL") or 1.0)
    tr, bulb = f.get("transom") or {}, f.get("bulb") or {}
    out = ["", "## What was found on the hull", "",
           f"- stern: {'transom' if tr.get('present') else 'pointed (no transom)'}"
           + (f", immersed {units.length(tr.get('immersion'), 3, L)}, {units.length(tr.get('breadth'), 3, L)} wide"
              + (f", Fn_T {tr['Fn_T']:.2f}: {tr['regime']}" if tr.get("Fn_T") else "") if tr.get("immersed") else (", dry at rest" if tr.get("present") else "")),
           f"- bulbous bow: {'yes, ' + format(bulb.get('area', 0.0), '.3g') + ' m² at the FP' if bulb.get('present') else 'no'}",
           f"- flat bottom: {100 * float(f.get('flat_bottom_fraction') or 0.0):.0f} % of the wetted surface; "
           f"parallel middle body: {'yes' if f.get('parallel_body') else 'none'}",
           f"- scale: {f.get('scale')} (Re {float(f.get('Re') or 0.0):.3g}, Fn {float(f.get('Fn') or 0.0):.3g}); transverse wavelength "
           f"{units.length(f.get('wavelength_min'), 3, L)} at the lowest and {units.length(f.get('wavelength_max'), 3, L)} at the highest speed"]
    p = params.get("propeller") or {}
    if p.get("enabled"):
        out.append(f"- propeller disk: x {p['x']:+.4g} m, z {p['z']:+.4g} m, D {units.length(p['diameter'], 3, L)} ({p.get('rule') or p.get('placement')})")
    ms, d = params.get("mesh_sizes") or {}, params.get("domain") or {}
    why = ms.get("derivation") or {}
    out += ["", "## How the set-up was sized", ""]
    for key, label in (("face_size_ship", "hull face size"), ("min_size", "smallest surface size"), ("boi_size", "wave-zone cell size"),
                       ("prism_first_height", "free-surface first cell height")):
        if key in ms:
            out.append(f"- {label}: {units.length(ms[key], 3, L)} — {why.get(key, '')}")
    if "prism_layers" in ms:
        out.append(f"- free-surface band: {ms['prism_layers']} layers, {units.length(ms.get('prism_band_thickness'), 3, L)} — {why.get('prism_layers', '')}")
    if ms.get("hull_prisms_enabled"):
        out.append(f"- hull prism layers: {ms.get('hull_prism_layers')} layers from {units.length(ms.get('hull_prism_first_height'), 3, L)}, "
                   f"target y+ {ms.get('hull_prism_target_yplus'):.0f} — {why.get('hull_prisms', '')}")
    for key, label in (("x_in", "inflow"), ("x_out", "outflow"), ("z_bottom", "bottom"), ("z_top", "top")):
        if key in d:
            out.append(f"- {label} at {d[key]:+.4g} m — {(d.get('derivation') or {}).get(key, '')}")
    for b in d.get("bois") or []:
        if b.get("rule"):
            out.append(f"- refinement box {b.get('name')}: {units.length(b.get('size_mesh'), 3, L)} cells — {b['rule']}")
    return "\n".join(out) + "\n"


def working_unit_for(min_size_m: float) -> str:
    """Fluent Meshing wants the surface minimum size between 0.1 and 10 in the working unit:
    mm up to a 10 mm minimum size (the workshop hull), cm up to 10 cm (hulls of ~3-30 m), else m."""
    if min_size_m * 1000.0 <= 10.0:
        return "mm"
    if min_size_m * 100.0 <= 10.0:
        return "cm"
    return "m"


def hydrostatics_markdown(params: dict) -> str:
    h = params["hydrostatics"]
    s = params["speed"]
    hm = params["holtrop_mennen"]
    rows = [
        ("Waterline length LWL [m]", h["LWL"]), ("Beam at WL BWL [m]", h["BWL"]), ("Draft T [m]", h["T"]),
        ("Length overall LOA [m]", h["LOA"]), ("Displacement volume VOLM [m³]", h["VOLM"]), ("Displacement DISP [t]", h["DISP"] / 1000.0),
        ("Wetted surface WSA [m²]", h["WSA"]), ("Waterplane area AWP [m²]", h["AWP"]), ("Midship area AM [m²]", h["AM"]),
        ("LCB from midship [m] (+fwd)", h["LCB"]), ("LCB [% LWL]", h["LCB_pct"]), ("KB (VCB) [m]", h["VCB"]), ("LCF from midship [m]", h["LCF"]),
        ("BMT [m]", h["BMT"]), ("BML [m]", h["BML"]), ("KMT [m]", h["KMT"]), ("KML [m]", h["KML"]), ("TPC [t/cm]", h["TPC"]), ("MCT1cm [t·m/cm]", h["MCT1cm"]),
        ("CB", h["CB"]), ("CP", h["CP"]), ("CM", h["CM"]), ("CWP", h["CWP"]), ("Freeboard at WL [m]", h["freeboard"]),
        ("Speed [m/s]", s["V"]), ("Speed [kn]", s["knots"]), ("Froude number Fn", s["Fn"]), ("Reynolds number Re", s["Re"]), ("ITTC-57 Cf", s["Cf_ittc57"]),
        ("Holtrop-Mennen R_T [N]", hm["R_T"]), ("Holtrop-Mennen C_T", hm["C_T"]), ("Holtrop (1+k1)", hm["one_plus_k1"]), ("Holtrop P_E [W]", hm["P_E"]),
    ]
    out = ["# Hydrostatics and parametric set-up (NAPA HYD-style)", "", "| Quantity | Value |", "|---|---|"]
    for k, v in rows:
        out.append(f"| {k} | {v:.6g} |")
    d = params["domain"]
    full = d.get("symmetry", "half") == "full"
    out += ["", f"## Computational {'full' if full else 'half'} domain (CFD frame, free surface at z = 0, midship at x = 0)", "",
            f"- x: {d['x_in']:.4g} m (inflow) to {d['x_out']:.4g} m (outflow)",
            (f"- y: {d.get('y_min', -d['y_max']):.4g} m (port side) to {d['y_max']:.4g} m (starboard side)" if full
             else f"- y: 0 (midplane/symmetry) to {d['y_max']:.4g} m (side)"),
            f"- z: {d['z_bottom']:.4g} m (bottom) to {d['z_top']:.4g} m (top)",
            "", "## Bodies of influence (CFD frame)", ""]
    for b in d.get("bois", []):
        out.append(f"- {b['name']}: {boi_mod.BOI.from_dict(b).describe()}; target size {b['size_mesh']:.4g} m"
                   + ("" if b.get("enabled", True) else " (disabled)"))
    out += ["", "## Mesh sizes (metres)", ""]
    for k, v in params["mesh_sizes"].items():
        out.append(f"- {k}: {v}")
    pd = params.get("prism_design")
    if pd:
        out += ["", f"## Hull prism layers (sized at V = {pd['speed']:.4g} m/s for y+ = {pd['target_yplus']:.3g})", "",
                f"- first height {pd['first_height']*1e3:.4g} mm, {pd['n_layers']} layers, growth {pd['growth']}, stack {pd['total_thickness']*1e3:.4g} mm "
                f"(flat-plate boundary layer at the stern {pd['bl_thickness']*1e3:.4g} mm)"]
        for v, y in (pd.get("yplus_by_speed") or {}).items():
            out.append(f"- y+ at {v} m/s: {y:.1f}")
    sw = params.get("sweep") or {}
    if sw.get("enabled"):
        out += ["", "## Speed sweep", "", f"- speeds [m/s]: {', '.join(f'{v:.4g}' for v in sw['speeds'])}; mesh sized for {sw['sizing_speed']:.4g} m/s"]
    pr = params.get("propeller")
    if pr:
        out += ["", "## Propeller plane (nominal wake)", "",
                f"- x = {pr['x']:.4g} m, y = {pr['y']:.4g} m, z = {pr['z']:.4g} m, D = {pr['diameter']:.4g} m, hub {pr['hub_diameter']:.4g} m"]
    if params.get("stability"):
        from . import stability as stab_mod

        out += ["", stab_mod.markdown(h, params["stability"]).rstrip()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":  # small CLI for standalone use
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="Hydrostatics + water baseline from a hull mesh")
    ap.add_argument("config")
    ap.add_argument("hull_mesh")
    ap.add_argument("--out", default="results/hydro")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    p = compute_parametric_setup(cfg, a.hull_mesh, a.out)
    print(json.dumps({k: p[k] for k in ("speed", "domain", "mesh_sizes")}, indent=2))
    print((Path(a.out) / "hydrostatics.md").read_text(encoding="utf-8"))
