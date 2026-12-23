"""
post_pyfluent.py — results extraction and reporting (PyFluent field data,
reduction API, report definitions, Fluent graphics and PyFluent-Visualization).

What the workshop did (and this module automates):
  * drag coefficient monitor (cd_drag) and friction coefficient expression (cf_friction),
  * iso-surface water-vof = 0.5 ('free-surface') with a z-coordinate contour,
  * iso-surface on the hull ('interface-line') and an XY plot of z vs x,
  * comparison with the ITTC-57 line.

What this module adds for the WDB still-water resistance task:
  * pressure / viscous force split -> C_T, C_F, C_P, C_R, C_W estimate, R_T, P_E,
  * vertical force and pitch moment (fixed-attitude sinkage/trim indicators),
  * Holtrop-Mennen baseline next to the CFD values,
  * optional ITTC-78 extrapolation to full scale,
  * CSV/JSON/Markdown outputs and matplotlib figures that need no Fluent GUI.
"""

from __future__ import annotations

from collections import Counter
import csv
import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import naval_arch as na
from . import progress
from .solver_pyfluent import StageLog, _close_session, _first_number, _pick, _try, discover_zones, launch_solver

VOF_FIELDS = ["water-vof", "vof-water", "water-volume-fraction", "volume-fraction-water", "phase-2-vof"]
YPLUS_FIELDS = ["y-plus", "yplus", "wall-yplus"]
PRESSURE_FIELDS = ["pressure", "static-pressure"]
WALL_SHEAR_FIELDS = ["wall-shear", "wall-shear-stress"]


# --------------------------------------------------------------------------------------
# force extraction
# --------------------------------------------------------------------------------------
def expression_value(solver, name: str) -> Optional[float]:
    """Evaluate a named expression (None when it does not exist or cannot be evaluated;
    named_expressions.compute() prints only and returns nothing, so it is no fallback)."""
    ne = solver.settings.setup.named_expressions
    try:
        if name not in list(ne.get_object_names()):
            return None
        return _first_number(ne[name].get_value())
    except Exception:
        return None



def wetted_area_from_fields(solver, ship: List[str], cache: Optional[dict] = None) -> Optional[float]:
    """Sum of face area x water volume fraction over the hull zones (field-data route)."""
    total, found = 0.0, False
    for z in ship:
        vof = scalar_on_surface(solver, z, VOF_FIELDS, node_value=False, cache=cache)
        verts, conn = surface_mesh(solver, z, cache=cache)
        areas = _cached_face_areas(z, verts, conn, cache=cache) if verts is not None else None
        if vof is None or areas is None or areas.size != vof.size:
            continue
        total += float(np.sum(areas * np.clip(vof, 0.0, 1.0)))
        found = True
    return total if found and total > 0 else None


def water_only_hull_forces(solver, ship: List[str], params: dict, fp_ref: Optional[Sequence[float]] = None,
                           fv_ref: Optional[Sequence[float]] = None, cache: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """Integrate wetted-water and dry-air pressure (minus hydrostatic head rho_w g max(-z, 0)) and wall-shear
    forces over the hull faces weighted by alpha_water = clip(vof, 0, 1).  Returns None when face fields are absent."""
    rho_w = float((params.get("fluids") or {}).get("water", {}).get("rho", 998.2))
    g = float(params.get("gravity", 9.81))
    verts, polys, ff = _merge_zone_surfaces(
        solver,
        list(ship),
        {
            "pressure": PRESSURE_FIELDS,
            "vof": VOF_FIELDS,
            "wss_x": ["x-wall-shear"],
            "wss_y": ["y-wall-shear"],
            "wss_z": ["z-wall-shear"],
        },
        cache=cache,
    )
    if verts is None or not polys:
        return None
    p = ff.get("pressure")
    vof = ff.get("vof")
    wss_x = ff.get("wss_x")
    if p is None or vof is None or not np.isfinite(p).any() or not np.isfinite(vof).any():
        return None
    cen, A = _face_geometry(verts, polys)
    n_faces = len(polys)
    if p.size != n_faces or vof.size != n_faces:
        return None
    p_clean = np.nan_to_num(np.asarray(p, dtype=float), nan=0.0)
    alpha_w = np.clip(np.nan_to_num(np.asarray(vof, dtype=float), nan=0.0), 0.0, 1.0)
    alpha_a = 1.0 - alpha_w
    raw_px = float(np.sum(p_clean * A[:, 0]))
    if fp_ref is not None and abs(float(fp_ref[0])) > 1e-12 and abs(raw_px) > 1e-12:
        sgn_p = -1.0 if (raw_px * float(fp_ref[0]) < 0.0) else 1.0
    else:
        out_of_hull = float(np.sum(A[:, 1] * np.sign(cen[:, 1]))) >= 0.0
        sgn_p = -1.0 if out_of_hull else 1.0
    head = rho_w * g * np.clip(-cen[:, 2], 0.0, None)
    p_dyn = p_clean - head
    fp_face_water = (sgn_p * p_dyn * alpha_w)[:, None] * A
    fp_water = np.sum(fp_face_water, axis=0)
    fp_air = np.sum((sgn_p * p_dyn * alpha_a)[:, None] * A, axis=0)

    has_wss = wss_x is not None and wss_x.size == n_faces and np.isfinite(wss_x).any()
    if has_wss:
        wy = ff.get("wss_y")
        wz = ff.get("wss_z")
        tau = np.column_stack([
            np.nan_to_num(wss_x, nan=0.0),
            np.nan_to_num(wy, nan=0.0) if (wy is not None and wy.size == n_faces) else np.zeros(n_faces),
            np.nan_to_num(wz, nan=0.0) if (wz is not None and wz.size == n_faces) else np.zeros(n_faces),
        ])
        am = np.linalg.norm(A, axis=1)
        raw_vx = float(np.sum(tau[:, 0] * am))
        if fv_ref is not None and abs(float(fv_ref[0])) > 1e-12 and abs(raw_vx) > 1e-12:
            sgn_v = -1.0 if (raw_vx * float(fv_ref[0]) < 0.0) else 1.0
        else:
            sgn_v = 1.0
        fv_face_water = (sgn_v * alpha_w * am)[:, None] * tau
        fv_water = np.sum(fv_face_water, axis=0)
        fv_air = np.sum((sgn_v * alpha_a * am)[:, None] * tau, axis=0)
    elif fv_ref is not None:
        w_frac = float(np.sum(alpha_w * np.linalg.norm(A, axis=1)) / max(np.sum(np.linalg.norm(A, axis=1)), 1e-30))
        fv_water = np.asarray(fv_ref, dtype=float)[:3] * w_frac
        fv_air = np.asarray(fv_ref, dtype=float)[:3] * (1.0 - w_frac)
        fv_face_water = np.zeros_like(fp_face_water)
    else:
        return None

    m_water_co = np.sum(np.cross(cen, fp_face_water + fv_face_water), axis=0)

    return {
        "F_pressure_water": fp_water.tolist(),
        "F_viscous_water": fv_water.tolist(),
        "M_water_about_co": m_water_co.tolist(),
        "F_pressure_air": fp_air.tolist(),
        "F_viscous_air": fv_air.tolist(),
        "air_drag_model_N": float(fp_air[0] + fv_air[0]),
        "water_drag_model_N": float(fp_water[0] + fv_water[0]),
        "has_air_faces": bool(np.any(alpha_a > 1e-6)),
    }


def hull_forces(solver, zones: dict, log: StageLog, full_domain: bool = False, params: Optional[dict] = None,
                cache: Optional[dict] = None) -> Dict[str, Any]:
    """Pressure/viscous force vectors and pitch moment on the (half) hull in N, N·m."""
    S = solver.settings
    ship = zones["ship"]
    out: Dict[str, Any] = {}

    # 1) reduction API (preferred: gives the pressure/viscous split directly)
    try:
        red = solver.fields.reduction
        locs = [S.setup.boundary_conditions.wall[z] for z in ship]
        fp = np.array(red.pressure_force(locations=locs), dtype=float).ravel()[:3]
        fv = np.array(red.viscous_force(locations=locs), dtype=float).ravel()[:3]
        out.update({"F_pressure": fp.tolist(), "F_viscous": fv.tolist(), "M_origin": [0.0, 0.0, 0.0], "source": "reduction"})
        log(f"reduction: Fp={fp.round(5).tolist()} Fv={fv.round(5).tolist()}")
    except Exception as exc:
        log(f"reduction API unavailable ({exc}); falling back to report definitions")

    # 2) report definitions (always computed: workshop monitors)
    rd = S.solution.report_definitions
    if "rz_vertical_force" not in rd.lift.get_object_names():
        rd.lift["rz_vertical_force"] = {"zones": ship, "force_vector": [0, 0, 1], "report_output_type": "Lift Force"}
    if "my_pitch_moment" not in rd.moment.get_object_names():
        rd.moment["my_pitch_moment"] = {"zones": ship, "mom_center": [0, 0, 0], "mom_axis": [0, 1, 0], "report_output_type": "Moment"}
    if full_domain:                     # roll and yaw of the whole hull (a half model's cancel with its mirror image)
        for nm, axis in (("mx_roll_moment", [1, 0, 0]), ("mz_yaw_moment", [0, 0, 1])):
            if nm not in rd.moment.get_object_names():
                try:
                    rd.moment[nm] = {"zones": ship, "mom_center": [0, 0, 0], "mom_axis": axis, "report_output_type": "Moment"}
                except Exception as exc:
                    log(f"report {nm} not created: {exc}")
    reps = {}
    existing = set()
    for kind in ("drag", "lift", "moment", "expression", "single_valued_expression", "surface"):
        try:
            existing |= set(getattr(rd, kind).get_object_names())
        except Exception:
            pass
    for name in ("cd_drag", "rt_drag_force", "cf_friction", "rv_viscous_drag", "rp_pressure_drag",
                 "cz_vertical", "cm_pitch", "rz_vertical_force", "my_pitch_moment", "wetted_area_mon",
                 "mx_roll_moment", "mz_yaw_moment"):
        if name not in existing:
            continue
        try:
            val = rd.compute(report_defs=[name])[0][name][0]
            reps[name] = float(val)
        except Exception as exc:
            log(f"report {name} not available: {exc}")
    out["reports"] = reps
    for name in ("friction_coefficient", "friction_force_x"):
        v = expression_value(solver, name)
        if v is not None:
            out[name] = float(v)
    # dynamic wetted area: water volume fraction integrated over the hull faces
    wa = wetted_area_from_fields(solver, ship, cache=cache)
    if wa:
        out["wetted_area"] = wa
        log(f"dynamic wetted area from the face data: {wa:.6g} m^2")

    if "F_pressure" not in out:
        rt = reps.get("rt_drag_force")
        fx_v = out.get("friction_force_x")
        if rt is None or fx_v is None:
            raise RuntimeError("Could not obtain hull forces from Fluent")
        out["F_viscous"] = [fx_v, 0.0, 0.0]
        out["F_pressure"] = [rt - fx_v, 0.0, 0.0]
        out["M_origin"] = [0.0, reps.get("my_pitch_moment", 0.0), 0.0]
        out["source"] = "report-definitions"
    if params is not None:
        try:
            wo = water_only_hull_forces(solver, ship, params, fp_ref=out["F_pressure"], fv_ref=out["F_viscous"], cache=cache)
            if wo is not None:
                out["F_pressure_water"] = wo["F_pressure_water"]
                out["F_viscous_water"] = wo["F_viscous_water"]
                out["water_only_model"] = wo
        except Exception as exc:
            log(f"water-only face force split skipped: {exc}")
    if "rz_vertical_force" in reps:
        out["F_vertical_total"] = reps["rz_vertical_force"]
    else:
        out["F_vertical_total"] = float(out["F_pressure"][2] + out["F_viscous"][2])
    out["M_pitch_total"] = reps.get("my_pitch_moment") if reps.get("my_pitch_moment") is not None else float(out["M_origin"][1])
    out["M_roll_total"], out["M_yaw_total"] = reps.get("mx_roll_moment"), reps.get("mz_yaw_moment")
    return out


# --------------------------------------------------------------------------------------
# free-surface extraction
# --------------------------------------------------------------------------------------
def make_surfaces(solver, zones: dict, log: StageLog) -> Dict[str, str]:
    S = solver.settings
    iso = S.results.surfaces.iso_surface
    names = {}
    for name, where in (("free-surface", {"zones": zones.get("fluid") or []}), ("interface-line", {"surfaces": zones["ship"]})):
        try:
            if name not in iso.get_object_names():
                iso.create(name)
            fld = _pick(iso[name].field, ["water-vof", "vof-water", "water-volume-fraction", "volume-fraction-water", "phase-2-vof"], "water-vof")
            iso[name].field = fld
            iso[name].iso_values = [0.5]
            for k, v in where.items():
                if v:
                    setattr(iso[name], k, v)
            names[name] = fld
            log(f"iso-surface {name}: {fld} = 0.5 {where}")
        except Exception as exc:
            log(f"iso-surface {name} failed: {exc}")
    return names


def surface_vertices(solver, surface: str) -> Optional[np.ndarray]:
    try:
        from ansys.fluent.core import SurfaceDataType, SurfaceFieldDataRequest

        req = SurfaceFieldDataRequest(surfaces=[surface], data_types=[SurfaceDataType.Vertices])
        data = solver.fields.field_data.get_field_data(req)
        return np.asarray(data[surface].vertices, dtype=float)
    except Exception:
        return None


def surface_mesh(solver, surface: str, cache: Optional[dict] = None):
    """Vertices (n,3) and flat VTK-style connectivity of a Fluent surface, or (None, None)."""
    key = ("mesh", surface)
    if cache is not None and key in cache:
        return cache[key]
    try:
        from ansys.fluent.core import SurfaceDataType, SurfaceFieldDataRequest

        req = SurfaceFieldDataRequest(surfaces=[surface], data_types=[SurfaceDataType.Vertices, SurfaceDataType.FacesConnectivity],
                                      flatten_connectivity=True)
        data = solver.fields.field_data.get_field_data(req)
        d = data[surface]
        verts = np.asarray(d.vertices, dtype=float)
        conn = np.asarray(d.connectivity, dtype=np.int64).ravel()
        res = (verts, conn)
    except Exception:
        res = (None, None)
    if cache is not None:
        cache[key] = res
    return res


def scalar_on_surface(solver, surface: str, field_names: List[str], node_value: bool = False,
                      cache: Optional[dict] = None) -> Optional[np.ndarray]:
    """First available scalar field of ``field_names`` on ``surface`` (face or node values)."""
    key = ("scalar", surface, tuple(field_names), bool(node_value))
    if cache is not None and key in cache:
        return cache[key]
    try:
        from ansys.fluent.core import ScalarFieldDataRequest
    except Exception:
        return None
    out = None
    for fld in field_names:
        fld_key = ("scalar_one", surface, fld, bool(node_value))
        if cache is not None and fld_key in cache:
            arr = cache[fld_key]
            if arr is not None and arr.size:
                out = arr
                break
            continue
        try:
            req = ScalarFieldDataRequest(field_name=fld, surfaces=[surface], node_value=node_value, boundary_value=True)
            data = solver.fields.field_data.get_field_data(req)
            arr = np.asarray(data[surface], dtype=float).ravel()
            if cache is not None:
                cache[fld_key] = arr if arr.size else None
            if arr.size:
                out = arr
                break
        except Exception:
            if cache is not None:
                cache[fld_key] = None
            continue
    if cache is not None:
        cache[key] = out
    return out


def _conn_offsets(conn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (header_positions, face_sizes) for a flat VTK-style connectivity array."""
    c = np.asarray(conn, dtype=np.int64).ravel()
    n = c.size
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    k0 = int(c[0])
    if k0 >= 3 and n % (k0 + 1) == 0:
        pos = np.arange(0, n, k0 + 1, dtype=np.int64)
        if np.all(c[pos] == k0):
            return pos, np.full(pos.size, k0, dtype=np.int64)
    pos_list: List[int] = []
    sizes_list: List[int] = []
    i = 0
    while i < n:
        k = int(c[i])
        pos_list.append(i)
        sizes_list.append(max(k, 0))
        i += 1 + max(k, 0)
    return np.asarray(pos_list, dtype=np.int64), np.asarray(sizes_list, dtype=np.int64)


def _cached_face_areas(surface: str, verts: np.ndarray, conn: np.ndarray, cache: Optional[dict] = None) -> Optional[np.ndarray]:
    key = ("areas", surface)
    if cache is not None and key in cache:
        return cache[key]
    a = _face_areas(verts, conn)
    if cache is not None:
        cache[key] = a
    return a


def _face_areas(verts: np.ndarray, conn: np.ndarray) -> Optional[np.ndarray]:
    """Areas of the polygons in a flat connectivity array (vectorized fan triangulation)."""
    if verts is None or conn is None:
        return None
    c = np.asarray(conn, dtype=np.int64).ravel()
    if c.size == 0:
        return None
    v = np.asarray(verts, dtype=float)
    n_verts = len(v)
    hdr, sizes = _conn_offsets(c)
    n_faces = len(sizes)
    if n_faces == 0:
        return np.zeros(0, dtype=float)
    valid = (sizes >= 3) & (hdr + 1 + sizes <= c.size)
    if not np.any(valid):
        return np.zeros(n_faces, dtype=float)
    f_ids = np.nonzero(valid)[0]
    n_tris = sizes[valid] - 2
    m = int(n_tris.sum())
    tri_starts = np.zeros(len(n_tris) + 1, dtype=np.int64)
    np.cumsum(n_tris, out=tri_starts[1:])
    local_j = np.arange(m, dtype=np.int64) - np.repeat(tri_starts[:-1], n_tris) + 1
    base = np.repeat(hdr[valid] + 1, n_tris)
    i0 = c[base]
    i1 = c[base + local_j]
    i2 = c[base + local_j + 1]
    owner = np.repeat(f_ids, n_tris)
    in_bounds = (i0 >= 0) & (i0 < n_verts) & (i1 >= 0) & (i1 < n_verts) & (i2 >= 0) & (i2 < n_verts)
    if not np.all(in_bounds):
        bad_faces = np.unique(owner[~in_bounds])
        keep = in_bounds & ~np.isin(owner, bad_faces)
        i0, i1, i2, owner = i0[keep], i1[keep], i2[keep], owner[keep]
    if owner.size == 0:
        return np.zeros(n_faces, dtype=float)
    tri_a = 0.5 * np.linalg.norm(np.cross(v[i1] - v[i0], v[i2] - v[i0]), axis=1)
    return np.bincount(owner, weights=tri_a, minlength=n_faces).astype(float)


def _write_vtp(path: Path, verts: np.ndarray, conn: np.ndarray, scalars: Dict[str, np.ndarray], point_data: bool = False) -> Optional[str]:
    """Save a surface with cell scalars (or point scalars with ``point_data``) as .vtp (PyVista) or .npz (fallback)."""
    try:
        import pyvista as pv

        poly = pv.PolyData(verts, conn, deep=True)
        for k, v in scalars.items():
            v = np.asarray(v, dtype=float).ravel()
            if point_data and v.size == poly.n_points:
                poly.point_data[k] = v
            elif not point_data and v.size == poly.n_cells:
                poly.cell_data[k] = v
            elif v.size == poly.n_points:
                poly.point_data[k] = v
        poly.save(str(path))
        return str(path)
    except Exception:
        p = path.with_suffix(".npz")
        np.savez(p, vertices=verts, connectivity=conn, **{k: np.asarray(v) for k, v in scalars.items()})
        return str(p)


# --------------------------------------------------------------------------------------
# wall y+ report and nominal wake
# --------------------------------------------------------------------------------------
def yplus_report(solver, zones: dict, params: dict, out_dir: Path, log: StageLog,
                 cache: Optional[dict] = None) -> Dict[str, Any]:
    """y+ statistics on the hull (area weighted), histogram and the hull surface coloured by y+."""
    from . import yplus as yp

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    S = solver.settings
    out: Dict[str, Any] = {}
    rd = S.solution.report_definitions
    reps = {}
    for name in ("yplus_avg", "yplus_max", "yplus_min"):
        try:
            reps[name] = float(rd.compute(report_defs=[name])[0][name][0])
        except Exception:
            pass
    if reps:
        out["reports"] = reps
    values, areas, verts_all, conn_all = [], [], [], []
    offset = 0
    wet_total, dry_total = 0.0, 0.0
    for z in zones["ship"]:
        v = scalar_on_surface(solver, z, YPLUS_FIELDS, node_value=False, cache=cache)
        verts, conn = surface_mesh(solver, z, cache=cache)
        if v is None:
            continue
        a = _cached_face_areas(z, verts, conn, cache=cache) if verts is not None else None
        if a is not None and a.size != v.size:
            a = None
        # only the wetted faces count: y+ on the air-wetted part of the hull is meaningless and
        # would bias the statistics (the hull reaches up to the top of the air block)
        vof = scalar_on_surface(solver, z, VOF_FIELDS, node_value=False, cache=cache)
        if vof is not None and vof.size == v.size:
            wet = vof >= 0.5
            if a is not None:
                wet_total += float(a[wet].sum())
                dry_total += float(a[~wet].sum())
            v = np.where(wet, v, np.nan)                # masked faces drop out of the statistics (finite filter)
        values.append(v)
        areas.append(a if a is not None else np.ones_like(v))
        if verts is not None and conn is not None and conn.size:
            c = conn.copy()
            hdr, _sz = _conn_offsets(c)
            if offset != 0 and hdr.size:
                mask = np.ones(c.size, dtype=bool)
                mask[hdr] = False
                c[mask] += offset
            verts_all.append(verts)
            conn_all.append(c)
            offset += len(verts)
    sizes = params.get("mesh_sizes", {})
    target = float(sizes["hull_prism_target_yplus"]) if sizes.get("hull_prisms_enabled") and sizes.get("hull_prism_target_yplus") else None
    if values:
        v = np.concatenate(values)
        a = np.concatenate(areas)
        stats = yp.yplus_statistics(v, a if a.size == v.size else None, target=target)
        stats["wetted_area_used"] = wet_total if wet_total else None
        stats["dry_area_excluded"] = dry_total if (wet_total or dry_total) else None
        out["stats"] = stats
        out["verdict"] = yp.verdict(stats)
        fig = yp.yplus_figure(stats, out_dir / "yplus_histogram.png")
        out["figure"] = fig
        if verts_all:
            out["hull_surface"] = _write_vtp(out_dir / "hull_yplus.vtp", np.vstack(verts_all), np.concatenate(conn_all), {"y+": v})   # NaN = dry hull
        log(f"y+ on the hull: area-weighted mean {stats['area_weighted_mean']:.1f}, p5 {stats['p5']:.1f}, p95 {stats['p95']:.1f}, "
            f"{100 * stats['fraction_in_band']:.0f} % within {stats['band'][0]:g}..{stats['band'][1]:g} -> {out['verdict']}")
    elif reps:
        out["stats"] = {"n": None, "area_weighted_mean": reps.get("yplus_avg"), "mean": reps.get("yplus_avg"), "max": reps.get("yplus_max"),
                        "min": reps.get("yplus_min"), "target": target, "band": [0.5 * target, 2.0 * target] if target else [30.0, 300.0],
                        "fraction_in_band": float("nan")}
        out["verdict"] = "unknown"
        log(f"y+ on the hull (report definitions only): mean {reps.get('yplus_avg')}, max {reps.get('yplus_max')}")
    else:
        log("y+ field not available on the hull")
    return out


def nominal_wake_report(solver, zones: dict, params: dict, out_dir: Path, log: StageLog, cfg: Optional[dict] = None) -> Dict[str, Any]:
    """Create the propeller plane in Fluent, pull u_x (and the water fraction) and integrate the wake."""
    from . import wake as wk

    prop = params.get("propeller")
    if not prop or not prop.get("enabled", True):
        return {}
    disk = wk.PropellerDisk(**{k: v for k, v in prop.items() if k in wk.PropellerDisk.__dataclass_fields__})
    S = solver.settings
    name = "prop-plane"
    try:
        ps = S.results.surfaces.plane_surface
        if name not in ps.get_object_names():
            ps.create(name)
        ps[name].method = "yz-plane"
        ps[name].x = float(disk.x)
    except Exception as exc:
        log(f"propeller plane surface failed: {exc}")
        return {"error": str(exc)}
    verts = surface_vertices(solver, name)
    node = True
    u = scalar_on_surface(solver, name, ["x-velocity", "axial-velocity"], node_value=True)
    if verts is None or u is None or len(u) != len(verts):
        node = False
        # node/face mismatch: try face values with the face centroids
        try:
            from ansys.fluent.core import SurfaceDataType, SurfaceFieldDataRequest

            req = SurfaceFieldDataRequest(surfaces=[name], data_types=[SurfaceDataType.FacesCentroid])
            sd = solver.fields.field_data.get_field_data(req)[name]
            cen = next((getattr(sd, a) for a in ("centroid", "centroids", "face_centroids", "faces_centroid") if hasattr(sd, a)), None)
            verts = np.asarray(cen, dtype=float).reshape(-1, 3)
            u = scalar_on_surface(solver, name, ["x-velocity", "axial-velocity"], node_value=False)
        except Exception as exc:
            log(f"propeller plane data unavailable: {exc}")
            return {"error": "no plane data"}
    if verts is None or u is None or len(u) != len(verts):
        log("propeller plane: velocity and vertex counts do not match; wake skipped")
        return {"error": "data mismatch"}
    vof = scalar_on_surface(solver, name, ["water-vof", "vof-water", "water-volume-fraction", "volume-fraction-water", "phase-2-vof"], node_value=node)
    if vof is not None and len(vof) != len(u):
        vof = None
    uy = scalar_on_surface(solver, name, ["y-velocity"], node_value=node)
    uz = scalar_on_surface(solver, name, ["z-velocity"], node_value=node)
    if uy is not None and len(uy) != len(u):
        uy = None
    if uz is not None and len(uz) != len(u):
        uz = None
    hand = str((prop or {}).get("hand") or "right")
    V = float(params["speed"]["V"])
    half = params.get("symmetry", {}).get("domain", "half") != "full"
    try:
        hull = None
        stl = out_dir.parent / "hydro" / "hull_cfd_frame_full.stl"
        if stl.exists():                               # the closed hull: disk cells inside it are masked, not filled
            try:
                import trimesh

                hull = trimesh.load(str(stl))
            except Exception as exc:
                log(f"closed hull not read for the wake mask: {exc}")
        c_eff = cfg or {}
        app_wake_cfg = c_eff.get("appendages") or ((c_eff.get("holtrop") or {}).get("appendages")) or params.get("appendages")
        alpha_sh = float(
            (prop or {}).get("shaft_inclination_deg")
            or ((c_eff.get("propeller") or {}).get("shaft_inclination_deg"))
            or (((c_eff.get("blade_studio") or {}).get("inputs") or {}).get("shaft_inclination_deg"))
            or 0.0
        )
        if abs(alpha_sh) > 1e-6 and uy is not None and uz is not None:
            res = wk.extract_tilted_shaft_plane_wake(
                verts, u, uy, uz, disk, V, alpha_shaft_deg=alpha_sh, water_vof=vof,
                half_model=half, hull=hull, hand=hand, appendages=app_wake_cfg,
            )
        else:
            res = wk.nominal_wake(
                verts, u, disk, V, water_vof=vof, half_model=half, hull=hull,
                u_y=uy, u_z=uz, hand=hand, appendages=app_wake_cfg,
            )
        if res.get("statement"):
            log(f"nominal wake: {res['statement']}")
    except Exception as exc:
        log(f"nominal wake integration failed: {exc}")
        return {"error": str(exc)}
    res["figure"] = wk.wake_figure(res, out_dir / "nominal_wake.png")
    res["csv"] = wk.write_wake_csv(res, out_dir)
    res["_plane"] = {"points": np.asarray(verts, dtype=float), "u_over_V": np.asarray(u, dtype=float) / V, "vof": vof}
    try:
        g = res["grid"]
        surf = wk.disk_polydata(disk, values=np.asarray(g["u_over_V"]))
        surf.save(str(out_dir / "propeller_disk_wake.vtp"))
        res["disk_surface"] = str(out_dir / "propeller_disk_wake.vtp")
    except Exception as exc:
        log(f"disk surface not written: {exc}")
    log(f"nominal wake at x = {disk.x:.3f} m: w_n = {res['w_nominal']:.3f} (u/V mean {res['u_mean_over_V']:.3f}), {res['n_points']} plane points")
    out = {k: v for k, v in res.items() if k != "grid"}
    # the other propellers: in a full domain each disk of the pair on the same plane (its own files, '_port'); in a half
    # domain the port propeller is the starboard one's mirror image, so its wake is the same
    from . import arrangement as arr_mod

    arr = arr_mod.from_params(params)
    out["n_propellers"] = arr.n_propellers if arr is not None else 1
    others = []
    if arr is not None and arr.n_propellers >= 2:
        for d in arr.modelled("half" if half else "full")[1:]:
            if abs(float(d.x) - float(disk.x)) > 1e-9 * max(1.0, abs(float(disk.x))):
                log(f"nominal wake of {d.name}: on another plane, not computed")
                continue
            try:
                dk = wk.PropellerDisk(x=d.x, y=d.y, z=d.z, diameter=d.diameter, hub_diameter=d.hub_diameter, name=d.name)
                port_hand = str(getattr(d, "hand", None) or hand)
                if abs(alpha_sh) > 1e-6 and uy is not None and uz is not None:
                    r2 = wk.extract_tilted_shaft_plane_wake(
                        verts, u, uy, uz, dk, V, alpha_shaft_deg=alpha_sh, water_vof=vof,
                        half_model=half, hull=hull, hand=port_hand, appendages=app_wake_cfg,
                    )
                else:
                    r2 = wk.nominal_wake(
                        verts, u, dk, V, water_vof=vof, half_model=half, hull=hull,
                        u_y=uy, u_z=uz, hand=port_hand, appendages=app_wake_cfg,
                    )
                stem = "nominal_wake_port" if d.y < 0 else f"nominal_wake_{d.name}"
                r2["figure"] = wk.wake_figure(r2, out_dir / f"{stem}.png")
                r2["csv"] = wk.write_wake_csv(r2, out_dir, stem=stem)
                try:
                    g2 = r2["grid"]
                    surf2 = wk.disk_polydata(dk, values=np.asarray(g2["u_over_V"]))
                    p2_vtp = out_dir / f"propeller_disk_wake_{'port' if d.y < 0 else d.name}.vtp"
                    surf2.save(str(p2_vtp))
                    r2["disk_surface"] = str(p2_vtp)
                except Exception:
                    pass
                others.append({k: v for k, v in r2.items() if k != "grid"})
                log(f"nominal wake of {d.name} (y {d.y:+.4g} m): w_n = {r2['w_nominal']:.3f}")
            except Exception as exc:
                log(f"nominal wake of {d.name} failed: {exc}")
        if half:
            out["other_propellers"] = "the port propeller is the starboard one's mirror image in a half domain: the same wake, mirrored"
    out["others"] = others
    return out


def transom_waterline(verts: Optional[np.ndarray], transom: Optional[dict], L: float) -> Dict[str, Any]:
    """The water line on the transom face (iso-line points in the transom plane): its mean level and how
    much of the immersed transom is wet.  No points there: the transom runs dry (the flow leaves its lower
    edge)."""
    tr = transom or {}
    if not tr.get("present"):
        return {}
    out: Dict[str, Any] = {"present": True, "immersion_at_rest": float(tr.get("immersion") or 0.0), "Fn_T": tr.get("Fn_T"),
                           "regime_expected": tr.get("regime")}
    if verts is None or len(verts) == 0:
        return out
    on = np.abs(verts[:, 0] - float(tr.get("x", 0.0))) <= 2e-4 * L       # in the transom plane (the side line only touches it)
    z_bot = float(tr.get("z_bottom", 0.0))
    if on.sum() >= 3:
        z = verts[on, 2]
        out.update({"water_level_z": float(z.mean()), "water_level_min": float(z.min()), "water_level_max": float(z.max()),
                    "wetted_height": float(max(0.0, z.mean() - z_bot)), "points": int(on.sum())})
        imm = out["immersion_at_rest"]
        frac = out["wetted_height"] / imm if imm > 0 else None
        out["wetted_fraction_of_rest"] = frac
        out["state"] = "wet" if frac is not None and frac > 0.7 else ("partly wet" if frac is not None and frac > 0.1 else "dry")
    else:
        out.update({"wetted_height": 0.0, "wetted_fraction_of_rest": 0.0, "state": "dry", "points": int(on.sum())})
    out["statement"] = ("The transom runs dry: the flow leaves its lower edge." if out["state"] == "dry" else
                        f"The transom is {out['state']}: the water stands {1e3 * out['wetted_height']:.3g} mm above its lower edge "
                        f"({100 * (out.get('wetted_fraction_of_rest') or 0):.0f} % of its immersion at rest)."
                        if out["wetted_height"] < 0.5 else
                        f"The transom is {out['state']}: the water stands {out['wetted_height']:.3g} m above its lower edge "
                        f"({100 * (out.get('wetted_fraction_of_rest') or 0):.0f} % of its immersion at rest).")
    return out


def wave_profile_on_hull(verts: np.ndarray, L: float, n_bins: int = 200, transom_x: Optional[float] = None) -> np.ndarray:
    """Bin the iso-line vertices along x -> (x, x/L, z, z/L).  The points in the plane of a transom
    (``transom_x``) are the water line across the transom face, not the profile along the side: they are
    left out (see :func:`transom_waterline`), so the profile does not end in a false drop at the stern."""
    if verts is None or len(verts) == 0:
        return np.zeros((0, 4))
    if transom_x is not None:
        keep = verts[:, 0] < float(transom_x) - 1e-3 * L
        if keep.sum() >= 3:
            verts = verts[keep]
    order = np.argsort(verts[:, 0])
    v = verts[order]
    edges = np.linspace(v[0, 0], v[-1, 0], n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (v[:, 0] >= edges[i]) & (v[:, 0] <= edges[i + 1])
        if m.any():
            x = float(v[m, 0].mean())
            z = float(v[m, 2].mean())
            rows.append((x, x / L, z, z / L))
    return np.array(rows)


def wave_profiles_by_side(verts: Optional[np.ndarray], L: float, transom_x: Optional[float] = None, n: int = 200) -> Dict[str, Any]:
    """The wave profile of each side of the hull (a full domain: starboard y > 0, port y < 0), each binned as
    :func:`wave_profile_on_hull`, and how far they differ on the x range they share: the largest and the rms
    difference of the elevation (starboard minus port) and where the largest is.  {} with fewer than ten points
    on a side (a half model has one side)."""
    if verts is None or len(verts) == 0:
        return {}
    sides = {}
    for side, m in (("starboard", verts[:, 1] > 0.0), ("port", verts[:, 1] < 0.0)):
        if int(m.sum()) >= 10:
            sides[side] = wave_profile_on_hull(verts[m], L, transom_x=transom_x)
    if len(sides) < 2 or any(len(p) < 3 for p in sides.values()):
        return {}
    s, p = sides["starboard"], sides["port"]
    lo, hi = max(s[:, 0].min(), p[:, 0].min()), min(s[:, 0].max(), p[:, 0].max())
    out: Dict[str, Any] = {"profiles": sides}
    if hi > lo:
        xs = np.linspace(lo, hi, n)
        dz = np.interp(xs, s[:, 0], s[:, 2]) - np.interp(xs, p[:, 0], p[:, 2])
        k = int(np.argmax(np.abs(dz)))
        out.update(max_abs_difference_m=float(abs(dz[k])), at_x_m=float(xs[k]), rms_difference_m=float(np.sqrt(np.mean(dz ** 2))),
                   max_abs_difference_over_L=float(abs(dz[k]) / L),
                   z_max={k2: float(v[:, 2].max()) for k2, v in sides.items()})
    return out


def period_mean_coefficients(hist: Dict[str, np.ndarray], full_ship: dict, min_window: int = 200,
                             total_iterations: Optional[int] = None) -> Dict[str, Any]:
    """C_T, C_F and C_P as means over whole periods of the drag monitor's own oscillation (the last two
    periods, or the last ``min_window`` iterations when the drag does not oscillate), and the iterative
    uncertainty U_I = half the range over that window (ITTC 7.5-03-01-01).  The final-iteration values of
    ``full_ship`` are scaled by mean / last of the monitors, so the reference area and the symmetry factor
    stay those of the force integration."""
    from .convergence import dominant_period, swing

    cd = next((np.asarray(v, dtype=float) for k, v in hist.items() if k.lower().startswith("cd_drag")), None)
    if cd is None or full_ship.get("C_T") is None or not len(cd) or not np.isfinite(cd[-1]) or abs(float(cd[-1])) < 1e-12:
        return {}
    it = hist.get("iteration")
    step = 1.0
    if it is not None and len(it) >= 2:
        diffs = np.diff(np.asarray(it, dtype=float))
        pos = diffs[diffs > 0]
        if pos.size:
            step = max(1.0, float(np.median(pos)))
    if total_iterations is not None and it is not None and len(it) == len(cd):
        if float(total_iterations) - float(it[-1]) > max(2.0 * step, 10.0):
            return {}
    min_samples_total = max(10, int(round(50.0 / step)))
    if len(cd) < min_samples_total:
        return {}
    min_win_samples = max(2, int(round(min_window / step)))
    cf = next((np.asarray(v, dtype=float) for k, v in hist.items() if k.lower().startswith("cf_friction")), None)
    per = None
    for span in (int(round(1000.0 / step)), int(round(600.0 / step))):
        if span >= 16:
            per, _s = dominant_period(cd[-min(len(cd), span):])
            if per is not None:
                break
    seg = None
    if per is None:                                  # a slow swing with only a couple of periods: its own mean crossings
        per_s, ups = swing(cd)
        if per_s is not None and len(ups) >= 2:
            k = min(2, len(ups) - 1)
            seg = (ups[-1 - k], ups[-1])
            per = per_s
            per_iters = per_s * step
            basis = f"{k} whole period{'s' if k > 1 else ''} of {per_iters:.0f} iterations, between the drag's mean crossings"
    if seg is not None:
        W = seg[1] - seg[0]
    elif per is not None and 2.0 * per <= len(cd):
        W = int(round(2.0 * per))
        basis = f"two periods of {per * step:.0f} iterations"
    else:
        W, basis = min(len(cd), min_win_samples), "no oscillation found: the last iterations"
    a, b = seg if seg is not None else (len(cd) - W, len(cd))
    w = cd[a:b]
    if not len(w):
        return {}
    mean = float(np.mean(w))
    if not np.isfinite(mean) or abs(mean) < 1e-12:
        return {}
    k = float(full_ship["C_T"]) / float(cd[-1])                 # the monitor scaled to the force integration's C_T
    lo, hi = sorted((float(w.min()), float(w.max())))
    win_iters = int(round(W * step))
    per_iters_out = float(per * step) if per is not None else None
    out = {"window": win_iters, "period": per_iters_out, "basis": basis,
           "cd_mean": mean, "cd_last": float(cd[-1]), "cd_min": lo, "cd_max": hi, "u_i_pct": 50.0 * float(w.max() - w.min()) / abs(mean),
           "C_T": k * mean, "C_T_min": min(k * lo, k * hi), "C_T_max": max(k * lo, k * hi),
           "last_vs_mean_pct": 100.0 * (float(cd[-1]) / mean - 1.0)}
    if it is not None and len(it) == len(cd):
        out["iterations"] = [int(it[a]), int(it[b - 1])]
    if cf is not None and len(cf) >= W and full_ship.get("C_F") is not None and np.isfinite(cf[-1]) and abs(float(cf[-1])) >= 1e-12:
        cfw = cf[seg[0]:seg[1]] if seg is not None and len(cf) == len(cd) else cf[-W:]
        out["C_F"] = float(full_ship["C_F"]) * float(np.mean(cfw)) / float(cf[-1])
        out["C_P"] = out["C_T"] - out["C_F"]
    if full_ship.get("R_total") is not None:
        kr = float(full_ship["R_total"]) / float(cd[-1])
        out["R_total"] = kr * mean
        out["R_total_min"], out["R_total_max"] = min(kr * lo, kr * hi), max(kr * lo, kr * hi)
    return out


def swing_over(pm: Dict[str, Any]) -> str:
    """What the window of :func:`period_mean_coefficients` covers, in words: "1 whole period of 361 iterations
    (iterations 431 to 791)", or "the last 200 iterations (no whole swing of the drag found)"."""
    its = pm.get("iterations")
    if pm.get("period"):
        return str(pm.get("basis") or "").replace(", between the drag's mean crossings", "") + (f" (iterations {its[0]} to {its[1]})" if its else "")
    return f"the last {pm.get('window')} iterations (" + (f"iterations {its[0]} to {its[1]}; " if its else "") + "no whole swing of the drag found)"


def swing_range(pm: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The drag over that window: R_T and C_T as (min, mean, max), and the window in words.  None for a result written
    before the minimum and the maximum were kept."""
    if not pm or pm.get("R_total_min") is None or pm.get("C_T_min") is None:
        return None
    return {"R_T": (float(pm["R_total_min"]), float(pm["R_total"]), float(pm["R_total_max"])),
            "C_T": (float(pm["C_T_min"]), float(pm["C_T"]), float(pm["C_T_max"])), "over": swing_over(pm),
            "whole": bool(pm.get("period"))}


def swing_sentence(pm: Dict[str, Any], force=None) -> str:
    """One sentence on the swing: "Over 1 whole period of 361 iterations (iterations 431 to 791) R_T runs from 10.9 N to
    13.0 N, mean 11.96 N." ``force`` formats a force (default "x.xxxx N").  "" without the range."""
    s = swing_range(pm)
    if s is None:
        return ""
    f = force or (lambda x: f"{x:.4g} N")
    lo, mean, hi = s["R_T"]
    return f"Over {s['over']} R_T runs from {f(lo)} to {f(hi)}, mean {f(mean)}."


def ittc78_from_period_mean(results: Dict[str, Any], cfg: dict) -> bool:
    """When the drag swings (a period was found): the ship's resistance extrapolated from the model's period-mean C_T
    instead of the last iteration's, with the same settings; the last iteration's extrapolation kept beside it
    (``ittc78_final_iteration``).  True when it was redone.  With a swinging drag the last iteration lands anywhere on
    the swing: the fourth live self-propelled run extrapolated 18.05 N where the period mean was 18.80 N."""
    pm = results.get("coefficients_period_mean") or {}
    e = results.get("ittc78") or {}
    if not e or not pm.get("period") or not pm.get("C_T") or e.get("C_TM_basis"):
        return False
    from . import tank

    x = tank.extrapolation(cfg)
    c_tm_pm = float(pm["C_T"])
    wo = results.get("water_only") or {}
    fs_last = results.get("full_ship_last") or results.get("full_ship") or {}
    if e.get("c_t_model_source") == "water_only" and wo.get("C_T") and fs_last.get("C_T"):
        c_tm_pm = c_tm_pm * (float(wo["C_T"]) / float(fs_last["C_T"]))
    new = na.ittc78_extrapolate(c_t_model=c_tm_pm, re_model=float(e["Re_model"]), one_plus_k=float(e["one_plus_k"]), scale=float(e["scale"]),
                                speed_ship=float(e["speed_ship"]), length_ship=float(e["length_ship"]), wetted_area_ship=float(e["wetted_area_ship"]),
                                rho_ship=float(e.get("rho_ship") or 1025.87), mu_ship=float(e.get("mu_ship") or 1.2222e-3),
                                roughness_ks=float(x.get("roughness_ks", 150e-6)), c_aa=float(e.get("C_AA") or 0.0))
    for k in ("one_plus_k_source", "air_note", "c_t_model_source", "air_drag_model_excluded_N"):
        if k in e:
            new[k] = e[k]
    new["C_TM_basis"] = f"the model's C_T as the mean over {pm['basis']}"
    results["ittc78_final_iteration"] = e
    results["ittc78"] = new
    return True


HEADLINE_SCALED = ("C_T", "C_F", "C_P", "C_R", "C_W_estimate", "R_total", "R_pressure", "R_viscous", "P_E")


def headline_from_period_mean(results: Dict[str, Any]) -> bool:
    """With a whole swing of the drag found: the run's resistance and coefficients (``full_ship``) become their means
    over it, as the ship's ITTC-78 extrapolation already takes them; the last iteration's are kept in
    ``full_ship_last``.  The vertical force and the pitch moment stay the last iteration's (the free hull's estimate
    uses them).  Always from the last iteration's values, so a repeat (a recomputed mean) gives the same.  True when
    the headline is a mean.  Asked on 17 November: the last iteration lands anywhere on a swing of ±15 to 20 %."""
    pm = results.get("coefficients_period_mean") or {}
    last = results.get("full_ship_last") or results.get("full_ship") or {}
    if not pm.get("period") or pm.get("C_T") is None or not last.get("C_T"):
        if results.get("full_ship_last"):                 # a repeat that found no whole swing: back to the last iteration
            results["full_ship"] = dict(results.pop("full_ship_last"))
            results["full_ship"].pop("drag_basis", None)
        return False
    results["full_ship_last"] = dict(last)
    fs = dict(last)
    ratio = float(pm["C_T"]) / float(last["C_T"])
    fs["C_T"] = float(pm["C_T"])
    cf = float(pm["C_F"]) if pm.get("C_F") is not None else (float(last["C_F"]) if last.get("C_F") is not None else None)
    if cf is not None:
        fs["C_F"] = cf
        fs["C_P"] = fs["C_R"] = fs["C_T"] - cf
    if last.get("C_W_estimate") is not None:                # C_T - (1+k) C_F,ITTC-57: the friction line stays
        fs["C_W_estimate"] = float(last["C_W_estimate"]) + fs["C_T"] - float(last["C_T"])
    if last.get("R_total") is not None:
        fs["R_total"] = float(pm.get("R_total") or float(last["R_total"]) * ratio)
        if last.get("R_viscous") is not None and cf is not None and last.get("C_F"):
            fs["R_viscous"] = float(last["R_viscous"]) * cf / float(last["C_F"])
            fs["R_pressure"] = fs["R_total"] - fs["R_viscous"]
        elif last.get("R_pressure") is not None:
            fs["R_pressure"], fs["R_viscous"] = float(last["R_pressure"]) * ratio, float(last.get("R_viscous") or 0.0) * ratio
    if last.get("P_E") is not None:
        fs["P_E"] = float(last["P_E"]) * ratio                # R_T V
    fs["drag_basis"] = f"the mean over {swing_over(pm)}"
    results["full_ship"] = fs
    return True


def headline_is_mean(results: Dict[str, Any]) -> bool:
    """The run's R_T and coefficients are means over a whole swing (a result from before 17 November: the last
    iteration)."""
    return bool(results.get("full_ship_last")) and bool(((results.get("full_ship") or {}).get("drag_basis") or "").startswith("the mean"))


def headline_note(results: Dict[str, Any], force=None) -> str:
    """One sentence on what the run's R_T and coefficients are: means over the whole swing (its range and the last
    iteration beside them), or the last iteration's (with the spread over the last iterations, where kept).  "" for a
    result with no mean at all."""
    pm = results.get("coefficients_period_mean") or {}
    s = swing_range(pm)
    f = force or (lambda x: f"{x:.4g} N")
    if headline_is_mean(results):
        last = (results.get("full_ship_last") or {}).get("R_total")
        rng = f": R_T runs from {f(s['R_T'][0])} to {f(s['R_T'][2])} over it" if s else ""
        return (f"R_T and the coefficients are means over {s['over'] if s else swing_over(pm)}{rng}"
                + (f" (the last iteration {f(last)})" if last is not None else "") + ".")
    if s is None:
        return ""
    over = s["over"].replace("; no whole swing of the drag found)", ")").replace(" (no whole swing of the drag found)", "")
    if s["whole"]:                                        # a result from before: the mean was kept beside the last iteration
        return f"R_T and the coefficients are the last iteration's; over {over} R_T runs from {f(s['R_T'][0])} to {f(s['R_T'][2])}, mean {f(s['R_T'][1])}."
    return (f"R_T and the coefficients are the last iteration's: no whole swing of the drag was found; over {over} R_T ran from "
            f"{f(s['R_T'][0])} to {f(s['R_T'][2])}, mean {f(s['R_T'][1])}.")


def write_csv(path: Path, header: List[str], rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.8g}" if isinstance(x, float) else x for x in r])


def parse_report_file(path: Path) -> Dict[str, np.ndarray]:
    """Fluent report file -> {column: array}."""
    if not path.exists():
        return {}
    import re

    cols, data = None, []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        toks = re.findall(r'"([^"]*)"', s)
        if toks:
            # Fluent 2026 R1 writes: "coefficients-rfile" / "Iteration" "cd_drag etc.." / ("Iteration" "cd_drag" ...)
            # the last quoted line before the numbers is the column header
            if len(toks) > 1 and not data:
                cols = toks
            continue
        try:
            data.append([float(x) for x in s.split()])
        except ValueError:
            continue
    if not data:
        return {}
    if cols is not None and any(len(r) == len(cols) for r in data):
        width = len(cols)
    else:
        multi = Counter(len(r) for r in data if len(r) >= 2)
        width = multi.most_common(1)[0][0] if multi else Counter(len(r) for r in data).most_common(1)[0][0]
    rows = []
    for r in data:
        if len(r) != width:
            continue
        # a lower iteration number than the row before: a state read back after a blow-up (or a re-initialised run);
        # the rows it supersedes are dropped, so the history is the one the solve went on with
        while rows and r[0] <= rows[-1][0]:
            rows.pop()
        rows.append(r)
    if not rows:
        return {}
    arr = np.array(rows)
    if cols is None or len(cols) != arr.shape[1]:
        cols = ["iteration"] + [f"col{i}" for i in range(1, arr.shape[1])]
    cols = ["iteration" if c.lower() in ("iteration", "iter", "time step", "flow-time") else c for c in cols]
    return {c: arr[:, i] for i, c in enumerate(cols)}


def report_history(report_file: Path) -> Dict[str, np.ndarray]:
    """The monitor history of a solve while it may be being continued: the report file, with the rows the
    running continuation has written so far (they are in ``<name>_from_<iteration>.out`` until it ends and
    are merged into the report file then)."""
    report_file = Path(report_file)
    hist = parse_report_file(report_file)
    try:
        t_main = report_file.stat().st_mtime if report_file.exists() else 0.0
        parts = [p for p in report_file.parent.glob(report_file.stem + "_from_*.out") if p.stat().st_mtime > t_main]
    except OSError:
        return hist
    if not parts:
        return hist
    new = parse_report_file(max(parts, key=lambda p: p.stat().st_mtime))
    if not new or "iteration" not in new:
        return hist
    if not hist or "iteration" not in hist or len(hist["iteration"]) == 0:
        return new
    if len(new["iteration"]) > 0 and float(new["iteration"][0]) <= 1.0 < float(hist["iteration"][-1]):
        new = dict(new, iteration=new["iteration"] + float(hist["iteration"][-1]))
    keep = hist["iteration"] < new["iteration"][0]
    return {k: np.concatenate([hist[k][keep], new[k]]) for k in hist if k in new}


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def centreline_profile(x: np.ndarray, y: np.ndarray, z: np.ndarray, L: float, band: float = 0.01,
                       step: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    """The wave elevation along the centre line of the domain, from the free-surface points within ``band`` L of it:
    the mean elevation in bins ``step`` L long, against x/L from the stern (0) to the bow (1), both made
    dimensionless by L. Bins without a point (where the hull is) are NaN, so a plotted line breaks there."""
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    near = np.abs(y) < band * L
    if near.sum() < 4:
        return np.zeros(0), np.zeros(0)
    xl = (0.5 * L - x[near]) / L
    edges = np.arange(xl.min(), xl.max() + step, step)
    k = np.clip(np.digitize(xl, edges) - 1, 0, len(edges) - 2)
    n = np.bincount(k, minlength=len(edges) - 1).astype(float)
    sz = np.bincount(k, weights=z[near] / L, minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        zc = np.where(n > 0, sz / np.maximum(n, 1.0), np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), zc


def figures(out_dir: Path, hist: Dict[str, np.ndarray], profile: np.ndarray, fs: Optional[np.ndarray], L: float,
            log: StageLog, mirror: bool = True, attitude: Optional[Dict[str, Any]] = None,
            window: int = 200, V: Optional[float] = None, wall: Optional[Dict[str, np.ndarray]] = None,
            sides: Optional[Dict[str, np.ndarray]] = None) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        log(f"matplotlib unavailable: {exc}")
        return []
    made = []
    if hist:
        it = hist.get("iteration", next(iter(hist.values())))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for key, ax, lab in (("cd_drag", axes[0], "C_d (Fluent drag coefficient)"), ("cf_friction", axes[1], "C_f (expression)")):
            col = next((c for c in hist if c.startswith(key)), None)
            if col:
                ax.plot(it, hist[col], lw=1.2, label="every iteration")
                y = np.asarray(hist[col], dtype=float)
                w = max(2, min(int(window), len(y)))
                if len(y) > w:                      # the moving mean over the window of the steady-drag check (a line needs more samples than it)
                    mm = np.convolve(y, np.ones(w) / w, mode="valid")
                    ax.plot(np.asarray(it)[w - 1:], mm, lw=1.6, color="#C2410C", label=f"mean of the last {w}")
                    ax.legend(fontsize=8)
                ax.set_xlabel("iteration")
                ax.set_ylabel(lab)
                ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / "convergence_cd_cf.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p))
        # the other loads: vertical force and pitch moment, and the fastest flow in the domain
        panels = [(k, lab) for k, lab in (("cz_vertical", "C_z (vertical force coefficient)"), ("cm_pitch", "C_m (pitch moment about the CG)"),
                                          ("v_max", "fastest flow in the domain [m/s]")) if k in hist]
        if panels:
            fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
            for ax, (k, lab) in zip(axes[0], panels):
                ax.plot(it, hist[k], lw=1.1)
                if k == "v_max" and V:
                    ax.axhline(2.0 * V, color="#64748B", ls="--", lw=1, label="2 × ship speed")
                    ax.legend(fontsize=8)
                ax.set_xlabel("iteration")
                ax.set_ylabel(lab)
                ax.grid(alpha=0.3)
            fig.tight_layout()
            p = out_dir / "forces_history.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            made.append(str(p))
        from .histories import force_shares, moving_mean

        sh = force_shares(hist)
        if sh is not None and np.isfinite(sh["shear_pct"]).sum() > 2:
            fig, ax = plt.subplots(figsize=(9, 3.8))
            for key, lab, col in (("shear_pct", "shear on the wall (friction)", "#1D4ED8"), ("pressure_pct", "pressure", "#C2410C")):
                ax.plot(sh["iteration"], sh[key], lw=1.0, color=col, alpha=0.45, label=f"{lab}, every iteration")
                k, mm = moving_mean(sh[key], window)
                if len(mm):
                    ax.plot(sh["iteration"][k], mm, lw=1.8, color=col, label=f"{lab}, mean of the last {max(2, int(window))}")
            ax.set_ylim(0, 100)
            ax.set_xlabel("iteration")
            ax.set_ylabel("share of the drag [%]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="best")
            ax.set_title("Where the drag comes from: the shear and pressure shares at every iteration", fontsize=10)
            fig.tight_layout()
            p = out_dir / "force_shares.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            made.append(str(p))
    if wall is not None and len(wall.get("iteration", [])) > 2:
        from .histories import moving_mean

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        axes[0].plot(wall["iteration"], np.asarray(wall["wall_time_s"]) / 3600.0, lw=1.4, color="#1B365D")
        axes[0].set_ylabel("wall time since the start [h]")
        per = np.asarray(wall["s_per_iteration"], dtype=float)
        axes[1].plot(wall["iteration"], per, lw=0.8, color="#64748B", alpha=0.6, label="between printed iterations")
        k, mm = moving_mean(per, max(5, min(50, len(per) // 10)))
        if len(mm):
            axes[1].plot(wall["iteration"][k], mm, lw=1.6, color="#C2410C", label="moving mean")
            axes[1].legend(fontsize=8)
        axes[1].set_ylabel("seconds per iteration")
        for ax in axes:
            ax.set_xlabel("iteration")
            ax.grid(alpha=0.3)
        fig.suptitle("Wall time of the solve", fontsize=10)
        fig.tight_layout()
        p = out_dir / "wall_time.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p))
    if attitude is not None and len(attitude.get("iteration", [])) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        axes[0].plot(attitude["iteration"], 1e3 * np.asarray(attitude["sinkage_m"]), lw=1.2, color="#1D4ED8")
        axes[0].set_ylabel("sinkage at midship [mm] (down +)")
        axes[1].plot(attitude["iteration"], attitude["trim_deg"], lw=1.2, color="#047857")
        axes[1].set_ylabel("trim [deg] (bow down +)")
        for ax in axes:
            ax.set_xlabel("iteration")
            ax.grid(alpha=0.3)
        fig.suptitle("Sinkage (heave) and trim (pitch) the free hull would take, at every iteration", fontsize=10)
        fig.tight_layout()
        p = out_dir / "attitude_history.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p))
    if profile is not None and len(profile):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(profile[:, 0], profile[:, 2], lw=1.5, label="CFD wave profile on hull" + (" (both sides' mean)" if sides else ""))
        for side, col in (("starboard", "#047857"), ("port", "#B91C1C")):           # a full domain: each side on its own
            if sides and side in sides and len(sides[side]):
                ax.plot(sides[side][:, 0], sides[side][:, 2], lw=1.0, ls="--", color=col, label=f"{side} side")
        ax.set_xlabel("x [m]  (bow at -L/2, flow +x)")
        ax.set_ylabel("free-surface elevation z [m]")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p = out_dir / "wave_profile_hull.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p))
    if fs is not None and len(fs) > 50:
        try:
            import matplotlib.tri as mtri

            x, y, z = fs[:, 0], fs[:, 1], fs[:, 2]
            if mirror:
                xm, ym, zm = np.concatenate([x, x]), np.concatenate([y, -y]), np.concatenate([z, z])
            else:
                xm, ym, zm = x, y, z
            tri = mtri.Triangulation(xm, ym)
            fig, ax = plt.subplots(figsize=(11, 5))
            lim = float(np.percentile(np.abs(zm), 99.5))
            c = ax.tricontourf(tri, zm, levels=np.linspace(-lim, lim, 41), cmap="jet", extend="both")
            fig.colorbar(c, ax=ax, label="free-surface elevation z [m]")
            ax.set_aspect("equal")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_title("Wave pattern (iso-surface water-vof = 0.5" + (", mirrored about y = 0)" if mirror else ", full domain)"))
            fig.tight_layout()
            p = out_dir / "wave_pattern.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            made.append(str(p))
            # the free surface seen from above over the wave profile, both against x/L from the stern (0) to the bow (1):
            # the profile on the hull and along the centre line of the domain ahead of and behind it
            if profile is not None and len(profile):
                xs = lambda xx: (0.5 * L - np.asarray(xx, dtype=float)) / L        # noqa: E731 - bow at -L/2 -> 1, stern at +L/2 -> 0
                fig = plt.figure(figsize=(11, 7.8))
                gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.025], height_ratios=[1.2, 1], hspace=0.28, wspace=0.03)
                a1 = fig.add_subplot(gs[0, 0])
                a2 = fig.add_subplot(gs[1, 0], sharex=a1)
                cax = fig.add_subplot(gs[0, 1])
                c = a1.tricontourf(mtri.Triangulation(xs(xm), ym / L), zm / L, levels=np.linspace(-lim / L, lim / L, 41), cmap="jet", extend="both")
                fig.colorbar(c, cax=cax, label="elevation z/L")
                a1.set_aspect("equal", adjustable="datalim")
                a1.set_ylabel("y/L")
                a1.set_title("Free surface seen from above (to scale)")
                a1.tick_params(labelbottom=False)
                xc, zc = centreline_profile(x, y, z, L)
                if np.isfinite(zc).sum() > 3:
                    a2.plot(xc, zc, color="#B91C1C", lw=1.3, label="centre line of the domain (ahead of and behind the hull)")
                a2.plot(xs(profile[:, 0]), profile[:, 2] / L, color="#1D4ED8", lw=1.7, label="on the hull")
                for a in (a1, a2):
                    a.axvline(0.0, color="#64748B", lw=0.8)
                    a.axvline(1.0, color="#64748B", lw=0.8)
                a2.set_xlabel("x/L from the stern (0) to the bow (1); the flow comes from the right")
                a2.set_ylabel("wave elevation z/L")
                a2.grid(alpha=0.3)
                a2.legend(fontsize=8)
                a2.set_title("Wave profile")
                p = out_dir / "free_surface_profile.png"
                fig.savefig(p, dpi=150, bbox_inches="tight")
                plt.close(fig)
                made.append(str(p))
                try:                                # the profiles as numbers
                    np.savetxt(out_dir / "wave_profile_hull_xl.csv", np.column_stack([xs(profile[:, 0]), profile[:, 2] / L]),
                               delimiter=",", header="x_over_L_from_stern,z_over_L", comments="")
                    ok = np.isfinite(zc)
                    if ok.sum() > 3:
                        np.savetxt(out_dir / "wave_profile_centreline_xl.csv", np.column_stack([xc[ok], zc[ok]]),
                                   delimiter=",", header="x_over_L_from_stern,z_over_L", comments="")
                except Exception as exc:
                    log(f"wave profile tables not written: {exc}")
        except Exception as exc:
            log(f"wave pattern figure failed: {exc}")
    return made


def fluent_pictures(solver, zones: dict, out_dir: Path, cfg: dict, log: StageLog) -> List[str]:
    """Workshop-style contour of z-coordinate on the free surface, saved by Fluent itself."""
    made = []
    S = solver.settings
    try:
        gr = S.results.graphics
        if gr.picture.use_window_resolution.is_active():
            gr.picture.use_window_resolution = False
        res = cfg.get("post", {}).get("picture_resolution", [1920, 1080])
        gr.picture.x_resolution, gr.picture.y_resolution = int(res[0]), int(res[1])
        if "wave-elevation" not in gr.contour.get_object_names():
            gr.contour.create("wave-elevation")
        gr.contour["wave-elevation"] = {"field": "z-coordinate", "surfaces_list": ["free-surface"], "filled": True,
                                        "node_values": True, "boundary_values": True}
        c = gr.contour["wave-elevation"]
        # colour range = the wave elevation on the free surface; Fluent's default is the global
        # range of z over the whole domain (z_bottom .. z_top), which hides the waves completely
        fs = surface_vertices(solver, "free-surface")
        zr = (float(np.nanmin(fs[:, 2])), float(np.nanmax(fs[:, 2]))) if fs is not None and len(fs) else None
        if zr and zr[1] - zr[0] > 1e-6:
            _try(log, f"contour range {zr[0]:+.4f} .. {zr[1]:+.4f} m", lambda: c.range_option.set_state(
                {"option": "auto-range-off", "auto_range_off": {"minimum": zr[0], "maximum": zr[1], "clip_to_range": False}}))
        else:
            _try(log, "contour local range", lambda: c.range_option.set_state({"option": "auto-range-on", "auto_range_on": {"global_range": False}}))
        _try(log, "mirror about midplane", lambda: setattr(gr.views, "mirror_zones", [z for z in zones["symmetry"] if z.startswith("midplane")]))
        c.display()
        # Fluent's "front" view looks along the z axis (x to the right, y up): the plan view of a
        # z-up hull ("top" looks along y and shows the free surface edge-on)
        _try(log, "plan view", lambda: gr.views.restore_view(view_name="front"))
        hull_line = surface_vertices(solver, "interface-line")
        if hull_line is not None and len(hull_line):
            x0, x1 = float(np.nanmin(hull_line[:, 0])), float(np.nanmax(hull_line[:, 0]))
            L_h = max(x1 - x0, 1e-6)
            width = 2.6 * L_h                                   # hull plus about one length of wake
            height = width * float(res[1]) / float(res[0])
            target = [0.5 * (x0 + x1) + 0.4 * L_h, 0.0, 0.0]
            cam = gr.views.camera

            def _frame():                                   # camera entries are RealList settings in 2026 R1
                cam.target = target
                cam.position = [target[0], target[1], 6.0 * L_h]
                cam.up_vector = [0.0, 1.0, 0.0]
                cam.field = [width, height]
            if _try(log, f"camera framed on the hull (width {width:.3g} m)", _frame) is None:
                _try(log, "auto scale", gr.views.auto_scale)
        p = out_dir / "fluent_wave_elevation_contour.png"
        gr.picture.save_picture(file_name=str(p))
        made.append(str(p))
        log(f"Fluent picture saved: {p}")
    except Exception as exc:
        log(f"Fluent picture skipped: {exc}")
    # PyFluent-Visualization (PyVista/Qt) rendering of the same contour.  Opt-in only:
    # it opens a pyvistaqt window, which must happen in the main thread of a process
    # without another Qt application (so never from the hullres GUI worker thread).
    import threading

    if cfg.get("post", {}).get("pyfluent_visualization", False) and threading.current_thread() is threading.main_thread():
        try:
            from ansys.fluent.visualization import Contour, GraphicsWindow

            c = Contour(solver=solver, field="z-coordinate", surfaces=["free-surface"])
            w = GraphicsWindow()
            w.add_graphics(c)
            p = out_dir / "pyvista_wave_elevation.svg"
            w.save_graphics(str(p))
            made.append(str(p))
        except Exception as exc:
            log(f"PyFluent-Visualization rendering skipped: {exc}")
    return made


# --------------------------------------------------------------------------------------
# CFD surfaces for the 3-D views (interactive HTML report, GUI viewport)
# --------------------------------------------------------------------------------------
def _polygons(conn: np.ndarray):
    """Flat VTK-style connectivity -> list of index arrays (one per polygon)."""
    polys, i, n = [], 0, int(conn.size)
    while i < n:
        k = int(conn[i])
        polys.append(np.asarray(conn[i + 1:i + 1 + k], dtype=np.int64))
        i += 1 + k
    return polys


def _poly_arrays(polys) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a sequence of polygon vertex-index arrays into (flat_indices, offsets, lengths)."""
    n_polys = len(polys)
    if n_polys == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    lengths = np.fromiter((len(p) for p in polys), dtype=np.int64, count=n_polys)
    offsets = np.zeros(n_polys + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    total = int(offsets[-1])
    if total == 0:
        return np.zeros(0, dtype=np.int64), offsets, lengths
    flat = np.concatenate([np.asarray(p, dtype=np.int64).ravel() for p in polys if len(p)])
    return flat, offsets, lengths


def _triangulate(polys) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized fan triangulation of polygons -> ((m, 3) triangles, polygon owner index)."""
    flat, offsets, lengths = _poly_arrays(polys)
    valid = lengths >= 3
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    f_ids = np.nonzero(valid)[0]
    n_tris = lengths[valid] - 2
    m = int(n_tris.sum())
    tri_starts = np.zeros(len(n_tris) + 1, dtype=np.int64)
    np.cumsum(n_tris, out=tri_starts[1:])
    local_j = np.arange(m, dtype=np.int64) - np.repeat(tri_starts[:-1], n_tris) + 1
    poly_start = np.repeat(offsets[:-1][valid], n_tris)
    tris = np.column_stack([flat[poly_start], flat[poly_start + local_j], flat[poly_start + local_j + 1]])
    owner = np.repeat(f_ids, n_tris)
    return tris.astype(np.int64), owner.astype(np.int64)


def _edges(polys) -> np.ndarray:
    """Unique polygon edges -> (e, 2) vertex pairs (vectorized surface-mesh wireframe)."""
    flat, offsets, lengths = _poly_arrays(polys)
    valid = lengths >= 2
    if not np.any(valid):
        return np.zeros((0, 2), dtype=np.int64)
    if not np.all(valid):
        polys = [p for p in polys if len(p) >= 2]
        flat, offsets, lengths = _poly_arrays(polys)
    next_pos = np.arange(len(flat), dtype=np.int64) + 1
    next_pos[offsets[1:] - 1] = offsets[:-1]
    a, b = flat, flat[next_pos]
    keep = a != b
    if not np.any(keep):
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.column_stack([np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])])
    return np.unique(pairs, axis=0).astype(np.int64).reshape(-1, 2)


def _face_to_vertex(n_vertices: int, polys, face_values: np.ndarray) -> np.ndarray:
    """Average face values onto the vertices they touch (vectorized; NaN faces do not count)."""
    if n_vertices <= 0:
        return np.zeros(0, dtype=float)
    flat, _offsets, lengths = _poly_arrays(polys)
    v = np.asarray(face_values, dtype=float).ravel()
    n_use = min(len(lengths), v.size)
    if n_use == 0 or flat.size == 0:
        return np.full(n_vertices, np.nan, dtype=float)
    if n_use < len(lengths):
        lengths = lengths[:n_use]
        flat = flat[:int(lengths.sum())]
    v_rep = np.repeat(v[:n_use], lengths)
    ok = np.isfinite(v_rep) & (flat >= 0) & (flat < n_vertices)
    if not np.any(ok):
        return np.full(n_vertices, np.nan, dtype=float)
    acc = np.bincount(flat[ok], weights=v_rep[ok], minlength=n_vertices).astype(float)
    cnt = np.bincount(flat[ok], minlength=n_vertices).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = acc / cnt
    out[cnt == 0] = np.nan
    return out


def _merge_zone_surfaces(solver, names: List[str], fields: Dict[str, List[str]], cache: Optional[dict] = None):
    """Vertices, polygons and face fields of several Fluent surfaces merged into one."""
    verts_all, polys_all, face_fields = [], [], {k: [] for k in fields}
    offset = 0
    for z in names:
        verts, conn = surface_mesh(solver, z, cache=cache)
        if verts is None or conn is None or conn.size == 0:
            continue
        poly_key = ("polys", z)
        if cache is not None and poly_key in cache:
            polys = cache[poly_key]
        else:
            polys = _polygons(conn)
            if cache is not None:
                cache[poly_key] = polys
        n_faces = len(polys)
        for key, candidates in fields.items():
            vals = scalar_on_surface(solver, z, candidates, node_value=False, cache=cache)
            if vals is None or vals.size != n_faces:
                vals = np.full(n_faces, np.nan)
            face_fields[key].append(np.asarray(vals, dtype=float))
        verts_all.append(np.asarray(verts, dtype=float))
        polys_all += [p + offset if offset else p for p in polys]
        offset += len(verts)
    if not verts_all:
        return None, [], {}
    return np.vstack(verts_all), polys_all, {k: np.concatenate(v) for k, v in face_fields.items() if v}


def _face_geometry(verts: np.ndarray, polys) -> tuple:
    """Face centroids and area vectors (vectorized fan triangulation, node order as delivered by Fluent)."""
    n_faces = len(polys)
    if n_faces == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float)
    v = np.asarray(verts, dtype=float)
    flat, offsets, lengths = _poly_arrays(polys)
    cen = np.zeros((n_faces, 3), dtype=float)
    pos_len = lengths > 0
    if np.any(pos_len):
        if np.all(pos_len):
            cen = np.add.reduceat(v[flat], offsets[:-1], axis=0) / lengths[:, None]
        else:
            for f in np.nonzero(pos_len)[0]:
                cen[f] = v[polys[f]].mean(axis=0)
    area = np.zeros((n_faces, 3), dtype=float)
    tris, owner = _triangulate(polys)
    if len(tris):
        tri_vec = 0.5 * np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
        for ax in range(3):
            area[:, ax] = np.bincount(owner, weights=tri_vec[:, ax], minlength=n_faces)
    return cen, area


def _plane_samples(solver, name: str, fields: Dict[str, List[str]]):
    """Points and field values of a Fluent surface: node values at the vertices, or face values
    at the face centroids when the node data do not match.  Returns (points, {key: values}) or
    (None, {})."""
    verts = surface_vertices(solver, name)
    vals = {k: scalar_on_surface(solver, name, c, node_value=True) for k, c in fields.items()}
    if verts is not None and all(v is not None and len(v) == len(verts) for v in vals.values()):
        return np.asarray(verts, dtype=float), {k: np.asarray(v, dtype=float) for k, v in vals.items()}
    try:
        from ansys.fluent.core import SurfaceDataType, SurfaceFieldDataRequest

        req = SurfaceFieldDataRequest(surfaces=[name], data_types=[SurfaceDataType.FacesCentroid])
        sd = solver.fields.field_data.get_field_data(req)[name]
        cen = next((getattr(sd, a) for a in ("centroid", "centroids", "face_centroids", "faces_centroid") if hasattr(sd, a)), None)
        pts = np.asarray(cen, dtype=float).reshape(-1, 3)
    except Exception:
        return None, {}
    vals = {k: scalar_on_surface(solver, name, c, node_value=False) for k, c in fields.items()}
    if all(v is not None and len(v) == len(pts) for v in vals.values()):
        return pts, {k: np.asarray(v, dtype=float) for k, v in vals.items()}
    return None, {}


def still_water_load(cen: np.ndarray, area: np.ndarray, params: dict) -> Dict[str, Any]:
    """Force and moment about the CFD origin of the still-water pressure rho g max(-z, 0) on the hull
    faces, whole ship: the load Fluent's own integration gives the captive hull at rest, so the
    hydrodynamic force and moment are differences of two integrals over the same faces (the STL of
    the hydrostatics is a different tessellation and its LCB is off by a fraction of a millimetre)."""
    rho = float(params["fluids"]["water"]["rho"])
    g = float(params.get("gravity", 9.81))
    half = (params.get("symmetry") or {}).get("domain", "half") != "full"
    A = np.asarray(area, dtype=float)
    c = np.asarray(cen, dtype=float)
    out_of_hull = float(np.sum(A[:, 1] * np.sign(c[:, 1]))) >= 0.0      # orientation from the geometry, not assumed
    s = -1.0 if out_of_hull else 1.0                                      # force on the hull = -sum(p A) for vectors out of it
    pa = (rho * g * np.clip(-c[:, 2], 0.0, None))[:, None] * A
    F = s * pa.sum(axis=0)
    M = s * np.cross(c, pa).sum(axis=0)
    if half:                                                              # the mirror image doubles x, z and the pitch moment
        F = np.array([2.0 * F[0], 0.0, 2.0 * F[2]])
        M = np.array([0.0, 2.0 * M[1], 0.0])
    return {"F": F.tolist(), "M_origin": M.tolist(), "faces": int(len(c)), "area_vectors": "out of the hull" if out_of_hull else "into the hull"}


def flow_plane_mid_draught(solver, params: dict, log: StageLog, name: str = "flow-plane-mid") -> Optional[dict]:
    """Velocity in a horizontal plane at half the draught (CFD frame: still water at z = 0)."""
    T = float(params["hydrostatics"]["T"])
    z = -0.5 * T
    try:
        ps = solver.settings.results.surfaces.plane_surface
        if name not in ps.get_object_names():
            ps.create(name)
        ps[name].method = "xy-plane"
        ps[name].z = z
    except Exception as exc:
        log(f"mid-draught plane not created: {exc}")
        return None
    pts, vals = _plane_samples(solver, name, {"u": ["x-velocity"], "v": ["y-velocity"],
                                             "vof": ["water-vof", "vof-water", "water-volume-fraction", "volume-fraction-water", "phase-2-vof"]})
    if pts is None or not len(pts):
        log("mid-draught plane: no velocity data")
        return None
    log(f"mid-draught plane z = {z:+.4f} m: {len(pts)} points")
    return {"points": pts, "z": z, **vals}


def export_surfaces_3d(solver, zones: dict, params: dict, out_dir: Path, log: StageLog, plane: Optional[dict] = None,
                       cache: Optional[dict] = None) -> Dict[str, Any]:
    """Write the CFD solution on the hull, the free surface and the propeller plane for the
    3-D views: ``surfaces_3d.npz`` (vertices, triangles, wireframe edges, vertex fields) for
    the interactive HTML report and ``hull_fields.vtp`` / ``free_surface.vtp`` for the GUI.
    The hull fields are face values moved to the vertices: wall y+ (wetted faces only), the
    static pressure and the pressure coefficient p / (½ ρ V²), the wall shear stress and the
    water volume fraction; the free surface carries its elevation."""
    out_dir = Path(out_dir)
    out: Dict[str, Any] = {}
    V = float(params["speed"]["V"])
    rho_w = float(params["fluids"]["water"]["rho"])
    q = 0.5 * rho_w * V * V
    arrays: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {"half_model": params.get("symmetry", {}).get("domain", "half") != "full", "V": V, "rho": rho_w,
                            "L": float(params["hydrostatics"]["LWL"]), "hull_zones": list(zones.get("ship", []))}
    verts, polys, ff = _merge_zone_surfaces(solver, zones.get("ship", []), {
        "yplus": YPLUS_FIELDS, "pressure": PRESSURE_FIELDS,
        "wall_shear": WALL_SHEAR_FIELDS, "vof": VOF_FIELDS,
        "wss_x": ["x-wall-shear"], "wss_y": ["y-wall-shear"], "wss_z": ["z-wall-shear"]}, cache=cache)
    if verts is not None and polys:
        tris, owner = _triangulate(polys)
        arrays["hull_vertices"] = verts.astype(np.float32)
        arrays["hull_triangles"] = tris.astype(np.int32)
        arrays["hull_tri_face"] = owner.astype(np.int32)
        arrays["hull_edges"] = _edges(polys).astype(np.int32)
        # face-level data for the force distribution and the wall-shear directions (cfd_views)
        cen, area = _face_geometry(verts, polys)
        arrays["hull_face_centroid"] = cen.astype(np.float32)
        arrays["hull_face_area_vec"] = area.astype(np.float32)
        try:
            out["still_water"] = still_water_load(cen, area, params)
        except Exception as exc:
            log(f"still-water load on the hull faces not computed: {exc}")
        if "pressure" in ff:
            arrays["hull_face_pressure"] = ff["pressure"].astype(np.float32)
        if "vof" in ff:
            arrays["hull_face_vof"] = ff["vof"].astype(np.float32)
        wss = [ff.pop(k, None) for k in ("wss_x", "wss_y", "wss_z")]
        if all(w is not None and np.isfinite(w).any() for w in wss):
            arrays["hull_face_wss"] = np.column_stack(wss).astype(np.float32)
        vof = ff.get("vof")
        dry = (np.isfinite(vof) & (vof < 0.5)) if vof is not None else np.zeros(len(polys), dtype=bool)
        if dry.any() and "yplus" in ff:
            ff["yplus"] = np.where(dry, np.nan, ff["yplus"])                  # y+ means nothing on the dry hull
        if "pressure" in ff and np.isfinite(ff["pressure"]).any() and q > 0:
            # Fluent's static pressure on the wetted hull carries the hydrostatic head rho g (-z);
            # the pressure coefficient of the flow is what the hydrodynamicist wants to see
            g = float(params.get("gravity", 9.81))
            zc = cen[:, 2]
            head = rho_w * g * np.clip(-zc, 0.0, None) * (~dry)
            ff["cp"] = (ff["pressure"] - head) / q
        point_fields = {}
        for key, vals in ff.items():
            if np.isfinite(vals).any():
                pv = _face_to_vertex(len(verts), polys, vals)
                arrays[f"hull_{key}"] = pv.astype(np.float32)
                point_fields[key] = pv
        meta["hull_faces"] = len(polys)
        meta["hull_fields"] = sorted(point_fields)
        log(f"3-D export: hull {len(verts)} vertices, {len(polys)} faces, fields {', '.join(sorted(point_fields)) or 'none'}")
        try:
            conn = np.concatenate([np.concatenate([[len(p)], p]) for p in polys])
            p = _write_vtp(out_dir / "hull_fields.vtp", verts, conn, point_fields, point_data=True)       # NaN = dry hull (VTK keeps it)
            if p:
                out["hull_fields"] = p
        except Exception as exc:
            log(f"hull_fields.vtp not written: {exc}")
    else:
        log("3-D export: no hull surface data")
    fverts, fconn = surface_mesh(solver, "free-surface")
    if fverts is None or len(fverts) == 0:
        fverts = surface_vertices(solver, "free-surface")
        fconn = None
    if fverts is not None and len(fverts):
        fverts = np.asarray(fverts, dtype=float)
        arrays["fs_vertices"] = fverts.astype(np.float32)
        fs_polys = _polygons(np.asarray(fconn)) if fconn is not None and np.asarray(fconn).size else []
        if fs_polys:
            ftris, _o = _triangulate(fs_polys)
            if len(ftris) and int(ftris.max()) < len(fverts):
                arrays["fs_triangles"] = ftris.astype(np.int32)
        meta["free_surface_vertices"] = int(len(fverts))
        meta["free_surface_triangles"] = int(len(arrays["fs_triangles"])) if "fs_triangles" in arrays else 0
        log(f"3-D export: free surface {len(fverts)} vertices, {meta['free_surface_triangles']} triangles")
        try:
            if fs_polys and "fs_triangles" in arrays:
                conn = np.concatenate([np.concatenate([[len(p)], p]) for p in fs_polys])
                p = _write_vtp(out_dir / "free_surface.vtp", fverts, conn, {"elevation": fverts[:, 2]}, point_data=True)
            else:
                import pyvista as pv

                cloud = pv.PolyData(fverts, deep=True)
                cloud.point_data["elevation"] = fverts[:, 2]
                surf = cloud.delaunay_2d()
                surf.save(str(out_dir / "free_surface.vtp"))
                p = str(out_dir / "free_surface.vtp")
            if p:
                out["free_surface"] = p
        except Exception as exc:
            log(f"free_surface.vtp not written: {exc}")
    else:
        log("3-D export: no free-surface data")
    wl = surface_vertices(solver, "interface-line")
    if wl is not None and len(wl):
        arrays["waterline_vertices"] = np.asarray(wl, dtype=np.float32)
    try:
        hp = flow_plane_mid_draught(solver, params, log)
    except Exception as exc:
        hp = None
        log(f"mid-draught plane skipped: {exc}")
    if hp:
        arrays["hplane_points"] = hp["points"].astype(np.float32)
        arrays["hplane_u_over_v"] = (hp["u"] / V).astype(np.float32)
        arrays["hplane_v_over_v"] = (hp["v"] / V).astype(np.float32)
        if hp.get("vof") is not None:
            arrays["hplane_vof"] = hp["vof"].astype(np.float32)
        meta["hplane_z"] = hp["z"]
    if plane and plane.get("points") is not None:
        pts = np.asarray(plane["points"], dtype=float)
        u = np.asarray(plane["u_over_V"], dtype=float)
        if len(pts) == len(u):
            arrays["plane_points"] = pts.astype(np.float32)
            arrays["plane_u_over_v"] = u.astype(np.float32)
            if plane.get("vof") is not None and len(plane["vof"]) == len(u):
                arrays["plane_vof"] = np.asarray(plane["vof"], dtype=np.float32)
            meta["plane_points"] = int(len(pts))
    if arrays:
        meta["features"] = params.get("features") or {}
        pr = params.get("propeller") or {}
        meta["propellers"] = ([{k: pr.get(k) for k in ("name", "x", "y", "z", "diameter", "hub_diameter")}]
                              if pr.get("enabled") and pr.get("diameter") else [])
        arrays["meta"] = np.array(json.dumps(meta, default=float))
        path = out_dir / "surfaces_3d.npz"
        np.savez_compressed(path, **arrays)
        out["npz"] = str(path)
        log(f"3-D surfaces written: {path}")
    return out


FLUENT_SCENES = {
    "fluent_hull_cp": ("Pressure coefficient on the hull (rendered by Fluent)",
                       "Fluent's own contour of the pressure coefficient on the hull, seen from the side and below (the computed half "
                       "mirrored): high at the stem and the stern, low round the shoulders and the bilge."),
    "fluent_hull_shear": ("Wall shear stress on the hull (rendered by Fluent)",
                          "Fluent's own contour of the wall shear stress on the hull: high near the bow where the boundary layer is thin, "
                          "falling aft as it grows; very low patches are where the flow slows or separates."),
    "fluent_centre_plane": ("Axial velocity on the centre plane (rendered by Fluent)",
                            "Fluent's own contour of the axial velocity on the centre plane: the slowed water under and behind the hull "
                            "and the free surface's wave train."),
    "fluent_propeller_plane": ("Axial velocity at the propeller plane (rendered by Fluent)",
                               "Fluent's own contour of the axial velocity on the plane of the propeller disk, looking forward: the wake "
                               "the propeller works in."),
    "fluent_pathlines": ("Pathlines round the hull (rendered by Fluent)",
                         "Fluent's own pathlines released from a rake ahead of the bow at half draught, coloured by the speed of the "
                         "water: how the water passes the hull and into its wake."),
}


def fluent_scenes(solver, zones: dict, params: dict, out_dir: Path, cfg: dict, log: StageLog) -> Dict[str, dict]:
    """Scenes of the solution rendered by Fluent itself (post.fluent_scenes): the pressure coefficient and the wall
    shear on the hull, the axial velocity on the centre plane and at the propeller plane, and pathlines from a rake
    ahead of the bow.  Written to post/views/ and returned as views {key: {png, title, caption, source}}; every step
    is guarded (a graphics-capable session is needed), so what fails is logged and skipped."""
    made: Dict[str, dict] = {}
    S = solver.settings
    views_dir = Path(out_dir) / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    try:
        gr = S.results.graphics
        res = cfg.get("post", {}).get("picture_resolution", [1920, 1080])
        if gr.picture.use_window_resolution.is_active():
            gr.picture.use_window_resolution = False
        gr.picture.x_resolution, gr.picture.y_resolution = int(res[0]), int(res[1])
    except Exception as exc:
        log(f"Fluent scenes skipped: {exc}")
        return made
    hyd = params["hydrostatics"]
    L, T, B = float(hyd["LWL"]), float(hyd["T"]), float(hyd.get("BWL") or 0.15 * float(hyd["LWL"]))
    x_mid = float(hyd.get("x_mid", 0.0) or 0.0)
    x_bow, x_stern = float(hyd.get("x_bow", x_mid - 0.5 * L)) - x_mid, float(hyd.get("x_stern", x_mid + 0.5 * L)) - x_mid
    xc = 0.5 * (x_bow + x_stern)
    aspect = float(res[1]) / float(res[0])
    half = str(params.get("symmetry", {}).get("domain", (params.get("domain") or {}).get("symmetry", "half"))) != "full"
    ship = list(zones.get("ship") or [])
    mid = [z for z in zones.get("symmetry", []) if z.startswith("midplane")]
    if half and mid:
        _try(log, "scenes: mirror about the centre plane", lambda: setattr(gr.views, "mirror_zones", mid))
    cam = gr.views.camera

    def _frame(target, direction, width, up=(0.0, 0.0, 1.0)):
        def _f():
            nrm = sum(c * c for c in direction) ** 0.5 or 1.0
            cam.target = list(target)
            cam.position = [target[i] + direction[i] / nrm * 4.0 * L for i in range(3)]
            cam.up_vector = list(up)
            cam.field = [width, width * aspect]
        return _f

    def _contour(name, field, surfaces, rng=None):
        if name not in gr.contour.get_object_names():
            gr.contour.create(name)
        gr.contour[name] = {"field": field, "surfaces_list": list(surfaces), "filled": True, "node_values": True, "boundary_values": True}
        c = gr.contour[name]
        if rng is not None:
            _try(log, f"{name}: range {rng[0]:g} .. {rng[1]:g}", lambda: c.range_option.set_state(
                {"option": "auto-range-off", "auto_range_off": {"minimum": float(rng[0]), "maximum": float(rng[1]), "clip_to_range": False}}))
        c.display()

    def _plane(name, method, coord):
        ps = S.results.surfaces.plane_surface
        if name not in ps.get_object_names():
            ps.create(name)
        ps[name].method = method
        setattr(ps[name], {"zx-plane": "y", "yz-plane": "x", "xy-plane": "z"}[method], float(coord))
        return name

    def _save(key, target, direction, width, up=(0.0, 0.0, 1.0)):
        if _try(log, f"{key}: camera", _frame(target, direction, width, up)) is None:
            _try(log, f"{key}: auto scale", gr.views.auto_scale)
        p = views_dir / f"{key}.png"
        gr.picture.save_picture(file_name=str(p))
        if p.exists() and p.stat().st_size > 0:
            title, caption = FLUENT_SCENES[key]
            made[key] = {"png": str(p), "title": title, "caption": caption, "source": "Fluent"}
            log(f"Fluent scene saved: {p}")
        else:
            log(f"{key}: Fluent wrote no picture")

    side_below = (0.25, 1.0 if half else 0.7, -0.45)                  # from the starboard side, a little below and aft
    hull_target = (xc, 0.0, -0.5 * T)
    steps = []
    if ship:
        steps.append(("fluent_hull_cp", lambda: (_contour("scene-hull-cp", "pressure-coefficient", ship, (-0.5, 0.5)),
                                                 _save("fluent_hull_cp", hull_target, side_below, 1.15 * L))))
        steps.append(("fluent_hull_shear", lambda: (_contour("scene-hull-shear", "wall-shear", ship),
                                                    _save("fluent_hull_shear", hull_target, side_below, 1.15 * L))))
    centre = mid if (half and mid) else None
    steps.append(("fluent_centre_plane", lambda: (_contour("scene-centre-u", "x-velocity", centre or [_plane("scene-centre-plane", "zx-plane", 0.0)]),
                                                  _save("fluent_centre_plane", (xc + 0.35 * L, 0.0, -0.5 * T), (0.0, 1.0, 0.0), 2.1 * L))))
    pr = params.get("propeller") or {}
    if pr.get("enabled", True) and pr.get("x") is not None and pr.get("diameter"):
        xd, zd, D = float(pr["x"]), float(pr.get("z") or -0.5 * T), float(pr["diameter"])
        yd = abs(float(pr.get("y") or 0.0))
        steps.append(("fluent_propeller_plane", lambda: (_contour("scene-prop-u", "x-velocity", [_plane("scene-prop-plane", "yz-plane", xd)]),
                                                         _save("fluent_propeller_plane", (xd, 0.0 if not half else 0.5 * (yd + 1.5 * D), zd),
                                                               (1.0, 0.0, 0.0), max(2.4 * (yd + 1.5 * D), 1.2 * B)))))

    def _pathlines():
        ls = S.results.surfaces.line_surface
        if "scene-rake" not in ls.get_object_names():
            ls.create("scene-rake")
        x0 = x_bow - 0.08 * L
        ls["scene-rake"] = {"p0": [x0, 0.01 * L, -0.5 * T], "p1": [x0, 0.6 * B + 0.05 * L, -0.5 * T]}
        if "scene-paths" not in gr.pathline.get_object_names():
            gr.pathline.create("scene-paths")
        gr.pathline["scene-paths"] = {"field": "velocity-magnitude", "release_from_surfaces": ["scene-rake"]}
        def _steps():
            # 2026 R1: pathline[name].option.step (the 'options' group is deprecated and has no step count); older
            # releases: pathline[name].step
            pl = gr.pathline["scene-paths"]
            opt = getattr(pl, "option", None)
            if opt is not None and hasattr(opt, "step"):
                opt.step = 4000
            else:
                pl.step = 4000

        _try(log, "pathlines: steps", _steps)
        gr.pathline["scene-paths"].display()
        _save("fluent_pathlines", (xc + 0.2 * L, 0.0, -0.5 * T), (0.15, 0.6, 0.75), 1.6 * L)
    steps.append(("fluent_pathlines", _pathlines))
    for key, fn in steps:
        try:
            fn()
        except Exception as exc:
            log(f"{key} skipped: {exc}")
    log(f"Fluent scenes: {', '.join(made) or 'none'}")
    return made


def mesh_pictures(solver, zones: dict, params: dict, out_dir: Path, cfg: dict, log: StageLog) -> Dict[str, str]:
    """Pictures of the mesh saved by Fluent: the hull surface mesh, the volume mesh on the
    centre plane (prism band around the free surface, hull prism layers), on the midship
    section and on the still-water plane.  Every step is optional (needs a graphics-capable
    ui_mode); whatever fails is logged and skipped."""
    made: Dict[str, str] = {}
    S = solver.settings
    try:
        gr = S.results.graphics
        res = cfg.get("post", {}).get("picture_resolution", [1920, 1080])
        if gr.picture.use_window_resolution.is_active():
            gr.picture.use_window_resolution = False
        gr.picture.x_resolution, gr.picture.y_resolution = int(res[0]), int(res[1])
    except Exception as exc:
        log(f"mesh pictures skipped: {exc}")
        return made
    L = float(params["hydrostatics"]["LWL"])
    T = float(params["hydrostatics"]["T"])
    hyd = params["hydrostatics"]
    x_mid = float(hyd.get("x_mid", 0.0) or 0.0)                    # the hydrostatics are in the model frame: CFD x = model x - x_mid
    x_bow, x_stern = float(hyd.get("x_bow", x_mid - 0.5 * L)) - x_mid, float(hyd.get("x_stern", x_mid + 0.5 * L)) - x_mid
    xc = 0.5 * (x_bow + x_stern)
    aspect = float(res[1]) / float(res[0])
    half = str(params.get("symmetry", {}).get("domain", "half")) != "full"
    yc = 0.3 * L if half else 0.0                       # a half model only has fluid on the +y side: frame that side
    cam = gr.views.camera

    def _frame(target, direction, width):
        def _f():
            cam.target = list(target)
            cam.position = [target[i] + direction[i] * 4.0 * L for i in range(3)]
            cam.up_vector = [0.0, 0.0, 1.0] if abs(direction[2]) < 0.9 else [0.0, 1.0, 0.0]
            cam.field = [width, width * aspect]
        return _f

    def _plane(name, method, coord):
        ps = S.results.surfaces.plane_surface
        if name not in ps.get_object_names():
            ps.create(name)
        ps[name].method = method
        setattr(ps[name], {"zx-plane": "y", "yz-plane": "x", "xy-plane": "z"}[method], float(coord))
        return name

    def _show(name, surfaces, edges=True, faces=False):
        if name not in gr.mesh.get_object_names():
            gr.mesh.create(name)
        m = gr.mesh[name]
        m.surfaces_list = list(surfaces)
        _try(log, f"{name}: edges", lambda: setattr(m.options, "edges", bool(edges)))
        _try(log, f"{name}: faces", lambda: setattr(m.options, "faces", bool(faces)))
        _try(log, f"{name}: no node markers", lambda: setattr(m.options, "nodes", False))
        # 2026 R1: edge_type is a group (deprecated); the selector moved to edge_type_options.edge_type
        _try(log, f"{name}: all edges", lambda: setattr(m.edge_type_options, "edge_type", "all") if hasattr(m, "edge_type_options") else setattr(m.edge_type, "option", "all"))
        # Fluent colours each displayed surface differently in automatic mode (some nearly white on
        # a white background): dark edges and a light fill are set explicitly
        _try(log, f"{name}: manual colours", lambda: setattr(m.coloring, "option", "manual"))
        _try(log, f"{name}: edge colour", lambda: setattr(m.coloring.manual, "edges", "black"))
        _try(log, f"{name}: face colour", lambda: setattr(m.coloring.manual, "faces", "light gray"))
        m.display()

    def _save(key, name, target, direction, width):
        p = out_dir / f"{key}.png"
        if _try(log, f"{name}: camera", _frame(target, direction, width)) is None:
            _try(log, f"{name}: auto scale", gr.views.auto_scale)
        gr.picture.save_picture(file_name=str(p))
        if p.exists() and p.stat().st_size > 0:
            made[key] = str(p)
            log(f"mesh picture saved: {p}")
        else:
            log(f"{name}: Fluent wrote no picture ({p})")

    _try(log, "no mirror for the mesh pictures", lambda: setattr(gr.views, "mirror_zones", []))
    # 1) hull surface mesh, seen from below the water on the bow quarter
    try:
        _show("mesh-hull", zones["ship"], edges=True, faces=False)
        ys = 1.0 if half else -1.0                           # the camera stays on the fluid side of a half model
        _save("mesh_hull_surface", "hull surface mesh", [xc, 0.0, -0.45 * T], [-0.4, ys * 0.88, -0.28], 1.15 * L)
    except Exception as exc:
        log(f"hull surface mesh picture skipped: {exc}")
    # 2) centre-plane cut: free-surface prism band and hull prism layers
    try:
        mid = [z for z in zones.get("symmetry", []) if z.startswith("midplane")]
        if not mid:
            mid = [_plane("mesh-plane-y0", "zx-plane", 1e-4)]
        _show("mesh-midplane", mid, edges=True, faces=False)
        _save("mesh_midplane_cut", "centre-plane mesh", [xc, 0.0, -0.3 * T], [0.0, -1.0, 0.0], 1.35 * L)
    except Exception as exc:
        log(f"centre-plane mesh picture skipped: {exc}")
    # 3) midship section
    try:
        _show("mesh-midship", [_plane("mesh-plane-x0", "yz-plane", xc)], edges=True, faces=False)
        _save("mesh_midship_cut", "midship section mesh", [xc, 0.12 * L if half else 0.0, -0.5 * T], [-1.0, 0.0, 0.0], 0.45 * L)
    except Exception as exc:
        log(f"midship section mesh picture skipped: {exc}")
    # 4) still-water plane
    try:
        _show("mesh-waterplane", [_plane("mesh-plane-z0", "xy-plane", 0.0)], edges=True, faces=False)
        _save("mesh_free_surface_cut", "still-water plane mesh", [xc + 0.2 * L, yc, 0.0], [0.0, 0.0, 1.0], 1.9 * L)
    except Exception as exc:
        log(f"still-water plane mesh picture skipped: {exc}")
    return made


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def post_process(cfg: dict, params: dict, case_data: Optional[str | Path], out_dir: str | Path, solver=None,
                 report_file: Optional[str | Path] = None, study_point: bool = False) -> Dict[str, Any]:
    """Post-process a solved case.  ``solver``: an open session (the solve stage); otherwise a
    session is launched, the case+data read, and the session closed again whatever happens.
    ``study_point``: a point of a speed sweep or refinement study (the flow field is read only when
    ``post.flow_field_studies`` asks for it)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = StageLog("post")
    own = solver is None
    if own:
        if not case_data:
            raise ValueError("post_process needs a case+data file when no open solver session is given")
        solver = launch_solver(cfg, cwd=out_dir)
    try:
        if own:
            solver.settings.file.read_case_data(file_name=str(Path(case_data).resolve()))
            log(f"case+data read: {case_data}")
        return _post_process(cfg, params, out_dir, solver, report_file, log, study_point=study_point)
    finally:
        if own:
            _close_session(solver, "post")


def _post_process(cfg: dict, params: dict, out_dir: Path, solver, report_file, log: StageLog, study_point: bool = False) -> Dict[str, Any]:
    from . import recovery

    solver_dir = recovery.result_dir(out_dir.parent, report_file) if report_file else out_dir.parent / "solver"
    solver_manifest = solver_dir / "solver_manifest.json"
    S = solver.settings
    progress.report(task="post-processing: forces")
    zones = discover_zones(solver, log, cfg)
    field_cache: Dict[Any, Any] = {}

    hyd = params["hydrostatics"]
    seq_p = params.get("sequence")                        # a level of a mesh sequence: the hull at a pose, not at rest
    if seq_p and (seq_p.get("rest") or {}).get("x_body_g") is not None and (cfg.get("stability") or {}).get("x_body") is None:
        # a continuation or a re-post of a sequence run, with the run's own configuration: G stays on the ship
        cfg = copy.deepcopy(cfg)
        cfg.setdefault("stability", {})["x_body"] = float(seq_p["rest"]["x_body_g"])
    L = float((seq_p or {}).get("L_rest") or hyd["LWL"])  # the coefficients are those of the hull at rest
    V = float(params["speed"]["V"])
    rho_w, mu_w, g = float(params["fluids"]["water"]["rho"]), float(params["fluids"]["water"]["mu"]), float(params["gravity"])

    # ---- forces and coefficients ----------------------------------------------------------
    sym = params.get("symmetry", {}) or {}
    factor = float(sym.get("force_factor", 2.0))          # 2: half model -> whole ship; 1: full domain
    half_model = factor > 1.5
    F = hull_forces(solver, zones, log, full_domain=not half_model, params=params, cache=field_cache)
    # coefficients are referenced to the STATIC wetted surface of the hydrostatics (ITTC practice,
    # the same area Holtrop uses); the dynamic wetted area is reported too
    S_static_model = float(params["reference_values"]["area"])
    S_full = factor * S_static_model
    wetted_dynamic_model = F.get("wetted_area")
    fp, fv = np.array(F["F_pressure"]), np.array(F["F_viscous"])
    # the form factor: resolved across form_factor_mode ('auto' | 'prohaska' | 'double_body_cfd' | 'naval_transom_k0' | 'holtrop')
    _ittc_cfg = ((cfg.get("post") or {}).get("ittc78_extrapolation") or {})
    _k_given = _ittc_cfg.get("one_plus_k")
    _ff_mode = str(_ittc_cfg.get("form_factor_mode") or "auto")
    _tr_imm = bool((((params.get("features") or {}).get("transom")) or {}).get("immersed"))
    one_plus_k, k_source = na.resolve_form_factor(
        _ff_mode,
        holtrop_k1=float(params["holtrop_mennen"]["one_plus_k1"]),
        given_k=float(_k_given) if _k_given else None,
        prohaska_data=_ittc_cfg.get("prohaska_data"),
        double_body_ct=_ittc_cfg.get("double_body_ct"),
        double_body_cf=_ittc_cfg.get("double_body_cf"),
        transom_immersed=_tr_imm,
    )
    # Fluent's pressure force on a captive hull includes the hydrostatic buoyancy (verified live:
    # the vertical force at rest equals rho g V of the modelled hull); the attitude estimates need
    # the change relative to the floating equilibrium, so buoyancy and its moment are removed.
    volm = float(hyd["VOLM"])
    buoyancy_full = rho_w * g * volm
    lcb_fwd = float(hyd.get("LCB", 0.0))                      # + forward; the bow is at -x in the CFD frame
    lcf_fwd = float(hyd.get("LCF", 0.0))
    x_cb_cfd, x_lcf_cfd = -lcb_fwd, -lcf_fwd
    m_hydro_y = -x_cb_cfd * buoyancy_full                     # (r x F)_y of the buoyancy about midship
    f_vertical_net = factor * F["F_vertical_total"] - buoyancy_full
    m_pitch_net = factor * F["M_pitch_total"] - m_hydro_y
    dec = na.decompose_resistance(
        speed=V, length=L, wetted_area=S_full, f_pressure_x=factor * fp[0], f_viscous_x=factor * fv[0], rho=rho_w, mu=mu_w, g=g,
        one_plus_k=one_plus_k, f_vertical=f_vertical_net, m_pitch=m_pitch_net,
    )
    wo_model = F.get("water_only_model")
    water_only_block: Optional[Dict[str, Any]] = None
    air_drag_N: float = 0.0
    if wo_model is not None:
        fpw = np.asarray(wo_model["F_pressure_water"], dtype=float)
        fvw = np.asarray(wo_model["F_viscous_water"], dtype=float)
        air_drag_N = float(factor * float(wo_model["air_drag_model_N"]))
        dec_w = na.decompose_resistance(
            speed=V, length=L, wetted_area=S_full, f_pressure_x=factor * float(fpw[0]), f_viscous_x=factor * float(fvw[0]),
            rho=rho_w, mu=mu_w, g=g, one_plus_k=one_plus_k, f_vertical=f_vertical_net, m_pitch=m_pitch_net,
        )
        water_only_block = {
            **dec_w.as_dict(),
            "F_pressure_water_model": fpw.tolist(),
            "F_viscous_water_model": fvw.tolist(),
            "F_pressure_air_model": list(wo_model["F_pressure_air"]),
            "F_viscous_air_model": list(wo_model["F_viscous_air"]),
            "air_drag_model_N": float(wo_model["air_drag_model_N"]),
            "air_drag_N": air_drag_N,
        }
        if abs(air_drag_N) > 1e-9:
            log(f"water-only hull resistance: R_T,water = {dec_w.R_total:.4g} N (C_T,water = {dec_w.C_T:.5f}), "
                f"air drag on above-water hull = {air_drag_N:.4g} N")
    # centre of gravity, stability, the moments about the CG and the attitude the free hull would take
    # (linear hydrostatic response, heave and pitch coupled; stability.py)
    from . import stability as stab_mod

    stab = dict(stab_mod.current(cfg, params, out_dir.parent, log))
    stab_hyd = (stab.get("frame") or {}).get("hydrostatics") or hyd
    try:
        stab["figures"] = stab_mod.figures(stab, stab_hyd, out_dir)
    except Exception as exc:
        log(f"stability figures not drawn: {exc}")
    # the moment reference of this run: the CG moved with the modelled attitude (equal to the stability
    # block's CG unless the run models a heel or drift)
    cg_run = stab_mod.centre_of_gravity(stab_mod.inputs(cfg), hyd, params.get("baseline_adjustment"))
    F_full = [factor * float(fp[0] + fv[0]), float(fp[1] + fv[1]) if not half_model else 0.0, factor * float(F["F_vertical_total"])]
    M_full = [float(F.get("M_roll_total") or 0.0) if not half_model else 0.0, factor * float(F["M_pitch_total"]),
              float(F.get("M_yaw_total") or 0.0) if not half_model else 0.0]
    moments = stab_mod.cfd_moments(F_full, M_full, hyd, cg_run, stab["static"], rho_w, g, V, S_full, not half_model)
    attitude = moments.pop("attitude")
    log(f"moments about {moments['reference']}: pitch {moments['M_hydrodynamic_about_cg'][1]:.4g} N·m without the buoyancy at rest, "
        f"trimming moment with the tow force {moments['M_trim_about_cg']:.4g} N·m -> free hull: sinkage {1e3 * attitude['sinkage_m']:.3g} mm, "
        f"trim {attitude['trim_deg']:.3g} deg")

    results = {
        "project": cfg.get("project_name"),
        "symmetry": {"domain": sym.get("domain", "half"), "force_factor": factor},
        "fluent": {
            "cd_drag": F["reports"].get("cd_drag"), "cf_friction": F["reports"].get("cf_friction"),
            "rv_viscous_drag": F["reports"].get("rv_viscous_drag"), "rp_pressure_drag": F["reports"].get("rp_pressure_drag"),
            "cz_vertical": F["reports"].get("cz_vertical"), "cm_pitch": F["reports"].get("cm_pitch"),
            "rt_drag_force_model": F["reports"].get("rt_drag_force"), "wetted_area_model": S_static_model,
            "wetted_area_dynamic_model": wetted_dynamic_model,
            "rt_drag_force_half": F["reports"].get("rt_drag_force") if half_model else None, "wetted_area_half": S_static_model if half_model else None,
            "force_source": F["source"],
            "F_pressure_model": fp.tolist(), "F_viscous_model": fv.tolist(),
            "F_pressure_water_model": F.get("F_pressure_water"), "F_viscous_water_model": F.get("F_viscous_water"),
            "F_vertical_model_total": F["F_vertical_total"], "M_pitch_model_total": F["M_pitch_total"],
            "M_roll_total": F.get("M_roll_total"), "M_yaw_total": F.get("M_yaw_total"),
            "F_water_6dof_about_co": (
                {
                    "F_cfd_N": [
                        factor * float(wo_model["F_pressure_water"][0] + wo_model["F_viscous_water"][0]),
                        (float(wo_model["F_pressure_water"][1] + wo_model["F_viscous_water"][1]) if not half_model else 0.0),
                        factor * float(wo_model["F_pressure_water"][2] + wo_model["F_viscous_water"][2]),
                    ],
                    "M_cfd_Nm": [
                        (float(wo_model["M_water_about_co"][0]) if (not half_model and wo_model.get("M_water_about_co")) else 0.0),
                        factor * float(wo_model["M_water_about_co"][1]) if wo_model.get("M_water_about_co") else factor * float(F["M_pitch_total"]),
                        (float(wo_model["M_water_about_co"][2]) if (not half_model and wo_model.get("M_water_about_co")) else 0.0),
                    ],
                }
                if wo_model is not None
                else None
            ),
            "buoyancy_full": buoyancy_full, "hydrostatic_moment_full": m_hydro_y,
            "side_force_y": float(fp[1] + fv[1]) if not half_model else None,
            "cm_pitch_centre": _monitor_centre(out_dir, solver_manifest),
        },
        "full_ship": dec.as_dict(),
        "water_only": water_only_block,
        "air_drag_N": air_drag_N,
        "attitude_estimate": attitude,
        "moments_cg": moments,
        "stability": stab,
        "holtrop_mennen": params["holtrop_mennen"],
        "hydrostatics": hyd,
        "speed": params["speed"],
        "fluids": params["fluids"],
        "mesh_sizes": params.get("mesh_sizes"),
        "prism_design": params.get("prism_design"),
    }
    pcfg = cfg.get("post", {}) or {}
    if pcfg.get("yplus_report", True):
        progress.report(task="post-processing: wall y+")
        try:
            results["yplus"] = yplus_report(solver, zones, params, out_dir, log, cache=field_cache)
        except Exception as exc:
            log(f"y+ report failed: {exc}")
    plane = None
    if pcfg.get("nominal_wake", True) and params.get("propeller"):
        progress.report(task="post-processing: nominal wake")
        try:
            results["nominal_wake"] = nominal_wake_report(solver, zones, params, out_dir, log, cfg=cfg)
            plane = results["nominal_wake"].pop("_plane", None)
        except Exception as exc:
            log(f"nominal wake failed: {exc}")
    from . import tank
    e = tank.extrapolation(cfg)                    # on, with lambda, whenever the hull runs at a scale
    if e.get("enabled"):
        lam = float(e.get("scale", 1.0))
        vs = float(e.get("ship_speed_ms") or V * math.sqrt(lam))
        S_ship = S_full * lam**2
        c_aa = na.air_resistance_coefficient(e.get("air_transverse_area_m2"), S_ship, cd_air=float(e.get("air_drag_coefficient") or 0.8),
                                             rho_air=float(e.get("air_density") or 1.226))
        use_water_only = (
            water_only_block is not None
            and air_drag_N > 0.0
            and water_only_block.get("C_T") is not None
            and math.isfinite(float(water_only_block["C_T"]))
            and float(water_only_block["C_T"]) > 0.0
        )
        c_t_ittc = float(water_only_block["C_T"]) if use_water_only else dec.C_T
        app_ext_cfg = cfg.get("appendages") or ((cfg.get("holtrop") or {}).get("appendages"))
        results["ittc78"] = na.ittc78_extrapolate(
            c_t_model=c_t_ittc, re_model=dec.re, one_plus_k=one_plus_k, scale=lam, speed_ship=vs, length_ship=L * lam,
            wetted_area_ship=S_ship, roughness_ks=float(e.get("roughness_ks", 150e-6)), c_aa=c_aa,
            appendages=app_ext_cfg)
        results["ittc78"]["one_plus_k_source"] = k_source
        if use_water_only:
            results["ittc78"]["c_t_model_source"] = "water_only"
            results["ittc78"]["air_drag_model_excluded_N"] = air_drag_N
        if not e.get("air_transverse_area_m2"):
            results["ittc78"]["air_note"] = "no air resistance: give post.ittc78_extrapolation.air_transverse_area_m2"

    # ---- free surface ------------------------------------------------------------------------
    progress.report(task="post-processing: free surface")
    make_surfaces(solver, zones, log)
    line = surface_vertices(solver, "interface-line")
    feats = params.get("features") or {}
    results["features"] = feats                                     # what the hull is: the views and the reports read it
    tr_f = feats.get("transom") or {}
    profile = (wave_profile_on_hull(line, L, transom_x=tr_f.get("x") if tr_f.get("present") else None)
               if line is not None else np.zeros((0, 4)))
    if tr_f.get("present"):
        results["transom"] = transom_waterline(line, tr_f, L)
        if results["transom"].get("statement"):
            log(results["transom"]["statement"])
    fs = surface_vertices(solver, "free-surface")
    if len(profile) and pcfg.get("wave_profile_csv", True):
        write_csv(out_dir / "wave_profile_hull.csv", ["x_m", "x_over_L", "z_m", "z_over_L"], profile.tolist())
        results["wave_profile"] = {"x_max_elevation": float(profile[np.argmax(profile[:, 2]), 0]), "z_max": float(profile[:, 2].max()),
                                   "z_min": float(profile[:, 2].min()), "n_points": int(len(profile))}
    sides_info: Dict[str, Any] = {}
    if line is not None and not half_model:                     # a full domain: the two sides may differ (asymmetry, twin screws)
        try:
            sides_info = wave_profiles_by_side(line, L, transom_x=tr_f.get("x") if tr_f.get("present") else None)
            for side, prof_s in (sides_info.get("profiles") or {}).items():
                write_csv(out_dir / f"wave_profile_hull_{side}.csv", ["x_m", "x_over_L", "z_m", "z_over_L"], prof_s.tolist())
            if sides_info.get("max_abs_difference_m") is not None and "wave_profile" in results:
                results["wave_profile"]["sides"] = {k: v for k, v in sides_info.items() if k != "profiles"}
                log(f"wave profiles of the two sides differ by at most {1e3 * sides_info['max_abs_difference_m']:.3g} mm "
                    f"(at x = {sides_info['at_x_m']:+.3f} m; rms {1e3 * sides_info['rms_difference_m']:.3g} mm)")
        except Exception as exc:
            log(f"wave profiles by side not made: {exc}")
    if fs is not None and pcfg.get("free_surface_csv", True):
        write_csv(out_dir / "free_surface_elevation.csv", ["x_m", "y_m", "z_m"], fs.tolist())

    # ---- CFD surfaces for the 3-D views -------------------------------------------------------
    if pcfg.get("surfaces_3d", True):
        progress.report(task="post-processing: 3-D surfaces")
        try:
            results["surfaces_3d"] = export_surfaces_3d(solver, zones, params, out_dir, log, plane=plane, cache=field_cache)
        except Exception as exc:
            log(f"3-D surface export failed: {exc}")

    # ---- the still-water load of the CFD hull faces replaces the STL buoyancy in the moments -----
    sw = (results.get("surfaces_3d") or {}).get("still_water")
    if sw and sw.get("F") and abs(float(sw["F"][2])) > 0:
        try:
            Fsw, Msw = np.asarray(sw["F"], dtype=float), np.asarray(sw["M_origin"], dtype=float)
            lcb_faces = float(Msw[1] / Fsw[2])                       # + forward: x_B = -M_y / F_z
            inp = stab_mod.inputs(cfg)
            if inp.get("lcg") is None and inp.get("x_body") is None:   # "floats level, as modelled": G above the CFD hull's B
                cg_run = stab_mod.centre_of_gravity(inp, hyd, params.get("baseline_adjustment"), lcb=lcb_faces)
                if not stab.get("frame"):
                    stab["cg"] = cg_run
                    stab["static"] = stab_mod.static_stability(dict(hyd, LCB=lcb_faces), cg_run, float((cfg.get("waterline") or {}).get("trim_deg", 0.0) or 0.0),
                                                               float((cfg.get("hull") or {}).get("heel_deg", 0.0) or 0.0))
                    results["stability"] = stab
            moments = stab_mod.cfd_moments(F_full, M_full, hyd, cg_run, stab["static"], rho_w, g, V, S_full, not half_model, still_water=sw)
            results["attitude_estimate"] = moments.pop("attitude")
            results["moments_cg"] = moments
            results["fluent"]["still_water_force_faces"] = Fsw.tolist()
            results["fluent"]["still_water_moment_faces"] = Msw.tolist()
            results["full_ship"]["F_vertical"] = float(F_full[2] - Fsw[2])
            results["full_ship"]["M_pitch"] = float(M_full[1] - Msw[1])
            at = results["attitude_estimate"]
            log(f"still-water load of the CFD hull faces {Fsw[2]:.5g} N (hydrostatics {buoyancy_full:.5g} N), its LCB {1e3 * lcb_faces:+.3f} mm: "
                f"pitch moment about {moments['reference']} {moments['M_hydrodynamic_about_cg'][1]:.4g} N·m -> free hull: sinkage "
                f"{1e3 * at['sinkage_m']:.3g} mm, trim {at['trim_deg']:.3g} deg")
        except Exception as exc:
            log(f"moments with the still-water load of the faces not computed ({exc}); the hydrostatics' buoyancy is used")
    if seq_p and results.get("moments_cg"):
        # solved at a pose of the mesh sequence: the free attitude is the pose plus what the rest of the imbalance gives
        try:
            from . import sequencing

            results["attitude_estimate"] = sequencing.attitude_at_pose(results["moments_cg"], hyd, cg_run, stab["static"], rho_w, g, seq_p)
            at = results["attitude_estimate"]
            log(f"mesh sequence level {seq_p.get('level')}: solved at sinkage {1e3 * at['pose']['sinkage_m']:.3g} mm, trim {at['pose']['trim_deg']:.3g} deg; "
                f"free hull against the hull at rest: sinkage {1e3 * at['sinkage_m']:.3g} mm, trim {at['trim_deg']:.3g} deg")
        except Exception as exc:
            log(f"free attitude of the mesh sequence not computed: {exc}")
    if seq_p:                                             # the run's hull and stability are the ship's at rest; the pose solved at is kept beside them
        if seq_p.get("rest_hydrostatics"):
            results["hydrostatics_solved"], results["hydrostatics"] = results["hydrostatics"], seq_p["rest_hydrostatics"]
        if seq_p.get("rest_stability"):
            results["stability_solved"], results["stability"] = results.get("stability"), seq_p["rest_stability"]

    # ---- the flow around the hull, read back from the saved case and data (flowfield.py) ----------
    # sections, centre plane, depth planes, propeller plane, boundary layer and streamlines; read from the files
    # in a separate process (no licence, 1-2 GB for 1.5 million cells), drawn below with the other views
    want_flow = bool(pcfg.get("flow_field", True)) and (not study_point or bool(pcfg.get("flow_field_studies", False)))
    if want_flow and pcfg.get("cfd_views", True) and results.get("surfaces_3d"):
        progress.report(task="post-processing: reading the flow field")
        try:
            from . import flowfield

            results["flow_field"] = flowfield.extract_subprocess(out_dir.parent, log=log, results=results, params=params,
                                                                 timeout=int(pcfg.get("flow_field_timeout_s", 900) or 900),
                                                                 scale=float(pcfg.get("flow_field_density", 1.0) or 1.0))
        except Exception as exc:
            log(f"flow field not read: {exc}")

    # ---- CFD results drawn on the geometry (cfd_views.py) --------------------------------------
    if pcfg.get("cfd_views", True) and results.get("surfaces_3d"):
        progress.report(task="post-processing: results on the geometry")
        try:
            from . import cfd_views

            results["cfd_views"] = cfd_views.make_all(out_dir.parent, results, params, log=log, render=bool(pcfg.get("renders_3d", True)))
        except Exception as exc:
            log(f"views on the geometry failed: {exc}")

    ba = params.get("baseline_adjustment") or {}
    results["attitude_modelled"] = {k: float(ba.get(k, 0.0) or 0.0) for k in ("trim_deg", "heel_deg", "drift_deg")}   # the static attitude modelled
    if seq_p:                                             # the attitude given at rest; the one solved at is the pose
        results["attitude_modelled"]["trim_deg"] = float((seq_p.get("rest") or {}).get("trim_deg", 0.0) or 0.0)
        results["attitude_solved"] = dict(seq_p.get("pose") or {}, level=seq_p.get("level"), of=seq_p.get("of"), size_factor=seq_p.get("factor"))

    # ---- monitors, figures, pictures ------------------------------------------------------
    progress.report(task="post-processing: figures and pictures")
    rfile = Path(report_file) if report_file else out_dir.parent / "solver" / "coefficients.out"
    hist = parse_report_file(rfile)
    if hist:
        n = min(200, len(next(iter(hist.values()))))
        results["monitor_tail_mean"] = {k: float(np.mean(v[-n:])) for k, v in hist.items() if k != "iteration"}
        results["iterations"] = int(len(next(iter(hist.values()))))
        if "v_max" in hist:
            results["fluent"]["v_max"] = float(hist["v_max"][-1])
        # what the monitor charts of the reports must match: a later solve in the same folder rewrites these
        trn = progress.latest_transcript(rfile.parent)
        results["monitor_source"] = {"rows": results["iterations"], "last": {k: float(v[-1]) for k, v in hist.items()},
                                     "transcript": trn.name if trn is not None else None}
        try:
            man_hist = json.loads((rfile.parent / "solver_manifest.json").read_text(encoding="utf-8")) if (rfile.parent / "solver_manifest.json").exists() else {}
            tot_it = man_hist.get("iterations_total") or man_hist.get("iterations_run")
            pm = period_mean_coefficients(hist, results.get("full_ship") or {}, total_iterations=int(tot_it) if tot_it else None)
            if pm:
                results["coefficients_period_mean"] = pm
                log(f"period mean: C_T {pm['C_T']:.5g} +/- {pm['u_i_pct']:.2f} % over {pm['window']} iterations ({pm['basis']})"
                    + (f"; R_T min {pm['R_total_min']:.4g}, mean {pm['R_total']:.4g}, max {pm['R_total_max']:.4g} N" if pm.get("R_total_min") is not None else ""))
                if ittc78_from_period_mean(results, cfg):
                    log(f"ITTC-78: the ship's resistance from the period-mean C_T: R_TS {results['ittc78']['R_TS'] / 1e3:.4g} kN "
                        f"(the last iteration's: {results['ittc78_final_iteration']['R_TS'] / 1e3:.4g} kN)")
                if headline_from_period_mean(results):
                    log(f"the run's resistance is the mean over the whole swing: R_T {results['full_ship']['R_total']:.4g} N "
                        f"(the last iteration {results['full_ship_last']['R_total']:.4g} N)")
        except Exception as exc:
            log(f"period-mean coefficients skipped: {exc}")
    attitude_hist = None
    try:                                           # the sinkage and trim at every iteration, anchored on the final estimate
        at_final = results.get("attitude_estimate") or {}
        if hist and at_final.get("sinkage_m") is not None:
            attitude_hist = stab_mod.attitude_history(hist, at_final, hyd, cg_run, stab["static"], rho_w, g, params["reference_values"], factor)
        if attitude_hist is not None:
            np.savetxt(out_dir / "attitude_history.csv", np.column_stack([attitude_hist["iteration"], attitude_hist["sinkage_m"], attitude_hist["trim_deg"]]),
                       delimiter=",", header="iteration,sinkage_m,trim_deg", comments="")
            w = int(((cfg.get("solver") or {}).get("convergence") or {}).get("window", 200) or 200)
            s_s, s_t = stab_mod.settled(attitude_hist["sinkage_m"], w), stab_mod.settled(attitude_hist["trim_deg"], w)
            results["attitude_history"] = {"file": "attitude_history.csv", "window": w, "samples": s_s["samples"],
                                           "sinkage_band_m": s_s["band"], "sinkage_drift_m": s_s["drift"],
                                           "trim_band_deg": s_t["band"], "trim_drift_deg": s_t["drift"],
                                           "sinkage_mean_m": None, "trim_mean_deg": None}
            # the mean the next mesh of a sequence is solved at: over whole periods of the oscillation when it is slower than
            # the window (at least two, as the steady-drag check does), so where in its swing the level stopped does not matter
            from .convergence import dominant_period

            n_h = len(attitude_hist["sinkage_m"])
            settled_part = n_h - n_h // 4                  # the start-up (the first quarter) would hide the period
            wm = w
            per, _strength = dominant_period(attitude_hist["sinkage_m"][-min(settled_part, max(4 * w, 1000)):])
            if per is not None and per > 0.5 * w:
                k_per = max(2, int(math.ceil(w / per)))
                if int(round(k_per * per)) <= settled_part:
                    wm = int(round(k_per * per))
            results["attitude_history"].update(mean_window=int(min(wm, n_h)), period=float(per) if per else None,
                                               sinkage_mean_m=float(np.mean(attitude_hist["sinkage_m"][-wm:])),
                                               trim_mean_deg=float(np.mean(attitude_hist["trim_deg"][-wm:])))
    except Exception as exc:
        log(f"sinkage and trim history not computed: {exc}")
    try:
        from .convergence import ConvergenceSettings, assess_from_files

        man0 = json.loads(solver_manifest.read_text(encoding="utf-8")) if solver_manifest.exists() else {}
        live = man0.get("convergence") or {}
        if live.get("iteration"):                      # the monitor that ran with the solve (exact for sweeps too)
            results["convergence"] = dict(live)
            results["convergence"]["source"] = "live monitor"
        else:
            tdir = man0.get("transcript_dir") or rfile.parent
            results["convergence"] = assess_from_files(rfile, progress.latest_transcript(tdir), ConvergenceSettings.from_config(cfg), man0.get("report_names") or [])
            results["convergence"]["source"] = "report file and transcript"
        results["convergence"]["stopped"] = man0.get("stopped")
        if man0.get("continued_from"):                 # the solve was continued from a saved state: say from where
            results["continued_from"] = man0["continued_from"]
        if man0.get("divergence_retries"):             # the solve blew up and went back to a healthy state, more gently
            results["divergence_retries"] = man0["divergence_retries"]
        log(f"convergence: {results['convergence']['summary']}")
    except Exception as exc:
        log(f"convergence assessment skipped: {exc}")
    from .histories import force_shares, read_wall_time, wall_summary

    wall = read_wall_time(rfile.parent)                  # written by the solve (solver_pyfluent.run_case); older runs have none
    if wall_summary(wall):
        results["wall_time"] = wall_summary(wall)
    sh = force_shares(hist)
    w_conv = int(((cfg.get("solver") or {}).get("convergence") or {}).get("window", 200) or 200)
    if sh is not None and np.isfinite(sh["shear_pct"]).any():
        tail = sh["shear_pct"][-w_conv:]
        tail = tail[np.isfinite(tail)]
        if len(tail):
            results["force_shares"] = {"shear_pct": float(np.mean(tail)), "pressure_pct": float(100.0 - np.mean(tail)),
                                       "window": int(min(w_conv, len(sh["shear_pct"]))), "source": "monitors cf_friction / cd_drag"}
    made = figures(out_dir, hist, profile, fs, L, log, mirror=half_model, attitude=attitude_hist,
                   window=w_conv, V=V, wall=wall,
                   sides=(sides_info.get("profiles") if sides_info else None))
    if pcfg.get("save_pictures", True):
        made += fluent_pictures(solver, zones, out_dir, cfg, log)
        if pcfg.get("fluent_scenes", True):
            try:
                results["fluent_scenes"] = fluent_scenes(solver, zones, params, out_dir, cfg, log)
            except Exception as exc:
                log(f"Fluent scenes failed: {exc}")
        if pcfg.get("mesh_pictures", True):
            try:
                results["mesh_pictures"] = mesh_pictures(solver, zones, params, out_dir, cfg, log)
                made += list(results["mesh_pictures"].values())
            except Exception as exc:
                log(f"mesh pictures failed: {exc}")
    for extra in ((results.get("yplus") or {}).get("figure"), (results.get("nominal_wake") or {}).get("figure")):
        if extra:
            made.append(extra)
    results["figures"] = made
    man_path = solver_manifest
    if man_path.exists():
        try:
            man = json.loads(man_path.read_text(encoding="utf-8"))
            results["mesh"] = {"cell_count": man.get("cell_count"), "adaption": man.get("adaption"), "advanced": man.get("advanced")}
            if man.get("rotating_arm_mrf"):
                results["rotating_arm_mrf"] = man["rotating_arm_mrf"]
        except Exception:
            pass
    pj = out_dir / "powering.json"                        # a re-post of a self-propelled run keeps its self-propulsion point
    if (solver_dir == out_dir.parent / "solver" and str(((cfg.get("propeller") or {}).get("model")) or "none").lower() == "disk"
            and pj.exists() and not results.get("powering")):
        try:
            results["powering"] = json.loads(pj.read_text(encoding="utf-8"))
        except Exception as exc:
            log(f"the self-propulsion point not read: {exc}")
    try:                                               # physical sanity limits, the same for every hull (sanity.py)
        from . import sanity

        results["sanity"] = sanity.check(results)
        log(f"sanity limits: {results['sanity']['verdict']}" + ("" if results["sanity"]["verdict"] == "plausible" else f" - {results['sanity']['summary']}"))
    except Exception as exc:
        log(f"sanity limits not checked: {exc}")
    results["log"] = log.lines
    if seq_p and not results.get("sequence"):             # a re-post of a sequence run keeps what the sequence was
        sj = out_dir.parent / "sequence" / "sequence_results.json"
        if sj.exists():
            try:
                from . import sequencing

                results["sequence"] = sequencing.result_block(json.loads(sj.read_text(encoding="utf-8")))
            except Exception as exc:
                log(f"the record of the mesh sequence not read: {exc}")
    (out_dir / "resistance_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    (out_dir / "resistance_report.md").write_text(report_markdown(cfg, results), encoding="utf-8")
    log(f"report: {out_dir / 'resistance_report.md'}")
    return results


def _monitor_centre(out_dir: Path, manifest: Optional[Path] = None) -> List[float]:
    """The point the solve's cm_pitch monitor was taken about (the CG of that solve; the origin for a
    case set up before the CG input)."""
    try:
        man = json.loads((manifest or Path(out_dir).parent / "solver" / "solver_manifest.json").read_text(encoding="utf-8"))
        mc = man.get("moment_centre")
        return [float(v) for v in mc] if mc else [0.0, 0.0, 0.0]
    except Exception:
        return [0.0, 0.0, 0.0]


def moments_markdown(r: Dict[str, Any]) -> List[str]:
    """Report lines for the forces and moments about the CG and the attitude of the free hull."""
    from . import sanity as _sanity

    f, d = r["fluent"], r["full_ship"]
    at = r.get("attitude_estimate") or {}
    m = r.get("moments_cg")
    nan = float("nan")
    out = [f"- net vertical force (buoyancy at rest {f.get('buoyancy_full', nan):.4g} N removed) = {d['F_vertical']:.4g} N (up +)"]
    if m:
        rp = m["reference_point_cfd"]
        mh = m["M_hydrodynamic_about_cg"]
        full = (r.get("symmetry") or {}).get("domain") == "full"
        out += [f"- moments about {m['reference']} (x {rp[0]:+.4g}, y {rp[1]:+.4g}, z {rp[2]:+.4g} m, CFD frame): pitch {mh[1]:.4g} N·m (+ bow up) without the "
                f"buoyancy at rest (total {m['M_total_about_cg'][1]:.4g} N·m)" + (f", roll {mh[0]:.4g} N·m, yaw {mh[2]:.4g} N·m" if full else ""),
                f"- tow force {m.get('tow_source')}: moment about the CG {m['M_tow_about_cg'][1]:.4g} N·m; trimming moment {m['M_trim_about_cg']:.4g} N·m (+ bow up)"]
    else:
        out.append(f"- net pitch moment about midship on the waterline = {d['M_pitch']:.4g} N·m")
    if at and not _sanity.attitude_credible(r):
        out.append("- free hull: the sinkage and trim estimate is not shown, it lies outside the physical sanity limits")
    elif at:
        out.append(f"- free hull, linear hydrostatic response: sinkage at midship {1e3 * at.get('sinkage_m', nan):.3g} mm"
                   + (f", at the FP {1e3 * at['sinkage_fp_m']:.3g} mm, at the AP {1e3 * at['sinkage_ap_m']:.3g} mm" if at.get("sinkage_fp_m") is not None else "")
                   + f" (down +); trim {at.get('trim_deg', nan):.3g} deg (bow down +)"
                   + (f"; heel {at['heel_deg']:.3g} deg (starboard down +)" if at.get("heel_deg") is not None else ""))
        if at.get("note"):
            out.append(f"- {at['note']}")
    return out


def period_mean_markdown(pm: Dict[str, Any]) -> List[str]:
    """The markdown summary's section on the drag averaged over its oscillation: the mean coefficients, the drag's
    minimum, mean and maximum over that window, and where the final iteration stands ([] without a mean)."""
    if pm.get("C_T") is None:
        return []
    L = ["## Coefficients averaged over the drag's oscillation", "",
         f"- C_T = {pm['C_T']:.6g} ± {pm['u_i_pct']:.2f} % (iterative uncertainty: half the range over {pm['window']} iterations, {pm['basis']})"
         + (f"; C_F = {pm['C_F']:.6g}, C_P = {pm['C_P']:.6g}" if pm.get("C_F") is not None else "")]
    sr = swing_range(pm)
    if sr is not None:
        L += [f"- over {sr['over']}: R_T min {sr['R_T'][0]:.4g} N, mean {sr['R_T'][1]:.4g} N, max {sr['R_T'][2]:.4g} N; "
              f"C_T min {sr['C_T'][0]:.5f}, mean {sr['C_T'][1]:.5f}, max {sr['C_T'][2]:.5f}"]
    return L + [f"- the final iteration stands {pm['last_vs_mean_pct']:+.2f} % from that mean", ""]


def report_markdown(cfg: dict, r: Dict[str, Any]) -> str:
    f, d, h, s, hm = r["fluent"], r["full_ship"], r["hydrostatics"], r["speed"], r["holtrop_mennen"]
    sym = (r.get("symmetry") or {}).get("domain", "half")
    model_note = "half model, reference area = half wetted area, forces doubled" if sym != "full" else "full domain, reference area = wetted area"
    from . import sanity as _sanity

    _sv = _sanity.of(r)
    L = [f"# Still-water resistance — {cfg.get('project_name', 'hull')}", "",
         *([f"> **{'NOT VALID' if _sv['verdict'] == 'invalid' else 'CHECK'}** — {_sv['summary']}", ""] if _sv["verdict"] != "plausible" else []),
         f"Speed {s['V']:.4g} m/s ({s['knots']:.3g} kn), Fn = {s['Fn']:.4f}, Re = {s['Re']:.4g}, "
         f"LWL = {h['LWL']:.4g} m, T = {h['T']:.4g} m, displacement {h['DISP']/1000:.4g} t, WSA (full, static reference) = {d['wetted_area']:.5g} m²"
         + (f", dynamic wetted area {(r.get('fluent') or {}).get('wetted_area_dynamic_model') * (2.0 if sym != 'full' else 1.0):.5g} m²" if (r.get('fluent') or {}).get('wetted_area_dynamic_model') else "")
         + f"; {sym} domain.", "",
         "## Coefficients (full ship, wetted-surface based)", "", "| Quantity | CFD (Fluent VOF/SST) | Empirical |", "|---|---|---|",
         f"| C_T | {d['C_T']:.5f} | Holtrop-Mennen {hm['C_T']:.5f} |",
         f"| C_F (CFD shear) | {d['C_F']:.5f} | ITTC-57 {d['C_F_ittc57']:.5f} |",
         f"| C_P (CFD pressure) | {d['C_P']:.5f} | — |",
         f"| C_R = C_T − C_F | {d['C_R']:.5f} | — |",
         f"| C_W ≈ C_T − (1+k)·C_F,ITTC | {d['C_W_estimate']:.5f} | Holtrop C_W = {hm['R_W'] / (0.5 * r['fluids']['water']['rho'] * s['V']**2 * hm['S']):.5f} |",
         f"| (1+k) used | {d['one_plus_k']:.4f} ({(r.get('ittc78') or {}).get('one_plus_k_source', 'Holtrop')}) | — |",
         f"| R_T [N] | {d['R_total']:.4f} | {hm['R_T']:.4f} |",
         f"| P_E [W] | {d['P_E']:.4f} | {hm['P_E']:.4f} |", "",
         f"## Fluent monitors ({model_note})", "",
         f"- C_d (drag report) = {f['cd_drag']}", f"- C_f (friction expression) = {f['cf_friction']}",
         f"- vertical force coefficient C_z = {f['cz_vertical']}, pitch moment coefficient C_m = {f['cm_pitch']}"
         + (f" (about x {f['cm_pitch_centre'][0]:+.4g}, y {f['cm_pitch_centre'][1]:+.4g}, z {f['cm_pitch_centre'][2]:+.4g} m, CFD frame)" if f.get("cm_pitch_centre") else ""),
         f"- reference area (model, static) = {f['wetted_area_model']:.6g} m²; force source: {f['force_source']}", "",
         "## Forces and moments about the centre of gravity (captive hull, whole ship)", ""] + moments_markdown(r) + [""]
    from .convergence import engineering_detail, run_outcome

    cv = r.get("convergence") or {}
    if cv.get("numerical") or cv.get("engineering"):
        num, eng = cv.get("numerical") or {}, cv.get("engineering") or {}
        L += ["## Convergence marks", "",
              f"- numerical (all scaled residuals below {num.get('target', 1e-3):g}): {'reached at iteration %s' % num.get('iteration') if num.get('converged') else 'not reached'}"
              + (f"; last maximum residual {num['residual_max']:.2e} ({num.get('worst_equation')})" if num.get("residual_max") is not None else ""),
              f"- engineering ({eng.get('quantity')} within {eng.get('tolerance_pct', 0.5):g} % over {eng.get('window', 200)} iterations): "
              f"{'reached at iteration %s' % eng.get('iteration') if eng.get('converged') else ('reached at %s, not held' % eng['first_reached'] if eng.get('first_reached') else 'not reached')}"
              + engineering_detail(eng),
              f"- stop policy: {cv.get('stop_on', 'none')}; {run_outcome(cv.get('stopped'), r.get('iterations'), (cfg.get('solver') or {}).get('iterations'))}", ""]
        from .convergence import ConvergenceSettings, narrative_from_state

        said = narrative_from_state(cv, ConvergenceSettings.from_config(cfg))
        if said:
            L += ["What the checks say: " + " ".join(said), ""]
    yp = (r.get("yplus") or {}).get("stats")
    def _nz(d, k):                               # explicit None values (no faces) print as nan, not TypeError
        v = d.get(k)
        return float("nan") if v is None else v

    if yp and yp.get("area_weighted_mean") is not None:
        L += ["## Wall y+ on the hull", "",
              f"- area-weighted mean {yp['area_weighted_mean']:.1f}, min {_nz(yp, 'min'):.2g}, max {_nz(yp, 'max'):.3g}"
              + (f", p5 {_nz(yp, 'p5'):.1f}, p50 {_nz(yp, 'p50'):.1f}, p95 {_nz(yp, 'p95'):.1f}" if yp.get("p5") is not None else ""),
              f"- target {yp.get('target')}, band {yp['band'][0]:g} .. {yp['band'][1]:g}: {100 * _nz(yp, 'fraction_in_band'):.0f} % of the wetted area inside → {r['yplus'].get('verdict')}", ""]
    wk = r.get("nominal_wake") or {}
    if wk.get("w_nominal") is not None:
        dk = wk["disk"]
        L += ["## Nominal wake at the propeller plane", "",
              f"- disk x = {dk['x']:.4g} m, z = {dk['z']:.4g} m, D = {dk['diameter']:.4g} m (hub {dk['hub_diameter']:.4g} m)",
              f"- nominal wake fraction w_n = {wk['w_nominal']:.4f} (mean u/V = {wk['u_mean_over_V']:.4f}); r-weighted {wk['w_r_weighted']:.4f}; "
              f"local range {wk['w_min']:.3f} .. {wk['w_max']:.3f}", ""]
    if "ittc78" in r:
        e = r["ittc78"]
        L += ["## ITTC-78 extrapolation", "", f"- scale {e['scale']}, C_TS = {e['C_TS']:.5f}, R_TS = {e['R_TS']:.4g} N, P_E,ship = {e['P_E_ship']/1000:.4g} kW", ""]
    if "wave_profile" in r:
        w = r["wave_profile"]
        L += ["## Wave profile on the hull", "", f"- max elevation {w['z_max']:.4g} m at x = {w['x_max_elevation']:.4g} m; min {w['z_min']:.4g} m ({w['n_points']} points)", ""]
    if r.get("stability"):
        from . import stability as stab_mod

        L += [stab_mod.markdown(h, r["stability"]).replace("## Centre of gravity and stability", "## Centre of gravity and stability (hydrostatics)"), ""]
    views = {k: v for k, v in (r.get("cfd_views") or {}).items() if isinstance(v, dict) and v.get("png")}
    if views:
        L += ["## CFD results on the geometry", ""]
        for v in views.values():
            L += [f"- **{v.get('title')}**: {v.get('caption')} ({v['png']})"]
        L += [""]
    if r.get("figures"):
        L += ["## Figures", ""] + [f"- {p}" for p in r["figures"]] + [""]
    pmd = period_mean_markdown(r.get("coefficients_period_mean") or {})
    hn = headline_note(r)
    if pmd and hn:                                   # what the table above is: means over the whole swing, or the last iteration
        pmd.insert(2, "- " + hn)
    L += pmd
    tr = r.get("transom") or {}
    if tr.get("statement"):
        L += ["## Transom", "", "- " + tr["statement"]
              + (f" Transom Froude number Fn_T = {tr['Fn_T']:.2f}." if tr.get("Fn_T") else ""), ""]
    return "\n".join(L)


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="Post-process a converged hull resistance case")
    ap.add_argument("config")
    ap.add_argument("hull_params_json")
    ap.add_argument("case_data")
    ap.add_argument("--out", default="results/post")
    ap.add_argument("--report-file")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(a.hull_params_json, encoding="utf-8") as fh:
        params = json.load(fh)
    post_process(cfg, params, a.case_data, a.out, report_file=a.report_file)
