"""
geometry_pygeometry.py — PyAnsys Geometry (ansys-geometry-core) stage.

Takes the hull CAD solid plus ``hull_params.json`` from the hydrostatics stage and
builds the Fluent-ready half-domain exactly as the Ansys Wigley workshop did it
in SpaceClaim/Discovery (``wigley_hull_split.dsco``):

* hull re-oriented (bow -> -x, up -> +z), trimmed (heeled / yawed in a full
  domain), translated so that the design waterline is z = 0 and midship is x = 0
  (the "baseline adjustment"),
* half domain (default): full hulls are split on the centre plane and the port
  half discarded; full domain (``domain.symmetry: full``): a half hull is
  mirrored so both sides are present, the blocks span -y_max .. y_max and there
  is no midplane,
* two fluid blocks — ``fluid_water`` (z_bottom..0) and ``fluid_air`` (0..z_top) —
  share the free-surface face ``interface`` (share topology ON),
* the hull is boolean-subtracted from both blocks (hull faces -> label ``ship``),
* a body of influence ``boi`` box (own component, no shared topology, extends
  beyond the domain so it never coincides with a boundary face),
* an imprinted band on the symmetry plane -> ``midplane_finer`` (workshop),
* named selections: inflow, outflow, side, midplane, midplane_finer, top, bottom,
  interface, ship, boi,
* export to .scdocx / .pmdb / .fmd (whatever the backend supports).

The script can also just tessellate a CAD hull to STL for the hydrostatics stage
(``tessellate_cad_to_stl``).

Backend: Ansys Geometry Service, Discovery or SpaceClaim (2024 R2+, 26R1 tested
API names).  ``split_body`` needs 25R2+; a boolean fallback is used otherwise.
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import bois as boi_mod
from . import boundaries as bnd
from . import progress

# --------------------------------------------------------------------------------------
# Lazy PyAnsys Geometry import so the module can be imported (and dry-run) without Ansys
# --------------------------------------------------------------------------------------
def _import_geometry():
    import ansys.geometry.core as pyg  # noqa: F401
    from ansys.geometry.core import launch_modeler
    from ansys.geometry.core.connection import (
        launch_modeler_with_discovery,
        launch_modeler_with_geometry_service,
        launch_modeler_with_spaceclaim,
    )
    from ansys.geometry.core.designer import DesignFileFormat, SharedTopologyType
    from ansys.geometry.core.math import (
        UNITVECTOR3D_X,
        UNITVECTOR3D_Y,
        UNITVECTOR3D_Z,
        Plane,
        Point2D,
        Point3D,
        UnitVector3D,
    )
    from ansys.geometry.core.misc import UNITS, Distance
    from ansys.geometry.core.misc.options import TessellationOptions
    from ansys.geometry.core.sketch import Sketch

    return dict(
        launch_modeler=launch_modeler,
        launch_modeler_with_discovery=launch_modeler_with_discovery,
        launch_modeler_with_geometry_service=launch_modeler_with_geometry_service,
        launch_modeler_with_spaceclaim=launch_modeler_with_spaceclaim,
        DesignFileFormat=DesignFileFormat, SharedTopologyType=SharedTopologyType,
        X=UNITVECTOR3D_X, Y=UNITVECTOR3D_Y, Z=UNITVECTOR3D_Z,
        Plane=Plane, Point2D=Point2D, Point3D=Point3D, UnitVector3D=UnitVector3D,
        UNITS=UNITS, Distance=Distance, TessellationOptions=TessellationOptions, Sketch=Sketch,
    )


def launch(cfg: dict):
    """Launch the geometry backend according to cfg['geometry'] across any Ansys release."""
    G = _import_geometry()
    from . import ansys_compat

    gcfg = cfg.get("geometry", {}) or {}
    mode = str(gcfg.get("launcher", "auto")).lower()
    kw = ansys_compat.prepare_geometry_launch_kwargs(gcfg)
    if mode == "discovery":
        modeler = G["launch_modeler_with_discovery"](hidden=bool(gcfg.get("hidden", True)), **kw)
    elif mode == "spaceclaim":
        modeler = G["launch_modeler_with_spaceclaim"](hidden=bool(gcfg.get("hidden", True)), **kw)
    elif mode == "geometry_service":
        modeler = G["launch_modeler_with_geometry_service"](**kw)
    else:
        # auto: Geometry Service -> Discovery -> SpaceClaim, whichever is installed
        modeler = G["launch_modeler"](**kw)
    progress.register_session(modeler)
    return modeler, G


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _xyz(p) -> np.ndarray:
    """Point3D -> numpy array in metres."""
    try:
        return np.array([p.x.m_as("m"), p.y.m_as("m"), p.z.m_as("m")], dtype=float)
    except Exception:  # plain ndarray / already metres
        return np.asarray(p, dtype=float)[:3]


def _bbox(obj) -> Tuple[np.ndarray, np.ndarray]:
    try:
        bb = obj.bounding_box
    except Exception:
        bb = obj.get_bounding_box(tight=True)
    return _xyz(bb.min_corner), _xyz(bb.max_corner)


def _axis_plane(face) -> Optional[Tuple[int, float]]:
    """(axis, offset) of a planar face whose normal is a coordinate axis, from the face itself (a point on it and its
    normal); None for any other face or when the backend cannot evaluate it.  The bounding boxes the geometry
    service reports for faces trimmed by free-form hull edges are loose by up to a millimetre or more, too loose to
    tell the still-water or centre-plane face of the domain from a hull face."""
    try:
        if "PLANE" not in str(getattr(face, "surface_type", "")).upper():
            return None
        n = _xyz(face.normal())
        pt = _xyz(face.point())
    except Exception:
        return None
    ax = int(np.argmax(np.abs(n)))
    if not np.all(np.isfinite(n)) or abs(float(n[ax])) < 1.0 - 1e-6:
        return None
    return ax, float(pt[ax])


def _port_side_bodies(boxes) -> List[int]:
    """Which bodies of a whole hull lie on the port side (y < 0), given each body's box as (lo, hi).  A half domain
    holds only y >= 0, so such a body (a port half of a hull in two parts, a port bilge keel or shaft bracket whose
    starboard twin is in the file) is left out.  Judged from the body's own width, not from the hull's size: a body is
    on the port side when the centre of its box lies off the centre plane to port by more than half its half-width.
    A thin centreline skeg, keel fin or rudder (centred on y = 0) is therefore always kept, however thin.  Nothing is
    left out when every body would be (a hull lying wholly on the port side is not a whole hull)."""
    out = []
    for i, (lo, hi) in enumerate(boxes):
        c, h = 0.5 * (float(lo[1]) + float(hi[1])), 0.5 * (float(hi[1]) - float(lo[1]))
        if c < -0.5 * h:
            out.append(i)
    return out if len(out) < len(boxes) else []


def _on_centre_plane(face, tol: float) -> bool:
    pl = _axis_plane(face)
    if pl is not None:
        return pl[0] == 1 and abs(pl[1]) < tol
    lo, hi = _bbox(face)
    return (hi[1] - lo[1]) < tol and abs(lo[1]) < tol


def rotation_to_axis_angle(R: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rodrigues: proper rotation matrix -> (unit axis, angle)."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if abs(angle - math.pi) < 1e-9:  # 180 deg: axis from the symmetric part
        M = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(M), 0.0, None))
        # fix signs using off-diagonal terms
        i = int(np.argmax(axis))
        for j in range(3):
            if j != i and axis[j] > 1e-12:
                axis[j] = math.copysign(axis[j], M[i, j] / axis[i])
        return axis / np.linalg.norm(axis), math.pi
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    return axis / np.linalg.norm(axis), angle


# --------------------------------------------------------------------------------------
# Tessellation for the hydrostatics stage
# --------------------------------------------------------------------------------------
def tessellate_cad_to_stl(cfg: dict, cad_file: str | Path, stl_out: str | Path, modeler=None) -> Path:
    """Open a CAD hull and write a fine STL of all its bodies (metres, model frame)."""
    own = modeler is None
    if own:
        modeler, G = launch(cfg)
    else:
        G = _import_geometry()
    try:
        return _tessellate_cad_to_stl(cad_file, stl_out, modeler, G,
                                      float((cfg.get("hull", {}) or {}).get("cad_units_scale", 1.0)))
    finally:
        if own:
            _close(modeler)


def _close(modeler) -> None:
    pid = None
    try:
        pid = getattr(getattr(modeler.client, "_product_instance", None), "_pid", None)
    except Exception:
        pid = None
    try:
        modeler.close()
    except Exception as exc:
        print(f"[geometry] geometry backend not closed cleanly: {exc}")
    finally:
        try:
            getattr(progress, "unregister_session", lambda _s: None)(modeler)
        except Exception:
            pass
    if pid:
        _end_backend(int(pid))


def _end_backend(pid: int, wait_s: float = 15.0) -> None:
    """The local geometry service should exit on the close call; the 2026 R1 service stays running (one process of
    about 200 MB per run).  Wait for it a little, then end it."""
    try:
        if platform.system() == "Windows":
            import ctypes

            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x00100000 | 0x0001, False, pid)          # SYNCHRONIZE | PROCESS_TERMINATE
            if not h:
                return                                                       # already gone
            try:
                if k32.WaitForSingleObject(h, int(wait_s * 1000)) == 0x102:  # WAIT_TIMEOUT: still running
                    k32.TerminateProcess(h, 1)
                    print(f"[geometry] the geometry service (process {pid}) did not exit after the close: ended")
            finally:
                k32.CloseHandle(h)
        else:
            import os
            import signal
            import time

            t0 = time.time()
            while time.time() - t0 < wait_s:
                try:
                    os.kill(pid, 0)
                except OSError:
                    return
                time.sleep(0.5)
            os.kill(pid, signal.SIGTERM)
    except Exception as exc:
        print(f"[geometry] could not end the geometry service (process {pid}): {exc}")


_CAD_TEMP_LOCK = threading.Lock()
_CAD_TEMP_LOCAL = threading.local()
_CAD_TEMP_ACTIVE = 0
_ORIG_GETTEMPDIR = tempfile.gettempdir
_ORIG_GETTEMPDIRB = getattr(tempfile, "gettempdirb", None)


def _cad_gettempdir() -> str:
    own = getattr(_CAD_TEMP_LOCAL, "dir", None)
    return own if own is not None else _ORIG_GETTEMPDIR()


def _cad_gettempdirb() -> bytes:
    own = getattr(_CAD_TEMP_LOCAL, "dir", None)
    if own is not None:
        return os.fsencode(own)
    return _ORIG_GETTEMPDIRB() if _ORIG_GETTEMPDIRB is not None else os.fsencode(_ORIG_GETTEMPDIR())


def open_cad(modeler, cad_file: str | Path):
    """Open a CAD file in the geometry service using a thread-isolated temporary directory.

    ansys-geometry-core (0.18) zips the file to ``<gettempdir()>/<file stem>.zip`` for the service and deletes the zip
    afterwards, so two runs or threads opening files of the same name at the same moment would otherwise share one zip.
    Each call gets its own dedicated folder via a thread-local ``gettempdir`` hook (never mutating ``tempfile.tempdir``
    process-wide), so concurrent threads cannot race each other or unrelated callers."""
    global _CAD_TEMP_ACTIVE
    base_tmp = _ORIG_GETTEMPDIR()
    own = tempfile.mkdtemp(prefix="hullres_cad_", dir=base_tmp)
    prev_dir = getattr(_CAD_TEMP_LOCAL, "dir", None)
    with _CAD_TEMP_LOCK:
        if _CAD_TEMP_ACTIVE == 0:
            tempfile.gettempdir = _cad_gettempdir
            if _ORIG_GETTEMPDIRB is not None:
                tempfile.gettempdirb = _cad_gettempdirb
        _CAD_TEMP_ACTIVE += 1
    _CAD_TEMP_LOCAL.dir = own
    try:
        return modeler.open_file(str(cad_file))
    finally:
        _CAD_TEMP_LOCAL.dir = prev_dir
        with _CAD_TEMP_LOCK:
            _CAD_TEMP_ACTIVE = max(0, _CAD_TEMP_ACTIVE - 1)
            if _CAD_TEMP_ACTIVE == 0:
                tempfile.gettempdir = _ORIG_GETTEMPDIR
                if _ORIG_GETTEMPDIRB is not None:
                    tempfile.gettempdirb = _ORIG_GETTEMPDIRB
        shutil.rmtree(own, ignore_errors=True)


def _tessellate_cad_to_stl(cad_file: str | Path, stl_out: str | Path, modeler, G: dict, units_scale: float = 1.0) -> Path:
    design = open_cad(modeler, cad_file)
    bodies = design.get_all_bodies()
    if not bodies:
        raise RuntimeError("No bodies found in the CAD file")
    bmin = np.min([_bbox(b)[0] for b in bodies], axis=0)
    bmax = np.max([_bbox(b)[1] for b in bodies], axis=0)
    L = float(np.max(bmax - bmin))
    opts = G["TessellationOptions"](surface_deviation=G["Distance"](L * 2e-5, G["UNITS"].m),
                                    angle_deviation=0.03, max_aspect_ratio=20.0, watertight=True)
    import pyvista as pv

    merged = pv.PolyData()
    for b in bodies:
        pd = b.tessellate(merge=True, tess_options=opts)
        merged = merged.merge(pd) if merged.n_points else pd
    merged = merged.clean().triangulate()
    if abs(units_scale - 1.0) > 1e-12:          # hull.cad_units_scale: the same correction the domain build applies
        merged.points = np.asarray(merged.points, dtype=float) * float(units_scale)
    stl_out = Path(stl_out)
    stl_out.parent.mkdir(parents=True, exist_ok=True)
    merged.save(str(stl_out))
    return stl_out


# --------------------------------------------------------------------------------------
# Face classification
# --------------------------------------------------------------------------------------
def classify_faces(bodies, dom: dict, tol: float, band: Tuple[float, float],
                   hull_groups: Optional[Dict[str, np.ndarray]] = None, group_tol: float = 0.0,
                   mrf_zones: Optional[List[dict]] = None,
                   mrf_bodies: Optional[List[Tuple[dict, object]]] = None) -> Dict[str, list]:
    """Assign every face of the fluid bodies to a boundary label by its bounding box.

    ``hull_groups`` (name -> CFD-frame centroids picked in the GUI) splits the hull
    faces into extra named selections (``ship_transom``, ``ship_deck``, ...); every
    other hull face stays in ``ship``.  When ``mrf_zones`` / ``mrf_bodies`` are given,
    cylindrical MRF socket faces on ``fluid_water`` and outer cylinder faces on
    ``fluid_prop_mrf`` become ``mrf_interface`` while inner 3D blade/hub faces become
    ``rotor_wall``.
    """
    full = str(dom.get("symmetry", "half")) == "full"
    labels: Dict[str, list] = {
        k: [] for k in ("inflow", "outflow", "side", "midplane", "midplane_finer", "top", "bottom", "interface", "mrf_interface", "ship")
    }
    for g in (hull_groups or {}):
        labels[g] = []
    for mz, _mb in (mrf_bodies or []):
        labels.setdefault(f"rotor_wall{mz.get('suffix', '')}", [])
    planes = [("inflow", 0, dom["x_in"]), ("outflow", 0, dom["x_out"]), ("side", 1, dom["y_max"]),
              ("bottom", 2, dom["z_bottom"]), ("top", 2, dom["z_top"])]
    if not dom.get("single_phase_submerged", False):
        planes.append(("interface", 2, 0.0))
    if full:
        planes.append(("side", 1, dom.get("y_min", -dom["y_max"])))      # both sides of a full domain are 'side'
    else:
        planes.append(("midplane", 1, 0.0))
    band_tol = 100.0 * tol                                     # the loose boxes of trimmed faces (see _axis_plane)
    for body in bodies:
        for face in body.faces:
            lo, hi = _bbox(face)
            assigned = None
            pl = _axis_plane(face)
            for name, ax, val in planes:
                if pl is not None:                                   # a plane normal to an axis: its own offset decides
                    if pl[0] == ax and abs(pl[1] - val) < tol:
                        assigned = name
                        break
                elif (hi[ax] - lo[ax]) < tol and abs(lo[ax] - val) < tol:   # fallback: the bounding box
                    assigned = name
                    break
            if assigned == "midplane" and (band[0] - band_tol) < lo[2] and hi[2] < (band[1] + band_tol):
                assigned = "midplane_finer"  # imprinted band next to the hull
            if assigned is None and mrf_zones:
                for mz in mrf_zones:
                    m_tol = max(0.03 * float(mz["R_mrf"]), 2.5e-3)
                    if (
                        lo[0] >= float(mz["x_mrf_lo"]) - m_tol
                        and hi[0] <= float(mz["x_mrf_hi"]) + m_tol
                        and lo[1] >= float(mz["y"]) - float(mz["R_mrf"]) - m_tol
                        and hi[1] <= float(mz["y"]) + float(mz["R_mrf"]) + m_tol
                        and lo[2] >= float(mz["z"]) - float(mz["R_mrf"]) - m_tol
                        and hi[2] <= float(mz["z"]) + float(mz["R_mrf"]) + m_tol
                    ):
                        assigned = "mrf_interface"
                        break
            if assigned is None and hull_groups:
                assigned = bnd.assign_group(0.5 * (lo + hi), hull_groups, group_tol, bbox=(lo, hi), mirror_y=full)
            labels[assigned or "ship"].append(face)

    for mz, mb in (mrf_bodies or []):
        sfx = mz.get("suffix", "")
        r_mrf = float(mz["R_mrf"])
        yp, zp = float(mz["y"]), float(mz["z"])
        x_lo, x_hi = float(mz["x_mrf_lo"]), float(mz["x_mrf_hi"])
        m_tol = max(0.025 * r_mrf, 1.5e-3)
        rw_key = f"rotor_wall{sfx}"
        for face in mb.faces:
            lo, hi = _bbox(face)
            r_ext = max(
                abs(lo[1] - yp),
                abs(hi[1] - yp),
                abs(lo[2] - zp),
                abs(hi[2] - zp),
            )
            if (
                (abs(hi[0] - x_lo) <= m_tol and abs(lo[0] - x_lo) <= m_tol)
                or (abs(lo[0] - x_hi) <= m_tol and abs(hi[0] - x_hi) <= m_tol)
                or r_ext >= 0.93 * r_mrf
            ):
                labels["mrf_interface"].append(face)
            else:
                labels[rw_key].append(face)
    return labels


def build_bois(design, bois: List[dict], G: dict, log: List[str]) -> Dict[str, object]:
    """Create one solid per BOI in its own component (no shared topology) and a named
    selection carrying the BOI name.  Returns name -> body."""
    X, Y, Z, Plane, Point2D, Point3D, UnitVector3D, Distance, Sketch = (
        G["X"], G["Y"], G["Z"], G["Plane"], G["Point2D"], G["Point3D"], G["UnitVector3D"], G["Distance"], G["Sketch"])
    comp = design.add_component("boi")
    bodies: Dict[str, object] = {}
    for d in bois:
        b = boi_mod.BOI.from_dict(d)
        if not b.enabled:
            log.append(f"BOI {b.name} disabled — skipped")
            continue
        if b.shape == "box":
            cx, cy, cz = b.center
            lx, ly, lz = b.size
            sk = Sketch(plane=Plane(origin=Point3D([0, 0, cz - 0.5 * lz]), direction_x=X, direction_y=Y))
            sk.box(Point2D([cx, cy]), width=lx, height=ly)
            body = comp.extrude_sketch(b.name, sk, Distance(lz))
            if abs(b.yaw_deg) > 1e-9:
                body.rotate(Point3D([cx, cy, cz]), UnitVector3D([0, 0, 1]), math.radians(b.yaw_deg))
        elif b.shape == "cylinder":
            cx, cy, cz = b.center
            if b.axis == "z":
                plane = Plane(origin=Point3D([0, 0, cz - 0.5 * b.height]), direction_x=X, direction_y=Y)
                c2 = Point2D([cx, cy])
            elif b.axis == "x":
                plane = Plane(origin=Point3D([cx - 0.5 * b.height, 0, 0]), direction_x=Y, direction_y=Z)
                c2 = Point2D([cy, cz])
            else:
                plane = Plane(origin=Point3D([0, cy - 0.5 * b.height, 0]), direction_x=Z, direction_y=X)
                c2 = Point2D([cz, cx])
            sk = Sketch(plane=plane)
            sk.circle(c2, b.radius)
            body = comp.extrude_sketch(b.name, sk, Distance(b.height))
        else:  # Kelvin wedge prism
            p2 = b.wedge_corners_2d()
            z0, z1 = b.z_range
            sk = Sketch(plane=Plane(origin=Point3D([0, 0, z0]), direction_x=X, direction_y=Y))
            sk.triangle(Point2D(p2[0].tolist()), Point2D(p2[1].tolist()), Point2D(p2[2].tolist()))
            body = comp.extrude_sketch(b.name, sk, Distance(z1 - z0))
        design.create_named_selection(b.name, faces=list(body.faces))
        bodies[b.name] = body
        log.append(f"BOI {b.name}: {b.describe()} -> named selection '{b.name}' ({len(body.faces)} faces)")
    if not bodies:
        raise RuntimeError("Every BOI is disabled — at least one body of influence is needed for the wake refinement")
    return bodies


# --------------------------------------------------------------------------------------
# Main builder
# --------------------------------------------------------------------------------------
def build_domain(cfg: dict, params: dict, cad_file: str | Path, out_dir: str | Path, modeler=None) -> dict:
    """Build the half domain around the hull and export it.  Returns a manifest dict.
    The geometry backend launched here is closed again whatever happens."""
    own = modeler is None
    if own:
        modeler, G = launch(cfg)
    else:
        G = _import_geometry()
    try:
        return _build_domain(cfg, params, cad_file, out_dir, modeler, G)
    finally:
        if own:
            _close(modeler)


def _build_domain(cfg: dict, params: dict, cad_file: str | Path, out_dir: str | Path, modeler, G: dict) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, Y, Z, Plane, Point2D, Point3D, UnitVector3D, Distance, Sketch = (
        G["X"], G["Y"], G["Z"], G["Plane"], G["Point2D"], G["Point3D"], G["UnitVector3D"], G["Distance"], G["Sketch"])
    STT = G["SharedTopologyType"]

    dom = params["domain"]
    hyd = params["hydrostatics"]
    adj = params["baseline_adjustment"]
    L = hyd["LWL"]
    tol = 1e-6 * L

    design = open_cad(modeler, cad_file)
    hull_bodies = design.get_all_bodies()
    hull_name_filter = (cfg.get("hull", {}) or {}).get("body_name")
    if hull_name_filter:
        hull_bodies = [b for b in hull_bodies if hull_name_filter.lower() in b.name.lower()]
    if not hull_bodies:
        raise RuntimeError("No hull body found in the CAD file")
    log: List[str] = []

    # ---- 1. units, frame rotation, trim, baseline translation -------------------------
    # STEP/IGES/Parasolid/scdocx carry their own units, so the CAD normally needs no
    # scaling; hull.cad_units_scale exists for files whose declared unit is wrong.
    # the scale ratio lambda: a ship-size file is built at 1/lambda for a model run (hull.scale_ratio)
    from . import tank
    units_scale = float((cfg.get("hull", {}) or {}).get("cad_units_scale", 1.0)) * tank.length_factor(cfg)
    R = np.array(adj["frame_rotation_rows_cfd_axes_in_model"], dtype=float)
    axis, ang = rotation_to_axis_angle(R)
    full_domain = str(dom.get("symmetry", params.get("symmetry", {}).get("domain", "half"))) == "full"
    # static attitude (trim, and heel/drift in a full domain) about the pivot the hydro stage used
    R_att = np.array(adj.get("attitude_matrix_3x3") or np.eye(3), dtype=float)
    if "attitude_matrix_3x3" not in adj and abs(float(adj.get("trim_deg", 0.0))) > 0:   # params from an older hydro stage
        t = math.radians(float(adj["trim_deg"]))
        # same matrix as hydrostatics.attitude_matrix (rotation about +y by -trim: bow-down positive)
        R_att = np.array([[math.cos(t), 0, -math.sin(t)], [0, 1, 0], [math.sin(t), 0, math.cos(t)]])
    att_axis, att_ang = rotation_to_axis_angle(R_att)
    dx, dy, dz = adj["translate"]
    for b in hull_bodies:
        if abs(units_scale - 1.0) > 1e-12:
            b.scale(units_scale)
        if ang > 1e-12:
            b.rotate(Point3D([0, 0, 0]), UnitVector3D(axis), ang)
    log.append(f"hull re-oriented to the CFD axes (axis={axis.round(4).tolist()}, angle={math.degrees(ang):.2f} deg)")

    # Unite touching multi-solid CAD bodies (e.g. bracket pads or skegs flush with hull shell)
    if len(hull_bodies) > 1:
        merged_bods = [hull_bodies[0]]
        for hb_extra in hull_bodies[1:]:
            united_ok = False
            for tgt in merged_bods:
                b0_lo, b0_hi = _bbox(tgt)
                b1_lo, b1_hi = _bbox(hb_extra)
                if np.all(b0_lo <= b1_hi + 10.0 * tol) and np.all(b1_lo <= b0_hi + 10.0 * tol):
                    try:
                        tgt.unite(hb_extra)
                        united_ok = True
                        break
                    except Exception:
                        pass
            if not united_ok:
                merged_bods.append(hb_extra)
        if len(merged_bods) < len(hull_bodies):
            log.append(f"multi-solid CAD: united {len(hull_bodies)} touching solids into {len(merged_bods)} solid(s)")
            hull_bodies = merged_bods

    # ---- 2. half hull on +y (half domain) or both sides (full domain) ------------------------
    # done upright (before the attitude rotation), exactly as the hydro stage builds its full
    # hull: the mirror image of a heeled or yawed half hull is not the other side of that hull
    lo = np.min([_bbox(b)[0] for b in hull_bodies], axis=0)
    hi = np.max([_bbox(b)[1] for b in hull_bodies], axis=0)
    # the hydro stage already classified the input (trimesh, exact); the bounding boxes of the
    # CAD backend are only the fallback for parameters written by an older hydro stage
    sym_in = params.get("symmetry") or {}
    kind, side = sym_in.get("input_kind"), sym_in.get("input_side")
    is_full_input = (kind == "full") if kind in ("full", "half") else bool(lo[1] < -tol * 100 and hi[1] > tol * 100)
    on_minus_y = (side == "-y") if kind == "half" else bool(hi[1] < tol * 100)
    log.append(f"hull input: {'full' if is_full_input else 'half'} hull" + (f" on {side}" if kind == "half" else "") + f" ({'hydro classification' if kind else 'bounding box'})")
    if full_domain:
        if not is_full_input:                                     # half hull given: mirror a copy to the other side
            centre_plane = Plane(origin=Point3D([0, 0, 0]), direction_x=X, direction_y=Z)
            mirrored = []
            for b in hull_bodies:
                try:
                    c = b.copy(b.parent_component, f"{b.name}_mirror")
                except Exception:
                    c = b.copy(design, f"{b.name}_mirror")
                c.mirror(centre_plane)
                mirrored.append(c)
            # one closed solid per half and its mirror: subtracted one after the other, the two halves left their shared
            # centre-plane faces as a sheet inside the hull, and Fluent Meshing filled the hull with cells (the live
            # self-propelled run of 12 November 2026: walls with fluid on both sides, twice the wetted area at rest)
            apart, united = [], 0
            for b, c in zip(list(hull_bodies), mirrored):
                try:
                    b.unite(c)
                    united += 1
                except Exception as exc:
                    apart.append(c)
                    log.append(f"WARNING: {b.name} not united with its mirror ({exc}); the two are subtracted one after the other")
            hull_bodies = list(hull_bodies) + apart
            log.append(f"full domain: half hull mirrored across the centre plane and united with it ({united} of {len(mirrored)} bodies "
                       "made whole)")
        else:
            log.append("full domain: full hull used as given")
    elif is_full_input:  # full hull in a half domain
        # not split first: the blocks of a half domain start at y = 0, so subtracting the whole hull from them cuts it
        # at the centre plane by itself.  A split (split_body) of a free-form hull left unequal halves with a sliver
        # face, and the subtraction of that half then failed ("empty (complete) subtraction").
        port = [hull_bodies[i] for i in _port_side_bodies([_bbox(b) for b in hull_bodies])]   # a hull in parts
        for b in port:
            design.delete_body(b)
        hull_bodies = [b for b in hull_bodies if b not in port]
        log.append("full hull: subtracted whole from the half-domain blocks, which cut it at the centre plane"
                   + (f"; {len(port)} bod{'y' if len(port) == 1 else 'ies'} lying wholly on the port side left out" if port else ""))
    elif on_minus_y:  # half hull lying on -y -> mirror to +y
        for b in hull_bodies:
            b.mirror(Plane(origin=Point3D([0, 0, 0]), direction_x=X, direction_y=Z))
        log.append("half hull mirrored from -y to +y")

    # ---- 2b. static attitude about the pivot of the hydro stage, then the baseline shift ------
    if att_ang > 1e-12:
        if adj.get("pivot_rotated_model_frame"):
            c = np.asarray(adj["pivot_rotated_model_frame"], dtype=float)
        else:
            lo_, hi_ = np.min([_bbox(b)[0] for b in hull_bodies], axis=0), np.max([_bbox(b)[1] for b in hull_bodies], axis=0)
            c = 0.5 * (lo_ + hi_)
        for b in hull_bodies:
            b.rotate(Point3D(c.tolist()), UnitVector3D(att_axis), att_ang)
    for b in hull_bodies:
        if abs(dx) > 1e-12:
            b.translate(UnitVector3D([math.copysign(1.0, dx), 0, 0]), Distance(abs(dx)))
        if abs(dy) > 1e-12:
            b.translate(UnitVector3D([0, math.copysign(1.0, dy), 0]), Distance(abs(dy)))
        if abs(dz) > 1e-12:
            b.translate(UnitVector3D([0, 0, math.copysign(1.0, dz)]), Distance(abs(dz)))
    log.append(f"attitude trim={adj.get('trim_deg', 0.0)} heel={adj.get('heel_deg', 0.0)} drift={adj.get('drift_deg', 0.0)} deg "
               f"about the hydro-stage pivot, translate=({dx:.5f},{dy:.5f},{dz:.5f})")

    # ---- 3. fluid blocks (share topology; single-phase water when deeply submerged) ----
    fluid = design.add_component("fluid")
    x_in, x_out, y_max, z_bot, z_top = dom["x_in"], dom["x_out"], dom["y_max"], dom["z_bottom"], dom["z_top"]
    y_min = float(dom.get("y_min", -y_max if full_domain else 0.0))
    xc, yc = 0.5 * (x_in + x_out), 0.5 * (y_min + y_max)
    single_phase = bool(dom.get("single_phase_submerged", False))
    if single_phase:
        sk_w = Sketch(plane=Plane(origin=Point3D([0, 0, z_bot]), direction_x=X, direction_y=Y))
        sk_w.box(Point2D([xc, yc]), width=x_out - x_in, height=y_max - y_min)
        water = fluid.extrude_sketch("fluid_water", sk_w, Distance(z_top - z_bot))
        air = None
        log.append(f"single-phase submerged water block: x[{x_in:.4g},{x_out:.4g}] y[{y_min:.4g},{y_max:.4g}] z[{z_bot:.4g},{z_top:.4g}]")
    else:
        sk_w = Sketch(plane=Plane(origin=Point3D([0, 0, z_bot]), direction_x=X, direction_y=Y))
        sk_w.box(Point2D([xc, yc]), width=x_out - x_in, height=y_max - y_min)
        water = fluid.extrude_sketch("fluid_water", sk_w, Distance(-z_bot))
        sk_a = Sketch(plane=Plane(origin=Point3D([0, 0, 0.0]), direction_x=X, direction_y=Y))
        sk_a.box(Point2D([xc, yc]), width=x_out - x_in, height=y_max - y_min)
        air = fluid.extrude_sketch("fluid_air", sk_a, Distance(z_top))
        log.append(f"fluid blocks: x[{x_in:.4g},{x_out:.4g}] y[{y_min:.4g},{y_max:.4g}] z[{z_bot:.4g},0] and z[0,{z_top:.4g}]")

    # ---- 4. subtract the hull from fluid block(s), then remove the hull ----------------
    for i, hb in enumerate(hull_bodies):
        water.subtract(hb, keep_other=True)
        if air is not None:
            air.subtract(hb, keep_other=True)
    for hb in hull_bodies:
        try:
            design.delete_body(hb)
        except Exception as exc:  # already consumed by the boolean
            log.append(f"hull body {hb.name} not deleted explicitly ({exc})")
    log.append("hull subtracted from water and air blocks; hull solid removed")

    # ---- 4b. optional 3D Blade-Behind-Hull MRF rotating zone(s) inside fluid_water --
    mrf_zones: List[dict] = []
    mrf_bodies: List[Tuple[dict, object]] = []
    try:
        from .blade import cfd_behind as _mrf_bh

        mrf_zones = _mrf_bh.build_behind_hull_mrf_zone_cad(cfg, params, out_dir.parent, out_dir)
    except Exception as exc_mrf_cad:
        if str(((cfg.get("propeller") or {}).get("model")) or "").lower() in ("mrf_blade", "mrf", "blade_mrf"):
            raise RuntimeError(f"3D Behind-Hull MRF CAD generation failed: {exc_mrf_cad}") from exc_mrf_cad
        mrf_zones = []
    for mz in mrf_zones:
        sk_cyl = Sketch(plane=Plane(origin=Point3D([float(mz["x_mrf_lo"]), 0.0, 0.0]), direction_x=Y, direction_y=Z))
        sk_cyl.circle(Point2D([float(mz["y"]), float(mz["z"])]), float(mz["R_mrf"]))
        cyl_cut = design.extrude_sketch(f"cut_{mz['name']}", sk_cyl, Distance(float(mz["L_mrf"])))
        water.subtract(cyl_cut, keep_other=False)
        try:
            design.delete_body(cyl_cut)
        except Exception:
            pass
        comp_ins = design.insert_file(str(mz["mrf_fluid_step"]))
        ins_bods = list(comp_ins.get_all_bodies())
        if not ins_bods:
            raise RuntimeError(f"Inserted MRF zone STEP {mz['mrf_fluid_step']} contained no solid body")
        try:
            fluid.move_bodies_to_component(ins_bods)
            mb = ins_bods[0]
        except Exception:
            mb = ins_bods[0].copy(fluid, mz["name"])
            for ob in list(ins_bods):
                try:
                    comp_ins.delete_body(ob)
                except Exception:
                    try:
                        design.delete_body(ob)
                    except Exception:
                        pass
        try:
            mb.set_name(mz["name"])
        except Exception:
            try:
                mb.name = mz["name"]
            except Exception:
                pass
        try:
            design.delete_component(comp_ins)
        except Exception:
            pass
        mrf_bodies.append((mz, mb))
        log.append(
            f"3D MRF rotating zone '{mz['name']}' embedded at ({mz['x']:.4g}, {mz['y']:.4g}, {mz['z']:.4g}) m: "
            f"Z={mz['Z']}, D={mz['D']:.4g} m, R_mrf={mz['R_mrf']:.4g} m, x=[{mz['x_mrf_lo']:.4g}, {mz['x_mrf_hi']:.4g}] m"
        )

    # ---- 5. midplane_finer imprint band --------------------------------------------
    band = tuple(dom["midplane_finer_band_z"])
    if not single_phase and dom.get("midplane_finer", cfg.get("mesh", {}).get("midplane_finer", True)) and not full_domain:
        try:
            mid_plane = Plane(origin=Point3D([0, 0, 0]), direction_x=X, direction_y=Z)
            for body, zline in ((water, band[0]), (air, band[1])):
                if body is None or not (z_bot < zline < z_top) or abs(zline) < tol:
                    continue
                mid_faces = [f for f in body.faces if _on_centre_plane(f, 10 * tol)]
                sk = Sketch(plane=mid_plane)
                sk.segment(Point2D([x_in - 0.1 * L, zline]), Point2D([x_out + 0.1 * L, zline]))
                body.imprint_curves(faces=mid_faces, sketch=sk)
            log.append(f"midplane imprinted at z = {band[0]:.4g} (water) and z = {band[1]:.4g} (air)")
        except Exception as exc:
            log.append(f"midplane_finer imprint skipped: {exc}")

    # ---- 6. bodies of influence (separate component, no shared topology) ----------
    bois = dom.get("bois") or [boi_mod.BOI(name="boi_wake", shape="box",
                                           center=[0.5 * (dom["boi"]["x_min"] + dom["boi"]["x_max"]), 0.5 * (dom["boi"]["y_min"] + dom["boi"]["y_max"]),
                                                   0.5 * (dom["boi"]["z_min"] + dom["boi"]["z_max"])],
                                           size=[dom["boi"]["x_max"] - dom["boi"]["x_min"], dom["boi"]["y_max"] - dom["boi"]["y_min"],
                                                 dom["boi"]["z_max"] - dom["boi"]["z_min"]]).to_dict()]
    boi_bodies = build_bois(design, bois, G, log)

    # ---- 7. named selections ---------------------------------------------------------
    groups = {k: np.asarray(v, dtype=float) for k, v in (params.get("boundaries", {}).get("hull_face_groups") or {}).items()}
    fluid_bodies = [water] if air is None else [water, air]
    labels = classify_faces(
        fluid_bodies, dom, tol * 10, band,
        hull_groups=groups or None, group_tol=0.02 * L,
        mrf_zones=mrf_zones or None, mrf_bodies=mrf_bodies or None,
    )
    created = {}
    for name, faces in labels.items():
        if faces:
            design.create_named_selection(name, faces=faces)
            created[name] = len(faces)
    log.append(f"named selections: {created}")
    if sum(n for k, n in created.items() if k.startswith("ship")) == 0:
        raise RuntimeError("No hull faces were found after the boolean subtraction — check the hull position relative to the domain")

    # ---- 8. share topology on the fluid component ---------------------------------------
    try:
        fluid.set_shared_topology(STT.SHARETYPE_SHARE)
    except Exception as exc:
        if (cfg.get("mesh", {}) or {}).get("fluent_share_topology"):
            log.append(f"set_shared_topology failed ({exc}); mesh.fluent_share_topology is on, so Fluent Meshing applies it")
        else:
            raise RuntimeError(f"set_shared_topology failed ({exc}). Without shared topology the water and air blocks are "
                               "meshed as disconnected regions (non-conformal interface, wrong free surface); set "
                               "mesh.fluent_share_topology: true to let Fluent Meshing apply it instead") from exc

    # ---- 9. export ----------------------------------------------------------------------
    stem = cfg.get("project_name", "hull_domain")
    files = {}
    for fmt, fn in (("scdocx", design.export_to_scdocx), ("pmdb", design.export_to_pmdb), ("fmd", design.export_to_fmd)):
        try:
            # PyAnsys Geometry treats the argument as a folder and writes <design name>.<fmt>
            # into it; the file is renamed to <project>_domain.<fmt> so the mesh stage and the
            # user find one predictable file (the old code produced a folder called *.scdocx).
            written = Path(fn(out_dir))
            target = out_dir / f"{stem}_domain.{fmt}"
            if written.resolve() != target.resolve():
                if target.is_dir():
                    import shutil

                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
                written.replace(target)
            files[fmt] = str(target)
        except Exception as exc:
            log.append(f"export {fmt} failed: {exc}")
    if not files:
        raise RuntimeError("Geometry export failed for every format")

    hull_faces = [f for k, v in labels.items() if k.startswith("ship") for f in v]
    hull_lo = np.min([_bbox(f)[0] for f in hull_faces], axis=0).tolist()
    hull_hi = np.max([_bbox(f)[1] for f in hull_faces], axis=0).tolist()
    manifest = {
        "files": files,
        "preferred_file": files.get("scdocx" if platform.system() == "Windows" else "pmdb") or next(iter(files.values())),
        "bodies": {
            "water": water.name,
            "air": air.name if air is not None else None,
            "single_phase": single_phase,
            "mrf": [mz["name"] for mz, _ in mrf_bodies],
            "bois": {k: b.name for k, b in boi_bodies.items()},
        },
        "mrf_zones": mrf_zones,
        "named_selections": created | {k: len(b.faces) for k, b in boi_bodies.items()},
        "hull_bbox_cfd": [hull_lo, hull_hi],
        "domain": dom,
        "log": log,
    }
    (out_dir / "geometry_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for line in log:
        print("[geometry]", line)
    return manifest


def dry_run(cfg: dict, params: dict) -> dict:
    """Print the geometry plan without launching any Ansys product."""
    dom = params["domain"]
    full = str(dom.get("symmetry", "half")) == "full"
    y_min = float(dom.get("y_min", -dom["y_max"] if full else 0.0))
    sides = ["inflow", "outflow", "side", "top", "bottom", "interface", "ship"] + ([] if full else ["midplane", "midplane_finer"])
    plan = {
        "symmetry": "full domain (both sides, mirrored hull if a half hull is given)" if full else "half domain (y >= 0, symmetry midplane)",
        "water_block": {"x": [dom["x_in"], dom["x_out"]], "y": [y_min, dom["y_max"]], "z": [dom["z_bottom"], 0.0]},
        "air_block": {"x": [dom["x_in"], dom["x_out"]], "y": [y_min, dom["y_max"]], "z": [0.0, dom["z_top"]]},
        "bois": [{"name": b["name"], "shape": b["shape"], "enabled": b.get("enabled", True), "size_mesh": b["size_mesh"],
                  "geometry": boi_mod.BOI.from_dict(b).describe()} for b in dom.get("bois", [])] or [dom["boi"]],
        "midplane_finer_band_z": None if full else dom["midplane_finer_band_z"],
        "named_selections": sides + list((params.get("boundaries", {}).get("hull_face_groups") or {}).keys())
                            + [b["name"] for b in dom.get("bois", [])],
        "boundary_types": params.get("boundaries", {}).get("types"),
        "transform": params["baseline_adjustment"],
    }
    print(json.dumps(plan, indent=2))
    return plan


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="Build the Fluent half-domain around a hull with PyAnsys Geometry")
    ap.add_argument("config")
    ap.add_argument("hull_params_json")
    ap.add_argument("--cad", help="hull CAD file (default: config hull.file)")
    ap.add_argument("--out", default="results/geometry")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tessellate", help="only write an STL of the CAD hull to this path")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if Path(a.hull_params_json).exists():
        with open(a.hull_params_json, encoding="utf-8") as fh:
            params = json.load(fh)
    else:
        params = None
    if params is None and not a.tessellate:
        ap.error(f"hull parameters not found: {a.hull_params_json} (run the hydro stage first)")
    cad = a.cad or cfg["hull"]["file"]
    if a.tessellate:
        print(tessellate_cad_to_stl(cfg, cad, a.tessellate))
    elif a.dry_run:
        dry_run(cfg, params)
    else:
        build_domain(cfg, params, cad, a.out)
