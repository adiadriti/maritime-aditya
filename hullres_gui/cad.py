"""
cad.py — load a hull for the viewport as *pickable faces* plus a closed
triangle mesh for the hydrostatics.

Three loaders, tried in this order:

* surface meshes (.stl/.obj/.ply): one face entity "hull" (trimesh)
* CAD solids (.step/.stp/.iges/.igs): OpenCascade through **cadquery** — every
  B-rep face is tessellated separately so the user can click individual CAD
  faces (transom, deck, bulb ...).  No Ansys licence needed.
* CAD solids when cadquery is missing: **PyAnsys Geometry** (``body.tessellate
  (merge=False)`` returns one block per face).  Needs the Geometry Service /
  Discovery / SpaceClaim licence that the geometry stage uses anyway.

Everything is returned in the *rotated model frame* used by the hydrostatics
stage (metres, bow towards -x, z up), i.e. with ``hull.length_axis`` /
``hull.up_axis`` and the unit scale already applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from hullres import hydrostatics as hydro

MESH_EXT = {".stl", ".obj", ".ply", ".off"}
CAD_EXT = {".step", ".stp", ".iges", ".igs"}


@dataclass
class HullFace:
    index: int
    name: str
    points: np.ndarray          # (n, 3) model frame, metres
    triangles: np.ndarray       # (m, 3) int
    area: float = 0.0
    centroid: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def polydata(self):
        import pyvista as pv

        faces = np.hstack([np.full((len(self.triangles), 1), 3), self.triangles]).astype(np.int64).ravel()
        return pv.PolyData(self.points, faces, deep=True)


@dataclass
class HullModel:
    path: Path
    kind: str                     # "mesh" | "step-cadquery" | "step-pyansys"
    mesh: "object"                # trimesh.Trimesh, rotated model frame (metres)
    faces: List[HullFace]
    notes: List[str] = field(default_factory=list)

    @property
    def n_faces(self) -> int:
        return len(self.faces)


# ------------------------------------------------------------------------------------------
def _frame_transform(cfg_hull: dict, scale: float) -> np.ndarray:
    R = hydro.frame_rotation(cfg_hull.get("length_axis", "+x"), cfg_hull.get("up_axis", "+z"))
    T = np.eye(4)
    T[:3, :3] = R * scale
    return T


def load_hull(path: str | Path, cfg_hull: dict, step_tolerance: float = 1e-4, angular_tolerance: float = 0.05) -> HullModel:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in MESH_EXT:
        return _load_mesh(path, cfg_hull)
    if ext in CAD_EXT:
        try:
            from .cad_cache import load_cad
            return load_cad(_load_step_cadquery, path, cfg_hull, step_tolerance, angular_tolerance)
        except ImportError as exc:
            notes = [f"cadquery not available ({exc}); trying PyAnsys Geometry"]
            import os

            if not any(k.startswith("AWP_ROOT") for k in os.environ):
                raise ImportError("A STEP/IGES hull needs either 'cadquery' (uv sync --extra cad) or an Ansys installation with a "
                                  "geometry licence (PyAnsys Geometry) to show its faces. Alternatively export the hull as STL as well.") from exc
            try:
                m = _load_step_pyansys(path, cfg_hull)
                m.notes = notes + m.notes
                return m
            except ImportError as exc2:
                raise ImportError("A STEP/IGES hull needs either 'cadquery' (uv sync --extra cad) or PyAnsys Geometry with an "
                                  f"Ansys geometry licence to show its faces ({exc2}). Alternatively export the hull as STL as well.") from exc2
    raise ValueError(f"Unsupported hull file type {ext!r}; use STL/OBJ/PLY or STEP/IGES")


def _load_mesh(path: Path, cfg_hull: dict) -> HullModel:
    import trimesh

    from hullres import tank

    mesh = hydro.load_hull_mesh(path, units_scale=float(cfg_hull.get("units_scale", 1.0)) * tank.length_factor({"hull": cfg_hull}),
                                length_axis=cfg_hull.get("length_axis", "+x"), up_axis=cfg_hull.get("up_axis", "+z"))
    face = HullFace(0, "hull", np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64),
                    area=float(mesh.area), centroid=np.asarray(mesh.centroid, dtype=float))
    notes = [f"surface mesh: {len(mesh.faces)} triangles, watertight={mesh.is_watertight}"]
    return HullModel(path, "mesh", mesh, [face], notes)


def _extract_brep_faces(shape, tol: float, ang: float, T: np.ndarray, scale: float):
    bbox = shape.BoundingBox()
    diag = max(bbox.xlen, bbox.ylen, bbox.zlen) or 1.0
    shape.tessellate(tol * diag, ang)
    faces: List[HullFace] = []
    all_v, all_t, off = [], [], 0
    for i, f in enumerate(shape.Faces()):
        verts, tris = f.tessellate(tol * diag, ang)
        if not tris:
            continue
        v = np.array([[p.x, p.y, p.z] for p in verts], dtype=float)
        v = (T @ np.c_[v, np.ones(len(v))].T).T[:, :3]
        t = np.asarray(tris, dtype=np.int64)
        c = f.Center()
        cen = (T @ np.array([c.x, c.y, c.z, 1.0]))[:3]
        faces.append(HullFace(len(faces), f"face_{i+1}", v, t, area=float(f.Area()) * scale**2, centroid=cen))
        all_v.append(v)
        all_t.append(t + off)
        off += len(v)
    return faces, all_v, all_t, diag


def _extract_ocp_brep_faces(shape, tol: float, ang: float, T: np.ndarray, scale: float):
    """Tessellate a raw OCP STEP shape without importing cadquery/Vtk."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    diag = max(xmax - xmin, ymax - ymin, zmax - zmin) or 1.0
    BRepMesh_IncrementalMesh(shape, tol * diag, False, ang, True)

    faces: List[HullFace] = []
    all_v, all_t, off = [], [], 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n_v = tri.NbNodes()
            n_t = tri.NbTriangles()
            verts = np.empty((n_v, 3), dtype=float)
            for i in range(1, n_v + 1):
                p = tri.Node(i).Transformed(trsf)
                verts[i - 1] = (p.X(), p.Y(), p.Z())
            rev = face.Orientation() == TopAbs_REVERSED
            tris = np.empty((n_t, 3), dtype=np.int64)
            for i in range(1, n_t + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                tris[i - 1] = (n1 - 1, n3 - 1, n2 - 1) if rev else (n1 - 1, n2 - 1, n3 - 1)
            if len(tris):
                v = (T @ np.c_[verts, np.ones(len(verts))].T).T[:, :3]
                props = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face, props)
                center = props.CentreOfMass()
                cen = (T @ np.array([center.X(), center.Y(), center.Z(), 1.0]))[:3]
                faces.append(HullFace(
                    len(faces), f"face_{len(faces) + 1}", v, tris,
                    area=float(props.Mass()) * scale**2, centroid=cen,
                ))
                all_v.append(v)
                all_t.append(tris + off)
                off += len(v)
        exp.Next()
    return faces, all_v, all_t, diag


def _build_trimesh(all_v, all_t):
    import trimesh

    mesh = trimesh.Trimesh(np.vstack(all_v), np.vstack(all_t), process=True)
    mesh.merge_vertices(digits_vertex=7)
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def _load_step_cadquery(path: Path, cfg_hull: dict, tol: float, ang: float = 0.05) -> HullModel:
    try:
        import cadquery as cq
    except ImportError:
        if path.suffix.lower() in (".step", ".stp"):
            return _load_step_ocp(path, cfg_hull, tol, ang)
        raise
    import trimesh

    is_iges = path.suffix.lower() in (".igs", ".iges")
    if is_iges:
        from OCP.IGESControl import IGESControl_Reader
        from OCP.IFSelect import IFSelect_RetDone
        reader=IGESControl_Reader()
        if reader.ReadFile(str(path))!=IFSelect_RetDone or reader.TransferRoots()<1:
            raise ValueError(f"Could not import IGES surfaces from {path.name}")
        wp=cq.Workplane().newObject([cq.Shape.cast(reader.OneShape())])
    else:
        wp = cq.importers.importStep(str(path))
    solids = wp.solids().vals()
    shells = wp.shells().vals() if not solids else []
    objs = solids or shells or wp.vals()
    if not objs:
        raise ValueError(f"No shapes found in {path}")
    shape = objs[0] if len(objs) == 1 else cq.Compound.makeCompound(objs)
    # OpenCascade reads STEP in millimetres whatever the file declares -> metres
    from hullres import tank
    from hullres.cad_tessellate import _sewn
    from hullres.hullcheck import is_sound, rebuild_symmetric, repair

    scale = 1e-3 * float(cfg_hull.get("cad_units_scale", 1.0)) * tank.length_factor({"hull": cfg_hull})   # the model: 1/lambda
    T = _frame_transform(cfg_hull, scale)
    faces, all_v, all_t, diag = _extract_brep_faces(shape, tol, ang, T, scale)
    if not faces:
        raise ValueError(f"No faces found in {path}")
    mesh = _build_trimesh(all_v, all_t)
    healed: List[str] = []
    sym_kind = hydro.classify_symmetry(mesh)["kind"]
    needs_heal = (not mesh.is_watertight) or (sym_kind == "full" and not is_sound(mesh))
    if needs_heal:
        for gap in (1e-5, 1e-4, 1e-3):
            sewn = _sewn(shape, gap * diag)
            if sewn is None:
                continue
            f2, av2, at2, _ = _extract_brep_faces(sewn, tol, ang, T, scale)
            if not f2:
                continue
            m2 = _build_trimesh(av2, at2)
            if is_sound(m2) or (m2.is_watertight and not mesh.is_watertight):
                faces, mesh = f2, m2
                healed = [f"faces sewn across gaps up to {gap * diag:.3g} mm"]
                break
        if sym_kind == "full" and not is_sound(mesh):
            m3, notes = repair(mesh)
            if is_sound(m3):
                mesh, healed = m3, notes
            else:
                sym, why = rebuild_symmetric(mesh)
                if sym is not None:
                    mesh, healed = sym, why
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    notes = [f"{'IGES' if is_iges else 'STEP'} via cadquery/OpenCascade: {len(faces)} B-rep faces, {len(mesh.faces)} triangles, "
             f"watertight={mesh.is_watertight}, volume {mesh.volume:.5g} m^3"
             + (f" ({len(objs)} bodies)" if len(objs) > 1 else "")
             + (f"; healed: {'; '.join(healed)}" if healed else "")]
    return HullModel(path, "iges-cadquery" if is_iges else "step-cadquery", mesh, faces, notes)


def _load_step_ocp(path: Path, cfg_hull: dict, tol: float, ang: float = 0.05) -> HullModel:
    """Load STEP through direct OCP when cadquery cannot import (for example, blocked VTK)."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    import trimesh

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() < 1:
        raise ValueError(f"Could not import STEP surfaces from {path.name}")
    shape = reader.OneShape()

    from hullres import tank

    scale = 1e-3 * float(cfg_hull.get("cad_units_scale", 1.0)) * tank.length_factor({"hull": cfg_hull})
    T = _frame_transform(cfg_hull, scale)
    faces, all_v, all_t, _ = _extract_ocp_brep_faces(shape, tol, ang, T, scale)
    if not faces:
        raise ValueError(f"No faces found in {path}")
    mesh = _build_trimesh(all_v, all_t)
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    notes = [
        f"STEP via direct OCP/OpenCascade: {len(faces)} B-rep faces, "
        f"{len(mesh.faces)} triangles, watertight={mesh.is_watertight}, volume {mesh.volume:.5g} m^3"
    ]
    return HullModel(path, "step-ocp", mesh, faces, notes)


def _load_step_pyansys(path: Path, cfg_hull: dict) -> HullModel:
    import trimesh
    from hullres import geometry_pygeometry as geo

    geo._import_geometry()  # raises ImportError without ansys-geometry-core
    modeler, _ = geo.launch({"geometry": {}})
    try:
        design = geo.open_cad(modeler, path)
        bodies = design.get_all_bodies()
        from hullres import tank

        scale = float(cfg_hull.get("cad_units_scale", 1.0)) * tank.length_factor({"hull": cfg_hull})   # the model: 1/lambda
        T = _frame_transform(cfg_hull, scale)
        faces: List[HullFace] = []
        all_v, all_t, off = [], [], 0
        for body in bodies:
            blocks = body.tessellate(merge=False)
            for k in range(blocks.n_blocks):
                pd = blocks[k].triangulate()
                v = np.asarray(pd.points, dtype=float)
                v = (T @ np.c_[v, np.ones(len(v))].T).T[:, :3]
                t = np.asarray(pd.faces).reshape(-1, 4)[:, 1:]
                faces.append(HullFace(len(faces), f"{body.name}_face_{k+1}", v, t, area=float(pd.area) * scale**2, centroid=v.mean(axis=0)))
                all_v.append(v)
                all_t.append(t + off)
                off += len(v)
        mesh = trimesh.Trimesh(np.vstack(all_v), np.vstack(all_t), process=True)
        mesh.merge_vertices()
        trimesh.repair.fix_normals(mesh)
        if not mesh.is_watertight:
            trimesh.repair.fill_holes(mesh)
    finally:
        geo._close(modeler)
    return HullModel(path, "step-pyansys", mesh, faces, [f"STEP via PyAnsys Geometry: {len(faces)} faces"])
