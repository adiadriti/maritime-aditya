"""
cad_tessellate.py — turn a STEP/IGES hull solid into a closed STL for the
hydrostatics stage without an Ansys licence (OpenCascade through cadquery).

The STL is written in metres in the CAD's own frame; the hydrostatics stage
then applies ``hull.length_axis`` / ``hull.up_axis`` exactly as for any other
surface mesh, so the geometry stage (which rotates the CAD solid with the same
settings) and the hydrostatics stay consistent.
"""

from __future__ import annotations

from pathlib import Path


class UnsupportedCadFormat(ImportError):
    """The licence-free path handles STEP only; other CAD formats need the Geometry Service."""


def _sewn(shape, tol_mm: float):
    """The shape's faces sewn into shells with ``tol_mm`` and fixed (OpenCascade's sewing and ShapeFix): faces that
    meet across small gaps then share their edges, so their tessellations share the nodes along them.  None when
    the sewing is not available or fails."""
    try:
        import cadquery as cq
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
        from OCP.ShapeFix import ShapeFix_Shape
    except Exception:
        return None
    try:
        sew = BRepBuilderAPI_Sewing(tol_mm)
        sew.Add(shape.wrapped)
        sew.Perform()
        fix = ShapeFix_Shape(sew.SewedShape())
        fix.Perform()
        return cq.Shape.cast(fix.Shape())
    except Exception:
        return None


def _mesh_of(shape, tolerance, angular_tolerance, scale):
    import numpy as np
    import trimesh

    bb = shape.BoundingBox()
    diag = max(bb.xlen, bb.ylen, bb.zlen) or 1.0
    verts, tris = shape.tessellate(tolerance * diag, angular_tolerance)   # whole shape: shared edge nodes -> watertight
    if not tris:
        return None
    v = np.array([[p.x, p.y, p.z] for p in verts], dtype=float) * scale
    mesh = trimesh.Trimesh(v, np.asarray(tris, dtype=np.int64), process=True)
    mesh.merge_vertices(digits_vertex=7)
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def _fuse_or_sew_solids(objs, diag: float):
    """Unite touching multi-solid CAD bodies (removing coplanar internal walls) while preserving disjoint multihull bodies."""
    import cadquery as cq

    if len(objs) <= 1:
        return objs[0]
    try:
        from OCP.BOPAlgo import BOPAlgo_BOP, BOPAlgo_Operation
        from OCP.TopTools import TopTools_ListOfShape

        bop = BOPAlgo_BOP()
        args = TopTools_ListOfShape()
        tools = TopTools_ListOfShape()
        args.Append(objs[0].wrapped)
        for o in objs[1:]:
            tools.Append(o.wrapped)
        bop.SetArguments(args)
        bop.SetTools(tools)
        bop.SetOperation(BOPAlgo_Operation.BOPAlgo_FUSE)
        bop.SetFuzzyValue(max(1e-5 * diag, 1e-4))
        bop.Perform()
        if not bop.HasErrors():
            return cq.Shape.cast(bop.Shape())
    except Exception:
        pass
    try:
        acc = objs[0]
        for o in objs[1:]:
            acc = acc.fuse(o, glue=True)
        return acc
    except Exception:
        return cq.Compound.makeCompound(objs)


def _load_occt_shapes(cad_file: Path):
    import cadquery as cq

    ext = cad_file.suffix.lower()
    if ext in (".step", ".stp"):
        return cq.importers.importStep(str(cad_file)).vals()
    if ext in (".iges", ".igs"):
        from OCP.IGESControl import IGESControl_Reader

        rdr = IGESControl_Reader()
        status = rdr.ReadFile(str(cad_file))
        if int(status) != 1:
            raise ValueError(f"IGES reader could not parse {cad_file}")
        rdr.TransferRoots()
        return [cq.Shape.cast(rdr.OneShape())]
    if ext == ".brep":
        return [cq.Shape.importBrep(str(cad_file))]
    raise UnsupportedCadFormat(f"{cad_file.suffix} files are read by the Geometry Service, not by cadquery")


def _occt_unit_to_metres() -> float:
    """Inspect OpenCascade global unit setting ('MM' -> 1e-3, 'M' -> 1.0, 'CM' -> 1e-2, 'IN' -> 0.0254)."""
    try:
        from OCP.Interface import Interface_Static

        u = str(Interface_Static.CVal_s("xstep.cascade.unit") or "MM").strip().upper()
        if u in ("M", "METRE", "METER"):
            return 1.0
        if u == "CM":
            return 1.0e-2
        if u in ("IN", "INCH"):
            return 0.0254
        if u in ("FT", "FOOT"):
            return 0.3048
    except Exception:
        pass
    return 1.0e-3


def tessellate_with_cadquery(cad_file: str | Path, stl_out: str | Path, cad_units_scale: float = 1.0,
                             tolerance: float = 5e-5, angular_tolerance: float = 0.03) -> Path:
    """Returns the STL path; raises ImportError when cadquery is not installed and
    UnsupportedCadFormat (an ImportError) for unsupported CAD formats."""
    cad_file, stl_out = Path(cad_file), Path(stl_out)
    if cad_file.suffix.lower() not in (".step", ".stp", ".iges", ".igs", ".brep"):
        raise UnsupportedCadFormat(f"{cad_file.suffix} files are read by the Geometry Service, not by cadquery")
    import cadquery as cq  # noqa: F401
    import trimesh

    from .hullcheck import is_sound, rebuild_symmetric, repair

    objs = _load_occt_shapes(cad_file)
    if not objs:
        raise ValueError(f"no CAD shapes found in {cad_file}")
    bb0 = objs[0].BoundingBox()
    diag0 = max(bb0.xlen, bb0.ylen, bb0.zlen) or 1.0
    shape = _fuse_or_sew_solids(objs, diag0)
    bb = shape.BoundingBox()
    diag = max(bb.xlen, bb.ylen, bb.zlen) or 1.0
    occt_to_m = _occt_unit_to_metres()
    # Guard against mutated OCCT unit vs raw coordinate span
    if occt_to_m == 1.0 and diag > 500.0:
        occt_to_m = 1.0e-3
    elif occt_to_m == 1.0e-3 and diag < 0.045:
        occt_to_m = 1.0
    scale = occt_to_m * float(cad_units_scale)
    mesh = _mesh_of(shape, tolerance, angular_tolerance, scale)
    if mesh is None:
        raise ValueError(f"no faces tessellated from {cad_file}")
    healed = []
    if not is_sound(mesh):                         # surface healing first: pinches, near points, small holes
        m3, notes = repair(mesh)
        if is_sound(m3):
            mesh, healed = m3, notes
    if not is_sound(mesh):                         # the two sides touch (a pinch): a symmetric hull from its starboard half
        sym, why = rebuild_symmetric(mesh)
        if sym is not None:
            mesh, healed = sym, why
    if not is_sound(mesh):                         # CAD healing: the faces sewn across small gaps, then tessellated again
        for gap in (1e-5, 1e-4, 1e-3):
            sewn = _sewn(shape, gap * diag)
            m2 = _mesh_of(sewn, tolerance, angular_tolerance, scale) if sewn is not None else None
            if m2 is not None and not is_sound(m2):
                m2 = repair(m2)[0]
            if m2 is not None and is_sound(m2):
                mesh = m2
                healed = [f"faces sewn across gaps up to {gap * diag:.3g} mm"]
                break
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    if healed:
        print(f"[hydro] {cad_file.name} healed: {'; '.join(healed)}")
    stl_out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(stl_out))
    print(f"[hydro] tessellated {cad_file.name} with cadquery/OpenCascade: {len(mesh.faces)} triangles, watertight={mesh.is_watertight}, "
          f"volume {mesh.volume:.6g} m^3 -> {stl_out}")
    return stl_out
