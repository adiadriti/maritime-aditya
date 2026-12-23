"""
flowfield.py — the flow around the hull, read back from the saved Fluent case and data without Fluent.

Fluent writes the final state of a solve as ``<project>_final.cas.h5`` / ``.dat.h5`` (HDF5).  VTK's
Fluent reader (``vtkFLUENTCFFReader``) reads both: the mesh and the cell values of velocity, pressure,
turbulence and the water fraction.  From them this module samples what a resistance report needs to
show the flow, not only its result on the hull:

    sections      transverse planes (x = const) from the bow to behind the stern: axial velocity,
                  in-plane (secondary-flow) velocity, axial vorticity, turbulent kinetic energy,
                  the water fraction (its 0.5 line is the free surface)
    centre plane  the plane y = 0: axial and vertical velocity, the dynamic pressure, the water fraction
    depth planes  horizontal planes at 25, 50, 75 and 95 % of the draught
    propeller     the propeller plane on a fine grid and on the disk (axial, radial, tangential velocity)
    boundary      velocity profiles along the hull normal at four stations (mid-draught, on the side)
    streamlines   3-D streamlines from a rake ahead of the bow and from the bilge

No licence is used: the case and data are read as files.  Checked on a 1.5 million-cell run against
the surfaces Fluent exported itself from the same state (v/V on a horizontal plane within 0.008 rms,
the water fraction on Fluent's free surface 0.50, the nominal wake 0.0444 against 0.0442).

The reading is separate from the extraction: ``extract`` works on any object with ``sample(points)``
and ``streamlines(seeds, ...)``, so it is tested on an analytic flow.  The reading itself is heavy
(about 7 s and 1-2 GB for 1.5 million cells) and runs in its own process (``extract_subprocess``).

    python -m hullres.flowfield runs/my_run        # writes runs/my_run/post/flowfield.npz

Frame: the CFD frame of the pipeline (bow at -x, flow towards +x, still water z = 0, midship x = 0,
y >= 0 in a half domain).  Velocities are divided by the ship speed V, lengths stay in metres.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SECTIONS_FROM_BOW = (0.1, 0.25, 0.5, 0.75, 0.9)        # x / L from the bow along the hull
SECTIONS_BEHIND = (0.05, 0.15, 0.3)                      # x / L behind the stern
DEPTHS = (0.25, 0.5, 0.75, 0.95)                         # depth planes, fractions of the draught below still water
BL_STATIONS = (0.25, 0.5, 0.75, 0.9)                     # boundary-layer stations, x / L from the bow
FIELDS = ("SV_U", "SV_V", "SV_W", "SV_P", "SV_K", "SV_WALL_DIST")


class FieldUnavailable(RuntimeError):
    """The saved case and data cannot be read (no file, no VTK reader, unreadable file)."""


# --------------------------------------------------------------------------------------
# the saved state
# --------------------------------------------------------------------------------------
def _pair(path: Path) -> Optional[Path]:
    """The case file of a case/data pair named by either of its files, when both are there."""
    name = path.name
    stem = name[: -len(".cas.h5")] if name.endswith(".cas.h5") else (name[: -len(".dat.h5")] if name.endswith(".dat.h5") else None)
    if stem is None:
        return None
    cas, dat = path.with_name(stem + ".cas.h5"), path.with_name(stem + ".dat.h5")
    return cas if cas.is_file() and dat.is_file() and dat.stat().st_size > 0 else None


def find_case_data(work: str | Path) -> Optional[Path]:
    """The case file of the last saved solve of a run folder: the one the pipeline state names
    (``case_data_final``; a post-only folder may point to another folder's solve), else the newest
    ``solver/*_final.cas.h5`` whose ``.dat.h5`` is next to it.  None when there is none."""
    work = Path(work)
    try:
        st = json.loads((work / "pipeline_state.json").read_text(encoding="utf-8"))
        named = st.get("case_data_final")
        if named:
            p = Path(named)
            if not p.is_absolute():
                p = work / p
            hit = _pair(p)
            if hit is not None:
                return hit
    except Exception:
        pass
    sd = work / "solver"
    if not sd.is_dir():
        return None
    cases = []
    for cas in sd.glob("*_final.cas.h5"):
        dat = cas.with_name(cas.name[: -len(".cas.h5")] + ".dat.h5")
        if dat.is_file() and dat.stat().st_size > 0:
            cases.append((dat.stat().st_mtime, cas))
    return max(cases)[1] if cases else None


class VtkField:
    """The saved Fluent state as one VTK grid with point values (merged across the cell zones, so the
    field is continuous through the still-water plane)."""

    def __init__(self, case_file: str | Path, g: float = 9.81):
        try:
            import vtk
            from vtk.util import numpy_support as ns
        except Exception as exc:  # pragma: no cover - vtk is in the gui extra
            raise FieldUnavailable(f"VTK is not installed ({exc})") from exc
        if not hasattr(vtk, "vtkFLUENTCFFReader"):
            raise FieldUnavailable("this VTK has no reader for Fluent HDF5 files (vtkFLUENTCFFReader)")
        self._vtk, self._ns = vtk, ns
        case_file = Path(case_file)
        if not case_file.is_file():
            raise FieldUnavailable(f"no case file: {case_file}")
        t0 = time.time()
        r = vtk.vtkFLUENTCFFReader()
        r.SetFileName(str(case_file))
        r.UpdateInformation()
        names = [r.GetCellArrayName(i) for i in range(r.GetNumberOfCellArrays())]
        if not {"SV_U", "SV_V", "SV_W"} <= set(names):
            raise FieldUnavailable(f"{case_file.name}: no velocity in the data file (arrays: {names[:12]})")
        vof_names = [n for n in names if n.endswith("SV_VOF")]
        dens_names = [n for n in names if n.endswith("SV_DENSITY") and "-" in n]
        want = set(FIELDS) | set(vof_names) | set(dens_names)
        for n in names:
            r.SetCellArrayStatus(n, 1 if n in want else 0)
        r.Update()
        mb = r.GetOutput()
        blocks = [mb.GetBlock(i) for i in range(mb.GetNumberOfBlocks()) if mb.GetBlock(i) is not None and mb.GetBlock(i).GetNumberOfCells()]
        if not blocks:
            raise FieldUnavailable(f"{case_file.name}: no cells read")
        # the water phase: the one whose density is that of water (the phase numbers follow the set-up, not a rule)
        self.water_vof = None
        if dens_names and vof_names:
            dens = {}
            for n in dens_names:
                a = blocks[0].GetCellData().GetArray(n)
                if a is not None:
                    dens[n.split("-")[0]] = float(np.nanmax(ns.vtk_to_numpy(a)))
            if dens:
                water = max(dens, key=dens.get)
                self.water_vof = f"{water}-SV_VOF" if f"{water}-SV_VOF" in vof_names else None
        rho_w = 998.2
        if self.water_vof:
            a = blocks[0].GetCellData().GetArray(self.water_vof.replace("SV_VOF", "SV_DENSITY"))
            if a is not None:
                rho_w = float(np.nanmax(ns.vtk_to_numpy(a)))
        self.rho_water = rho_w
        app = vtk.vtkAppendFilter()
        for b in blocks:
            app.AddInputData(b)
        cl = vtk.vtkStaticCleanUnstructuredGrid()            # every zone carries the whole node list: merge it
        cl.SetInputConnection(app.GetOutputPort())
        cl.SetTolerance(0.0)
        cl.Update()
        cells = cl.GetOutput()
        cd = cells.GetCellData()
        # the pressure of the flow: Fluent's static pressure less the still-water head, taken off in every cell at its own
        # centre (taking it off after the interpolation to points leaves an error of rho g times the height of a cell).
        # The centre is the mean of the cell's nodes: vtkCellCenters puts a third of the polyhedra metres away.
        zc = self._node_mean_z(cells)
        p = ns.vtk_to_numpy(cd.GetArray("SV_P")).astype(np.float64) if cd.GetArray("SV_P") is not None else np.zeros(len(zc))
        f = np.clip(ns.vtk_to_numpy(cd.GetArray(self.water_vof)).astype(np.float64), 0.0, 1.0) if self.water_vof else np.ones(len(zc))
        pd_arr = ns.numpy_to_vtk(p - rho_w * float(g) * np.clip(-zc, 0.0, None) * f, deep=True)
        pd_arr.SetName("PDYN")
        cd.AddArray(pd_arr)
        # cell values kept as they are for the boundary-layer profiles (value and wall distance at the cell centre)
        self._cell = {k: ns.vtk_to_numpy(cd.GetArray(n)).astype(np.float64)
                      for k, n in (("u", "SV_U"), ("v", "SV_V"), ("w", "SV_W"), ("wall_dist", "SV_WALL_DIST")) if cd.GetArray(n) is not None}
        c2p = vtk.vtkCellDataToPointData()
        c2p.SetInputData(cells)
        c2p.Update()
        self.grid = c2p.GetOutput()
        pd = self.grid.GetPointData()
        vel = np.column_stack([ns.vtk_to_numpy(pd.GetArray(n)) for n in ("SV_U", "SV_V", "SV_W")]).astype(np.float64)
        va = ns.numpy_to_vtk(vel, deep=True)
        va.SetName("velocity")
        pd.AddArray(va)
        pd.SetActiveVectors("velocity")
        self.n_cells = int(self.grid.GetNumberOfCells())
        self.bounds = tuple(float(v) for v in self.grid.GetBounds())
        self.case_file = case_file
        self.read_s = time.time() - t0
        self._locator = None

    def _node_mean_z(self, grid) -> np.ndarray:
        """Height of every cell's centre as the mean of its nodes (each node once)."""
        ns = self._ns
        ca = grid.GetCells()
        off = ns.vtk_to_numpy(ca.GetOffsetsArray()).astype(np.int64)
        con = ns.vtk_to_numpy(ca.GetConnectivityArray()).astype(np.int64)
        z = ns.vtk_to_numpy(grid.GetPoints().GetData())[:, 2].astype(np.float64)
        n = np.diff(off)
        out = np.zeros(len(n))
        has = n > 0
        out[has] = np.add.reduceat(z[con], off[:-1][has]) / n[has]
        return out

    def _probe(self, points: np.ndarray):
        vtk, ns = self._vtk, self._ns
        pts = vtk.vtkPoints()
        pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True))
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        pr = vtk.vtkProbeFilter()
        pr.SetInputData(poly)
        pr.SetSourceData(self.grid)
        if self._locator is None:
            self._locator = vtk.vtkStaticCellLocator()
        pr.SetCellLocatorPrototype(self._locator)
        pr.SetValidPointMaskArrayName("valid")
        pr.Update()
        return pr.GetOutput().GetPointData()

    def sample(self, points: np.ndarray) -> Dict[str, np.ndarray]:
        """Velocity (m/s), pressure (Pa), k (m2/s2) and the water fraction at the points; NaN where a point
        lies outside the fluid (inside the hull, outside the domain)."""
        ns = self._ns
        P = np.asarray(points, dtype=float).reshape(-1, 3)
        out: Dict[str, np.ndarray] = {}
        if not len(P):
            return {k: np.zeros(0) for k in ("u", "v", "w", "p", "k", "vof")}
        o = self._probe(P)
        ok = ns.vtk_to_numpy(o.GetArray("valid")).astype(bool)

        def arr(name):
            a = o.GetArray(name) if name else None
            v = ns.vtk_to_numpy(a).astype(float) if a is not None else np.full(len(P), np.nan)
            return np.where(ok, v, np.nan)

        out["u"], out["v"], out["w"] = arr("SV_U"), arr("SV_V"), arr("SV_W")
        out["p"], out["k"], out["pdyn"] = arr("SV_P"), arr("SV_K"), arr("PDYN")
        out["wall_dist"] = arr("SV_WALL_DIST")
        out["vof"] = arr(self.water_vof) if self.water_vof else np.where(ok, 1.0, np.nan)
        bad = ~(np.isfinite(out["u"]) & np.isfinite(out["v"]) & np.isfinite(out["w"]))
        for k in out:                                      # a point the interpolation could not resolve counts as outside
            out[k] = np.where(bad, np.nan, out[k])
        return out

    def cell_values(self, points: np.ndarray) -> Dict[str, np.ndarray]:
        """The values of the cells that contain the points, as Fluent stored them (no interpolation): velocity and
        the distance of the cell centre from the nearest wall.  ``cell`` is -1 outside the fluid."""
        P = np.asarray(points, dtype=float).reshape(-1, 3)
        if getattr(self, "_find", None) is None:
            self._find = self._vtk.vtkStaticCellLocator()
            self._find.SetDataSet(self.grid)
            self._find.BuildLocator()
        ids = np.array([self._find.FindCell([float(a), float(b), float(c)]) for a, b, c in P], dtype=np.int64)
        out = {"cell": ids}
        for k, v in self._cell.items():
            out[k] = np.where(ids >= 0, v[np.clip(ids, 0, None)], np.nan)
        return out

    def streamlines(self, seeds: np.ndarray, max_length: float, step: float) -> List[np.ndarray]:
        """3-D streamlines (forward) from the seeds: one (n, 3) array of points per seed that produced a line."""
        vtk, ns = self._vtk, self._ns
        S = np.asarray(seeds, dtype=float).reshape(-1, 3)
        pts = vtk.vtkPoints()
        pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(S), deep=True))
        src = vtk.vtkPolyData()
        src.SetPoints(pts)
        st = vtk.vtkStreamTracer()
        st.SetInputData(self.grid)
        st.SetSourceData(src)
        st.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "velocity")
        st.SetIntegrationDirectionToForward()
        st.SetIntegratorTypeToRungeKutta45()
        st.SetMaximumPropagation(float(max_length))
        st.SetInitialIntegrationStep(float(step))
        st.SetIntegrationStepUnit(vtk.vtkStreamTracer.LENGTH_UNIT)
        st.SetMinimumIntegrationStep(float(step) * 0.05)
        st.SetMaximumIntegrationStep(float(step) * 4.0)
        st.SetMaximumNumberOfSteps(20000)
        st.Update()
        out = st.GetOutput()
        P = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(float) if out.GetNumberOfPoints() else np.zeros((0, 3))
        lines = []
        cells = out.GetLines()
        cells.InitTraversal()
        ids = vtk.vtkIdList()
        while cells.GetNextCell(ids):
            idx = [ids.GetId(i) for i in range(ids.GetNumberOfIds())]
            if len(idx) > 1:
                lines.append(P[idx])
        return lines


# --------------------------------------------------------------------------------------
# what is sampled where (pure: geometry in, layouts out)
# --------------------------------------------------------------------------------------
def geometry(d: dict) -> Dict[str, Any]:
    """The few numbers of the hull the layouts need, from ``cfd_views.load`` (or a dict with the same keys)."""
    L, T = float(d["L"]), float(d["T"])
    g = {"L": L, "T": T, "B": float(d.get("B") or 0.1 * L), "x_bow": float(d["x_bow"]), "x_stern": float(d["x_stern"]),
         "half": bool(d.get("half", True)), "V": float(d["V"]), "rho": float(d.get("rho", 998.2)), "g": float(d.get("g", 9.81))}
    hv = d.get("hull_vertices")
    if hv is not None and len(hv):
        g["keel_z"] = float(np.min(np.asarray(hv)[:, 2]))
    else:
        g["keel_z"] = -T
    disk = None
    try:
        from .cfd_views import _disk

        disk = _disk(d)
    except Exception:
        disk = None
    g["disk"] = disk
    ms = (d.get("params") or {}).get("mesh_sizes") or {}
    g["cell"] = float(ms.get("boi_size") or ms.get("face_size_ship") or 0.005 * L)
    return g


def stations(g: dict) -> List[Tuple[float, str]]:
    """(x, label) of the transverse sections: along the hull from the bow, then behind the stern."""
    L, xb, xs = g["L"], g["x_bow"], g["x_stern"]
    out = [(xb + f * L, f"{f:g} L from the bow") for f in SECTIONS_FROM_BOW]
    out.append((xs - 0.02 * L, "at the stern"))
    out += [(xs + f * L, f"{f:g} L behind the stern") for f in SECTIONS_BEHIND]
    return out


def _axis(lo: float, hi: float, n: int) -> np.ndarray:
    return np.linspace(lo, hi, max(int(n), 2))


def layouts(g: dict, scale: float = 1.0) -> Dict[str, Any]:
    """Regular sampling grids for every view (``scale`` < 1 for a quick look, > 1 for a finer one)."""
    L, T, B = g["L"], g["T"], g["B"]
    keel = g["keel_z"]
    z_lo, z_hi = keel - 0.3 * T, 0.35 * T
    y_hi = max(0.7 * B, 1.2 * T)
    ny_half = int(round(96 * scale))
    ny_sec = ny_half if g["half"] else max(int(round(161 * scale)) | 1, 65)
    nz = int(np.clip(round(ny_half * (z_hi - z_lo) / y_hi), 40, 160))
    out: Dict[str, Any] = {
        "sections": {
            "x": [x for x, _ in stations(g)],
            "labels": [lab for _, lab in stations(g)],
            "y": _axis(0.0 if g["half"] else -y_hi, y_hi, ny_sec),
            "z": _axis(z_lo, z_hi, nz),
        }
    }
    nx = int(round(420 * scale))
    x_lo, x_hi = g["x_bow"] - 0.15 * L, g["x_stern"] + 0.6 * L
    out["centre"] = {
        "x": _axis(x_lo, x_hi, nx),
        "z": _axis(z_lo, z_hi, int(np.clip(round(nx * (z_hi - z_lo) / (x_hi - x_lo) * 2.5), 40, 140))),
        "y": 1e-4 * L if g["half"] else 0.0,
    }
    x_lo2, x_hi2 = g["x_bow"] - 0.3 * L, g["x_stern"] + 0.8 * L
    y_dep_hi = min(0.3 * L, max(2.0 * B, 0.15 * L))
    ny_dep = int(round(110 * scale)) if g["half"] else max(int(round(181 * scale)) | 1, 65)
    out["depths"] = {
        "z": [-f * (-keel if keel < 0 else T) for f in DEPTHS],
        "fractions": list(DEPTHS),
        "x": _axis(x_lo2, x_hi2, int(round(360 * scale))),
        "y": _axis(0.0 if g["half"] else -y_dep_hi, y_dep_hi, ny_dep),
    }
    dk = g.get("disk")
    if dk:
        D, R = float(dk["D"]), 0.5 * float(dk["D"])
        n = int(round(140 * scale))
        yw = abs(float(dk.get("y") or 0.0)) + 1.8 * D          # an off-centre (twin) disk stays in the window
        out["propeller"] = {"x": float(dk["x"]), "y": _axis(0.0 if g["half"] else -yw, yw, n // 2 if g["half"] else n),
                            "z": _axis(float(dk["z"]) - 1.4 * D, float(dk["z"]) + 1.4 * D, n),
                            "r": np.linspace(max(0.5 * float(dk.get("hub") or 0.4 * R), 0.05 * R), R, 13),
                            "theta": np.linspace(0.0, 2 * np.pi, 72, endpoint=False), "yc": float(dk["y"]), "zc": float(dk["z"]), "R": R}
    # 3-D sub-volume around hull, bilge, stern & slipstream for Q-criterion, lambda_2 & suction-pocket iso-surfaces
    y_vbox = max(0.80 * B, 1.35 * T)
    if dk:
        y_vbox = max(y_vbox, abs(float(dk.get("y") or 0.0)) + 1.5 * float(dk.get("D") or 0.0))
    nx_v = int(np.clip(round(108 * scale), 32, 160))
    ny_v = int(np.clip(round(34 * scale), 16, 56)) if g["half"] else max(int(np.clip(round(65 * scale), 31, 105)) | 1, 31)
    nz_v = int(np.clip(round(44 * scale), 18, 72))
    out["vortex_volume"] = {
        "x": _axis(g["x_bow"] - 0.06 * L, g["x_stern"] + 0.50 * L, nx_v),
        "y": _axis(0.0 if g["half"] else -y_vbox, y_vbox, ny_v),
        "z": _axis(keel - 0.25 * T, 0.08 * T, nz_v),
    }
    return out


def _plane_points(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> np.ndarray:
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def _hull_faces(d: dict):
    c, A = d.get("hull_face_centroid"), d.get("hull_face_area_vec")
    if c is None or A is None:
        return None
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    n = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-30)
    vof = d.get("hull_face_vof")
    wet = (np.nan_to_num(np.asarray(vof, dtype=float), nan=0.0) >= 0.5) if vof is not None and len(vof) == len(c) else (c[:, 2] <= 0.0)
    return c, n, wet


def _outward(c: np.ndarray, n: np.ndarray, half: bool) -> np.ndarray:
    """Face normals turned to point out of the hull, into the water (the sign of Fluent's area vectors
    depends on the zone; on the starboard side the outward normal points to +y)."""
    side = np.abs(n[:, 1]) > 0.5
    if half and side.any():
        s = np.sign(np.median(n[side, 1] * np.sign(c[side, 1] + 1e-30)))
    elif side.any():
        s = np.sign(np.median(n[side, 1] * np.sign(c[side, 1])))
    else:
        s = 1.0
    return n * (s if s != 0 else 1.0)


def boundary_layer_lines(d: dict, g: dict) -> List[Dict[str, Any]]:
    """Lines along the hull normal at mid-draught on the side, at BL_STATIONS (x / L from the bow)."""
    hf = _hull_faces(d)
    if hf is None:
        return []
    c, n, wet = hf
    n = _outward(c, n, g["half"])
    L, T = g["L"], g["T"]
    nu = 1.0e-6
    try:
        mu = float((d.get("params", {}).get("fluids") or {}).get("water", {}).get("mu"))
        nu = mu / g["rho"]
    except Exception:
        pass
    h1 = float(((d.get("params") or {}).get("mesh_sizes") or {}).get("hull_prism_first_height") or 2e-4 * L)
    out = []
    for f in BL_STATIONS:
        x = g["x_bow"] + f * L
        side = wet & (np.abs(n[:, 1]) > 0.6) & (c[:, 1] >= -1e-9 if g["half"] else c[:, 1] > 0)
        sel = side & (np.abs(c[:, 0] - x) < 0.02 * L)
        if not sel.any():                                   # a coarse surface export: the nearest face a little further off
            sel = side & (np.abs(c[:, 0] - x) < 0.06 * L)
        if not sel.any():
            continue
        target = np.array([x, 0.0, -0.5 * T])
        i = np.flatnonzero(sel)[np.argmin(np.abs(c[sel, 0] - x) / L + np.abs(c[sel, 2] - target[2]) / T)]
        p0, nn = c[i], n[i]
        re_x = g["V"] * max(f * L, 1e-3 * L) / nu
        delta = 0.37 * max(f * L, 1e-3 * L) * re_x ** -0.2                 # turbulent flat-plate thickness, for the line length
        s = np.geomspace(0.5 * h1, max(3.0 * delta, 20 * h1), 64)
        out.append({"f": f, "x": float(p0[0]), "point": p0, "normal": nn, "s": s, "delta_flat_plate": delta, "first_cell_centre": 0.5 * h1})
    return out


def bow_and_bilge_seeds(d: dict, g: dict) -> np.ndarray:
    """Seeds of the 3-D streamlines: a rake just ahead of the bow, close to the centre plane at five depths,
    points just off the bilge at 30 and 50 % of the length, and (when a propeller disk is present) an upstream
    stern-disk ring so streamlines trace the wake inflow and swirling propeller slipstream."""
    L, T = g["L"], g["T"]
    depth = -g["keel_z"] if g["keel_z"] < 0 else T
    y_offsets = (0.004, 0.012, 0.025) if g["half"] else (-0.025, -0.012, -0.004, 0.004, 0.012, 0.025)
    seeds = [[g["x_bow"] - 0.03 * L, yo * L, -f * depth] for f in (0.15, 0.35, 0.55, 0.75, 0.92) for yo in y_offsets]
    hf = _hull_faces(d)
    if hf is not None:
        c, n, wet = hf
        n = _outward(c, n, g["half"])
        sides = [n[:, 1] > 0.35] if g["half"] else [n[:, 1] > 0.35, n[:, 1] < -0.35]
        for side_mask in sides:
            bilge = wet & side_mask & (n[:, 2] < -0.35)
            for f in (0.3, 0.5):
                x = g["x_bow"] + f * L
                sel = bilge & (np.abs(c[:, 0] - x) < 0.03 * L)
                if sel.any():
                    for k in np.flatnonzero(sel)[:: max(1, int(sel.sum() // 3))][:3]:
                        seeds.append((c[k] + 0.004 * L * n[k]).tolist())
    dk = g.get("disk")
    if dk and float(dk.get("D") or 0.0) > 0:
        D = float(dk["D"])
        R = 0.5 * D
        xd = float(dk["x"]) - 0.10 * D
        yc, zc = float(dk.get("y") or 0.0), float(dk["z"])
        thetas = np.linspace(0.12 * np.pi, 0.88 * np.pi, 5) if g["half"] else np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        for rf in (0.42, 0.74):
            for th in thetas:
                yy = yc + rf * R * float(np.sin(th))
                zz = zc + rf * R * float(np.cos(th))
                if zz < -0.02 * T:
                    seeds.append([xd, yy, zz])
    S = np.asarray(seeds, dtype=float)
    if g["half"]:
        S[:, 1] = np.maximum(S[:, 1], 1e-4 * L)
    return S


# --------------------------------------------------------------------------------------
# extraction (works on any field with sample() and streamlines())
# --------------------------------------------------------------------------------------
def _grid_field(field, xs, ys, zs, shape_order: str) -> Dict[str, np.ndarray]:
    P = _plane_points(np.atleast_1d(xs), np.atleast_1d(ys), np.atleast_1d(zs))
    s = field.sample(P)
    nx, ny, nz = len(np.atleast_1d(xs)), len(np.atleast_1d(ys)), len(np.atleast_1d(zs))
    out = {}
    for k, v in s.items():
        a = np.asarray(v, dtype=float).reshape(nx, ny, nz)
        if shape_order == "sec":            # one x: (z, y)
            out[k] = a[0].T
        elif shape_order == "cen":          # one y: (z, x)
            out[k] = a[:, 0, :].T
        else:                               # one z: (y, x)
            out[k] = a[:, :, 0].T
    return out


def _dyn_cp(p: np.ndarray, z: np.ndarray, vof: np.ndarray, g: dict) -> np.ndarray:
    """Pressure coefficient of the flow: Fluent's static pressure less the still-water head, over 1/2 rho V^2."""
    q = 0.5 * g["rho"] * g["V"] ** 2
    head = g["rho"] * g["g"] * np.clip(-z, 0.0, None)
    return np.where(np.nan_to_num(vof, nan=0.0) >= 0.5, (p - head) / q, np.nan)


def _cp(s: Dict[str, np.ndarray], z: np.ndarray, g: dict) -> np.ndarray:
    """Pressure coefficient of the flow from a sample: the head-free pressure when the field has it (VtkField), else
    the static pressure less the head at the sample point."""
    if "pdyn" in s and np.isfinite(s["pdyn"]).any():
        q = 0.5 * g["rho"] * g["V"] ** 2
        return np.where(np.nan_to_num(s["vof"], nan=0.0) >= 0.5, s["pdyn"] / q, np.nan)
    return _dyn_cp(s["p"], z, s["vof"], g)


def smooth(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian smoothing that leaves blanked (NaN) points out of the average and blank."""
    if sigma_px <= 0.3:
        return a
    from scipy.ndimage import gaussian_filter

    ok = np.isfinite(a)
    num = gaussian_filter(np.where(ok, a, 0.0), sigma_px, mode="nearest")
    den = gaussian_filter(ok.astype(float), sigma_px, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 0.2), num / den, np.nan)


def axial_vorticity(y: np.ndarray, z: np.ndarray, v: np.ndarray, w: np.ndarray, sigma: float = 0.0) -> np.ndarray:
    """omega_x = dw/dy - dv/dz on a regular (z, y) grid (arrays shaped (nz, ny)); NaN next to blanked points.
    ``sigma`` (m) smooths v and w first: the sampled field is interpolated inside cells larger than the grid
    spacing, and differencing it directly shows the cell faces rather than the flow."""
    if sigma > 0:
        px = sigma / max(float(np.mean(np.diff(y))), 1e-30)
        v, w = smooth(v, px), smooth(w, px)
    dw_dy = np.gradient(w, y, axis=1)
    dv_dz = np.gradient(v, z, axis=0)
    return dw_dy - dv_dz


def smooth_3d(a: np.ndarray, sigmas: Tuple[float, float, float]) -> np.ndarray:
    """3-D Gaussian smoothing that ignores NaN (solid hull / air) voxels and preserves NaN mask."""
    if max(sigmas) <= 0.25:
        return a
    from scipy.ndimage import gaussian_filter

    ok = np.isfinite(a)
    num = gaussian_filter(np.where(ok, a, 0.0), sigma=sigmas, mode="nearest")
    den = gaussian_filter(ok.astype(float), sigma=sigmas, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok & (den > 0.25), num / den, np.nan)


def vortex_invariants_3d(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    u_nd: np.ndarray,
    v_nd: np.ndarray,
    w_nd: np.ndarray,
    cp: np.ndarray,
    vof: np.ndarray,
    L: float,
    *,
    wall_dist: Optional[np.ndarray] = None,
    min_wall_dist: float = 0.0,
    sigma_m: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Compute dimensionless 3-D vortex & suction invariants on an ``(nx, ny, nz)`` grid:

    * ``vol_q``       — Hunt's Q-criterion ``Q * L^2 / V^2 = 0.5 * (||Omega*||_F^2 - ||S*||_F^2)`` (>= 0 in water)
    * ``vol_neg_l2``  — Jeong & Hussain's ``-lambda_2 * L^2 / V^2`` of ``S*^2 + Omega*^2`` (>= 0 in vortex cores)
    * ``vol_neg_cp``  — Hydrodynamic suction ``-C_p = -(p - rho*g*max(-z,0)) / (0.5*rho*V^2)`` (>= 0 in suction zones)
    * ``vol_u``       — Axial velocity ``u / V``
    * ``vol_wx``      — Dimensionless axial vorticity ``omega_x * L / V``
    * ``vol_hn``      — Normalized helicity ``(u . omega) / (|u| |omega|)`` in ``[-1, +1]``
    * ``vol_cp``      — Dynamic pressure coefficient ``C_p``
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    zs = np.asarray(zs, dtype=float)
    if len(xs) < 2 or len(ys) < 2 or len(zs) < 2:
        z_arr = np.zeros(u_nd.shape, dtype=np.float32)
        return {
            "vol_q": z_arr,
            "vol_neg_l2": z_arr.copy(),
            "vol_neg_cp": z_arr.copy(),
            "vol_cp": z_arr.copy(),
            "vol_u": np.ones(u_nd.shape, dtype=np.float32),
            "vol_wx": z_arr.copy(),
            "vol_hn": z_arr.copy(),
        }
    dx = max(float(np.mean(np.diff(xs))), 1e-9)
    dy = max(float(np.mean(np.diff(ys))), 1e-9)
    dz = max(float(np.mean(np.diff(zs))), 1e-9)
    if sigma_m > 0.0:
        sigs = (min(sigma_m / dx, 2.2), min(sigma_m / dy, 2.2), min(sigma_m / dz, 2.2))
        u_s = smooth_3d(u_nd, sigs)
        v_s = smooth_3d(v_nd, sigs)
        w_s = smooth_3d(w_nd, sigs)
    else:
        u_s, v_s, w_s = u_nd, v_nd, w_nd

    ux, uy, uz = [d_ * L for d_ in np.gradient(u_s, xs, ys, zs)]
    vx, vy, vz = [d_ * L for d_ in np.gradient(v_s, xs, ys, zs)]
    wx, wy, wz = [d_ * L for d_ in np.gradient(w_s, xs, ys, zs)]

    s00, s11, s22 = ux, vy, wz
    s01 = 0.5 * (uy + vx)
    s02 = 0.5 * (uz + wx)
    s12 = 0.5 * (vz + wy)

    w01 = 0.5 * (uy - vx)
    w02 = 0.5 * (uz - wx)
    w12 = 0.5 * (vz - wy)

    om_x = wy - vz
    om_y = uz - wx
    om_z = vx - uy

    norm_o2 = 2.0 * (w01 * w01 + w02 * w02 + w12 * w12)
    norm_s2 = s00 * s00 + s11 * s11 + s22 * s22 + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12)
    q_crit = 0.5 * (norm_o2 - norm_s2)

    # Symmetric 3x3 tensor M = S^2 + Omega^2 (exact trigonometric eigenvalues, Smith 1961)
    m00 = (s00 * s00 + s01 * s01 + s02 * s02) - (w01 * w01 + w02 * w02)
    m11 = (s01 * s01 + s11 * s11 + s12 * s12) - (w01 * w01 + w12 * w12)
    m22 = (s02 * s02 + s12 * s12 + s22 * s22) - (w02 * w02 + w12 * w12)
    m01 = (s00 * s01 + s01 * s11 + s02 * s12) - (w02 * w12)
    m02 = (s00 * s02 + s01 * s12 + s02 * s22) + (w01 * w12)
    m12 = (s01 * s02 + s11 * s12 + s12 * s22) - (w01 * w02)

    with np.errstate(invalid="ignore", divide="ignore"):
        q_tr = (m00 + m11 + m22) / 3.0
        d00, d11, d22 = m00 - q_tr, m11 - q_tr, m22 - q_tr
        p2 = (d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * (m01 * m01 + m02 * m02 + m12 * m12)) / 6.0
        p = np.sqrt(np.maximum(p2, 0.0))
        inv_p = np.where(p > 1e-14, 1.0 / np.maximum(p, 1e-14), 0.0)
        b00, b11, b22 = d00 * inv_p, d11 * inv_p, d22 * inv_p
        b01, b02, b12 = m01 * inv_p, m02 * inv_p, m12 * inv_p
        det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
        phi = np.arccos(np.clip(0.5 * det_b, -1.0, 1.0)) / 3.0
        lam3 = q_tr + 2.0 * p * np.cos(phi)
        lam1 = q_tr + 2.0 * p * np.cos(phi + (2.0 * np.pi / 3.0))
        lam2 = np.where(p > 1e-14, 3.0 * q_tr - lam3 - lam1, q_tr)
        neg_lam2 = -lam2

        u_mag = np.sqrt(u_s * u_s + v_s * v_s + w_s * w_s)
        om_mag = np.sqrt(om_x * om_x + om_y * om_y + om_z * om_z)
        hn = np.clip((u_s * om_x + v_s * om_y + w_s * om_z) / np.maximum(u_mag * om_mag, 1e-6), -1.0, 1.0)

    vof_clean = np.nan_to_num(vof, nan=0.0)
    wat_vort = np.isfinite(q_crit) & np.isfinite(neg_lam2) & (vof_clean >= 0.88)
    if wall_dist is not None and min_wall_dist > 0.0 and np.isfinite(wall_dist).any():
        taper = np.where(
            np.isfinite(wall_dist),
            np.clip((wall_dist - 0.75 * min_wall_dist) / max(1.75 * min_wall_dist, 1e-6), 0.0, 1.0),
            1.0,
        )
    else:
        taper = 1.0

    cp_s = smooth_3d(cp, (0.65, 0.65, 0.65))
    wat_cp = np.isfinite(cp_s) & (vof_clean >= 0.65)
    wat_any = np.isfinite(u_nd) & (vof_clean >= 0.5)

    return {
        "vol_q": np.where(wat_vort, np.maximum(q_crit, 0.0) * taper, 0.0).astype(np.float32),
        "vol_neg_l2": np.where(wat_vort, np.maximum(neg_lam2, 0.0) * taper, 0.0).astype(np.float32),
        "vol_neg_cp": np.where(wat_cp, np.maximum(-cp_s, 0.0), 0.0).astype(np.float32),
        "vol_cp": np.where(wat_any & np.isfinite(cp_s), cp_s, 0.0).astype(np.float32),
        "vol_u": np.where(wat_any, u_nd, 1.0).astype(np.float32),
        "vol_wx": np.where(wat_vort, om_x, 0.0).astype(np.float32),
        "vol_hn": np.where(wat_vort & np.isfinite(hn), hn, 0.0).astype(np.float32),
    }


def extract(field, d: dict, scale: float = 1.0, log: Callable[[str], None] = print) -> Dict[str, np.ndarray]:
    """Sample every view's data from the field; returns flat arrays for ``flowfield.npz`` and a ``meta`` dict."""
    t0 = time.time()
    g = geometry(d)
    lay = layouts(g, scale)
    V, L = g["V"], g["L"]
    out: Dict[str, Any] = {}
    meta: Dict[str, Any] = {k: g[k] for k in ("L", "T", "B", "x_bow", "x_stern", "half", "V", "keel_z")}
    meta["disk"] = {k: float(v) for k, v in (g.get("disk") or {}).items() if isinstance(v, (int, float))} or None

    # ---- transverse sections -------------------------------------------------------------------
    sc = lay["sections"]
    ys, zs = sc["y"], sc["z"]
    U, Vv, W, K, F = [], [], [], [], []
    for x in sc["x"]:
        s = _grid_field(field, [x], ys, zs, "sec")
        U.append(s["u"] / V), Vv.append(s["v"] / V), W.append(s["w"] / V), K.append(s["k"] / V ** 2), F.append(s["vof"])
    out.update(sec_x=np.asarray(sc["x"]), sec_y=ys, sec_z=zs, sec_u=np.asarray(U), sec_v=np.asarray(Vv), sec_w=np.asarray(W),
               sec_k=np.asarray(K), sec_vof=np.asarray(F))
    # omega_x L / V, from the field smoothed over about one cell of the wake zone; left out next to the free surface,
    # where the velocities of water and air meet in one cell
    sig = 0.6 * g["cell"]
    out["sec_wx"] = np.asarray([np.where(np.nan_to_num(f, nan=0.0) >= 0.9, axial_vorticity(ys, zs, v, w, sig) * L, np.nan)
                                for v, w, f in zip(Vv, W, F)])
    meta["vorticity_smoothing_m"] = sig
    meta["section_labels"] = sc["labels"]

    # ---- centre plane ----------------------------------------------------------------------------
    cp = lay["centre"]
    s = _grid_field(field, cp["x"], [cp["y"]], cp["z"], "cen")
    Zc = np.broadcast_to(cp["z"][:, None], s["u"].shape)
    out.update(cen_x=cp["x"], cen_z=cp["z"], cen_u=s["u"] / V, cen_w=s["w"] / V, cen_vof=s["vof"], cen_cp=_cp(s, Zc, g))

    # ---- depth planes ----------------------------------------------------------------------------
    dp = lay["depths"]
    Ud, Vd, Fd, Cd = [], [], [], []
    for z in dp["z"]:
        s = _grid_field(field, dp["x"], dp["y"], [z], "dep")
        Ud.append(s["u"] / V), Vd.append(s["v"] / V), Fd.append(s["vof"]), Cd.append(_cp(s, np.full(s["u"].shape, z), g))
    out.update(dep_z=np.asarray(dp["z"]), dep_frac=np.asarray(dp["fractions"]), dep_x=dp["x"], dep_y=dp["y"], dep_u=np.asarray(Ud),
               dep_v=np.asarray(Vd), dep_vof=np.asarray(Fd), dep_cp=np.asarray(Cd))

    # ---- propeller plane ----------------------------------------------------------------------------
    pp = lay.get("propeller")
    if pp:
        s = _grid_field(field, [pp["x"]], pp["y"], pp["z"], "sec")
        out.update(pp_y=pp["y"], pp_z=pp["z"], pp_u=s["u"] / V, pp_v=s["v"] / V, pp_w=s["w"] / V, pp_vof=s["vof"])
        r, th = pp["r"], pp["theta"]
        RR, TT = np.meshgrid(r, th, indexing="ij")
        yy = pp["yc"] + RR * np.sin(TT)                     # theta from the top (12 o'clock), clockwise looking forward
        zz = pp["zc"] + RR * np.cos(TT)
        mirror = g["half"] & (yy < 0)
        # a point on the centre plane lies on the symmetry boundary: kept just inside the domain
        P = np.column_stack([np.full(yy.size, pp["x"]), np.maximum(np.abs(yy.ravel()), 1e-4 * L) if g["half"] else yy.ravel(), zz.ravel()])
        s = field.sample(P)
        u = s["u"].reshape(RR.shape) / V
        v = s["v"].reshape(RR.shape) / V * np.where(mirror, -1.0, 1.0)
        w = s["w"].reshape(RR.shape) / V
        ur = v * np.sin(TT) + w * np.cos(TT)                # radial (outward) and tangential components
        ut = v * np.cos(TT) - w * np.sin(TT)
        vof = s["vof"].reshape(RR.shape)
        out.update(pd_r=r, pd_theta=th, pd_ua=np.where(vof >= 0.5, u, np.nan), pd_ur=np.where(vof >= 0.5, ur, np.nan),
                   pd_ut=np.where(vof >= 0.5, ut, np.nan))
        meta["propeller_R"] = pp["R"]

    # ---- boundary-layer profiles ---------------------------------------------------------------
    bl = boundary_layer_lines(d, g)
    if bl:
        prof_s, prof_u, prof_x, prof_f, prof_dfp = [], [], [], [], []
        npts = 64
        for b in bl:
            if hasattr(field, "cell_values"):
                # the cells the normal passes through, each once, at its own centre and wall distance: the profile as
                # Fluent stored it (an interpolation to points does not go to zero at the wall and wobbles across prism layers)
                line = b["point"][None, :] + np.geomspace(0.2 * b["s"][0], b["s"][-1], 400)[:, None] * b["normal"][None, :]
                cv_ = field.cell_values(line)
                keep = cv_["cell"] >= 0
                _, first = np.unique(cv_["cell"][keep], return_index=True)
                idx = np.flatnonzero(keep)[np.sort(first)]
                dist, vel = cv_["wall_dist"][idx], np.column_stack([cv_["u"][idx], cv_["v"][idx], cv_["w"][idx]])
                o = np.argsort(dist)
                dist, vel = dist[o], vel[o]
            else:
                P = b["point"][None, :] + b["s"][:, None] * b["normal"][None, :]
                s = field.sample(P)
                dist, vel = b["s"], np.column_stack([s["u"], s["v"], s["w"]])
            ut = vel - (vel @ b["normal"])[:, None] * b["normal"][None, :]       # the velocity along the wall
            uu = np.linalg.norm(ut, axis=1) / V
            sd, ud = np.full(npts, np.nan), np.full(npts, np.nan)
            k = min(npts, len(dist))
            sd[:k], ud[:k] = dist[:k], uu[:k]
            prof_s.append(sd), prof_u.append(ud), prof_x.append(b["x"]), prof_f.append(b["f"])
            prof_dfp.append(b["delta_flat_plate"])
        out.update(bl_s=np.asarray(prof_s), bl_u=np.asarray(prof_u), bl_x=np.asarray(prof_x), bl_f=np.asarray(prof_f),
                   bl_delta_flat_plate=np.asarray(prof_dfp))
        firsts = [float(np.nanmin(s_)) for s_ in prof_s if np.isfinite(s_).any()]
        meta["bl_first_cell_centre"] = float(np.median(firsts)) if firsts else bl[0]["first_cell_centre"]
        meta["bl_from_cells"] = bool(hasattr(field, "cell_values"))

    # ---- 3-D vortex-core (Q, lambda_2) & suction-pocket (-Cp) sub-volume ---------------------
    vv = lay.get("vortex_volume")
    if vv is not None:
        vx_ax, vy_ax, vz_ax = vv["x"], vv["y"], vv["z"]
        nx_v, ny_v, nz_v = len(vx_ax), len(vy_ax), len(vz_ax)
        Pv = _plane_points(vx_ax, vy_ax, vz_ax)
        sv = field.sample(Pv)
        u3 = np.asarray(sv["u"], dtype=float).reshape(nx_v, ny_v, nz_v) / V
        v3 = np.asarray(sv["v"], dtype=float).reshape(nx_v, ny_v, nz_v) / V
        w3 = np.asarray(sv["w"], dtype=float).reshape(nx_v, ny_v, nz_v) / V
        f3 = np.asarray(sv["vof"], dtype=float).reshape(nx_v, ny_v, nz_v)
        Z3 = np.broadcast_to(vz_ax[None, None, :], (nx_v, ny_v, nz_v))
        sv_3d = {"p": np.asarray(sv["p"], dtype=float).reshape(nx_v, ny_v, nz_v), "vof": f3}
        if "pdyn" in sv:
            sv_3d["pdyn"] = np.asarray(sv["pdyn"], dtype=float).reshape(nx_v, ny_v, nz_v)
        cp3 = _cp(sv_3d, Z3, g)
        wd3 = (
            np.asarray(sv["wall_dist"], dtype=float).reshape(nx_v, ny_v, nz_v)
            if "wall_dist" in sv and sv["wall_dist"] is not None
            else None
        )
        h1_bl = float(((d.get("params") or {}).get("mesh_sizes") or {}).get("hull_prism_first_height") or 0.0008 * L)
        inv3 = vortex_invariants_3d(
            vx_ax,
            vy_ax,
            vz_ax,
            u3,
            v3,
            w3,
            cp3,
            f3,
            L,
            wall_dist=wd3,
            min_wall_dist=2.2 * h1_bl,
            sigma_m=0.55 * g["cell"],
        )
        out.update(vol_x=vx_ax, vol_y=vy_ax, vol_z=vz_ax, **inv3)
        meta["vortex_volume"] = {
            "shape": [int(nx_v), int(ny_v), int(nz_v)],
            "q_max": round(float(np.max(inv3["vol_q"])), 4),
            "neg_l2_max": round(float(np.max(inv3["vol_neg_l2"])), 4),
            "neg_cp_max": round(float(np.max(inv3["vol_neg_cp"])), 4),
        }

    # ---- 3-D streamlines ------------------------------------------------------------------------
    seeds = bow_and_bilge_seeds(d, g)
    lines = field.streamlines(seeds, max_length=2.2 * L, step=0.004 * L)
    pts, offs, uu = [], [0], []
    for ln in lines:
        s = field.sample(ln)
        water = np.nan_to_num(s["vof"], nan=0.0) >= 0.5
        stop = int(np.argmax(~water)) if (~water).any() else len(ln)     # a line ends where it leaves the water
        if stop < 3:
            continue
        ln, u = ln[:stop], s["u"][:stop] / V
        if len(ln) > 600:                                    # thin out long lines (the views need shape, not every step)
            k = np.unique(np.r_[np.linspace(0, len(ln) - 1, 600).astype(int)])
            ln, u = ln[k], u[k]
        pts.append(ln), uu.append(u), offs.append(offs[-1] + len(ln))
    out.update(sl_points=np.vstack(pts) if pts else np.zeros((0, 3)), sl_offsets=np.asarray(offs, dtype=np.int64),
               sl_u=np.concatenate(uu) if uu else np.zeros(0), sl_seeds=seeds)
    meta["streamlines"] = len(pts)
    meta["extract_s"] = round(time.time() - t0, 1)
    out["meta"] = meta
    log(f"flow field: {len(sc['x'])} sections, centre plane, {len(dp['z'])} depth planes"
        + (", propeller plane" if pp else "") + (f", {len(bl)} boundary-layer profiles" if bl else "")
        + f", {len(pts)} streamlines ({meta['extract_s']} s)")
    return out


# --------------------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------------------
def write(work: str | Path, data: Dict[str, Any], source: Optional[Path] = None, out_name: str = "flowfield.npz") -> Path:
    p = Path(work) / "post" / out_name
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(data.get("meta") or {})
    if source is not None:
        meta["source"] = {"case": source.name, "data_mtime": source.with_name(source.name[: -len(".cas.h5")] + ".dat.h5").stat().st_mtime}
    arrays = {k: np.asarray(v, dtype=np.float32) if np.asarray(v).dtype.kind == "f" else np.asarray(v) for k, v in data.items() if k != "meta"}
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta, default=float), **arrays)
    tmp.replace(p)
    return p


def load(work: str | Path, out_name: str = "flowfield.npz") -> Optional[Dict[str, Any]]:
    """``post/<out_name>`` of a run folder, or None."""
    p = Path(work) / "post" / out_name
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        f = {k: z[k] for k in z.files}
    try:
        f["meta"] = json.loads(str(f["meta"]))
    except Exception:
        f["meta"] = {}
    return f


def load_current(work: str | Path) -> Tuple[Optional[Dict[str, Any]], str]:
    """``post/flowfield.npz`` when it was read from the solve the run folder holds now, else (None, why not).  A file
    read from an earlier solve (the run continued or solved again, the flow field switched off since) is not shown."""
    f = load(work)
    if f is None:
        return None, "no post/flowfield.npz (post.flow_field, or python -m hullres.flowfield <run folder>)"
    src = (f.get("meta") or {}).get("source") or {}
    if src:
        cas = find_case_data(work)
        if cas is None:
            return None, "post/flowfield.npz has no saved case and data next to it any more"
        dat = cas.with_name(cas.name[: -len(".cas.h5")] + ".dat.h5")
        try:
            same = src.get("case") == cas.name and abs(float(src.get("data_mtime", 0.0)) - dat.stat().st_mtime) < 1.0
        except Exception:
            same = False
        if not same:
            return None, f"post/flowfield.npz was read from an earlier solve than {cas.name}: read it again"
    return f, ""


def run(work: str | Path, scale: float = 1.0, log: Callable[[str], None] = print, results: Optional[dict] = None,
        params: Optional[dict] = None, case_file: Optional[str | Path] = None, out_name: str = "flowfield.npz") -> Dict[str, Any]:
    """Read the saved state of a run folder and write ``post/<out_name>``.  Returns a summary.  ``results`` and
    ``params`` are those of the post stage in progress (a speed-sweep point has not written them yet)."""
    from . import cfd_views

    work = Path(work)
    cas = Path(case_file) if case_file is not None else find_case_data(work)
    if cas is None or not cas.is_file():
        return {"skipped": "no saved case and data in solver/ (the flow can only be read from a finished or saved solve)"}
    d = cfd_views.load(work, results, params)
    if d is None:
        return {"skipped": "no post/surfaces_3d.npz: run the post stage first"}
    field = VtkField(cas, g=float(d.get("g", 9.81)))
    log(f"flow field: {cas.name} read ({field.n_cells:,} cells, {field.read_s:.1f} s)")
    data = extract(field, d, scale, log)
    p = write(work, data, cas, out_name=out_name)
    return {"file": str(p), "cells": field.n_cells, "case": cas.name, "streamlines": data["meta"].get("streamlines"),
            "sections": int(len(data["sec_x"]))}


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def extract_subprocess(work: str | Path, log: Callable[[str], None] = print, timeout: int = 900, results: Optional[dict] = None,
                       params: Optional[dict] = None, scale: float = 1.0, views: bool = False,
                       case_file: Optional[str | Path] = None, out_name: str = "flowfield.npz") -> Dict[str, Any]:
    """``run`` in its own Python process: the reading takes 1-2 GB and must not share a process with the GUI or with
    the Fluent session of a post stage.  ``results`` / ``params`` reach it through ``post/flowfield_inputs.json``."""
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "-m", "hullres.flowfield", str(Path(work).resolve()), "--scale", f"{float(scale):g}"] + (["--views"] if views else [])
    if case_file is not None:
        cmd += ["--case", str(Path(case_file).resolve())]
    if out_name and out_name != "flowfield.npz":
        cmd += ["--out", str(out_name)]
    if results is not None or params is not None:
        inp = Path(work).resolve() / "post" / "flowfield_inputs.json"
        try:
            inp.parent.mkdir(parents=True, exist_ok=True)
            inp.write_text(json.dumps({"results": {k: v for k, v in (results or {}).items() if not str(k).startswith("_")},
                                       "params": params or {}}, default=_jsonable), encoding="utf-8")
            cmd += ["--inputs", str(inp)]
        except Exception as exc:
            log(f"flow field: the inputs of the post stage not passed on ({exc}); the files of the run folder are used")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTHONUTF8", "1")
    try:
        res = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except Exception as exc:
        log(f"flow field skipped: {exc}")
        return {"skipped": str(exc)}
    for line in res.stdout.splitlines():
        if line.startswith("flow field:"):
            log(line)
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    msg = (res.stderr or res.stdout or "no output").strip().splitlines()[-1:] or ["no output"]
    log(f"flow field skipped: {msg[0][:200]}")
    return {"skipped": msg[0][:200]}


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Read the saved Fluent case and data of a run folder and write post/flowfield.npz")
    ap.add_argument("work")
    ap.add_argument("--scale", type=float, default=1.0, help="grid density of the planes (0.5 quick, 1 normal, 2 fine)")
    ap.add_argument("--inputs", default=None, help="JSON with the results and params of the post stage in progress")
    ap.add_argument("--case", default=None, help="Specific .cas.h5 path (e.g. solver/selfprop/<name>_selfprop.cas.h5)")
    ap.add_argument("--out", default="flowfield.npz", help="Output filename inside post/ (default: flowfield.npz)")
    ap.add_argument("--views", action="store_true", help="also draw the flow views and add them to post/views/views.json")
    a = ap.parse_args(argv)
    results = params = None
    if a.inputs:
        try:
            inp = json.loads(Path(a.inputs).read_text(encoding="utf-8"))
            results, params = inp.get("results"), inp.get("params")
        except Exception:
            results = params = None
    try:
        summary = run(a.work, a.scale, results=results, params=params, case_file=a.case, out_name=a.out)
    except FieldUnavailable as exc:
        summary = {"skipped": str(exc)}
    if a.views and summary.get("file"):
        try:
            from . import flow_views

            v = flow_views.update_views(a.work, log=lambda *_: None)
            summary["views"] = sorted(k for k, e in v.items() if e.get("png"))
        except Exception as exc:
            summary["views_failed"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
