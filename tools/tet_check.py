r"""Development-only full-annulus fallback grids. This tool does not start Fluent.

From MaritimeStudio in PowerShell, with the standard local venv available,
install optional meshing wheels into a separate directory and run both stages.

    $py = "$env:LOCALAPPDATA\hullres\.venv\Scripts\python.exe"
    $opt = "$env:LOCALAPPDATA\hullres\validation42\optional"
    & $py -m pip install --no-deps --only-binary=:all: --target $opt tetgen==0.8.4 pymeshlab==2025.7.post1
    foreach ($rig in "p4119","ka470") {
        & $py tools/tet_check.py $rig --stl --tag repeat1
        & $py tools/tet_check.py $rig --layers --tag repeat1
    }

Use fresh tags. The original pilot omitted --tag and is stored under
%LOCALAPPDATA%\hullres\validation42\fallback. A tag adds a subfolder.
The first stage uses benchmark_domain.domain, reprojects remeshed surfaces
to that geometry, checks orientation, volume and two-way sampled distances,
and writes a separately identified multi-solid STL with domain.json.
The second uses that surface unchanged for the wetted walls. It extrudes
four layers from a 4.5 micrometre first layer, growing by 1.23, and preserves
the interface triangles while TetGen fills the remaining connected fluid.
The resulting SI grid.msh has one fluid zone and tetrahedral and wedge cells.
mesh_check.json records hashes, wall counts and geometric quality checks.
The normal cosines are geometric diagnostics. Check quality and convergence
in Fluent before drawing engineering conclusions.

For comparison, omitting the stage option builds a pure tetrahedral mesh
on the original triangulation. --retessellate and --tip use derivative
surfaces for the earlier all-tetrahedron pilots. The latter is P4119 only.

The Windows pilot used Python 3.12.13, numpy 2.5.4, scipy 1.18.1, trimesh
5.2.0, pyvista 0.49.2, psutil 7.2.2 and pywin32 312. The Windows job object
limits this process to 2.25 GB of private committed memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ["LOCALAPPDATA"]) / "hullres" / "validation42"
sys.path.insert(0, str(ROOT / "optional"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"


def memory_guard():
    import win32api
    import win32job
    job = win32job.CreateJobObject(None, "tet_check_" + str(os.getpid()))
    key = win32job.JobObjectExtendedLimitInformation
    limits = win32job.QueryInformationJobObject(job, key)
    limits["ProcessMemoryLimit"] = 2_250_000_000
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
    win32job.SetInformationJobObject(job, key, limits)
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    return job


_MEMORY_GUARD = memory_guard() if __name__ == "__main__" else None

import numpy as np
import psutil
import tetgen
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from hullres.blade.benchmark_domain import RIGS, domain


def retessellate(data, diameter, *, tip=False):
    """Reproject isotropic surface triangles to the original closed bodies."""
    import pymeshlab as pm
    import pyvista as pv
    import trimesh

    def surface(x, t):
        return pv.PolyData(x, np.column_stack([np.full(len(t), 3), t]))

    checks = []
    for names, h in [(["blade_wall", "hub_wall"], .0062 if tip else .009), (["nozzle_wall"], .016)]:
        if names[0] not in data:
            continue
        src = np.concatenate([data[k] for k in names]) / diameter
        xyz, tri = np.unique(src.reshape(-1, 3), axis=0, return_inverse=True)
        tri = tri.reshape(-1, 3)
        ms = pm.MeshSet()
        ms.add_mesh(pm.Mesh(xyz, tri.astype("i")))
        ms.meshing_isotropic_explicit_remeshing(
            iterations=10 if tip else 7, targetlen=pm.PureValue(h), featuredeg=68. if tip else 23.,
            checksurfdist=True, maxsurfdist=pm.PureValue(.0001),
        )
        v, f = ms.current_mesh().vertex_matrix(), ms.current_mesh().face_matrix()
        poly = trimesh.Trimesh(v, f, process=False)
        if not poly.is_watertight or not poly.is_winding_consistent or poly.volume >= 0:
            raise ValueError("Remesh is open or incorrectly oriented")
        p0, p1 = surface(xyz, tri), surface(v, f)
        details = {"zones": names, "source_faces": len(tri), "new_faces": len(f)}
        for key, s, query in [
            ("to_source_m", p0, np.vstack((poly.triangles_center, v))),
            ("from_source_m", p1, np.vstack((src.mean(1), xyz))),
        ]:
            idx, nn = s.find_closest_cell(query, return_closest_point=True)
            details[key] = float(np.linalg.norm(query - nn, axis=1).max()) * diameter
            if s is p0:
                lab = np.repeat(np.arange(len(names)), [len(data[k]) for k in names])[idx[:len(f)]]
                for i, name in enumerate(names):
                    data[name] = poly.triangles[lab == i] * diameter
        checks.append(details)
    return checks


def export_surface(rig, folder):
    """Prepare a derivative WTM surface. Keep the exact source and checks distinct."""
    from dataclasses import asdict
    from unittest.mock import patch
    import trimesh
    from hullres.blade import benchmark_domain

    source = domain(rig)
    data = dict(source)
    changes = retessellate(data, rig.diameter, tip=rig.code == "p4119")
    source_hash = hashlib.sha256(np.concatenate(list(source.values())).tobytes()).hexdigest()
    for change in changes:
        def body(faces):
            tris = np.concatenate([faces[k] for k in change["zones"]])
            v, idx = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
            solid = trimesh.Trimesh(v, idx.reshape(-1, 3), process=False)
            if not (solid.is_watertight and solid.is_winding_consistent and solid.body_count == 1):
                raise ValueError("Open, inconsistently wound, or disconnected remeshed body")
            return solid

        old, new = body(source), body(data)
        delta = abs(new.volume/old.volume-1)
        change["watertight"] = True
        change["volume_change_fraction"] = float(delta)
        if delta > 0.003 or max(change["to_source_m"], change["from_source_m"]) > 0.00025*rig.diameter:
            raise ValueError(f"Discretization error exceeds pilot bounds: {change}")
    if "nozzle_wall" in data:
        gap = (np.linalg.norm(data["nozzle_wall"][..., 1:], axis=2).min()
               - np.linalg.norm(data["blade_wall"][..., 1:], axis=2).max())
        if gap < 0.0035*rig.diameter:
            raise ValueError("The remeshed blade and nozzle are too close")
        changes[-1]["minimum_vertex_radius_clearance_m"] = float(gap)

    folder.mkdir(exist_ok=False, parents=True)
    # Call the existing reference writer in this isolated tool process, with
    # only its face provider replaced while serializing the derivative.
    with patch.object(benchmark_domain, "domain", lambda _: data):
        receipt = benchmark_domain.export_domain(rig, folder / "domain.stl")
    # An STL reader can keep adjacent labels as separate vertex sets.
    # Check the serialized surface using identical coordinates at patch seams.
    reread = trimesh.load_mesh(folder / "domain.stl", process=False)
    v, idx = np.unique(reread.triangles.reshape(-1, 3), axis=0, return_inverse=True)
    joined = trimesh.Trimesh(v, idx.reshape(-1, 3), process=False)
    expected = 3 if "nozzle_wall" in data else 2
    if not (joined.is_watertight and joined.is_winding_consistent and joined.body_count == expected):
        raise ValueError("Exported STL lost a closed shell or changed orientation")
    receipt["watertight_shells"] = joined.body_count
    receipt.update(rig=asdict(rig), surface_changes=changes, source_array_sha256=source_hash,
                   surface_source="Remeshed derivative, pilot only. Distances sampled at face centroids and vertices.")
    (folder / "domain.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf8")
    print(folder, receipt, flush=True)


def build(rig, args):
    data = domain(rig)
    source_hash = hashlib.sha256(np.concatenate(list(data.values())).tobytes()).hexdigest()
    changes = retessellate(data, rig.diameter, tip=args.tip) if args.retessellate or args.tip else []
    faces = np.concatenate(list(data.values())) / rig.diameter
    nodes, ids = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    zones = list(data)
    labels = np.repeat(np.arange(1, 1 + len(zones)), [len(data[z]) for z in zones])
    tg = tetgen.TetGen(nodes, ids.astype("i").reshape(-1, 3), labels.astype("i"))
    tg.add_hole([0., 0., 0.])
    if rig.code == "ka470":
        from hullres.blade.ka470_reference import nozzle
        inner, outer = nozzle(np.array([.25]))
        tg.add_hole([0., 0., float((inner[0] + outer[0]) / 2)])
    switches = "pq1.6/10a0.019QzfnnS97000" if args.retessellate else "pq1.8/9a0.018YQzfnnS80000"
    if args.tip:
        switches = "pq1.45/15a0.015QzfnnS111000"
    print(rig.code, switches, changes, flush=True)
    points, cells, _, flags = tg.tetrahedralize(switches=switches)
    if len(cells) >= 1_000_000:
        raise ValueError("Pilot cell budget exceeded")
    return (points * rig.diameter, cells, tg.trifaces, tg.face2tet, flags, zones,
            {"code": rig.code, "D_m": rig.diameter, "source_sha256": source_hash,
             "switches": switches, "surface_changes": changes, "tetgen": tetgen.__version__})


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def check(x, tets, faces, nbr, markers, zones):
    """Check cell volume, shared-face direction, zone IDs and fluid connectivity."""
    ncells = len(tets)
    if not np.isfinite(x).all() or tets.min() != 0 or tets.max() != len(x)-1:
        raise ValueError("Invalid coordinates or point IDs")
    interior = nbr[:, 1] >= 0
    if nbr[:, 0].min() < 0 or nbr.max() >= ncells or nbr.min() < -1:
        raise ValueError("Invalid face adjacency")
    if not np.array_equal(interior, markers == 0):
        raise ValueError("Unmarked boundary or tagged interior")
    if not np.array_equal(np.unique(markers), np.arange(len(zones)+1)):
        raise ValueError("Missing or extra boundary zone")
    uses = np.bincount(nbr[:, 0], minlength=ncells) + np.bincount(nbr[interior, 1], minlength=ncells)
    if not np.all(uses == 4):
        raise ValueError("A tetrahedron does not have four faces")
    graph = coo_matrix((np.ones(int(interior.sum()), dtype=np.int8),
                        (nbr[interior, 0], nbr[interior, 1])), shape=(ncells, ncells))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected water volume")
    volumes = np.zeros(ncells)
    centers = np.empty((ncells, 3))
    for i in range(0, ncells, 50000):
        sl = slice(i, i+50000)
        a, b, c, d = x[tets[sl]].transpose(1, 0, 2)
        centers[sl] = (a+b+c+d)/4
        volumes[sl] = dot(np.cross(b-a, c-a), d-a)/6
    if not np.all(volumes > 0):
        raise ValueError("Negative or collapsed tet")
    quality = np.ones(ncells)
    surface_volume = 0.
    for i in range(0, len(faces), 50000):
        sl = slice(i, i+50000)
        a, b, c = x[faces[sl]].transpose(1, 0, 2)
        n0, n1 = nbr[sl].T
        shared = n1 >= 0
        w = np.cross(b-a, c-a)
        center = (a+b+c)/3
        v0, v1 = centers[n0] - center, center - centers[n1]
        # Fluent uses a right-handed face normal pointing INTO c0.
        if np.any(dot(v0, w) <= 0) or np.any(dot(v1, w)[shared] <= 0):
            raise ValueError("Wrong face orientation or cells overlap")
        surface_volume -= dot(center, w)[~shared].sum()/6
        w /= np.linalg.norm(w, axis=1)[:, None]
        np.minimum.at(quality, n0, dot(v0, w)/np.linalg.norm(v0, axis=1))
        deltas = (v0 + v1)[shared]
        aligns = dot(deltas, w[shared])/np.linalg.norm(deltas, axis=1)
        np.minimum.at(quality, n0[shared], aligns)
        np.minimum.at(quality, n1[shared], np.minimum(aligns, dot(v1, w)[shared]/np.linalg.norm(v1[shared], axis=1)))
    if not np.isclose(surface_volume, volumes.sum(), rtol=1e-9, atol=0):
        raise ValueError("Interior and signed boundary volumes disagree")
    return {"nodes": len(x), "cells": ncells, "faces": len(faces), "water_regions": 1,
            "minimum_volume_m3": float(volumes.min()), "volume_m3": float(volumes.sum()),
            "boundary_volume_m3": float(surface_volume), "nonpositive_tets": 0,
            "orthogonality_cosine": {"min": float(quality.min()), "p01": float(np.quantile(quality, .01)),
                                     "median": float(np.median(quality)),
                                     "below_0.01": int((quality < .01).sum())},
            "boundary_faces": {name: int((markers == k).sum()) for k, name in enumerate(zones, 1)}}


def write_fluent(path, x, tets, faces, nbr, markers, zones, wedges=(), quads=(), qnbr=(),
                 quad_markers=None, pyramids=(), hexa=()):
    """Classic Fluent ASCII mesh. Indices are one-based hexadecimal."""
    with path.open("x", encoding="ascii", newline="\n") as out:
        title = "SI sector grid" if quad_markers is not None else "SI full-annulus pilot"
        out.write(f'(0 "{title}")\n(2 3)\n')
        out.write(f"(10 (0 1 {len(x):x} 0 3))\n(10 (1 1 {len(x):x} 1 3)(\n")
        np.savetxt(out, x, fmt="%.16e")
        ncells = len(tets)+len(wedges)+len(pyramids)+len(hexa)
        out.write(f"))\n(12 (0 1 {ncells:x} 0))\n")
        if len(wedges) or len(pyramids) or len(hexa):
            out.write(f"(12 (2 1 {ncells:x} 1 0)(\n")
            for count, code in ((len(tets), "2"), (len(wedges), "6"), (len(pyramids), "5"), (len(hexa), "4")):
                for i in range(0, count, 50):
                    out.write(" ".join([code]*min(50, count-i))+"\n")
            out.write("))\n")
        else:
            out.write(f"(12 (2 1 {ncells:x} 1 2))\n")
        out.write(f"(13 (0 1 {len(faces)+len(quads):x} 0))\n")
        zone_records = ["(45 (2 fluid fluid_rotating)())\n"]
        start = 1
        for tag, label in enumerate(["interior", *zones]):
            z = tag + 3
            bc, kind = {"interior": (2, "interior"), "inflow": (10, "velocity-inlet"),
                        "outflow": (5, "pressure-outlet"), "outer_slip": (7, "symmetry")}.get(label, (3, "wall"))
            rows = np.flatnonzero(markers == tag)
            qr = (np.flatnonzero(quad_markers == tag) if quad_markers is not None else
                  np.arange(len(quads)) if tag == 0 else np.empty(0, dtype=int))
            mixed = len(qr) > 0
            end = start + len(rows)-1 + len(qr)
            out.write(f"(13 ({z:x} {start:x} {end:x} {bc:x} {0 if mixed else 3})(\n")
            for i in range(0, len(rows), 50000):
                batch = rows[i:i+50000]
                fmt = "3 %x %x %x %x %x" if mixed else "%x"
                np.savetxt(out, np.column_stack((faces[batch], nbr[batch]))+1, fmt=fmt)
            if mixed:
                for i in range(0, len(qr), 50000):
                    sl = qr[i:i+50000]
                    np.savetxt(out, np.column_stack((quads[sl], qnbr[sl]))+1, fmt="4 %x %x %x %x %x %x")
            out.write("))\n")
            zone_records.append(f"(45 ({z} {kind} {label})())\n")
            start = end + 1
        out.writelines(zone_records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=RIGS)
    parser.add_argument("--tag", help="Store a reproducible run in its own fallback subfolder.")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--retessellate", action="store_true")
    stage.add_argument("--tip", action="store_true", help="Finer P4119 surface and volume refinement.")
    stage.add_argument("--layers", action="store_true", help="Join a tet core to four layers of near-wall prisms.")
    stage.add_argument("--stl", action="store_true", help="Export a separate remeshed WTM domain and stop.")
    args = parser.parse_args()
    parent = ROOT / "fallback"
    if args.tag:
        if not all(c.isalnum() or c in "_-" for c in args.tag):
            parser.error("Use only letters, numbers, underscores or hyphens for the run tag.")
        parent = parent / args.tag
    if args.tip and args.code != "p4119":
        parser.error("Tip refinement applies to P4119 only.")
    if args.stl:
        export_surface(RIGS[args.code], parent / (args.code + "-wtm"))
        return
    suffix = "-tip" if args.tip else ("-remesh" if args.retessellate else "-exact")
    if args.layers:
        suffix = "-layers"
    out = parent / (args.code + suffix)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "grid.msh"
    if path.exists():
        raise FileExistsError(path)
    if args.layers:
        from tet_layers import build_core, extrude, verify
        core, shell, receipt = build_core(RIGS[args.code], parent / (args.code + "-wtm"))
        receipt["tetrahedral_core"] = check(*core)
        mesh = extrude(core, shell)
        receipt.update(verify(mesh))
    else:
        *mesh, receipt = build(RIGS[args.code], args)
        receipt.update(check(*mesh))
    receipt["units_per_m"] = 1
    write_fluent(path, *mesh)
    with path.open("rb") as stream:
        receipt["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt["peak_rss_MB"] = round(psutil.Process().memory_info().peak_wset / 1e6, 2)
    receipt["limitations"] = ("Four pilot prism layers." if args.layers else "Pilot tetrahedra without prisms.") + (
        " Orthogonality is a geometric cosine. Check mesh quality again in the solver.")
    (out / "mesh_check.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf8")
    print(path, json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
