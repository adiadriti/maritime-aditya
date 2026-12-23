"""A small mesh file in Fluent's HDF5 layout (the layout of a 2026 R1 ``.msh.h5``: several node zones, one
face section per zone, node numbers that run over all node zones), for the tests of the mesh picture."""
import json
from pathlib import Path

import numpy as np


def write_mesh(path: Path, unit_scale: float = 100.0) -> dict:
    """A half domain around a 2 m 'hull' strip, in the working unit (default cm): returns what was written."""
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # nodes: a 5 x 3 grid on the hull (y = 0.1), a 5 x 3 grid on the centre plane (y = 0), a 5 x 3 grid at z = 0
    xs, zs, ys = np.linspace(-1.0, 1.0, 5), np.linspace(-0.2, 0.0, 3), np.linspace(0.0, 1.0, 3)
    hull = np.array([[x, 0.1, z] for z in zs for x in xs])
    centre = np.array([[x, 0.0, z - 0.5] for z in zs for x in xs])
    water = np.array([[x, y + 0.2, 0.0] for y in ys for x in xs])
    zones = [hull[:8], hull[8:], centre, water]                      # the hull nodes lie in two node zones
    coords = np.vstack(zones)

    def quads(offset: int):
        out = []
        for j in range(2):
            for i in range(4):
                a = offset + j * 5 + i
                out.append([a, a + 1, a + 6, a + 5])
        return np.array(out) + 1                                     # Fluent numbers nodes from 1

    def tris(offset: int):                                           # a zone of mixed faces: quads and triangles
        q = quads(offset)
        nn, nd = [], []
        for k, f in enumerate(q):
            if k % 2:
                nn += [3, 3]
                nd += [f[0], f[1], f[2], f[0], f[2], f[3]]
            else:
                nn.append(4)
                nd += list(f)
        return np.array(nn), np.array(nd)

    hq = quads(0)
    sections = [("ship", np.full(4, 4), hq[:4].ravel()), ("ship.1", np.full(4, 4), hq[4:].ravel()), ("midplane", *tris(15)),
                ("interface", np.full(8, 4), quads(30).ravel()), ("inflow", np.array([3]), np.array([1, 16, 31])),
                ("interior--fluid_water", np.array([3]), np.array([2, 17, 32]))]
    with h5py.File(path, "w") as f:
        m = f.create_group("meshes/1")
        m.attrs["cellCount"] = np.array([1234], dtype=np.uint64)
        m.attrs["faceCount"] = np.array([sum(len(s[1]) for s in sections)], dtype=np.uint64)
        lo = 1
        ids, mins, maxs = [], [], []
        for k, z in enumerate(zones):
            m.create_dataset(f"nodes/coords/{k + 1}", data=z * unit_scale)
            ids.append(50 + k), mins.append(lo), maxs.append(lo + len(z) - 1)
            lo += len(z)
        nt = m.create_group("nodes/zoneTopology")
        nt.create_dataset("id", data=np.array(ids, dtype=np.int32))
        nt.create_dataset("minId", data=np.array(mins, dtype=np.uint64))
        nt.create_dataset("maxId", data=np.array(maxs, dtype=np.uint64))
        ft = m.create_group("faces/zoneTopology")
        ft.create_dataset("name", data=np.array([";".join(s[0] for s in sections).encode()]))
        lo, mins, maxs = 1, [], []
        for k, (_name, nn, nd) in enumerate(sections):
            g = m.create_group(f"faces/nodes/{k + 1}")
            g.create_dataset("nnodes", data=nn.astype(np.int16))
            g.create_dataset("nodes", data=nd.astype(np.uint32))
            mins.append(lo), maxs.append(lo + len(nn) - 1)
            lo += len(nn)
        ft.create_dataset("minId", data=np.array(mins, dtype=np.uint64))
        ft.create_dataset("maxId", data=np.array(maxs, dtype=np.uint64))
        ft.create_dataset("id", data=np.arange(len(sections), dtype=np.int32) + 90)
    return {"file": path, "cells": 1234, "hull_faces": 8, "centre_faces": 12, "water_faces": 8}


def write_mesh_folder(work: Path, unit: str = "cm") -> dict:
    """``<work>/mesh`` as the mesh stage leaves it: the mesh file and its manifest."""
    info = write_mesh(Path(work) / "mesh" / "hull.msh.h5", {"m": 1.0, "cm": 100.0, "mm": 1000.0}[unit])
    (Path(work) / "mesh" / "mesh_manifest.json").write_text(json.dumps({"mesh_file": str(info["file"]), "working_unit": unit, "cell_count": info["cells"]}),
                                                           encoding="utf-8")
    return info
