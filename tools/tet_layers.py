"""Development-only conformal prism extrusion for tet_check.py."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree


def _disk(x):
    from hullres.blade.benchmark_domain import _revolve
    tri = _revolve([x]*26, np.linspace(0, 5, 26), 160)
    area2 = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    return tri[area2 > 1e-9]


def build_core(rig, folder, layers=4):
    """Offset the remeshed closed bodies and preserve all facets of that interface."""
    import tetgen
    import trimesh
    from hullres.blade.benchmark_domain import _revolve
    info = json.loads((folder / "domain.json").read_text())
    path = folder / "domain.stl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"] or info["rig"]["code"] != rig.code:
        raise ValueError("Changed reference surface")
    scene = trimesh.load_scene(path, process=False)
    data = {k: g.triangles.copy()/rig.diameter for k, g in scene.geometry.items() if k.endswith("_wall")}
    zones = list(data)
    wall = np.concatenate(list(data.values()))
    vertices, ids = np.unique(wall.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    m = trimesh.Trimesh(vertices, faces, process=False)
    if not (m.is_watertight and m.is_winding_consistent):
        raise ValueError("Open shell")
    normals = m.vertex_normals
    if (np.einsum("ijk,ik->ij", normals[faces], m.face_normals) <= 0).any():
        raise ValueError("Offset at a corner points into an adjacent solid")
    heights = 4.5e-6/rig.diameter * (1.23**np.arange(layers+1)-1)/.23
    # Orient into the water, away from the solid bodies.
    sheets = vertices[None, :, :] - heights[:, None, None]*normals
    shifted = sheets[-1][faces]
    start = 0
    for k in zones:
        count = len(data[k])
        data[k] = shifted[start:start+count]
        start += count
    data.update(inflow=_disk(-4), outer_slip=_revolve(np.linspace(-4, 8, 61), [5]*61, 160), outflow=_disk(8))
    vertices, ids = np.unique(np.concatenate(list(data.values())).reshape(-1, 3), axis=0, return_inverse=True)
    tags = np.repeat(np.arange(1, len(data)+1), [len(d) for d in data.values()]).astype("i")
    tg = tetgen.TetGen(vertices, ids.astype("i").reshape(-1, 3), tags)
    tg.add_hole([0., 0., 0.])
    if rig.code == "ka470":
        from hullres.blade.ka470_reference import nozzle
        lower, upper = nozzle(np.array([.25]))
        tg.add_hole([0., 0., float((lower[0]+upper[0])/2)])
    switches = "pq1.5/15a0.015YQzfnnS60000"
    x, cells, _, markers = tg.tetrahedralize(switches=switches)
    if len(cells) + layers*len(faces) >= 1_000_000:
        raise ValueError("Pilot cell budget exceeded")
    receipt = dict(code=rig.code, D_m=rig.diameter, layer_count=layers, first_layer_m=4.5e-6, growth=1.23,
                   total_thickness_m=float(heights[-1]*rig.diameter), tetgen=tetgen.__version__, switches=switches,
                   source_stl_sha256=info["sha256"], surface_changes=info["surface_changes"])
    return (x*rig.diameter, cells, tg.trifaces, tg.face2tet, markers, list(data)), (
        sheets*rig.diameter, faces, tags[:len(faces)], len(zones)), receipt


def extrude(mesh, wall, *, periodic=False):
    """Join prisms to the tet mesh one-to-one without a nonconformal interface."""
    x, cells, tris, nbr, tags, zones = mesh
    sheets, f, wall_tags, wall_count = wall
    nl, nv = len(sheets)-1, sheets.shape[1]
    nt, nw = len(cells), len(f)
    dist, top = cKDTree(x).query(sheets[-1])
    if np.max(dist) > 1e-12 or len(np.unique(top)) != nv:
        raise ValueError("Top interface vertices changed")
    node = np.vstack((np.arange(len(x), len(x)+nl*nv).reshape(nl, nv), top)).astype("i")
    x = np.vstack((x, sheets[:-1].reshape(-1, 3)))
    prism = np.arange(nt, nt+nw*nl, dtype="i").reshape(nl, nw)
    base = np.flatnonzero((tags > 0) & (tags <= wall_count))
    left = np.sort(tris[base], axis=1)
    right = np.sort(top[f], axis=1)
    a, b = np.lexsort(left.T), np.lexsort(right.T)
    if not np.array_equal(left[a], right[b]) or not np.array_equal(tags[base[a]], wall_tags[b]):
        raise ValueError("Top interface triangles changed")
    nbr, tags = nbr.copy(), tags.copy()
    nbr[base[a], 1] = prism[-1, b]
    tags[base] = 0
    prism_nodes = np.concatenate((node[:-1, f], node[1:, f]), axis=2).reshape(-1, 6)
    tri_rows = [tris]
    tri_nbr = [nbr]
    tri_flags = [tags]
    # Quads pair the two wedges sharing each original undirected edge.
    edges = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    endpoints = np.sort(edges, axis=1)
    order = np.lexsort(endpoints.T)
    if periodic:
        matched = np.all(np.diff(endpoints[order], axis=0) == 0, axis=1)
        shared = np.r_[True, ~matched] & np.r_[matched, False]
        unpaired = order[~(np.r_[False, matched] | np.r_[matched, False])]
        sides = edges[unpaired]
        sign = sheets[0, sides, 1].mean(1)
        if np.any(np.abs(sign) < 1e-15):
            raise ValueError("Cannot identify a periodic meridian edge")
        side_flags = np.where(sign < 0, zones.index("periodic_minus")+1, zones.index("periodic_plus")+1)
        idx = np.flatnonzero(shared)
        pairs = np.column_stack((order[idx], order[idx+1]))
    else:
        pairs = order.reshape(-1, 2)
    if not np.array_equal(endpoints[pairs[:, 0]], endpoints[pairs[:, 1]]):
        raise ValueError("Unpaired shell edges")
    first = edges[pairs[:, 0]]
    quads, quad_nbr = [], []
    for k in range(nl):
        tri_rows.append(node[k, f[:, ::-1]])
        tri_nbr.append(np.column_stack((prism[k], prism[k-1] if k else np.full(nw, -1, dtype="i"))))
        tri_flags.append(np.zeros(nw, dtype="i") if k else wall_tags)
        quads.append(np.column_stack((node[k, first], node[k+1, first[:, ::-1]])))
        quad_nbr.append(prism[k, pairs//3])
        if periodic:
            quads.append(np.column_stack((node[k, sides], node[k+1, sides[:, ::-1]])))
            quad_nbr.append(np.column_stack((prism[k, unpaired//3], np.full(len(sides), -1, dtype="i"))))
    result = (x, cells, np.vstack(tri_rows), np.vstack(tri_nbr), np.concatenate(tri_flags), zones,
              prism_nodes, np.vstack(quads), np.vstack(quad_nbr))
    if periodic:
        flags = np.tile(np.r_[np.zeros(len(pairs), dtype="i"), side_flags], nl)
        return result + (flags,)
    return result


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def corners(x, hexes):
    """Scaled Jacobians in the eight parent-element corners."""
    h = x[hexes]
    ca = np.array([1,0,3,2,5,4,7,6])
    cb = np.array([3,2,1,0,7,6,5,4])
    a = (h[:,ca]-h)*np.array([1,-1,-1,1]*2)[None,:,None]
    b = (h[:,cb]-h)*np.array([1,1,-1,-1]*2)[None,:,None]
    c = (h[:,[4,5,6,7,0,1,2,3]]-h)*np.array([1,-1]).repeat(4)[None,:,None]
    det = np.einsum("ijk,ijk->ij",np.cross(a,b),c)
    scale = np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)*np.linalg.norm(c,axis=2)
    return np.divide(det,scale,out=np.zeros_like(det,dtype=float),where=scale>0)


def hex_check(mesh):
    """Require right-handed, nonsingular corners on all structured cells."""
    x,hexa = mesh[0],mesh[11]
    minimum = np.empty(len(hexa))
    for i in range(0,len(hexa),18000):
        sl = slice(i,i+18000)
        minimum[sl] = corners(x,hexa[sl]).min(1)
    if not np.isfinite(minimum).all() or np.any(minimum<=0):
        raise ValueError(f"Invalid hexahedral corner Jacobians: {minimum.min()}")
    return dict(min=float(minimum.min()), p01=float(np.quantile(minimum,.01)),
                median=float(np.median(minimum)), nonpositive=0)


def verify(mesh):
    """Check the entire mixed mesh, including both sides of each quadrilateral."""
    x, cells, tris, nbr, tags, zones, wedges, quads, qnbr = mesh[:9]
    quad_tags = mesh[9] if len(mesh) >= 10 else np.zeros(len(quads), dtype="i")
    pyramids = mesh[10] if len(mesh) >= 11 else ()
    hexa = mesh[11] if len(mesh) >= 12 else ()
    details = {"scaled_corner_jacobian": hex_check(mesh)} if len(hexa) else {}
    nt = len(cells)
    start_hex = nt+len(wedges)+len(pyramids)
    nc = start_hex+len(hexa)
    centers = np.vstack([x[ids].mean(1) for ids in (cells, wedges, pyramids, hexa) if len(ids)])
    use = np.bincount(nbr[nbr >= 0], minlength=nc) + np.bincount(qnbr[qnbr >= 0], minlength=nc)
    if (len(use)!=nc or not np.all(use[:nt] == 4) or not np.all(use[nt:start_hex] == 5)
            or not np.all(use[start_hex:] == 6)):
        raise ValueError("Cell face count mismatch")
    volumes = np.zeros(nc)
    cosine = np.ones(nc)
    signed_boundary = 0.
    for faces, neighbors in [(tris, nbr), (quads, qnbr)]:
        for i in range(0, len(faces), 40000):
            sl = slice(i, i+40000)
            n0, n1 = neighbors[sl].T
            inner = n1 >= 0
            pts = x[faces[sl]]
            center = pts.mean(1)
            v0, v1 = centers[n0]-center, center-centers[n1]
            if faces.shape[1] == 4 or len(hexa):
                normal = (np.cross(pts[:, 2]-pts[:, 0], pts[:, 3]-pts[:, 1]) if faces.shape[1]==4
                          else np.cross(pts[:, 1]-pts[:, 0], pts[:, 2]-pts[:, 0]))
                flip = dot(normal, v0) < 0
                faces[sl][flip] = faces[sl][flip, ::-1]
                pts = x[faces[sl]]
            normal = np.zeros_like(center)
            # Bilinear blade panels can warp more than their first cell height.
            # A centroid fan measures either side without imposing a diagonal.
            fan = len(hexa) and faces.shape[1]==4
            for j in (range(4) if fan else range(1, faces.shape[1]-1)):
                if fan:
                    a, b, c = center, pts[:, j], pts[:, (j+1)%4]
                else:
                    a, b, c = pts[:, 0], pts[:, j], pts[:, j+1]
                w = np.cross(b-a, c-a)
                s0 = dot(centers[n0]-a, w)/6
                s1 = dot(a-centers[n1], w)/6
                if (s0 <= 0).any() or (s1[inner] <= 0).any():
                    bad = np.flatnonzero((s0 <= 0) | (inner & (s1 <= 0)))
                    raise ValueError(f"Invalid signed subvolume {s0.min()} {s1[inner].min(initial=1.)} near {center[bad[0]]}")
                np.add.at(volumes, n0, s0)
                np.add.at(volumes, n1[inner], s1[inner])
                signed_boundary -= dot(a, w)[~inner].sum()/6
                normal += w
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            np.minimum.at(cosine, n0, dot(v0, normal)/np.linalg.norm(v0, axis=1))
            np.minimum.at(cosine, n1[inner], dot(v1, normal)[inner]/np.linalg.norm(v1[inner], axis=1))
            line = (v0+v1)[inner]
            along = dot(line, normal[inner])/np.linalg.norm(line, axis=1)
            np.minimum.at(cosine, n0[inner], along)
            np.minimum.at(cosine, n1[inner], along)
    if volumes.min() <= 0 or not np.isclose(volumes.sum(), signed_boundary, rtol=1e-9, atol=0):
        raise ValueError("Volume mismatch")
    return dict(**details, nodes=len(x), cells=nc, tets=nt, prisms=len(wedges), faces=len(tris)+len(quads),
                pyramids=len(pyramids), hexahedra=len(hexa),
                minimum_volume_m3=float(volumes.min()), volume_m3=float(volumes.sum()),
                boundary_volume_m3=float(signed_boundary), nonpositive_cells=0, water_regions=1,
                boundary_faces={z: int((tags == k).sum() + (quad_tags == k).sum()) for k, z in enumerate(zones, 1)},
                orthogonality_cosine=dict(min=float(cosine.min()), p01=float(np.quantile(cosine, .01)),
                                         median=float(np.median(cosine)), below_0_01=int((cosine < .01).sum())))
