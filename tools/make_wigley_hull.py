"""
make_wigley_hull.py — generate the Wigley hull used in the Ansys workshop.

    y(x, z) = (B/2) * (1 - (2x/L)^2) * (1 - (z/T)^2)     -L/2 <= x <= L/2, -T <= z <= 0

Above the still waterline the hull is wall-sided up to z = +freeboard (the
workshop hull extends through the top of the air region, i.e. freeboard = T).

Outputs (all in metres, CFD frame: x along ship, y to starboard, z up, WL at z=0):
    <out>/wigley_full.stl   closed full hull        (hydrostatics input)
    <out>/wigley_half.stl   closed starboard half   (centre-plane cap included)
    <out>/wigley_half.step  B-rep solid of the half hull (needs cadquery)   <- PyAnsys Geometry input
    <out>/wigley_full.step  B-rep solid of the full hull (needs cadquery)

Default: L = 3.014 m, L/B = 10, B/T = 1.6 (B = 0.3014 m, T = 0.188375 m) —
exactly the Ansys 2023 R2 workshop geometry (Re ≈ 4.4e6 at 1.452 m/s).

Usage:  python tools/make_wigley_hull.py --out examples/wigley [--L 3.014] [--nx 121] [--nz 41]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def wigley_halfbreadth(x: np.ndarray, z: np.ndarray, L: float, B: float, T: float) -> np.ndarray:
    zz = np.minimum(z, 0.0)  # wall-sided above the waterline
    return 0.5 * B * (1.0 - (2.0 * x / L) ** 2) * (1.0 - (zz / T) ** 2)


def build_surface_grid(L, B, T, freeboard, nx, nz):
    x = np.linspace(-0.5 * L, 0.5 * L, nx)
    # cluster z near the waterline where curvature matters, keep z=0 as a grid line
    z_below = -T * (1.0 - np.cos(np.linspace(0.0, 0.5 * np.pi, nz)))[::-1]  # -T ... 0
    z_below[0], z_below[-1] = -T, 0.0  # exact keel and waterline
    z_above = np.linspace(0.0, freeboard, max(3, nz // 4))[1:]
    z = np.concatenate([z_below, z_above])
    X, Z = np.meshgrid(x, z, indexing="ij")
    Y = wigley_halfbreadth(X, Z, L, B, T)
    Y[np.abs(Y) < 1e-12 * B] = 0.0  # exact zero at the keel line and at both ends -> vertices merge
    return X, Y, Z


def grid_to_tris(nu, nv, offset=0):
    """Triangles for a structured (nu x nv) grid of vertex ids (row-major)."""
    tris = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = offset + i * nv + j
            b = offset + (i + 1) * nv + j
            c = offset + (i + 1) * nv + j + 1
            d = offset + i * nv + j + 1
            tris.append([a, b, c])
            tris.append([a, c, d])
    return tris


def make_stl_meshes(L, B, T, freeboard, nx, nz):
    import trimesh

    X, Y, Z = build_surface_grid(L, B, T, freeboard, nx, nz)
    nu, nv = X.shape
    stbd = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    port = np.column_stack([X.ravel(), -Y.ravel(), Z.ravel()])
    tris_s = np.array(grid_to_tris(nu, nv, 0))
    tris_p = np.array(grid_to_tris(nu, nv, stbd.shape[0]))[:, ::-1]  # flip for outward normals
    # deck strip between the two deck edges (last z row)
    deck_s = [i * nv + (nv - 1) for i in range(nu)]
    deck_p = [stbd.shape[0] + i * nv + (nv - 1) for i in range(nu)]
    deck = []
    for i in range(nu - 1):
        deck.append([deck_s[i], deck_p[i], deck_p[i + 1]])
        deck.append([deck_s[i], deck_p[i + 1], deck_s[i + 1]])
    def drop_centreplane_slivers(mesh):
        """Triangles with all three vertices on y=0 are zero-thickness slivers at the
        bow/stern end lines (where the Wigley section degenerates to a line)."""
        v = mesh.vertices[mesh.faces]
        keep = ~np.all(np.abs(v[:, :, 1]) < 1e-12, axis=1)
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()

    verts = np.vstack([stbd, port])
    faces = np.vstack([tris_s, tris_p, np.array(deck)])
    full = trimesh.Trimesh(verts, faces, process=True)
    full.merge_vertices()
    full.update_faces(full.nondegenerate_faces())
    drop_centreplane_slivers(full)
    trimesh.repair.fix_normals(full)
    if full.volume < 0:
        full.invert()

    # half hull with centre-plane cap (rectangle x:[-L/2,L/2], z:[-T,fb])
    cap_pts = np.array([[-0.5 * L, 0.0, -T], [0.5 * L, 0.0, -T], [0.5 * L, 0.0, freeboard], [-0.5 * L, 0.0, freeboard]])
    half_deck = []
    for i in range(nu - 1):  # deck half-strip: deck edge to centreline
        half_deck.append([deck_s[i], stbd.shape[0] + i, stbd.shape[0] + i + 1])
        half_deck.append([deck_s[i], stbd.shape[0] + i + 1, deck_s[i + 1]])
    centre_line = np.column_stack([X[:, -1], np.zeros(nu), np.full(nu, freeboard)])
    hv = np.vstack([stbd, centre_line, cap_pts])
    c0 = stbd.shape[0] + nu
    cap_tris = [[c0, c0 + 1, c0 + 2], [c0, c0 + 2, c0 + 3]]
    half = trimesh.Trimesh(hv, np.vstack([tris_s, np.array(half_deck)]), process=True)
    half.merge_vertices()
    half.update_faces(half.nondegenerate_faces())
    drop_centreplane_slivers(half)
    # centre-plane cap: fan triangles that share the boundary vertices on y = 0
    v = half.vertices
    on_plane = np.where(np.abs(v[:, 1]) < 1e-12)[0]
    # order boundary loop: keel (x asc, z=-T) -> stern line (z asc) -> deck centreline (x desc) -> bow line (z desc)
    keel = on_plane[np.abs(v[on_plane, 2] + T) < 1e-12]
    keel = keel[np.argsort(v[keel, 0])]
    stern = on_plane[np.abs(v[on_plane, 0] - 0.5 * L) < 1e-12]
    stern = stern[np.argsort(v[stern, 2])]
    deckc = on_plane[np.abs(v[on_plane, 2] - freeboard) < 1e-12]
    deckc = deckc[np.argsort(-v[deckc, 0])]
    bow = on_plane[np.abs(v[on_plane, 0] + 0.5 * L) < 1e-12]
    bow = bow[np.argsort(-v[bow, 2])]
    loop = []
    for seg in (keel, stern, deckc, bow):
        for idx in seg:
            if not loop or idx != loop[-1]:
                loop.append(int(idx))
    if loop[0] == loop[-1]:
        loop.pop()
    loop = np.array(loop)
    apex = np.array([[0.0, 0.0, 0.5 * (freeboard - T)]])
    cap_faces = [[len(v), loop[i], loop[(i + 1) % len(loop)]] for i in range(len(loop))]
    half = trimesh.Trimesh(np.vstack([v, apex]), np.vstack([half.faces, np.array(cap_faces)]), process=True)
    half.merge_vertices()
    half.update_faces(half.nondegenerate_faces())
    half.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(half)
    if half.volume < 0:
        half.invert()
    return full, half


def make_step(L, B, T, freeboard, nx, nz, out_half: Path, out_full: Path):
    try:
        import cadquery as cq
    except ImportError:
        print("cadquery not installed -> STEP files skipped (pip install cadquery)")
        return False
    X, Y, Z = build_surface_grid(L, B, T, freeboard, nx, nz)
    pts = [[cq.Vector(float(X[i, j]), float(Y[i, j]), float(Z[i, j])) for j in range(X.shape[1])] for i in range(X.shape[0])]
    side = cq.Face.makeSplineApprox(pts, tol=1e-6, minDeg=3, maxDeg=8)
    # deck half face bounded by the deck edge spline and the centreline
    deck_edge = cq.Edge.makeSpline([cq.Vector(float(X[i, -1]), float(Y[i, -1]), freeboard) for i in range(X.shape[0])])
    centre = cq.Edge.makeLine(cq.Vector(0.5 * L, 0.0, freeboard), cq.Vector(-0.5 * L, 0.0, freeboard))
    deck = cq.Face.makeFromWires(cq.Wire.assembleEdges([deck_edge, centre]))
    cap = cq.Face.makeFromWires(cq.Wire.makePolygon([
        cq.Vector(-0.5 * L, 0.0, -T), cq.Vector(0.5 * L, 0.0, -T), cq.Vector(0.5 * L, 0.0, freeboard), cq.Vector(-0.5 * L, 0.0, freeboard)], close=True))
    shell = cq.Shell.makeShell([side, deck, cap])
    half = cq.Solid.makeSolid(shell).fix()
    if half.Volume() < 0:
        half = cq.Solid(half.wrapped.Reversed())
    # STEP files written by OpenCascade declare MILLIMETRE, so the solid is scaled
    # x1000 before export: a unit-aware importer (PyAnsys Geometry, Fluent, NAPA)
    # then reads 3014 mm = 3.014 m.  (The STL files stay in metres.)
    full = half.fuse(half.mirror("XZ")).clean()
    cq.exporters.export(cq.Workplane().add(half.scale(1000.0)), str(out_half))
    cq.exporters.export(cq.Workplane().add(full.scale(1000.0)), str(out_full))
    print(f"STEP half-hull volume = {half.Volume():.6f} m^3 (analytic half solid = {((4/9)*L*B*T + B*(2*L/3)*freeboard)/2:.6f}); "
          f"exported in mm (x1000)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/wigley")
    ap.add_argument("--L", type=float, default=3.014)
    ap.add_argument("--L_over_B", type=float, default=10.0)
    ap.add_argument("--B_over_T", type=float, default=1.6)
    ap.add_argument("--freeboard_over_T", type=float, default=1.0, help="workshop hull reaches the top of the air region (= T)")
    ap.add_argument("--nx", type=int, default=121)
    ap.add_argument("--nz", type=int, default=41)
    ap.add_argument("--no-step", action="store_true")
    a = ap.parse_args()
    L = a.L
    B = L / a.L_over_B
    T = B / a.B_over_T
    fb = a.freeboard_over_T * T
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    full, half = make_stl_meshes(L, B, T, fb, a.nx, a.nz)
    full.export(str(out / "wigley_full.stl"))
    half.export(str(out / "wigley_half.stl"))
    print(f"Wigley hull: L={L} B={B:.4f} T={T:.6f} freeboard={fb:.6f}")
    print(f"full STL watertight={full.is_watertight} volume={full.volume:.6f} (analytic solid {(4/9)*L*B*T + B*(2*L/3)*fb:.6f})")
    print(f"half STL watertight={half.is_watertight} volume={half.volume:.6f}")
    if not a.no_step:
        make_step(L, B, T, fb, a.nx, a.nz, out / "wigley_half.step", out / "wigley_full.step")
    (out / "wigley_parameters.txt").write_text(f"L={L}\nB={B}\nT={T}\nfreeboard={fb}\nCb=0.4444\nCp=0.6667\nCm=0.6667\nCwp=0.6667\n", encoding="utf-8")


if __name__ == "__main__":
    main()
