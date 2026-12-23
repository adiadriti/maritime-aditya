"""
make_transom_hull.py — a parametric transom-stern test hull: a fine entrance, a parallel middle body,
a flat bottom with a bilge (superellipse sections), and a run whose buttocks rise to an immersed flat
transom.  It tests what the Wigley cannot: a stern that ends in a flat face across the flow, a flat
bottom, a deck below the domain top, and a propeller disk under the run ahead of the transom.

    half-breadth  y(x, z) = (B/2) f(x) g(z / T_loc(x))      below the waterline, wall-sided above it
    waterline     f = 1 - ((xi - xf)/(1 - xf))^2  (entrance),  1  (middle body),
                  1 - (1 - tw) s^2  (run, s = (xa - xi)/(1 + xa))          xi = 2x/L, bow at xi = +1
    section       g(zeta) = (1 - |zeta|^n)^(1/n)                           (n = 4: flat bottom, round bilge)
    draught       T_loc = T  (fwd of xa),  T (1 - (1 - rt) s^1.5)  (run)   -> transom immersion rt T

Model frame as the suite reads it with hull.length_axis "+x" (stern -> bow) and up_axis "+z": the bow
at x = +L/2, the transom at x = -L/2, the still waterline at z = 0, the keel at z = -T.

Outputs (metres; the STEP files in millimetres, as the Wigley's):
    <out>/transom_full.stl, transom_half.stl     closed hulls (the half with its centre-plane cap)
    <out>/transom_half.step, transom_full.step   B-rep solids (needs cadquery)
    <out>/transom_parameters.txt                 dimensions, form coefficients, a propeller position

Usage:  python tools/make_transom_hull.py --out examples/transom [--L 4.0] [--B 0.6] [--T 0.25]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


class Form:
    def __init__(self, L, B, T, freeboard, tw=0.75, rt=0.30, xf=0.2, xa=-0.3, n=4.0):
        self.L, self.B, self.T, self.fb = float(L), float(B), float(T), float(freeboard)
        self.tw, self.rt, self.xf, self.xa, self.n = float(tw), float(rt), float(xf), float(xa), float(n)

    def f(self, xi):
        xi = np.asarray(xi, dtype=float)
        out = np.ones_like(xi)
        ent = xi > self.xf
        out[ent] = 1.0 - ((xi[ent] - self.xf) / (1.0 - self.xf)) ** 2
        run = xi < self.xa
        s = (self.xa - xi[run]) / (1.0 + self.xa)
        out[run] = 1.0 - (1.0 - self.tw) * s ** 2
        return np.clip(out, 0.0, 1.0)

    def t_loc(self, xi):
        xi = np.asarray(xi, dtype=float)
        out = np.full_like(xi, self.T)
        run = xi < self.xa
        s = (self.xa - xi[run]) / (1.0 + self.xa)
        out[run] = self.T * (1.0 - (1.0 - self.rt) * s ** 1.5)
        return out

    def g(self, zeta):
        a = np.clip(np.abs(np.asarray(zeta, dtype=float)), 0.0, 1.0)
        return (1.0 - a ** self.n) ** (1.0 / self.n)

    def section(self, xi: float, nv: int) -> np.ndarray:
        """nv points (y, z) of the half section at xi, from the keel up to the deck, at uniform arc length
        (a well-conditioned grid for the faceted hull and for the B-spline fit alike)."""
        a = 0.5 * self.B * float(self.f(np.array([xi]))[0])
        b = float(self.t_loc(np.array([xi]))[0])
        th = np.linspace(0.5 * np.pi, 0.0, 600)                       # superellipse angle: keel -> waterline
        e = 2.0 / self.n
        yb = a * np.cos(th) ** e
        zb = -b * np.sin(th) ** e
        za = np.linspace(0.0, self.fb, 200)[1:]
        y = np.concatenate([yb, np.full(len(za), a)])
        z = np.concatenate([zb, za])
        sarc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(y), np.diff(z)))])
        t = np.linspace(0.0, sarc[-1], nv)
        out = np.column_stack([np.interp(t, sarc, y), np.interp(t, sarc, z)])
        out[0] = (0.0, -b)                                              # exact keel
        out[-1] = (a, self.fb)                                          # exact deck edge
        return out

    def grid(self, nx=161, nv=49):
        """The starboard side surface (x, y, z), shape (nx, nv): rows from the transom (xi = -1) to the bow,
        columns from the keel up to the deck."""
        t = np.linspace(0.0, 1.0, nx)
        xi = -(0.5 * np.cos(np.pi * t) + 0.5 * (1.0 - 2.0 * t))            # mildly clustered at both ends
        xi[0], xi[-1] = -1.0, 1.0
        X = np.repeat((0.5 * self.L * xi)[:, None], nv, axis=1)
        Y, Z = np.zeros_like(X), np.zeros_like(X)
        for i, x in enumerate(xi):
            sec = self.section(float(x), nv)
            Y[i], Z[i] = sec[:, 0], sec[:, 1]
        Y[:, 0] = 0.0                                                   # the keel line on the centre plane
        Y[np.abs(Y) < 1e-12 * self.B] = 0.0                             # the stem on the centre plane
        return X, Y, Z


def _strip(a, b):
    """Triangles between two equally long vertex-id rows a, b (a quad strip)."""
    tris = []
    for i in range(len(a) - 1):
        tris.append([a[i], b[i], b[i + 1]])
        tris.append([a[i], b[i + 1], a[i + 1]])
    return tris


def make_meshes(form: Form, nx=161, nv=49):
    import mapbox_earcut as earcut
    import trimesh

    X, Y, Z = form.grid(nx, nv)
    nu, nv = X.shape
    idx = np.arange(nu * nv).reshape(nu, nv)
    stbd = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    # ---- full hull: starboard and port sides, the transom across both, the deck across both
    port = stbd * np.array([1.0, -1.0, 1.0])
    off = len(stbd)
    tris = []
    for i in range(nu - 1):
        tris += _strip(list(idx[i]), list(idx[i + 1]))
    side_s = np.array(tris)
    # at the stem the side surface folds onto the centre plane: triangles with all three vertices on y = 0
    # would be faces inside the full hull (and would overlap the half hull's cap)
    side_s = side_s[~np.all(np.abs(stbd[side_s][:, :, 1]) < 1e-12, axis=1)]
    side_p = side_s[:, ::-1] + off
    transom = _strip([off + k for k in idx[0]], list(idx[0]))          # x = -L/2: port column to starboard column
    deck = _strip(list(idx[:, -1]), [off + k for k in idx[:, -1]])     # z = fb: starboard edge to port edge
    full = trimesh.Trimesh(np.vstack([stbd, port]), np.vstack([side_s, side_p, np.array(transom)[:, ::-1], np.array(deck)]), process=True)
    full.merge_vertices()
    full.update_faces(full.nondegenerate_faces())
    full.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(full)
    if full.volume < 0:
        full.invert()

    # ---- half hull: the starboard side, half transom and half deck to the centre plane, and the cap on y = 0
    cx_deck = np.column_stack([X[:, -1], np.zeros(nu), Z[:, -1]])      # deck centreline, transom -> bow
    cx_tr = np.column_stack([X[0, :], np.zeros(nv), Z[0, :]])          # transom centreline, keel -> deck
    v = np.vstack([stbd, cx_deck, cx_tr])
    d0, t0 = len(stbd), len(stbd) + nu
    faces = list(side_s)
    faces += [tr[::-1] for tr in _strip([t0 + j for j in range(nv)], list(idx[0]))]
    faces += _strip(list(idx[:, -1]), [d0 + i for i in range(nu)])
    half = trimesh.Trimesh(v, np.array(faces), process=True)       # merges the duplicated centre-plane points
    half.merge_vertices()
    half.update_faces(half.nondegenerate_faces())
    half.remove_unreferenced_vertices()
    # the cap on y = 0: the open edges form one loop on the centre plane; triangulate it in the (x, z) plane
    from trimesh.grouping import group_rows

    es = half.edges_sorted
    open_e = es[group_rows(es, require_count=1)]
    nb = {}
    for a_, b_ in open_e:
        nb.setdefault(int(a_), []).append(int(b_))
        nb.setdefault(int(b_), []).append(int(a_))
    if any(len(n) != 2 for n in nb.values()):
        raise RuntimeError("the half hull's open edges do not form one simple loop")
    start = int(open_e[0][0])
    loop, prev, cur = [start], None, start
    while True:
        nxt = nb[cur][0] if nb[cur][0] != prev else nb[cur][1]
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
    if len(loop) != len(nb):
        raise RuntimeError("the half hull has more than one open loop")
    hv = half.vertices
    if np.abs(hv[loop, 1]).max() > 1e-9:
        raise RuntimeError("the half hull's open loop is not on the centre plane")
    pts2 = hv[loop][:, [0, 2]].astype(np.float64)
    tri = earcut.triangulate_float64(pts2, np.array([len(pts2)], dtype=np.uint32)).reshape(-1, 3)
    half = trimesh.Trimesh(hv, np.vstack([half.faces, np.asarray(loop)[tri]]), process=True)
    trimesh.repair.fix_normals(half)
    if half.volume < 0:
        half.invert()
    return full, half


def make_step(form: Form, out_half: Path, out_full: Path, nx=81, nv=41) -> bool:
    try:
        import cadquery as cq
    except ImportError:
        print("cadquery not installed -> STEP files skipped (pip install cadquery)")
        return False
    X, Y, Z = form.grid(nx, nv)
    V = cq.Vector
    pts = [[V(float(X[i, j]), float(Y[i, j]), float(Z[i, j])) for j in range(X.shape[1])] for i in range(X.shape[0])]
    side = cq.Face.makeSplineApprox(pts, tol=1e-5, minDeg=3, maxDeg=5)
    L, fb = form.L, form.fb
    xt, yt, zt = -0.5 * L, float(Y[0, -1]), float(Z[0, 0])             # the transom: x, deck half-breadth, bottom
    deck_edge = cq.Edge.makeSpline([V(float(X[i, -1]), float(Y[i, -1]), fb) for i in range(X.shape[0])])
    deck_cl = cq.Edge.makeLine(V(0.5 * L, 0.0, fb), V(xt, 0.0, fb))
    tr_top = cq.Edge.makeLine(V(xt, 0.0, fb), V(xt, yt, fb))
    tr_edge = cq.Edge.makeSpline([V(xt, float(Y[0, j]), float(Z[0, j])) for j in range(X.shape[1])])
    tr_cl = cq.Edge.makeLine(V(xt, 0.0, zt), V(xt, 0.0, fb))
    keel = cq.Edge.makeSpline([V(float(X[i, 0]), 0.0, float(Z[i, 0])) for i in range(X.shape[0])])
    stem = cq.Edge.makeLine(V(0.5 * L, 0.0, float(Z[-1, 0])), V(0.5 * L, 0.0, fb))
    deck = cq.Face.makeFromWires(cq.Wire.assembleEdges([deck_edge, deck_cl, tr_top]))
    transom = cq.Face.makeFromWires(cq.Wire.assembleEdges([tr_edge, tr_top, tr_cl]))
    cap = cq.Face.makeFromWires(cq.Wire.assembleEdges([keel, stem, deck_cl, tr_cl]))
    # sew within 0.1 mm: the B-spline side face matches the planar faces' edges only to its fit tolerance
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    sew = BRepBuilderAPI_Sewing(1e-4)
    for f in (side, deck, transom, cap):
        sew.Add(f.wrapped)
    sew.Perform()
    if sew.NbFreeEdges():
        raise RuntimeError(f"the half hull's faces do not close: {sew.NbFreeEdges()} free edges")
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    fixer = ShapeFix_Solid()
    fixer.Init(BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(ex.Current())).Solid())
    fixer.Perform()
    half = cq.Solid(fixer.Solid())
    if half.Volume() < 0:
        half = cq.Solid(half.wrapped.Reversed())
    if not BRepCheck_Analyzer(half.wrapped).IsValid():
        raise RuntimeError("the half-hull solid is not valid")
    full = half.fuse(half.mirror("XZ")).clean()
    print(f"STEP half-hull volume {half.Volume():.6f} m^3, valid {half.isValid()}; full {full.Volume():.6f} m^3, valid {full.isValid()}")
    # OpenCascade's STEP writer declares millimetres: scale x1000 so that a unit-aware reader gets metres back
    cq.exporters.export(cq.Workplane().add(half.scale(1000.0)), str(out_half))
    cq.exporters.export(cq.Workplane().add(full.scale(1000.0)), str(out_full))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/transom")
    ap.add_argument("--L", type=float, default=4.0)
    ap.add_argument("--B", type=float, default=0.6)
    ap.add_argument("--T", type=float, default=0.25)
    ap.add_argument("--freeboard_over_T", type=float, default=0.8, help="the deck stays below a domain top at 1 T")
    ap.add_argument("--transom_breadth", type=float, default=0.75, help="transom waterline breadth / B")
    ap.add_argument("--transom_immersion", type=float, default=0.30, help="transom immersion / T")
    ap.add_argument("--no-step", action="store_true")
    a = ap.parse_args()
    form = Form(a.L, a.B, a.T, a.freeboard_over_T * a.T, tw=a.transom_breadth, rt=a.transom_immersion)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    full, half = make_meshes(form)
    full.export(str(out / "transom_full.stl"))
    half.export(str(out / "transom_half.stl"))
    sub = __import__("trimesh").intersections.slice_mesh_plane(full, plane_normal=[0, 0, -1], plane_origin=[0, 0, 0], cap=True)
    vol = float(abs(sub.volume))
    cb = vol / (form.L * form.B * form.T)
    # a propeller disk under the run, 3 % of L ahead of the transom: D = 0.5 T, centre 0.7 T below the waterline
    xp_model = -0.5 * form.L + 0.03 * form.L
    xi_p = 2.0 * xp_model / form.L
    hull_bottom = -float(form.t_loc(np.array([xi_p]))[0])
    D, zc = 0.5 * form.T, -0.7 * form.T
    clearance = hull_bottom - (zc + 0.5 * D)
    print(f"transom hull: L={form.L} B={form.B} T={form.T} freeboard={form.fb}  volume={vol:.6f} m^3  CB={cb:.4f}")
    print(f"full STL watertight={full.is_watertight} volume={full.volume:.6f}; half STL watertight={half.is_watertight} volume={half.volume:.6f}")
    print(f"propeller: {0.03 * form.L:.3f} m ahead of the transom, z = {zc:.4f} m, D = {D:.4f} m, clearance to the hull bottom {clearance * 1e3:.1f} mm")
    if not a.no_step:
        make_step(form, out / "transom_half.step", out / "transom_full.step")
    (out / "transom_parameters.txt").write_text(
        f"L={form.L}\nB={form.B}\nT={form.T}\nfreeboard={form.fb}\ntransom_breadth_over_B={form.tw}\ntransom_immersion_over_T={form.rt}\n"
        f"CB={cb:.4f}\nvolume_m3={vol:.6f}\n"
        f"propeller_x_from_transom_m={0.03 * form.L:.4f}\npropeller_z_m={zc:.4f}\npropeller_diameter_m={D:.4f}\n"
        "frame: bow at +x (hull.length_axis \"+x\" = stern to bow), up +z, still waterline z = 0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
