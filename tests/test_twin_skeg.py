"""0.19.0: twin skegs.  A hull whose stern has two skegs (W-shaped sections: the bottom lowest off the centre plane, a
tunnel between) is recognised; a twin pair goes on the skegs' lines behind their ends; the ship's wake of a twin-skeg
hull is scaled as for a single screw automatically (ITTC 7.5-02-03-01.4: the advice for a twin skeg), while a hull
without skegs keeps w_TS = w_TM.  A box hull and a single centre skeg are not twin skegs."""
import copy
import math

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("shapely")

from hullres import features  # noqa: E402
from hullres import propeller as pr  # noqa: E402

L, B, T = 4.0, 0.7, 0.22


def _sections_hull(depth_of):
    """A closed hull from sections in the CFD frame (bow -x, stern +x, waterline 0, deck +0.15 m): at each x the
    section's depth at y is depth_of(x, y) below the water, both sides, closed by flat ends and a flat deck."""
    xs = np.linspace(-0.5 * L, 0.5 * L, 81)
    ys = np.linspace(-0.5 * B, 0.5 * B, 71)
    deck = 0.15
    nx, ny = len(xs), len(ys)
    bot = np.array([[[x, y, -depth_of(x, y)] for y in ys] for x in xs])
    top = np.array([[[x, y, deck] for y in ys] for x in xs])
    V = np.vstack([bot.reshape(-1, 3), top.reshape(-1, 3)])
    nb = nx * ny
    idb = np.arange(nb).reshape(nx, ny)
    idt = idb + nb
    F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = idb[i, j], idb[i + 1, j], idb[i + 1, j + 1], idb[i, j + 1]
            F += [[a, c, b], [a, d, c]]                   # the bottom, facing down
            a, b, c, d = idt[i, j], idt[i + 1, j], idt[i + 1, j + 1], idt[i, j + 1]
            F += [[a, b, c], [a, c, d]]                   # the deck, facing up
    for i in range(nx - 1):                               # the two sides
        for j, s in ((0, 1), (ny - 1, -1)):
            a, b, c, d = idb[i, j], idb[i + 1, j], idt[i + 1, j], idt[i, j]
            F += [[a, b, c], [a, c, d]] if s < 0 else [[a, c, b], [a, d, c]]
    for i, s in ((0, 1), (nx - 1, -1)):                   # the two ends
        for j in range(ny - 1):
            a, b, c, d = idb[i, j], idb[i, j + 1], idt[i, j + 1], idt[i, j]
            F += [[a, b, c], [a, c, d]] if s > 0 else [[a, c, b], [a, d, c]]
    m = trimesh.Trimesh(V, np.asarray(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _skeg_depth(x, y):
    """A flat-bottomed body whose centre rises aft (a tunnel) while two skegs at y = +-0.18 m keep the draught."""
    xi = x / (0.5 * L)                                     # -1 bow .. +1 stern
    lift = 0.0 if xi < 0.2 else 0.6 * T * min(1.0, (xi - 0.2) / 0.6)
    skeg = 0.0
    if xi > 0.1 and xi < 0.85:
        u = 1.0 - ((abs(y) - 0.18) / 0.08) ** 2
        skeg = lift * math.sqrt(max(u, 0.0))
    return T - lift + skeg


def _centre_skeg_depth(x, y):
    xi = x / (0.5 * L)
    lift = 0.0 if xi < 0.2 else 0.6 * T * min(1.0, (xi - 0.2) / 0.6)
    u = 1.0 - (y / 0.08) ** 2
    return T - lift + lift * math.sqrt(max(u, 0.0))


def test_twin_skegs_are_found_and_nothing_else_is():
    sk = features.find_skegs(_sections_hull(_skeg_depth), -0.5 * L, 0.5 * L, B, T)
    assert sk["present"] and sk["y"] == pytest.approx(0.18, abs=0.02)
    assert 0.5 * L * 0.6 < sk["x_aft_end"] < 0.5 * L * 0.9
    assert not features.find_skegs(_sections_hull(lambda x, y: T), -0.5 * L, 0.5 * L, B, T)["present"]          # a box
    assert not features.find_skegs(_sections_hull(_centre_skeg_depth), -0.5 * L, 0.5 * L, B, T)["present"]     # one centre skeg


def test_the_wake_of_a_twin_skeg_hull_is_scaled_automatically():
    ow = pr.bseries(4, 0.70, 1.0)
    D_M, V_M, t, w, lam = 0.2, 1.5, 0.18, 0.28, 25.0
    p = {"t": t, "w_T": w, "eta_R": 1.0, "n_propellers": 2}
    e = {"scale": lam, "one_plus_k": 1.2, "speed_ship": V_M * math.sqrt(lam), "wetted_area_ship": 4.0 * lam ** 2, "rho_ship": 1025.0,
         "mu_ship": 1.2e-3, "C_TS": 0.0030, "C_FS": 0.0015, "C_FM": 0.0035, "delta_C_F": 0.0002}
    cfg = {"propeller": {"open_water": {"source": "bseries", "Z": 4, "AE_A0": 0.70, "P_D": 1.0}}, "powering": {"twin_wake_scaling": None}}
    open_shafts = {"propeller": {"diameter": D_M}, "features": {"skegs": {"present": False}}}
    skegs = {"propeller": {"diameter": D_M}, "features": {"skegs": {"present": True, "y": 0.18}}}
    s_open = pr.ship_powering(p, {"ittc78": e}, open_shafts, cfg, ow)
    s_skeg = pr.ship_powering(p, {"ittc78": e}, skegs, cfg, ow)
    assert s_open["w_TS"] == pytest.approx(w) and "open shafts" in s_open["w_TS_rule"]
    assert s_skeg["w_TS"] < w and "twin skegs found" in s_skeg["w_TS_rule"]
    forced = copy.deepcopy(cfg)
    forced["powering"]["twin_wake_scaling"] = False                       # the user's choice wins
    assert pr.ship_powering(p, {"ittc78": e}, skegs, forced, ow)["w_TS"] == pytest.approx(w)
