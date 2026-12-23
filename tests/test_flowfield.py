"""The flow read back from the saved case and data (flowfield.py) and its views (flow_views.py).

The extraction is checked on an analytic flow around the box hull of test_stability_views, where every
number the views show is known: the axial vorticity of a solid-body rotation, the pressure coefficient
once the still-water head is taken off, the tangential velocity on the mirrored half of the propeller
disk and the thickness of a 1/7-power boundary layer.  The VTK reader itself needs a real Fluent case:
set HULLRES_FLOW_CASE to a ``*_final.cas.h5`` (with its ``.dat.h5``) to run that test too."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")

from hullres import cfd_views, flow_views, flowfield  # noqa: E402
from test_stability_views import B, L, T, _export  # noqa: E402

V, RHO, G = 1.5, 998.2, 9.81
OMEGA = 0.6                    # 1/s, solid-body rotation behind the stern about the axis through the disk centre
Z0 = -0.25                     # height of that axis (the disk centre of the export)
DELTA = 0.03                   # m, thickness of the boundary layer on the side of the box
D_DEPTH = 1.0 - T              # top of the box above still water


def _cp0(x):
    return 0.1 * np.exp(-((x + L / 2) / 0.3) ** 2)


class AnalyticField:
    """Free stream V with a wake behind the stern and a 1/7-power boundary layer on the sides of the box;
    behind the stern a solid-body rotation about (y = 0, z = Z0); the still-water head plus a known dynamic
    pressure; water below z = 0; NaN inside the box."""

    with_pdyn = True

    def sample(self, P):
        P = np.asarray(P, dtype=float).reshape(-1, 3)
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        behind = x > L / 2
        u = V * (1.0 - 0.3 * np.exp(-(y ** 2 + (z + T / 2) ** 2) / 0.1 ** 2) * behind)
        dist = np.abs(y) - B / 2
        side = (np.abs(x) <= L / 2) & (z > -T)
        u = u * np.where(side & (dist >= 0), np.clip(dist / DELTA, 0.0, 1.0) ** (1 / 7), 1.0)
        v = np.where(behind, -OMEGA * (z - Z0), 0.0)
        w = np.where(behind, OMEGA * y, 0.0)
        pdyn = 0.5 * RHO * V * V * _cp0(x)
        water = z <= 0.0
        p = np.where(water, RHO * G * np.clip(-z, 0.0, None), 0.0) + pdyn
        out = {"u": u, "v": v, "w": w, "p": p, "k": np.full(len(P), 0.01 * V * V), "vof": water.astype(float)}
        if self.with_pdyn:
            out["pdyn"] = pdyn
        inside = (np.abs(x) < L / 2) & (np.abs(y) < B / 2) & (z > -T) & (z < D_DEPTH)
        return {k: np.where(inside, np.nan, a) for k, a in out.items()}

    def streamlines(self, seeds, max_length, step):
        n = int(max_length / step)
        return [np.asarray(s, dtype=float)[None, :] + np.outer(np.arange(n) * step, [1.0, 0.0, 0.0]) for s in seeds]


class NoPdynField(AnalyticField):
    """The same flow without the head-free pressure: the extraction takes the head off at each sample."""

    with_pdyn = False


class CellField(AnalyticField):
    """The same flow with cell values: cells 2 mm thick along the side, the value at each cell's centre."""

    H = 0.002

    def cell_values(self, P):
        P = np.asarray(P, dtype=float).reshape(-1, 3)
        dist = np.abs(P[:, 1]) - B / 2
        ids = np.where(dist >= 0, np.floor(dist / self.H), -1).astype(np.int64)
        centre = (ids + 0.5) * self.H
        Q = P.copy()
        Q[:, 1] = np.sign(P[:, 1]) * (B / 2 + centre)
        s = self.sample(Q)
        return {"cell": ids, "u": s["u"], "v": s["v"], "w": s["w"], "wall_dist": np.where(ids >= 0, centre, np.nan)}


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    work = tmp_path_factory.mktemp("flow") / "run"
    results, params, _fp, _fv = _export(work, rho=RHO, V=V, g=G)
    d = cfd_views.load(work, results, params)
    data = flowfield.extract(AnalyticField(), d, scale=0.5, log=lambda *_: None)
    return work, results, params, d, data


# ------------------------------------------------------------------------------------------
# the pieces
# ------------------------------------------------------------------------------------------
def test_axial_vorticity_of_solid_body_rotation():
    y, z = np.linspace(0.0, 0.5, 51), np.linspace(-0.6, 0.0, 61)
    Y, Z = np.meshgrid(y, z)
    om = 0.8
    v, w = -om * (Z + 0.3), om * Y
    assert np.allclose(flowfield.axial_vorticity(y, z, v, w), 2 * om)
    sm = flowfield.axial_vorticity(y, z, v, w, sigma=0.02)            # smoothing keeps a linear field away from the edges
    assert np.allclose(sm[10:-10, 10:-10], 2 * om, rtol=1e-6)


def test_smooth_leaves_blanks_out():
    a = np.full((30, 40), 2.5)
    a[10:15, 5:20] = np.nan
    s = flowfield.smooth(a, 2.0)
    assert np.isnan(s[12, 10]) and np.allclose(s[np.isfinite(a)], 2.5)
    assert flowfield.smooth(a, 0.1) is a


def test_wake_harmonics_and_delta99():
    th = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
    ua = 0.9 - 0.05 * np.cos(th) - 0.2 * np.cos(2 * th) + 0.03 * np.sin(4 * th)
    assert flow_views.wake_harmonics(th, ua) == pytest.approx([0.05, 0.2, 0.0, 0.03, 0.0], abs=1e-12)
    assert flow_views.wake_harmonics(th, np.r_[ua[:-1], np.nan]) == []
    s = np.linspace(0.0, 0.1, 2001)
    u = np.clip(s / 0.04, 0, 1) ** (1 / 7)
    assert flow_views.delta99(s, u) == pytest.approx(0.04 * 0.99 ** 7, rel=2e-3)
    assert np.isnan(flow_views.delta99(s[:2], u[:2]))


def test_layouts_follow_the_hull():
    g = {"L": 4.0, "T": 0.4, "B": 1.0, "x_bow": -2.0, "x_stern": 2.0, "half": True, "V": 1.5, "rho": RHO, "g": G, "keel_z": -0.4,
         "disk": {"x": 2.05, "y": 0.0, "z": -0.25, "D": 0.3, "hub": 0.05}, "cell": 0.02}
    xs = [x for x, _ in flowfield.stations(g)]
    assert xs[:5] == pytest.approx([-1.6, -1.0, 0.0, 1.0, 1.6]) and xs[6:] == pytest.approx([2.2, 2.6, 3.2])
    lay = flowfield.layouts(g, 0.5)
    assert lay["sections"]["y"][0] == 0.0 and lay["sections"]["z"][0] < -0.4 < 0.0 < lay["sections"]["z"][-1]
    assert lay["depths"]["z"] == pytest.approx([-0.1, -0.2, -0.3, -0.38])
    assert lay["propeller"]["r"][-1] == pytest.approx(0.15) and len(lay["propeller"]["theta"]) == 72
    assert "propeller" not in flowfield.layouts(dict(g, disk=None))


# ------------------------------------------------------------------------------------------
# the extraction on the analytic flow
# ------------------------------------------------------------------------------------------
def test_sections_and_vorticity(box):
    _work, _r, _p, _d, f = box
    n = len(f["sec_x"])
    assert n == 9 and f["sec_u"].shape == (n, len(f["sec_z"]), len(f["sec_y"])) == f["sec_wx"].shape
    assert f["meta"]["section_labels"][5] == "at the stern"
    # inside the box nothing, in the water ahead of the stern the free stream
    i = 2                                                              # midship
    Y, Z = np.meshgrid(f["sec_y"], f["sec_z"])
    inside = (Y < B / 2 - 1e-6) & (Z > -T + 1e-6)
    assert np.isnan(f["sec_u"][i][inside]).all()
    far = (Y > B / 2 + 0.05) & (Z < -0.01)
    assert np.allclose(f["sec_u"][i][far], 1.0)
    # behind the stern: omega_x L / V = 2 Omega L / V
    for i in (6, 7, 8):
        assert np.nanmedian(f["sec_wx"][i]) == pytest.approx(2 * OMEGA * L / V, rel=0.02)
        assert np.isnan(f["sec_wx"][i][Z > 1e-9]).all()                # left out above the free surface


def test_centre_plane_pressure_has_the_head_taken_off(box):
    _work, _r, _p, d, f = box
    X, Z = np.meshgrid(f["cen_x"], f["cen_z"])
    ok = np.isfinite(f["cen_cp"])
    assert ok.sum() > 0.3 * ok.size                                   # the box fills much of the plane
    assert np.allclose(f["cen_cp"][ok], _cp0(X[ok]), atol=1e-5)
    assert np.isnan(f["cen_cp"][Z > 1e-9]).all()
    data = flowfield.extract(NoPdynField(), d, scale=0.5, log=lambda *_: None)
    ok = np.isfinite(data["cen_cp"])
    assert np.allclose(data["cen_cp"][ok], _cp0(X[ok]), atol=1e-5)
    assert f["dep_cp"].shape == f["dep_u"].shape and np.nanmax(np.abs(f["dep_cp"] - _cp0(f["dep_x"])[None, None, :])) < 1e-5


def test_propeller_disk_and_its_mirrored_half(box):
    _work, _r, _p, _d, f = box
    r, th = f["pd_r"], f["pd_theta"]
    assert f["pd_ut"].shape == (len(r), len(th)) == f["pd_ua"].shape
    R, TT = np.meshgrid(r, th, indexing="ij")
    computed = (TT > 0.1) & (TT < np.pi - 0.1)                          # y > 0: the half Fluent computed
    mirrored = (TT > np.pi + 0.1) & (TT < 2 * np.pi - 0.1)
    # a rotation about the disk axis is tangential, -Omega r / V on the computed side; mirroring the half domain
    # turns it round (the mirror image of a vortex turns the other way)
    assert np.allclose(f["pd_ut"][computed], -OMEGA * R[computed] / V, atol=2e-3)
    assert np.allclose(f["pd_ut"][mirrored], OMEGA * R[mirrored] / V, atol=2e-3)
    assert np.allclose(f["pd_ur"], 0.0, atol=2e-3)
    yy, zz = R * np.sin(TT), Z0 + R * np.cos(TT)
    assert np.allclose(f["pd_ua"], 1.0 - 0.3 * np.exp(-(yy ** 2 + (zz + T / 2) ** 2) / 0.1 ** 2), atol=1e-4)
    assert f["meta"]["propeller_R"] == pytest.approx(0.15)


def test_boundary_layer_from_points_and_from_cells(box):
    _work, _r, _p, d, f = box
    assert f["bl_s"].shape == (4, 64) and f["meta"]["bl_from_cells"] is False
    for s, u in zip(f["bl_s"], f["bl_u"]):
        assert flow_views.delta99(s, u) == pytest.approx(DELTA * 0.99 ** 7, rel=0.12)
    c = flowfield.extract(CellField(), d, scale=0.5, log=lambda *_: None)
    assert c["meta"]["bl_from_cells"] is True
    for s, u in zip(c["bl_s"], c["bl_u"]):
        k = np.isfinite(s)
        assert np.all(np.diff(s[k]) > 0)                               # each cell once, from the wall out
        assert s[k][0] == pytest.approx(0.5 * CellField.H)
        assert flow_views.delta99(s, u) == pytest.approx(DELTA * 0.99 ** 7, abs=CellField.H)


def test_streamlines_end_where_they_leave_the_water(box):
    _work, _r, _p, _d, f = box
    off = f["sl_offsets"]
    assert f["meta"]["streamlines"] == len(off) - 1 > 0
    assert off[-1] == len(f["sl_points"]) == len(f["sl_u"]) and np.all(np.diff(off) >= 3)
    P = f["sl_points"]
    inside = (np.abs(P[:, 0]) < L / 2) & (np.abs(P[:, 1]) < B / 2) & (P[:, 2] > -T)
    assert not inside.any() and np.all(P[:, 2] <= 0.0)


# ------------------------------------------------------------------------------------------
# the file and the views
# ------------------------------------------------------------------------------------------
def test_write_load_and_the_views(box, tmp_path):
    work, results, params, d, f = box
    p = flowfield.write(work, f)
    g = flowfield.load(work)
    assert p.name == "flowfield.npz" and g["meta"]["streamlines"] == f["meta"]["streamlines"]
    assert g["sec_u"].dtype == np.float32 and np.allclose(g["sec_u"], f["sec_u"], equal_nan=True, atol=1e-6)
    views = flow_views.make(work, d, work / "post" / "views", log=lambda *_: None)
    for key in ("sections_flow", "sections_vorticity", "centre_plane", "depth_planes", "propeller_flow", "boundary_layer"):
        assert views[key].get("png") and Path(views[key]["png"]).is_file(), (key, views[key])
    assert len(views["propeller_flow"]["harmonics_07R"]) == 5
    allv = cfd_views.make_all(work, results, params, log=lambda *_: None, render=False)
    assert allv["centre_plane"].get("png") and allv["sections_vorticity"].get("png")
    assert set(flow_views.KEYS) <= set(cfd_views.ORDER) and all(k in cfd_views.TITLES for k in flow_views.KEYS)
    # without a flowfield.npz the flow views say why they are missing
    empty = tmp_path / "bare"
    empty.mkdir()
    miss = flow_views.make(empty, d, empty, log=lambda *_: None)
    assert all("flowfield.npz" in v["skipped"] for v in miss.values())


def test_finding_the_saved_state(tmp_path):
    work = tmp_path / "run"
    sd = work / "solver"
    sd.mkdir(parents=True)
    assert flowfield.find_case_data(work) is None
    (sd / "a_final.cas.h5").write_bytes(b"c")
    assert flowfield.find_case_data(work) is None                      # no data file
    (sd / "a_final.dat.h5").write_bytes(b"d")
    assert flowfield.find_case_data(work) == sd / "a_final.cas.h5"
    other = tmp_path / "solve" / "solver"
    other.mkdir(parents=True)
    (other / "b_final.cas.h5").write_bytes(b"c")
    (other / "b_final.dat.h5").write_bytes(b"d")
    (work / "pipeline_state.json").write_text(json.dumps({"case_data_final": str(other / "b_final.dat.h5")}), encoding="utf-8")
    assert flowfield.find_case_data(work) == other / "b_final.cas.h5"   # the state wins, named by either file


def test_reading_in_its_own_process_without_a_solve(tmp_path):
    res = flowfield.extract_subprocess(tmp_path, log=lambda *_: None, timeout=120, results={"speed": {"V": np.float64(1.5)}, "_solver": object()},
                                       params={"gravity": 9.81})
    assert "no saved case and data" in res["skipped"]
    inp = json.loads((tmp_path / "post" / "flowfield_inputs.json").read_text(encoding="utf-8"))
    assert inp["results"] == {"speed": {"V": 1.5}} and inp["params"]["gravity"] == 9.81      # the session handle is not passed on


def test_a_flow_file_from_an_earlier_solve_is_not_shown(tmp_path):
    work = tmp_path / "run"
    sd = work / "solver"
    sd.mkdir(parents=True)
    cas, dat = sd / "a_final.cas.h5", sd / "a_final.dat.h5"
    cas.write_bytes(b"c")
    dat.write_bytes(b"d")
    flowfield.write(work, {"meta": {"streamlines": 0}, "sec_x": np.zeros(2)}, source=cas)
    f, why = flowfield.load_current(work)
    assert f is not None and why == ""
    t = dat.stat().st_mtime + 100.0
    os.utime(dat, (t, t))                                              # solved again (or continued) since
    f, why = flowfield.load_current(work)
    assert f is None and "earlier solve" in why
    assert all("earlier solve" in v["skipped"] for v in flow_views.make(work, {}, work / "post" / "views", log=lambda *_: None).values())
    flowfield.write(work, {"meta": {}, "sec_x": np.zeros(2)})          # no source recorded (an analytic test file): shown
    assert flowfield.load_current(work)[0] is not None


def test_flow_card_browses_the_planes(box, monkeypatch):
    pytest.importorskip("pyqtgraph")
    # offscreen for this test only: the GUI driver started by a later test needs the real display for its 3-D view
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from qtpy import QtWidgets

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from hullres_gui.flow_browser import FlowCard

    work, _r, _p, _d, f = box
    flowfield.write(work, f)
    card = FlowCard()
    card.set_work(work)
    assert "9 sections" in card.status.text() and "mirrored" in card.status.text()
    assert not card.read_btn.isEnabled()                               # no saved case and data in this folder
    for plane in ("section", "centre", "depth", "propeller"):
        card.plane.setCurrentIndex(card.plane.findData(plane))
        for j in range(card.colour.count()):
            card.colour.setCurrentIndex(j)
            v = card.values_shown()
            assert v and np.isfinite(v["values"]).any(), (plane, j, card.hover.text())
    # behind the stern the vorticity of the rotation, and the mirrored half turning the other way
    card.plane.setCurrentIndex(card.plane.findData("section"))
    card.where.setCurrentIndex(card.where.findData(7))
    card.colour.setCurrentIndex(card.colour.findData("wx"))
    v = card.values_shown()
    assert np.nanmedian(v["values"][:, v["x"] > 0.05]) == pytest.approx(2 * OMEGA * L / V, rel=0.03)
    assert np.nanmedian(v["values"][:, v["x"] < -0.05]) == pytest.approx(-2 * OMEGA * L / V, rel=0.03)
    assert v["vectors"] > 50
    card.arrows.setChecked(False)
    assert card.values_shown()["vectors"] == 0
    card.set_run_active(True)
    assert not card.read_btn.isEnabled()
    card.set_work(work.parent / "nothing")
    assert card.values_shown() == {} and not card.plane.isEnabled()


def test_cell_centres_are_the_mean_of_the_nodes():
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support as ns

    pts = vtk.vtkPoints()
    for z in (0.0, 1.0, 3.0):
        for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)):
            pts.InsertNextPoint(float(x), float(y), z)
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(pts)
    for base in (0, 4):
        grid.InsertNextCell(vtk.VTK_HEXAHEDRON, 8, list(range(base, base + 8)))
    fld = object.__new__(flowfield.VtkField)
    fld._ns = ns
    assert fld._node_mean_z(grid) == pytest.approx([0.5, 2.0])


@pytest.mark.skipif(not os.environ.get("HULLRES_FLOW_CASE"), reason="set HULLRES_FLOW_CASE to a Fluent *_final.cas.h5 to read one")
def test_reading_a_real_fluent_case():
    fld = flowfield.VtkField(os.environ["HULLRES_FLOW_CASE"])
    x0, x1, y0, y1, z0, z1 = fld.bounds
    assert fld.n_cells > 1000 and fld.water_vof and 900 < fld.rho_water < 1100
    # far ahead of the hull, below the surface: free stream, water, and no pressure of the flow left once the head is off
    P = np.array([[x0 + 0.08 * (x1 - x0), y0 + 0.5 * (y1 - y0), 0.3 * z0]])
    s = fld.sample(P)
    q = 0.5 * fld.rho_water * float(s["u"][0]) ** 2
    assert s["vof"][0] > 0.99 and abs(float(s["pdyn"][0])) / q < 0.1
    assert fld.cell_values(P)["cell"][0] >= 0

def test_the_wheel_scrolls_the_page_until_the_plot_is_clicked(box, monkeypatch):
    pytest.importorskip("pyqtgraph")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from qtpy import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from hullres_gui.flow_browser import FlowCard
    from hullres_gui.widgets import ScrollPanel, WheelGuard

    work, _r, _p, _d, f = box
    flowfield.write(work, f)
    page = ScrollPanel()
    page.add(QtWidgets.QLabel("filler\n" * 40))
    card = FlowCard()
    page.add(card)
    page.add(QtWidgets.QLabel("filler\n" * 40))
    page.finish()
    page.resize(900, 600)
    page.show()
    card.set_work(work)
    WheelGuard(page).install(page)
    page.ensureWidgetVisible(card.plot)
    for _ in range(5):
        app.processEvents()

    def wheel(w):
        vp = w.viewport() if hasattr(w, "viewport") else w
        pos = QtCore.QPointF(vp.width() / 2, vp.height() / 2)
        QtWidgets.QApplication.sendEvent(vp, QtGui.QWheelEvent(pos, vp.mapToGlobal(pos.toPoint()).toPointF(), QtCore.QPoint(0, 0),
                                                               QtCore.QPoint(0, -120), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                                                               QtCore.Qt.NoScrollPhase, False))
        for _ in range(5):
            app.processEvents()

    vb, bar = card.plot.getPlotItem().getViewBox(), page.verticalScrollBar()
    r0, s0 = vb.viewRange(), bar.value()
    wheel(card.plot)
    assert vb.viewRange() == r0 and bar.value() != s0                  # not clicked: the page scrolls, the plot stays
    i0 = card.where.currentIndex()
    wheel(card.where)
    assert card.where.currentIndex() == i0
    card.plot.setFocus()
    app.processEvents()
    wheel(card.plot)
    assert vb.viewRange() != r0                                        # clicked: the wheel zooms the plot
    page.close()


def test_the_streamlines_and_a_planes_arrows_go_to_the_3d_view(box, monkeypatch):
    """The pending item of 0.9.0: the flow field's streamlines and a section's in-plane arrows drawn in the 3-D view,
    from the flow card's toggles; mirrored for a half model; the other planes offer no arrows."""
    pytest.importorskip("pyqtgraph")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from qtpy import QtWidgets

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import pyvista as pv

    from hullres_gui import flow_browser as fb
    from hullres_gui.viewport import Viewport

    work, _r, _p, _d, f = box
    flowfield.write(work, f)
    card = fb.FlowCard()
    got = {"sl": [], "vec": []}
    card.requestStreamlines3d.connect(lambda d: got["sl"].append(d))
    card.requestVectors3d.connect(lambda d: got["vec"].append(d))
    card.set_work(work)
    assert card.sl3d.isEnabled() and got["sl"][-1] is None                   # not ticked: nothing drawn
    card.sl3d.setChecked(True)
    sl = got["sl"][-1]
    assert sl["lines"] == len(f["sl_offsets"]) - 1 and sl["mirror"] and len(sl["u"]) == len(sl["points"])
    card.plane.setCurrentIndex(card.plane.findData("section"))
    card.vec3d.setChecked(True)
    v = got["vec"][-1]
    i = int(card.where.currentData())
    assert v["plane"] == "section" and v["index"] == i and np.allclose(v["points"][:, 0], float(f["sec_x"][i]))
    assert (v["points"][:, 1] < 0).any() and (v["points"][:, 1] > 0).any()   # the computed half and its mirror
    assert np.allclose(v["vectors"][:, 0], 0.0) and np.isfinite(v["vectors"]).all()
    card.where.setCurrentIndex(card.where.findData(i - 1))                   # another section: the arrows follow
    assert got["vec"][-1]["index"] == i - 1
    card.plane.setCurrentIndex(card.plane.findData("centre"))                # no arrows on the centre plane
    assert got["vec"][-1] is None and not card.vec3d.isEnabled()
    card.reset_3d()
    assert not card.sl3d.isChecked() and not card.vec3d.isChecked()
    # the drawing itself, on an off-screen plotter
    class _V:
        plotter = pv.Plotter(off_screen=True)

        def render(self):
            pass
    view = _V()
    for name in ("show_flow_streamlines", "clear_flow_streamlines", "show_flow_vectors", "clear_flow_vectors"):
        setattr(view, name, getattr(Viewport, name).__get__(view))
    off = np.array([1.0, 0.0, 0.5])
    info = view.show_flow_streamlines(sl, off)
    assert info["lines"] == 2 * sl["lines"] and view._sl_actor is not None
    vv = fb.plane_vectors_3d(f, "section", 5)
    assert view.show_flow_vectors(vv, off)["arrows"] == len(vv["points"]) and view._vec_actor is not None
    view.clear_flow_streamlines()
    view.clear_flow_vectors()
    assert view._sl_actor is None and view._vec_actor is None
    assert view.show_flow_streamlines(None, off) is None
    view.plotter.close()
