"""Checks for the findings of the review of the views / stability / moments work: physical signs,
closed-form values and the frames, so that a sign or frame error cannot pass."""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from hullres import cfd_views  # noqa: E402
from hullres import hydrostatics as hydro  # noqa: E402
from hullres import stability as stb  # noqa: E402

RHO, G = 1000.0, 9.81
L, B, T, D = 4.0, 1.0, 0.4, 1.0


def _box(shift=(0.0, 0.0, 0.0)):
    m = trimesh.creation.box(extents=[L, B, D])
    m.apply_translation([shift[0], shift[1], D / 2 - T + shift[2]])
    return m


def _hyd(mesh, z_wl=0.0):
    return hydro.hydrostatics_at(mesh, z_wl, RHO, G).as_dict()


def test_drag_below_the_cg_trims_the_bow_down():
    """A resistance acting below the CG, the tow force through the CG: the couple pitches the bow down."""
    h = dict(_hyd(_box()), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": 0.30}}), h)
    st = stb.static_stability(h, cg)
    buoy = RHO * G * h["VOLM"]
    R, z_drag = 30.0, -0.30                                  # below the CG at z = 0.30 - 0.40 = -0.10
    F = [R, 0.0, buoy]
    M0 = list(np.cross([0.0, 0.0, z_drag], [R, 0.0, 0.0]))   # the buoyancy acts on the centre line at x = 0: no moment
    a = stb.cfd_moments(F, M0, h, cg, st, RHO, G, 1.0, 2.0, False)["attitude"]
    assert a["trim_deg"] > 0.0 and a["sinkage_fp_m"] > a["sinkage_ap_m"]
    # the same drag above the CG pitches the bow up
    M0 = list(np.cross([0.0, 0.0, +0.05], [R, 0.0, 0.0]))
    assert stb.cfd_moments(F, M0, h, cg, st, RHO, G, 1.0, 2.0, False)["attitude"]["trim_deg"] < 0.0


def test_still_water_load_of_the_faces_is_removed_exactly():
    h = dict(_hyd(_box()), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": 0.30}}), h)
    st = stb.static_stability(h, cg)
    # a still-water load slightly off the hydrostatics (another tessellation): at rest the hull feels exactly it
    Fsw = np.array([0.0, 0.0, 0.999 * RHO * G * h["VOLM"]])
    Msw = np.array([0.0, 0.37, 0.0])
    r = stb.cfd_moments(Fsw, Msw, h, cg, st, RHO, G, 1.0, 2.0, False, still_water={"F": Fsw.tolist(), "M_origin": Msw.tolist()})
    assert np.allclose(r["F_hydrodynamic"], 0.0, atol=1e-9) and np.allclose(r["M_hydrodynamic_about_cg"], 0.0, atol=1e-9)
    assert r["attitude"]["sinkage_m"] == pytest.approx(0.0, abs=1e-12) and "faces" in r["still_water_source"]
    # with the hydrostatics' buoyancy instead, the 0.1 % difference would show as a hydrodynamic load
    r2 = stb.cfd_moments(Fsw, Msw, h, cg, st, RHO, G, 1.0, 2.0, False)
    assert abs(r2["F_hydrodynamic"][2]) > 1.0


def test_without_kg_the_reference_is_the_waterline_point_of_the_monitor():
    h = dict(_hyd(_box()), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": None, "tow_height": 0.25}}), h)
    assert cg["z_cfd"] is None and stb.moment_centre(cg)[2] == 0.0
    st = stb.static_stability(h, cg)
    R = 10.0
    r = stb.cfd_moments([R, 0.0, RHO * G * h["VOLM"]], [0.0, 0.0, 0.0], h, cg, st, RHO, G, 1.0, 2.0, False)
    assert r["reference_point_cfd"][2] == 0.0 and r["about_cg"] is False and "KG not given" in r["reference"]
    assert r["M_tow_about_cg"][1] == pytest.approx(-(0.25 - T - 0.0) * R)    # tow at 0.25 m above the keel, reference on the waterline


def test_heel_sign_full_domain():
    h = dict(_hyd(_box()), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": 0.30}}), h)
    st = stb.static_stability(h, cg)
    # a positive roll moment about +x (aft) lifts the starboard side: the hull heels to port, i.e. negative starboard-down heel
    r = stb.cfd_moments([0.0, 0.0, RHO * G * h["VOLM"]], [5.0, 0.0, 0.0], h, cg, st, RHO, G, 1.0, 2.0, True)
    assert r["attitude"]["heel_deg"] < 0.0


def test_trimmed_hull_keeps_the_ship_fixed_cg():
    """KG is measured from the level keel: at 1 deg trim GM_T stays close to the level value instead of
    picking up the trimmed hull's lowest corner."""
    kg = 0.30
    level = _box()
    h0 = _hyd(level)
    gm_level = stb.static_stability(h0, stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg}}), h0))["GM_T"]
    pivot = 0.5 * (level.bounds[0] + level.bounds[1])
    R = hydro.attitude_matrix(1.0, 0.0, 0.0)
    m = level.copy()
    M4 = np.eye(4)
    M4[:3, :3] = R
    m.apply_transform(trimesh.transformations.translation_matrix(pivot) @ M4 @ trimesh.transformations.translation_matrix(-pivot))
    z = hydro.find_waterline(m, volume_m3=h0["VOLM"])
    h = _hyd(m, z)
    adj = {"attitude_matrix_3x3": R.tolist(), "pivot_rotated_model_frame": pivot.tolist(), "translate": [-h["x_mid"], 0.0, -z],
           "level_keel_z": float(level.bounds[0, 2]), "level_mid_x": 0.0}
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg}}), h, adj)
    gm = stb.static_stability(h, cg)["GM_T"]
    naive = stb.static_stability(h, stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg}}), h))["GM_T"]
    assert gm == pytest.approx(gm_level, rel=0.03)
    assert abs(naive - gm_level) > 3 * abs(gm - gm_level)          # the as-floating reading of KG is far off


def test_deck_edge_follows_the_sheer():
    """A box whose deck rises towards the ends: the deck edge goes under first at midship."""
    m = trimesh.creation.box(extents=[L, B, D])
    m = m.subdivide().subdivide().subdivide()
    v = np.array(m.vertices)
    top = v[:, 2] > 0.49 * D
    v[top, 2] += 0.3 * (2.0 * v[top, 0] / L) ** 2                  # sheer: +0.3 m at the ends
    m = trimesh.Trimesh(v, m.faces, process=True)
    m.apply_translation([0.0, 0.0, D / 2 - T])
    h = _hyd(m)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": 0.3}}), h)
    gz = stb.gz_curve(m, h, cg, max_deg=70.0, step_deg=2.5)
    a_mid = math.degrees(math.atan(D ** 2 / (2 * B * T)))          # the midship section is the box's: triangle regime after the bilge
    assert gz["deck_edge_immersion_deg"] == pytest.approx(a_mid, abs=2.0)


def test_gz_areas_exact_and_gm_check_without_tcg():
    kg, tcg = 0.30, 0.02
    m = _box()
    h = _hyd(m)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg, "tcg": tcg}}), h)
    gz = stb.gz_curve(m, h, cg, max_deg=40.0, step_deg=2.5)
    bm, gm = B ** 2 / (12 * T), T / 2 + B ** 2 / (12 * T) - kg
    phi = np.radians(np.linspace(0.0, 30.0, 3001))
    trap = getattr(np, "trapezoid", None) or np.trapz
    exact = trap(np.sin(phi) * (gm + 0.5 * bm * np.tan(phi) ** 2) - tcg * np.cos(phi), phi)
    assert gz["area_0_30"] == pytest.approx(exact, rel=2e-4)
    assert gz["GM_T_from_curve"] == pytest.approx(gm, rel=1e-3)     # GM does not contain TCG


def test_current_recomputes_from_a_sweep_point_folder(tmp_path):
    run = tmp_path / "run"
    (run / "hydro").mkdir(parents=True)
    m = _box()
    m.export(str(run / "hydro" / "hull_cfd_frame_full.stl"))
    h = _hyd(m)
    params = {"hydrostatics": h, "fluids": {"water": {"rho": RHO}}, "gravity": G,
              "stability": stb.compute({"stability": {"kg": 0.25}}, h, None, RHO, G, log=lambda *_: None)}
    point = run / "sweep" / "point_01"
    point.mkdir(parents=True)
    out = stb.current({"stability": {"kg": 0.30, "gz_max_deg": 30, "gz_step_deg": 10}}, params, point, log=lambda *_: None)
    assert out["cg"]["kg"] == 0.30 and out.get("gz", {}).get("angles_deg")


def _views_folder(tmp_path, x_mid_model):
    """A tiny export in the CFD frame whose hydrostatics are in a model frame offset by x_mid_model."""
    try:
        from test_stability_views import _export            # pytest puts tests/ on the path
    except ImportError:
        from tests.test_stability_views import _export

    work = tmp_path / "run"
    results, params, _fp, _fv = _export(work)
    for blk in (results["hydrostatics"], params["hydrostatics"]):
        blk.update({"x_mid": x_mid_model, "x_bow": x_mid_model - L / 2, "x_stern": x_mid_model + L / 2})
    return work, results, params


def test_views_use_cfd_frame_extents(tmp_path):
    work, results, params = _views_folder(tmp_path, 12.5)
    d = cfd_views.load(work, results, params)
    assert d["x_bow"] == pytest.approx(-L / 2) and d["x_stern"] == pytest.approx(L / 2)
    r = cfd_views.compute_resistance(d)
    assert r["x"][0] > -L / 2 and r["x"][-1] < L / 2                   # the distribution lies on the hull
    assert abs(r["R_f"] - 2 * results["fluent"]["F_viscous_model"][0]) < 1e-3 * abs(r["R_f"])


def test_html_moments_wording_without_kg(tmp_path):
    from hullres.report_html import HtmlReportBuilder

    work = tmp_path / "w"
    (work / "post").mkdir(parents=True)
    h = dict(_hyd(_box()), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": None}}), h)
    st = stb.static_stability(h, cg)
    mom = stb.cfd_moments([5.0, 0.0, RHO * G * h["VOLM"]], [0.0, 0.1, 0.0], h, cg, st, RHO, G, 1.0, 2.0, False)
    att = mom.pop("attitude")
    (work / "post" / "resistance_results.json").write_text(json.dumps({"moments_cg": mom, "attitude_estimate": att, "symmetry": {"domain": "half"}}),
                                                          encoding="utf-8")
    html = HtmlReportBuilder({"project_name": "t", "report": {}}, work, work / "r.html").moments_section()
    assert "about the reference point" in html and "about the CG" not in html and "KG not given" in html


def test_pdf_figure_of_a_missing_file_is_a_list(tmp_path):
    pytest.importorskip("reportlab")
    from hullres.report_pdf import ReportBuilder

    rb = ReportBuilder({"project_name": "t", "report": {}}, tmp_path, tmp_path / "r.pdf")
    items = []
    items += rb.figure(tmp_path / "no_such_figure.png", 100, "caption")      # used to raise: 'Spacer' object is not iterable
    assert len(items) == 1


def test_render_subprocess_reports_a_reason(tmp_path):
    pytest.importorskip("pyvista")
    out = cfd_views.render_subprocess(tmp_path / "empty", log=lambda *_: None, timeout=240)
    assert set(out) == {"render_above", "render_hull"} and all("skipped" in v for v in out.values())
