"""Centre of gravity and stability against the closed-form box hull, the moments about the CG and the
attitude of the free hull, and the views on the geometry from a synthetic post-stage export."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from hullres import cfd_views  # noqa: E402
from hullres import hydrostatics as hydro  # noqa: E402
from hullres import stability as stb  # noqa: E402

RHO, G = 1000.0, 9.81
L, B, T, D = 4.0, 1.0, 0.4, 1.0            # box: length, beam, draught, depth (keel to deck)


def _box_cfd():
    """Closed box hull in the CFD frame: midship at x = 0, still water at z = 0, keel at z = -T."""
    m = trimesh.creation.box(extents=[L, B, D])
    m.apply_translation([0.0, 0.0, D / 2 - T])
    return m


def _box_hyd():
    m = _box_cfd()
    return hydro.hydrostatics_at(m, 0.0, RHO, G).as_dict()


def test_box_hydrostatics_closed_form():
    h = _box_hyd()
    assert h["VOLM"] == pytest.approx(L * B * T, rel=1e-6)
    assert h["VCB"] == pytest.approx(T / 2, rel=1e-6)                       # KB
    assert h["BMT"] == pytest.approx(B ** 2 / (12 * T), rel=1e-6)
    assert h["BML"] == pytest.approx(L ** 2 / (12 * T), rel=1e-6)
    assert h["CB"] == pytest.approx(1.0, rel=1e-6)


def test_static_stability_gm_trim_and_warnings():
    h = _box_hyd()
    kg = 0.30                                   # KM_T = 0.408 m: GM_T = 0.108 m, stable
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg, "lcg": 0.02}}), h)
    st = stb.static_stability(h, cg)
    gm_t = T / 2 + B ** 2 / (12 * T) - kg
    gm_l = T / 2 + L ** 2 / (12 * T) - kg
    assert st["GM_T"] == pytest.approx(gm_t, rel=1e-6)
    assert st["GM_L"] == pytest.approx(gm_l, rel=1e-6)
    # LCG 0.02 m forward of the LCB: the hull trims bow down by atan(0.02 / GM_L)
    assert st["static_trim_deg"] == pytest.approx(math.degrees(math.atan2(0.02, gm_l)), rel=1e-6)
    assert any("trims a further" in w for w in st["warnings"])
    # a CG above the metacentre: not stable upright
    st2 = stb.static_stability(h, stb.centre_of_gravity(stb.inputs({"stability": {"kg": 0.9}}), h))
    assert st2["GM_T"] < 0 and any("not stable upright" in w for w in st2["warnings"])
    # CFD frame of the CG: x = -LCG, z = KG - T
    assert cg["x_cfd"] == pytest.approx(-0.02) and cg["z_cfd"] == pytest.approx(kg - T)
    assert stb.moment_centre(cg) == pytest.approx([-0.02, 0.0, kg - T])


def test_inputs_defaults_and_nulls():
    inp = stb.inputs({"stability": {"lcg": "null", "kg": None, "tcg": None, "tow_height": "auto"}})
    assert inp["lcg"] is None and inp["kg"] is None and inp["tcg"] == 0.0 and inp["tow_height"] is None
    assert stb.inputs({})["gz_max_deg"] == 90.0
    h = _box_hyd()
    cg = stb.centre_of_gravity(inp, h)
    assert cg["lcg"] == pytest.approx(h["LCB"]) and cg["z_cfd"] is None
    assert stb.moment_centre(cg)[2] == 0.0                                  # on the still waterline without a KG


def test_gz_wall_sided_box():
    """Wall-sided formula GZ = sin(phi) (GM + BM tan^2(phi) / 2) while neither the deck edge nor the
    bilge leaves the wall-sided band (tan(phi) < 2 (D - T) / B and < 2 T / B)."""
    h = _box_hyd()
    kg = 0.30                                   # KM_T = 0.408 m: GM_T = 0.108 m, stable
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg}}), h)
    gz = stb.gz_curve(_box_cfd(), h, cg, max_deg=30.0, step_deg=10.0)
    bm, gm = B ** 2 / (12 * T), T / 2 + B ** 2 / (12 * T) - kg
    for a, g in zip(gz["angles_deg"], gz["GZ"]):
        phi = math.radians(a)
        assert g == pytest.approx(math.sin(phi) * (gm + 0.5 * bm * math.tan(phi) ** 2), abs=2e-5)
    assert gz["GM_T_from_curve"] == pytest.approx(gm, rel=1e-3)
    assert gz["KM_T_from_curve"] == pytest.approx(T / 2 + bm, rel=1e-3)
    # this box's bilge leaves the water first (tan(phi) = 2 T / B = 0.8 < 2 (D - T) / B = 1.2): from then on the
    # immersed section is a triangle of area B T with legs a and a tan(phi), so the deck edge goes under
    # when a tan(phi) = D, i.e. tan(phi) = D^2 / (2 B T)
    assert 2 * T / B < 2 * (D - T) / B
    full = stb.gz_curve(_box_cfd(), h, cg, max_deg=70.0, step_deg=5.0)
    assert full["deck_edge_immersion_deg"] == pytest.approx(math.degrees(math.atan(D ** 2 / (2 * B * T))), abs=0.1)
    assert full["area_0_30"] > 0 and full["area_0_40"] > full["area_0_30"]


def test_compute_and_markdown_without_kg():
    h = _box_hyd()
    out = stb.compute({"stability": {"kg": None}}, h, _box_cfd(), RHO, G, log=lambda *_: None)
    assert out["gz"]["uses"] == "KN" and "GZ" not in out["gz"]
    md = stb.markdown(h, out)
    assert "KN [m]" in md and "GM_T" not in md.split("|")[2]


def test_moments_transfer_and_attitude():
    h = dict(_box_hyd(), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    kg = 0.30                                   # KM_T = 0.408 m: GM_T = 0.108 m, stable
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg}}), h)
    st = stb.static_stability(h, cg)
    buoy = RHO * G * h["VOLM"]
    # 1) buoyancy alone (the hull at rest): no hydrodynamic force, no attitude change
    zb = h["VCB"] - T
    F = [0.0, 0.0, buoy]
    M0 = list(np.cross([-h["LCB"], 0.0, zb], F))                          # its moment about the origin
    r = stb.cfd_moments(F, M0, h, cg, st, RHO, G, 1.0, 2.0, False)
    assert r["F_hydrodynamic"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert r["attitude"]["sinkage_m"] == pytest.approx(0.0, abs=1e-12) and r["attitude"]["trim_deg"] == pytest.approx(0.0, abs=1e-9)
    # 2) a downward hydrodynamic force at the LCF: parallel sinkage F / (rho g A_WP), no trim
    dF = -500.0
    F = [0.0, 0.0, buoy + dF]
    M0 = list(np.cross([-h["LCB"], 0.0, zb], [0.0, 0.0, buoy]) + np.cross([-h["LCF"], 0.0, 0.0], [0.0, 0.0, dF]))
    a = stb.cfd_moments(F, M0, h, cg, st, RHO, G, 1.0, 2.0, False)["attitude"]
    assert a["sinkage_m"] == pytest.approx(-dF / (RHO * G * h["AWP"]), rel=1e-9)
    assert a["trim_deg"] == pytest.approx(0.0, abs=1e-9)
    # 3) a resistance acting below the CG with the tow force through the CG: a bow-down couple
    R, zr = 20.0, -0.3
    F = [R, 0.0, buoy]
    M0 = list(np.cross([-h["LCB"], 0.0, zb], [0.0, 0.0, buoy]) + np.cross([0.0, 0.0, zr], [R, 0.0, 0.0]))
    r = stb.cfd_moments(F, M0, h, cg, st, RHO, G, 1.0, 2.0, False)
    zg = kg - T
    assert r["M_hydrodynamic_about_cg"][1] == pytest.approx((zr - zg) * R, rel=1e-9)
    assert r["M_tow_about_cg"][1] == pytest.approx(0.0, abs=1e-12)
    theta_up = (zr - zg) * R / (RHO * G * h["VOLM"] * st["GM_L"])
    assert r["attitude"]["trim_deg"] == pytest.approx(-math.degrees(theta_up), rel=1e-9)
    # the same with the tow force on the still waterline: the couple's arm is the drag height itself
    cg_wl = dict(cg, tow_height=T, z_tow_cfd=0.0)
    r2 = stb.cfd_moments(F, M0, h, cg_wl, st, RHO, G, 1.0, 2.0, False)
    assert r2["M_trim_about_cg"] == pytest.approx((zr - zg) * R - (0.0 - zg) * R, rel=1e-9)
    # 4) a full domain: a roll moment heels the hull by -M_x / (rho g V GM_T), starboard down positive
    Mx = 5.0
    r3 = stb.cfd_moments([0.0, 0.0, buoy], [Mx, -h["LCB"] * 0.0, 0.0], h, cg, st, RHO, G, 1.0, 2.0, True)
    assert r3["attitude"]["heel_deg"] == pytest.approx(-math.degrees(Mx / (RHO * G * h["VOLM"] * st["GM_T"])), rel=1e-6)


# ------------------------------------------------------------------------------------------
# views on the geometry from a synthetic export
# ------------------------------------------------------------------------------------------
def _half_box_surface(n: int = 3):
    """The y >= 0 half of a box hull (no centre-plane face), subdivided; CFD frame."""
    m = _box_cfd()
    for _ in range(n):
        m = m.subdivide()
    keep = m.triangles_center[:, 1] > 1e-9
    m.update_faces(keep)
    m.remove_unreferenced_vertices()
    return m


def _export(work: Path, rho=998.2, V=1.5, g=9.81):
    post = work / "post"
    post.mkdir(parents=True)
    (work / "hydro").mkdir()
    m = _half_box_surface()
    v = np.asarray(m.vertices, dtype=float)
    t = np.asarray(m.faces, dtype=np.int64)
    q = 0.5 * rho * V * V
    xi = 2 * v[:, 0] / L                                                  # -1 bow .. +1 stern
    p_dyn = q * (0.4 * np.exp(-((xi + 1) / 0.15) ** 2) - 0.15 * np.exp(-(xi / 0.5) ** 2) + 0.2 * np.exp(-((xi - 1) / 0.15) ** 2))
    wet = v[:, 2] <= 0.0
    p = np.where(wet, rho * g * np.clip(-v[:, 2], 0, None) + p_dyn, 0.0)
    cp = np.where(wet, p_dyn / q, 0.0)
    tri = v[t]
    cen = tri.mean(axis=1)
    area = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    pf = np.interp(cen[:, 0], np.sort(v[:, 0]), p[np.argsort(v[:, 0])])   # face pressure (smooth enough for the test)
    pf = np.where(cen[:, 2] <= 0, rho * g * np.clip(-cen[:, 2], 0, None) + q * (0.4 * np.exp(-((2 * cen[:, 0] / L + 1) / 0.15) ** 2)
                  - 0.15 * np.exp(-((2 * cen[:, 0] / L) / 0.5) ** 2) + 0.2 * np.exp(-((2 * cen[:, 0] / L - 1) / 0.15) ** 2)), 0.0)
    tau = np.zeros((len(t), 3))
    side = np.abs(area[:, 1]) > 0.5 * np.linalg.norm(area, axis=1)
    tau[side & (cen[:, 2] <= 0), 0] = 0.004 * q                            # friction towards +x on the wetted sides
    tau[side & (cen[:, 2] <= 0), 2] = -0.0004 * q * np.sign(cen[side & (cen[:, 2] <= 0), 0] + 1e-9)
    fp = float(np.sum(pf * area[:, 0]))
    fv = float(np.sum(tau[:, 0] * np.linalg.norm(area, axis=1)))
    # free surface: a flat sheet with a Kelvin-like ripple, minus the hull's waterplane
    gx, gy = np.meshgrid(np.linspace(-1.5 * L, 2.5 * L, 120), np.linspace(0.0, 1.2 * L, 60))
    zf = 0.01 * np.sin(2 * np.pi * gx / (2 * np.pi * V * V / g)) * np.exp(-gy / L)
    fs = np.column_stack([gx.ravel(), gy.ravel(), zf.ravel()])
    fs = fs[~((np.abs(fs[:, 0]) < L / 2) & (fs[:, 1] < B / 2))]
    # mid-draught plane and the propeller plane
    hx, hy = np.meshgrid(np.linspace(-L, 2 * L, 90), np.linspace(0.0, L, 40))
    hp = np.column_stack([hx.ravel(), hy.ravel(), np.full(hx.size, -T / 2)])
    hp = hp[~((np.abs(hp[:, 0]) < L / 2) & (hp[:, 1] < B / 2))]
    u = 1.0 - 0.3 * np.exp(-((hp[:, 1]) / 0.3) ** 2) * (hp[:, 0] > L / 2)
    py, pz = np.meshgrid(np.linspace(0.0, 0.6, 30), np.linspace(-0.6, 0.1, 30))
    pp = np.column_stack([np.full(py.size, L / 2 + 0.05), py.ravel(), pz.ravel()])
    pu = 1.0 - 0.5 * np.exp(-(pp[:, 1] / 0.2) ** 2)
    pvof = (pp[:, 2] <= 0.0).astype(float)
    np.savez_compressed(post / "surfaces_3d.npz", hull_vertices=v.astype(np.float32), hull_triangles=t.astype(np.int32),
                        hull_cp=cp.astype(np.float32), hull_pressure=p.astype(np.float32), hull_vof=wet.astype(np.float32),
                        hull_wall_shear=np.interp(v[:, 0], [-L / 2, L / 2], [0.006 * q, 0.003 * q]).astype(np.float32) * wet,
                        hull_face_centroid=cen.astype(np.float32), hull_face_area_vec=area.astype(np.float32),
                        hull_face_pressure=pf.astype(np.float32), hull_face_vof=(cen[:, 2] <= 0).astype(np.float32),
                        hull_face_wss=tau.astype(np.float32), fs_vertices=fs.astype(np.float32),
                        hplane_points=hp.astype(np.float32), hplane_u_over_v=u.astype(np.float32), hplane_v_over_v=np.zeros(len(hp), np.float32),
                        hplane_vof=np.ones(len(hp), np.float32), plane_points=pp.astype(np.float32), plane_u_over_v=pu.astype(np.float32),
                        plane_vof=pvof.astype(np.float32),
                        meta=np.array(json.dumps({"half_model": True, "V": V, "rho": rho, "L": L, "hplane_z": -T / 2})))
    prof = np.column_stack([np.linspace(-L / 2, L / 2, 50), np.linspace(-0.5, 0.5, 50), 0.01 * np.cos(np.linspace(0, 3 * np.pi, 50)), np.zeros(50)])
    np.savetxt(post / "wave_profile_hull.csv", prof, delimiter=",", header="x_m,x_over_L,z_m,z_over_L", comments="")
    h = dict(_box_hyd(), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    results = {"hydrostatics": h, "speed": {"V": V}, "fluids": {"water": {"rho": rho}}, "symmetry": {"domain": "half", "force_factor": 2.0},
               "fluent": {"F_pressure_model": [fp, 0.0, 0.0], "F_viscous_model": [fv, 0.0, 0.0]},
               "nominal_wake": {"disk": {"x": L / 2 + 0.05, "y": 0.0, "z": -0.25, "diameter": 0.3, "hub_diameter": 0.05}}}
    params = {"hydrostatics": h, "speed": {"V": V}, "fluids": {"water": {"rho": rho}}, "gravity": g}
    return results, params, fp, fv


def test_views_from_synthetic_export(tmp_path):
    work = tmp_path / "run"
    results, params, fp, fv = _export(work)
    views = cfd_views.make_all(work, results, params, log=lambda *_: None, render=False)
    for key in ("hull_cp", "hull_friction", "resistance_x", "wave_plan", "wave_cuts", "flow_mid", "wake_plane"):
        assert views[key].get("png"), (key, views[key])
        assert Path(views[key]["png"]).is_file()
    # the face integrals reproduce the forces they were built from (the normals' orientation is found from them)
    assert views["resistance_x"]["ratio_pressure"] == pytest.approx(1.0, rel=1e-6)
    assert views["resistance_x"]["ratio_friction"] == pytest.approx(1.0, rel=1e-6)
    assert json.loads((work / "post" / "views" / "views.json").read_text(encoding="utf-8"))["hull_cp"]["png"]
    assert set(cfd_views.available(work)) >= {"hull_cp", "wave_plan", "wake_plane"}
    # the distribution integrates to the hydrodynamic pressure resistance of the whole ship
    d = cfd_views.load(work, results, params)
    r = cfd_views.compute_resistance(d)
    assert r["R_f"] == pytest.approx(2 * fv, rel=1e-5)          # float32 export
    assert np.sum(r["df"]) * r["dx"] == pytest.approx(2 * fv, rel=1e-5)


def test_plotly_views_and_missing_data(tmp_path):
    from hullres.report_html import _layout

    work = tmp_path / "run"
    results, params, _fp, _fv = _export(work)
    d = cfd_views.load(work, results, params)
    figs = cfd_views.plotly_views(d, _layout)
    for key in ("hull_cp", "hull_friction", "resistance_x", "wave_plan", "wave_cuts", "flow_mid", "wake_plane"):
        f = figs[key]
        assert f and f.get("data") and "error" not in f, (key, f)
        json.dumps(f)                                                       # serialisable for the page
    # an export without face data or planes: those views are skipped with a reason, the rest still drawn
    z = dict(np.load(work / "post" / "surfaces_3d.npz"))
    for k in [k for k in z if k.startswith(("hull_face", "hplane"))]:
        z.pop(k)
    np.savez_compressed(work / "post" / "surfaces_3d.npz", **z)
    views = cfd_views.make_all(work, results, params, log=lambda *_: None, render=False)
    assert "skipped" in views["resistance_x"] and "skipped" in views["flow_mid"]
    assert views["hull_cp"].get("png") and views["wave_plan"].get("png")
    assert cfd_views.make_all(tmp_path / "nothing", log=lambda *_: None, render=False) == {}


def test_nice_numbers():
    assert cfd_views._nice(0.0334) == pytest.approx(0.04)
    assert cfd_views._nice(0.2) == pytest.approx(0.2)
    assert cfd_views._nice(7.1) == pytest.approx(8.0)


def test_the_girth_cp_and_the_separation_map(tmp_path):
    """0.19.0 (the pending item of the 0.9.0 plan): C_p along the girth station by station, and the axial skin friction
    with the reversed flow marked, from the exported surfaces; on the half box the wetted girth is B/2 + T."""
    from hullres import hull_maps

    work = tmp_path / "run"
    results, params, _fp, _fv = _export(work)
    views = cfd_views.make_all(work, results, params, log=lambda *_: None, render=False)
    for key in ("girth_cp", "separation_map"):
        assert views[key].get("png") and Path(views[key]["png"]).is_file(), (key, views[key])
        assert (work / "post" / "views" / f"{key}.csv").is_file() or any((work / "post" / "views").glob(f"{key}*.csv"))
    d = cfd_views.load(work, results, params)
    v = np.asarray(d["hull_vertices"], dtype=float)
    B2, T = float(v[:, 1].max()), float(-v[:, 2].min())
    g = hull_maps.compute_girth_cp(d)
    assert len(g["stations"]) == len(hull_maps.STATIONS)
    for s in g["stations"][1:-1]:                                  # away from the box's end faces
        assert s["girth"] == pytest.approx(B2 + T, rel=0.03) and s["s_over_S"][0] == 0.0 and s["s_over_S"][-1] == 1.0
        assert np.all(np.diff(s["s"]) >= 0)
    sep = hull_maps.compute_separation(d)
    assert sep["reversed_fraction"] == 0.0                          # the synthetic friction goes aft everywhere
    tau = np.asarray(d["hull_face_wss"], dtype=float).copy()
    c = np.asarray(d["hull_face_centroid"], dtype=float)
    aft = (c[:, 0] > 0.4 * float(d["L"])) & (np.abs(tau[:, 0]) > 0)
    tau[aft, 0] *= -1.0                                             # the flow reversed on the aft tenth of the sides
    d2 = dict(d, hull_face_wss=tau)
    sep2 = hull_maps.compute_separation(d2)
    assert sep2["reversed_fraction"] > 0 and sep2["reversed_x_over_L"][0] >= 0.89 and sep2["reversed_side_fraction"] > 0
    cap = hull_maps.png_separation(d2, tmp_path)["caption"]
    assert "Reversed flow" in cap and "on the side" in cap
