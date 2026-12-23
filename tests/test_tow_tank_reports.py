"""0.10.1: the fastest flow in the domain, the sinkage and trim at every iteration, the moving mean and the new charts,
the free surface over the wave profile, the hydrostatics picture, the y+ scene and the PowerPoint deck."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from hullres import cfd_views, hydro_figure, sanity, scene_words  # noqa: E402
from hullres import post_pyfluent as post  # noqa: E402
from hullres import stability as stb  # noqa: E402
from test_stability_views import B, G, L, RHO, T, _box_cfd, _box_hyd, _export  # noqa: E402


def _box_case(kg=0.30):
    h = dict(_box_hyd(), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    cg = stb.centre_of_gravity(stb.inputs({"stability": {"kg": kg}}), h)
    return h, cg, stb.static_stability(h, cg)


def test_attitude_history_follows_the_loads_and_ends_on_the_estimate():
    h, cg, st = _box_case()
    ref = {"area": 2.0, "density": RHO, "velocity": 1.5, "length": L}
    q, ff = 0.5 * RHO * 1.5 ** 2, 2.0
    att = {"sinkage_m": 0.010, "trim_deg": 0.10}
    n = 5
    hist = {"iteration": np.arange(1, n + 1, dtype=float), "cz_vertical": np.full(n, 0.20), "cm_pitch": np.full(n, 0.01),
            "rt_drag_force": np.full(n, 12.0)}
    hist["cz_vertical"][0] += 0.01                       # more lift at the first iteration: less sinkage, no trim (LCF at the CG)
    hist["cm_pitch"][1] += 0.001                          # more bow-up moment at the second: less trim, no sinkage at the LCF
    a = stb.attitude_history(hist, att, h, cg, st, RHO, G, ref, ff)
    assert a["sinkage_m"][-1] == pytest.approx(0.010) and a["trim_deg"][-1] == pytest.approx(0.10)
    dFz = 0.01 * q * ref["area"] * ff
    assert a["sinkage_m"][0] == pytest.approx(0.010 - dFz / (RHO * G * h["AWP"]), rel=1e-9)
    assert a["trim_deg"][0] == pytest.approx(0.10, abs=1e-12)
    dMy = 0.001 * q * ref["area"] * L * ff
    assert a["trim_deg"][1] == pytest.approx(0.10 - math.degrees(dMy / (RHO * G * h["VOLM"] * st["GM_L"])), rel=1e-9)
    assert a["sinkage_m"][1] == pytest.approx(0.010, abs=1e-12)
    # the tow force's moment changes with the resistance when it acts above the CG
    hist2 = dict(hist, cz_vertical=np.full(n, 0.20), cm_pitch=np.full(n, 0.01), rt_drag_force=np.r_[14.0, np.full(n - 1, 12.0)])
    cg_wl = dict(cg, z_tow_cfd=0.0)
    a2 = stb.attitude_history(hist2, att, h, cg_wl, st, RHO, G, ref, ff)
    dMext = -(0.0 - cg["z_cfd"]) * 2.0 * ff
    assert a2["trim_deg"][0] == pytest.approx(0.10 - math.degrees(dMext / (RHO * G * h["VOLM"] * st["GM_L"])), rel=1e-9)
    # nothing to anchor on, or too short a history: no history
    assert stb.attitude_history(hist, {}, h, cg, st, RHO, G, ref, ff) is None
    assert stb.attitude_history({"iteration": [1.0], "cz_vertical": [0.2], "cm_pitch": [0.0]}, att, h, cg, st, RHO, G, ref, ff) is None


def test_settled_band_and_drift():
    s = stb.settled(np.r_[np.zeros(50), np.linspace(0.0, 1.0, 100)], 100)
    assert s["samples"] == 100 and s["band"] == pytest.approx(1.0) and s["drift"] == pytest.approx(0.5, rel=0.02)
    assert stb.settled([1.0, 2.0], 100)["band"] is None


def test_the_fastest_flow_is_judged_against_the_ship_speed():
    base = {"speed": {"V": 2.0}, "full_ship": {}, "fluent": {}}
    hit = sanity.check(dict(base, monitor_tail_mean={"v_max": 25.0}))
    item = [i for i in hit["items"] if i["name"] == "Fastest flow"]
    assert item and item[0]["status"] == "check" and "12.5 times the ship speed" in item[0]["detail"]
    assert not [i for i in sanity.check(dict(base, monitor_tail_mean={"v_max": 3.5}))["items"] if i["name"] == "Fastest flow"]
    assert scene_words.v_max(dict(base, monitor_tail_mean={"v_max": 3.0})) == "fastest flow in the domain 3 m/s, 1.5 times the ship speed"
    assert scene_words.v_max(base) == ""


def test_scene_words_for_the_water():
    assert scene_words.water({"water": {"type": "sea", "temperature_c": 15.0, "source": "ITTC 7.5-02-01-03"}}).startswith("sea water at 15 °C")
    assert scene_words.water({"water": {"type": "own", "rho": 998.2}}) == ""
    assert scene_words.water(None) == ""


def test_centreline_profile_bins_and_breaks_at_the_hull():
    Lh = 2.0
    x = np.linspace(-1.5 * Lh, 2.0 * Lh, 1401)
    keep = (x < -0.5 * Lh) | (x > 0.5 * Lh)               # no water where the hull is
    xs, zs = x[keep], 0.01 * np.sin(x[keep])
    ys = np.zeros_like(xs)
    far = np.column_stack([xs, np.full_like(xs, 0.5 * Lh), np.full_like(xs, 0.3)])   # off the centre line: ignored
    xc, zc = post.centreline_profile(np.r_[xs, far[:, 0]], np.r_[ys, far[:, 1]], np.r_[zs, far[:, 2]], Lh)
    inside = (xc > 0.05) & (xc < 0.95)
    assert np.isnan(zc[inside]).all()                    # the line breaks at the hull
    ok = np.isfinite(zc)
    x_back = 0.5 * Lh - xc[ok] * Lh                        # x/L from the stern back to x
    assert np.allclose(zc[ok] * Lh, 0.01 * np.sin(x_back), atol=2e-4)
    assert xc.min() < -0.9 and xc.max() > 1.9              # behind the stern (< 0) and ahead of the bow (> 1)


def _history(n=300):
    it = np.arange(1, n + 1, dtype=float)
    return {"iteration": it, "cd_drag": 0.005 + 0.002 / it, "cf_friction": 0.0035 + 0.001 / it, "cz_vertical": 0.3 + 0.01 * np.sin(it / 20.0),
            "cm_pitch": 0.001 * np.cos(it / 20.0), "v_max": 2.5 + 0.1 * np.sin(it / 7.0), "rt_drag_force": 10.0 + 1.0 / it}


def test_figures_add_the_moving_mean_the_forces_the_attitude_and_the_free_surface(tmp_path):
    Lh, n = 3.0, 300
    hist = _history(n)
    xp = np.linspace(-Lh / 2, Lh / 2, 60)
    profile = np.column_stack([xp, xp / Lh, 0.01 * np.cos(3 * xp), 0.01 * np.cos(3 * xp) / Lh])
    gx, gy = np.meshgrid(np.linspace(-1.5 * Lh, 2.5 * Lh, 160), np.linspace(0.0, 1.5 * Lh, 60))
    fs = np.column_stack([gx.ravel(), gy.ravel(), 0.005 * np.sin(gx.ravel())])
    fs = fs[~((np.abs(fs[:, 0]) < Lh / 2) & (fs[:, 1] < 0.1 * Lh))]
    att = {"iteration": hist["iteration"], "sinkage_m": 0.005 + 0.001 * np.exp(-hist["iteration"] / 50), "trim_deg": 0.1 * np.exp(-hist["iteration"] / 50)}
    made = {Path(p).name for p in post.figures(tmp_path, hist, profile, fs, Lh, lambda *_: None, mirror=True, attitude=att, window=100, V=1.5)}
    assert {"convergence_cd_cf.png", "forces_history.png", "attitude_history.png", "wave_pattern.png", "free_surface_profile.png"} <= made
    xl = np.loadtxt(tmp_path / "wave_profile_hull_xl.csv", delimiter=",", skiprows=1)
    assert xl[0, 0] == pytest.approx(1.0) and xl[-1, 0] == pytest.approx(0.0)       # the bow (x = -L/2) at 1, the stern at 0
    cl = np.loadtxt(tmp_path / "wave_profile_centreline_xl.csv", delimiter=",", skiprows=1)
    assert cl[:, 0].min() < -0.4 and cl[:, 0].max() > 1.4


def test_the_hydrostatics_picture_of_a_box(tmp_path):
    stl = tmp_path / "hull_cfd_frame_full.stl"
    _box_cfd().export(str(stl))
    h = dict(_box_hyd(), x_mid=0.0, x_bow=-L / 2, x_stern=L / 2)
    params = {"hydrostatics": h, "baseline_adjustment": {"trim_deg": 0.0}}
    png = hydro_figure.figure(stl, params, {"stability": {"kg": 0.3}}, tmp_path / "hydrostatics.png")
    assert png and Path(png).stat().st_size > 10_000
    rows = dict(hydro_figure.rows(params, {"kg": 0.3}))
    assert rows["Volume"] == f"{L * B * T:.4g} m³" and rows["KG"] == "0.3 m"
    assert hydro_figure.figure(tmp_path / "missing.stl", params, {}, tmp_path / "x.png") is None


def test_the_y_plus_scene_prints_its_mean(tmp_path):
    work = tmp_path / "run"
    results, params, _fp, _fv = _export(work)
    npz = work / "post" / "surfaces_3d.npz"
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    v = data["hull_vertices"]
    data["hull_yplus"] = np.where(v[:, 2] <= 0.0, 30.0 + 40.0 * (v[:, 0] + L / 2) / L, np.nan).astype(np.float32)
    np.savez_compressed(npz, **data)
    (work / "post" / "views").mkdir()
    d = cfd_views.load(work, results, params)
    out = cfd_views.png_hull_yplus(d, work / "post" / "views")
    assert Path(out["png"]).is_file()
    wet = cfd_views._wet_vertices(d) & np.isfinite(data["hull_yplus"])
    assert out["mean"] == pytest.approx(float(np.mean(data["hull_yplus"][wet])), rel=1e-6)
    assert f"mean is {out['mean']:.1f}" in out["caption"]
    assert "hull_yplus" in cfd_views.ORDER
    results["yplus"] = {"stats": {"area_weighted_mean": 47.0, "band": [25.0, 100.0], "fraction_in_band": 0.9}}
    out2 = cfd_views.png_hull_yplus(cfd_views.load(work, results, params), work / "post" / "views")
    assert out2["mean"] == 47.0 and "90 % of the wetted area is in the target band 25 to 100" in out2["caption"]


def test_the_powerpoint_deck_of_a_run_folder(tmp_path):
    from pptx import Presentation

    from hullres import report_pptx
    from test_report_html import _run_folder

    work = _run_folder(tmp_path)
    res_p = work / "post" / "resistance_results.json"
    res = json.loads(res_p.read_text(encoding="utf-8"))
    res["figures"] = post.figures(work / "post", _history(), np.zeros((0, 4)), None, 3.014, lambda *_: None)
    res["monitor_tail_mean"] = {"v_max": 30.0}             # far above the ship speed: a check on the verdict
    res_p.write_text(json.dumps(res, default=float), encoding="utf-8")
    cfg = {"project_name": "t", "hull": {"file": "C:/hulls/wigley.stl"}, "report": {"author": "A. Tester", "client": "Yard"}}
    out = report_pptx.build_deck(cfg, work, checks=[{"name": "Freeboard", "status": "warn", "detail": "low"}])
    assert out == work / "report" / "t_results.pptx" and report_pptx.deck_path(cfg, work) == out
    prs = Presentation(str(out))
    titles = []
    for s in prs.slides:
        texts = [sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text]
        titles.append(texts[0] if texts else "")
    assert titles[0] == "t" and titles[1] == "Conditions" and titles[2] == "Key results"
    assert {"Convergence", "Forces and moments", "Checks"} <= set(titles)
    every = " ".join(sh.text_frame.text for s in prs.slides for sh in s.shapes if sh.has_text_frame)
    assert "prepared by A. Tester" in every and "for Yard" in every
    key = prs.slides[2]
    assert "Fastest flow" in key.notes_slide.notes_text_frame.text           # the verdict's items in the notes
    cells = [c.text for sh in key.shapes if sh.has_table for r in sh.table.rows for c in r.cells]
    assert "Fastest flow in the domain" in cells and "Mean wall y+ on the hull" in cells
    checks = prs.slides[titles.index("Checks")]
    rows = [[c.text for c in r.cells] for sh in checks.shapes if sh.has_table for r in sh.table.rows]
    assert ["Freeboard", "warn", "low"] in rows


def test_the_report_stage_writes_the_deck(tmp_path):
    import run_hull_resistance as pipe
    from test_report_html import _run_folder

    work = _run_folder(tmp_path)
    cfg = {"project_name": "t", "report": {"pdf": False, "html": False, "pptx": True}}
    state = pipe.stage_report(cfg, work, {}, dry=False)
    assert Path(state["report_pptx"]).is_file()
    state = pipe.stage_report(dict(cfg, report={"pdf": False, "html": False, "pptx": False}), work, {}, dry=False)
    assert "report_pptx" not in state


def test_the_deck_rows_of_a_scaled_sea_water_run_and_its_document_properties(tmp_path):
    from pptx import Presentation

    from hullres import report_pptx
    from test_report_html import _run_folder

    params = {"hydrostatics": {"LWL": 7.0, "BWL": 1.0, "T": 0.3, "VOLM": 1.2}, "speed": {"V": 2.0, "knots": 3.89, "Fn": 0.24, "Re": 1.2e7},
              "scale": {"ratio": 25.0, "speed_at": "ship", "V_ship": 10.0, "L_ship": 175.0},
              "fluids": {"water": {"rho": 1026.02, "mu": 1.22e-3, "type": "sea", "temperature_c": 15.0, "source": "ITTC 7.5-02-01-03"}},
              "symmetry": {"domain": "half", "why": "a symmetric hull in a symmetric flow"}, "baseline_adjustment": {"trim_deg": 0.2}}
    cfg = {"hull": {"file": "C:/hulls/ship.step"}, "template": {"name": "Calm-water resistance, displacement hull"}}
    rows = dict(report_pptx.condition_rows(cfg, params, {"mesh": {"cell_count": 1234567}, "iterations": 2000}))
    assert rows["Scale ratio λ (ship / model)"] == "25" and rows["Speed of the ship"] == "10 m/s"
    assert rows["Water"].startswith("sea water at 15 °C (ITTC 7.5-02-01-03)")
    assert rows["Domain"] == "half (a symmetric hull in a symmetric flow)" and rows["Mesh cells"] == "1,234,567"
    assert rows["Template"] == "Calm-water resistance, displacement hull" and rows["Trim at rest (bow down +)"] == "0.2 deg"
    res = {"full_ship": {"R_total": 40.0, "C_T": 0.004, "C_F": 0.003, "C_P": 0.001, "C_F_ittc57": 0.0029, "one_plus_k": 1.1, "P_E": 80.0},
           "ittc78": {"scale": 25.0, "C_TS": 0.0021, "R_TS": 512000.0, "P_E_ship": 2.6e6}, "speed": {"V": 2.0}}
    out = dict(report_pptx.result_rows(res))
    assert out["Ship (ITTC-78, scale 25): C_TS / R_TS"] == "0.0021 / 5.12e+05 N" and out["Ship effective power P_E"] == "2600 kW"
    # the document's own properties are the report's, not the blank template's
    work = _run_folder(tmp_path)
    deck = report_pptx.build_deck({"project_name": "t", "report": {"author": "A. Tester", "client": "Yard"}}, work)
    cp = Presentation(str(deck)).core_properties
    assert cp.author == "A. Tester" and cp.last_modified_by == "A. Tester" and cp.title.startswith("t: ")
    assert cp.comments == "" and cp.created.year >= 2026


def test_the_fastest_flow_has_its_own_chart_in_the_html_report():
    from hullres.report_html import fig_monitors

    it = np.arange(1.0, 11.0)
    figs = {f.id: f for f in fig_monitors({"iteration": it, "cd_drag": 0.005 + 0 * it, "v_max": 3.0 + 0 * it})}
    assert set(figs) == {"fig_mon_coef", "fig_mon_speed"}
