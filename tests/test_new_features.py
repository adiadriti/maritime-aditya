"""Unit tests of the sweep / refinement / y+ / wake / database / report / checks modules.

Everything here runs without Ansys: the modules are pure Python and the PDF is
built from synthetic result files.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from hullres import checks, gci, naval_arch as na, refine, rundb, sweep, wake, yplus

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


@pytest.fixture(scope="module")
def params(cfg, tmp_path_factory):
    stl = ROOT / "examples" / "wigley" / "wigley_half.stl"
    if not stl.exists():
        pytest.skip("run tools/make_wigley_hull.py first")
    from hullres.hydrostatics import compute_parametric_setup

    return compute_parametric_setup(cfg, stl, tmp_path_factory.mktemp("hydro"))


# ------------------------------------------------------------------ prism-layer calculator
def test_yplus_round_trip():
    V, L, rho, mu = 1.452, 3.014, 998.2, 8.889e-4
    h1 = yplus.first_height_for_yplus(50.0, V, L, rho, mu)
    assert yplus.yplus_for_first_height(h1, V, L, rho, mu) == pytest.approx(50.0)
    # y+ ~ V^0.9: the layer sized for the top speed is below the target at every lower speed
    assert yplus.yplus_for_first_height(h1, 0.8 * V, L, rho, mu) < 50.0
    w = yplus.wall_quantities(V, L, rho, mu)
    assert w["Cf"] == pytest.approx(na.ittc57_cf(w["Re"])) and w["u_tau"] == pytest.approx(V * math.sqrt(w["Cf"] / 2))
    d = yplus.design_prism_layers(V, L, rho, mu, target_yplus=50, growth=1.2, surface_size=0.01)
    assert 1.0e-3 < d.first_height < 2.0e-3 and d.n_layers >= 3 and d.total_thickness > d.first_height * d.n_layers
    rows = yplus.calculator_table(d)
    assert any(k.startswith("First layer height") for k, _ in rows)


def test_yplus_statistics_and_figure(tmp_path):
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(50, 8, 900), rng.normal(400, 20, 100)])
    a = np.ones_like(v)
    st = yplus.yplus_statistics(v, a, target=50)
    assert st["band"] == [25.0, 100.0] and 0.85 < st["fraction_in_band"] < 0.93
    assert st["fraction_above"] > 0.08 and yplus.verdict(st) == "acceptable"
    assert yplus.yplus_figure(st, tmp_path / "y.png") and (tmp_path / "y.png").exists()


# ------------------------------------------------------------------ GCI
def test_gci_recovers_second_order():
    f_exact, C = 0.00480, 2.0e-5
    h = [0.7071, 1.0, 1.4142]
    f = [f_exact + C * hh**2 for hh in h]
    r = gci.gci(f, h=h)
    assert r.condition == "monotonic convergence"
    assert r.p == pytest.approx(2.0, abs=1e-6) and r.f_ext == pytest.approx(f_exact, rel=1e-6)
    assert r.gci_fine > 0 and r.asymptotic_ratio == pytest.approx(1.0, rel=5e-3)   # -> f1/f2 in the asymptotic range
    rows = gci.summary_rows(r)
    assert any("Observed order" in k for k, _ in rows)


def test_gci_from_cell_counts_and_oscillatory():
    N = [2.0e6, 1.0e6, 0.5e6]
    r = gci.gci([0.0049, 0.0050, 0.0052], N=N)
    assert r.r21 == pytest.approx((2.0) ** (1 / 3)) and r.N[0] == 2.0e6
    o = gci.gci([0.0050, 0.0049, 0.0051], N=N)
    assert "oscillatory" in o.condition and o.p_limited
    two = gci.gci([0.0049, 0.0050], h=[1.0, 1.4142])
    assert two.p == 2.0 and two.r32 is None


# ------------------------------------------------------------------ nominal wake
def test_wake_uniform_and_deficit():
    disk = wake.PropellerDisk(x=1.5, z=-0.1, diameter=0.1, hub_diameter=0.02)
    y, z = np.meshgrid(np.linspace(0, 0.1, 41), np.linspace(-0.2, 0.0, 41))
    pts = np.column_stack([np.full(y.size, 1.5), y.ravel(), z.ravel()])
    res = wake.nominal_wake(pts, np.full(pts.shape[0], 2.0), disk, 2.0, half_model=True)
    assert res["w_nominal"] == pytest.approx(0.0, abs=1e-9) and res["n_points"] > pts.shape[0]
    # linear deficit u/V = 1 - 0.4 (1 - r/R)  ->  area mean wake = 0.4 * (1 - 2/3 * (1 + k + k^2)... checked numerically
    r = np.hypot(pts[:, 1], pts[:, 2] + 0.1)
    u = 2.0 * (1.0 - 0.4 * np.clip(1.0 - r / 0.05, 0.0, None))
    res = wake.nominal_wake(pts, u, disk, 2.0, half_model=True)
    rr = np.linspace(0.01, 0.05, 2001)
    w_exact = np.trapezoid(0.4 * (1 - rr / 0.05) * rr, rr) / np.trapezoid(rr, rr)
    assert res["w_nominal"] == pytest.approx(w_exact, rel=0.05)
    assert res["radial"][0][1] > res["radial"][-1][1]        # wake decays outwards
    cfg_disk = wake.PropellerDisk.from_cfg({"x_over_L_from_fp": 0.95, "z_over_T": -0.5, "diameter_over_T": 0.6, "hub_ratio": 0.2}, L=3.0, T=0.2)
    assert cfg_disk.x == pytest.approx(1.35) and cfg_disk.z == pytest.approx(-0.1) and cfg_disk.hub_diameter == pytest.approx(0.024)


def test_wake_outputs(tmp_path):
    disk = wake.PropellerDisk(x=1.5, z=-0.1, diameter=0.1, hub_diameter=0.02, n_radial=6, n_circ=24)
    y, z = np.meshgrid(np.linspace(-0.1, 0.1, 31), np.linspace(-0.2, 0.0, 31))
    pts = np.column_stack([np.full(y.size, 1.5), y.ravel(), z.ravel()])
    res = wake.nominal_wake(pts, np.full(pts.shape[0], 1.0) * 0.8, disk, 1.0, half_model=False)
    assert res["w_nominal"] == pytest.approx(0.2, abs=1e-9)
    assert wake.wake_figure(res, tmp_path / "w.png") and (tmp_path / "w.png").exists()
    assert len(wake.write_wake_csv(res, tmp_path)) == 3
    surf = wake.disk_polydata(disk, values=np.asarray(res["grid"]["u_over_V"]))
    assert surf.n_cells == 6 * 24 and "u/V" in surf.cell_data


# ------------------------------------------------------------------ sweep helpers
def test_sweep_speed_list(cfg):
    c = json.loads(json.dumps(cfg))
    c["sweep"].update({"enabled": True, "unit": "Fn", "speeds": [0.2, 0.3], "include_design_speed": True})
    L, g = 3.014, 9.81
    speeds = sweep.speed_list(c, L, g, 1.452)
    assert len(speeds) == 3 and speeds == sorted(speeds) and speeds[0] == pytest.approx(0.2 * math.sqrt(g * L))
    assert sweep.sizing_speed(c, L, g, 1.452) == pytest.approx(max(speeds))
    c["sweep"].update({"speeds": [], "unit": "kn", "speed_min": 2.0, "speed_max": 3.0, "n_speeds": 3, "include_design_speed": False})
    s2 = sweep.speed_list(c, L, g)
    assert len(s2) == 3 and s2[-1] == pytest.approx(na.knots_to_ms(3.0))
    c["sweep"]["enabled"] = False
    assert sweep.speed_list(c, L, g) == []


def test_sweep_sizes_mesh_for_max_speed(cfg, tmp_path):
    c = json.loads(json.dumps(cfg))
    c["sweep"].update({"enabled": True, "unit": "m/s", "speeds": [1.0, 1.452, 2.0]})
    from hullres.hydrostatics import compute_parametric_setup

    p = compute_parametric_setup(c, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path)
    assert p["sweep"]["enabled"] and p["speed"]["sizing_speed"] == pytest.approx(2.0)
    pd = p["prism_design"]
    assert pd["speed"] == pytest.approx(2.0) and pd["target_yplus"] >= 50.0
    assert all(y >= 30.0 - 1e-6 and y <= pd["target_yplus"] + 1e-6 for y in pd["yplus_by_speed"].values())
    # the free-surface band follows the top speed
    assert p["mesh_sizes"]["prism_band_thickness"] >= 0.44 * na.dynamic_head_height(2.0, 9.81) - 1e-9
    plan = sweep.dry_run(c, p)
    assert len(plan) == 3 and plan[-1]["yplus_estimate"] == pytest.approx(pd["target_yplus"], rel=1e-3)
    rows = [sweep.row_from_results(i, v, {"full_ship": {"fn": 0.2 + 0.05 * i, "re": 4e6, "C_T": 0.005 + 0.0002 * i, "C_F": 0.0035, "C_P": 0.0015 + 0.0002 * i,
                                                        "C_R": 0.0015 + 0.0002 * i, "C_F_ittc57": 0.0034, "C_W_estimate": 0.001, "R_total": 10.0 * v**2, "P_E": 10.0 * v**3},
                                          "holtrop_mennen": {"C_T": 0.0051, "R_T": 10.2 * v**2, "P_E": 10.2 * v**3}, "fluent": {}},
                                   tmp_path, 500) for i, v in enumerate([1.0, 1.452, 2.0], start=1)]
    summary = sweep.aggregate(rows, tmp_path / "sweep", c, p)
    assert (tmp_path / "sweep" / "resistance_curve.png").exists() and (tmp_path / "sweep" / "sweep_results.csv").exists()
    assert summary["n_speeds"] == 3 and "Speed sweep" in (tmp_path / "sweep" / "sweep_report.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------ full domain / attitude
def test_full_domain_params(cfg, tmp_path):
    c = json.loads(json.dumps(cfg))
    c["domain"]["symmetry"] = "full"
    c["hull"]["heel_deg"] = 5.0
    from hullres.hydrostatics import compute_parametric_setup

    p = compute_parametric_setup(c, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path)
    d = p["domain"]
    assert d["symmetry"] == "full" and d["y_min"] == pytest.approx(-d["y_max"]) and d["midplane_finer"] is False
    assert p["symmetry"]["force_factor"] == 1.0
    assert p["reference_values"]["area"] == pytest.approx(p["hydrostatics"]["WSA"])
    assert p["baseline_adjustment"]["heel_deg"] == 5.0
    b = d["bois"][0]
    assert b["center"][1] == pytest.approx(0.0, abs=1e-9) and b["size"][1] == pytest.approx(2 * 0.4 * p["hydrostatics"]["LWL"])
    # the heeled hull is asymmetric in y
    lo, hi = p["baseline_adjustment"]["hull_bounds_cfd_frame"]
    assert abs(abs(lo[1]) - abs(hi[1])) > 1e-4
    with pytest.raises(ValueError):                    # a half domain set by hand refuses an asymmetric attitude
        c2 = json.loads(json.dumps(cfg))
        c2["domain"]["symmetry"] = "half"
        c2["hull"]["heel_deg"] = 3.0
        compute_parametric_setup(c2, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "half")
    c3 = json.loads(json.dumps(cfg))                   # 'auto' (the default) takes the full domain for it
    c3["domain"]["symmetry"] = "auto"
    c3["hull"]["heel_deg"] = 3.0
    p3 = compute_parametric_setup(c3, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "auto")
    assert p3["domain"]["symmetry"] == "full" and "heel" in p3["symmetry"]["why"]


# ------------------------------------------------------------------ refinement
def test_refinement_levels_and_aggregate(cfg, params, tmp_path):
    lv = refine.levels_from_config(cfg)
    assert [n for n, _ in lv] == ["coarse", "medium", "fine"] and lv[0][1] > lv[-1][1]
    c = refine.cfg_for_level(cfg, 0.7071)
    assert c["mesh"]["size_factor"] == pytest.approx(0.7071)
    from hullres.hydrostatics import compute_parametric_setup

    p_fine = compute_parametric_setup(c, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "fine")
    assert p_fine["mesh_sizes"]["face_size_ship"] == pytest.approx(0.7071 * params["mesh_sizes"]["face_size_ship"])
    assert p_fine["domain"]["bois"][0]["size_mesh"] == pytest.approx(0.7071 * params["domain"]["bois"][0]["size_mesh"])
    # the hull prism first height (y+) does not change with the level
    assert p_fine["mesh_sizes"]["hull_prism_first_height"] == pytest.approx(params["mesh_sizes"]["hull_prism_first_height"])
    rows = [{"level": "coarse", "factor": 1.4142, "cell_count": 400_000, "C_T": 0.00512, "C_F": 0.00365, "C_P": 0.00147, "C_R": 0.00147, "R_T_N": 7.3, "yplus_mean": 51.0},
            {"level": "medium", "factor": 1.0, "cell_count": 1_100_000, "C_T": 0.00496, "C_F": 0.00360, "C_P": 0.00136, "C_R": 0.00136, "R_T_N": 7.1, "yplus_mean": 50.0},
            {"level": "fine", "factor": 0.7071, "cell_count": 3_000_000, "C_T": 0.00488, "C_F": 0.00358, "C_P": 0.00130, "C_R": 0.00130, "R_T_N": 7.0, "yplus_mean": 50.0}]
    s = refine.aggregate(rows, tmp_path / "refine", cfg)
    g = s["gci"]["C_T"]
    assert g["condition"] == "monotonic convergence" and g["f_ext"] < 0.00488 and 0 < g["gci_fine"] < 0.1
    assert (tmp_path / "refine" / "refinement_convergence.png").exists()
    assert "Grid convergence" in (tmp_path / "refine" / "refinement_report.md").read_text(encoding="utf-8")
    assert refine.dry_run(cfg, params)[0]["level"] == "coarse"




# ------------------------------------------------------------------ set-up checks
def test_setup_checks_on_wigley(cfg, params):
    import trimesh

    hull = trimesh.load(str(Path(params["source_mesh"]).parent / "wigley_full.stl"), force="mesh") if (Path(params["source_mesh"]).parent / "wigley_full.stl").exists() else None
    rep = checks.run_setup_checks(cfg, params, hull=hull, cpu_count=32)
    assert rep.count("fail") == 0, rep.text()
    assert any(c.name == "Hull prism layers / y+" and c.status == "ok" for c in rep.checks)
    assert any(c.group == "propeller" and c.status == "ok" for c in rep.checks)
    assert "| Status |" in rep.markdown()
    bad = json.loads(json.dumps(params))
    bad["propeller"]["z"] = 0.0
    bad["domain"]["bois"] = []
    rep2 = checks.run_setup_checks(cfg, bad, cpu_count=32)
    assert rep2.worst == "fail" and any("submerged" in c.name for c in rep2.checks if c.status == "fail")
    est = checks.estimate_cell_count(params)
    assert 1e5 < est["total"] < 5e6


# ------------------------------------------------------------------ run database
def test_rundb(tmp_path, cfg):
    db = tmp_path / "index.sqlite"
    res = {"full_ship": {"C_T": 0.0049, "C_F": 0.0036, "C_P": 0.0013, "C_R": 0.0013, "R_total": 7.0, "P_E": 10.2},
           "holtrop_mennen": {"C_T": 0.0051, "R_T": 7.3}, "hydrostatics": {"LWL": 3.014, "T": 0.188, "DISP": 75.9, "WSA": 1.35, "CB": 0.444},
           "speed": {"V": 1.452, "Fn": 0.267, "Re": 4.9e6}, "symmetry": {"domain": "half"}, "yplus": {"stats": {"area_weighted_mean": 48.0, "fraction_in_band": 0.95}},
           "nominal_wake": {"w_nominal": 0.12}, "mesh": {"cell_count": 926168}, "iterations": 3000}
    rid = rundb.record(db, **rundb.row_from_results(cfg, res, tmp_path / "run1", kind="single"))
    rid2 = rundb.record(db, project="x", kind="sweep", n_points=5)
    rows = rundb.list_runs(db)
    assert [r["id"] for r in rows] == [rid2, rid] and rows[1]["C_T"] == pytest.approx(0.0049) and rows[1]["cells"] == 926168
    assert rows[1]["yplus_mean"] == 48.0 and rows[1]["w_nominal"] == 0.12
    assert "project_name" in rows[1]["config_yaml"]
    rundb.update(db, rid, report_pdf="r.pdf")
    assert rundb.get_run(db, rid)["report_pdf"] == "r.pdf"
    assert len(rundb.list_runs(db, kind="sweep")) == 1
    out = rundb.export_csv(db, tmp_path / "runs.csv")
    assert out.exists() and "C_T" in out.read_text(encoding="utf-8")
    rundb.delete_run(db, rid2)
    assert len(rundb.list_runs(db)) == 1


# ------------------------------------------------------------------ PDF report
def test_pdf_report(tmp_path, cfg, params):
    pytest.importorskip("reportlab")
    from hullres.report_pdf import build_report

    work = tmp_path / "run"
    (work / "post").mkdir(parents=True)
    (work / "hydro").mkdir()
    (work / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in ("convergence_cd_cf.png", "wave_pattern.png", "yplus_histogram.png", "nominal_wake.png"):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot([0, 1], [0, 1])
        fig.savefig(work / "post" / name)
        plt.close(fig)
    res = {"project": "t", "symmetry": {"domain": "half", "force_factor": 2.0},
           "fluent": {"cd_drag": 0.00488, "cf_friction": 0.00371, "wetted_area_model": 0.6757, "force_source": "reduction"},
           "full_ship": {"C_T": 0.00488, "C_F": 0.0036, "C_P": 0.00128, "C_R": 0.00128, "C_F_ittc57": 0.00348, "C_W_estimate": 0.0011, "one_plus_k": 1.08,
                         "R_total": 6.95, "P_E": 10.1, "F_vertical": -5.2, "M_pitch": 0.4, "fn": 0.267, "re": 4.9e6},
           "attitude_estimate": {"sinkage_m": -0.0008, "trim_deg": 0.01}, "holtrop_mennen": params["holtrop_mennen"], "hydrostatics": params["hydrostatics"],
           "speed": params["speed"], "fluids": params["fluids"], "mesh_sizes": params["mesh_sizes"], "prism_design": params["prism_design"],
           "yplus": {"stats": {"n": 1000, "mean": 48.0, "area_weighted_mean": 49.0, "min": 12.0, "max": 130.0, "p5": 30.0, "p50": 48.0, "p95": 80.0, "target": 50.0,
                               "band": [25.0, 100.0], "fraction_in_band": 0.93, "fraction_below": 0.03, "fraction_above": 0.04}, "verdict": "good",
                     "figure": str(work / "post" / "yplus_histogram.png")},
           "nominal_wake": {"disk": {"x": 1.36, "y": 0.0, "z": -0.094, "diameter": 0.113, "hub_diameter": 0.02, "n_radial": 12, "n_circ": 72}, "w_nominal": 0.11,
                            "u_mean_over_V": 0.89, "w_r_weighted": 0.10, "w_min": 0.02, "w_max": 0.3, "n_points": 1200, "half_model_mirrored": True,
                            "radial": [(0.2, 0.3), (0.5, 0.15), (1.0, 0.03)], "figure": str(work / "post" / "nominal_wake.png")},
           "wave_profile": {"x_max_elevation": -1.4, "z_max": 0.03, "z_min": -0.02, "n_points": 200}, "mesh": {"cell_count": 926168},
           "figures": [str(work / "post" / "convergence_cd_cf.png"), str(work / "post" / "wave_pattern.png")]}
    (work / "post" / "resistance_results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    (work / "sweep").mkdir()
    rows = [sweep.row_from_results(i, v, res, work, 500) for i, v in enumerate([1.0, 1.452], start=1)]
    (work / "sweep" / "sweep_results.json").write_text(json.dumps({"n_speeds": 2, "rows": rows, "sizing_speed": 1.452, "figures": []}, default=float), encoding="utf-8")
    (work / "refine").mkdir()
    ref_rows = [{"level": "coarse", "factor": 1.4142, "cell_count": 400000, "C_T": 0.00512, "C_F": 0.00365, "C_P": 0.00147, "R_T_N": 7.3},
                {"level": "medium", "factor": 1.0, "cell_count": 1100000, "C_T": 0.00496, "C_F": 0.0036, "C_P": 0.00136, "R_T_N": 7.1},
                {"level": "fine", "factor": 0.7071, "cell_count": 3000000, "C_T": 0.00488, "C_F": 0.00358, "C_P": 0.0013, "R_T_N": 7.0}]
    (work / "refine" / "refinement_results.json").write_text(json.dumps({"levels": ref_rows, "gci": {"C_T": refine.gci_from_rows(ref_rows, "C_T")}, "figures": []}, default=float), encoding="utf-8")
    (work / "checks").mkdir()
    (work / "checks" / "setup_checks.json").write_text(json.dumps(checks.run_setup_checks(cfg, params, cpu_count=32).as_dicts()), encoding="utf-8")
    pdf = build_report(cfg, work)
    assert pdf.exists() and pdf.stat().st_size > 20_000
    assert pdf.read_bytes()[:5] == b"%PDF-"
