"""The interactive HTML report built from a synthetic run folder (no Fluent, Plotly from the CDN
so the test file stays small), and the 3-D surface helpers of the post stage."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from hullres import post_pyfluent as post
from hullres.report_html import Fig, build_html_report, load_surfaces

HEADER = "  iter  continuity  x-velocity  y-velocity  z-velocity           k       omega    vf-water     cd_drag     time/iter"


def _run_folder(tmp_path: Path) -> Path:
    work = tmp_path / "run"
    for sub in ("post", "hydro", "solver", "mesh", "checks"):
        (work / sub).mkdir(parents=True)
    hyd = {"LWL": 3.014, "BWL": 0.3014, "T": 0.188, "VOLM": 0.076, "DISP": 75.9, "WSA": 1.351, "AWP": 0.606, "AM": 0.0378, "LCB": 0.0, "LCB_pct": 0.0, "VCB": 0.118,
           "BMT": 0.041, "BML": 3.62, "KMT": 0.159, "KML": 3.73, "CB": 0.444, "CP": 0.667, "CM": 0.666, "CWP": 0.667, "freeboard": 0.188, "x_bow": -1.507, "x_stern": 1.507}
    speed = {"V": 1.452, "knots": 2.82, "Fn": 0.267, "Re": 4.9e6}
    fluids = {"water": {"rho": 998.2, "mu": 8.889e-4}, "air": {}}
    hm = {"C_T": 0.00468, "cf": 0.00341, "one_plus_k1": 1.09, "S": 1.351, "R_T": 6.65, "R_W": 1.37, "P_E": 9.66}
    params = {"hydrostatics": hyd, "speed": speed, "fluids": fluids, "gravity": 9.81, "holtrop_mennen": hm,
              "domain": {"symmetry": "half", "x_in": -3.0, "x_out": 4.5, "y_max": 4.5, "z_bottom": -0.94, "z_top": 0.19, "bois": []},
              "mesh_sizes": {"min_size": 0.01, "max_size": 0.08, "face_size_ship": 0.01, "growth_rate": 1.2, "prism_layers": 25, "prism_first_height": 0.001, "prism_growth": 1.05,
                             "prism_band_thickness": 0.0477, "hull_prisms_enabled": False},
              "reference_values": {"area": 0.6757, "area_note": "half"}}
    (work / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    res = {"project": "t", "symmetry": {"domain": "half", "force_factor": 2.0}, "speed": speed, "fluids": fluids, "hydrostatics": hyd, "holtrop_mennen": hm,
           "fluent": {"cd_drag": 0.00488, "cf_friction": 0.00371, "wetted_area_model": 0.6757, "wetted_area_dynamic_model": 0.668, "force_source": "reduction"},
           "full_ship": {"C_T": 0.00488, "C_F": 0.0036, "C_P": 0.00128, "C_R": 0.00128, "C_F_ittc57": 0.00348, "C_W_estimate": 0.0011, "one_plus_k": 1.08,
                         "R_total": 6.95, "P_E": 10.1, "F_vertical": -5.2, "M_pitch": 0.4, "fn": 0.267, "re": 4.9e6},
           "attitude_estimate": {"sinkage_m": 0.006, "trim_deg": -0.18},
           "yplus": {"stats": {"n": 100, "area_weighted_mean": 50.0, "min": 7.0, "max": 180.0, "p5": 37.0, "p50": 52.0, "p95": 57.0, "target": 50.0, "band": [25.0, 100.0],
                               "fraction_in_band": 0.99, "fraction_below": 0.005, "fraction_above": 0.003,
                               "histogram": {"edges": list(np.logspace(0, 3, 11)), "counts": list(np.linspace(0, 0.1, 10))}}, "verdict": "good"},
           "nominal_wake": {"disk": {"x": 1.507, "y": 0.0, "z": -0.113, "diameter": 0.094, "hub_diameter": 0.017, "n_radial": 12, "n_circ": 72}, "w_nominal": 0.185,
                            "u_mean_over_V": 0.815, "w_r_weighted": 0.166, "w_min": 0.04, "w_max": 0.95, "n_points": 8227, "radial": [[0.21, 0.39], [0.5, 0.2], [1.0, 0.05]]},
           "wave_profile": {"x_max_elevation": -1.42, "z_max": 0.0396, "z_min": -0.0105, "n_points": 200}, "mesh": {"cell_count": 1158422}, "iterations": 300,
           "convergence": {"numerical": {"converged": False, "iteration": None, "target": 1e-3, "residual_max": 3.7e-3, "worst_equation": "continuity"},
                           "engineering": {"converged": True, "iteration": 250, "quantity": "cd_drag", "window": 100, "tolerance_pct": 0.5, "band_pct": 0.2, "drift_pct": 0.05},
                           "stop_on": "none", "summary": "numerical: not yet · engineering: steady"},
           "figures": [], "surfaces_3d": {"npz": str(work / "post" / "surfaces_3d.npz")},      # as the post stage records its export
           "cfd_views": {"wave_plan": {"png": None}}}                                         # ... and the views it drew
    (work / "post" / "resistance_results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    (work / "post" / "wave_profile_hull.csv").write_text("x_m,x_over_L,z_m,z_over_L\n" + "\n".join(f"{x:.4f},{x / 3.014:.4f},{0.02 * np.cos(4 * x):.5f},{0.02 * np.cos(4 * x) / 3.014:.6f}" for x in np.linspace(-1.5, 1.5, 50)), encoding="utf-8")
    (work / "post" / "nominal_wake_field.csv").write_text("y_m,z_m,r_m,theta_rad,u_over_V,w_local\n" + "\n".join(f"{0.01 * i:.3f},-0.11,0.01,0.1,{0.8 + 0.01 * i:.3f},{0.2 - 0.01 * i:.3f}" for i in range(20)), encoding="utf-8")
    (work / "solver" / "coefficients.out").write_text('"coefficients-rfile"\n("Iteration" "cd_drag" "rt_drag_force" "yplus_avg")\n' + "\n".join(f"{i} {0.0049 + 0.001 / i:.6e} {3.4 + 1 / i:.4f} {28 + 1 / i:.3f}" for i in range(1, 301)) + "\n", encoding="utf-8")
    (work / "solver" / "fluent-1.trn").write_text(HEADER + "\n" + "\n".join(f"  {i:4d}  {1e-2 / i:.4e}  1.0000e-06  1.0000e-06  1.0000e-06  1.0000e-05  1.0000e-05  1.0000e-05  {0.0049 + 0.001 / i:.4e}  0:10:00 {300 - i}" for i in range(1, 301)) + "\n", encoding="utf-8")
    (work / "solver" / "solver_manifest.json").write_text(json.dumps({"report_names": ["cd_drag", "rt_drag_force", "yplus_avg"], "log": ["Fluent 26.1.0"]}), encoding="utf-8")
    (work / "mesh" / "mesh_manifest.json").write_text(json.dumps({"mesh_file": "x.msh.h5", "cell_count": 1158422, "stats": {"min_orthogonal_quality": 0.18}, "hull_prisms": {"enabled": False},
                                                                  "working_unit": "mm", "size_factor": 1.0, "boundaries": {"inflow": "pressure-inlet"}}), encoding="utf-8")
    (work / "checks" / "setup_checks.json").write_text(json.dumps([{"status": "ok", "group": "mesh", "name": "cells", "detail": "fine", "fix": None}]), encoding="utf-8")
    # a small synthetic CFD surface set: a hull strip and a wavy free surface
    x = np.linspace(-1.5, 1.5, 16)
    z = np.linspace(-0.188, 0.05, 5)
    X, Z = np.meshgrid(x, z)
    hv = np.column_stack([X.ravel(), 0.15 * (1 - (X.ravel() / 1.507) ** 2) * (1 - np.clip(Z.ravel(), -0.188, 0) ** 2 / 0.188 ** 2), Z.ravel()])
    tris = []
    nx, nz = len(x), len(z)
    for j in range(nz - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            tris += [[a, b, c], [b, d, c]]
    tris = np.asarray(tris)
    fx, fy = np.meshgrid(np.linspace(-3, 4.5, 30), np.linspace(0, 4.5, 12))
    fv = np.column_stack([fx.ravel(), fy.ravel(), 0.01 * np.sin(fx.ravel())])
    np.savez_compressed(work / "post" / "surfaces_3d.npz", hull_vertices=hv.astype(np.float32), hull_triangles=tris.astype(np.int32),
                        hull_edges=np.asarray([[t[0], t[1]] for t in tris], dtype=np.int32), hull_yplus=np.where(hv[:, 2] <= 0, 50.0, np.nan).astype(np.float32),
                        hull_cp=(0.1 * np.cos(hv[:, 0])).astype(np.float32), fs_vertices=fv.astype(np.float32),
                        plane_points=np.column_stack([np.full(20, 1.5), np.linspace(0, 0.05, 20), np.full(20, -0.1)]).astype(np.float32), plane_u_over_v=np.linspace(0.3, 1.0, 20).astype(np.float32),
                        meta=np.array(json.dumps({"half_model": True, "L": 3.014})))
    return work


def test_html_report_is_built_with_interactive_figures_and_exports(tmp_path):
    work = _run_folder(tmp_path)
    cfg = {"project_name": "t", "report": {"client": "WDB", "author": "x"}, "solver": {"iterations": 300, "processor_count": 4, "advanced": {}}, "mesh": {"processor_count": 4},
           "post": {}}
    out = build_html_report(cfg, work, plotlyjs="cdn")
    assert out.exists() and out.suffix == ".html"
    html = out.read_text(encoding="utf-8")
    assert "cdn.plot.ly" in html and "hrPlot(" in html and 'hrDownload(' in html
    for fig_id in ("fig3d", "fig_mon_coef", "fig_residuals", "fig_wave_profile", "fig_yplus_hist", "fig_wake_radial", "fig_wake_disk", "fig_view_wave_plan"):
        assert f'id="{fig_id}"' in html, fig_id
    assert '"type":"mesh3d"' in html and "surface mesh" in html and "propeller plane" in html
    assert "Convergence" in html and "engineering" in html.lower()
    assert "Mesh" in html and "1,158,422" in html
    assert "\\u003c" in html or "</script>" not in html.split("<script>")[-1].split("</script>")[0]      # JSON never closes the script block
    data_dir = out.parent / "data"
    assert (data_dir / "fig_mon_coef.csv").exists() and (data_dir / "fig_mon_coef.json").exists()
    assert (data_dir / "fig_view_wave_plan.csv").exists()      # the wave pattern with the hull and the Kelvin wedge replaces the plain contour
    assert not (data_dir / "fig3d.csv").exists()            # the 3-D surfaces are on disk already (npz / vtp); the page still downloads them
    rows = (data_dir / "fig_mon_coef.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("cd_drag: x,cd_drag: y") and len(rows) == 301
    j = json.loads((data_dir / "fig_wave_profile.json").read_text(encoding="utf-8"))
    assert j["traces"] and j["traces"][0]["x"]
    assert '"_edges":[' in html and "hrWire(" in html             # the wireframe is built in the browser from edge indices
    assert "%{intensity:.4g}" in html                              # hover shows the field value without per-vertex text
    assert re.search(r"<title>.*</title>", html) and "hull_resistance_pyfluent" not in html.split("<main>")[0]   # no local paths leak into the head


def test_html_report_without_3d_data_falls_back_to_csv_points(tmp_path):
    work = _run_folder(tmp_path)
    (work / "post" / "surfaces_3d.npz").unlink()
    (work / "post" / "free_surface_elevation.csv").write_text("x_m,y_m,z_m\n" + "\n".join(f"{x:.3f},{y:.3f},{0.01 * np.sin(x):.4f}" for x in np.linspace(-3, 4, 25) for y in np.linspace(0, 4, 8)), encoding="utf-8")
    surf = load_surfaces(work)
    assert "fs_vertices" in surf and surf["meta"]["half_model"] is True
    out = build_html_report({"project_name": "t", "report": {}}, work, plotlyjs="cdn")
    html = out.read_text(encoding="utf-8")
    # the points are triangulated in Python, without the triangles that would bridge the hull's waterplane
    assert '"delaunayaxis"' not in html and '"i":[' in html


def test_fig_rows_flatten_traces():
    f = Fig("f", "t", [{"type": "scatter", "name": "a", "x": [1, 2, 3], "y": [4, 5, 6]}, {"type": "scatter", "name": "b", "x": [1, 2], "y": [7, 8]}], {})
    rows = f.rows()
    assert rows[0] == ["a: x", "a: y", "b: x", "b: y"] and rows[1] == [1, 4, 1, 7] and rows[3] == [3, 6, "", ""]


def test_surface_helpers_triangulate_and_average():
    conn = np.array([4, 0, 1, 2, 3, 3, 2, 1, 4])                     # a quad and a triangle sharing an edge
    polys = post._polygons(conn)
    tris, owner = post._triangulate(polys)
    assert tris.tolist() == [[0, 1, 2], [0, 2, 3], [2, 1, 4]] and owner.tolist() == [0, 0, 1]
    edges = post._edges(polys)
    assert edges.tolist() == [[0, 1], [0, 3], [1, 2], [1, 4], [2, 3], [2, 4]]
    pv = post._face_to_vertex(5, polys, np.array([10.0, np.nan]))
    assert pv[0] == 10.0 and pv[1] == 10.0 and np.isnan(pv[4])      # the NaN face does not count


def test_export_surfaces_3d_with_a_mock_session(tmp_path):
    from hullres.solver_pyfluent import StageLog
    from tests.test_smoke_mock_sessions import make_solver

    zones = {"pressure_inlet": ["inflow_1"], "pressure_outlet": ["outflow_1"], "wall": ["ship_1"], "symmetry": ["midplane"], "interior": ["interface"], "velocity_inlet": [], "outflow": []}
    solver = make_solver(zones)
    params = {"speed": {"V": 1.452}, "fluids": {"water": {"rho": 998.2, "mu": 8.889e-4}}, "hydrostatics": {"LWL": 3.014}, "symmetry": {"domain": "half"}}
    log = StageLog("post")
    out = post.export_surfaces_3d(solver, {"ship": ["ship_1"], "fluid": ["fluid"]}, params, tmp_path, log,
                                  plane={"points": np.zeros((5, 3)), "u_over_V": np.linspace(0.5, 1.0, 5), "vof": None})
    assert Path(out["npz"]).exists()
    with np.load(out["npz"], allow_pickle=False) as d:
        assert d["hull_triangles"].shape[1] == 3 and d["hull_edges"].shape[1] == 2 and "hull_yplus" in d.files
        assert len(d["fs_vertices"]) > 0 and "plane_points" in d.files
        meta = json.loads(str(d["meta"]))
    assert meta["half_model"] is True and "yplus" in meta["hull_fields"]
    assert any("3-D export: hull" in line for line in log.lines)
