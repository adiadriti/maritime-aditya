"""0.11.0: the mesh sequence — its levels, the pose of the hull and its round trip through the hydro stage, the
Newton step to the floating equilibrium, and the whole sequence on stand-ins for the geometry service, Fluent Meshing
and Fluent (the hydrostatics are real): interpolation between the levels, the hull moved between them, the last
level in the run folder, a resume after a crash, a failed interpolation."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

trimesh = pytest.importorskip("trimesh")

import run_hull_resistance as pipe  # noqa: E402
from hullres import convergence  # noqa: E402
from hullres import geometry_pygeometry as geo  # noqa: E402
from hullres import hydrostatics as hydro  # noqa: E402
from hullres import meshing_pyfluent as msh  # noqa: E402
from hullres import post_pyfluent as post  # noqa: E402
from hullres import sequencing as seq  # noqa: E402
from hullres import solver_pyfluent as sol  # noqa: E402
from hullres import stability as stb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WIGLEY = ROOT / "examples" / "wigley" / "wigley_full.stl"


def _cfg(tmp_path, **seq_kw):
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    cfg = pipe.resolve_config_paths(cfg, ROOT)
    cfg["project_name"] = "seq"
    cfg["work_dir"] = str(tmp_path / "run")
    cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    cfg["stability"]["kg"] = 0.10
    cfg["sequence"] = dict(cfg.get("sequence") or {}, enabled=True, **seq_kw)
    return cfg


@pytest.fixture
def fast_hydro(monkeypatch):
    real = hydro.compute_parametric_setup

    def quick(c, mesh, out, stability_curves=True):
        return real(c, mesh, out, stability_curves=False)
    monkeypatch.setattr(hydro, "compute_parametric_setup", quick)
    return real


def test_the_levels_coarse_to_fine():
    cfg = {"sequence": {"levels": 5}, "solver": {"convergence": {"tolerance_pct": 0.5}}}
    p = seq.plan(cfg)
    assert [round(r["factor"], 3) for r in p] == [2.52, 2.0, 1.587, 1.26, 1.0]
    assert p[0]["tolerance_pct"] == pytest.approx(2.0) and p[-1]["tolerance_pct"] == pytest.approx(0.5) and p[-1]["last"]
    assert p[0]["iterations"] == 600 and p[-1]["iterations"] is None and p[0]["window"] == 100
    assert [round(r["factor"], 3) for r in seq.plan({"sequence": {"levels": 3, "ratio": 2.0}})] == [4.0, 2.0, 1.0]
    ok, why = seq.free_motion_possible({"sequence": {}, "hull": {"heel_deg": 2.0}})
    assert not ok and "heel" in why


def test_a_pose_comes_back_from_the_hydro_stage_and_g_stays_on_the_ship(tmp_path, fast_hydro):
    cfg = _cfg(tmp_path)
    cfg["hull"]["mesh_file"] = None
    rest_p = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "rest")
    rest = seq.rest_state(rest_p, cfg)
    pose = seq.pose_from_rest(rest, 0.012, 0.5)
    c2 = seq.cfg_for_level(cfg, rest, pose, 1.0, base_params=rest_p)
    assert c2["waterline"]["draft"] is None and c2["waterline"]["waterline_z"] == pytest.approx(pose["waterline_z"])
    assert c2["speed"]["speed_ms"] == pytest.approx(rest_p["speed"]["V"]) and c2["stability"]["x_body"] == pytest.approx(rest["x_body_g"])
    p2 = hydro.compute_parametric_setup(c2, WIGLEY, tmp_path / "pose")
    rel = seq.pose_relative_to_rest(rest, p2)
    assert rel["sinkage_m"] == pytest.approx(0.012, abs=1e-9) and rel["trim_deg"] == pytest.approx(0.5, abs=1e-12)
    # the stern keel goes down by the sinkage less half the length times the trim; the volume grows by A_WP x sinkage
    v = np.asarray(trimesh.load(str(tmp_path / "pose" / "hull_cfd_frame_full.stl")).vertices)
    stern = v[v[:, 0] > v[:, 0].max() - 1e-6]
    T, L = rest["T"], rest["L"]
    assert stern[:, 2].min() == pytest.approx(-(T + 0.012 - 0.5 * L * math.sin(math.radians(0.5))), abs=2e-4)
    assert p2["hydrostatics"]["VOLM"] == pytest.approx(rest["volume"] + rest_p["hydrostatics"]["AWP"] * 0.012, rel=2e-3)
    # G moves with the ship: down by the sinkage, turned with the trim about the rest midship waterline
    g0 = stb.centre_of_gravity(stb.inputs(cfg), rest_p["hydrostatics"], rest_p["baseline_adjustment"])
    g2 = stb.centre_of_gravity(stb.inputs(c2), p2["hydrostatics"], p2["baseline_adjustment"])
    assert g2["lcg_source"].startswith("ship-fixed")
    th = math.radians(0.5)
    assert g2["z_cfd"] == pytest.approx(g0["z_cfd"] * math.cos(th) - 0.012, abs=2e-4)
    # the coefficients keep the hull at rest's reference values, the record of the pose goes to the post stage
    p2 = seq.pin_to_rest(p2, rest, {"level": 2, "of": 5})
    assert p2["reference_values"] == rest_p["reference_values"] and p2["sequence"]["pose"]["trim_deg"] == pytest.approx(0.5)


def test_the_newton_step_finds_the_floating_equilibrium(tmp_path, fast_hydro):
    """A constant extra force and moment on the Wigley: the poses converge to where buoyancy and weight balance."""
    cfg = _cfg(tmp_path)
    cfg["hull"]["mesh_file"] = None
    cfg["stability"]["kg"] = 0.05
    rest_p = hydro.compute_parametric_setup(cfg, WIGLEY, tmp_path / "rest")
    rest = seq.rest_state(rest_p, cfg)
    rho, g = rest["rho"], rest["g"]
    F_c, M_c = -60.0, 8.0                       # down 60 N, bow up 8 N m about G
    s = seq.settings(cfg)
    cur, seen = {"sinkage_m": 0.0, "trim_deg": 0.0}, []
    for it in range(4):
        pz = None if it == 0 else seq.pose_from_rest(rest, cur["sinkage_m"], cur["trim_deg"])
        ck = seq.cfg_for_level(cfg, rest, pz, 1.0, base_params=rest_p)
        pk = seq.pin_to_rest(hydro.compute_parametric_setup(ck, WIGLEY, tmp_path / f"it{it}"), rest, {"level": it})
        cg = stb.centre_of_gravity(stb.inputs(ck), pk["hydrostatics"], pk["baseline_adjustment"])
        st = stb.static_stability(pk["hydrostatics"], cg)
        mom = {"F_hydrodynamic": [0.0, 0.0, F_c], "M_hydrodynamic_about_cg": [0.0, M_c, 0.0], "M_tow_about_cg": [0.0, 0.0, 0.0]}
        att = seq.attitude_at_pose(mom, pk["hydrostatics"], cg, st, rho, g, pk["sequence"])
        seen.append(att)
        cur, _cap = seq.next_pose(rest, cur, att, s)
    # converged: the last two estimates agree, and the residual at the last pose is nil
    assert seen[-1]["sinkage_m"] == pytest.approx(seen[-2]["sinkage_m"], abs=1e-7)
    assert abs(seen[-1]["residual"]["vertical_force_N"]) < 1e-3 * abs(F_c) and abs(seen[-1]["residual"]["pitch_moment_Nm"]) < 1e-2 * abs(M_c)
    # against the linear estimate at rest: within the hull's own non-linearity (a few per cent)
    awp = rest_p["hydrostatics"]["AWP"]
    assert seen[-1]["sinkage_m"] == pytest.approx(-F_c / (rho * g * awp), rel=0.05)
    assert seen[-1]["trim_deg"] < 0                              # a bow-up moment trims the bow up
    # a step is limited to a quarter of the draught
    nxt, capped = seq.next_pose(rest, {"sinkage_m": 0.0, "trim_deg": 0.0}, {"sinkage_m": 1.0, "trim_deg": 0.0}, s)
    assert capped and nxt["sinkage_m"] == pytest.approx(0.25 * rest["T"])


# ------------------------------------------------------------------------------------------------ the whole sequence
class _Solver:
    def exit(self):
        pass


class _Fakes:
    """Stand-ins for the licensed stages; the target attitude is what every level's forces point to."""

    def __init__(self, target=(0.006, -0.12), crash_at=None, interp_ok=True, target_of=None):
        self.target = {"sinkage_m": target[0], "trim_deg": target[1]}
        self.target_of = target_of                     # level number -> (sinkage, trim) the level's forces point to
        self.crash_at, self.interp_ok = crash_at, interp_ok
        self.geometry, self.meshed, self.reads, self.writes, self.runs = [], [], [], [], []

    def install(self, mp):
        mp.setattr(geo, "build_domain", self.build_domain)
        mp.setattr(msh, "mesh_hull_domain", self.mesh)
        mp.setattr(sol, "setup_case", self.setup)
        mp.setattr(sol, "run_case", self.run)
        mp.setattr(sol, "read_interpolation", self.read)
        mp.setattr(sol, "write_interpolation", self.write)
        mp.setattr(post, "post_process", self.post)

    def build_domain(self, cfg, params, cad, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "geometry_manifest.json").write_text(json.dumps({"named_selections": {"ship": 1}}), encoding="utf-8")
        self.geometry.append((str(out_dir), params["baseline_adjustment"]["trim_deg"]))
        return {"preferred_file": str(out_dir / "domain.pmdb")}

    def mesh(self, cfg, params, geom, out_dir, named_selections=None):
        f = float(cfg["mesh"]["size_factor"])
        self.meshed.append(f)
        return {"mesh_file": str(Path(out_dir) / "hull.msh.h5"), "cell_count": int(1.2e6 / f ** 3)}

    def setup(self, cfg, params, mesh_file, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        return {"_solver": _Solver(), "report_file": str(out_dir / "coefficients.out"), "zones": {"fluid": ["fluid"]},
                "iterations": int(cfg["solver"]["iterations"]), "case_setup": str(out_dir / "setup.cas.h5"), "params": params}

    def run(self, cfg, m, out_dir, iterations=None, should_stop=None, interpolated_start=False, between_blocks=None):
        k = len(self.runs) + 1
        if self.crash_at is not None and len(self.runs) + 1 == self.crash_at:
            raise KeyboardInterrupt("the machine went down")
        n = int(iterations or m["iterations"])
        it = np.arange(1, n + 1)
        Path(m["report_file"]).write_text('"r"\n("Iteration" "cd_drag" "rt_drag_force")\n' + "\n".join(f"{i} {0.005 + 0.001 / i:.6e} {10 + 1 / i:.4f}" for i in it) + "\n",
                                          encoding="utf-8")
        self.runs.append({"interpolated": interpolated_start, "iterations": iterations, "stop_on": cfg["solver"]["convergence"].get("stop_on"),
                          "tol": cfg["solver"]["convergence"].get("tolerance_pct"), "x_body": cfg["stability"].get("x_body"),
                          "watched": between_blocks is not None})
        return dict(m, iterations_run=n, stopped="converged" if self.runs[-1]["stop_on"] == "engineering" else None,
                    case_data_final=str(Path(out_dir) / "seq_final.cas.h5"))

    def read(self, solver, path, zones, log):
        self.reads.append(Path(path).name)
        return self.interp_ok

    def write(self, solver, path, zones, log):
        Path(path).write_text("ip", encoding="utf-8")
        self.writes.append(Path(path).name)
        return str(path)

    def post(self, cfg, params, case, out_dir, solver=None, report_file=None, study_point=False):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.target_of is not None:
            t = self.target_of(len(self.runs))
            self.target = {"sinkage_m": t[0], "trim_deg": t[1]}
        res = {"full_ship": {"C_T": 0.0050, "R_total": 10.0, "C_F_ittc57": 0.0035, "C_F": 0.0036, "fn": 0.3},
               "speed": dict(params["speed"]), "hydrostatics": params["hydrostatics"],
               "attitude_estimate": dict(self.target), "attitude_history": {"sinkage_mean_m": self.target["sinkage_m"], "trim_mean_deg": self.target["trim_deg"],
                                                                         "sinkage_band_m": 1e-5, "trim_band_deg": 1e-3},
               "seq_level": (params.get("sequence") or {}).get("level"), "pose": (params.get("sequence") or {}).get("pose")}
        (out_dir / "resistance_results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
        return res


def _rest(cfg, tmp_path):
    work = Path(cfg["work_dir"])
    state = pipe.stage_hydro(cfg, work, {}, False)
    return work, state


def test_the_sequence_runs_coarse_to_fine_and_moves_the_hull(tmp_path, monkeypatch, fast_hydro):
    cfg = _cfg(tmp_path)
    work, state = _rest(cfg, tmp_path)
    fk = _Fakes()
    fk.install(monkeypatch)
    state = pipe.stage_sequence(cfg, work, state, False, iterations=300)
    s = json.loads((work / "sequence" / "sequence_results.json").read_text(encoding="utf-8"))
    rows = s["levels"]
    assert [round(r["factor"], 3) for r in rows] == [2.52, 2.0, 1.587, 1.26, 1.0]
    assert [r["started_from"] for r in rows] == ["initialisation"] + ["interpolated"] * 4 and s["interpolated"] == 4
    # the last level writes its solution too (it may be solved again); it settled, so the file goes when the sequence ends
    assert fk.reads == ["seq_level1.ip", "seq_level2.ip", "seq_level3.ip", "seq_level4.ip"] and len(fk.writes) == 5
    assert not (work / "sequence" / "seq_level5.ip").exists() and [r["watched"] for r in fk.runs] == [True] * 4 + [False]
    # the coarse levels stop on the steady drag with their own tolerance and cap; the last on the run's own policy and count
    assert [r["stop_on"] for r in fk.runs[:4]] == ["engineering"] * 4 and fk.runs[0]["tol"] == pytest.approx(2.0)
    assert fk.runs[0]["iterations"] == 600 and fk.runs[-1]["iterations"] == 300 and fk.runs[-1]["stop_on"] == cfg["solver"]["convergence"]["stop_on"]
    assert [r["interpolated"] for r in fk.runs] == [False, True, True, True, True]
    # the hull is moved after level 1 to where the forces point, and stays there (the domain built for the rest and that pose)
    assert rows[0]["pose_sinkage_m"] == 0.0 and rows[1]["pose_sinkage_m"] == pytest.approx(0.006) and rows[4]["pose_trim_deg"] == pytest.approx(-0.12)
    assert len(fk.geometry) == 2 and s["settled"] is True
    # the last level is the run's: its folders, its parameters with the pose, the state the reports read
    p = json.loads((work / "hydro" / "hull_params.json").read_text(encoding="utf-8"))
    assert p["sequence"]["level"] == 5 and p["sequence"]["pose"]["sinkage_m"] == pytest.approx(0.006, abs=1e-9)
    assert state["case_data_final"].endswith("seq_final.cas.h5") and state["hull_params"] == str(work / "hydro" / "hull_params.json")
    res = json.loads((work / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert res["sequence"]["n_levels"] == 5 and res["sequence"]["levels"][2]["started_from"] == "interpolated"
    assert (work / "sequence" / "sequence_history.png").is_file() and (work / "sequence" / "sequence_history.csv").is_file()
    hist = np.loadtxt(work / "sequence" / "sequence_history.csv", delimiter=",", skiprows=1)
    assert len(hist) == 4 * 600 + 300 and json.loads((work / "sequence" / "sequence_state.json").read_text(encoding="utf-8"))["finished"]
    # a later stage of the run accepts the last level's parameters for the run's own configuration
    assert pipe._params(state, False, cfg)["sequence"]["level"] == 5


def test_an_interrupted_sequence_goes_on_from_its_next_level(tmp_path, monkeypatch, fast_hydro):
    cfg = _cfg(tmp_path)
    work, state = _rest(cfg, tmp_path)
    fk = _Fakes(crash_at=3)
    fk.install(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        pipe.stage_sequence(cfg, work, dict(state), False)
    st = json.loads((work / "sequence" / "sequence_state.json").read_text(encoding="utf-8"))
    assert len(st["rows"]) == 2 and not st["finished"] and st["next_pose"]["sinkage_m"] == pytest.approx(0.006)
    fk2 = _Fakes()
    fk2.install(monkeypatch)
    pipe.stage_sequence(cfg, work, dict(state), False)
    assert len(fk2.runs) == 3 and fk2.reads[0] == "seq_level2.ip"            # levels 3 to 5, from level 2's solution
    rows = json.loads((work / "sequence" / "sequence_results.json").read_text(encoding="utf-8"))["levels"]
    assert [r["level"] for r in rows] == [1, 2, 3, 4, 5]
    # a different set-up starts afresh
    cfg2 = copy.deepcopy(cfg)
    cfg2["sequence"]["level_iterations"] = 500
    fk3 = _Fakes()
    fk3.install(monkeypatch)
    pipe.stage_sequence(cfg2, work, pipe.stage_hydro(cfg2, work, {}, False), False)
    assert len(fk3.runs) == 5


def test_a_level_that_cannot_be_interpolated_starts_from_the_initialisation(tmp_path, monkeypatch, fast_hydro):
    cfg = _cfg(tmp_path, levels=2, free_motion=False)
    work, state = _rest(cfg, tmp_path)
    fk = _Fakes(interp_ok=False)
    fk.install(monkeypatch)
    pipe.stage_sequence(cfg, work, state, False)
    rows = json.loads((work / "sequence" / "sequence_results.json").read_text(encoding="utf-8"))["levels"]
    assert [r["started_from"] for r in rows] == ["initialisation", "initialisation"] and fk.runs[1]["interpolated"] is False
    assert len(fk.geometry) == 1 and rows[1]["pose_sinkage_m"] == 0.0           # the hull fixed: one domain for both meshes


def test_the_residual_rule_is_off_after_an_interpolated_start():
    mon = convergence.ConvergenceMonitor(convergence.ConvergenceSettings())
    mon.residual_divergence = False
    for i in range(1, 80):                      # residuals far above 1 after a start from a good field: no blow-up
        mon.feed({"iteration": i, "residuals": {"continuity": 50.0 if i > 40 else 1e-2}, "monitors": {"cd_drag": 0.005}})
    assert mon.diverged() is None and mon.healthy()
    mon2 = convergence.ConvergenceMonitor(convergence.ConvergenceSettings())
    for i in range(1, 80):
        mon2.feed({"iteration": i, "residuals": {"continuity": 50.0 if i > 40 else 1e-2}, "monitors": {"cd_drag": 0.005}})
    assert mon2.diverged()


def test_the_free_attitude_of_a_pose_is_reported_against_the_rest():
    seq_p = {"rest": {"volume": 0.076, "weight": 0.0, "L": 3.0, "T": 0.19, "x_fp": -1.5, "x_ap": 1.5, "trim_deg": 0.0},
             "pose": {"sinkage_m": 0.005, "trim_deg": -0.1}, "L_rest": 3.0}
    hyd = {"VOLM": 0.076, "AWP": 0.6, "LCB": 0.0, "LCF": 0.0, "BML": 3.6}
    cg = {"x_cfd": 0.0}
    mom = {"F_hydrodynamic": [0.0, 0.0, 0.0], "M_hydrodynamic_about_cg": [0.0, 0.0, 0.0], "M_tow_about_cg": [0.0, 0.0, 0.0]}
    a = seq.attitude_at_pose(mom, hyd, cg, {"GM_L": 3.5}, 1000.0, 9.81, seq_p)
    assert a["sinkage_m"] == pytest.approx(0.005) and a["trim_deg"] == pytest.approx(-0.1)          # in balance: the pose itself
    assert a["sinkage_fp_m"] == pytest.approx(0.005 - 1.5 * math.tan(math.radians(0.1)))           # a bow-up trim lifts the bow
    a2 = seq.attitude_at_pose(dict(mom, F_hydrodynamic=[0.0, 0.0, -100.0]), hyd, cg, {"GM_L": 3.5}, 1000.0, 9.81, seq_p)
    assert a2["sinkage_m"] == pytest.approx(0.005 + 100.0 / (1000.0 * 9.81 * 0.6))


def test_the_reports_and_the_deck_show_the_sequence(tmp_path):
    from pptx import Presentation

    from hullres import report_pptx
    from hullres.report_html import build_html_report
    from hullres.report_pdf import build_report
    from test_report_html import _run_folder

    work = _run_folder(tmp_path)
    rows = [{"level": k, "factor": f, "cell_count": int(1.2e6 / f ** 3), "iterations": 600 if k < 3 else 300, "started_from": "initialisation" if k == 1 else "interpolated",
             "ended": "converged", "C_T": 0.0049 + 1e-5 * k, "sinkage_m": 0.006, "trim_deg": -0.12, "pose_sinkage_m": 0.0 if k == 1 else 0.006,
             "pose_trim_deg": 0.0 if k == 1 else -0.12} for k, f in ((1, 2.0), (2, 1.26), (3, 1.0))]
    summ = {"levels": rows, "n_levels": 3, "free_motion": True, "interpolated": 2, "settled": True,
            "final_change": {"settled": True, "sinkage_change_m": 1e-5, "tolerance_sinkage_m": 3e-4, "trim_change_deg": 0.001}}
    summ["figure"] = seq.history_figure({"iteration": np.arange(1.0, 1501.0), "cd_drag": 0.005 + 0 * np.arange(1500.0), "changes": [601, 1201]},
                                        rows, work / "sequence" / "sequence_history.png")
    rp = work / "post" / "resistance_results.json"
    res = json.loads(rp.read_text(encoding="utf-8"))
    res["sequence"] = seq.result_block(summ)
    rp.write_text(json.dumps(res, default=float), encoding="utf-8")
    pp = work / "hydro" / "hull_params.json"
    params = json.loads(pp.read_text(encoding="utf-8"))
    params["baseline_adjustment"] = {"trim_deg": -0.12, "heel_deg": 0.0, "drift_deg": 0.0}
    params["sequence"] = {"level": 3, "of": 3, "pose": {"sinkage_m": 0.006, "trim_deg": -0.12}, "rest": {"trim_deg": 0.0}}
    pp.write_text(json.dumps(params, default=float), encoding="utf-8")
    cfg = {"project_name": "t", "report": {"html_plotlyjs": "cdn"}}
    html = build_html_report(cfg, work).read_text(encoding="utf-8")
    assert "Mesh sequence" in html and "Solved at (mesh sequence)" in html and "sinkage 6 mm (down +) and trim -0.12 deg" in html
    assert "Static attitude</td><td>trim 0 deg" in html.replace("<td class=\"b\">", "<td>") or "trim 0 deg, heel" in html
    assert build_report(cfg, work).stat().st_size > 10_000
    prs = Presentation(str(report_pptx.build_deck(cfg, work)))
    titles = [next((sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text), "") for s in prs.slides]
    assert "Mesh sequence" in titles
    cells = [c.text for s in prs.slides for sh in s.shapes if sh.has_table for r in sh.table.rows for c in r.cells]
    assert "Solved at (mesh sequence)" in cells and "the mesh before" in cells


def _posed_post(tmp_path, cfg_post, with_sequence_record=False):
    """The real post stage on a mock Fluent session for a hull solved at a pose of the sequence."""
    from test_smoke_mock_sessions import make_solver

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    stl = ROOT / "examples" / "wigley" / "wigley_half.stl"
    rest_p = hydro.compute_parametric_setup(cfg, stl, tmp_path / "rest")
    rest = seq.rest_state(rest_p, cfg)
    pose = seq.pose_from_rest(rest, 0.006, -0.1)
    c_lv = seq.cfg_for_level(cfg, rest, pose, 1.0, base_params=rest_p)
    params = seq.pin_to_rest(hydro.compute_parametric_setup(c_lv, stl, tmp_path / "run" / "hydro"), rest, {"level": 5, "of": 5, "factor": 1.0})
    zones = {"pressure_inlet": ["inflow_1"], "pressure_outlet": ["outflow_1"], "wall": ["ship_1"],
             "symmetry": ["side_1", "midplane", "top", "bottom"], "interior": ["interface", "interior-fluid"], "velocity_inlet": [], "outflow": []}
    solver = make_solver(zones)
    rf = tmp_path / "run" / "solver" / "coefficients.out"
    rf.parent.mkdir(parents=True, exist_ok=True)
    it = np.arange(1, 401)
    rf.write_text('"Iteration" "cd_drag" "rt_drag_force" "cz_vertical" "cm_pitch"\n'
                  + "\n".join(f"{i} {0.0049 + 0.001 / i:.6e} {3.6 + 1 / i:.5f} {0.5 + 0.01 * np.sin(i / 20):.6f} {0.001 * np.cos(i / 20):.6f}" for i in it) + "\n",
                  encoding="utf-8")
    if with_sequence_record:
        (tmp_path / "run" / "sequence").mkdir(parents=True, exist_ok=True)
        (tmp_path / "run" / "sequence" / "sequence_results.json").write_text(json.dumps({"n_levels": 5, "free_motion": True, "levels": [{"level": 5}]}), encoding="utf-8")
    out = post.post_process(cfg_post(cfg, c_lv), params, None, tmp_path / "run" / "post", solver=solver, report_file=rf)
    return out, rest, rest_p, params


def test_the_post_stage_of_a_posed_hull_reports_against_the_rest(tmp_path):
    r, rest, rest_p, params = _posed_post(tmp_path, lambda cfg, c_lv: c_lv)
    at = r["attitude_estimate"]
    assert at["pose"]["sinkage_m"] == pytest.approx(0.006, abs=1e-9) and at["pose"]["trim_deg"] == pytest.approx(-0.1)
    assert at["sinkage_m"] == pytest.approx(at["pose"]["sinkage_m"] + at["residual"]["sinkage_m"])
    assert at["trim_deg"] == pytest.approx(at["pose"]["trim_deg"] + at["residual"]["trim_deg"])
    # the run's hydrostatics and stability are the ship's at rest; the pose solved at is kept beside them
    assert r["hydrostatics"]["VOLM"] == pytest.approx(rest["volume"]) and r["hydrostatics_solved"]["VOLM"] > rest["volume"]
    assert r["stability"] == rest_p["stability"] and r["stability_solved"]["cg"]["lcg_source"].startswith("ship-fixed")
    assert r["attitude_modelled"]["trim_deg"] == 0.0 and r["attitude_solved"]["sinkage_m"] == pytest.approx(0.006, abs=1e-9)
    # the coefficients use the hull at rest; the window means feed the next pose; the figures and the record are written
    assert r["fluent"]["wetted_area_model"] == pytest.approx(rest_p["reference_values"]["area"])
    ah = r["attitude_history"]
    assert ah["sinkage_mean_m"] is not None and ah["trim_mean_deg"] is not None
    names = {Path(f).name for f in r["figures"]}
    assert {"attitude_history.png", "forces_history.png", "convergence_cd_cf.png"} <= names
    saved = json.loads((tmp_path / "run" / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert saved["attitude_estimate"]["pose"]["trim_deg"] == pytest.approx(-0.1)


def test_a_re_post_with_the_runs_own_configuration_keeps_g_on_the_ship_and_the_sequence(tmp_path):
    """stage_post / stage_continue on a sequence run folder pass the user's configuration (no stability.x_body)."""
    r, rest, rest_p, params = _posed_post(tmp_path, lambda cfg, c_lv: cfg, with_sequence_record=True)
    assert r["stability_solved"]["cg"]["lcg_source"].startswith("ship-fixed")
    assert r["sequence"]["n_levels"] == 5
    assert r["attitude_estimate"]["pose"]["sinkage_m"] == pytest.approx(0.006, abs=1e-9)
def test_the_last_mesh_is_solved_again_when_the_attitude_has_not_settled(tmp_path, monkeypatch, fast_hydro):
    """The last mesh points to a sinkage 3 mm away from the mesh before: it is solved once more, at that pose, from its
    own solution; the first last mesh's history is kept apart and the reports show one more mesh of the same size."""
    cfg = _cfg(tmp_path)
    work, state = _rest(cfg, tmp_path)
    fk = _Fakes(target_of=lambda k: (0.006, -0.12) if k < 5 else (0.009, -0.12))
    fk.install(monkeypatch)
    pipe.stage_sequence(cfg, work, state, False, iterations=300)
    s = json.loads((work / "sequence" / "sequence_results.json").read_text(encoding="utf-8"))
    rows = s["levels"]
    assert len(rows) == 6 and rows[-1]["repeat"] and not rows[-2]["repeat"] and s["repeats"] == 1
    assert rows[-1]["factor"] == pytest.approx(1.0) and rows[-1]["pose_sinkage_m"] == pytest.approx(0.009)
    assert fk.reads[-1] == "seq_level5.ip" and s["settled"] is True                      # from the last mesh's own solution
    assert Path(rows[-2]["report_file"]).is_file() and "5_level5" in rows[-2]["report_file"]
    assert fk.runs[-1]["iterations"] == 300 and len(fk.geometry) == 3                    # the domain built again at the new pose
    md = (work / "sequence" / "sequence_results.md").read_text(encoding="utf-8")
    assert "6 (again)" in md and "Wall time" in md
    from hullres import scene_words

    assert "solved once more" in scene_words.sequence_intro(s)
    # one repeat at most (repeat_last 1): a last mesh that keeps moving ends the sequence, not settled
    cfg2 = _cfg(tmp_path / "b")
    work2, st2 = _rest(cfg2, tmp_path)
    fk2 = _Fakes(target_of=lambda k: (0.006, -0.12) if k < 5 else (0.006 + 0.003 * (k - 4), -0.12))
    fk2.install(monkeypatch)
    pipe.stage_sequence(cfg2, work2, st2, False, iterations=300)
    s2 = json.loads((work2 / "sequence" / "sequence_results.json").read_text(encoding="utf-8"))
    assert len(s2["levels"]) == 6 and s2["settled"] is False


def test_a_coarse_mesh_waits_for_its_sinkage_and_trim(tmp_path, fast_hydro):
    """The drag has settled but the vertical force still drifts: the level goes on; once the loads are steady over the
    window it stops.  Without the attitude monitors the drag alone decides."""
    cfg = _cfg(tmp_path)
    work, _state = _rest(cfg, tmp_path)
    params = json.loads((work / "hydro" / "hull_params.json").read_text(encoding="utf-8"))
    s = seq.settings(cfg)
    lv = seq.plan(cfg, params)[0]
    s["_last_tolerance_pct"] = seq.plan(cfg, params)[-1]["tolerance_pct"]
    rest = seq.rest_state(params, cfg)
    rf = tmp_path / "coefficients.out"

    def write(cz):
        it = np.arange(1, len(cz) + 1)
        rf.write_text('"r"\n("Iteration" "cd_drag" "rt_drag_force" "cz_vertical" "cm_pitch")\n'
                      + "\n".join(f"{i} 0.005 10.0 {z:.8e} 0.001" for i, z in zip(it, cz)) + "\n", encoding="utf-8")

    class Conv:
        def should_stop(self):
            return True
    w = seq.AttitudeWatch(cfg, params, rf, lv, s, rest, {"sinkage_m": 0.0, "trim_deg": 0.0})
    assert w.ok and w.tol_s == pytest.approx(4.0 * 1e-4 * rest["L"])               # loosened like the drag tolerance (2 % / 0.5 %)
    write(0.02 + 0.02 * np.linspace(0, 1, 300))                                     # a drifting vertical force: mm of sinkage
    assert w(300, Conv()) is None and w.state["drag_settled_at"] == 300 and w.state["sinkage_band_m"] > w.tol_s
    write(np.full(300, 0.03))
    assert w(320, Conv()) == "stop" and w.state["settled_at"] == 320
    rf.write_text('"r"\n("Iteration" "cd_drag")\n' + "\n".join(f"{i} 0.005" for i in range(1, 300)) + "\n", encoding="utf-8")
    w2 = seq.AttitudeWatch(cfg, params, rf, lv, s, rest, {"sinkage_m": 0.0, "trim_deg": 0.0})
    assert w2(300, Conv()) == "stop" and w2.state["settled_at"] is None             # no attitude monitors: the drag decides
