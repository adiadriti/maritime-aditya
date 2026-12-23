"""0.13.0: the self-propelled run — the hook between the solver's blocks, the two phases on stand-ins for Fluent
(the bare hull, then the disk and the rpm loop), the set-up checks of a working propeller, the runs that refuse it."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import run_hull_resistance as pipe
from hullres import post_pyfluent as post
from hullres import powering as pw
from hullres import propeller as pr
from hullres import solver_pyfluent as sol

ROOT = Path(__file__).resolve().parents[1]
TABLE = [[0.0, 0.40, 0.050], [0.3, 0.30, 0.042], [0.6, 0.18, 0.031], [0.9, 0.04, 0.017], [1.0, -0.01, 0.012]]


def _cfg(tmp_path, **prop):
    cfg = pipe.resolve_config_paths(yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8")), ROOT)
    cfg["work_dir"] = str(tmp_path / "run")
    cfg["database"]["path"] = str(tmp_path / "index.sqlite")
    cfg["propeller"].update({"model": "disk", "open_water": {"source": "table", "table": TABLE}}, **prop)
    cfg["domain"]["symmetry"] = "auto"
    return cfg


def _solver():
    """A stand-in session with the one setting phase 2 changes: the file of the coefficient report."""
    rf = SimpleNamespace(file_name="coefficients.out")
    return SimpleNamespace(settings=SimpleNamespace(solution=SimpleNamespace(monitor=SimpleNamespace(report_files={"coefficients-rfile": rf}))))


def _params():
    return {"propeller": {"x": 1.4, "y": 0.0, "z": -0.12, "diameter": 0.1, "hub_diameter": 0.018}, "speed": {"V": 1.2},
            "fluids": {"water": {"rho": 998.2}}, "symmetry": {"force_factor": 1.0}, "reference_values": {"area": 1.3}}


def _stub_run_case(calls):
    def run_case(c, m, out, n, should_stop=None, seed=None, between_blocks=None, final_name=None, interpolated_start=False):
        calls.append({"out": Path(out), "report_file": m.get("report_file")})
        m = dict(m, iterations_run=n, iterations_total=(seed or {}).get("before", 0) + n, zones={"fluid": ["fluid"]},
                 case_data_final=str(Path(out) / (final_name or "w_final.cas.h5")))
        m.setdefault("report_file", str(Path(out) / "coefficients.out"))
        if between_blocks is not None:
            conv = type("C", (), {"state": {"engineering": {"converged": False}}})()
            for k in range(1, 30):
                if between_blocks(m["iterations_total"] - n + 20 * k, conv) == "stop":
                    return dict(m, stopped="converged", iterations_run=20 * k)
        return m
    return run_case


def test_the_hook_between_blocks_steers_and_ends_the_solve(tmp_path):
    from test_smoke_mock_sessions import make_solver

    from hullres.hydrostatics import compute_parametric_setup

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    cfg["solver"]["stop_check_every"] = 20
    params = compute_parametric_setup(cfg, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "hydro", stability_curves=False)
    zones = {"pressure_inlet": ["inflow_1"], "pressure_outlet": ["outflow_1"], "wall": ["ship_1"], "symmetry": ["side_1", "midplane", "top", "bottom"],
             "interior": ["interface", "interior-fluid"], "velocity_inlet": [], "outflow": []}
    solver = make_solver(zones)
    m = sol.setup_case(cfg, params, "dummy.msh.h5", tmp_path / "solver", solver=solver)
    seen = []

    def hook(done, conv):
        seen.append(done)
        return "stop" if done >= 40 else None
    m = sol.run_case(cfg, m, tmp_path / "solver", iterations=100, between_blocks=hook, final_name="w_selfprop.cas.h5")
    assert seen == [20, 40] and m["stopped"] == "converged" and m["iterations_run"] == 40
    assert m["case_data_final"].endswith("w_selfprop.cas.h5")
    # a hook that fails does not end the solve
    m2 = sol.setup_case(cfg, params, "dummy.msh.h5", tmp_path / "solver2", solver=make_solver(zones))
    m2 = sol.run_case(cfg, m2, tmp_path / "solver2", iterations=60, between_blocks=lambda d, c: 1 / 0)
    assert m2["iterations_run"] == 60


def test_the_two_phases_find_the_self_propulsion_point(tmp_path, monkeypatch):
    """Stand-ins for Fluent: the bare hull resists R0; with the disk the hull resists R0 + t0 T; the inflow plane
    sees the speed of advance plus the disk's own induction; the discrete disk carries 90 % of the load it is set to."""
    cfg = _cfg(tmp_path)
    cfg["powering"].update(window=10)
    D, V, w, t0, R0, rho = 0.10, 1.2, 0.25, 0.18, 9.0, 998.2
    params = {"propeller": {"x": 1.4, "y": 0.0, "z": -0.12, "diameter": D, "hub_diameter": 0.18 * D}, "speed": {"V": V},
              "fluids": {"water": {"rho": rho}}, "symmetry": {"force_factor": 1.0}, "reference_values": {"area": 1.3}}
    g = pw.disk_geometry(params, cfg)
    kappa = 0.9
    plant = {"T_set": 0.0, "R": R0, "calls": []}

    def run_case(c, m, out, n, should_stop=None, seed=None, between_blocks=None, final_name=None, interpolated_start=False):
        plant["calls"].append({"n": n, "stop_on": c["solver"]["convergence"]["stop_on"], "retry": c["solver"].get("divergence_retry", {}).get("enabled"),
                               "seed": seed, "final_name": final_name})
        plant["calls"][-1]["out"] = Path(out)
        m = dict(m, iterations_run=n, iterations_total=(seed or {}).get("before", 0) + n, zones={"fluid": ["fluid"]},
                 case_data_final=str(Path(out) / (final_name or "w_final.cas.h5")))
        m.setdefault("report_file", str(Path(out) / "c.out"))
        if between_blocks is None:
            return m
        conv = type("C", (), {"state": {"engineering": {"converged": True}}})()
        for k in range(1, 60):
            plant["R"] = R0 + t0 * kappa * plant["T_set"]                       # the hull feels the thrust the cells carry
            if between_blocks(m["iterations_total"] - n + 20 * k, conv) == "stop":
                return dict(m, stopped="converged", iterations_run=20 * k)
        return m

    def post_process(c, p, case, out, solver=None, report_file=None, study_point=False):
        Path(out).mkdir(parents=True, exist_ok=True)
        return {"full_ship": {"R_total": R0, "C_T": 0.005, "wetted_area": 1.3}, "nominal_wake": {"w_nominal": w}}   # the same wake at both planes

    monkeypatch.setattr(sol, "run_case", run_case)
    monkeypatch.setattr(post, "post_process", post_process)
    monkeypatch.setattr(pw, "setup_disk", lambda solver, c, p, z, log, geometry=None: {"enabled": True, "where": "mixture of fluid", "messages": [],
                                                                          "applied_report": "T_applied"})
    monkeypatch.setattr(pw, "set_load", lambda solver, T, Q: plant.__setitem__("T_set", T))
    monkeypatch.setattr(pw, "applied_thrust", lambda solver, names=None: kappa * plant["T_set"])
    monkeypatch.setattr(pw, "_drag_mean", lambda f, after, window, factor: plant["R"])
    monkeypatch.setattr(pw, "_drag_mean_of", lambda f, after, window, factor: plant["R"])
    V_A = V * (1 - w)
    monkeypatch.setattr(pw, "inflow_speed", lambda solver, geo, **k: V_A + pr.induced_annulus_mean(kappa * plant["T_set"], rho, g["R"], g["hub_ratio"], V_A, g["inflow_offset"]))
    session = _solver()
    out = pw.run(cfg, params, {"_solver": session}, tmp_path / "solver", tmp_path / "post", log=lambda *a: None)
    p = out["powering"]
    # phase 1 ends on the steady drag; phase 2 lets the loop decide, without retries, into its own case
    c1, c2 = plant["calls"]
    assert c1["stop_on"] == "engineering" and c2["stop_on"] == "none" and c2["retry"] is False and c2["final_name"].endswith("_selfprop.cas.h5")
    assert c2["seed"]["before"] == c1["n"]
    # phase 2 in its own folder and report file: solver/ keeps the bare hull's, and the run's case is the bare hull's
    sp_dir = (tmp_path / "solver" / "selfprop").resolve()
    assert c1["out"] == tmp_path / "solver" and c2["out"] == sp_dir
    assert Path(session.settings.solution.monitor.report_files["coefficients-rfile"].file_name) == sp_dir / "coefficients.out"
    assert out["manifest"]["report_file"] == str(sp_dir / "coefficients.out") and out["bare_manifest"]["report_file"].endswith("c.out")
    assert out["bare_manifest"]["case_data_final"].endswith("w_final.cas.h5") and "selfprop" not in out["bare_manifest"]["case_data_final"]
    # the point: the thrust the hull actually feels balances the resistance (F_D = 0 at ship scale here)
    T_felt = kappa * plant["T_set"]
    assert p["settled"] and T_felt == pytest.approx(R0 / (1 - t0), rel=0.02)
    assert p["renorm"] == pytest.approx(1 / kappa, rel=0.02) and p["w_T"] == pytest.approx(w, abs=0.01) and p["t"] == pytest.approx(t0, abs=0.02)
    saved = json.loads((tmp_path / "post" / "powering.json").read_text(encoding="utf-8"))
    assert saved["rpm"] == pytest.approx(p["rpm"]) and json.loads((sp_dir / "powering_state.json").read_text(encoding="utf-8"))["history"]
    assert (tmp_path / "post" / "powering_history.png").is_file()


class _Coll(dict):
    """A Fluent named-object collection: items by name, get_object_names, create."""
    def get_object_names(self):
        return list(self.keys())

    def create(self, name):
        self[name] = SimpleNamespace()


class _Sources:
    def __init__(self, terms):
        self.enable = False
        self.terms = _Coll({t: [] for t in terms})


class _Zone:
    def __init__(self, mixture_ok=True):
        if mixture_ok:
            self.phase = {"mixture": SimpleNamespace(sources=_Sources(["x-momentum", "y-momentum", "z-momentum", "k", "omega"]))}
        else:
            self.phase = {}

    @property
    def sources(self):                                   # inactive in a VOF case, as the live probe found
        raise RuntimeError("is currently inactive")


def _fake_session(zone_ok):
    rd = SimpleNamespace(single_valued_expression=_Coll())
    zones = {z: _Zone(ok) for z, ok in zone_ok.items()}
    S = SimpleNamespace(setup=SimpleNamespace(named_expressions=_Coll(), cell_zone_conditions=SimpleNamespace(fluid=zones)),
                        solution=SimpleNamespace(report_definitions=rd), results=SimpleNamespace(surfaces=SimpleNamespace(plane_surface=_Coll())))
    return SimpleNamespace(settings=S)


def test_the_disk_goes_on_every_fluid_zone(tmp_path):
    """The live probe found a VOF case with two fluid zones (water and air): the disk is set on both, with one thrust
    report per zone, and the applied thrust is their sum."""
    cfg = _cfg(tmp_path)
    s = _fake_session({"fluid_water": True, "fluid_air": True})
    info = pw.setup_disk(s, cfg, _params(), {"fluid": ["fluid_water", "fluid_air"]}, lambda *a: None)
    assert info["enabled"] and info["zones"] == ["fluid_water", "fluid_air"] and info["applied_report"] == ["T_applied_1", "T_applied_2"]
    for z in ("fluid_water", "fluid_air"):
        src = s.settings.setup.cell_zone_conditions.fluid[z].phase["mixture"].sources
        assert src.enable is True and src.terms["x-momentum"] == [{"option": "value", "value": "prop_src_x"}]
        assert src.terms["z-momentum"] == [{"option": "value", "value": "prop_src_z"}] and src.terms["k"] == []
    rd = s.settings.solution.report_definitions
    assert rd.single_valued_expression["T_applied_2"]["definition"] == "VolumeInt(prop_src_x, ['fluid_air'])"
    assert s.settings.results.surfaces.plane_surface["prop-inflow"].x == pytest.approx(1.4 - 0.5 * 0.1)
    rd.compute = lambda report_defs: [{report_defs[0]: [0.3 if report_defs[0].endswith("1") else 0.05]}]
    assert pw.applied_thrust(s, info["applied_report"]) == pytest.approx(0.35)
    rd.compute = lambda report_defs: (_ for _ in ()).throw(RuntimeError("not defined"))
    assert pw.applied_thrust(s, info["applied_report"]) is None
    # a zone that cannot take the sources: the disk is not switched on (part of it could sit in that zone)
    s2 = _fake_session({"fluid_water": True, "fluid_air": False})
    info2 = pw.setup_disk(s2, cfg, _params(), {"fluid": ["fluid_water", "fluid_air"]}, lambda *a: None)
    assert not info2["enabled"] and any("fluid_air" in m for m in info2["messages"])


def test_the_inflow_is_an_area_mean_over_the_annulus(tmp_path, monkeypatch):
    """Slow water in the top half of the annulus, sampled by a coarse regular grid plus many points packed there (as
    the prism cells of a boundary layer are): the area mean stays the true mean, the plain mean of the points does not."""
    g = pw.place_inflow(pw.disk_geometry(_params(), _cfg(tmp_path)), None)
    R, zc = g["R"], g["z"]
    yy, zz = np.meshgrid(np.arange(-1.5 * R, 1.5 * R, R / 12), np.arange(zc - 1.5 * R, zc + 1.5 * R, R / 12))
    reg = np.column_stack([np.full(yy.size, g["inflow_x"]), yy.ravel(), zz.ravel()])
    rng = np.random.default_rng(1)
    th, rr = rng.uniform(-1.2, 1.2, 4000), rng.uniform(0.2 * R, R, 4000)
    dense = np.column_stack([np.full(4000, g["inflow_x"]), rr * np.sin(th), zc + rr * np.cos(th)])
    dense = dense[dense[:, 2] > zc + 0.5 * R]
    pts = np.vstack([reg, dense])

    def field(p):
        return np.where(p[:, 2] > zc + 0.5 * R, 0.3, 1.0)
    monkeypatch.setattr(post, "_plane_samples", lambda solver, name, fields: (pts, {"u": field(pts)}))
    from hullres import wake as wk

    d = wk.PropellerDisk(x=g["inflow_x"], z=zc, diameter=g["D"], hub_diameter=g["hub_ratio"] * g["D"], n_radial=200, n_circ=720)
    _r, _t, Y, Z, dA = wk.polar_grid(d)
    true = float((np.where(Z > zc + 0.5 * R, 0.3, 1.0) * dA).sum() / dA.sum())
    det = {}
    v = pw.inflow_speed(None, g, details=det)
    assert v == pytest.approx(true, abs=0.03) and det["wetted_fraction"] == pytest.approx(1.0)
    assert det["plain_mean"] < true - 0.15                               # what the first version would have read


def test_the_inflow_plane_moves_clear_of_the_hull(tmp_path):
    import trimesh

    g0 = pw.disk_geometry(_params(), _cfg(tmp_path))
    D, R = g0["D"], g0["R"]
    assert pw.place_inflow(g0, None)["inflow_offset_over_D"] == pytest.approx(0.5)
    # a skeg-like block over the top of the annulus from 0.6 D to 0.36 D ahead of the disk
    x0, x1 = g0["x"] - 0.6 * D, g0["x"] - 0.36 * D
    box = trimesh.creation.box(extents=[x1 - x0, 2 * D, 2 * R], transform=trimesh.transformations.translation_matrix(
        [0.5 * (x0 + x1), 0.0, g0["z"] + 0.3 * R + R]))
    g = pw.place_inflow(g0, box)
    assert pw.blocked_fraction(box, g0["x"] - 0.5 * D, g0) > 0.05
    assert g["inflow_moved"] and g["inflow_offset_over_D"] == pytest.approx(0.35) and g["inflow_blocked"] <= 0.05
    assert g["inflow_x"] == pytest.approx(g0["x"] - 0.35 * D) and g["inflow_offset"] == pytest.approx(-0.35 * D)
    # a hull over the whole range: the plane stops at 0.2 D and the blocked cells are left out of the mean
    big = trimesh.creation.box(extents=[D, 2 * D, 2 * R], transform=trimesh.transformations.translation_matrix(
        [g0["x"] - 0.5 * D, 0.0, g0["z"] + 0.3 * R + R]))
    gb = pw.place_inflow(g0, big)
    assert gb["inflow_offset_over_D"] == pytest.approx(0.2) and gb["inflow_blocked"] > 0.05


def test_a_disk_that_cannot_be_set_leaves_the_resistance(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    params = {"propeller": {"x": 1.4, "y": 0.0, "z": -0.12, "diameter": 0.1}, "speed": {"V": 1.2}, "fluids": {"water": {"rho": 998.2}},
              "symmetry": {"force_factor": 1.0}, "reference_values": {"area": 1.3}}
    monkeypatch.setattr(sol, "run_case", lambda c, m, out, n, **k: dict(m, iterations_run=n, report_file="c.out", zones={}))
    monkeypatch.setattr(post, "post_process", lambda *a, **k: {"full_ship": {"R_total": 9.0, "C_T": 0.005}})
    monkeypatch.setattr(pw, "_drag_mean", lambda *a: None)
    monkeypatch.setattr(pw, "_drag_mean_of", lambda *a: None)
    monkeypatch.setattr(pw, "setup_disk", lambda *a, **k: {"enabled": False, "messages": ["mixture of fluid: no x-momentum term; terms offered: ['mass']"]})
    out = pw.run(cfg, params, {"_solver": object()}, tmp_path / "s", tmp_path / "p", log=lambda *a: None)
    assert out["powering"] is None and out["results"]["full_ship"]["R_total"] == 9.0 and "terms offered" in out["why"]


def test_a_disk_that_does_not_act_ends_the_phase_with_the_reason(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(post, "post_process", lambda *a, **k: {"full_ship": {"R_total": 9.0, "C_T": 0.005}})
    monkeypatch.setattr(pw, "set_load", lambda *a: None)
    monkeypatch.setattr(pw, "inflow_speed", lambda *a, **k: 0.9)
    monkeypatch.setattr(pw, "_drag_mean", lambda *a: 9.5)
    monkeypatch.setattr(pw, "_drag_mean_of", lambda *a: 9.5)

    def go(name, applied_report="T_applied", applied=0.0, drag=9.5):
        calls = []
        monkeypatch.setattr(sol, "run_case", _stub_run_case(calls))
        monkeypatch.setattr(pw, "setup_disk", lambda *a, **k: {"enabled": True, "where": "mixture of fluid", "messages": [], "applied_report": applied_report})
        monkeypatch.setattr(pw, "applied_thrust", lambda *a: applied)
        monkeypatch.setattr(pw, "_drag_mean", lambda f, after, window, factor: drag if after else 9.0)
        monkeypatch.setattr(pw, "_drag_mean_of", lambda f, after, window, factor: drag if after else 9.0)
        (tmp_path / name / "p").mkdir(parents=True)
        (tmp_path / name / "p" / "powering.json").write_text("{}", encoding="utf-8")       # an earlier run's point
        out = pw.run(cfg, _params(), {"_solver": _solver()}, tmp_path / name / "s", tmp_path / name / "p", log=lambda *a: None)
        assert not (tmp_path / name / "p" / "powering.json").exists()
        return out, calls
    # no report of the applied thrust: nothing would show that the disk acts, so phase 2 does not start
    out, calls = go("a", applied_report=None)
    assert out["powering"] is None and "cannot be measured" in out["why"] and len(calls) == 1 and out["results"]["full_ship"]["R_total"] == 9.0
    # the sources carry nothing: two updates, then the phase ends with the reason; the run keeps the bare hull's case
    out, calls = go("b", applied=0.0)
    assert out["powering"] is None and "do not act" in out["why"] and len(calls) == 2
    assert "selfprop" not in out["bare_manifest"]["case_data_final"]
    # the drag cannot be read: three updates, then the reason
    out, calls = go("c", applied=1.0, drag=None)
    assert out["powering"] is None and "drag of the hull could not be read" in out["why"]
    # the inflow plane gives no speed of advance: the reason says what of the annulus was left out

    def no_inflow(*a, details=None, **k):
        if details is not None:
            details["statement"] = "62 % of the disk lies inside the hull"
        return None
    monkeypatch.setattr(pw, "inflow_speed", no_inflow)
    out, calls = go("d", applied=1.0)
    assert out["powering"] is None and "no speed of advance" in out["why"] and "inside the hull" in out["why"]


def test_a_re_post_keeps_the_point_and_the_sanity_items(tmp_path):
    from test_smoke_mock_sessions import make_solver

    from hullres import sanity
    from hullres.hydrostatics import compute_parametric_setup

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    cfg["propeller"]["model"] = "disk"
    params = compute_parametric_setup(cfg, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "hydro", stability_curves=False)
    zones = {"pressure_inlet": ["inflow_1"], "pressure_outlet": ["outflow_1"], "wall": ["ship_1"], "symmetry": ["side_1", "midplane", "top", "bottom"],
             "interior": ["interface", "interior-fluid"], "velocity_inlet": [], "outflow": []}
    solver = make_solver(zones)
    m = sol.setup_case(cfg, params, "dummy.msh.h5", tmp_path / "solver", solver=solver)
    (tmp_path / "solver" / "coefficients.out").write_text('"Iteration" "cd_drag" "cf_friction"\n1 0.01 0.005\n2 0.0049 0.0037\n', encoding="utf-8")
    (tmp_path / "post").mkdir()
    (tmp_path / "post" / "powering.json").write_text(json.dumps({"rpm": 720.0, "settled": True, "t": 0.18, "w_T": 0.25, "renorm": 1.1}), encoding="utf-8")
    r = post.post_process(cfg, params, None, tmp_path / "post", solver=solver, report_file=tmp_path / "solver" / "coefficients.out")
    assert r["powering"]["rpm"] == 720.0
    assert json.loads((tmp_path / "post" / "resistance_results.json").read_text(encoding="utf-8"))["powering"]["rpm"] == 720.0
    # the stored verdict of the post-processing already knows the point
    (tmp_path / "post" / "powering.json").write_text(json.dumps({"rpm": 720.0, "settled": False, "t": 0.18, "w_T": 0.25, "renorm": 1.1}), encoding="utf-8")
    r = post.post_process(cfg, params, None, tmp_path / "post", solver=solver, report_file=tmp_path / "solver" / "coefficients.out")
    assert any(i["name"] == "Self-propulsion point" and "had not settled" in i["detail"] for i in r["sanity"]["items"])

    def items(pw_block):
        return [i for i in sanity.check({"powering": pw_block})["items"] if i["name"] == "Self-propulsion point"]
    assert not items({"rpm": 720.0, "settled": True, "t": 0.18, "w_T": 0.25, "renorm": 1.1})
    bad = items({"rpm": 720.0, "settled": False, "t": -0.05, "w_T": 1.2, "renorm": 2.0})
    assert len(bad) == 1 and bad[0]["status"] == "check"
    assert all(w in bad[0]["detail"] for w in ("had not settled", "0.50 times the load", "thrust deduction", "effective wake"))   # 0.17.0: limits 0.2..5
    assert items({"not_computed": "the disk's sources do not act"})[0]["status"] == "check"


def test_a_stop_in_phase_2_reaches_the_run(tmp_path, monkeypatch):
    """Save or discard pressed while the disk runs: the run says so, keeps the bare hull's case, and a discard ends it."""
    from unittest.mock import MagicMock

    from hullres import progress

    session = MagicMock(name="fluent")
    monkeypatch.setattr(pipe, "_params", lambda state, dry, cfg=None: {"speed": {"V": 1.0}})
    monkeypatch.setattr(pipe.sol, "setup_case", lambda cfg, params, mesh, out: {"case_setup": "c.cas.h5", "report_file": "r.out", "_solver": session})
    monkeypatch.setattr(pipe, "_record_single", lambda *a, **k: None)
    (tmp_path / "post").mkdir()
    bare = {"case_data_final": str(tmp_path / "solver" / "w_final.cas.h5"), "iterations_run": 800, "report_file": "r.out", "_solver": session}
    for mode in ("save", "discard"):
        (tmp_path / "post" / "resistance_results.json").write_text(json.dumps({"full_ship": {"R_total": 9.0, "C_T": 0.005}}), encoding="utf-8")
        out = {"manifest": dict(bare, stopped=mode, case_data_final=str(tmp_path / "solver" / "selfprop" / "w_selfprop.cas.h5")),
               "bare_manifest": bare, "results": {"full_ship": {}}, "powering": None, "why": "stopped by the user in phase 2"}
        monkeypatch.setattr(pw, "run", lambda *a, _o=out, **k: _o)
        state = {"mesh_file": "m.msh.h5", "hull_params": "x.json"}
        cfg = {"solver": {}, "propeller": {"model": "disk"}}
        if mode == "discard":
            with pytest.raises(progress.StoppedByUser, match="discard"):
                pipe.stage_solve(cfg, tmp_path, state, False, 10, False)
            assert "selfprop_case" not in state
        else:
            pipe.stage_solve(cfg, tmp_path, state, False, 10, False)
            assert state["selfprop_case"].endswith("w_selfprop.cas.h5")
        assert state["stopped_by_user"] == mode and state["case_data_final"].endswith("w_final.cas.h5")
        res = json.loads((tmp_path / "post" / "resistance_results.json").read_text(encoding="utf-8"))
        assert res["powering"]["not_computed"] and any(i["name"] == "Self-propulsion point" for i in res["sanity"]["items"])
        assert json.loads((tmp_path / "post" / "powering.json").read_text(encoding="utf-8"))["not_computed"]      # for a re-post


def test_the_fingerprint_and_the_curve_path(tmp_path):
    cfg = _cfg(tmp_path)
    bare = copy.deepcopy(cfg)
    bare["propeller"]["model"] = "none"
    thicker = copy.deepcopy(bare)
    thicker["powering"]["thickness_over_D"] = 0.08
    assert pipe.config_fingerprint(bare) == pipe.config_fingerprint(thicker)          # a towed hull does not see the disk's settings
    disk2 = copy.deepcopy(cfg)
    disk2["powering"]["thickness_over_D"] = 0.08
    assert pipe.config_fingerprint(cfg) != pipe.config_fingerprint(disk2)             # a working disk does
    (tmp_path / "curves").mkdir()
    (tmp_path / "curves" / "kp.csv").write_text("J,KT,KQ\n0,0.4,0.05\n1,-0.01,0.012\n", encoding="utf-8")
    c = {"propeller": {"open_water": {"source": "file", "file": "curves/kp.csv"}}}
    pipe.resolve_config_paths(c, tmp_path)
    assert Path(c["propeller"]["open_water"]["file"]) == tmp_path / "curves" / "kp.csv"


def test_the_disk_cylinder_keeps_its_cells_at_every_quality(tmp_path):
    from hullres.hydrostatics import compute_parametric_setup

    sizes = {}
    for q, f in (("coarse", 1.41), ("fine", 0.71)):
        cfg = _cfg(tmp_path)
        cfg["mesh"]["size_factor"] = f
        params = compute_parametric_setup(cfg, ROOT / "examples" / "transom" / "transom_half.stl", tmp_path / q, stability_curves=False)
        sizes[q] = {b["name"]: b["size_mesh"] for b in params["domain"]["bois"]}
    thick = float(cfg["powering"]["thickness_over_D"])
    assert sizes["coarse"]["boi_propdisk"] == pytest.approx(sizes["fine"]["boi_propdisk"])
    others = [k for k in sizes["fine"] if k != "boi_propdisk"]
    assert others and any(sizes["coarse"][k] != pytest.approx(sizes["fine"][k]) for k in others)
    assert thick > 0


def test_the_checks_and_the_runs_that_refuse_a_working_propeller(tmp_path):
    from hullres import checks as chk

    cfg = _cfg(tmp_path)
    state = pipe.stage_hydro(cfg, Path(cfg["work_dir"]), {}, False)
    params = json.loads(Path(state["hull_params"]).read_text(encoding="utf-8"))
    assert params["domain"]["symmetry"] == "full"                       # auto: a working propeller makes it full
    assert any(b["name"] == "boi_propdisk" and b["shape"] == "cylinder" for b in params["domain"]["bois"])
    rep = chk.run_setup_checks(cfg, params)
    names = {c.name: c for c in rep.checks}
    assert names["Open-water curve"].status == "ok" and "Working propeller: tip immersion" in names
    # half a domain set by hand, a sequence, a curve that cannot be read
    bad = copy.deepcopy(cfg)
    bad["sequence"]["enabled"] = True
    bad["propeller"]["open_water"] = {"source": "file", "file": str(tmp_path / "missing.csv")}
    p_half = copy.deepcopy(params)
    p_half["domain"]["symmetry"] = "half"
    names = {c.name: c for c in chk.run_setup_checks(bad, p_half).checks}
    assert names["Working propeller: domain"].status == "fail" and names["Working propeller: run"].status == "info"
    assert "last mesh bare and then with the disk" in names["Working propeller: run"].detail
    assert names["Open-water curve"].status == "fail"
    # a continuation needs a self-propelled phase to go on from, and says so before Fluent starts
    work = Path(cfg["work_dir"])
    with pytest.raises(SystemExit, match="nothing of a self-propelled phase to continue"):
        pipe.stage_continue(cfg, work, dict(state), False)


def test_the_tow_tank_page_switches_a_working_propeller_on(tmp_path):
    pytest.importorskip("qtpy.QtWidgets")
    from test_gui_feedback import _project

    from hullres_gui.panels_quick import TowTankPanel

    prj, _msgs = _project(tmp_path)
    page = TowTankPanel(prj)
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))

    def vis(k):
        return not page.items[k].isHidden()
    # the choice of the run is in step 3: the resistance only by default, the wake at the disk calculated
    assert page.kind_res.isChecked() and page.wake_tick.isChecked() and not vis("propeller.hand") and vis("propeller.diameter_over_T")
    page.kind_sp.setChecked(True)
    # 0.19.0: the program designs the disk's propeller by default (after the bare hull): the curve is not asked for
    assert prj.cfg["propeller"]["model"] == "disk" and vis("propeller.hand") and vis("powering.propeller_update")
    assert not vis("propeller.open_water.Z") and not vis("powering.max_passes")
    up = page.prop_editors["powering.propeller_update"]
    up.setCurrentIndex(up.findData("second_pass"))
    assert prj.cfg["powering"]["propeller_update"] == "second_pass" and vis("powering.max_passes")
    up.setCurrentIndex(up.findData("given"))                                       # the propeller as given: its curve
    assert prj.cfg["powering"]["propeller_update"] == "given" and vis("propeller.open_water.Z") and not vis("powering.max_passes")
    assert page.wake_tick.isChecked() and not page.wake_tick.isEnabled()          # a working disk is always at the plane
    page.kind_res.setChecked(True)
    assert prj.cfg["propeller"]["model"] == "none" and page.wake_tick.isEnabled()
    page.wake_tick.setChecked(False)
    assert prj.cfg["propeller"]["enabled"] is False and "without the wake" in page.kind_lab.text()
    page.kind_sp.setChecked(True)
    assert prj.cfg["propeller"]["model"] == "disk" and prj.cfg["propeller"]["enabled"] is True
    page.prop_editors["propeller.open_water.P_D"].setValue(1.1)
    assert prj.cfg["propeller"]["open_water"]["P_D"] == pytest.approx(1.1)
    src = page.prop_editors["propeller.open_water.source"]
    src.setCurrentIndex(src.findData("file"))
    # a curve of your own: no series area ratio; the blades, the pitch and the blade section for the ship's powering
    assert not vis("propeller.open_water.AE_A0") and vis("propeller.open_water.source") and vis("propeller.open_water.file")
    assert vis("propeller.open_water.Z") and vis("propeller.open_water.chord_07_over_D") and vis("propeller.open_water.test_reynolds")
    curve = tmp_path / "curve.csv"
    curve.write_text("J,KT,KQ\n0,0.4,0.05\n0.5,0.2,0.03\n1.0,-0.01,0.012\n", encoding="utf-8")
    ed = page.prop_editors["propeller.open_water.file"]
    ed.setText(str(curve))
    ed.editingFinished.emit()
    page.prop_editors["propeller.hand"].setCurrentIndex(page.prop_editors["propeller.hand"].findData("left"))
    # the project keeps the working propeller through a save and an open
    path = prj.save(tmp_path / "proj.yaml")
    prj2, _m = _project(tmp_path)
    prj2.open(path, load_hull=False)
    pc = prj2.cfg["propeller"]
    assert pc["model"] == "disk" and pc["hand"] == "left" and pc["open_water"]["source"] == "file"
    assert pc["open_water"]["file"] == str(curve) and pc["open_water"]["P_D"] == pytest.approx(1.1)
    assert prj.to_cfg()["propeller"]["open_water"]["file"] == str(curve)
    # nothing of it can change while a run is going
    from qtpy import QtWidgets

    pick = next(b for b in page.findChildren(QtWidgets.QPushButton) if b.text().lower().startswith("choose curve"))
    page.set_locked(True)
    assert not pick.isEnabled() and not ed.isEnabled()
    page.set_locked(False)
    assert pick.isEnabled()


def test_the_reports_and_the_deck_show_the_self_propulsion_point(tmp_path):
    from pptx import Presentation

    from hullres import report_pptx
    from hullres.report_html import build_html_report
    from test_report_html import _run_folder

    work = _run_folder(tmp_path)
    rp = work / "post" / "resistance_results.json"
    res = json.loads(rp.read_text(encoding="utf-8"))
    ow = pr.OpenWater([r[0] for r in TABLE], [r[1] for r in TABLE], [r[2] for r in TABLE], source="table")
    res["powering"] = dict(pr.powering(12.0, 0.25, 12.0, 0.1, 998.2, 1.2, 9.0, 1.0, ow), settled=True, updates=7, disk="mixture of fluid",
                           open_water="table", renorm=1.1)
    rp.write_text(json.dumps(res, default=float), encoding="utf-8")
    html = build_html_report({"project_name": "t", "report": {"html_plotlyjs": "cdn"}}, work).read_text(encoding="utf-8")
    # 0.18.0: the point is in the reports' Propulsion chapter (hullres.propulsion_report)
    assert "The self-propulsion point (model scale)" in html and "720 rpm" in html and "η_R" in html and "η_R is 1 by construction" in html
    prs = Presentation(str(report_pptx.build_deck({"project_name": "t"}, work)))
    titles = [next((sh.text_frame.text for sh in s.shapes if sh.has_text_frame and sh.text_frame.text), "") for s in prs.slides]
    assert "The self-propulsion point (model scale)" in titles
