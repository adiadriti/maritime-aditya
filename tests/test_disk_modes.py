"""0.16.0: a working disk in the other kinds of run — a continuation of the self-propelled phase (the loop goes on where
it was), a speed sweep (every speed bare, then with the disk, in one session) and a mesh sequence (the coarse meshes
bare; the last mesh bare and then with the disk, the disk waiting when the last mesh is solved again)."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import run_hull_resistance as pipe
from hullres import powering as pw
from hullres import propeller as pr
from hullres import solver_pyfluent as sol
from test_powering import _cfg, _solver

D, V, rho = 0.10, 1.2, 998.2


def _params():
    return {"propeller": {"x": 1.4, "y": 0.0, "z": -0.12, "diameter": D, "hub_diameter": 0.18 * D}, "speed": {"V": V},
            "fluids": {"water": {"rho": rho}}, "symmetry": {"force_factor": 1.0}, "reference_values": {"area": 1.3}}


def _plant(monkeypatch, R0=9.0, t0=0.18, kappa=0.9, w=0.25):
    """The hull resists R0 + t0 T (the thrust its cells carry); the inflow plane reads V_A plus the disk's induction."""
    g = pw.disk_geometry(_params(), _cfg(Path(".")))
    plant = {"T_set": 0.0, "R": R0, "calls": []}
    V_A = V * (1 - w)
    monkeypatch.setattr(pw, "set_load", lambda solver, T, Q: plant.__setitem__("T_set", T))
    monkeypatch.setattr(pw, "applied_thrust", lambda solver, names=None: kappa * plant["T_set"])
    monkeypatch.setattr(pw, "_drag_mean_of", lambda f, after, window, factor: plant["R"])
    monkeypatch.setattr(pw, "_drag_mean", lambda f, after, window, factor: plant["R"])
    monkeypatch.setattr(pw, "inflow_speed", lambda solver, geo, **k: V_A + pr.induced_annulus_mean(kappa * plant["T_set"], rho, g["R"], g["hub_ratio"],
                                                                                                    V_A, g["inflow_offset"]))
    monkeypatch.setattr(pw, "setup_disk", lambda solver, c, p, z, log, geometry=None: {"enabled": True, "where": "zone of fluid", "messages": [],
                                                                                       "applied_report": ["T_applied_1"]})

    def run_case(c, m, out, n, should_stop=None, seed=None, between_blocks=None, final_name=None, interpolated_start=False):
        plant["calls"].append({"n": n, "seed": seed, "out": Path(out), "between": between_blocks is not None, "interpolated": interpolated_start,
                               "report_file": m.get("report_file")})
        before = (seed or {}).get("before", 0)
        m = dict(m, iterations_run=n, iterations_total=before + n, zones={"fluid": ["fluid"]},
                 case_data_final=str(Path(out) / (final_name or "w_final.cas.h5")))
        m.setdefault("report_file", str(Path(out) / "coefficients.out"))
        if between_blocks is None:
            return m
        conv = type("C", (), {"state": {"engineering": {"converged": True}}})()
        for k in range(1, 80):
            plant["R"] = R0 + t0 * kappa * plant["T_set"]
            if between_blocks(before + 20 * k, conv) == "stop":
                return dict(m, stopped="converged", iterations_run=20 * k, iterations_total=before + 20 * k)
        return m
    monkeypatch.setattr(sol, "run_case", run_case)
    return plant, g


def test_a_self_propelled_phase_goes_on_where_it_was(tmp_path, monkeypatch):
    """The saved loop: rpm, load scale and history; the continuation starts from them, reads the drag with the rows of
    its part file, and ends on the same balance a fresh run finds."""
    cfg = _cfg(tmp_path)
    cfg["powering"].update(window=10)
    plant, g = _plant(monkeypatch)
    sp_dir = tmp_path / "solver" / "selfprop"
    sp_dir.mkdir(parents=True)
    name = f"{cfg.get('project_name', 'hull')}_selfprop"
    for f in (f"{name}.cas.h5", f"{name}.dat.h5"):
        (sp_dir / f).write_bytes(b"x")
    ow = pr.curve_from_cfg(cfg)
    n0 = 9.0
    T0, Q0, J0 = pr.thrust_for(n0, 0.9, D, rho, ow)
    state = {"phase": 2, "R_T0": 9.0, "F_D": 0.0, "phase1_end": 400, "renorm": 1.1, "unread": 0, "no_load": 0, "why": None,
             "history": [{"n": n0, "T": T0, "Q": Q0, "J": J0, "iteration": 700, "T_required": 9.0, "balance": 0.1}]}
    (sp_dir / "powering_state.json").write_text(json.dumps(state), encoding="utf-8")
    (sp_dir / "solver_manifest.json").write_text(json.dumps({"iterations_total": 720, "report_names": ["cd_drag"]}), encoding="utf-8")
    assert pw.cannot_resume(cfg, tmp_path / "solver") is None
    session = _solver()
    session.settings.file = SimpleNamespace(read_case_data=lambda file_name=None: plant.__setitem__("read", file_name))
    monkeypatch.setattr(sol, "discover_zones", lambda solver, log, c=None: {"fluid": ["fluid"]})
    loads = []
    monkeypatch.setattr(pw, "set_load", lambda solver, T, Q: (loads.append(T), plant.__setitem__("T_set", T)))
    out = pw.resume(cfg, _params(), tmp_path / "solver", tmp_path / "post", 400, log=lambda *a: None, launch=lambda c, cwd=None: session)
    p = out["powering"]
    assert Path(plant["read"]).name == f"{name}.cas.h5" and loads[0] == pytest.approx(T0 * 1.1)    # the saved load and scale
    call = plant["calls"][-1]
    assert call["seed"]["before"] == 720 and call["between"] and Path(call["report_file"]).name == "coefficients_from_720.out"
    assert p["continued"] and p["updates"] > 1 and p["settled"]
    T_felt = 0.9 * plant["T_set"]
    assert T_felt == pytest.approx(9.0 / (1 - 0.18), rel=0.02)                                       # the same point a fresh run finds
    # nothing to continue: said before Fluent starts
    (sp_dir / "powering_state.json").write_text(json.dumps(dict(state, history=[])), encoding="utf-8")
    assert "no update of its rpm loop" in pw.cannot_resume(cfg, tmp_path / "solver")


def test_a_bare_phase_after_a_self_propelled_point_has_no_load_on_the_disk(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    plant, g = _plant(monkeypatch)
    ne = {"T_prop": {"definition": "5 [N]"}}
    session = _solver()
    session.settings.setup = SimpleNamespace(named_expressions=SimpleNamespace(get_object_names=lambda: list(ne)))
    monkeypatch.setattr(pw, "set_load", lambda solver, T, Q: plant.__setitem__("T_set", T))
    plant["T_set"] = 5.0
    assert pw.disk_off(session) and plant["T_set"] == 0.0
    assert not pw.disk_off(_solver())                                    # no disk yet: nothing to switch off


def _stage_params(tmp_path, cfg):
    state = pipe.stage_hydro(cfg, Path(cfg["work_dir"]), {}, False)
    return state, json.loads(Path(state["hull_params"]).read_text(encoding="utf-8"))


def test_every_speed_of_a_sweep_is_self_propelled_in_one_session(tmp_path, monkeypatch):
    from hullres import sweep as sw

    cfg = _cfg(tmp_path)
    cfg["sweep"].update(enabled=True, speeds=[1.0, 1.2], include_design_speed=False)
    state, params = _stage_params(tmp_path, cfg)
    calls = []
    session = _solver()
    monkeypatch.setattr(sol, "setup_case", lambda c, p, mesh, out, solver=None: {"_solver": session, "report_file": str(Path(out) / "c.out"),
                                                                                  "iterations": 300, "zones": {"fluid": ["fluid"]}})
    monkeypatch.setattr(sol, "retarget_speed", lambda c, p, m, out, warm=False: calls.append(("retarget", p["speed"]["V"], warm)))

    def fake_run(c, p, m, solver_dir, post_dir, n, should_stop=None, seed=None, **k):
        Path(post_dir).mkdir(parents=True, exist_ok=True)
        Vs = p["speed"]["V"]
        res = {"full_ship": {"R_total": 10.0 * Vs, "C_T": 0.005, "C_F": 0.0035, "C_P": 0.0015, "C_R": 0.0015, "C_F_ittc57": 0.0034,
                             "P_E": 10.0 * Vs * Vs, "C_W_estimate": 0.0012, "fn": p["speed"].get("Fn", 0.3), "re": 4e6},
               "holtrop_mennen": {"C_T": 0.0049, "R_T": 9.8 * Vs, "P_E": 9.8 * Vs * Vs}, "speed": dict(p["speed"])}
        (Path(post_dir) / "resistance_results.json").write_text(json.dumps(res), encoding="utf-8")
        calls.append(("run", p["speed"]["V"], seed))
        before = (seed or {}).get("before", 0)
        return {"manifest": dict(m, iterations_total=before + 500, iterations_run=500), "bare_manifest": m, "results": res,
                "powering": {"rpm": 600.0 * p["speed"]["V"], "P_D": 5.0, "t": 0.18, "w_T": 0.25, "T": 12.0}}
    monkeypatch.setattr(pw, "run", fake_run)
    summ = sw.run_sweep(cfg, params, "mesh.msh.h5", Path(cfg["work_dir"]), iterations=300)
    runs = [c for c in calls if c[0] == "run"]
    assert [round(c[1], 3) for c in runs] == [1.0, 1.2] and runs[0][2] is None
    assert runs[1][2]["warm"] and runs[1][2]["before"] == 500                       # the second speed starts from the first, warm
    assert [r["rpm"] for r in summ["rows"]] == [600.0, 720.0] and summ["rows"][0]["t"] == pytest.approx(0.18)
    res = json.loads((Path(summ["rows"][1]["folder"]) / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert res["powering"]["rpm"] == pytest.approx(720.0) and "sanity" in res


def test_the_last_mesh_of_a_sequence_carries_the_disk_once_its_attitude_has_settled(tmp_path, monkeypatch):
    """Coarse meshes bare; the last mesh points elsewhere, so the disk waits; its repeat settles and carries the disk."""
    import test_mesh_sequence as tms

    from hullres import sequencing as seq

    cfg = tms._cfg(tmp_path)
    cfg["propeller"].update({"enabled": True, "model": "disk", "open_water": {"source": "table", "table": [[0.0, 0.45, 0.06], [0.5, 0.25, 0.04],
                                                                                                            [0.9, 0.0, 0.012]]}})
    work, state = tms._rest(cfg, tmp_path)
    fk = tms._Fakes(target_of=lambda k: (0.006, -0.12) if k < 5 else (0.009, -0.12))
    fk.install(monkeypatch)
    seen = []

    def fake_run(c, p, m, solver_dir, post_dir, n, should_stop=None, seed=None, interpolated_start=False, go_on=None, **k):
        m2 = fk.run(c, m, solver_dir, n, interpolated_start=interpolated_start)
        res = fk.post(c, p, None, post_dir)
        decision = go_on(res) if go_on is not None else True
        seen.append({"level": (p.get("sequence") or {}).get("level"), "go_on": decision, "interpolated": interpolated_start})
        if not decision:
            return {"manifest": m2, "results": res, "powering": None, "why": "left", "deferred": True}
        sp = dict(m2, case_data_final=str(Path(solver_dir) / "selfprop" / "x_selfprop.cas.h5"))
        return {"manifest": sp, "bare_manifest": m2, "results": res, "powering": {"rpm": 640.0, "P_D": 4.0, "t": 0.2, "w_T": 0.3}}
    monkeypatch.setattr(pw, "run", fake_run)
    st = pipe.stage_sequence(cfg, work, state, False, iterations=300)
    assert [x["level"] for x in seen] == [5, 6] and [x["go_on"] for x in seen] == [False, True]   # only the last meshes
    assert all(x["interpolated"] for x in seen)
    res = json.loads((work / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    assert res["powering"]["rpm"] == pytest.approx(640.0) and res["sequence"]["repeats"] == 1
    assert st["selfprop_case"].endswith("x_selfprop.cas.h5")
    rows = json.loads((work / "sequence" / "sequence_results.json").read_text(encoding="utf-8"))["levels"]
    assert len(rows) == 6 and rows[-1]["repeat"]
    # the decision itself: a settled last mesh, or no repeat left, carries the disk at once
    s = seq.settings(cfg)
    rest = {"L": 3.0}
    prev = [{"sinkage_m": 0.006, "trim_deg": -0.12}]
    near = {"attitude_history": {"sinkage_mean_m": 0.0061, "trim_mean_deg": -0.12}}
    far = {"attitude_history": {"sinkage_mean_m": 0.009, "trim_mean_deg": -0.12}}
    assert not seq.would_repeat(prev, rest, s, near, {"last": True})
    assert seq.would_repeat(prev, rest, s, far, {"last": True})
    assert not seq.would_repeat(prev, rest, s, far, {"last": True, "repeat": True})              # its one repeat was used


def test_the_speed_of_advance_is_taken_from_the_inflow_plane_to_the_disk(tmp_path, monkeypatch):
    """The bare hull's nominal wake is 0.30 at the disk plane but the inflow plane, upstream, reads 0.25: the difference
    (0.06 m/s at 1.2 m/s) is taken off the speed of advance, so w_T comes out at the disk plane's 0.30; switched off, the
    plane's 0.25."""
    from hullres import post_pyfluent as post

    def post_process(c, p, case, out, solver=None, report_file=None, study_point=False):
        Path(out).mkdir(parents=True, exist_ok=True)
        return {"full_ship": {"R_total": 9.0, "C_T": 0.005, "wetted_area": 1.3}, "nominal_wake": {"w_nominal": 0.30}}
    monkeypatch.setattr(post, "post_process", post_process)
    out = {}
    for on in (True, False):
        cfg = _cfg(tmp_path / str(on))
        cfg["powering"].update(window=10, inflow_to_disk=on)
        plant, g = _plant(monkeypatch, w=0.25)
        out[on] = pw.run(cfg, _params(), {"_solver": _solver()}, tmp_path / str(on) / "solver", tmp_path / str(on) / "post",
                         log=lambda *a: None)["powering"]
    assert out[True]["plane_shift"] == pytest.approx(0.06, abs=1e-9) and out[True]["w_T"] == pytest.approx(0.30, abs=0.005)
    assert out[False]["plane_shift"] == 0.0 and out[False]["w_T"] == pytest.approx(0.25, abs=0.005)
    # the point is reported at the thrust balance itself
    for p in out.values():
        assert p["T"] == pytest.approx(p["history"][-1]["T_required"], rel=1e-6)
