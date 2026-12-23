"""0.19.0: the propeller the working disk carries, chosen by the program: before the run (Holtrop), after the bare hull
(its CFD resistance), or in passes (the CFD resistance and the CFD's own w and t); the diameter rule and the shaft-speed
note; the disk resized on the same mesh (its shaft centre and thickness kept); a new mesh below the floor."""
import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("trimesh")

import run_hull_resistance as pipe  # noqa: E402
from hullres import post_pyfluent as post  # noqa: E402
from hullres import powering as pw  # noqa: E402
from hullres import propdesign as pd  # noqa: E402
from hullres import propeller as pr  # noqa: E402
from hullres import propulsion_report as prep  # noqa: E402
from hullres import remesh  # noqa: E402
from hullres import solver_pyfluent as sol  # noqa: E402
from hullres.hydrostatics import compute_parametric_setup  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STL = str(ROOT / "examples" / "transom" / "transom_full.stl")


def _cfg(tmp_path, update="after_bare_hull", **pw_extra):
    c = pipe.resolve_config_paths(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")), ROOT)
    c["hull"].update({"file": STL, "mesh_file": STL, "units_scale": 1.0})
    c.setdefault("post", {}).setdefault("ittc78_extrapolation", {}).update({"enabled": True, "scale": 25.0})   # the design at the ship
    c["waterline"].update({"draft": 0.25, "displacement_t": None, "volume_m3": None, "waterline_z": None, "trim_deg": 0.0})
    c["speed"] = {"speed_ms": None, "speed_knots": None, "froude": 0.267, "at_scale": "model"}
    c["stability"] = {"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None}
    c["work_dir"] = str(tmp_path / "run")
    c["database"]["path"] = str(tmp_path / "index.sqlite")
    c["propeller"].update({"enabled": True, "model": "disk", "placement": "auto", "arrangement": "single"})
    c["powering"].update({"propeller_update": update, "window": 10}, **pw_extra)
    return c


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("choice")
    c = _cfg(tmp)
    params = compute_parametric_setup(c, STL, tmp / "hydro", stability_curves=False)
    return c, params


def test_the_mesh_disk_is_the_largest_that_fits_and_the_diameter_rule(setup):
    c, params = setup
    D_mesh = float(params["propeller"]["diameter"])
    c_given = dict(c, powering=dict(c["powering"], propeller_update="given"))
    c_given["propeller"] = dict(c["propeller"], diameter_over_T=0.3)
    from hullres import arrangement as arr

    # an automatic option places the largest disk that fits; 'given' starts from the typed diameter
    assert arr.designs_itself(c) and not arr.designs_itself(c_given)
    lam = pd._scale(None, c)
    rm = pd.room_from_disk(params, lam)
    assert rm["D_model"] == pytest.approx(D_mesh) and rm["D"] == pytest.approx(lam * D_mesh)
    # the largest that fits
    cl = dict(c, propeller_design=dict(c["propeller_design"], diameter_rule="largest"))
    dl = pd.design(None, params, cl, None, _room=rm)
    assert dl["diameter_choice"]["rule"] == "largest" and dl["recommended"]["D"] == pytest.approx(lam * D_mesh)
    # the smallest within 1 % of the best: no smaller diameter tried is within it, and it is within it
    de = pd.design(None, params, c, None, _room=rm)
    dc = de["diameter_choice"]
    assert dc["rule"] == "efficiency" and dc["D_chosen"] <= lam * D_mesh + 1e-9
    ok = [t for t in dc["table"] if t["eta_D"] is not None]
    best = max(t["eta_D"] for t in ok)
    assert dc["eta_D_chosen"] >= best * (1 - dc["tolerance"]) - 1e-12
    assert all(t["eta_D"] < best * (1 - dc["tolerance"]) for t in ok if t["factor"] < dc["factor"] - 1e-9)
    # no shaft speed: the recommended one as a note, for the ship and the model (sqrt(lambda) faster)
    note = de["rpm_note"]
    rpm = de["recommended"]["rpm"]
    assert "for the ship" in note and f"{rpm * lam ** 0.5:.0f} rpm for the model" in note
    # a shaft speed given: the best diameter at it, no note
    cs = dict(c, propeller_design=dict(c["propeller_design"], shaft_rpm=150.0))
    ds = pd.design(None, params, cs, None, _room=rm)
    assert ds["diameter_choice"]["rule"] == "shaft speed" and not ds["rpm_note"] and ds["recommended"]["rpm"] == pytest.approx(150.0)


def test_a_smaller_disk_keeps_its_shaft_centre_and_thickness(setup):
    c, params = setup
    s = pw.settings(c)
    geoms = pw.disk_geometries(params, c, half=False)
    g0 = geoms[0]
    small = pw.resize_disks(geoms, 0.8 * g0["D"], None, s)[0]
    assert (small["x"], small["y"], small["z"]) == (g0["x"], g0["y"], g0["z"]) and small["thickness"] == pytest.approx(g0["thickness"])
    assert small["D"] == pytest.approx(0.8 * g0["D"]) and small["inflow_x"] == pytest.approx(g0["x"] - 0.5 * 0.8 * g0["D"])
    ch = {"Z": 4, "AE_A0": 0.55, "P_D": 1.0, "D_model": 0.55 * g0["D"], "D": 1.0}
    assert pw._take(ch, geoms, g0["D"], None, s, c) is None                       # below 0.6: a new mesh
    ow, g2, prop = pw._take(dict(ch, D_model=0.7 * g0["D"]), geoms, g0["D"], None, s, c)
    assert g2[0]["D"] == pytest.approx(0.7 * g0["D"]) and prop["ratio_to_mesh"] == pytest.approx(0.7) and ow.kt(0.5) > 0
    # the curve the disk carried, for a continuation and the recompute tool
    assert pw.disk_curve(prop, c).kt(0.5) == pytest.approx(ow.kt(0.5))
    assert pw.disk_curve(None, dict(c, propeller=dict(c["propeller"], open_water={"source": "bseries", "Z": 3, "AE_A0": 0.5, "P_D": 0.9}))).kt(0.5) == \
        pytest.approx(pr.bseries(3, 0.5, 0.9).kt(0.5))


def _plant(monkeypatch, params, R0=24.0, w=0.2, t0=0.15):
    """Stand-ins for Fluent (as tests/test_powering.py): the hull resists R0 + t0 T_felt; the disk carries what it is set to."""
    plant = {"T_set": 0.0, "R": R0, "calls": [], "redefined": 0, "interp": 0}
    V = float(params["speed"]["V"])
    rho = float(params["fluids"]["water"]["rho"])

    def run_case(c, m, out, n, should_stop=None, seed=None, between_blocks=None, final_name=None, interpolated_start=False):
        plant["calls"].append({"n": n, "phase2": between_blocks is not None, "seed": seed, "interpolated": interpolated_start})
        m = dict(m, iterations_run=n, iterations_total=(seed or {}).get("before", 0) + n, zones={"fluid": ["fluid"]},
                 case_data_final=str(Path(out) / (final_name or "w_final.cas.h5")))
        m.setdefault("report_file", str(Path(out) / "c.out"))
        if between_blocks is None:
            return m
        conv = type("C", (), {"state": {"engineering": {"converged": True}}})()
        for k in range(1, 60):
            plant["R"] = R0 + t0 * plant["T_set"]
            if between_blocks(m["iterations_total"] - n + 20 * k, conv) == "stop":
                return dict(m, stopped="converged", iterations_run=20 * k, iterations_total=m["iterations_total"] - n + 20 * k)
        return m

    def post_process(c, p, case, out, solver=None, report_file=None, study_point=False):
        Path(out).mkdir(parents=True, exist_ok=True)
        res = {"full_ship": {"R_total": R0, "C_T": 0.005, "wetted_area": 1.3, "speed": V}, "nominal_wake": {"w_nominal": w}}
        (Path(out) / "resistance_results.json").write_text(json.dumps(res), encoding="utf-8")
        return res

    monkeypatch.setattr(sol, "run_case", run_case)
    monkeypatch.setattr(post, "post_process", post_process)
    monkeypatch.setattr(pw, "setup_disk", lambda solver, c, p, z, log, geometry=None: {"enabled": True, "where": "mixture of fluid", "messages": [],
                                                                          "applied_report": "T_applied", "geoms": [geometry] if isinstance(geometry, dict) else geometry})
    monkeypatch.setattr(pw, "set_load", lambda solver, T, Q, suffix="": plant.__setitem__("T_set", T))
    monkeypatch.setattr(pw, "applied_thrust", lambda solver, names=None: plant["T_set"])
    monkeypatch.setattr(pw, "_drag_mean", lambda f, after, window, factor: plant["R"])
    monkeypatch.setattr(pw, "_drag_mean_of", lambda f, after, window, factor: plant["R"])
    monkeypatch.setattr(pw, "inflow_speed", lambda solver, geo, **k: V * (1 - w))
    monkeypatch.setattr(pw, "redefine_disk", lambda solver, geoms, log: plant.__setitem__("redefined", plant["redefined"] + 1) or True)

    def write_ip(solver, path, zones, log):
        plant["interp"] += 1
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("ip", encoding="utf-8")
        return str(path)
    monkeypatch.setattr(sol, "write_interpolation", write_ip)
    monkeypatch.setattr(sol, "read_interpolation", lambda solver, path, zones, log: plant.__setitem__("read", str(path)) or True)
    return plant


def _session():
    from types import SimpleNamespace

    rf = SimpleNamespace(file_name="coefficients.out")
    return SimpleNamespace(settings=SimpleNamespace(solution=SimpleNamespace(monitor=SimpleNamespace(report_files={"coefficients-rfile": rf}))))


@pytest.mark.parametrize("update", ["given", "before_run", "after_bare_hull", "second_pass"])
def test_each_option_through_the_stand_in_session(tmp_path, monkeypatch, setup, update):
    c0, params = setup
    c = dict(c0, powering=dict(c0["powering"], propeller_update=update, max_passes=2))
    c["propeller"] = dict(c0["propeller"], open_water={"source": "bseries", "Z": 5, "AE_A0": 0.75, "P_D": 1.2})
    plant = _plant(monkeypatch, params)
    out = pw.run(c, params, {"_solver": _session()}, tmp_path / "solver", tmp_path / "post", log=lambda *a: None)
    p = out["powering"]
    assert p and p["propeller_update"] == update
    bare = [k for k in plant["calls"] if not k["phase2"]]
    assert len(bare) == 1                                                         # the bare hull once, whatever the option
    D_mesh = float(params["propeller"]["diameter"])
    if update == "given":
        assert not p["propeller_steps"] and p["disk_propeller"] is None and p["D"] == pytest.approx(D_mesh)
        return
    steps = p["propeller_steps"]
    first = "before the run" if update == "before_run" else "after the bare hull"
    assert steps and str(steps[0]["when"]).startswith(first)
    dp = p["disk_propeller"]
    assert dp and dp["D_model"] <= D_mesh + 1e-12 and p["D"] == pytest.approx(dp["D_model"])
    assert (dp["Z"], dp["P_D"]) != (5, 1.2)                                      # the program's propeller, not the configuration's
    assert (tmp_path / "post" / f"propeller_design_{steps[0]['tag']}.json").is_file()
    if update == "second_pass":
        rows = p["passes"]
        phase2 = [k for k in plant["calls"] if k["phase2"]]
        assert 1 <= len(rows) <= 2 and len(phase2) == len(rows) and p["passes_ended"]
        if len(rows) == 2:                                                        # pass 2 on the same mesh, from pass 1's flow
            assert plant["redefined"] == 1 and phase2[1]["seed"]["before"] > phase2[0]["seed"]["before"]
            assert (tmp_path / "post" / "powering_pass1.json").is_file()
    saved = json.loads((tmp_path / "post" / "powering.json").read_text(encoding="utf-8"))
    assert saved["propeller_update"] == update and saved["disk_propeller"]


def test_a_propeller_below_the_floor_gets_a_new_mesh_from_the_bare_hull(tmp_path, monkeypatch, setup):
    c0, params = setup
    c = dict(c0, powering=dict(c0["powering"], propeller_update="after_bare_hull", same_mesh_floor=1.5))   # every diameter is below it
    plant = _plant(monkeypatch, params)
    out = pw.run(c, params, {"_solver": _session()}, tmp_path / "solver", tmp_path / "post", log=lambda *a: None)
    req = out.get("needs_remesh")
    assert req and out["powering"] is None and out["results"] is not None and plant["interp"] == 1
    assert req["R_T0"] > 0 and req["F_D"] is not None and req["interpolation"] and req["curve"]["Z"]
    assert json.loads((tmp_path / "post" / "remesh_request.json").read_text(encoding="utf-8"))["D_model"] == pytest.approx(req["D_model"])
    c2 = remesh.sub_config(c, tmp_path / "run", req)
    p2 = c2["propeller"]
    assert p2["placement"] == "absolute" and p2["diameter"] == pytest.approx(req["D_model"]) and (p2["x"], p2["z"]) == (req["x"], req["z"])
    assert c2["powering"]["propeller_update"] == "given" and c2["powering"]["bare_from"]["interpolation"] == req["interpolation"]
    assert c2["work_dir"].endswith("remesh") and p2["open_water"]["P_D"] == pytest.approx(req["curve"]["P_D"])
    # the run on the new mesh: no second bare hull; the interpolated flow settles without the disk, then the disk
    plant2 = _plant(monkeypatch, params)
    params2 = dict(params, propeller=dict(params["propeller"], diameter=req["D_model"]))
    out2 = pw.run(c2, params2, {"_solver": _session(), "zones": {"fluid": ["fluid"]}}, tmp_path / "sub" / "solver", tmp_path / "sub" / "post",
                  log=lambda *a: None)
    settle = [k for k in plant2["calls"] if not k["phase2"]]
    assert out2["powering"] and len(settle) == 1 and settle[0]["n"] == int(c["powering"]["settle_iterations"])
    assert out2["powering"]["R_T0"] == pytest.approx(req["R_T0"]) and out2["powering"]["F_D"] == pytest.approx(req["F_D"])
    assert plant2["read"] == req["interpolation"] and settle[0]["interpolated"] is True


def test_the_report_says_how_the_propeller_was_chosen(tmp_path, setup):
    c, params = setup
    work = tmp_path / "w"
    (work / "post").mkdir(parents=True)
    steps = [{"when": "after the bare hull (its CFD resistance)", "basis": "the CFD resistance extrapolated to the ship (ITTC-78)",
              "factors": "Holtrop and Mennen (1984)", "Z": 4, "AE_A0": 0.55, "P_D": 0.95, "D": 4.0, "rpm": 140.0, "eta_D": 0.7, "tag": "after_bare_hull"}]
    pwj = {"rpm": 700.0, "T": 10.0, "Q": 0.2, "P_D": 15.0, "t": 0.15, "w_T": 0.2, "eta_D": 0.7, "n_propellers": 1, "propeller_update": "second_pass",
           "propeller_steps": steps, "disk_propeller": dict(steps[0], D_model=0.16, diameter_why="the largest diameter that fits the stern",
                                                              rpm_note="No shaft speed given: the recommended is about 140 rpm for the ship."),
           "D_mesh": 0.16, "D": 0.16,
           "passes": [{"pass": 1, "propeller": "B4-55, P/D 0.95", "D": 4.0, "rpm": 700.0, "rpm_ship": 140.0, "t": 0.15, "w_T": 0.2, "P_DS": 2.0e6, "settled": True},
                      {"pass": 2, "propeller": "B4-55, P/D 0.97", "D": 4.0, "rpm": 690.0, "rpm_ship": 138.0, "t": 0.14, "w_T": 0.21, "P_DS": 1.98e6, "settled": True}],
           "passes_ended": "the limit of 2 passes"}
    (work / "post" / "powering.json").write_text(json.dumps(pwj), encoding="utf-8")
    secs = prep.chapter(work, results={"powering": pwj}, params=params, cfg=c)
    ch = next(s for s in secs if s["id"] == "prop-choice")
    text = json.dumps(ch)
    assert "The passes" in text and "the limit of 2 passes" in text and "140 rpm for the ship" in text and "CFD, extrapolated (ITTC-78)" in text
