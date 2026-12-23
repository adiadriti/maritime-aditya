"""0.18.0: one or two propellers.  The arrangement (mirroring, hands, the disks a domain holds, when a half domain is
exact); the disks of a twin pair in Fluent (their own loads, sources and thrust reports, the mirror symmetry of their
body forces); the rpm loop with two propellers in a full domain and in a half domain; the powering formulas with N
propellers; a single screw unchanged."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hullres import arrangement as ar
from hullres import post_pyfluent as post
from hullres import powering as pw
from hullres import propeller as pr
from hullres import solver_pyfluent as sol

from test_powering import TABLE, _cfg, _fake_session, _solver


# ------------------------------------------------------------------------------------------------- the arrangement
def test_a_twin_pair_is_mirrored_with_opposite_hands_and_a_half_domain_holds_its_starboard_disk():
    cfg = {"propeller": {"arrangement": "twin", "placement": "ratios", "x_over_L_from_fp": 0.97, "z_over_T": -0.6, "diameter_over_T": 0.6,
                         "y_over_B": 0.3, "twin_hand": "outward"}}
    a = ar.build(cfg, L=4.0, T=0.25, B=0.6)
    s, p = a.disks
    assert a.n_propellers == 2 and s.y == pytest.approx(0.18) and p.y == pytest.approx(-0.18) and (s.x, s.z, s.diameter) == (p.x, p.z, p.diameter)
    assert (s.hand, p.hand) == ("right", "left")                  # outward-turning: the tops move away from the centre line
    assert a.mirrored_pair() and a.allows_half() and [d.name for d in a.modelled("half")] == ["propeller"] and len(a.modelled("full")) == 2
    cfg["propeller"]["twin_hand"] = "inward"
    assert [d.hand for d in ar.build(cfg, 4.0, 0.25, 0.6).disks] == ["left", "right"]
    # a single screw: on the centre line, its own hand; a half domain is never exact with it working
    one = ar.build({"propeller": {"placement": "ratios", "hand": "left"}}, 4.0, 0.25, 0.6)
    assert one.n_propellers == 1 and one.first.y == 0.0 and one.first.hand == "left" and not one.allows_half()
    # the run folder: the list and the arrangement; a folder from before 0.18.0 (one propeller dict) reads as one propeller
    pa = a.as_params()
    back = ar.from_params(pa)
    assert back.n_propellers == 2 and back.allows_half() and pa["arrangement"]["n_propellers"] == 2
    old = ar.from_params({"propeller": {"x": 1.9, "y": 0.0, "z": -0.1, "diameter": 0.1}})
    assert old.n_propellers == 1 and ar.n_propellers({"propeller": {"x": 1}}) == 1


def test_the_body_forces_of_a_mirrored_pair_are_mirror_images():
    """The half domain is exact only when the port disk's forces are the starboard disk's mirrored: the axial and vertical
    sources equal, the transverse one opposite, at mirrored points."""
    a = ar.build({"propeller": {"arrangement": "twin", "placement": "ratios", "y_over_B": 0.3, "diameter_over_T": 0.6}}, 4.0, 0.25, 0.6)
    s, p = a.disks
    ex_s = pr.source_expressions(s.x, s.y, s.z, s.radius, 0.18, 0.05 * s.diameter, s.hand)
    ex_p = pr.source_expressions(p.x, p.y, p.z, p.radius, 0.18, 0.05 * p.diameter, p.hand)
    rng = np.random.default_rng(0)
    r = s.radius * np.sqrt(rng.uniform(0.04, 1.0, 400))
    th = rng.uniform(0, 2 * np.pi, 400)
    X = np.full(400, s.x)
    Y, Z = s.y + r * np.sin(th), s.z + r * np.cos(th)
    vals = {"T_prop": 10.0, "Q_prop": 0.3}
    for c, sign in (("x", 1.0), ("y", -1.0), ("z", 1.0)):
        fs = pr.evaluate_expression(ex_s[c], X, Y, Z, vals)
        fp = pr.evaluate_expression(ex_p[c], X, -Y, Z, vals)
        assert np.allclose(fp, sign * fs, rtol=1e-12, atol=1e-12) and np.abs(fs).max() > 0, c


# ------------------------------------------------------------------------------------------------- the disks in Fluent
def _twin_params(y=0.25, D=0.1, half=False):
    a = ar.build({"propeller": {"arrangement": "twin", "placement": "absolute", "x": 1.4, "y": y, "z": -0.12, "diameter": D,
                                "hub_diameter": 0.18 * D}}, 4.0, 0.25, 0.6)
    p = {"propeller": a.first.as_dict(), **a.as_params(), "speed": {"V": 1.2}, "fluids": {"water": {"rho": 998.2}},
         "symmetry": {"force_factor": 2.0 if half else 1.0, "domain": "half" if half else "full"}, "reference_values": {"area": 1.3}}
    return p


def test_a_twin_pair_in_a_full_domain_gets_its_own_loads_sources_and_thrust_reports(tmp_path):
    cfg = _cfg(tmp_path, arrangement="twin")
    params = _twin_params()
    geoms = pw.disk_geometries(params, cfg, half=False)
    assert [g["suffix"] for g in geoms] == ["_1", "_2"] and [g["hand"] for g in geoms] == ["right", "left"]
    s = _fake_session({"fluid_water": True, "fluid_air": True})
    info = pw.setup_disk(s, cfg, params, {"fluid": ["fluid_water", "fluid_air"]}, lambda *a: None, geometry=geoms)
    ne = s.settings.setup.named_expressions
    assert info["enabled"] and {"T_prop_1", "Q_prop_1", "T_prop_2", "Q_prop_2", "prop_src_x_1", "prop_src_y_2"} <= set(ne.get_object_names())
    assert ne["prop_src_x"]["definition"] == "prop_src_x_1 + prop_src_x_2"          # the one term of each zone holds both
    src = s.settings.setup.cell_zone_conditions.fluid["fluid_water"].phase["mixture"].sources
    assert src.terms["x-momentum"] == [{"option": "value", "value": "prop_src_x"}]
    assert info["applied_reports"] == [["T_applied_1_1", "T_applied_1_2"], ["T_applied_2_1", "T_applied_2_2"]]
    rd = s.settings.solution.report_definitions
    assert rd.single_valued_expression["T_applied_2_1"]["definition"] == "VolumeInt(prop_src_x_2, ['fluid_water'])"
    # in a half domain the starboard disk alone, with the names of a single disk
    hp = _twin_params(half=True)
    g1 = pw.disk_geometries(hp, cfg, half=True)
    assert len(g1) == 1 and g1[0]["y"] > 0 and g1[0]["hand"] == "right" and g1[0]["suffix"] == ""


@pytest.mark.parametrize("half", [False, True])
def test_the_loop_with_two_propellers_finds_the_point_where_both_carry_the_ship(tmp_path, monkeypatch, half):
    """Stand-ins for Fluent, as for a single screw (tests/test_powering.py): the bare hull resists R0; with the propellers
    the hull resists R0 + t0 x (their total thrust); each disk's cells carry its own share of the load set (90 % and 85 %).
    Full domain: two disks.  Half domain: the starboard disk, the hull forces doubled by the force factor."""
    cfg = _cfg(tmp_path, arrangement="twin")
    cfg["powering"].update(window=10)
    V, w, t0, R0, rho = 1.2, 0.12, 0.10, 18.0, 998.2
    params = _twin_params(half=half)
    kappa = {"": 0.9, "_1": 0.9, "_2": 0.85}
    plant = {"T": {}, "R": R0}
    geoms = pw.disk_geometries(params, cfg, half=half)
    names = {f"T_applied{g['suffix']}": g["suffix"] for g in geoms}

    def felt_total():
        per = [kappa[g["suffix"]] * plant["T"].get(g["suffix"], 0.0) for g in geoms]
        return sum(per) * (2.0 if half else 1.0)                # a half domain holds one of the two propellers

    def run_case(c, m, out, n, should_stop=None, seed=None, between_blocks=None, final_name=None, interpolated_start=False):
        m = dict(m, iterations_run=n, iterations_total=(seed or {}).get("before", 0) + n, zones={"fluid": ["fluid"]},
                 case_data_final=str(Path(out) / (final_name or "w_final.cas.h5")))
        m.setdefault("report_file", str(Path(out) / "c.out"))
        if between_blocks is None:
            return m
        conv = type("C", (), {"state": {"engineering": {"converged": True}}})()
        for k in range(1, 80):
            plant["R"] = R0 + t0 * felt_total()
            if between_blocks(m["iterations_total"] - n + 20 * k, conv) == "stop":
                return dict(m, stopped="converged", iterations_run=20 * k)
        return m

    def post_process(c, p, case, out, solver=None, report_file=None, study_point=False):
        Path(out).mkdir(parents=True, exist_ok=True)
        return {"full_ship": {"R_total": R0, "C_T": 0.005, "wetted_area": 1.3}, "nominal_wake": {"w_nominal": w}}

    def setup(solver, c, p, z, log, geometry=None):
        gl = geometry if isinstance(geometry, list) else [dict(geometry, suffix="")]
        return {"enabled": True, "where": "mixture of fluid", "messages": [], "geoms": gl,
                "applied_reports": [[f"T_applied{g['suffix']}"] for g in gl], "applied_report": [f"T_applied{g['suffix']}" for g in gl]}

    monkeypatch.setattr(sol, "run_case", run_case)
    monkeypatch.setattr(post, "post_process", post_process)
    monkeypatch.setattr(pw, "setup_disk", setup)
    monkeypatch.setattr(pw, "set_load", lambda solver, T, Q, suffix="": plant["T"].__setitem__(suffix, T))
    monkeypatch.setattr(pw, "applied_thrust", lambda solver, nm=None: kappa[names[nm[0]]] * plant["T"].get(names[nm[0]], 0.0))
    monkeypatch.setattr(pw, "_drag_mean", lambda f, after, window, factor: plant["R"])
    monkeypatch.setattr(pw, "_drag_mean_of", lambda f, after, window, factor: plant["R"])
    monkeypatch.setattr(pw, "drag_period_mean", lambda it, rt, window: (plant["R"] / (2.0 if half else 1.0), None, "stand-in"))
    V_A = V * (1 - w)
    monkeypatch.setattr(pw, "inflow_speed", lambda solver, geo, **k: V_A)
    out = pw.run(cfg, params, {"_solver": _solver()}, tmp_path / "solver", tmp_path / "post", log=lambda *a: None)
    p = out["powering"]
    # both propellers together carry the ship: N T_felt = R0 / (1 - t0); t from the total thrust; P_D in total
    assert p["n_propellers"] == 2 and p["settled"]
    assert felt_total() == pytest.approx(R0 / (1 - t0), rel=0.02) and p["t"] == pytest.approx(t0, abs=0.02)
    assert p["P_D"] == pytest.approx(2.0 * p["P_D_per_shaft"]) and p["T_total"] == pytest.approx(2.0 * p["T"])
    # each disk's load scale is its own: the cells' share undone
    assert [r for r in p["renorms"]] == pytest.approx([1 / kappa[g["suffix"]] for g in geoms], rel=0.02)
    assert len(p["disks"]) == (1 if half else 2)


# ------------------------------------------------------------------------------------------------- the formulas
def test_the_powering_formulas_with_n_propellers_by_hand_and_a_single_screw_unchanged():
    ow = pr.curve_from_cfg({"propeller": {"open_water": {"source": "table", "table": TABLE}}})
    D, rho, V, R0, F_D = 0.1, 998.2, 1.2, 18.0, 2.0
    n = 12.0
    T, Q, J = pr.thrust_for(n, V * 0.85, D, rho, ow)
    one = pr.powering(T, Q, n, D, rho, V, R0, F_D, ow)
    two = pr.powering(T, Q, n, D, rho, V, R0, F_D, ow, n_propellers=2)
    assert one["t"] == pytest.approx((T - (R0 - F_D)) / T) and one["P_D"] == pytest.approx(2 * math.pi * n * Q)
    assert two["t"] == pytest.approx((2 * T - (R0 - F_D)) / (2 * T)) and two["P_D"] == pytest.approx(2 * 2 * math.pi * n * Q)
    assert two["eta_D_from_powers"] == pytest.approx((R0 - F_D) * V / two["P_D"]) and two["w_T"] == pytest.approx(one["w_T"])
