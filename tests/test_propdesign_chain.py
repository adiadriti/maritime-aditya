"""0.17.0: the published criteria of the propeller design data (Burrill against the ABS worked example, Keller, Holtrop's
propulsion factors), the design chain from a run's results, and the disk that fits any stern with the class clearances."""
import math
from pathlib import Path

import numpy as np
import pytest

from hullres import features as feat
from hullres import naval_arch as na
from hullres import propdesign as pd
from hullres import sternroom as sr

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------- the published criteria
def test_burrill_reproduces_the_abs_worked_example():
    """ABS Guidance Notes on Ship Vibration (2023) 3/7.1: T 1400 kN, D 6 m, 120 rpm, 22 kn with w 0.2, P/D 0.9, shaft 4.5 m
    deep, p_a 101.3 kPa, p_c 6.9 kPa: q_0.7R 399.3 kPa, sigma 0.35; on the 5 % line tau_c about 0.16, A_D/A_0 0.90."""
    VA = 22.0 * 1852.0 / 3600.0 * 0.8
    b = na.burrill(1400e3, 6.0, 2.0, VA, 0.9, 0.90, 4.5, 1025.0, "5", p_atm=101300.0, p_v=6900.0)
    assert b["q_07R"] == pytest.approx(399.3e3, rel=2e-3) and b["sigma_07R"] == pytest.approx(0.35, abs=2e-3)
    assert b["tau_c"] == pytest.approx(0.16, abs=2e-3)                        # A_D/A_0 0.90 is on the chart's 0.16
    # the fitted lines (Birk 2019) against the chart's readings at sigma 0.35: 5 % about 0.16, 10 % about 0.2
    assert na.burrill_limit(0.35, "5") == pytest.approx(0.152, abs=2e-3) and na.burrill_limit(0.35, "10") == pytest.approx(0.198, abs=2e-3)
    # the blade area that puts the propeller on the fitted 5 % line: A_P = T / (tau q), A_P = A_D (1.067 - 0.229 P/D)
    assert b["AE_min"] == pytest.approx(1400e3 / (na.burrill_limit(b["sigma_07R"], "5") * b["q_07R"]) / ((1.067 - 0.229 * 0.9) * math.pi * 9.0),
                                        rel=1e-12)


def test_keller_by_hand():
    # A_E/A_0 = K + (1.3 + 0.3 Z) T / (D^2 (p_0 + rho g h - p_v)), K 0.2 single screw
    T, D, h, Z, rho = 400e3, 4.0, 3.5, 4, 1025.0
    hand = 0.2 + (1.3 + 1.2) * T / (16.0 * (101325.0 + rho * na.G * h - 1705.0))
    assert na.keller_area_ratio(T, D, h, Z, rho) == pytest.approx(hand, rel=1e-14)
    assert na.keller_area_ratio(T, D, h, Z, rho, screws=2) == pytest.approx(hand - 0.1, rel=1e-14)


def _ship():
    # a 100 m single-screw cargo ship: the cruiser-stern trial hull at 1:25
    return na.HoltropInput(L=100.0, B=13.75, T=5.5, vol=4542.0, cb=0.6007, cp=0.6720, cm=0.8939, cwp=0.7114, lcb=-0.006, S=1664.5,
                           rho=1025.9, mu=1.2209e-3)


def test_holtrop_propulsion_as_transcribed_and_in_the_typical_ranges():
    s = _ship()
    hr = na.holtrop_resistance(s, 8.14)
    p = na.holtrop_propulsion(s, 3.9, hr.cf, hr.one_plus_k1, hr.notes["c_a"], AE_A0=0.75)
    # Holtrop (1984) single screw, written out again from the paper's printed form (B/T_A < 5, c8 < 28, C_P < 0.7)
    C_V = hr.one_plus_k1 * hr.cf + hr.notes["c_a"]
    c8 = s.B * s.S / (s.L * 3.9 * s.T)
    c11 = s.T / 3.9
    c19 = 0.12997 / (0.95 - s.cb) - 0.11056 / (0.95 - s.cp)
    cp1 = 1.45 * s.cp - 0.315 - 0.0225 * s.lcb
    w = c8 * C_V * s.L / s.T * (0.050776 + 0.93405 * c11 * C_V / (1 - cp1)) + 0.27915 * math.sqrt(s.B / (s.L * (1 - cp1))) + c19
    t = 0.25014 * (s.B / s.L) ** 0.28956 * (math.sqrt(s.B * s.T) / 3.9) ** 0.2624 / (1 - s.cp + 0.0225 * s.lcb) ** 0.01762
    eR = 0.9922 - 0.05908 * 0.75 + 0.07424 * (s.cp - 0.0225 * s.lcb)
    assert (p["w"], p["t"], p["eta_R"]) == pytest.approx((w, t, eR), rel=1e-12)
    assert 0.15 < p["w"] < 0.45 and 0.10 < p["t"] < 0.30 and 0.98 < p["eta_R"] < 1.07       # about MAN's table 2.02
    # c11's cube (the 1984 paper; a reference book prints a square): continuous at T_A/D = 2
    lo = na.holtrop_propulsion(s, s.T / 1.999999, hr.cf, hr.one_plus_k1, hr.notes["c_a"])["c11"]
    hi = na.holtrop_propulsion(s, s.T / 2.000001, hr.cf, hr.one_plus_k1, hr.notes["c_a"])["c11"]
    assert lo == pytest.approx(2.0, abs=1e-5) and hi == pytest.approx(2.0, abs=1e-5)
    # a fuller stern (U-sections, C_stern +10) has more wake
    s2 = _ship()
    s2.c_stern = 10.0
    assert na.holtrop_propulsion(s2, 3.9, hr.cf, hr.one_plus_k1, hr.notes["c_a"])["w"] > p["w"]


# ------------------------------------------------------------------------------------------- the design data chain
def _params_results():
    h = {"LWL": 4.0, "BWL": 0.55, "T": 0.22, "VOLM": 0.2907, "CB": 0.6007, "CP": 0.6720, "CM": 0.8939, "CWP": 0.7114, "LCB_pct": -0.006,
         "WSA": 2.663}
    params = {"hydrostatics": h, "features": {"z_keel": -0.22, "T_mid": 0.22, "LWL": 4.0, "x_stern": 2.0, "x_aft": 2.0, "transom": {"present": False}},
              "speed": {"V": 1.6287}, "fluids": {"water": {"rho": 998.2, "mu": 8.889e-4}}}
    res = {"full_ship": {"speed": 1.6287, "length": 4.0, "wetted_area": 2.663, "C_T": 0.0050, "re": 7.32e6, "one_plus_k": 1.142,
                         "R_total": 0.0050 * 0.5 * 998.2 * 1.6287 ** 2 * 2.663, "C_F_ittc57": 0.00317},
           "nominal_wake": {"w_nominal": 0.30, "disk": {"x": 2.04, "z": -0.136, "diameter": 0.157}}}
    cfg = {"post": {"ittc78_extrapolation": {"enabled": True, "scale": 25.0}}}
    return params, res, cfg


def test_the_design_data_follow_their_chain_and_recommend_the_best_that_passes():
    params, res, cfg = _params_results()
    d = pd.design(res, params, cfg, hull=None)
    b, f, rq = d["basis"], d["factors"], d["required"]
    assert b["scale"] == 25.0 and b["L"] == pytest.approx(100.0) and "ITTC-78" in b["R_T_source"]
    assert f["source"].startswith("Holtrop (1984)") and not f["self_propelled"]
    assert rq["T"] == pytest.approx(b["R_T"] / (1 - f["t"]), rel=1e-12) and rq["V_A"] == pytest.approx(b["V"] * (1 - f["w"]), rel=1e-12)
    assert d["room"]["D"] == pytest.approx(25 * 0.75 * 0.22) and not d["room"]["measured"]
    n_eval = 0
    for c in d["candidates"]:
        if c.get("eta_D"):
            n_eval += 1
            # the delivered power two ways: P_E / eta_D, and T V_A / (eta_0 eta_R)
            assert c["P_D_W"] == pytest.approx(rq["T"] * rq["V_A"] / (c["eta_0"] * c["eta_R"]), rel=1e-9)
            assert c["P_MCR_W"] == pytest.approx(c["P_D_W"] / 0.99 * 1.15 / 0.90, rel=1e-12)
            lo, hi = pd.AE_RANGE[c["Z"]]
            assert lo - 1e-9 <= c["AE_A0"] <= hi + 1e-9 and c["AE_A0"] >= min(c["AE_keller"], hi) - 1e-9
            if c["passes"]:
                assert c["burrill"]["margin"] >= 0
    assert n_eval == 4
    r = d["recommended"]
    ok = [c for c in d["candidates"] if c["passes"]]
    best = max(ok, key=lambda c: c["eta_D"])
    near5 = [c for c in ok if c["Z"] == 5 and c["eta_D"] >= best["eta_D"] * (1 - 0.005)]
    want = near5[0] if near5 else best                         # within 0.5 % of the best: five blades (ABS)
    assert r["Z"] == want["Z"] and r["eta_D"] == want["eta_D"] and r["D_model"] == pytest.approx(r["D"] / 25)
    # without a preferred blade number: the best eta_D
    d0 = pd.design(res, params, dict(cfg, propeller_design={"prefer_blades": None}), hull=None)
    assert d0["recommended"]["eta_D"] == max(c["eta_D"] for c in d0["candidates"] if c["passes"])
    # the recommended propeller goes into the configuration for the next self-propelled run
    c2 = pd.use_recommended({"propeller": {"diameter": 0.1, "x": 1.0}}, d)
    p2 = c2["propeller"]
    assert "diameter" not in p2 and p2["placement"] == "auto" and p2["diameter_over_T"] == pytest.approx(r["D_model"] / 0.22, abs=1e-4)
    assert p2["open_water"]["source"] == "bseries" and p2["open_water"]["Z"] == r["Z"]
    assert p2["open_water"]["AE_A0"] == pytest.approx(r["AE_A0"], abs=1e-3) and p2["open_water"]["P_D"] == pytest.approx(r["P_D"], abs=1e-4)
    # a shaft speed given: the diameter is 0.95 of the open-water optimum at that speed (or the room)
    d2 = pd.design(res, params, dict(cfg, propeller_design={"shaft_rpm": 120.0}), hull=None)
    assert d2["candidates_at_shaft_speed"]
    for c in d2["candidates_at_shaft_speed"]:
        if c.get("rpm"):
            assert c["rpm"] == pytest.approx(120.0) and c["D"] <= min(0.95 * c["D_open_water_optimum"], d2["room"]["D"]) * (1 + 1e-9)


def test_the_design_data_use_the_self_propulsion_point_or_the_nominal_wake_when_asked():
    params, res, cfg = _params_results()
    res["powering"] = {"t": 0.15, "w_T": 0.28, "eta_R": 1.0, "settled": True, "ship": {"w_TS": 0.22, "t": 0.15, "eta_R": 1.0}}
    d = pd.design(res, params, cfg, hull=None)
    assert d["factors"]["self_propelled"] and (d["factors"]["w"], d["factors"]["t"]) == (0.22, 0.15)
    assert all(c["eta_R"] == 1.0 for c in d["candidates"] if c.get("eta_R") is not None)
    del res["powering"]
    d = pd.design(res, params, dict(cfg, propeller_design={"wake_source": "cfd_nominal"}), hull=None)
    nm = d["factors"]["nominal"]
    assert d["factors"]["w"] == pytest.approx(nm["w_n_ship"]) and nm["w_n_ship"] < 0.30      # the ship's wake is the smaller
    # before any CFD: Holtrop's resistance for the ship
    d = pd.design(None, params, cfg, hull=None)
    assert "Holtrop" in d["basis"]["R_T_source"] and d["basis"]["R_T"] == pytest.approx(d["basis"]["holtrop"]["R_T"])


# ------------------------------------------------------------------------------------------- the room at the stern
@pytest.mark.parametrize("stl", ["transom/transom_full.stl", "wigley/wigley_full.stl"])
def test_the_disk_fits_the_stern_with_the_class_clearances_on_any_stern(stl):
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.load(str(ROOT / "examples" / stl), force="mesh")
    m.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))                   # model frame (bow +x) -> CFD frame (bow -x)
    z0 = float(m.bounds[0, 2]) + 0.25                                     # floating at 0.25 m above the keel
    m.apply_translation([0.0, 0.0, -z0])
    f = feat.hull_features(m, V=1.6)
    T = float(f["T_mid"])
    req = sr.requirements({}, 4)
    r = sr.fit(m, f, 0.75 * T, 0.18, req, 0.0)
    assert r is not None
    D = r["diameter"]
    assert r["tip_clearance_over_D"] >= req["tip_clearance_over_D"] - 1e-9 and r["clearance_07R_over_D"] >= req["clearance_07R_over_D"] - 1e-9
    assert r["baseline_clearance_over_D"] == pytest.approx(0.035, abs=1e-9) and r["tip_immersion_over_D"] >= 0.2 - 1e-9
    assert not r["disk_inside_hull"] and r["x"] <= f["x_aft"] + 0.5 * D + 1e-9
    # the most forward station: a little further forward it does not fit
    room = sr.Room(m, x_from=r["x"] - 3 * D, z_to=r["z"] + 3 * D)
    ahead = sr.measure(m, r["x"] - 0.05 * D, 0.0, r["z"], D, 0.18, 0.0, z_keel=f["z_keel"], room=room)
    tr = f.get("transom") or {}
    near_transom = bool(tr.get("present")) and abs(r["x"] - 0.05 * D - float(tr["x"])) < 0.25 * D
    assert (near_transom or ahead["disk_inside_hull"] or ahead["tip_clearance_over_D"] < req["tip_clearance_over_D"]
            or ahead["clearance_07R_over_D"] < req["clearance_07R_over_D"])
    if tr.get("present"):
        assert abs(r["x"] - float(tr["x"])) >= 0.25 * D - 1e-9                 # out of the transom's corner flow


# ------------------------------------------------------------------------------------------- the hull's inside meshed
def test_a_mesh_with_cells_inside_the_hull_stops_before_it_iterates():
    """The live self-propelled run of 12 November 2026 (the mirrored cruiser hull in a full domain): the hull's walls had
    fluid on both sides, the wetted area at rest was twice the hydrostatic one and the pressure force 0.6 % of the
    buoyancy; Fluent then stopped at its first iteration.  The half-domain run of the same hull: no shadows, -0.06 % and
    +0.37 %."""
    from hullres.solver_pyfluent import hull_inside_meshed

    live = ["ship", "ship-shadow", "ship.1", "ship.1-shadow", "ship:1285", "ship:1285-shadow"]
    why = hull_inside_meshed(live, 5.32179, 2.66315, 17.69, 2847.0)
    assert why and "cells inside the hull" in why and "2.00 times" in why and "1 % of the buoyancy" in why
    assert hull_inside_meshed(["ship", "ship.1"], 1.3308, 1.33157, 1429.0, 1423.0) is None
    assert hull_inside_meshed(live, 2.67, 2.66315, 2840.0, 2847.0) is None          # shadows alone (a baffle) do not stop it
