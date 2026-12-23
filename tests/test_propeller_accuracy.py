"""0.16.0: the accuracy of the propeller's physics, each against an independent result.

- The disk's induction ahead of it (nested vortex cylinders): exact on the axis, one half of the far-wake velocity just
  ahead of the disk inside it and nothing outside, the far-field decay of a sink of the wake's volume flux, the
  momentum of every ring summing to the thrust, and linear in the thrust at a light load.
- The B-series Reynolds correction: a published program output, and nothing at or below Re 2e6.
- The ITTC-78 ship powering: the scale correction of the curve by hand from the procedure's formulas, the full-scale
  wake and its cap, and an exact scaling identity (no scale effect: Froude scaling of the model point).
"""
import math

import numpy as np
import pytest

from hullres import naval_arch as na
from hullres import propeller as pr

rho, R, rh = 998.2, 0.05, 0.18


# ---- the induction --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("a", [0.02, 0.05, 0.11])
def test_the_vortex_cylinder_is_exact_on_its_axis(a):
    for x in (-3 * a, -a, -0.3 * a, -0.01 * a):
        assert pr.cylinder_axial(x, np.array([1e-12]), a)[0] == pytest.approx(0.5 * (1 + x / math.hypot(x, a)), rel=1e-9)


def test_just_ahead_of_the_disk_the_induction_is_half_the_far_wake_inside_and_none_outside():
    g_in = pr.cylinder_axial(-1e-7 * R, np.array([0.1 * R, 0.5 * R, 0.8 * R]), R)
    g_out = pr.cylinder_axial(-1e-7 * R, np.array([1.3 * R, 2.0 * R]), R)
    assert np.allclose(g_in, 0.5, atol=2e-4) and np.allclose(g_out, 0.0, atol=2e-4)


def test_far_ahead_the_disk_draws_like_a_sink_of_its_wakes_volume_flux():
    """|x| >> R: u = Q_w / (4 pi x^2), Q_w the far wake's extra volume flux sum W_k A_k (linear theory)."""
    T, V = 8.0, 1.0
    x = -40.0 * R
    a, rs, G = pr._g_matrix(R, rh, x)
    W = pr.ring_far_wake(T, rho, R, rh, V, a)
    Qw = float((W * math.pi * (a[1:] ** 2 - a[:-1] ** 2)).sum())
    assert pr.induced_annulus_mean(T, rho, R, rh, V, x) == pytest.approx(Qw / (4 * math.pi * x * x), rel=2e-3)


def test_the_rings_momentum_sums_to_the_thrust_and_follows_the_hough_ordway_loading():
    T, V = 12.0, 1.1
    a = np.linspace(rh * R, R, 401)
    W = pr.ring_far_wake(T, rho, R, rh, V, a)
    w0 = 0.5 * W
    A = math.pi * (a[1:] ** 2 - a[:-1] ** 2)
    assert float((2 * rho * w0 * (V + w0) * A).sum()) == pytest.approx(T, rel=1e-12)
    # the thrust per area follows r* sqrt(1 - r*): largest near r* = 2/3, zero at the hub and the tip
    p = 2 * rho * w0 * (V + w0)
    am = 0.5 * (a[1:] + a[:-1])
    rstar = (am / R - rh) / (1 - rh)
    assert rstar[np.argmax(p)] == pytest.approx(2 / 3, abs=0.01) and p[0] < 0.1 * p.max() and p[-1] < 0.1 * p.max()


def test_at_a_light_load_the_induction_is_linear_in_the_thrust_and_smaller_than_on_the_axis():
    V, x = 1.2, -2 * R * 0.5
    u1 = pr.induced_annulus_mean(0.01, rho, R, rh, V, x)
    u2 = pr.induced_annulus_mean(0.02, rho, R, rh, V, x)
    assert u2 / u1 == pytest.approx(2.0, rel=1e-3)
    # the annulus lies off the axis, where a cylinder's upstream induction is weaker: below the on-axis value
    assert u1 < pr.induced_on_axis(0.01, rho, R, rh, V, x)


# ---- the B-series Reynolds correction -------------------------------------------------------------------------------
def test_the_b_series_reynolds_correction_reproduces_a_published_value():
    """University of Michigan NA 470 'POP' program output: Z 4, A_E/A_0 0.6293, P/D 0.8171, J 0.5408, Re 3.68e7 gives
    K_T 0.1615, K_Q 0.02205, eta_0 0.631 (every printed digit)."""
    kt, kq = pr.bseries_kt_kq(4, 0.6293, 0.8171, 0.5408)
    dkt, dkq = pr.bseries_reynolds_delta(4, 0.6293, 0.8171, 0.5408, 0.368e8)
    KT, KQ = kt + dkt, kq + dkq
    assert round(KT, 4) == 0.1615 and round(KQ, 5) == 0.02205 and round(0.5408 * KT / (2 * math.pi * KQ), 3) == 0.631
    assert round(kq, 4) == 0.0232                       # without the correction the printed K_Q is not reached
    assert pr.bseries_reynolds_delta(4, 0.6293, 0.8171, 0.5408, 2.0e6) == (0.0, 0.0)
    assert pr.bseries_reynolds_delta(4, 0.6293, 0.8171, 0.5408, 5.0e5) == (0.0, 0.0)
    # the curve the disk is loaded from is the same polynomial
    ow = pr.bseries(4, 0.6293, 0.8171)
    assert ow.kt(0.5408) == pytest.approx(kt, abs=2e-4) and ow.kq(0.5408) == pytest.approx(kq, abs=2e-5)


def test_the_b_series_blade_at_seven_tenths_of_the_radius():
    s = pr.bseries_section_07(4, 0.70)
    assert s["c_over_D"] == pytest.approx(2.144 * 0.70 / 4) and s["t_over_D"] == pytest.approx(0.0216 - 0.0015 * 4)
    assert s["t_over_c"] == pytest.approx((0.0216 - 0.006) / (2.144 * 0.7 / 4))


# ---- ITTC-78 --------------------------------------------------------------------------------------------------------
def test_the_ittc78_scale_correction_of_the_curve_by_hand():
    P, c, tc, Z, cS, Re, kp = 1.0, 0.375, 0.04, 4, 1.8, 3.0e5, 30e-6
    d = pr.ittc78_delta_k(P, c, tc, Z, cS, Re, kp)
    f = 2 * (1 + 2 * tc)
    CDM = f * (0.044 / Re ** (1 / 6) - 5 / Re ** (2 / 3))
    CDS = f * (1.89 + 1.62 * math.log10(cS / kp)) ** -2.5
    assert d["C_DM"] == pytest.approx(CDM, rel=1e-12) and d["C_DS"] == pytest.approx(CDS, rel=1e-12)
    assert d["dKT"] == pytest.approx(-(CDM - CDS) * 0.3 * P * c * Z, rel=1e-12)
    assert d["dKQ"] == pytest.approx((CDM - CDS) * 0.25 * c * Z, rel=1e-12)
    assert d["dKT"] < 0 < d["dKQ"]                       # the ship's propeller: more thrust, less torque at the same J


def test_the_full_scale_wake():
    w = pr.full_scale_wake(0.30, 0.18, 1.2, 0.0015, 0.0035, 0.0002, 0.04)
    assert w == pytest.approx((0.18 + 0.04) + (0.30 - 0.18 - 0.04) * (1.2 * 0.0015 + 0.0002) / (1.2 * 0.0035), rel=1e-12)
    assert w < 0.30
    # a model wake below t + w_R: the formula would give more than the model's wake (0.21), and the procedure caps it there
    assert (0.18 + 0.04) + (0.20 - 0.18 - 0.04) * (1.2 * 0.0015) / (1.2 * 0.0035) > 0.20
    assert pr.full_scale_wake(0.20, 0.18, 1.2, 0.0015, 0.0035, 0.0, 0.04) == pytest.approx(0.20)


def _model_point(ow, lam=20.0):
    """A model self-propulsion point whose thrust balances R_TM / (1 - t) (F_D = 0: C_TS = C_TM) and the ITTC-78 block
    of a run whose ship has the same C_T, C_F and no allowance: no scale effect at all."""
    D_M, V_M, t, w = 0.2, 1.5, 0.18, 0.28
    S_M, C_TM = 4.0, 0.0045
    rho_ = 1000.0
    R_TM = C_TM * 0.5 * rho_ * V_M ** 2 * S_M
    T = R_TM / (1 - t)
    load = S_M * C_TM / (2 * D_M ** 2 * (1 - t) * (1 - w) ** 2)
    J = pr._solve_load(ow.kt, load, 0.01, 1.2)
    n = (1 - w) * V_M / (J * D_M)
    Q = ow.kq(J) * rho_ * n ** 2 * D_M ** 5
    p = {"t": t, "w_T": w, "eta_R": 1.0, "J_T": J, "n": n, "T": T, "Q": Q, "P_D": 2 * math.pi * n * Q}
    e = {"scale": lam, "one_plus_k": 1.2, "speed_ship": V_M * math.sqrt(lam), "wetted_area_ship": S_M * lam ** 2, "rho_ship": rho_,
         "mu_ship": 1e-3, "C_TS": C_TM, "C_FS": 0.003, "C_FM": 0.003, "delta_C_F": 0.0}
    return p, e, {"propeller": {"diameter": D_M}}


def test_without_a_scale_effect_the_ship_point_is_the_froude_scaled_model_point():
    """Same C_T, C_F at both scales and no section correction: w_TS = w_TM, J_TS = J_TM, n_S = n_M / sqrt(lambda),
    T_S = T_M lambda^3, P_DS = P_DM lambda^3.5 exactly."""
    ow = pr.OpenWater([0.0, 0.3, 0.6, 0.9, 1.1], [0.42, 0.33, 0.22, 0.09, 0.0], [0.050, 0.043, 0.034, 0.022, 0.013])
    lam = 20.0
    p, e, params = _model_point(ow, lam)
    cfg = {"propeller": {"open_water": {"source": "table", "table": [[0.0, 0.42, 0.05]]}}, "powering": {"rudder_wake": 0.04}}
    s = pr.ship_powering(p, {"ittc78": e}, params, cfg, ow)
    assert s["w_TS"] == pytest.approx(p["w_T"], rel=1e-12) and s["J_TS"] == pytest.approx(p["J_T"], rel=1e-9)
    assert s["n"] == pytest.approx(p["n"] / math.sqrt(lam), rel=1e-9)
    assert s["T_S"] == pytest.approx(p["T"] * lam ** 3, rel=1e-9)
    assert s["P_DS"] == pytest.approx(p["P_D"] * lam ** 3.5, rel=1e-9)
    assert s["eta_D"] == pytest.approx(s["P_ES"] / s["P_DS"]) and "not given" in s["curve_correction"]


def test_a_b_series_ship_gets_the_section_correction_and_the_reynolds_cross_check():
    ow = pr.bseries(4, 0.70, 1.0)
    p, e, params = _model_point(ow, 25.0)
    e.update(C_FS=0.0015, C_FM=0.0035, delta_C_F=0.0002, C_TS=0.0030)
    cfg = {"propeller": {"open_water": {"source": "bseries", "Z": 4, "AE_A0": 0.70, "P_D": 1.0}}, "powering": {}}
    s = pr.ship_powering(p, {"ittc78": e}, params, cfg, ow)
    assert s["w_TS"] < p["w_T"] and s["dK"]["dKT"] < 0 < s["dK"]["dKQ"] and "ITTC-78 at 0.7 R" in s["curve_correction"]
    assert 0.3 < s["eta_0"] < 0.8 and 0.3 < s["eta_D"] < 0.9
    # the series' own Reynolds correction at the ship's Re gives a power within a few per cent of the ITTC-78 one
    assert s["Re_075_ship"] > 1e7 and s["P_DS_bseries_reynolds"] == pytest.approx(s["P_DS"], rel=0.06)
    # at ship scale (no extrapolation) there is nothing to scale
    assert pr.ship_powering(p, {}, params, cfg, ow) is None


def test_the_extrapolation_records_what_the_ship_powering_reads():
    e = na.ittc78_extrapolate(c_t_model=0.005, re_model=4e6, one_plus_k=1.15, scale=24.0, speed_ship=7.0, length_ship=72.0,
                              wetted_area_ship=1500.0)
    for k in ("one_plus_k", "speed_ship", "wetted_area_ship", "rho_ship", "mu_ship", "C_FS", "C_FM", "delta_C_F", "C_TS"):
        assert e[k] is not None


def test_the_induction_has_converged_in_its_rings_and_its_radii(monkeypatch):
    """The default 24 rings and 32 radii against twice as many: within 0.05 % of the induced velocity."""
    out = {}
    for nr, ns in ((pr.N_RINGS, pr.N_SAMPLE), (2 * pr.N_RINGS, 2 * pr.N_SAMPLE)):
        monkeypatch.setattr(pr, "N_RINGS", nr)
        monkeypatch.setattr(pr, "N_SAMPLE", ns)
        monkeypatch.setattr(pr, "_G_CACHE", {})
        out[nr] = [pr.induced_annulus_mean(6.0, rho, R, rh, 1.0, x) for x in (-0.1 * R, -0.4 * R, -1.0 * R)]
    a, b = out.values()
    assert np.allclose(a, b, rtol=5e-4)


def test_the_ships_air_resistance_is_in_its_c_t_and_not_in_f_d():
    S_S, A_V = 2000.0, 300.0
    c_aa = na.air_resistance_coefficient(A_V, S_S, cd_air=0.8, rho_air=1.226, rho_ship=1025.87)
    assert c_aa == pytest.approx(0.8 * 1.226 * A_V / (1025.87 * S_S), rel=1e-12) and na.air_resistance_coefficient(None, S_S) == 0.0
    e0 = na.ittc78_extrapolate(c_t_model=0.005, re_model=4e6, one_plus_k=1.2, scale=24.0, speed_ship=7.0, length_ship=72.0, wetted_area_ship=S_S)
    e1 = na.ittc78_extrapolate(c_t_model=0.005, re_model=4e6, one_plus_k=1.2, scale=24.0, speed_ship=7.0, length_ship=72.0, wetted_area_ship=S_S,
                               c_aa=c_aa)
    assert e1["C_TS"] == pytest.approx(e0["C_TS"] + c_aa, rel=1e-12)
    # F_D is the model's friction correction: the ship's air resistance does not enter it
    assert pr.friction_correction(e1, 0.005, 100.0, 4.0) == pytest.approx(pr.friction_correction(e0, 0.005, 100.0, 4.0), rel=1e-12)


def test_the_post_stage_takes_a_given_form_factor_and_the_air_area(tmp_path):
    """A run at a scale of 25 through the mock Fluent session: 1+k as given (not Holtrop's) and the air resistance in C_TS."""
    import copy

    import yaml
    from pathlib import Path

    from hullres import post_pyfluent as post
    from hullres.hydrostatics import compute_parametric_setup
    from test_smoke_mock_sessions import ROOT, make_solver

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    params = compute_parametric_setup(cfg, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "hydro", stability_curves=False)
    cfg = copy.deepcopy(cfg)
    cfg["hull"]["scale_ratio"] = 25.0
    cfg["post"]["ittc78_extrapolation"].update(one_plus_k=1.123, air_transverse_area_m2=250.0)
    for k in ("cfd_views", "renders_3d", "flow_field", "save_pictures", "mesh_pictures"):
        cfg["post"][k] = False
    zones = {"pressure_inlet": ["inflow_1"], "pressure_outlet": ["outflow_1"], "wall": ["ship_1"],
             "symmetry": ["side_1", "midplane", "midplane_finer_1", "top", "bottom"], "interior": ["interface", "interior-fluid"],
             "velocity_inlet": [], "outflow": []}
    solver = make_solver(zones)
    (tmp_path / "solver").mkdir()
    rf = tmp_path / "solver" / "coefficients.out"
    rf.write_text('"Iteration" "cd_drag" "cf_friction"\n1 0.01 0.005\n2 0.0049 0.0037\n', encoding="utf-8")
    r = post.post_process(cfg, params, None, tmp_path / "post", solver=solver, report_file=rf)
    e = r["ittc78"]
    assert e["one_plus_k"] == pytest.approx(1.123) and e["one_plus_k_source"] == "given"
    S_S = e["wetted_area_ship"]
    assert e["C_AA"] == pytest.approx(0.8 * 1.226 * 250.0 / (e["rho_ship"] * S_S), rel=1e-9) and "air_note" not in e
    assert "(given)" in Path(tmp_path / "post" / "resistance_report.md").read_text(encoding="utf-8")
