"""0.13.0: the propeller as a body-force disk — open-water curves, the Hough-Ordway loading and the very
expressions Fluent gets, the inflow less the disk's own induction, the friction correction, the rpm loop."""
import math

import numpy as np
import pytest

from hullres import naval_arch as na
from hullres import propeller as pr


def _curve():
    """A smooth, made-up open-water curve (K_T falls to zero at J = 1.0)."""
    J = np.linspace(0.0, 1.1, 23)
    return pr.OpenWater(J, 0.45 * (1 - J) - 0.02 * (1 - J) ** 2 + 0.0 * J, 0.06 * (1 - 0.8 * J) + 0.005, source="test")


def test_an_open_water_curve_and_its_thrust_identity():
    ow = _curve()
    assert ow.j_zero_thrust() == pytest.approx(1.0, abs=1e-9)
    for J in (0.2, 0.5, 0.8):
        assert ow.j_from_kt(ow.kt(J)) == pytest.approx(J, abs=1e-9)
    assert 0 < ow.eta0(0.6) < 1
    with pytest.raises(ValueError):
        pr.OpenWater([0.0, 0.5], [0.4, 0.2], [0.05, 0.03])


@pytest.mark.parametrize("hand", ["right", "left"])
def test_the_expressions_fluent_gets_carry_the_thrust_and_torque(hand):
    x_p, y_p, z_p, D, rh, th = 1.5, 0.0, -0.12, 0.10, 0.18, 0.006
    R = 0.5 * D
    T, Q = 12.0, 0.25
    ex = pr.source_expressions(x_p, y_p, z_p, R, rh, th, hand)
    # a fine grid through the disk: the same text Fluent gets, evaluated cell by cell
    n = 240                                       # cell centres, as Fluent evaluates a source
    xs = x_p + (np.arange(-8, 8) + 0.5) * (th / 8)
    ys = y_p + (np.arange(-n // 2, n // 2) + 0.5) * (2.1 * R / n)
    zs = z_p + (np.arange(-n // 2, n // 2) + 0.5) * (2.1 * R / n)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    dV = (xs[1] - xs[0]) * (ys[1] - ys[0]) * (zs[1] - zs[0])
    vals = {"T_prop": T, "Q_prop": Q}
    fx, fy, fz = (pr.evaluate_expression(ex[c], X, Y, Z, vals) for c in "xyz")
    assert fx.sum() * dV == pytest.approx(T, rel=0.02)                       # the thrust on the fluid, aft (+x)
    torque_x = ((Y - y_p) * fz - (Z - z_p) * fy).sum() * dV                  # about +x
    sign = -1.0 if hand == "right" else 1.0                                  # right-handed: turning about -x (clockwise seen from aft)
    assert torque_x == pytest.approx(sign * Q, rel=0.03)
    # nothing outside the disk; at the top of the disk a right-handed screw pushes the fluid to starboard (+y)
    top = (np.abs(X - x_p) < 1e-9) & (np.abs(Y - y_p) < 1e-3) & (Z > z_p + 0.5 * R)
    assert np.all(np.sign(fy[top][fy[top] != 0]) == (1 if hand == "right" else -1))
    assert np.all(fx[np.hypot(Y - y_p, Z - z_p) > R + 1e-9] == 0)


def test_the_loading_integrates_to_thrust_and_torque():
    R, rh, th = 0.05, 0.2, 0.004
    r = np.linspace(rh * R, R, 20001)
    T = np.trapezoid(pr.f_axial(r, 10.0, R, rh, th) * 2 * math.pi * r * th, r)
    Q = np.trapezoid(pr.f_tangential(r, 0.3, R, rh, th) * r * 2 * math.pi * r * th, r)
    assert T == pytest.approx(10.0, rel=1e-4) and Q == pytest.approx(0.3, rel=1e-4)


def test_the_inflow_less_the_disks_own_induction_gives_back_the_speed_of_advance():
    """An actuator disk in uniform flow: the plane upstream sees V + w(x); the correction returns V, so J = V/(nD)."""
    rho, R, rh, V, T = 998.2, 0.05, 0.18, 1.2, 15.0
    for x_off in (-0.5 * 2 * R, -0.3 * 2 * R):
        V_plane = V + pr.induced_annulus_mean(T, rho, R, rh, V, x_off)            # the annulus mean (0.16.0)
        assert V_plane > V
        assert pr.advance_speed(V_plane, T, rho, R, rh, x_off) == pytest.approx(V, rel=1e-9)
        V_axis = V + pr.induced_on_axis(T, rho, R, rh, V, x_off)                  # the on-axis model of 0.13.0, still offered
        assert pr.advance_speed(V_axis, T, rho, R, rh, x_off, model="axis") == pytest.approx(V, rel=1e-9)
    # half a diameter upstream the axis sees about 0.29 of the induction at the disk, a diameter upstream about 0.11
    w0 = pr.induced_on_axis(T, rho, R, rh, V, 0.0)
    assert pr.induced_on_axis(T, rho, R, rh, V, -R) / w0 == pytest.approx(1 - 1 / math.sqrt(2), rel=1e-9)
    assert pr.induced_on_axis(T, rho, R, rh, V, -2 * R) / w0 == pytest.approx(1 - 2 / math.sqrt(5), rel=1e-9)


def test_the_friction_correction_is_the_ittc78_difference_of_coefficients():
    e = na.ittc78_extrapolate(c_t_model=0.0052, re_model=4.9e6, one_plus_k=1.1, scale=25.0, speed_ship=7.26, length_ship=75.0,
                              wetted_area_ship=840.0)
    q, S = 0.5 * 998.2 * 1.452 ** 2, 1.344
    F_D = pr.friction_correction(e, 0.0052, q, S)
    assert F_D == pytest.approx(q * S * (1.1 * (e["C_FM"] - e["C_FS"]) - e["delta_C_F"] - e["C_A"]), rel=1e-12) and F_D > 0
    assert pr.friction_correction(None, 0.0052, q, S) == 0.0


def test_the_rpm_loop_finds_the_self_propulsion_point_without_cycling():
    """A plant with thrust deduction, a wake and a lag: the hull's resistance with the propeller working is
    R0 + t0 T (seen one block late), the speed of advance V (1 - w)."""
    ow, rho, D, V, w, t0, R0, F_D = _curve(), 998.2, 0.1, 1.2, 0.25, 0.18, 9.0, 1.5
    V_A = V * (1 - w)
    T_sp = (R0 - F_D) / (1 - t0)                                  # closed form: T = R0 + t0 T - F_D
    sp = pr.SelfPropulsion(D=D, rho=rho, ow=ow, F_D=F_D, tolerance=0.005)
    sp.start(n0=5.0, V_A=V_A)
    seen_T, R_sp = [], R0 + t0 * sp.T
    for _ in range(40):
        st = sp.update(R_sp=R_sp, V_A=V_A)
        seen_T.append(st["T"])
        R_sp = R0 + t0 * st["T"]                                   # the hull feels the new thrust in the next block
        if sp.settled():
            break
    assert sp.settled() and sp.T == pytest.approx(T_sp, rel=0.01)
    d = np.diff(seen_T)
    assert np.sum(np.diff(np.sign(d[np.abs(d) > 1e-6 * T_sp])) != 0) <= 1     # no cycling: at most one turn
    p = pr.powering(sp.T, sp.Q, sp.n, D, rho, V, R0, F_D, ow)
    assert p["t"] == pytest.approx(t0, abs=0.01) and p["w_T"] == pytest.approx(w, abs=1e-6) and p["eta_R"] == pytest.approx(1.0, abs=1e-9)
    assert p["P_D"] == pytest.approx(2 * math.pi * sp.n * sp.Q)


def test_the_b_series_reproduces_its_published_values():
    """The installed coefficients against the values printed in the sources they were checked with."""
    import json

    data = json.loads(pr.BSERIES_FILE.read_text(encoding="utf-8"))
    assert len(data["kt"]) == 39 and len(data["kq"]) == 47
    for r in data["reference_values"]:
        ow = pr.bseries(r["Z"], r["AE_A0"], r["P_D"], J=np.linspace(0.0, 1.4, 1401))
        assert ow.kt(r["J"]) == pytest.approx(r["KT"], abs=1.2e-3), r
        assert ow.kq(r["J"]) == pytest.approx(r["KQ"], abs=1.2e-4), r
    # the exact point of Helma (2020), every printed digit: B4-55, P/D 1.004, J 0.7007 -> KT 0.1823, KQ 0.03124, eta0 0.6509
    ow = pr.bseries(4, 0.55, 1.004, J=np.array([0.0, 0.5, 0.7007, 0.9, 1.2]))
    assert round(ow.kt(0.7007), 4) == 0.1823 and round(ow.kq(0.7007), 5) == 0.03124 and round(ow.eta0(0.7007), 4) == 0.6509
    with pytest.raises(ValueError, match="outside the range"):
        pr.bseries(8, 0.55, 1.0)
    with pytest.raises(ValueError, match="outside the range"):
        pr.bseries(4, 0.55, 1.6)


def test_the_friction_correction_does_not_depend_on_which_c_t_the_extrapolation_used():
    """0.18.0, after the live twin run: the post stage extrapolates the period-mean C_T while the model's C_T in the results
    is the last iteration's; F_D = q S (C_TM - C_TS) then mixed the two (2.59 N instead of 5.12 N). It is now taken from
    its parts, (1+k)(C_FM - C_FS) - dC_F - C_A, the same for either C_T."""
    kw = dict(re_model=6.5e6, one_plus_k=1.238, scale=25.0, speed_ship=7.26, length_ship=100.0, wetted_area_ship=2130.0)
    e_mean = na.ittc78_extrapolate(c_t_model=0.00623, **kw)        # from the period mean
    e_last = na.ittc78_extrapolate(c_t_model=0.00552, **kw)        # from the last iteration
    q, S = 0.5 * 998.2 * 1.452 ** 2, 3.409
    F_mean, F_last = pr.friction_correction(e_mean, 0.00552, q, S), pr.friction_correction(e_last, 0.00552, q, S)
    assert F_mean == pytest.approx(F_last, rel=1e-12)
    assert F_mean == pytest.approx(q * S * (0.00623 - e_mean["C_TS"]), rel=1e-9)            # C_TM and C_TS on one basis
    assert F_mean == pytest.approx(q * S * (0.00552 - e_last["C_TS"]), rel=1e-9)
