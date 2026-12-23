"""
test_bd11_rans_bem_coupling.py — First-principles verification of Two-Way Iterative RANS–BEM 3D Body-Force Coupling
(Simonsen & Stern 2005; Starke & Bosschers MARIN RANS-BEM; Villa et al. 2019):
1. Cylindrical volume integral conservation of ``build_3d_bem_body_force_field`` (exact thrust T_BEM & torque Q_BEM
   conservation + non-zero m=1,2 azimuthal Fourier harmonics in a skewed ship wake).
2. Ansys Fluent Named Expression generation, syntax & numerical evaluation on 3D Cartesian points inside/outside
   the actuator disk for both single-screw and contra-rotating twin-screw arrangements, plus mock PyFluent injection.
3. Full ``run_two_way_rans_bem_coupling`` self-propulsion & effective-wake loop convergence in <= 4 iterations,
   verifying w_T < w_nominal_mean, physical thrust deduction t, true non-unit eta_R, and tight thrust balance.
4. Custom ``rans_driver`` callback verifying exact 3D BEM self-induction cancellation via
   ``extract_effective_wake_from_coupled`` (recovering w_true to < 1e-3).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pytest

from hullres.blade import benchmarks, rans_bem_coupling, spec, wake_scaling


def _build_ship_scale_propeller(D_target_m: float = 5.4, y_offset_m: float = 0.0, z_offset_m: float = -4.2) -> spec.BladeGeometry:
    """Scale DTMB P4382 skewed 5-blade marine propeller cleanly to ship scale."""
    base = benchmarks.build_dtmb_p4382(15)
    scale = float(D_target_m) / base.D_m
    geom = spec.BladeGeometry.from_dict(base.as_dict())
    geom.D_m *= scale
    geom.hub_x_m = geom.hub_x_m * scale
    geom.hub_r_m = geom.hub_r_m * scale
    geom.disk_center_cfd_m = [18.5, float(y_offset_m), float(z_offset_m)]
    for st in geom.stations:
        st.r_m *= scale
        st.chord_m *= scale
        st.pitch_m *= scale
        st.rake_gen_m *= scale
        st.t_max_m *= scale
        st.camber_max_m *= scale
        st.y_camber = st.y_camber * scale
        st.y_thick = st.y_thick * scale
        st.s_upper = st.s_upper * scale
        st.y_upper = st.y_upper * scale
        st.s_lower = st.s_lower * scale
        st.y_lower = st.y_lower * scale
    return geom


def test_bd11_1_body_force_volume_integral_conservation_and_wake_harmonics():
    geom = _build_ship_scale_propeller(D_target_m=5.4, y_offset_m=0.0, z_offset_m=-4.2)
    cond = spec.OperatingCondition(
        name="ship_behind",
        ship_speed_ms=9.2,
        thrust_req_N=680_000.0,
        shaft_rpm=106.0,
        wake_fraction_eff=0.28,
        thrust_deduction=0.18,
        shaft_immersion_m=4.2,
    )
    wake = wake_scaling.WakeField3D.single_screw_parametric(
        w_mean=0.28, hub_ratio=geom.hub_ratio, n_radial=16, n_circ=72, hand="right", upward_swirl_ratio=0.07,
    )

    bf = rans_bem_coupling.build_3d_bem_body_force_field(
        geom, cond, wake, disk_thickness_over_D=0.08, n_radial=16, n_circ=36, n_axial=7,
    )

    r = bf["r_m"]
    dr = bf["dr_m"]
    dtheta = bf["dtheta_rad"]
    ddx = bf["ddx_m"]
    fx = bf["fx_N_m3"]
    ft = bf["ft_N_m3"]
    Fx = bf["Fx_N_m3"]
    Fy = bf["Fy_N_m3"]
    Fz = bf["Fz_N_m3"]

    assert fx.shape == (16, 36, 7)
    assert Fx.shape == (16, 36, 7)
    assert bf["T_BEM_N"] > 100_000.0
    assert bf["Q_BEM_Nm"] > 100_000.0

    # Exact cylindrical volume integral sum(fx * r * dr * dtheta * dx) and torque sum(r * ft * r * dr * dtheta * dx)
    dV = (r * dr)[:, None, None] * dtheta * ddx
    T_int = float(np.sum(fx * dV))
    Q_int = float(np.sum((r[:, None, None] * ft) * dV))
    T_cart_int = float(np.sum(Fx * dV))

    assert abs(T_int - bf["T_BEM_N"]) / bf["T_BEM_N"] < 1e-6
    assert abs(Q_int - bf["Q_BEM_Nm"]) / bf["Q_BEM_Nm"] < 1e-6
    assert abs(T_cart_int - bf["T_BEM_N"]) / bf["T_BEM_N"] < 1e-6

    # Cartesian swirl moment Mx = (y - y_p)*Fz - (z - z_p)*Fy on fluid: for RH screw (eps=+1), -Mx == Q_BEM
    TH = bf["theta_rad"][None, :, None]
    R3 = r[:, None, None]
    dy = R3 * np.sin(TH)
    dz = R3 * np.cos(TH)
    Q_from_cartesian = float(np.sum((dz * Fy - dy * Fz) * dV))
    assert abs(Q_from_cartesian - bf["Q_BEM_Nm"]) / bf["Q_BEM_Nm"] < 1e-6

    # Non-axisymmetric m = 1 and m = 2 circumferential harmonics must be non-zero in the skewed stern wake
    harm = bf["harmonics"]
    assert harm["orders"] == [0, 1, 2, 3, 4]
    fx_a0_peak = float(np.max(np.abs(harm["fx_a0"])))
    m1_fx_amp = float(np.max(harm["fx_amp"][:, 0]))
    m2_fx_amp = float(np.max(harm["fx_amp"][:, 1]))
    m1_ft_amp = float(np.max(harm["ft_amp"][:, 0]))
    m2_ft_amp = float(np.max(harm["ft_amp"][:, 1]))
    assert m1_fx_amp > 0.02 * fx_a0_peak
    assert m2_fx_amp > 0.01 * fx_a0_peak
    assert m1_ft_amp > 0.0
    assert m2_ft_amp > 0.0


def test_bd11_2_fluent_3d_body_force_expressions_single_and_twin_contra_rotating():
    # Single-screw test
    geom_single = _build_ship_scale_propeller(D_target_m=5.0, y_offset_m=0.0, z_offset_m=-4.0)
    cond = spec.OperatingCondition(ship_speed_ms=9.0, thrust_req_N=550_000.0, shaft_rpm=112.0, wake_fraction_eff=0.26)
    wake_s = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.26, hub_ratio=geom_single.hub_ratio, hand="right")
    bf_s = rans_bem_coupling.build_3d_bem_body_force_field(geom_single, cond, wake_s)

    expr_single = rans_bem_coupling.build_fluent_3d_body_force_expressions(bf_s, geom_single, prefix="bem")
    assert set(expr_single.keys()) == {"bem_Fx", "bem_Fy", "bem_Fz"}
    for k, ex in expr_single.items():
        assert "Position.x" in ex and "Position.y" in ex and "Position.z" in ex
        if k == "bem_Fx":
            assert "cos(" in ex and "sin(" in ex

    xp, yp, zp = geom_single.disk_center_cfd_m
    R = geom_single.R_m
    L_d = bf_s["L_disk_m"]

    # Inside annulus at 12 o'clock (r = 0.7R, theta = 0 -> y = yp, z = zp + 0.7R): RH screw pushes fluid +x aft and +y stbd!
    fx_12 = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_single["bem_Fx"], xp, yp, zp + 0.7 * R))
    fy_12 = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_single["bem_Fy"], xp, yp, zp + 0.7 * R))
    fx_6 = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_single["bem_Fx"], xp, yp, zp - 0.7 * R))
    assert fx_12 > 1_000.0
    assert fy_12 > 500.0
    # Non-axisymmetric wake: 12 o'clock wake peak gives different axial loading from 6 o'clock!
    assert abs(fx_12 - fx_6) / fx_12 > 0.02

    # Outside disk: upstream of axial thickness, inside hub, and outside tip must all evaluate identically to 0.0
    pts_out_x = np.array([xp - 0.65 * L_d, xp, xp])
    pts_out_y = np.array([yp, yp, yp + 1.15 * R])
    pts_out_z = np.array([zp + 0.7 * R, zp + 0.5 * geom_single.r_hub_m, zp])
    for comp in ("bem_Fx", "bem_Fy", "bem_Fz"):
        vals_out = rans_bem_coupling.evaluate_fluent_body_force_expression(expr_single[comp], pts_out_x, pts_out_y, pts_out_z)
        assert np.allclose(vals_out, 0.0, atol=1e-12)

    # Verify numerical cylindrical volume integral of Fluent expression matches T_BEM within 0.5%
    RG, TG, XG = np.meshgrid(bf_s["r_m"], bf_s["theta_rad"], xp + bf_s["dx_m"], indexing="ij")
    YG = yp + RG * np.sin(TG)
    ZG = zp + RG * np.cos(TG)
    Fx_eval = rans_bem_coupling.evaluate_fluent_body_force_expression(expr_single["bem_Fx"], XG, YG, ZG)
    dV_s = (bf_s["r_m"] * bf_s["dr_m"])[:, None, None] * bf_s["dtheta_rad"] * bf_s["ddx_m"]
    T_expr_int = float(np.sum(Fx_eval * dV_s))
    assert abs(T_expr_int - bf_s["T_BEM_N"]) / bf_s["T_BEM_N"] < 0.005

    # Contra-rotating Twin-Screw test (Starboard RH at +2.6 m, Port LH mirrored at -2.6 m)
    geom_twin = _build_ship_scale_propeller(D_target_m=3.6, y_offset_m=2.60, z_offset_m=-3.10)
    cond_tw = spec.OperatingCondition(ship_speed_ms=10.0, thrust_req_N=260_000.0, shaft_rpm=150.0, wake_fraction_eff=0.14)
    wake_tw = wake_scaling.WakeField3D.twin_screw_parametric(w_mean=0.14, hub_ratio=geom_twin.hub_ratio, hand="right")
    bf_tw = rans_bem_coupling.build_3d_bem_body_force_field(geom_twin, cond_tw, wake_tw)

    expr_twin = rans_bem_coupling.build_fluent_3d_body_force_expressions(bf_tw, geom_twin, prefix="bem", twin_mirror=True)
    assert {"bem_Fx", "bem_Fy", "bem_Fz", "bem_stbd_Fx", "bem_port_Fx"}.issubset(expr_twin.keys())

    xt, yt, zt = geom_twin.disk_center_cfd_m
    Rt = geom_twin.R_m
    # Check exact centerplane mirror symmetry between Starboard (xt, +yt + dy, zt + dz) and Port (xt, -yt - dy, zt + dz)
    dy_s, dz_s = 0.35 * Rt, 0.58 * Rt
    fx_stbd = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_twin["bem_Fx"], xt, yt + dy_s, zt + dz_s))
    fy_stbd = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_twin["bem_Fy"], xt, yt + dy_s, zt + dz_s))
    fz_stbd = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_twin["bem_Fz"], xt, yt + dy_s, zt + dz_s))

    fx_port = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_twin["bem_Fx"], xt, -yt - dy_s, zt + dz_s))
    fy_port = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_twin["bem_Fy"], xt, -yt - dy_s, zt + dz_s))
    fz_port = float(rans_bem_coupling.evaluate_fluent_body_force_expression(expr_twin["bem_Fz"], xt, -yt - dy_s, zt + dz_s))

    assert fx_stbd > 1_000.0
    assert math.isclose(fx_port, fx_stbd, rel_tol=1e-9)   # Symmetric axial thrust
    assert math.isclose(fy_port, -fy_stbd, rel_tol=1e-9)  # Contra-rotating anti-symmetric transverse swirl
    assert math.isclose(fz_port, fz_stbd, rel_tol=1e-9)   # Symmetric vertical force

    # Verify defensive PyFluent 2026 R1 settings injection on a structured mock solver
    class _MockTerms(dict):
        def get_object_names(self) -> List[str]:
            return ["x-momentum", "y-momentum", "z-momentum"]

    class _MockSources:
        def __init__(self):
            self.enable = False
            self.terms = _MockTerms()

    class _MockZone:
        def __init__(self):
            self.phase = {"mixture": type("Mix", (), {"sources": _MockSources()})()}

    class _MockFluidZones(dict):
        def get_object_names(self) -> List[str]:
            return list(self.keys())

    class _MockNamedExpr(dict):
        def get_object_names(self) -> List[str]:
            return list(self.keys())

    mock_ne = _MockNamedExpr()
    mock_fz = _MockFluidZones({"fluid-water": _MockZone()})
    mock_solver = type(
        "MockSolver",
        (),
        {
            "settings": type(
                "Settings",
                (),
                {
                    "setup": type(
                        "Setup",
                        (),
                        {
                            "named_expressions": mock_ne,
                            "cell_zone_conditions": type("CZ", (), {"fluid": mock_fz})(),
                        },
                    )(),
                },
            )(),
        },
    )()

    inj = rans_bem_coupling.inject_3d_bem_body_forces_fluent(mock_solver, geom_twin, bf_tw, twin_mirror=True, prefix="bem")
    assert inj["enabled"] is True
    assert "bem_Fx" in mock_ne and "bem_port_Fx" in mock_ne
    assert mock_fz["fluid-water"].phase["mixture"].sources.enable is True
    assert mock_fz["fluid-water"].phase["mixture"].sources.terms["x-momentum"][0]["value"] == "bem_Fx"


def test_bd11_3_two_way_rans_bem_coupling_self_propulsion_convergence():
    geom = _build_ship_scale_propeller(D_target_m=5.4, y_offset_m=0.0, z_offset_m=-4.2)
    cond = spec.OperatingCondition(
        name="self_propulsion",
        ship_speed_ms=9.2,
        thrust_req_N=640_000.0,
        shaft_rpm=105.0,
        wake_fraction_eff=0.29,
        thrust_deduction=0.18,
        shaft_immersion_m=4.2,
    )
    nom_wake = wake_scaling.WakeField3D.single_screw_parametric(
        w_mean=0.29, hub_ratio=geom.hub_ratio, n_radial=14, n_circ=36, hand="right", upward_swirl_ratio=0.065,
    )

    res = rans_bem_coupling.run_two_way_rans_bem_coupling(
        geom,
        cond,
        nom_wake,
        bare_hull_resistance_N=525_000.0,
        tow_force_FD_N=0.0,
        n_propellers=1,
        max_iters=4,
        relax=0.65,
        tol_rel=0.004,
    )

    assert res["converged"] is True
    assert 1 <= res["iterations"] <= 4
    assert res["w_T"] < res["w_nominal_mean"]
    assert res["w_eff_volumetric_mean"] < res["w_nominal_mean"]
    assert 0.05 < res["t"] < 0.35
    assert 0.95 <= res["eta_R"] <= 1.06
    assert abs(res["eta_R"] - 1.0) > 1e-4
    assert abs(res["n_propellers"] * res["T_BEM_N"] - res["R_T_sp_N"]) / res["R_T_sp_N"] < 0.005
    assert 0.45 < res["eta_D"] < 0.90
    assert isinstance(res["effective_wake"], wake_scaling.WakeField3D)
    assert len(res["history"]) == res["iterations"]


def test_bd11_4_custom_rans_driver_exact_self_induction_cancellation():
    geom = _build_ship_scale_propeller(D_target_m=5.0, y_offset_m=0.0, z_offset_m=-4.0)
    V_S = 9.0
    cond = spec.OperatingCondition(
        name="driver_verification",
        ship_speed_ms=V_S,
        thrust_req_N=500_000.0,
        shaft_rpm=108.0,
        wake_fraction_eff=0.22,
        thrust_deduction=0.16,
    )
    nom_wake = wake_scaling.WakeField3D.single_screw_parametric(
        w_mean=0.30, hub_ratio=geom.hub_ratio, n_radial=12, n_circ=36, hand="right", upward_swirl_ratio=0.06,
    )
    w_true = wake_scaling.WakeField3D.single_screw_parametric(
        w_mean=0.21, hub_ratio=geom.hub_ratio, n_radial=12, n_circ=36, hand="right", upward_swirl_ratio=0.04,
    )

    calls: List[int] = []

    def _exact_synthetic_rans_driver(k: int, bf_k: Dict[str, Any], rpm_k: float) -> Dict[str, Any]:
        calls.append(k)
        # Coupled RANS velocity = true effective inflow V_S*(1 - w_true) + exact 3D BEM self-induction u_ind_bem
        u_tot_a = V_S * (1.0 - w_true.w_a) + bf_k["u_ind_a"]
        u_tot_t = V_S * w_true.w_t + bf_k["u_ind_t"]
        u_tot_r = V_S * w_true.w_r + bf_k["u_ind_r"]
        return {
            "R_T_sp_N": 500_000.0,
            "u_tot_a": u_tot_a,
            "u_tot_t": u_tot_t,
            "u_tot_r": u_tot_r,
            "r_over_R": w_true.r_over_R,
            "theta_rad": w_true.theta_rad,
        }

    res = rans_bem_coupling.run_two_way_rans_bem_coupling(
        geom,
        cond,
        nom_wake,
        bare_hull_resistance_N=420_000.0,
        n_propellers=1,
        max_iters=4,
        relax=0.65,
        tol_rel=0.004,
        rans_driver=_exact_synthetic_rans_driver,
    )

    assert len(calls) >= 2
    assert res["converged"] is True
    w_rec = res["effective_wake"]
    assert float(np.max(np.abs(w_rec.w_a - w_true.w_a))) < 1e-3
    assert float(np.max(np.abs(w_rec.w_t - w_true.w_t))) < 1e-3
    assert float(np.max(np.abs(w_rec.w_r - w_true.w_r))) < 1e-3
    assert abs(w_rec.volumetric_mean_wa() - w_true.volumetric_mean_wa()) < 1e-4
