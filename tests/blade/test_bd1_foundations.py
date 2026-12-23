"""Verification tests for BD-1: schemas, CFD<->ITTC frames, SO(3) spindle kinematics, hub profiles, and 3D wake scaling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hullres import propeller as pr
from hullres import wake as wk
from hullres.blade import frames, hub, spec, spindle, wake_scaling


def test_cylindrical_wrap_unwrap_machine_precision():
    s_c = np.linspace(-0.42, 0.42, 65)
    y_sec = 0.035 * np.sin(np.pi * (s_c + 0.42) / 0.84) + 0.012
    for hand in ("right", "left"):
        for phi_deg in (12.0, 28.5, 51.0):
            phi = math.radians(phi_deg)
            pts = frames.section_to_3d_cylindrical(
                s_c, y_sec, r=1.35, phi_rad=phi, skew_rad=math.radians(22.0),
                rake_gen_m=0.08, hand=hand, theta_blade_rad=0.7, disk_center=(4.2, -1.1, -3.4),
            )
            r_rec, s_rec, y_rec = frames.cylindrical_3d_to_section(
                pts, phi_rad=phi, skew_rad=math.radians(22.0),
                rake_gen_m=0.08, hand=hand, theta_blade_rad=0.7, disk_center=(4.2, -1.1, -3.4),
            )
            assert np.max(np.abs(r_rec - 1.35)) < 1e-13
            assert np.max(np.abs(s_rec - s_c)) < 1e-13
            assert np.max(np.abs(y_rec - y_sec)) < 1e-13


def test_velocity_projection_roundtrip_and_bilge_swirl_sign():
    th = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    ux = np.full_like(th, 6.2)
    uy = 0.4 * np.cos(2.0 * th)
    uz = np.full_like(th, 0.8)  # Pure upward flow at stern (+z)
    ua, ur, ut = frames.velocity_cfd_to_propeller(ux, uy, uz, th, hand="right")
    # At starboard 3 o'clock (theta = pi/2), right-handed blade moves downward (-z), so upward flow (+z)
    # opposes blade motion -> u_t must be negative!
    idx_90 = int(np.argmin(np.abs(th - 0.5 * math.pi)))
    idx_270 = int(np.argmin(np.abs(th - 1.5 * math.pi)))
    assert ut[idx_90] < -0.79
    assert ut[idx_270] > +0.79
    ux2, uy2, uz2 = frames.velocity_propeller_to_cfd(ua, ur, ut, th, hand="right")
    assert np.allclose(ux2, ux, atol=1e-13)
    assert np.allclose(uy2, uy, atol=1e-13)
    assert np.allclose(uz2, uz, atol=1e-13)


def test_spindle_so3_orthogonality_and_pitch_direction():
    sp = spec.SpindleAxisSpec(x_spindle_m=0.02, tilt_deg=3.5)
    _, axis = spindle.spindle_origin_and_axis(sp, disk_center=(5.0, 0.0, -4.0), blade_theta_rad=0.4)
    R = spindle.rodrigues_matrix(axis, math.radians(18.0))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-14)
    assert abs(np.linalg.det(R) - 1.0) < 1e-14

    # Verify +delta_pitch_deg moves LE upstream (-x) and TE downstream (+x) at 12 o'clock
    sp0 = spec.SpindleAxisSpec(x_spindle_m=0.0, tilt_deg=0.0)
    le = np.array([[0.0, 0.30, 1.50]])   # right-handed LE at +y, 12 o'clock +z
    te = np.array([[0.0, -0.30, 1.50]])  # right-handed TE at -y
    le_r = spindle.rotate_points_spindle(le, +10.0, sp0, hand="right")
    te_r = spindle.rotate_points_spindle(te, +10.0, sp0, hand="right")
    assert le_r[0, 0] < -0.04
    assert te_r[0, 0] > +0.04


def test_hub_profiles_fpp_and_cpp_seams():
    h_fpp = hub.build_monobloc_fpp_hub(D_m=5.0, hub_ratio=0.18)
    assert math.isclose(h_fpp.r_at(0.0), 0.18 * 2.5, rel_tol=1e-3)
    nrm = h_fpp.surface_normal_cfd(np.array([0.0, 0.1]), np.array([0.0, 0.5 * math.pi]))
    assert np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1e-13)

    h_cpp = hub.build_spherical_cpp_hub(D_m=5.0, hub_ratio=0.28)
    assert math.isclose(h_cpp.r_at(0.0), 0.28 * 2.5, rel_tol=1e-3)
    # On sphere around x=0, r(x)^2 + x^2 == R_sphere^2
    xs_test = np.linspace(-0.35, 0.35, 9)
    rs_test = h_cpp.r_at(xs_test)
    assert np.allclose(np.hypot(xs_test, rs_test), 0.28 * 2.5, rtol=2e-3)


def test_3d_wake_mirroring_sasajima_huang_and_harmonics(tmp_path: Path):
    disk = wk.PropellerDisk(x=4.0, y=0.0, z=-1.5, diameter=2.0, hub_diameter=0.36, n_radial=12, n_circ=72)
    yy, zz = np.meshgrid(np.linspace(0.0, 1.4, 35), np.linspace(-2.9, -0.1, 35))
    pts = np.column_stack([np.full(yy.size, 4.0), yy.ravel(), zz.ravel()])
    ux = 8.0 * (1.0 - 0.30 * np.exp(-((yy.ravel() / 0.5) ** 2)))
    uy = 0.4 * (yy.ravel() / 1.0)    # outward in +y on starboard -> must flip to -y on port when mirrored!
    uz = np.full(yy.size, 0.5)       # upward +z everywhere -> symmetric when mirrored
    res = wk.nominal_wake(pts, ux, disk, speed=8.0, half_model=True, u_y=uy, u_z=uz, hand="right")
    wk.write_wake_csv(res, tmp_path)
    ut = np.asarray(res["grid"]["u_t_over_V"])
    # Check port/starboard anti-symmetry of tangential swirl from symmetric hull + upward flow
    assert np.isfinite(ut).all()
    assert abs(float(np.mean(ut))) < 1e-2  # opposing on port vs starboard -> zero circumferential mean swirl!

    w_mod = wake_scaling.WakeField3D.single_screw_parametric(w_mean=0.32, hub_ratio=0.18)
    w_shp = wake_scaling.sasajima_tanaka_scale(w_mod, c_fm=3.2e-3, c_fs=1.6e-3, one_plus_k=1.18, thrust_deduction_t=0.18)
    assert w_shp.volumetric_mean_wa() < w_mod.volumetric_mean_wa()
    w_eff = wake_scaling.huang_groves_effective_wake(w_shp, thrust_loading_cth=0.95, target_w_eff=0.24)
    assert math.isclose(w_eff.volumetric_mean_wa(), 0.24, abs_tol=1e-4)
    harm = w_eff.fourier_harmonics(max_order=8)
    assert harm["wa_amp"].shape == (len(w_eff.r_over_R), 8)


def test_custom_radial_source_expressions_conserve_thrust_and_torque():
    xr = np.linspace(0.20, 0.98, 12)
    dt = np.sin(np.pi * (xr - 0.18) / 0.82) ** 1.3
    dq = xr * dt
    ex = pr.custom_radial_source_expressions(
        x_p=2.0, y_p=0.0, z_p=-1.5, R=1.2, hub_ratio=0.18, thickness=0.12,
        r_over_R=xr, dT_dr_weights=dt, dQ_dr_weights=dq, hand="right",
    )
    # Cell-centered midpoint 3D quadrature over [-0.06, +0.06] x [-1.22, +1.22]^2
    nx, ny, nz = 20, 140, 140
    dx, dy_h, dz_h = 0.12 / nx, 2.44 / ny, 2.44 / nz
    xs = (2.0 - 0.06) + (np.arange(nx) + 0.5) * dx
    ys = -1.22 + (np.arange(ny) + 0.5) * dy_h
    zs = (-1.5 - 1.22) + (np.arange(nz) + 0.5) * dz_h
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    dV = dx * dy_h * dz_h
    vals = {"T_prop": 180_000.0, "Q_prop": 240_000.0}
    fx = pr.evaluate_expression(ex["x"], X, Y, Z, vals)
    fy = pr.evaluate_expression(ex["y"], X, Y, Z, vals)
    fz = pr.evaluate_expression(ex["z"], X, Y, Z, vals)
    T_num = float(fx.sum() * dV)
    # Torque around shaft axis (0, -1.5): r x F along x -> (y - 0)*fz - (z - (-1.5))*fy (or sign per right-hand rule)
    dy = Y - 0.0
    dz = Z - (-1.5)
    Q_num = abs(float((dz * fy - dy * fz).sum() * dV))
    assert math.isclose(T_num, 180_000.0, rel_tol=0.015)
    assert math.isclose(Q_num, 240_000.0, rel_tol=0.015)
