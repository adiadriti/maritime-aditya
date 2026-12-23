"""
Verification test suite for BD-5 & BD-6:
- Certified alloy database (``hullres.blade.materials``)
- DNV-RU-SHIP Pt.4 Ch.5, ABS Pt.4 Ch.3 & Finnish-Swedish Ice Class scantlings, FPP/CPP mount strategies,
  principal-axis cantilever beam, 3D quadratic ``Tet10`` solid FEM, and hydro-elastic unloaded jig pre-deformation
  (``hullres.blade.strength``)
- ISO 484-1 / ISO 484-2 accuracy classes, ISO 1940-1 balance, and 3D CMM point-normal inspection tables
  (``hullres.blade.iso484``)
- Watertight OpenCascade (``OCP``) NURBS solids, 1/Z periodic CFD sector, ``.stl``/``.vtp`` field meshes,
  and ITTC offset tables ``.json``/``.csv``/``.xlsx`` (``hullres.blade.cad``)
"""

from __future__ import annotations

import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from OCP.BRepCheck import BRepCheck_Analyzer

from hullres.blade import cad, hub, iso484, materials, spec, spindle, strength


def _make_realistic_propeller(
    *,
    Z: int = 4,
    D_m: float = 4.0,
    hub_ratio: float = 0.18,
    kind: str = "fpp",
    skew_tip_deg: float = 26.0,
    rake_deg: float = 5.0,
    hand: str = "right",
    n_radial: int = 13,
    n_chord_pts: int = 61,
    pitch_offset_deg: float = 0.0,
) -> spec.BladeGeometry:
    """Synthesize a realistic skewed, cambered NACA-66-like marine propeller ``BladeGeometry``
    using only ``spec``, ``hub``, and ``spindle``.
    """
    R = 0.5 * D_m
    xr_arr = np.linspace(hub_ratio + 0.015, 0.995, n_radial)
    u_c = np.linspace(0.0, 1.0, n_chord_pts)
    xi = 0.5 * (1.0 - np.cos(math.pi * u_c))

    # NACA 66 (mod) thickness form & a=0.8 mean line shape
    t_form = 2.948 * np.sqrt(np.maximum(xi, 0.0)) * (1.0 - 0.88 * xi + 0.22 * (xi ** 2))
    t_form /= max(float(np.max(t_form)), 1e-12)
    cam_form = np.sin(math.pi * (xi ** 0.88))

    stations = []
    for xr in xr_arr:
        r_m = float(xr * R)
        u_span = (xr - hub_ratio) / max(1.0 - hub_ratio, 1e-6)
        # Skewed expanded chord outline (broad mid-blade, smoothly tapered tip)
        c_over_D = (0.21 + 0.16 * math.sin(math.pi * (u_span ** 0.80))) * (4.0 / Z) * math.sqrt(max(1.0 - 0.65 * (u_span ** 4), 0.06))
        chord_m = float(c_over_D * D_m)

        # Pitch distribution unloaded at root and tip
        p_over_D = float(0.84 + 0.18 * math.sin(math.pi * (u_span ** 0.85)))
        pitch_m = p_over_D * D_m
        phi_rad = math.atan2(pitch_m, 2.0 * math.pi * r_m)

        # Skew (balanced forward near 0.35R, swept aft toward tip)
        skew_deg = float(skew_tip_deg * (1.25 * (u_span ** 1.9) - 0.25 * math.sin(math.pi * u_span)))
        skew_rad = math.radians(skew_deg)
        rake_gen_m = float((r_m - hub_ratio * R) * math.tan(math.radians(rake_deg)))

        # Structural thickness tapering smoothly from root to tip
        t_over_D = float(0.044 * ((1.0 - 0.88 * u_span) ** 1.55) + 0.0038)
        t_max_m = t_over_D * D_m
        f_over_c = float(0.022 * math.sin(math.pi * np.clip(u_span, 0.05, 0.95)))
        cam_max_m = f_over_c * chord_m

        y_cam = cam_max_m * cam_form
        te_t = max(0.0005 * D_m, 0.015 * t_max_m)
        y_thk = 0.5 * np.maximum(t_max_m * t_form, te_t * (xi ** 1.5))
        s_mid = (xi - 0.5) * chord_m

        stations.append(
            spec.RadialStation(
                r_over_R=float(xr),
                r_m=r_m,
                chord_m=chord_m,
                pitch_m=pitch_m,
                pitch_over_D=p_over_D,
                phi_rad=phi_rad,
                rake_gen_m=rake_gen_m,
                skew_rad=skew_rad,
                skew_deg=skew_deg,
                t_max_m=t_max_m,
                t_over_c=t_max_m / max(chord_m, 1e-12),
                camber_max_m=cam_max_m,
                f_over_c=f_over_c,
                xi=xi.copy(),
                y_camber=y_cam,
                y_thick=y_thk,
                s_upper=s_mid.copy(),
                y_upper=y_cam + y_thk,
                s_lower=s_mid.copy(),
                y_lower=y_cam - y_thk,
                cl_design=float(0.32 * math.sin(math.pi * np.clip(u_span, 0.05, 0.95))),
                te_thickness_m=te_t,
            )
        )

    if kind == "cpp":
        h_prof = hub.build_spherical_cpp_hub(D_m=D_m, hub_ratio=hub_ratio)
        sp_spec = spec.SpindleAxisSpec(x_spindle_m=0.0, tilt_deg=0.0, palm_diameter_over_D=0.60 * hub_ratio, pitch_offset_deg=0.0)
    else:
        h_prof = hub.build_monobloc_fpp_hub(D_m=D_m, hub_ratio=hub_ratio, root_chord_axial_m=stations[0].chord_m)
        sp_spec = spec.SpindleAxisSpec(x_spindle_m=0.0, tilt_deg=0.0, palm_diameter_over_D=0.0, pitch_offset_deg=0.0)

    r1, r2 = hub.compound_root_fillet_radii(stations[0].t_max_m, stations[0].chord_m)
    geom = spec.BladeGeometry(
        Z=Z,
        D_m=D_m,
        hub_ratio=hub_ratio,
        hand=hand,
        kind=kind,
        stations=stations,
        spindle=sp_spec,
        hub_x_m=h_prof.x_m,
        hub_r_m=h_prof.r_m,
        disk_center_cfd_m=[2.5, 0.0, -3.5],
        root_fillet_r1_m=r1,
        root_fillet_r2_m=r2,
    )
    if abs(pitch_offset_deg) > 1e-12:
        geom.spindle.pitch_offset_deg = float(pitch_offset_deg)
    return geom


def _solve_linear_tet4_cantilever(
    L_m: float, b_m: float, h_m: float, E_Pa: float, nu: float, tip_load_z_N: float, n_x: int, n_y: int, n_z: int
) -> float:
    """Reference 4-node linear Tet4 cantilever solve on the identical brick subdivision to demonstrate Tet4 locking."""
    xs = np.linspace(0.0, L_m, 2 * n_x + 1)
    ys = np.linspace(-0.5 * b_m, 0.5 * b_m, 2 * n_y + 1)
    zs = np.linspace(-0.5 * h_m, 0.5 * h_m, 2 * n_z + 1)
    X, Y, Zg = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes, elem10, ijk = strength.build_structured_tet10_mesh(np.stack([X, Y, Zg], axis=-1))
    # Use only the 4 corner vertices of each tetrahedron
    elem4 = elem10[:, :4]
    used = np.unique(elem4)
    remap = -np.ones(len(nodes), dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes4 = nodes[used]
    ijk4 = ijk[used]
    el4 = remap[elem4]

    C = strength.isotropic_elasticity_matrix(E_Pa, nu)
    n_n = len(nodes4)
    rows_l, cols_l, vals_l = [], [], []
    for e in el4:
        p = nodes4[e]
        J = np.column_stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]]).T  # d x_j / d xi_d
        vol = float(np.linalg.det(J)) / 6.0
        dN_dxi = np.array([[-1.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 1.0]])
        dN_dx = np.linalg.solve(J, dN_dxi)
        B = np.zeros((6, 12))
        B[0, 0::3], B[1, 1::3], B[2, 2::3] = dN_dx[0], dN_dx[1], dN_dx[2]
        B[3, 0::3], B[3, 1::3] = dN_dx[1], dN_dx[0]
        B[4, 1::3], B[4, 2::3] = dN_dx[2], dN_dx[1]
        B[5, 0::3], B[5, 2::3] = dN_dx[2], dN_dx[0]
        Ke = (B.T @ C @ B) * vol
        ed = np.empty(12, dtype=np.int64)
        ed[0::3], ed[1::3], ed[2::3] = 3 * e, 3 * e + 1, 3 * e + 2
        rr, cc = np.meshgrid(ed, ed, indexing="ij")
        rows_l.append(rr.ravel())
        cols_l.append(cc.ravel())
        vals_l.append(Ke.ravel())

    K4 = sp.csc_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(3 * n_n, 3 * n_n))
    root = np.nonzero(ijk4[:, 0] == 0)[0]
    fixed = np.concatenate([3 * root, 3 * root + 1, 3 * root + 2])
    free = np.setdiff1d(np.arange(3 * n_n), fixed)
    f4 = np.zeros(3 * n_n)
    tip = np.nonzero(ijk4[:, 0] == 2 * n_x)[0]
    f4[3 * tip + 2] = tip_load_z_N / len(tip)
    u4 = np.zeros(3 * n_n)
    u4[free] = spla.spsolve(K4[free][:, free], f4[free])
    return float(np.mean(u4.reshape(-1, 3)[tip, 2]))


def test_materials_database_certified_properties():
    nab = materials.get_material("Cu3_NAB")
    assert nab.density_kg_m3 == 7600.0
    assert nab.youngs_modulus_Pa == 120.0e9
    assert nab.poisson_ratio == 0.33
    assert nab.yield_rp02_MPa == 260.0
    assert nab.tensile_rm_MPa == 650.0
    assert nab.seawater_fatigue_1e8_MPa == 115.0

    for key in ("Cu3_NAB", "Cu4_MAB", "Cu1_MnBronze", "Cu2_MnNiBronze", "SS_12Cr4Ni", "SS_CF3M"):
        m = materials.get_material(key)
        assert m.code == key
        assert m.shear_modulus_Pa > 35.0e9
        assert m.min_elongation_pct >= 15.0

    custom = materials.get_material({"code": "Cu3_NAB", "yield_rp02_MPa": 275.0})
    assert custom.yield_rp02_MPa == 275.0
    assert custom.density_kg_m3 == 7600.0


def test_tet10_cantilever_beam_accuracy_and_zero_shear_locking():
    # 1. Tip transverse shear load on thin cantilever (L/h = 25)
    res_tip = strength.solve_cantilever_box_tet10(
        L_m=1.0, b_m=0.10, h_m=0.04, E_Pa=120.0e9, nu=0.33,
        tip_load_z_N=1200.0, distributed_load_z_N_m=0.0,
        n_x=12, n_y=2, n_z=2,
    )
    assert res_tip["rel_err_deflection"] <= 0.020, f"Tip deflection error {res_tip['rel_err_deflection']:.4%}"
    assert res_tip["rel_err_stress"] <= 0.030, f"Root bending stress error {res_tip['rel_err_stress']:.4%}"

    # 2. Combined distributed + tip load
    res_dist = strength.solve_cantilever_box_tet10(
        L_m=1.0, b_m=0.10, h_m=0.04, E_Pa=120.0e9, nu=0.33,
        tip_load_z_N=500.0, distributed_load_z_N_m=1500.0,
        n_x=12, n_y=2, n_z=2,
    )
    assert res_dist["rel_err_deflection"] <= 0.020
    assert res_dist["rel_err_stress"] <= 0.030

    # 3. Prove Tet4 severely shear-locks (> 25% error) on the exact same coarse mesh while Tet10 is < 2%!
    w_tet4 = _solve_linear_tet4_cantilever(1.0, 0.10, 0.04, 120.0e9, 0.33, 1200.0, n_x=12, n_y=2, n_z=2)
    err_tet4 = abs(w_tet4 - res_tip["w_tip_analytical_m"]) / res_tip["w_tip_analytical_m"]
    assert err_tet4 > 0.25
    assert res_tip["rel_err_deflection"] < 0.02


def test_dnv_abs_ice_scantlings_monotonicity_and_mount_strategies():
    # 1. Monotonic scaling with continuous shaft power P_kW for both DNV and ABS
    powers = [4_000.0, 8_000.0, 14_000.0, 22_000.0]
    dnv_r, abs_r, dnv_6, abs_6 = [], [], [], []
    for p_kw in powers:
        sc = strength.class_minimum_thickness(
            P_kW=p_kw, N_rpm=110.0, D_m=6.0, Z=4,
            P_root_over_D=0.85, P_060_over_D=0.95, P_070_over_D=0.95,
            c_root_m=1.35, c_060_m=1.85, rake_m=0.15, skew_deg=25.0,
            material="Cu3_NAB", class_society="DNV+ABS", ice_class="none",
        )
        dnv_r.append(sc.t_dnv_root_m)
        abs_r.append(sc.t_abs_root_m)
        dnv_6.append(sc.t_dnv_060_m)
        abs_6.append(sc.t_abs_060_m)

    assert all(a < b for a, b in zip(dnv_r, dnv_r[1:]))
    assert all(a < b for a, b in zip(abs_r, abs_r[1:]))
    assert all(a < b for a, b in zip(dnv_6, dnv_6[1:]))
    assert all(a < b for a, b in zip(abs_6, abs_6[1:]))

    # 2. Strict Ice Class hierarchy: IA_Super > IA > IB > IC > none
    ice_order = ["none", "IC", "IB", "IA", "IA_Super"]
    t_ice_roots = []
    t_ice_060s = []
    for ic in ice_order:
        sc_ice = strength.class_minimum_thickness(
            P_kW=10_000.0, N_rpm=115.0, D_m=5.6, Z=4,
            c_root_m=1.30, c_060_m=1.75, ice_class=ic,
        )
        t_ice_roots.append(sc_ice.t_gov_root_m)
        t_ice_060s.append(sc_ice.t_gov_060_m)
        if ic != "none":
            assert sc_ice.ice_loads["F_b_ice_N"] > 0.0
            assert sc_ice.ice_loads["F_f_ice_N"] > 0.0

    assert all(a < b for a, b in zip(t_ice_roots, t_ice_roots[1:])), f"Root ice thicknesses: {t_ice_roots}"
    assert all(a < b for a, b in zip(t_ice_060s, t_ice_060s[1:])), f"0.6R ice thicknesses: {t_ice_060s}"

    # 3. Smooth C^2 radial curve & tip minimum check
    sc_ship = strength.class_minimum_thickness(P_kW=10_000.0, N_rpm=110.0, D_m=6.0, Z=4)
    xr_dense = np.linspace(0.20, 1.00, 401)
    t_curve = sc_ship.t_min_class(xr_dense)
    assert np.all(np.diff(t_curve) < 0.0)
    assert t_curve[-1] >= max(0.003 * 6.0, 0.0035) * 1.02 - 1e-12
    # Check C^2 smoothness: 3rd finite difference / dx^2 -> 0 smoothly with zero jumps in 2nd derivative
    dx = xr_dense[1] - xr_dense[0]
    d2t = np.diff(t_curve, n=2) / (dx ** 2)
    assert float(np.max(np.abs(np.diff(d2t)))) < 0.05

    # 4. FPP (0.25R) vs CPP (0.35R) mount strategies
    sc_fpp = strength.class_minimum_thickness(P_kW=8_000.0, N_rpm=120.0, D_m=5.0, Z=4, kind="fpp")
    sc_cpp = strength.class_minimum_thickness(P_kW=8_000.0, N_rpm=120.0, D_m=5.0, Z=4, kind="cpp")
    assert sc_fpp.r_root_gauge == 0.25 and sc_fpp.r_mid_gauge == 0.60
    assert sc_cpp.r_root_gauge == 0.35 and sc_cpp.r_mid_gauge == 0.60
    assert sc_cpp.t_gov_root_m < sc_fpp.t_gov_root_m  # 0.35R has shorter outboard cantilever arm than 0.25R

    g_cpp = _make_realistic_propeller(Z=4, D_m=5.0, hub_ratio=0.28, kind="cpp")
    cpp_mount = strength.get_mount_strategy("cpp").evaluate_mount(g_cpp, M_root_Nm=160_000.0, F_cent_N=280_000.0)
    assert cpp_mount["mount_kind"] == "cpp_bolted_palm"
    assert cpp_mount["SF_palm_bolts"] > 1.5
    assert "palm_fits_without_overhang" in cpp_mount["palm_collision"]


def test_blade_tet10_fem_and_unloaded_jig_fixed_point_recovery():
    geom_run = _make_realistic_propeller(Z=4, D_m=4.0, hub_ratio=0.18, skew_tip_deg=26.0, rake_deg=5.0)

    beam = strength.cantilever_beam_stress(
        geom_run, rpm=135.0, thrust_total_N=220_000.0, torque_total_Nm=145_000.0, material="Cu3_NAB",
    )
    assert beam["peak_sigma_MPa"] > 10.0
    assert beam["sigma_tensile_MPa"][0] > 0.0

    t0 = time.perf_counter()
    fem = strength.solve_blade_tet10_fem(
        geom_run, rpm=135.0, thrust_total_N=220_000.0, torque_total_Nm=145_000.0, material="Cu3_NAB",
        n_rad_el=10, n_chord_el=10, n_thick_el=2,
    )
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 2.5
    assert fem["n_elements"] == 1200
    assert fem["n_nodes"] == 2205
    assert fem["n_dofs"] == 6615
    assert fem["delta_tip_mm"] > 0.5
    assert len(fem["delta_phi_elastic_deg"]) == len(geom_run.stations)
    assert fem["sigma_vm_max_MPa"] > 10.0
    assert fem["SF_fatigue"] > 0.5
    assert fem["crash_astern"]["sigma_te_outer_MPa"] > 1.0
    assert fem["J_dry_kgm2"] > fem["J_water_kgm2"] > 0.0
    assert fem["m_water_kg"] > 0.0
    assert math.isfinite(fem["Q_spindle_centrifugal_Nm"])

    # Compute unloaded workshop jig geometry in 2 fixed-point steps & verify < 0.05 mm and < 2% recovery!
    geom_unl, jig_rep = strength.compute_unloaded_geometry(
        geom_run,
        rpm=135.0,
        thrust_total_N=220_000.0,
        torque_total_Nm=145_000.0,
        material="Cu3_NAB",
        n_fixed_point_steps=2,
        n_rad_el=10,
        n_chord_el=10,
        n_thick_el=2,
    )
    assert geom_unl.is_unloaded_manufacturing is True
    assert jig_rep["max_cylindrical_recovery_error_mm"] < 0.05
    assert jig_rep["max_3d_recovery_error_mm"] < 0.05
    assert jig_rep["relative_recovery_error"] < 0.02


def test_iso484_tolerances_and_cmm_surface_normal_orthogonality(tmp_path: Path):
    geom_large = _make_realistic_propeller(Z=5, D_m=5.4)   # ISO 484-1 (> 2.50 m)
    geom_med = _make_realistic_propeller(Z=4, D_m=1.8)     # ISO 484-2 (0.80 .. 2.50 m)
    geom_model = _make_realistic_propeller(Z=4, D_m=0.25)  # Model-basin scaled (< 0.80 m)

    for g, exp_std in (
        (geom_large, "ISO 484-1"),
        (geom_med, "ISO 484-2"),
        (geom_model, "ISO 484-2 (model-scaled)"),
    ):
        reps = [iso484.evaluate_iso484_tolerances(g, cls, rpm=120.0) for cls in ("S", "I", "II", "III")]
        assert reps[0].standard == exp_std
        assert [r.Ra_um for r in reps] == [3.0, 6.0, 12.0, 24.0]
        assert [r.balance_grade_G for r in reps] == [2.5, 6.3, 16.0, 40.0]

        for attr in (
            "local_pitch_tol_07_mm",
            "section_mean_pitch_tol_07_mm",
            "blade_mean_pitch_tol_07_mm",
            "propeller_mean_pitch_tol_07_mm",
            "delta_t_plus_07_mm",
            "delta_t_minus_07_mm",
            "chord_tol_07_mm",
            "extreme_radius_tol_mm",
            "angular_spacing_tol_deg",
            "axial_rake_tol_mm",
            "Ra_um",
            "U_per_g_mm",
        ):
            vals = [getattr(r, attr) for r in reps]
            assert all(a < b for a, b in zip(vals, vals[1:])), f"{attr} not monotonic for {exp_std}: {vals}"

    csv_file = tmp_path / "cmm_points.csv"
    rows = iso484.generate_cmm_inspection_table(geom_large, iso_class="S", csv_path=csv_file)
    assert csv_file.is_file() and csv_file.stat().st_size > 500
    assert len(rows) > 100

    # Verify unit-length normals AND exact orthogonality (< 1e-6) to both chordwise and spanwise surface tangents!
    patch = iso484.BladeSurfacePatch(geom_large, blade_index=0)
    for row in rows:
        n = np.array([row["nx"], row["ny"], row["nz"]], dtype=float)
        t_xi = np.array([row["tx_xi"], row["ty_xi"], row["tz_xi"]], dtype=float)
        t_r = np.array([row["tx_r"], row["ty_r"], row["tz_r"]], dtype=float)
        assert abs(float(np.linalg.norm(n)) - 1.0) < 1.0e-12
        assert abs(float(np.dot(n, t_xi))) < 1.0e-10
        assert abs(float(np.dot(n, t_r))) < 1.0e-10

    # Also verify central finite-difference tangents directly on the continuous surface patch (< 1e-6)!
    eps_fd = 1.0e-6
    for side in ("suction_back", "pressure_face"):
        for rq in (0.35, 0.65, 0.90):
            for xq in (0.15, 0.50, 0.85):
                ev0 = patch.evaluate(side, rq, xq)
                n0 = ev0["normals"][0]
                p_xp = patch.evaluate(side, rq, xq + eps_fd)["pts_m"][0]
                p_xm = patch.evaluate(side, rq, xq - eps_fd)["pts_m"][0]
                fd_xi = (p_xp - p_xm) / max(float(np.linalg.norm(p_xp - p_xm)), 1e-15)

                p_rp = patch.evaluate(side, rq + eps_fd, xq)["pts_m"][0]
                p_rm = patch.evaluate(side, rq - eps_fd, xq)["pts_m"][0]
                fd_r = (p_rp - p_rm) / max(float(np.linalg.norm(p_rp - p_rm)), 1e-15)

                assert abs(float(np.dot(n0, fd_xi))) < 1.0e-6
                assert abs(float(np.dot(n0, fd_r))) < 1.0e-6


@pytest.mark.parametrize(
    "case_name,Z,kind,hub_ratio,pitch_offset_deg",
    [
        ("fpp_z4_skewed", 4, "fpp", 0.18, 0.0),
        ("fpp_z5_skewed", 5, "fpp", 0.19, 0.0),
        ("cpp_z4_repitched_plus15", 4, "cpp", 0.28, +15.0),
    ],
)
def test_export_propeller_cad_step_brepcheck_stl_vtp_xlsx(
    tmp_path: Path,
    case_name: str,
    Z: int,
    kind: str,
    hub_ratio: float,
    pitch_offset_deg: float,
):
    geom_run = _make_realistic_propeller(
        Z=Z, D_m=4.4, hub_ratio=hub_ratio, kind=kind, skew_tip_deg=26.0, pitch_offset_deg=pitch_offset_deg,
    )
    geom_unl = spindle.rotate_blade_geometry(geom_run, -0.35)
    geom_unl.is_unloaded_manufacturing = True

    fem_res = strength.solve_blade_tet10_fem(geom_run, rpm=120.0, n_rad_el=6, n_chord_el=6, n_thick_el=2)
    out_dir = tmp_path / case_name
    cad_info = cad.export_propeller_cad(geom_run, geom_unl, out_dir, fem_result=fem_res)

    assert cad_info["brep_valid_running"] is True
    assert cad_info["brep_valid_unloaded"] is True
    assert cad_info["brep_valid_periodic_sector"] is True

    # Reload every exported STEP file from disk via OpenCascade STEPControl_Reader & verify BRepCheck_Analyzer!
    for step_key in ("running_step", "manufacturing_unloaded_step", "periodic_sector_step"):
        step_path = Path(cad_info[step_key])
        assert step_path.is_file() and step_path.stat().st_size > 5_000
        shape_read, is_valid = cad.read_and_validate_step(step_path)
        assert is_valid is True, f"STEP BRepCheck_Analyzer failed for {case_name} -> {step_key}"
        assert BRepCheck_Analyzer(shape_read).IsValid() is True

    # Verify STL, VTP scalar fields, and watertight mesh
    stl_mesh = pv.read(cad_info["mesh_stl"])
    vtp_mesh = pv.read(cad_info["fields_vtp"])
    assert stl_mesh.n_cells > 200
    assert vtp_mesh.n_open_edges == 0, f"Expected watertight PolyData, got {vtp_mesh.n_open_edges} open edges"
    for field_name in ("r_over_R", "thickness_mm", "Cp", "von_Mises_MPa", "elastic_disp_mm"):
        assert field_name in vtp_mesh.point_data
        arr = np.asarray(vtp_mesh.point_data[field_name])
        assert np.all(np.isfinite(arr))

    # Verify ITTC JSON, CSV, and OpenXML XLSX offset tables
    p_json = Path(cad_info["offsets_json"])
    p_csv = Path(cad_info["offsets_csv"])
    p_xlsx = Path(cad_info["offsets_xlsx"])
    assert p_json.is_file() and p_csv.is_file() and p_xlsx.is_file()
    data = json.loads(p_json.read_text(encoding="utf-8"))
    assert data["summary"]["Z"] == Z
    assert len(data["radial_distribution"]) == len(geom_run.stations)
    with zipfile.ZipFile(p_xlsx, "r") as zf:
        names = set(zf.namelist())
        assert "xl/workbook.xml" in names
        assert "xl/worksheets/sheet1.xml" in names
        assert "xl/worksheets/sheet2.xml" in names
        assert "xl/worksheets/sheet3.xml" in names
