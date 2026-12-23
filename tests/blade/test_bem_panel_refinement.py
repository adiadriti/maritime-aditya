"""Hub-inclusive, fixed-geometry BEM refinement against the bundled open-water data."""
import numpy as np
import pytest

from hullres.blade import bem3d, benchmarks


def _solve(code, advance, nr, nc):
    case = benchmarks.get_benchmark(code)
    solution = bem3d.solve_steady_bem3d(
        case.geometry_builder(15), case.operating_condition(J=advance),
        n_rad=nr, n_chord_half=nc, include_hub=True,
    )
    assert solution.mesh.n_hub_panels > 0
    np.testing.assert_allclose(
        solution.kutta_residual_cp, solution.cp_blade[:, -1] - solution.cp_blade[:, 0],
    )
    assert np.isfinite(solution.inviscid_kutta_residual_cp).all()
    assert np.isfinite(solution.cp_blade).all()
    return solution


def test_p4119_hub_loads_stable_as_radial_mesh_is_refined():
    # The old quarter-thickness offset gave KT=0.237, 0.631 and Cp<-4000 on the finer grids.
    solutions = [_solve("P4119", .833, nr, nc) for nr, nc in [(12, 16), (16, 20), (18, 22)]]
    for sol in solutions:
        mesh = sol.mesh
        blade = slice(0, mesh.n_blade_panels)
        depth = np.linalg.norm(mesh.centers[blade] - mesh.interior_pts[blade], axis=-1)
        assert (depth < 0.5 * mesh.areas[blade] / mesh.diags[blade]).all()
        assert np.min(sol.cp_blade) > -2
        assert np.max(np.abs(sol.kutta_residual_cp)) <= .0015
        assert sol.as_summary_dict()["pressure_kutta_within_tolerance"]
        np.testing.assert_allclose(sol.kutta_residual_cp, sol.inviscid_kutta_residual_cp, atol=1e-12)
        assert sol.KT == pytest.approx(.146, rel=.05)
        assert sol.KQ10 == pytest.approx(.280, rel=.05)
    for coarse, fine in zip(solutions, solutions[1:]):
        report = bem3d.panel_sensitivity(coarse, fine)
        assert report["within_limits"]
        assert report["relative_change_KT"] < .03
        assert report["relative_change_KQ"] < .02


@pytest.mark.parametrize(("advance", "ref_kt", "ref_10kq"), [(.5, .285, .477), (1.1, .034, .106)])
def test_p4119_off_design_requires_chord_refinement(advance, ref_kt, ref_10kq):
    coarse = _solve("P4119", advance, 12, 16)
    fine = _solve("P4119", advance, 18, 32)
    report = bem3d.panel_sensitivity(coarse, fine)
    # Off-design leading-edge suction is mesh sensitive, especially at low thrust.
    assert not report["within_limits"]
    assert report["relative_change_KQ"] > .05
    # A center-to-center secant cut through the nose and produced a negative
    # KT on the coarse high-J mesh and Cp < -34 at low J. Keep the remaining
    # grid sensitivity visible while preventing a return to those failures.
    assert coarse.KT > 0. and coarse.KQ > 0.
    assert abs(fine.KT - coarse.KT) < .03
    assert abs(fine.KQ10 - coarse.KQ10) < .07
    for sol in (coarse, fine):
        assert np.min(sol.cp_blade) > -12.
        assert np.max(np.abs(sol.kutta_residual_cp)) <= .0015
        np.testing.assert_allclose(sol.kutta_residual_cp, sol.inviscid_kutta_residual_cp, atol=1e-12)
    assert fine.KT == pytest.approx(ref_kt, rel=.10)
    assert fine.KQ10 == pytest.approx(ref_10kq, rel=.05)


def test_unfolding_leaves_planar_stencils_unchanged_and_is_invariant_to_speed_units():
    # Two strips, four centers per strip. A 90-degree fold puts the center
    # pair at sqrt(2) apart through the solid, two length units along it.
    nose = np.array([[0., 0., 0.], [0., 0., 1.], [0., 0., 2.]])
    pts = np.array([[[-2., 0., .5], [-1., 0., .5], [1., 0., .5], [2., 0., .5]],
                    [[-2., 0., 1.5], [-1., 0., 1.5], [0., 1., 1.5], [0., 2., 1.5]]])
    phi = np.array([[0., 0., 10., 10.], [0., 0., 10., 10.]])
    vin = np.zeros_like(pts)
    vin[..., 0] = 2.
    step = np.linalg.norm(np.diff(pts, axis=1), axis=2)
    distance, left, right = bem3d._leading_edge_stencil(nose, pts, phi, vin, step)
    assert distance[0] == 2.
    assert not left[0].any() and not right[0].any()
    assert np.sqrt(2.) < distance[1] < 2.
    assert left[1].any() and right[1].any()
    scaled = bem3d._leading_edge_stencil(nose, pts, 25. + 3. * phi, 3. * vin, step)
    for actual, expected in zip(scaled, (distance, left, right)):
        np.testing.assert_allclose(actual, expected, atol=1.e-14)


def test_angle_interpolation_preserves_constant_pitch_and_wake_strip_locations():
    case = benchmarks.get_benchmark("P4119")
    geom = case.geometry_builder(7)
    for st in geom.stations:
        st.pitch_m = geom.D_m
        st.pitch_over_D = 1.
        st.phi_rad = np.arctan2(st.pitch_m, 2. * np.pi * st.r_m)
    mesh = bem3d.build_bem_mesh(geom, n_rad=11, n_chord_half=16)
    edges, strips = bem3d._blade_radii(geom, 11)
    np.testing.assert_array_equal(mesh.r_strips_m, strips)
    for radius in edges:
        data = bem3d._interp_station_to_radius(geom.stations, radius, geom.D_m, np.linspace(0., 1., 17))
        assert np.tan(data["phi_rad"]) * 2. * np.pi * radius == pytest.approx(geom.D_m, abs=1.e-12)


@pytest.mark.parametrize(("code", "advance", "kt", "kq10"), [
    ("P4381", .889, .208, .446), ("VP1304", 1.019, .387, .975), ("VP1304", 1.269, .245, .678),
])
def test_five_blade_reference_refinement(code, advance, kt, kq10):
    coarse = _solve(code, advance, 12, 16)
    fine = _solve(code, advance, 18, 22)
    report = bem3d.panel_sensitivity(coarse, fine)
    assert coarse.KT == pytest.approx(kt, rel=.065)
    assert coarse.KQ10 == pytest.approx(kq10, rel=.065)
    # VP1304 J=1.019 remains about 10% low on this mesh. Bound the discrepancy
    # separately rather than treating small load changes as validation.
    assert fine.KT == pytest.approx(kt, rel=.12)
    assert fine.KQ10 == pytest.approx(kq10, rel=.12)
    assert report["relative_change_KT"] < .08
    assert report["relative_change_KQ"] < .08
