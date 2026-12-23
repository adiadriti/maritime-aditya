"""Source checks against Koyama (1993), 20th ITTC, Appendix A, pp. 65–74."""
import numpy as np
import pytest

from hullres.blade import benchmarks, bem3d, frames, p4119_reference as ref


def test_measured_open_water_is_separate_from_design_loads_and_derived_efficiency():
    case = benchmarks.get_benchmark("P4119")
    np.testing.assert_array_equal(case.J_exp, [.5, .7, .833, .9, 1.1])
    np.testing.assert_array_equal(case.KT_exp, [.285, .200, .146, .120, .034])
    np.testing.assert_array_equal(case.KQ10_exp, [.477, .360, .280, .239, .106])
    np.testing.assert_array_equal(case.eta0_published, [.489, .632, .692, .725, .575])
    assert case.design_KT_exp == .146 and case.design_10KQ_exp == .280
    assert ref.DESIGN_LOADS.tolist() == [.833, .154, .290, .706]
    derived = ref.efficiency_from_coefficients(case.J_exp, case.KT_exp, case.KQ10_exp)
    assert derived[2] == pytest.approx(case.design_eta0_exp)
    assert derived[4] == pytest.approx(.561546686)
    assert case.operating_condition().V_A_mean == pytest.approx(.833 * 10 * .3048)
    assert case.operating_condition().shaft_rpm == 600
    assert case.reference_url.endswith("#page=69")


def test_full_radial_table_and_rounded_tip():
    table = ref.station_data([.2, .25, .30, .7, .925, .975, .99, .995, 1.])
    np.testing.assert_allclose(table["c_over_D"], [.32, .342, .3635, .4622, .32621, .20449, .13276, .09479, 0])
    np.testing.assert_allclose(table["P_over_D"],
                               [1.105, 1.1037, 1.1022, 1.0839, 1.07779, 1.07609, 1.07546, 1.07523, 1.075])
    assert table["f_over_c"][-1] == pytest.approx(.01175)
    assert not np.any(table["skew_deg"]) and not np.any(table["rake_over_D"])
    r = np.linspace(.2, 1., 2001)
    chord = ref.station_data(r)["c_over_D"]
    assert (chord[:-1] > 0.).all() and chord[-1] == 0.
    assert 2 * ref.Z / np.pi * np.trapezoid(chord, r) == pytest.approx(.607, abs=.001)


def test_ordinates_match_published_inch_offsets_at_common_chord_fractions():
    # Tables 1.1.1(b,c), including the finite TE and the limiting tip.
    r = np.array([.2, .7, .9, .995, 1.])
    xi = np.array([.01, .50, .95, 1.])
    upper, lower = ref.section_offsets(r[:, None], xi[None, :])
    chord_inches = ref.station_data(r)["c_over_D"][:, None] * 12.
    np.testing.assert_allclose(upper * chord_inches, [
        [.0780, .4464, .0996, .0263],
        [.0365, .2602, .0534, .0100],
        [.0194, .1502, .0300, .0048],
        [.0044, .0320, .0065, .0012],
        [0., 0., 0., 0.],
    ], atol=.0001, rtol=0)
    np.testing.assert_allclose(lower * chord_inches, [
        [-.0697, -.3367, -.0808, -.0263],
        [-.0197, -.0380, -.0153, -.0100],
        [-.0075, .0073, -.0030, -.0048],
        [-.0023, -.0038, -.0017, -.0012],
        [0., 0., 0., 0.],
    ], atol=.0001, rtol=0)
    assert np.all(upper > lower)
    assert ref.section_offsets(.7, 0.) == (0., 0.)


@pytest.mark.parametrize("r,x", [(.199, .3), (1.01, .3), (.5, -.1), (.5, np.nan), (np.inf, 1.)])
def test_invalid_geometry_does_not_extrapolate(r, x):
    with pytest.raises(ValueError):
        ref.section_offsets(r, x)


def test_hub_reproduces_cylindrical_barrel_and_half_ellipsoids():
    g = benchmarks.build_dtmb_p4119()
    np.testing.assert_allclose(g.hub_x_m[[0, -1]], np.array([-.692, .692]) * g.R_m)
    np.testing.assert_allclose(g.hub_r_m, g.hub_r_m[::-1])
    assert np.all(np.diff(g.hub_x_m) > 0.)
    np.testing.assert_allclose(ref.hub_radius_over_R([0., .292, .492, .692]), [.2, .2, np.sqrt(.03), 0.])
    assert g.hub_shape == "cylindrical"
    assert g.stations[0].r_over_R == pytest.approx(.2)
    assert g.stations[-1].r_over_R == pytest.approx(.995)
    for st in g.stations:
        np.testing.assert_array_equal(st.s_upper, st.s_lower)
        assert st.te_thickness_m == pytest.approx(.0666 * st.t_max_m)


def test_chord_normal_bem_panels_keep_common_xi_and_sharp_kutta_edge():
    g = benchmarks.build_dtmb_p4119()
    mesh = bem3d.build_bem_mesh(g, n_rad=10, n_chord_half=16, include_hub=True)
    nodes = mesh.blade_grid_nodes[5]
    radius = mesh.r_edges_m[5]
    pitch = np.interp(radius, [s.r_m for s in g.stations], [s.pitch_m for s in g.stations])
    phi = np.arctan2(pitch, 2.0 * np.pi * radius)
    _, s, y = frames.cylindrical_3d_to_section(nodes, phi_rad=phi)
    np.testing.assert_allclose(s, s[::-1], atol=1e-12)
    np.testing.assert_allclose(nodes[0], nodes[-1], atol=1e-12)
    assert np.all(y[17:-1] > y[15:0:-1])
    assert nodes[0, 0] > nodes[16, 0]  # LE to TE increases downstream x
    assert nodes[8, 0] > nodes[-9, 0]  # pressure face is aft of suction face
