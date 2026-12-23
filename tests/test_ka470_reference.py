"""Ka 4-70/19A series, dimension checks and source reproducibility. No solver."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from hullres.blade import ka470_reference as ka


@pytest.mark.parametrize(("j", "expected"), [
    (0., (0.256860, 0.268818, 0.525678, 0.44244, 0.7735181605107957)),
    (.4, (0.219850117888, 0.086970474112, 0.306820592, 0.384415136, 0.5081174936793501)),
])
def test_independent_series_checkpoints(j, expected):
    point = ka.reference_point(j)
    keys = ("KT_rotor", "KT_nozzle", "KT_total", "10KQ", "eta")
    np.testing.assert_allclose([point[k] for k in keys], expected, rtol=1.e-12)
    kt, kq = point["KT_total"], point["10KQ"] / 10
    assert point["KT_rotor"] + point["KT_nozzle"] == pytest.approx(kt)
    if j == 0.:
        assert point["eta"] == pytest.approx((kt / math.pi) ** 1.5 / (2 * kq))
    else:
        assert point["eta"] == pytest.approx(j * kt / (2 * math.pi * kq))


def test_developed_planform_and_projected_skew():
    st = ka.station_data(np.array([.167, .2, .6, .7, 1.]))
    c = st["c_over_D"]
    assert c[2] == pytest.approx(1.969 * .70 / 4)
    assert c[1] / c[2] == pytest.approx(.6715)
    assert c[-1] / c[2] == pytest.approx(.5644 + .5644)
    assert st["t_over_D"][-1] == pytest.approx(.005)
    assert st["r_over_R"][0] == ka.HUB_RATIO
    assert np.all(st["P_over_D"] == 1)
    assert np.all(st["rake_over_D"] == 0)
    assert np.all(st["skew_deg"][3:] == 0)
    phi = math.atan(1 / (math.pi * .2))
    shift = math.radians(st["skew_deg"][1]) * .1 / math.cos(phi)
    assert shift == pytest.approx((.3021 - .3694) * c[2] / 2)
    r = np.linspace(ka.HUB_RATIO, 1., 801)
    area = 8 / math.pi * np.trapezoid(ka.station_data(r)["c_over_D"], r)
    assert area == pytest.approx(.69834, abs=1e-5)


def test_foil_coordinates_relative_to_flat_face():
    # r/R=.2, 80% of the way from maximum thickness to the trailing edge.
    upper, lower = ka.section_offsets(.2, .3498 + .8 * (1 - .3498))
    t_c = .04 / ka.station_data(.2)["c_over_D"]
    assert lower == pytest.approx(.0729 * t_c)
    assert upper == pytest.approx(.4552 * t_c)
    assert upper - lower == pytest.approx(.3823 * t_c)
    upper, lower = ka.section_offsets(.2, .3498 * .05)
    assert upper == pytest.approx(.4802 * t_c)
    assert lower == pytest.approx(.2062 * t_c)
    r = np.linspace(.167, 1., 57)
    x = .5 * (1 - np.cos(np.linspace(0, np.pi, 85)))
    upper, lower = ka.section_offsets(r[:, None], x[None, :])
    assert upper.shape == lower.shape == (57, 85)
    assert np.all(upper[:, 1:-1] > lower[:, 1:-1])
    np.testing.assert_array_equal(upper[:, [0, -1]], lower[:, [0, -1]])
    assert np.all(lower[r >= .6] == 0)
    assert upper[-1, 42] * ka.station_data(1.)["c_over_D"] == pytest.approx(.005)


def test_duct_ordinates_are_relative_to_throat_and_scaled_by_length():
    x = np.array([0., .0125, .05, .40, .50, .60, 1.]) * .5
    inside, outside = ka.nozzle(x)
    assert inside[0] == outside[0]
    assert np.all(outside[1:] > inside[1:])
    np.testing.assert_allclose(inside[3:6] * 240, [121., 121., 121.])
    assert (inside[1] - inside[4]) * 240 == pytest.approx(.1466 * 120)
    assert (outside[2] - inside[4]) * 240 == pytest.approx(.2080 * 120)
    assert (inside[-1] - inside[4]) * 240 == pytest.approx(.0236 * 120)
    assert (outside[-1] - inside[-1]) * 240 == pytest.approx(4.8)


def test_rounded_duct_passes_through_kuiper_stations_with_exact_gap():
    x, r = ka.rounded_nozzle_profile()
    assert (x[0], x.max()) == pytest.approx((0., .5))
    assert r.min() * 240 == pytest.approx(121.)
    tail = x.argmax()
    assert np.all(np.diff(x[:tail + 1]) > 0.)
    assert np.all(np.diff(x[tail:]) < 0.)
    throat = (.2 <= x[:tail]) & (x[:tail] <= .3)
    assert throat.sum() >= 5
    np.testing.assert_allclose(r[:tail][throat], r.min(), atol=1e-12, rtol=0.)

    # The table gives two construction ordinates at x/L=1. The rounded
    # reconstruction preserves all stations before that final pair.
    s = np.array([0., .0125, .025, .05, .075, .1, .15, .2, .25, .3,
                  .4, .5, .6, .7, .8, .9, .95])
    inner, outer = ka.nozzle(.5 * s)
    index = np.abs(x[None, :tail] - .5 * s[:, None]).argmin(axis=1)
    np.testing.assert_allclose(x[index], .5 * s, atol=1e-13, rtol=0.)
    np.testing.assert_allclose(r[index], inner, atol=1e-13, rtol=0.)
    index = tail + np.abs(x[None, tail:] - .5 * s[1:4, None]).argmin(axis=1)
    np.testing.assert_allclose(x[index], .5 * s[1:4], atol=1e-13, rtol=0.)
    np.testing.assert_allclose(r[index], outer[1:4], atol=1e-13, rtol=0.)


def test_rounded_duct_edge_dimensions_and_tangency():
    x, r = ka.rounded_nozzle_profile()
    s, h = 2 * x, 2 * (r - r.min())
    # Check the nose radius on each side independently via the derivative
    # in sqrt(s). A finite three-point circle spans varying curvature.
    for direction in (1, -1):
        ids = np.arange(5) * direction
        fit = np.polynomial.Polynomial.fit(np.sqrt(s[ids]), h[ids], 3)
        assert fit.deriv()(0.) == pytest.approx(-direction * math.sqrt(.0557))

    radius = .0378 / 2
    cx, cy = 1 - radius, h[s.argmax()]
    distance = np.hypot(s - cx, h - cy)
    cap = np.flatnonzero(np.abs(distance - radius) < 1e-12)
    assert len(cap) >= 16
    assert np.all(np.diff(cap) == 1)
    a, b = cap[0], cap[-1]
    assert a < s.argmax() < b
    inner = np.polynomial.Polynomial.fit(s[a-4:a+1], h[a-4:a+1], 2)
    assert inner.deriv()(s[a]) == pytest.approx((s[a] - cx) / (cy - h[a]))
    slope = -math.tan(math.radians(8 + 49 / 60))
    assert slope == pytest.approx((s[b] - cx) / (cy - h[b]))
    line = np.flatnonzero((np.arange(len(x)) >= b) & (s >= .05))
    np.testing.assert_allclose(h[line], .2080 + slope * (s[line] - .05), atol=1e-13)


def test_rounded_duct_panel_spacing_and_closure():
    x, r = ka.rounded_nozzle_profile()
    assert x.shape == r.shape
    assert np.isfinite(x).all() and np.isfinite(r).all()
    edges = np.diff(np.r_[x, x[0]] + 1j * np.r_[r, r[0]])
    assert np.all(np.abs(edges) > 0.)
    ratios = edges / np.roll(edges, 1)
    assert np.all((1 / 1.4 < np.abs(ratios)) & (np.abs(ratios) < 1.4))
    assert np.max(np.abs(np.angle(ratios, deg=True))) < 9.
    assert np.sum(np.angle(ratios)) == pytest.approx(2 * math.pi)


@pytest.mark.parametrize(("fn", "args"), [
    (ka.station_data, (.16,)), (ka.station_data, (1.01,)),
    (ka.section_offsets, (.3, -.01)), (ka.section_offsets, (.3, np.inf)),
    (ka.nozzle, (.5001,)), (ka.nozzle, (np.nan,)),
    (ka.reference_point, (-.1,)), (ka.reference_point, (.41,)), (ka.reference_point, (np.nan,)),
])
def test_unsupported_conditions_are_rejected(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


def test_archive_force_normalization_is_separate_from_the_reference():
    folder = Path(__file__).resolve().parents[1] / "benchmarks" / "marin_ka470_kort19a_rans"
    run = json.loads((folder / "ka470_19a_validation_results.json").read_text(encoding="utf-8"))
    geom = run["geometry"]
    d, n = geom["D_m"], geom["shaft_rps"]
    assert d == ka.DIAMETER_M
    assert geom["shaft_rpm"] == n * 60
    assert geom["tip_gap_mm"] == pytest.approx(1.92)
    assert ka.GAP_OVER_D * d * 1000 == pytest.approx(1.)
    for row in run["operating_points"]:
        assert row["J"] == pytest.approx(row["V_A_ms"] / (n * d))
        for component in ("rotor", "nozzle", "total"):
            kt = row[f"T_{component}_N"] / (998.2 * n**2 * d**4)
            assert row[f"KT_{component}_cfd"] == pytest.approx(kt, abs=.000005)
        kq = row["Q_rotor_Nm"] / (998.2 * n**2 * d**5)
        assert row["10KQ_cfd"] == pytest.approx(10 * kq, abs=.000005)
    # Do not silently substitute a correlated value for an archived EFD field.
    original = run["operating_points"][0]
    assert original["KT_nozzle_efd"] == pytest.approx(.217)
    assert ka.reference_point(0.)["KT_nozzle"] == pytest.approx(.268818)
