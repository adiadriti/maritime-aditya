"""0.17.0: the propeller design data — the B-series optimum against a brute-force search, and the rest of the design
chain (added with it)."""
import math

import numpy as np
import pytest

from hullres import propdesign_opt as po
from hullres import propeller as pr


@pytest.mark.parametrize("Z,AE", [(3, 0.50), (4, 0.55), (5, 0.75), (6, 0.85)])
def test_the_optimum_pitch_at_a_given_diameter_is_the_best_of_a_fine_search(Z, AE):
    T, VA, D, rho = 400e3, 6.5, 4.5, 1025.0
    o = po.optimum_for_diameter(T, VA, D, rho, Z, AE)
    best = (-1.0, None)
    for PD in np.linspace(0.5, 1.4, 1801):
        J = po.j_for_load(Z, AE, PD, T / (rho * VA * VA * D * D))
        if J is None:
            continue
        kt, kq = pr.bseries_kt_kq(Z, AE, PD, J)
        e = J * kt / (2 * math.pi * kq)
        if e > best[0]:
            best = (e, PD)
    assert o["eta_0"] >= best[0] - 1e-9 and o["P_D"] == pytest.approx(best[1], abs=1e-3)
    # the point delivers the thrust it was asked for, at the speed of advance given
    assert o["T"] == pytest.approx(T, rel=1e-8) and o["n"] * o["J"] * D == pytest.approx(VA, rel=1e-12)


def test_the_optimum_diameter_at_a_given_rate_of_revolutions():
    T, VA, n, rho = 400e3, 6.5, 2.0, 1025.0
    o = po.optimum_for_rpm(T, VA, n, rho, 4, 0.55, D_max=8.0)
    assert o["mode"] == "the rate of revolutions given" and o["T"] == pytest.approx(T, rel=1e-8) and o["rpm"] == pytest.approx(120.0)
    # the best of a fine search over the pitch at that rate (each pitch with the diameter that gives the thrust)
    c = T * n * n / (rho * VA ** 4)
    best = (-1.0, None)
    for PD in np.linspace(0.5, 1.4, 901):
        lo, hi = 1e-3, 1.8
        if pr.bseries_kt_kq(4, 0.55, PD, lo)[0] / lo ** 4 < c or pr.bseries_kt_kq(4, 0.55, PD, hi)[0] / hi ** 4 > c:
            continue
        for _ in range(100):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if pr.bseries_kt_kq(4, 0.55, PD, m)[0] / m ** 4 > c else (lo, m)
        J = 0.5 * (lo + hi)
        kt, kq = pr.bseries_kt_kq(4, 0.55, PD, J)
        e = J * kt / (2 * math.pi * kq)
        if e > best[0]:
            best = (e, PD)
    assert o["eta_0"] >= best[0] - 1e-9 and o["P_D"] == pytest.approx(best[1], abs=2e-3)
    # a stern with less room: the diameter is limited and the rate found for it
    small = po.optimum_for_rpm(T, VA, n, rho, 4, 0.55, D_max=0.8 * o["D"])
    assert small["D"] <= 0.8 * o["D"] * (1 + 1e-9) and small["eta_0"] < o["eta_0"]
