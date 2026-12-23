"""Ka 4-70 in 19A, uniform P/D = 1.0, for independent open-water comparisons.

Oosterveld, Wake adapted ducted propellers (1970), pp. 30–35, figs. 19–20,
tables 3A, 3B and 4. The last two columns of the coefficient table are
KQ then KT_nozzle. A multiplies total thrust. Powers are (P/D)^x J^y.
https://repository.tudelft.nl/file/File_cbc42650-631d-40f7-aa29-89a0674e4059?preview=1#page=33

The 1970 scan omits A[2,2] in the Ka 4-70 column. The later published
series includes +0.285076, also reproduced in Barrera (2019), table 2
after Oosterveld and van Oortmerssen (1972), and Carlton, Marine Propellers
and Propulsion, table 6.17. A[6,1] is -0.017293 in the thesis and Barrera.
https://teses.usp.br/teses/disponiveis/3/3152/tde-17072019-112230/publico/RodrigoDomingosBarreraCorr19.pdf#page=51

The nozzle stations and section conventions follow Kuiper (1992) as
reproduced in the Aalto study, appendices A and B. Nozzle coordinates
are fractions of duct length above the throat. The radial gap is 1 mm
for the 240 mm model, also consistent with DST report 2327, table 6.7.
https://aaltodoc.aalto.fi/server/api/core/bitstreams/b686af84-158f-4552-a244-f16b673da5ad/content#page=88
https://www.bmv.de/SharedDocs/DE/Anlage/G/forschungsprojekt-untersuchung-duesenpropeller-binnenschifffahrt.pdf?__blob=publicationFile#page=91

These are published regressions of model tests. No individual raw
measurements, uncertainty bounds or corrections to a particular CFD run
are implied. This reconstruction excludes fillets and hub fairings.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

DIAMETER_M = 0.240
HUB_RATIO = 0.167
GAP_OVER_D = 0.001 / DIAMETER_M
LENGTH_OVER_D = 0.5
ROTOR_FROM_LE_OVER_D = 0.25

# At P/D = 1, sum each column by J exponent. Keep the source terms
# visible to allow independent checking of sign, order and decimal place.
_KT = (0.030550 + 0.667657 - 0.172529,
       -0.148687 - 0.432612 - 0.017293, 0.285076, -0.391137)
_KTN = (0.076594 - 0.271337 + 0.666028 - 0.202467,
        0.075223 - 0.687921 + 0.030084,
        -0.061881 + 0.225189 + 0.734285 - 0.542490 - 0.001876,
        -0.138094 + 0.099819, 0., -0.370620, 0.323447 - 0.081101 - 0.016149)
_KQ = (0.006735 + 0.046605 - 0.007366 - 0.001730,
       -0.000337, -0.016306 - 0.024012 + 0.005193 + 0.000861, 0., -0.007244)


def reference_point(J: float) -> dict[str, float]:
    """Ahead series correlation within the benchmark interval 0 <= J <= 0.4.

    J = V_A/(nD), n in rev/s. Positive thrust acts forward. Positive Q
    is the driving shaft torque. KT = T/(rho n² D⁴), KQ = Q/(rho n² D⁵).
    At J=0, eta is the Studio static merit coefficient. Zero-speed
    open-water efficiency itself is zero. Else eta is total thrust power
    divided by delivered shaft power. Use KQ, never 10KQ, in both ratios.
    """
    j = float(J)
    if not 0 <= j <= 0.40:
        raise ValueError("Ka 4-70/19A comparison requires 0 <= J <= 0.40")
    kt, kn, kq = (float(np.polynomial.polynomial.polyval(j, coeff)) for coeff in (_KT, _KTN, _KQ))
    eta = (kt / math.pi) ** 1.5 / (2 * kq) if j == 0 else j * kt / (2 * math.pi * kq)
    return {"KT_rotor": kt - kn, "KT_nozzle": kn, "KT_total": kt, "10KQ": 10 * kq, "eta": eta}


def _bounded(x, lo: float, hi: float, label: str) -> np.ndarray:
    value = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(value) & (value >= lo - 1e-12) & (value <= hi + 1e-12)):
        raise ValueError(f"{label} must be between {lo} and {hi}")
    return np.clip(value, lo, hi)


# Table 3A. Lengths are percentages of c(0.6R). Tip total is printed
# as 122.88, inconsistent with both 56.44 arms. Use their sum (112.88)
# and retain the source scale, without rescaling area to force EAR=0.70.
_R = np.arange(2, 11) / 10.
_LE = np.array([36.94, 40.42, 43.74, 47.02, 50.13, 52.93, 55.04, 56.33, 56.44])
_TE = np.array([30.21, 36.17, 41.45, 45.99, 49.87, 52.93, 55.04, 56.33, 56.44])
_C60_D = 1.969 * 0.70 / 4
_T_D = np.array([4., 3.52, 3., 2.45, 1.90, 1.38, .92, .61, .50]) / 100
_XT = np.array([.3498, .3976, .4602, .4913, .4998, .5, .5, .5, .5])
_PLAN = PchipInterpolator(_R, np.array([_LE, _TE, _T_D, _XT]), axis=1, extrapolate=False)


def _plan(r):
    # The first published station is 0.2R. Continue the local secant
    # to the hub for lengths and t/D, holding normalized foil shape.
    le, te, thickness, xt = _PLAN(np.maximum(r, .2))
    root = np.minimum(r - .2, 0.) / .1
    le = (le + root * (_LE[1] - _LE[0])) * (_C60_D / 100)
    te = (te + root * (_TE[1] - _TE[0])) * (_C60_D / 100)
    return le, te, thickness + root * (_T_D[1] - _T_D[0]), xt


def station_data(r_over_R) -> dict[str, np.ndarray]:
    """Dimensionless geometry in the hullres.blade.frames convention.

    Positive skew is aft toward the trailing edge. Project the developed
    mid-chord displacement onto the local circumferential direction.
    Generator rake is zero. Add skew-induced axial rake when wrapping.
    """
    r = _bounded(r_over_R, HUB_RATIO, 1., "r/R")
    le, te, thickness, _ = _plan(r)
    phi = np.arctan(1 / (np.pi * r))
    skew_rad = (te - le) * np.cos(phi) / r
    return {"r_over_R": r, "c_over_D": le + te, "P_over_D": np.ones_like(r),
            "skew_deg": np.degrees(skew_rad), "rake_over_D": np.zeros_like(r),
            "t_over_D": thickness}


# Table 3B, reordered LE to TE, normalized as distance from maximum
# thickness divided by distance to that edge. Back ordinates in the
# original are thicknesses above the local face. Adding the face offsets
# reproduces the later Kuiper back ordinates, e.g. 38.23+7.29=45.52.
_U = np.array([-1., -.95, -.9, -.8, -.6, -.4, -.2, 0., .2, .4, .6, .8, 1.])
_THICKNESS = np.array([
    [0, 27.40, 38.75, 55.00, 77.19, 90.83, 97.92, 100, 95.00, 82.40, 63.65, 38.23, 0],
    [0, 27.57, 37.87, 53.02, 75.62, 90.06, 97.63, 100, 95.86, 84.14, 66.63, 39.05, 0],
    [0, 25.83, 34.72, 50.00, 73.61, 88.89, 97.22, 100, 96.25, 85.69, 66.94, 40.56, 0],
    [0, 22.24, 30.22, 45.84, 70.46, 87.10, 96.77, 100, 96.60, 86.42, 68.59, 41.77, 0],
    [0, 20.44, 28.59, 43.58, 68.26, 85.89, 96.47, 100, 96.47, 85.89, 68.26, 43.58, 0],
    [0, 22.88, 30.79, 45.31, 69.24, 86.33, 96.58, 100, 96.58, 86.33, 69.24, 45.31, 0],
    [0, 26.90, 34.39, 48.16, 70.84, 87.04, 96.76, 100, 96.76, 87.04, 70.84, 48.16, 0],
    [0, 31.87, 38.87, 51.75, 72.94, 88.09, 97.17, 100, 97.17, 88.09, 72.94, 51.75, 0],
    [0, 32.31, 39.25, 52.00, 73.00, 88.00, 97.00, 100, 97.00, 88.00, 73.00, 52.00, 0],
]) / 100
_FACE = np.zeros_like(_THICKNESS)
_FACE[:4] = np.array([
    [33.33, 20.62, 16.04, 10.52, 4.37, 1.46, .21, 0, 0, .10, 1.77, 7.29, 20.21],
    [21.18, 10.30,  8.28,  6.15, 2.72,  .83, .12, 0, 0, 0, 1.07, 4.62, 13.85],
    [13.47,  4.44,  3.89,  2.92, 1.39,  .42, 0, 0, 0, 0, .56, 2.36, 9.17],
    [ 7.81,  1.53,  1.36,  1.02,  .51,  .17, 0, 0, 0, 0, .17, .68, 6.62],
]) / 100
_FOIL = PchipInterpolator(np.arcsin(_U), np.stack([_FACE, _THICKNESS]), axis=2)


def section_offsets(r_over_R, xi) -> tuple[np.ndarray, np.ndarray]:
    """Return (suction, pressure) y/c. Broadcast r/R and x/c, LE=0, TE=1.

    Foil shape blends linearly between the published radial stations.
    Interpolation in angular chord coordinate rounds the closed edges.
    """
    r, x = np.broadcast_arrays(_bounded(r_over_R, HUB_RATIO, 1., "r/R"), _bounded(xi, 0., 1., "x/c"))
    le, te, thickness, xt = _plan(r)
    u = (x - xt) / np.where(x < xt, xt, 1 - xt)
    ordinates = _FOIL(np.arcsin(np.clip(u, -1., 1.)))
    # Gather neighbouring radial profiles for each broadcast sample.
    i = np.clip(np.searchsorted(_R, r, side="right") - 1, 0, len(_R) - 2)
    w = np.clip((r - _R[i]) / .1, 0., 1.)
    a = np.take_along_axis(ordinates, i[None, None, ...], axis=1)[:, 0]
    b = np.take_along_axis(ordinates, (i + 1)[None, None, ...], axis=1)[:, 0]
    face, depth = ((1 - w) * a + w * b) * (thickness / (le + te))
    depth = np.where((x == 0) | (x == 1), 0., depth)
    return face + depth, face


# 19A, Kuiper via Aalto Table A.1. Both ordinate sets are relative to
# the throat. The aft exterior is straight and the trailing edge blunt.
_X_L = np.array([0., .0125, .025, .05, .075, .10, .15, .20, .25, .30,
                 .40, .50, .60, .70, .80, .90, .95, 1.])
_INNER = PchipInterpolator(np.sqrt(_X_L), [.1825, .1466, .1280, .1007, .0800, .0634, .0387,
                                           .0217, .0110, .0048, 0., 0., 0., .0029, .0082,
                                           .0145, .0186, .0236])
_OUTER = PchipInterpolator(np.sqrt(_X_L[:4]), [.1825, .2072, .2107, .2080])


def nozzle(x_over_D) -> tuple[np.ndarray, np.ndarray]:
    """Return (inner, outer) r/D for axial positions from LE 0 to TE 0.5.

    Subtract ROTOR_FROM_LE_OVER_D to position these x/D stations in
    rotor coordinates. The entire annulus is stationary.
    """
    s = _bounded(x_over_D, 0., LENGTH_OVER_D, "nozzle x/D") / LENGTH_OVER_D
    root = np.sqrt(s)
    inner = _INNER(root)
    outer = np.where(s < .05, _OUTER(np.minimum(root, math.sqrt(.05))),
                     .2080 + (.0636 - .2080) * (s - .05) / .95)
    throat = .5 + GAP_OVER_D
    return throat + LENGTH_OVER_D * inner, throat + LENGTH_OVER_D * outer


def rounded_nozzle_profile() -> tuple[np.ndarray, np.ndarray]:
    """Closed 19A section as (x/D, r/D), starting at the nose, inner side first.

    The nose occurs only once. Connect the final point back to the first.
    Subtract ROTOR_FROM_LE_OVER_D from x/D to put the rotor at zero.
    This reconstruction combines Kuiper's interior stations with the circular
    tail, nose curvature and exterior angle in Schneekluth & Bertram (1998),
    reproduced at https://jsnak.org/xml/38741/38741.pdf#page=4, Fig. 8.
    See docs/NOZZLE_19A.md for construction assumptions. For the original
    tabulated endpoints and flat closure, use nozzle() instead.
    """
    # Work in (x/L, height above throat/L) throughout the construction.
    angle = math.radians(8 + 49 / 60)
    radius = .0378 / 2
    cx = 1. - radius
    slope = -math.tan(angle)
    # The line through the last measured exterior station is tangent to
    # the tail circle. Its perpendicular distance to the centre is radius.
    cy = .2080 + slope * (cx - .05) - radius / math.cos(angle)

    # A quadratic joins the last inner station to the tail. Its endpoint
    # slopes average to its secant slope. Solve for the contact angle.
    x0 = .95
    y0 = float(_INNER(math.sqrt(x0)))
    m0 = float(_INNER(math.sqrt(x0), 1)) / (2 * math.sqrt(x0))

    def contact_residual(theta):
        dx = cx + radius * math.sin(theta) - x0
        dy = cy - radius * math.cos(theta) - y0
        return 2 * dy - dx * (m0 + math.tan(theta))

    theta = brentq(contact_residual, 0., math.pi / 4)
    contact_x = cx + radius * math.sin(theta)
    curvature_term = .5 * (math.tan(theta) - m0) / (contact_x - x0)

    # Parameterising the two nose curves by z=sqrt(x/L) gives a vertical
    # tangent at x=0 and radius (dy/dz)^2/2 there. Clamp the other ends
    # parallel to the throat and to the straight outer line respectively.
    nose_dydz = math.sqrt(.0557)
    z = np.sqrt(_X_L[:11])
    inlet = CubicSpline(z, _INNER(z), bc_type=((1, -nose_dydz), (1, 0.)))
    lip = CubicSpline(z[:4], _OUTER(z[:4]),
                      bc_type=((1, nose_dydz), (1, 2 * z[3] * slope)))

    # Grade the spacing through all published stations. Use more points
    # per unit length around the two high-curvature ends.
    def samples(stations, counts):
        index = np.cumsum([0, *counts])
        return PchipInterpolator(index, np.sqrt(stations))(np.arange(index[-1]))

    zi = samples(np.r_[_X_L[:-1], .9805, contact_x],
                 [7, 3, 4, 3, 3, 4, 4, 4, 3, 6, 6, 6, 6, 6, 6, 4, 5, 2])
    xi = zi**2
    yi = np.where(xi < .4, inlet(zi), _INNER(zi))
    dx = xi - x0
    yi = np.where(xi > x0, y0 + dx * (m0 + curvature_term * dx), yi)
    zo = samples(_X_L[:4], [8, 5, 4])

    # Include the furthest aft point exactly and both tangent contacts.
    arc = np.r_[np.linspace(theta - math.pi / 2, 0., 9, endpoint=False),
                np.linspace(0., math.pi / 2 - angle, 11)]
    xa, ya = cx + radius * np.cos(arc), cy + radius * np.sin(arc)
    i = np.arange(58)
    steps = np.minimum(1., np.minimum(.16 * 1.23**i, .48 * 1.23**i[::-1]))
    line = xa[-1] + (.05 - xa[-1]) * np.cumsum(steps) / steps.sum()
    x = np.r_[xi, xa, line, zo[:0:-1]**2]
    y = np.r_[yi, ya, .2080 + slope * (line - .05), lip(zo[:0:-1])]
    return LENGTH_OVER_D * x, .5 + GAP_OVER_D + LENGTH_OVER_D * y
