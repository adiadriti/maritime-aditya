"""DTRC/DTMB 4119 as specified for the 20th ITTC panel comparison.

Source: K. Koyama, Papers of Ship Research Institute, supplement 15 (1993),
Appendix A, pp. 63–74. Tables 1.1.1(a–c) give the blade, Fig. 1.1.2 the
hub, and Table 1.3.1 gives Jessup's open-water results separately from the
original design loads. See SOURCE_URL, PDF pages 62–64, 69 and 71.

All reference functions are dimensionless except the final BladeGeometry
builder. No CFD results or correction factors enter this reconstruction.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .spec import BladeGeometry, PropulsorKind, RadialStation

SOURCE_URL = "https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf"
REFERENCE = "Jessup (1989) via Koyama (1993), 20th ITTC, Appendix A, Tables 1.1.1 and 1.3.1"
D_M = 12.0 * 0.0254
R_M = 0.5 * D_M
HUB_RATIO = 0.20
Z = 3
DESIGN_J = 0.833
SHAFT_RPS = 10.0  # workshop calculation condition, Appendix A, §1.2


def _readonly(data) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    values.setflags(write=False)
    return values


# Table 1.3.1. Columns J, KT, 10 KQ and printed eta_0. The reported eta_0
# values are independent source entries and do not exactly satisfy the
# efficiency identity with the printed coefficients. Preserve both.
OPEN_WATER = _readonly([
    [0.500, 0.285, 0.477, 0.489],
    [0.700, 0.200, 0.360, 0.632],
    [0.833, 0.146, 0.280, 0.692],
    [0.900, 0.120, 0.239, 0.725],
    [1.100, 0.034, 0.106, 0.575],
])
DESIGN_LOADS = _readonly([0.833, 0.154, 0.290, 0.706])


def efficiency_from_coefficients(J, KT, KQ10):
    """Derived open-water efficiency for the 10 KQ convention of the source."""
    j, kt, kq10 = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in (J, KT, KQ10)])
    if np.any(kq10 == 0.0):
        raise ValueError("Open-water efficiency is undefined for zero torque.")
    return 10.0 * j * kt / (2.0 * np.pi * kq10)


# Table 1.1.1(a), including the additional outer stations printed after
# the zero-chord tip. Camber and total thickness are fractions of chord.
_R, _C, _P, _T, _F = _readonly([
    # r/R    c/D      P/D      t/c      f/c
    [0.200, 0.32000, 1.10500, 0.20550, 0.01429],
    [0.250, 0.34200, 1.10370, 0.17870, 0.01985],
    [0.300, 0.36350, 1.10220, 0.15530, 0.02318],
    [0.400, 0.40480, 1.09830, 0.11800, 0.02303],
    [0.500, 0.43920, 1.09320, 0.09016, 0.02182],
    [0.600, 0.46100, 1.08790, 0.06960, 0.02072],
    [0.700, 0.46220, 1.08390, 0.05418, 0.02003],
    [0.800, 0.43470, 1.08110, 0.04206, 0.01967],
    [0.900, 0.36130, 1.07850, 0.03321, 0.01817],
    [0.925, 0.32621, 1.07779, 0.03252, 0.01744],
    [0.950, 0.27750, 1.07700, 0.03228, 0.01631],
    [0.975, 0.20449, 1.07609, 0.03211, 0.01450],
    [0.990, 0.13276, 1.07546, 0.03187, 0.01298],
    [0.995, 0.09479, 1.07523, 0.03175, 0.01239],
    [1.000, 0.00000, 1.07500, 0.03160, 0.01175],
]).T
P4119_TABLE = {
    "r_over_R": _R, "c_over_D": _C, "P_over_D": _P, "t_over_c": _T, "f_over_c": _F,
    "skew_deg": _readonly(np.zeros_like(_R)), "rake_over_D": _readonly(np.zeros_like(_R)),
}

# A rounded tip is smooth in sqrt(1 - r/R). Interpolate the other section
# ratios directly in r/R without overshoot near local extrema.
_CHORD = CubicSpline(np.sqrt(1.0 - _R[::-1]), _C[::-1], bc_type="natural")
_RATIOS = PchipInterpolator(_R, np.column_stack((_P, _T, _F)))

# Modified NACA 66 section with a=0.8 camber. These are dimensionless
# section-shape ordinates, consistent with the dimensional U/L offsets in
# Tables 1.1.1(b,c) to about 0.0001 inch. Here (U-L)/(2 t_max) and
# (U+L)/(2 f_max) are measured perpendicular to the nose-tail line at a
# common x/c. The finite edge is part of the input geometry.
_X, _YT, _YC = _readonly([
    # x/c    y_t/t_max  y_c/f_max
    [0.0000, 0.0000, 0.0000],
    [0.0050, 0.0665, 0.0423],
    [0.0075, 0.0812, 0.0595],
    [0.0100, 0.0936, 0.0755],
    [0.0125, 0.1044, 0.0907],
    [0.0250, 0.1466, 0.1586],
    [0.0500, 0.2066, 0.2712],
    [0.0750, 0.2525, 0.3657],
    [0.1000, 0.2907, 0.4482],
    [0.1500, 0.3521, 0.5869],
    [0.2000, 0.4000, 0.6993],
    [0.2500, 0.4363, 0.7905],
    [0.3000, 0.4638, 0.8635],
    [0.3500, 0.4832, 0.9202],
    [0.4000, 0.4952, 0.9615],
    [0.4500, 0.5000, 0.9881],
    [0.5000, 0.4962, 1.0000],
    [0.5500, 0.4846, 0.9971],
    [0.6000, 0.4653, 0.9786],
    [0.6500, 0.4383, 0.9434],
    [0.7000, 0.4035, 0.8892],
    [0.7500, 0.3612, 0.8121],
    [0.8000, 0.3110, 0.7027],
    [0.8500, 0.2532, 0.5425],
    [0.9000, 0.1877, 0.3586],
    [0.9500, 0.1143, 0.1713],
    [0.9750, 0.0748, 0.0820],
    [0.9900, 0.0501, 0.0305],
    [1.0000, 0.0333, 0.0000],
]).T
_HALF_THICKNESS = CubicSpline(np.sqrt(_X), _YT, bc_type="natural")
_CAMBER = CubicSpline(_X, _YC, bc_type="natural")


def _coordinate(value, name: str, lo: float) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr) & (arr >= lo) & (arr <= 1.0)):
        raise ValueError(f"{name} must be finite and in [{lo:g}, 1].")
    return arr


def station_data(r_over_R) -> dict[str, np.ndarray]:
    """Return radial proportions at any scalar or array of radii from hub to tip."""
    r = _coordinate(r_over_R, "r/R", HUB_RATIO)
    pitch, thickness, camber = np.moveaxis(_RATIOS(r), -1, 0)
    return {
        "r_over_R": r, "c_over_D": _CHORD(np.sqrt(1.0 - r)), "P_over_D": np.asarray(pitch),
        "t_over_c": np.asarray(thickness), "f_over_c": np.asarray(camber),
        "skew_deg": np.zeros_like(r), "rake_over_D": np.zeros_like(r),
    }


def section_offsets(r_over_R, xi) -> tuple[np.ndarray, np.ndarray]:
    """Return upper (suction), lower (pressure) y/c at x/c=xi, NumPy broadcast.

    For a grid use section_offsets(r[:, None], xi[None, :]). At r/R=1,
    y/c denotes the limiting profile. Multiplying by the chord collapses
    both sides to one tip point. In the +x aft frame, s=(xi-.5)c and
    x=s sin(phi) - y cos(phi), so the pressure side faces downstream.
    """
    r = _coordinate(r_over_R, "r/R", HUB_RATIO)
    x = _coordinate(xi, "x/c", 0.0)
    ratios = _RATIOS(r)
    yc = ratios[..., 2] * _CAMBER(x)
    yt = ratios[..., 1] * _HALF_THICKNESS(np.sqrt(x))
    return yc + yt, yc - yt


def hub_radius_over_R(x_over_R):
    """Fig. 1.1.2 cylindrical boss with a 2:1 half-ellipsoid on each end."""
    x = np.asarray(x_over_R, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("x/R must be finite.")
    u = np.clip((np.abs(x) - 0.292) / 0.400, 0.0, 1.0)
    return np.where(np.abs(x) >= 0.692, 0.0, HUB_RATIO * np.sqrt(1.0 - u*u))


def build_dtmb_p4119(n_radial: int = 15, n_s: int = 65) -> BladeGeometry:
    """Build sections in metres through the last finite tabulated radius.

    The 15th tabulated radius is a zero-chord point, unsuitable as a
    loft section. Direct meshers should use station_data(1.0) for closure.
    """
    if n_radial < 2 or n_s < 3:
        raise ValueError("Use at least two radial stations and three chordwise samples.")
    r = HUB_RATIO + (0.995 - HUB_RATIO) * 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_radial)))
    xi = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_s)))
    radial = station_data(r)
    upper, lower = section_offsets(r[:, None], xi[None, :])
    stations = []
    for i, radius in enumerate(r):
        c = float(radial["c_over_D"][i]) * D_M
        pd = float(radial["P_over_D"][i])
        tc = float(radial["t_over_c"][i])
        fc = float(radial["f_over_c"][i])
        s = (xi - 0.5) * c
        u, l = c * upper[i], c * lower[i]
        stations.append(RadialStation(
            r_over_R=float(radius), r_m=float(radius) * R_M, chord_m=c,
            pitch_m=pd * D_M, pitch_over_D=pd, phi_rad=math.atan2(pd, math.pi * radius),
            rake_gen_m=0.0, skew_rad=0.0, skew_deg=0.0,
            t_max_m=tc * c, t_over_c=tc, camber_max_m=fc * c, f_over_c=fc,
            xi=xi.copy(), y_camber=0.5 * (u + l), y_thick=0.5 * (u - l),
            s_upper=s, s_lower=s.copy(), y_upper=u, y_lower=l,
            te_thickness_m=float(u[-1] - l[-1]), cl_design=fc / 0.06790,
        ))
    cap = 0.292 + 0.400 * np.sin(np.linspace(0.0, np.pi / 2.0, 33))
    x = np.concatenate((-cap[::-1], [0.0], cap))
    return BladeGeometry(
        Z=Z, D_m=D_M, hub_ratio=HUB_RATIO, hand="right", kind=PropulsorKind.FPP.value,
        stations=stations, hub_x_m=x * R_M, hub_r_m=hub_radius_over_R(x) * R_M,
        hub_shape="cylindrical", root_fillet_r1_m=0.0, root_fillet_r2_m=0.0,
        metadata={"benchmark": "DTMB_P4119", "reference": REFERENCE, "source_url": SOURCE_URL,
                  "section_offsets": "chord_normal", "hub_end_shape": "2:1 ellipsoid",
                  "tip_radius_over_R": 1.0, "last_section_over_R": 0.995},
    )
