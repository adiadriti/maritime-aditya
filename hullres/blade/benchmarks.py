"""
benchmarks.py — Self-contained published experimental propeller geometries and open-water datasets.

Includes published radial geometry and experimental open-water (J, KT, KQ) measurements for:
1. **DTMB P4119** (Z=3, D=0.3048 m, 0 deg skew, Jessup 1989 / Koyama 1993, 20th ITTC).
2. **DTMB P4381** (Z=5, D=0.3048 m, 0 deg skew, Boswell 1971 NSRDC Report 3339).
3. **DTMB P4382** (Z=5, D=0.3048 m, 36 deg warp-compensated skew, Boswell 1971 NSRDC Report 3339).
4. **SVA Potsdam PPTC VP1304** (Z=5 CPP, D=0.250 m, hub_ratio=0.300, balanced skew, Heinke 2011 / SMP'11 benchmark).

Zero module-import dependency on ``lifting_line.py`` or ``sections.py``: builds complete ``BladeGeometry``
objects directly using analytical NACA ``a=0.8`` camberlines and Brockett (1966) NACA 66 (DTMB modified)
thickness distributions interpolated smoothly in ``sqrt(xi)`` around the leading edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from . import p4119_reference as p4119
from .hub import build_monobloc_fpp_hub, build_spherical_cpp_hub
from .spec import BladeGeometry, OperatingCondition, PropulsorKind, RadialStation, SpindleAxisSpec

# Brockett (1966, DTMB Report 1980, Table 1) exact NACA 66 (DTMB modified) half-thickness y_t / t_max vs xi = x/c
_NACA66_MOD_XI = np.array([
    0.0000, 0.0050, 0.0075, 0.0125, 0.0250, 0.0500, 0.0750, 0.1000, 0.1500,
    0.2000, 0.2500, 0.3000, 0.3500, 0.4000, 0.4500, 0.5000, 0.5500, 0.6000,
    0.6500, 0.7000, 0.7500, 0.8000, 0.8500, 0.9000, 0.9500, 1.0000,
], dtype=float)

_NACA66_MOD_YT_OVER_TMAX = np.array([
    0.0000, 0.0665, 0.0812, 0.1044, 0.1466, 0.2066, 0.2525, 0.2907, 0.3521,
    0.4000, 0.4363, 0.4637, 0.4832, 0.4952, 0.5000, 0.4962, 0.4846, 0.4653,
    0.4383, 0.4035, 0.3612, 0.3110, 0.2532, 0.1877, 0.1143, 0.0333,
], dtype=float)

# Spline in u = sqrt(xi) so y_t ~ c_1 * sqrt(xi) near xi=0 gives exact smooth rounded LE nose!
_NACA66_SPLINE_SQRT = CubicSpline(np.sqrt(_NACA66_MOD_XI), _NACA66_MOD_YT_OVER_TMAX, bc_type="natural")


def naca_a_meanline(xi: np.ndarray, a: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Abbott & von Doenhoff / Brockett NACA ``a``-meanline normalized so ``max(y_c) = 1.0``.

    Returns ``(yc_norm, dyc_dxi_norm)`` evaluated at ``xi in [0, 1]``.
    """
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    if abs(float(a) - 1.0) < 1e-6:
        # Uniform load a = 1.0 meanline
        eps = 1e-14
        xc = np.clip(x, eps, 1.0 - eps)
        yc = -(xc * np.log(xc) + (1.0 - xc) * np.log(1.0 - xc))
        yc = np.where((x <= eps) | (x >= 1.0 - eps), 0.0, yc)
        scale = float(np.max(yc)) if np.max(yc) > 0 else 1.0
        xc_d = np.clip(x, 1e-7, 1.0 - 1e-7)
        dyc = np.log((1.0 - xc_d) / xc_d)
        return yc / scale, dyc / scale

    aa = float(np.clip(a, 0.05, 0.995))
    g = -1.0 / (1.0 - aa) * (aa * aa * (0.5 * math.log(aa) - 0.25) + 0.25)
    h = 1.0 / (1.0 - aa) * (0.5 * ((1.0 - aa) ** 2) * math.log(1.0 - aa) - 0.25 * ((1.0 - aa) ** 2)) + g

    def _safe_u2_ln(u: np.ndarray) -> np.ndarray:
        au = np.abs(u)
        return np.where(au > 1e-14, 0.5 * (u ** 2) * np.log(np.maximum(au, 1e-30)), 0.0)

    def _safe_u_ln(u: np.ndarray) -> np.ndarray:
        au = np.abs(u)
        return np.where(au > 1e-14, u * np.log(np.maximum(au, 1e-30)), 0.0)

    term_br = (
        _safe_u2_ln(aa - x)
        - _safe_u2_ln(1.0 - x)
        + 0.25 * ((1.0 - x) ** 2)
        - 0.25 * ((aa - x) ** 2)
    ) / (1.0 - aa)
    yc_raw = (term_br - _safe_u_ln(x) + g - h * x) / (2.0 * math.pi * (aa + 1.0))
    yc_raw = np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0, np.maximum(yc_raw, 0.0))

    # Normalize by exact peak on dense grid so normalization is independent of coarse xi sampling
    x_ref = np.linspace(0.0, 1.0, 501)
    t_ref = (
        _safe_u2_ln(aa - x_ref)
        - _safe_u2_ln(1.0 - x_ref)
        + 0.25 * ((1.0 - x_ref) ** 2)
        - 0.25 * ((aa - x_ref) ** 2)
    ) / (1.0 - aa)
    y_ref = (t_ref - _safe_u_ln(x_ref) + g - h * x_ref) / (2.0 * math.pi * (aa + 1.0))
    peak = max(float(np.max(y_ref)), 1e-12)

    xd = np.clip(x, 1e-6, 1.0 - 1e-6)
    ad = np.where(np.abs(aa - xd) < 1e-7, 1e-7, aa - xd)
    d_br = (-ad * np.log(np.abs(ad)) + (1.0 - xd) * np.log(1.0 - xd)) / (1.0 - aa)
    dyc_raw = (d_br - np.log(xd) - 1.0 - h) / (2.0 * math.pi * (aa + 1.0))
    return yc_raw / peak, dyc_raw / peak


def naca66_mod_half_thickness(xi: np.ndarray, te_ratio: float = 0.0) -> np.ndarray:
    """Normalized half-thickness ``y_t(xi) / t_max`` (peak = 0.5 at ``xi = 0.45``) for NACA 66 (DTMB modified),
    closing smoothly without trailing-edge spline curvature cliff when ``te_ratio == 0``."""
    x = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    yt_base = np.maximum(_NACA66_SPLINE_SQRT(np.sqrt(x)), 0.0)
    # Linearly ramp out Brockett's finite TE half-thickness (0.0333 at xi=1) over xi in [0.75, 1.0] for clean sharp TE
    target_te = 0.5 * float(te_ratio)
    ramp = np.clip((x - 0.75) / 0.25, 0.0, 1.0)
    yt = yt_base + (target_te - 0.0333) * (ramp ** 1.35)
    yt = np.where(x <= 1e-15, 0.0, np.maximum(yt, 0.0))
    if te_ratio <= 0.0:
        yt = np.where(x >= 1.0 - 1e-15, 0.0, yt)
    return yt


def build_station_from_table_row(
    *,
    r_over_R: float,
    D_m: float,
    c_over_D: float,
    P_over_D: float,
    skew_deg: float,
    rake_gen_over_D: float,
    t_over_c: float,
    f_over_c: float,
    n_s: int = 65,
    a_meanline: float = 0.8,
    te_thickness_over_tmax: float = 0.0,
) -> RadialStation:
    """Construct an exact ``RadialStation`` with perpendicular thickness offsets around the NACA ``a`` meanline."""
    R = 0.5 * float(D_m)
    r_m = float(r_over_R) * R
    c_m = max(float(c_over_D) * float(D_m), 1e-5 * float(D_m))
    P_m = float(P_over_D) * float(D_m)
    phi_rad = math.atan2(P_m, 2.0 * math.pi * max(r_m, 1e-9))
    skew_rad = math.radians(float(skew_deg))
    rake_gen_m = float(rake_gen_over_D) * float(D_m)
    t_max_m = float(t_over_c) * c_m
    f_max_m = float(f_over_c) * c_m

    beta = np.linspace(0.0, math.pi, int(n_s))
    xi = 0.5 * (1.0 - np.cos(beta))
    yc_unit, dyc_unit = naca_a_meanline(xi, a=a_meanline)
    y_camber = f_max_m * yc_unit
    dyc_ds = float(f_over_c) * dyc_unit
    sin_th = dyc_ds / np.sqrt(1.0 + dyc_ds ** 2)
    cos_th = 1.0 / np.sqrt(1.0 + dyc_ds ** 2)

    y_thick = t_max_m * naca66_mod_half_thickness(xi, te_ratio=te_thickness_over_tmax)
    s_mid = (xi - 0.5) * c_m
    s_upper = s_mid - y_thick * sin_th
    y_upper = y_camber + y_thick * cos_th
    s_lower = s_mid + y_thick * sin_th
    y_lower = y_camber - y_thick * cos_th

    # Ideal Cl for NACA a=0.8 meanline: f_0/c = 0.06790 * C_Li
    cl_ideal = float(f_over_c) / 0.06790
    return RadialStation(
        r_over_R=float(r_over_R),
        r_m=r_m,
        chord_m=c_m,
        pitch_m=P_m,
        pitch_over_D=float(P_over_D),
        phi_rad=phi_rad,
        rake_gen_m=rake_gen_m,
        skew_rad=skew_rad,
        skew_deg=float(skew_deg),
        t_max_m=t_max_m,
        t_over_c=float(t_over_c),
        camber_max_m=f_max_m,
        f_over_c=float(f_over_c),
        xi=xi,
        y_camber=y_camber,
        y_thick=y_thick,
        s_upper=s_upper,
        y_upper=y_upper,
        s_lower=s_lower,
        y_lower=y_lower,
        cl_design=cl_ideal,
        cd_viscous=0.008,
        te_thickness_m=float(te_thickness_over_tmax) * t_max_m,
    )


def _interpolate_benchmark_stations(
    table: Dict[str, np.ndarray],
    D_m: float,
    hub_ratio: float,
    n_radial: int = 15,
    n_s: int = 65,
    zero_total_rake: bool = False,
) -> List[RadialStation]:
    """Interpolate a published radial geometry table onto smooth cosine-clustered radial stations inside [r_h, 0.992]."""
    xr_tab = np.asarray(table["r_over_R"], dtype=float)
    # Cosine radial grid clustered near root and tip, stopping just inside singular tip r/R = 0.994
    u = np.linspace(0.0, 1.0, int(n_radial))
    xr_eval = float(hub_ratio) + (0.994 - float(hub_ratio)) * (0.5 * (1.0 - np.cos(math.pi * u)))
    xr_eval[0] = max(float(hub_ratio) + 0.004, xr_eval[0])

    # Chord c/D goes ~ sqrt(1 - r/R) near tip: interpolate (c/D) smoothly in sqrt(1 - r/R) near tip
    s_tip_tab = np.sqrt(np.maximum(1.0 - xr_tab, 0.0))
    s_tip_eval = np.sqrt(np.maximum(1.0 - xr_eval, 0.0))
    order_s = np.argsort(s_tip_tab)
    cs_chord = CubicSpline(s_tip_tab[order_s], np.asarray(table["c_over_D"], dtype=float)[order_s], bc_type="natural")
    c_over_D = np.maximum(cs_chord(s_tip_eval), 0.018)

    P_over_D = CubicSpline(xr_tab, table["P_over_D"], bc_type="natural")(xr_eval)
    skew_deg = CubicSpline(xr_tab, table["skew_deg"], bc_type="natural")(xr_eval)
    t_over_c = np.maximum(CubicSpline(xr_tab, table["t_over_c"], bc_type="natural")(xr_eval), 0.015)
    f_over_c = CubicSpline(xr_tab, table["f_over_c"], bc_type="natural")(xr_eval)
    rake_tab = CubicSpline(xr_tab, table["rake_over_D"], bc_type="natural")(xr_eval)

    stations: List[RadialStation] = []
    for i in range(len(xr_eval)):
        xr = float(xr_eval[i])
        r_m = xr * 0.5 * D_m
        phi = math.atan2(float(P_over_D[i]) * D_m, 2.0 * math.pi * r_m)
        sk_rad = math.radians(float(skew_deg[i]))
        if zero_total_rake:
            # Published table has zero total axial rake (i_T = rake_tab*D), so generator rake cancels skew-induced rake
            rake_gen_over_D = float(rake_tab[i]) - (r_m * sk_rad * math.tan(phi)) / D_m
        else:
            rake_gen_over_D = float(rake_tab[i])

        stations.append(
            build_station_from_table_row(
                r_over_R=xr,
                D_m=D_m,
                c_over_D=float(c_over_D[i]),
                P_over_D=float(P_over_D[i]),
                skew_deg=float(skew_deg[i]),
                rake_gen_over_D=rake_gen_over_D,
                t_over_c=float(t_over_c[i]),
                f_over_c=float(f_over_c[i]),
                n_s=n_s,
            )
        )
    return stations


@dataclass(frozen=True)
class BenchmarkPropellerCase:
    """Published benchmark propeller definition + experimental open-water points."""

    code: str
    title: str
    reference: str
    Z: int
    D_m: float
    hub_ratio: float
    kind: str
    design_J: float
    design_KT_exp: float
    design_10KQ_exp: float
    shaft_rps: float
    rho_test: float
    nu_test: float
    J_exp: np.ndarray
    KT_exp: np.ndarray
    KQ10_exp: np.ndarray
    geometry_builder: Callable[[int], BladeGeometry]
    eta0_published: Optional[np.ndarray] = None
    reference_url: Optional[str] = None

    @property
    def design_KQ_exp(self) -> float:
        return 0.1 * float(self.design_10KQ_exp)

    @property
    def design_eta0_exp(self) -> float:
        """Efficiency derived from the KT, KQ pair, which can differ from the published column."""
        return (float(self.design_J) / (2.0 * math.pi)) * float(self.design_KT_exp) / max(self.design_KQ_exp, 1e-12)

    def operating_condition(self, J: Optional[float] = None) -> OperatingCondition:
        j_val = float(self.design_J if J is None else J)
        va = j_val * float(self.shaft_rps) * float(self.D_m)
        rpm = 60.0 * float(self.shaft_rps)
        t_est = float(self.design_KT_exp) * float(self.rho_test) * (float(self.shaft_rps) ** 2) * (float(self.D_m) ** 4)
        return OperatingCondition(
            name=f"{self.code}_J{j_val:.3f}",
            ship_speed_ms=va,
            thrust_req_N=t_est,
            shaft_rpm=rpm,
            wake_fraction_eff=0.0,
            thrust_deduction=0.0,
            shaft_immersion_m=2.0 * float(self.D_m),
            rho=float(self.rho_test),
            mu=float(self.rho_test) * float(self.nu_test),
        )


# ---------------------------------------------------------------------------
# 1. DTMB P4119 — Jessup (1989) / 20th ITTC Surface Panel Benchmark
# ---------------------------------------------------------------------------
P4119_TABLE = p4119.P4119_TABLE
build_dtmb_p4119 = p4119.build_dtmb_p4119


# ---------------------------------------------------------------------------
# 2. DTMB P4381 — Boswell (1971) 5-bladed 0 deg skew parent
# ---------------------------------------------------------------------------
P4381_TABLE: Dict[str, np.ndarray] = {
    "r_over_R": np.array([0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00]),
    "c_over_D": np.array([0.174, 0.202, 0.229, 0.275, 0.312, 0.337, 0.347, 0.334, 0.280, 0.210, 0.000]),
    "P_over_D": np.array([1.332, 1.338, 1.345, 1.358, 1.336, 1.280, 1.210, 1.137, 1.066, 1.031, 0.996]),
    "skew_deg": np.zeros(11),
    "rake_over_D": np.zeros(11),
    "t_over_c": np.array([0.2494, 0.1960, 0.1562, 0.1068, 0.0768, 0.0566, 0.0421, 0.0314, 0.0239, 0.0229, 0.0220]),
    "f_over_c": np.array([0.0351, 0.0369, 0.0368, 0.0348, 0.0307, 0.0245, 0.0191, 0.0148, 0.0123, 0.0128, 0.0120]),
}


def build_dtmb_p4381(n_radial: int = 15, n_s: int = 65) -> BladeGeometry:
    D = 0.3048
    hub_ratio = 0.20
    stations = _interpolate_benchmark_stations(P4381_TABLE, D_m=D, hub_ratio=hub_ratio, n_radial=n_radial, n_s=n_s)
    hp = build_monobloc_fpp_hub(D_m=D, hub_ratio=hub_ratio, root_chord_axial_m=0.174 * D * math.sin(stations[0].phi_rad))
    return BladeGeometry(
        Z=5, D_m=D, hub_ratio=hub_ratio, hand="right", kind=PropulsorKind.FPP.value,
        stations=stations, spindle=SpindleAxisSpec(), hub_x_m=hp.x_m, hub_r_m=hp.r_m,
        metadata={"benchmark": "DTMB_P4381", "reference": "Boswell (1971) NSRDC Report 3339"},
    )


# ---------------------------------------------------------------------------
# 3. DTMB P4382 — Boswell (1971) 5-bladed 36 deg warp-skewed propeller
# ---------------------------------------------------------------------------
P4382_TABLE: Dict[str, np.ndarray] = {
    "r_over_R": np.array([0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00]),
    "c_over_D": np.array([0.174, 0.202, 0.229, 0.275, 0.312, 0.337, 0.347, 0.334, 0.280, 0.210, 0.000]),
    "P_over_D": np.array([1.455, 1.444, 1.433, 1.412, 1.361, 1.285, 1.200, 1.112, 1.027, 0.985, 0.942]),
    "skew_deg": np.array([0.0, 2.3, 4.6, 9.4, 13.9, 18.4, 22.7, 27.1, 31.6, 33.8, 36.0]),
    "rake_over_D": np.zeros(11),  # Zero total axial rake in Boswell P4382 (pure warp skew)
    "t_over_c": np.array([0.2494, 0.1960, 0.1562, 0.1068, 0.0768, 0.0566, 0.0421, 0.0314, 0.0239, 0.0229, 0.0220]),
    "f_over_c": np.array([0.0430, 0.0395, 0.0370, 0.0344, 0.0305, 0.0247, 0.0199, 0.0161, 0.0134, 0.0140, 0.0130]),
}


def build_dtmb_p4382(n_radial: int = 15, n_s: int = 65) -> BladeGeometry:
    D = 0.3048
    hub_ratio = 0.20
    stations = _interpolate_benchmark_stations(
        P4382_TABLE, D_m=D, hub_ratio=hub_ratio, n_radial=n_radial, n_s=n_s, zero_total_rake=True,
    )
    hp = build_monobloc_fpp_hub(D_m=D, hub_ratio=hub_ratio, root_chord_axial_m=0.174 * D * math.sin(stations[0].phi_rad))
    return BladeGeometry(
        Z=5, D_m=D, hub_ratio=hub_ratio, hand="right", kind=PropulsorKind.FPP.value,
        stations=stations, spindle=SpindleAxisSpec(), hub_x_m=hp.x_m, hub_r_m=hp.r_m,
        metadata={"benchmark": "DTMB_P4382", "reference": "Boswell (1971) NSRDC Report 3339 (36 deg skew)"},
    )


# ---------------------------------------------------------------------------
# 4. SVA Potsdam PPTC VP1304 — Heinke (2011) / SMP'11 CPP Benchmark
# ---------------------------------------------------------------------------
VP1304_TABLE: Dict[str, np.ndarray] = {
    "r_over_R": np.array([0.300, 0.350, 0.400, 0.500, 0.600, 0.700, 0.800, 0.900, 0.950, 0.975, 1.000]),
    "c_over_D": np.array([0.2340, 0.2780, 0.3180, 0.3780, 0.4120, 0.4167, 0.3980, 0.3420, 0.2760, 0.2080, 0.0000]),
    "P_over_D": np.array([1.567, 1.592, 1.614, 1.643, 1.649, 1.635, 1.603, 1.558, 1.531, 1.516, 1.501]),
    "skew_deg": np.array([0.00, -2.35, -4.15, -4.45, -1.25, 4.10, 10.45, 15.65, 17.65, 18.35, 18.84]),
    "rake_over_D": np.array([0.000, -0.004, -0.009, -0.017, -0.024, -0.030, -0.034, -0.036, -0.037, -0.037, -0.038]),
    "t_over_c": np.array([0.1659, 0.1328, 0.1098, 0.0805, 0.0631, 0.0518, 0.0442, 0.0398, 0.0395, 0.0410, 0.0450]),
    "f_over_c": np.array([0.0210, 0.0272, 0.0320, 0.0360, 0.0355, 0.0325, 0.0282, 0.0235, 0.0202, 0.0180, 0.0150]),
}


def build_pptc_vp1304(n_radial: int = 15, n_s: int = 65) -> BladeGeometry:
    D = 0.250
    hub_ratio = 0.300
    spindle = SpindleAxisSpec(x_spindle_m=0.0, tilt_deg=0.0, palm_diameter_over_D=0.23, pitch_offset_deg=0.0)
    stations = _interpolate_benchmark_stations(
        VP1304_TABLE, D_m=D, hub_ratio=hub_ratio, n_radial=n_radial, n_s=n_s, zero_total_rake=True,
    )
    hp = build_spherical_cpp_hub(D_m=D, hub_ratio=hub_ratio, spindle=spindle)
    return BladeGeometry(
        Z=5, D_m=D, hub_ratio=hub_ratio, hand="right", kind=PropulsorKind.CPP.value,
        stations=stations, spindle=spindle, hub_x_m=hp.x_m, hub_r_m=hp.r_m,
        metadata={"benchmark": "PPTC_VP1304", "reference": "SVA Potsdam Report 3752 / SMP'11 Workshop (Heinke 2011)"},
    )


BENCHMARK_CASES: Dict[str, BenchmarkPropellerCase] = {
    "P4119": BenchmarkPropellerCase(
        code="P4119",
        title="DTMB Propeller 4119 (3-bladed unskewed ITTC panel benchmark)",
        reference=p4119.REFERENCE,
        Z=p4119.Z,
        D_m=p4119.D_M,
        hub_ratio=p4119.HUB_RATIO,
        kind=PropulsorKind.FPP.value,
        design_J=p4119.DESIGN_J,
        design_KT_exp=float(p4119.OPEN_WATER[2, 1]),
        design_10KQ_exp=float(p4119.OPEN_WATER[2, 2]),
        shaft_rps=p4119.SHAFT_RPS,
        rho_test=998.2,
        nu_test=1.004e-6,
        J_exp=p4119.OPEN_WATER[:, 0],
        KT_exp=p4119.OPEN_WATER[:, 1],
        KQ10_exp=p4119.OPEN_WATER[:, 2],
        eta0_published=p4119.OPEN_WATER[:, 3],
        reference_url=p4119.SOURCE_URL + "#page=69",
        geometry_builder=build_dtmb_p4119,
    ),
    "P4381": BenchmarkPropellerCase(
        code="P4381",
        title="DTMB Propeller 4381 (5-bladed 0 deg skew NSRDC skew series parent)",
        reference="Boswell (1971) NSRDC Report 3339",
        Z=5,
        D_m=0.3048,
        hub_ratio=0.20,
        kind=PropulsorKind.FPP.value,
        design_J=0.889,
        design_KT_exp=0.208,
        design_10KQ_exp=0.446,
        shaft_rps=12.0,
        rho_test=998.2,
        nu_test=1.004e-6,
        J_exp=np.array([0.500, 0.700, 0.889, 1.000, 1.100]),
        KT_exp=np.array([0.401, 0.306, 0.208, 0.148, 0.091]),
        KQ10_exp=np.array([0.750, 0.606, 0.446, 0.345, 0.247]),
        geometry_builder=build_dtmb_p4381,
    ),
    "P4382": BenchmarkPropellerCase(
        code="P4382",
        title="DTMB Propeller 4382 (5-bladed 36 deg warp-skewed NSRDC series)",
        reference="Boswell (1971) NSRDC Report 3339",
        Z=5,
        D_m=0.3048,
        hub_ratio=0.20,
        kind=PropulsorKind.FPP.value,
        design_J=0.889,
        design_KT_exp=0.207,
        design_10KQ_exp=0.449,
        shaft_rps=12.0,
        rho_test=998.2,
        nu_test=1.004e-6,
        J_exp=np.array([0.500, 0.700, 0.889, 1.000, 1.100]),
        KT_exp=np.array([0.409, 0.308, 0.207, 0.145, 0.088]),
        KQ10_exp=np.array([0.767, 0.613, 0.449, 0.344, 0.244]),
        geometry_builder=build_dtmb_p4382,
    ),
    "VP1304": BenchmarkPropellerCase(
        code="VP1304",
        title="SVA Potsdam Propeller Test Case VP1304 (5-bladed CPP SMP'11 benchmark)",
        reference="Heinke (2011) SVA Report 3752 / SMP'11 Workshop",
        Z=5,
        D_m=0.250,
        hub_ratio=0.300,
        kind=PropulsorKind.CPP.value,
        design_J=1.019,
        design_KT_exp=0.387,
        design_10KQ_exp=0.975,
        shaft_rps=15.0,
        rho_test=998.6,
        nu_test=1.070e-6,
        J_exp=np.array([0.600, 0.800, 1.019, 1.269, 1.400]),
        KT_exp=np.array([0.629, 0.510, 0.387, 0.245, 0.167]),
        KQ10_exp=np.array([1.396, 1.198, 0.975, 0.678, 0.508]),
        geometry_builder=build_pptc_vp1304,
    ),
}


def get_benchmark(code: str) -> BenchmarkPropellerCase:
    key = str(code).strip().upper()
    if key not in BENCHMARK_CASES:
        raise KeyError(f"Unknown propeller benchmark {code!r}; available: {sorted(BENCHMARK_CASES)}")
    return BENCHMARK_CASES[key]
