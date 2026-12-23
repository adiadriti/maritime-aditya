"""
iso484.py — ISO 484-1 / ISO 484-2 manufacturing accuracy tolerances, ISO 1940-1 dynamic balance limits,
and 3D CMM surface inspection point-normal generation for marine screw propellers.
"""

from __future__ import annotations

import csv
import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline

from .frames import blade_angles, section_to_3d_cylindrical
from .materials import PropellerMaterial, get_material
from .spec import AccuracyClass, BladeGeometry
from .spindle import rotate_points_spindle


# ISO 484-1 (D > 2.50 m) & ISO 484-2 (0.80 <= D <= 2.50 m) master tolerance parameters
# Tuple format for pitch/thickness/chord: (pct, min_mm_484_1, min_mm_484_2)
_CLASS_RULES: Dict[str, Dict[str, Any]] = {
    AccuracyClass.S.value: {
        "local_pitch": (1.50, 15.0, 10.0),
        "section_mean_pitch": (1.00, 10.0, 7.0),
        "blade_mean_pitch": (0.75, 7.5, 5.0),
        "propeller_mean_pitch": (0.50, 5.0, 4.0),
        "t_plus": (2.00, 2.0, 1.5),
        "t_minus": (1.00, 1.0, 0.8),
        "chord": (1.50, 7.0, 5.0),
        "radius_frac": (0.0010, 1.5, 1.0),
        "angular_deg": 0.25,
        "axial_rake_frac_D": (0.0015, 3.0, 2.0),
        "Ra_um": 3.0,
        "balance_G": 2.5,
    },
    AccuracyClass.I.value: {
        "local_pitch": (2.00, 20.0, 15.0),
        "section_mean_pitch": (1.50, 15.0, 10.0),
        "blade_mean_pitch": (1.00, 10.0, 7.5),
        "propeller_mean_pitch": (0.75, 7.5, 5.0),
        "t_plus": (2.50, 2.5, 2.0),
        "t_minus": (1.25, 1.25, 1.0),
        "chord": (2.00, 10.0, 7.0),
        "radius_frac": (0.0015, 2.0, 1.5),
        "angular_deg": 0.40,
        "axial_rake_frac_D": (0.0025, 4.5, 3.0),
        "Ra_um": 6.0,
        "balance_G": 6.3,
    },
    AccuracyClass.II.value: {
        "local_pitch": (3.00, 30.0, 20.0),
        "section_mean_pitch": (2.00, 20.0, 15.0),
        "blade_mean_pitch": (1.50, 15.0, 10.0),
        "propeller_mean_pitch": (1.00, 10.0, 7.0),
        "t_plus": (4.00, 4.0, 3.0),
        "t_minus": (2.00, 2.0, 1.5),
        "chord": (3.00, 15.0, 10.0),
        "radius_frac": (0.0025, 3.0, 2.0),
        "angular_deg": 0.65,
        "axial_rake_frac_D": (0.0045, 7.5, 5.0),
        "Ra_um": 12.0,
        "balance_G": 16.0,
    },
    AccuracyClass.III.value: {
        "local_pitch": (5.00, 50.0, 35.0),
        "section_mean_pitch": (3.50, 35.0, 25.0),
        "blade_mean_pitch": (2.50, 25.0, 17.5),
        "propeller_mean_pitch": (2.00, 20.0, 14.0),
        "t_plus": (6.00, 6.0, 4.0),
        "t_minus": (3.00, 3.0, 2.0),
        "chord": (5.00, 25.0, 15.0),
        "radius_frac": (0.0040, 5.0, 3.0),
        "angular_deg": 1.00,
        "axial_rake_frac_D": (0.0075, 12.0, 8.0),
        "Ra_um": 24.0,
        "balance_G": 40.0,
    },
}


def normalize_iso_class(iso_class: str) -> str:
    c = str(iso_class or "S").strip().upper()
    if c in _CLASS_RULES:
        return c
    mapping = {"1": "I", "2": "II", "3": "III", "CLASS S": "S", "CLASS I": "I", "CLASS II": "II", "CLASS III": "III"}
    if c in mapping:
        return mapping[c]
    raise ValueError(f"Unsupported ISO 484 accuracy class {iso_class!r}; expected one of S, I, II, III.")


def _estimate_rotor_mass_kg(geom: BladeGeometry, mat: PropellerMaterial) -> float:
    """Analytical integration of blade foil cross-sectional areas + solid hub bossing."""
    if not geom.stations:
        return max(0.012 * mat.density_kg_m3 * (geom.D_m ** 3), 1e-3)
    rs = np.array([st.r_m for st in geom.stations], dtype=float)
    areas = []
    for st in geom.stations:
        thick = np.maximum(st.y_upper - st.y_lower, 0.0)
        s_mid = 0.5 * (st.s_upper + st.s_lower)
        order = np.argsort(s_mid)
        area = float(np.trapezoid(thick[order], s_mid[order]))
        if area <= 0.0:
            area = 0.69 * st.chord_m * st.t_max_m
        areas.append(area)
    vol_blades = float(geom.Z) * float(np.trapezoid(np.asarray(areas, dtype=float), rs))
    hx = np.asarray(geom.hub_x_m, dtype=float)
    hr = np.asarray(geom.hub_r_m, dtype=float)
    if len(hx) >= 2 and float(np.ptp(hx)) > 1e-9:
        idx = np.argsort(hx)
        r_bore = 0.45 * float(np.median(hr))
        vol_hub = float(math.pi * np.trapezoid(np.maximum(hr[idx] ** 2 - r_bore ** 2, 0.0), hx[idx]))
    else:
        r_h = geom.r_hub_m
        vol_hub = math.pi * (0.78 * r_h ** 2) * (0.20 * geom.D_m)
    return max(mat.density_kg_m3 * (vol_blades + vol_hub), 1e-4)


@dataclass
class ISO484ToleranceReport:
    """Complete ISO 484-1 / ISO 484-2 manufacturing tolerance and ISO 1940-1 balance specification."""

    standard: str
    iso_class: str
    D_m: float
    R_m: float
    Z: int
    local_pitch_tol_pct: float
    local_pitch_tol_07_mm: float
    section_mean_pitch_tol_pct: float
    section_mean_pitch_tol_07_mm: float
    blade_mean_pitch_tol_pct: float
    blade_mean_pitch_tol_07_mm: float
    propeller_mean_pitch_tol_pct: float
    propeller_mean_pitch_tol_07_mm: float
    thickness_plus_pct: float
    thickness_minus_pct: float
    delta_t_plus_07_mm: float
    delta_t_minus_07_mm: float
    chord_tol_pct: float
    chord_tol_07_mm: float
    extreme_radius_tol_mm: float
    angular_spacing_tol_deg: float
    angular_spacing_arc_07_mm: float
    axial_rake_tol_mm: float
    Ra_um: float
    balance_grade_G: float
    balance_grade_label: str
    rotor_mass_kg: float
    rpm: float
    specific_unbalance_e_per_um: float
    U_per_g_mm: float
    station_tolerances: List[Dict[str, float]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _tol_mm(val_mm: float, rule_tuple: Tuple[float, float, float], is_484_1: bool, model_scale: float) -> float:
    pct, f1, f2 = rule_tuple
    floor_mm = (f1 if is_484_1 else f2 * model_scale)
    return float(max(abs(val_mm) * (pct / 100.0), floor_mm))


def evaluate_iso484_tolerances(
    geom: BladeGeometry,
    iso_class: str = AccuracyClass.S.value,
    *,
    rpm: float = 120.0,
    mass_kg: Optional[float] = None,
    material: Union[str, Mapping[str, Any], PropellerMaterial] = "Cu3_NAB",
) -> ISO484ToleranceReport:
    """Evaluate ISO 484-1 (`D > 2.50 m`) or ISO 484-2 (`0.80 <= D <= 2.50 m`, smoothly scaled for `D < 0.80 m`)
    tolerances and ISO 1940-1 static/dynamic balance limits across Accuracy Classes `S`, `I`, `II`, `III`.
    """
    cls_key = normalize_iso_class(iso_class)
    rules = _CLASS_RULES[cls_key]
    D_m = float(geom.D_m)
    R_m = 0.5 * D_m
    is_484_1 = D_m > 2.50
    if is_484_1:
        standard = "ISO 484-1"
        model_scale = 1.0
    elif D_m >= 0.80:
        standard = "ISO 484-2"
        model_scale = 1.0
    else:
        standard = "ISO 484-2 (model-scaled)"
        model_scale = max(D_m / 0.80, 1e-3)

    if geom.stations:
        xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
        pitches_mm = np.array([s.pitch_m * 1000.0 for s in geom.stations], dtype=float)
        thicks_mm = np.array([s.t_max_m * 1000.0 for s in geom.stations], dtype=float)
        chords_mm = np.array([s.chord_m * 1000.0 for s in geom.stations], dtype=float)
        p07_mm = float(np.interp(0.7, xr, pitches_mm))
        t07_mm = float(np.interp(0.7, xr, thicks_mm))
        c07_mm = float(np.interp(0.7, xr, chords_mm))
    else:
        p07_mm = 0.95 * D_m * 1000.0
        t07_mm = 0.015 * D_m * 1000.0
        c07_mm = 0.25 * D_m * 1000.0

    local_p_mm = _tol_mm(p07_mm, rules["local_pitch"], is_484_1, model_scale)
    sec_p_mm = _tol_mm(p07_mm, rules["section_mean_pitch"], is_484_1, model_scale)
    bld_p_mm = _tol_mm(p07_mm, rules["blade_mean_pitch"], is_484_1, model_scale)
    prp_p_mm = _tol_mm(p07_mm, rules["propeller_mean_pitch"], is_484_1, model_scale)

    dt_plus_07 = _tol_mm(t07_mm, rules["t_plus"], is_484_1, model_scale)
    dt_minus_07 = _tol_mm(t07_mm, rules["t_minus"], is_484_1, model_scale)
    c_tol_07 = _tol_mm(c07_mm, rules["chord"], is_484_1, model_scale)

    r_frac, r_f1, r_f2 = rules["radius_frac"]
    r_tol_mm = float(max(R_m * 1000.0 * r_frac, r_f1 if is_484_1 else r_f2 * model_scale))

    ang_deg = float(rules["angular_deg"])
    arc_07_mm = float(0.7 * R_m * 1000.0 * math.radians(ang_deg))

    rk_frac, rk_f1, rk_f2 = rules["axial_rake_frac_D"]
    rake_tol_mm = float(max(D_m * 1000.0 * rk_frac, rk_f1 if is_484_1 else rk_f2 * model_scale))

    mat = get_material(material)
    m_kg = float(mass_kg) if (mass_kg is not None and mass_kg > 0) else _estimate_rotor_mass_kg(geom, mat)
    omega = max(2.0 * math.pi * abs(float(rpm)) / 60.0, 1.0)
    G_val = float(rules["balance_G"])
    # ISO 1940-1: e_per [g*mm/kg == um] = 1000 * G [mm/s] / omega [rad/s]
    e_per_um = 1000.0 * G_val / omega
    u_per_g_mm = m_kg * e_per_um

    station_rows: List[Dict[str, float]] = []
    for st in geom.stations:
        pm = st.pitch_m * 1000.0
        tm = st.t_max_m * 1000.0
        cm = st.chord_m * 1000.0
        station_rows.append(
            {
                "r_over_R": float(st.r_over_R),
                "pitch_tol_local_mm": _tol_mm(pm, rules["local_pitch"], is_484_1, model_scale),
                "pitch_tol_section_mean_mm": _tol_mm(pm, rules["section_mean_pitch"], is_484_1, model_scale),
                "delta_t_plus_mm": _tol_mm(tm, rules["t_plus"], is_484_1, model_scale),
                "delta_t_minus_mm": _tol_mm(tm, rules["t_minus"], is_484_1, model_scale),
                "chord_tol_mm": _tol_mm(cm, rules["chord"], is_484_1, model_scale),
            }
        )

    g_str = f"G{G_val:g}"
    return ISO484ToleranceReport(
        standard=standard,
        iso_class=cls_key,
        D_m=D_m,
        R_m=R_m,
        Z=int(geom.Z),
        local_pitch_tol_pct=float(rules["local_pitch"][0]),
        local_pitch_tol_07_mm=local_p_mm,
        section_mean_pitch_tol_pct=float(rules["section_mean_pitch"][0]),
        section_mean_pitch_tol_07_mm=sec_p_mm,
        blade_mean_pitch_tol_pct=float(rules["blade_mean_pitch"][0]),
        blade_mean_pitch_tol_07_mm=bld_p_mm,
        propeller_mean_pitch_tol_pct=float(rules["propeller_mean_pitch"][0]),
        propeller_mean_pitch_tol_07_mm=prp_p_mm,
        thickness_plus_pct=float(rules["t_plus"][0]),
        thickness_minus_pct=float(rules["t_minus"][0]),
        delta_t_plus_07_mm=dt_plus_07,
        delta_t_minus_07_mm=dt_minus_07,
        chord_tol_pct=float(rules["chord"][0]),
        chord_tol_07_mm=c_tol_07,
        extreme_radius_tol_mm=r_tol_mm,
        angular_spacing_tol_deg=ang_deg,
        angular_spacing_arc_07_mm=arc_07_mm,
        axial_rake_tol_mm=rake_tol_mm,
        Ra_um=float(rules["Ra_um"]),
        balance_grade_G=G_val,
        balance_grade_label=g_str,
        rotor_mass_kg=m_kg,
        rpm=float(rpm),
        specific_unbalance_e_per_um=float(e_per_um),
        U_per_g_mm=float(u_per_g_mm),
        station_tolerances=station_rows,
    )


class BladeSurfacePatch:
    """Smooth C^2 bicubic spline representation of a blade's suction (back) and pressure (face) surfaces
    providing exact analytical spanwise/chordwise tangent vectors and outward unit normals.
    """

    def __init__(
        self,
        geom: BladeGeometry,
        blade_index: int = 0,
        n_xi_grid: int = 81,
    ) -> None:
        if len(geom.stations) < 2:
            raise ValueError("BladeGeometry must have at least 2 radial stations to build a 3D surface patch.")
        self.geom = geom
        self.blade_index = int(blade_index)
        thetas = blade_angles(geom.Z, hand=geom.hand, theta0=0.0)
        self.theta_blade = float(thetas[self.blade_index % geom.Z])

        stations_sorted = sorted(geom.stations, key=lambda s: float(s.r_over_R))
        self.r_grid = np.array([float(s.r_over_R) for s in stations_sorted], dtype=float)
        self.t_max_grid = np.array([float(s.t_max_m) for s in stations_sorted], dtype=float)
        self.xi_grid = np.linspace(0.0, 1.0, int(n_xi_grid))

        upper_pts = np.zeros((len(stations_sorted), len(self.xi_grid), 3), dtype=float)
        lower_pts = np.zeros((len(stations_sorted), len(self.xi_grid), 3), dtype=float)
        camber_pts = np.zeros((len(stations_sorted), len(self.xi_grid), 3), dtype=float)

        for i, st in enumerate(stations_sorted):
            xi_st = np.asarray(st.xi, dtype=float)
            su = CubicSpline(xi_st, np.asarray(st.s_upper, dtype=float), bc_type="not-a-knot")(self.xi_grid)
            yu = CubicSpline(xi_st, np.asarray(st.y_upper, dtype=float), bc_type="not-a-knot")(self.xi_grid)
            sl = CubicSpline(xi_st, np.asarray(st.s_lower, dtype=float), bc_type="not-a-knot")(self.xi_grid)
            yl = CubicSpline(xi_st, np.asarray(st.y_lower, dtype=float), bc_type="not-a-knot")(self.xi_grid)

            pu = section_to_3d_cylindrical(
                su, yu, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
                rake_gen_m=st.rake_gen_m, hand=geom.hand, theta_blade_rad=self.theta_blade,
                disk_center=geom.disk_center_cfd_m,
            )
            pl = section_to_3d_cylindrical(
                sl, yl, r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad,
                rake_gen_m=st.rake_gen_m, hand=geom.hand, theta_blade_rad=self.theta_blade,
                disk_center=geom.disk_center_cfd_m,
            )
            if abs(float(geom.spindle.pitch_offset_deg)) > 1e-12:
                pu = rotate_points_spindle(
                    pu, geom.spindle.pitch_offset_deg, geom.spindle,
                    hand=geom.hand, disk_center=geom.disk_center_cfd_m, blade_theta_rad=self.theta_blade,
                )
                pl = rotate_points_spindle(
                    pl, geom.spindle.pitch_offset_deg, geom.spindle,
                    hand=geom.hand, disk_center=geom.disk_center_cfd_m, blade_theta_rad=self.theta_blade,
                )
            upper_pts[i] = pu
            lower_pts[i] = pl
            camber_pts[i] = 0.5 * (pu + pl)

        self._cs_r_upper = CubicSpline(self.r_grid, upper_pts, axis=0, bc_type="not-a-knot")
        self._cs_r_lower = CubicSpline(self.r_grid, lower_pts, axis=0, bc_type="not-a-knot")
        self._cs_r_camber = CubicSpline(self.r_grid, camber_pts, axis=0, bc_type="not-a-knot")
        self._cs_tmax = CubicSpline(self.r_grid, self.t_max_grid, bc_type="not-a-knot")

    def evaluate(
        self,
        side: str,
        r_over_R: float,
        xi: Union[float, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Evaluate 3D point [m], exact analytical spanwise & chordwise tangents, and outward unit normal."""
        is_upper = str(side).strip().lower() in ("suction", "back", "suction_back", "upper")
        cs_r = self._cs_r_upper if is_upper else self._cs_r_lower

        rq = float(np.clip(r_over_R, self.r_grid[0], self.r_grid[-1]))
        xi_arr = np.atleast_1d(np.asarray(xi, dtype=float))

        # Spanwise evaluation & derivative on the fine xi grid, followed by cubic spline along xi
        curve_at_r = cs_r(rq)             # (N_xi, 3)
        dcurve_dr = cs_r(rq, 1)           # (N_xi, 3) exact dS / d(r/R)
        camber_at_r = self._cs_r_camber(rq)

        cs_xi = CubicSpline(self.xi_grid, curve_at_r, axis=0, bc_type="not-a-knot")
        cs_dr_xi = CubicSpline(self.xi_grid, dcurve_dr, axis=0, bc_type="not-a-knot")
        cs_cam_xi = CubicSpline(self.xi_grid, camber_at_r, axis=0, bc_type="not-a-knot")

        pts = cs_xi(xi_arr)               # (M, 3)
        t_xi = cs_xi(xi_arr, 1)           # (M, 3) exact dS / dxi
        t_r = cs_dr_xi(xi_arr)            # (M, 3) exact dS / d(r/R)
        pts_cam = cs_cam_xi(xi_arr)       # (M, 3)

        # Cross product of surface tangents -> exact surface normal orthogonal to BOTH t_xi and t_r!
        n_raw = np.cross(t_xi, t_r)
        n_norm = np.linalg.norm(n_raw, axis=-1, keepdims=True)
        n_unit = n_raw / np.maximum(n_norm, 1e-15)

        # Orient outward from blade interior (camber mid-surface) into fluid!
        # Near extreme LE/TE where pts - pts_cam -> 0, use mid-chord reference sign across the section
        mid_pt = cs_xi(0.45)
        mid_cam = cs_cam_xi(0.45)
        mid_n = np.cross(cs_xi(0.45, 1), cs_dr_xi(0.45))
        ref_sign = 1.0 if float(np.dot(mid_n, mid_pt - mid_cam)) >= 0.0 else -1.0

        out_vec = pts - pts_cam
        out_mag = np.linalg.norm(out_vec, axis=-1)
        dot_local = np.einsum("ij,ij->i", n_unit, out_vec)
        signs = np.where(out_mag > 1e-6, np.where(dot_local >= 0.0, 1.0, -1.0), ref_sign)
        n_unit = n_unit * signs[:, None]

        t_xi_unit = t_xi / np.maximum(np.linalg.norm(t_xi, axis=-1, keepdims=True), 1e-15)
        t_r_unit = t_r / np.maximum(np.linalg.norm(t_r, axis=-1, keepdims=True), 1e-15)

        return {
            "pts_m": pts,
            "normals": n_unit,
            "tangent_xi": t_xi_unit,
            "tangent_r": t_r_unit,
            "t_max_m": float(max(self._cs_tmax(rq), 1e-6)),
        }


def generate_cmm_inspection_table(
    geom: BladeGeometry,
    iso_class: str = AccuracyClass.S.value,
    *,
    radial_stations: Optional[Sequence[float]] = None,
    chord_xis: Optional[Sequence[float]] = None,
    blade_index: int = 0,
    csv_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Generate a 3D Coordinate Measuring Machine (CMM) inspection point-normal table on the blade surface.

    Returns rows with ``(station_r_R, side, xi, x_mm, y_mm, z_mm, nx, ny, nz, tol_plus_mm, tol_minus_mm)``
    plus unit surface tangents ``(tx_xi, ty_xi, tz_xi, tx_r, ty_r, tz_r)`` for exact orthogonality verification.
    """
    cls_key = normalize_iso_class(iso_class)
    rules = _CLASS_RULES[cls_key]
    D_m = float(geom.D_m)
    is_484_1 = D_m > 2.50
    model_scale = 1.0 if D_m >= 0.80 else max(D_m / 0.80, 1e-3)

    patch = BladeSurfacePatch(geom, blade_index=blade_index)

    if radial_stations is None:
        r_min = float(patch.r_grid[0])
        r_max = float(patch.r_grid[-1])
        std_r = [r for r in (0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95) if r_min <= r <= r_max]
        radial_list = std_r if len(std_r) >= 4 else np.linspace(r_min + 0.02, r_max - 0.02, 7).tolist()
    else:
        radial_list = [float(r) for r in radial_stations]

    if chord_xis is None:
        xi_arr = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95], dtype=float)
    else:
        xi_arr = np.asarray(chord_xis, dtype=float)

    rows: List[Dict[str, Any]] = []
    for rq in radial_list:
        for side in ("suction_back", "pressure_face"):
            ev = patch.evaluate(side, rq, xi_arr)
            t_mm = ev["t_max_m"] * 1000.0
            # Half-thickness profile envelope per side: 0.5 * section thickness tolerance
            tol_plus = 0.5 * _tol_mm(t_mm, rules["t_plus"], is_484_1, model_scale)
            tol_minus = 0.5 * _tol_mm(t_mm, rules["t_minus"], is_484_1, model_scale)
            pts_mm = ev["pts_m"] * 1000.0
            nrm = ev["normals"]
            txi = ev["tangent_xi"]
            tr = ev["tangent_r"]

            for j, xv in enumerate(xi_arr):
                rows.append(
                    {
                        "station_r_R": float(rq),
                        "side": side,
                        "xi": float(xv),
                        "x_mm": float(pts_mm[j, 0]),
                        "y_mm": float(pts_mm[j, 1]),
                        "z_mm": float(pts_mm[j, 2]),
                        "nx": float(nrm[j, 0]),
                        "ny": float(nrm[j, 1]),
                        "nz": float(nrm[j, 2]),
                        "tol_plus_mm": float(tol_plus),
                        "tol_minus_mm": float(-abs(tol_minus)),
                        "tx_xi": float(txi[j, 0]),
                        "ty_xi": float(txi[j, 1]),
                        "tz_xi": float(txi[j, 2]),
                        "tx_r": float(tr[j, 0]),
                        "ty_r": float(tr[j, 1]),
                        "tz_r": float(tr[j, 2]),
                    }
                )

    if csv_path is not None:
        export_cmm_csv(rows, csv_path)
    return rows


def export_cmm_csv(rows: Sequence[Mapping[str, Any]], csv_path: Union[str, Path]) -> Path:
    """Export CMM inspection point-normal rows to CSV."""
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "station_r_R",
        "side",
        "xi",
        "x_mm",
        "y_mm",
        "z_mm",
        "nx",
        "ny",
        "nz",
        "tol_plus_mm",
        "tol_minus_mm",
    ]
    with p.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return p
