"""License-free chordwise and spanwise Cp / Cf audit for structured P4119 fields.

Reads saved single-partition Fluent .cas.h5, .dat.h5 and .json checkpoints in
read-only mode without launching Fluent or writing sidecars next to historical
archives. Reuses face-area and field readers from hullres.blade.benchmark_checkpoint
and radial-band definitions from hullres.blade.blade_bands, and compares blade
surface pressure and skin-friction distributions directly against 3D Morino BEM
(hullres.blade.bem3d).

Usage from MaritimeStudio:
    python tools/p4119_surface_audit.py
    python tools/p4119_surface_audit.py --stem C:/path/to/case/label
    python tools/p4119_surface_audit.py --output C:/path/to/validation45/surface_audit.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hullres.blade.bem3d import _relative_inflow_velocity, solve_steady_bem3d
from hullres.blade.benchmark_checkpoint import _face_values, _wall_area, digest
from hullres.blade.blade_bands import BAND_LIMITS, inspect_blade_bands
from hullres.blade.p4119_reference import (
    D_M,
    OPEN_WATER,
    R_M,
    SHAFT_RPS,
    build_dtmb_p4119,
    station_data,
)
from hullres.blade.spec import OperatingCondition

CHORD_BINS: tuple[tuple[float, float, str], ...] = (
    (0.00, 0.25, "LE_0.00_0.25"),
    (0.25, 0.78, "Mid_0.25_0.78"),
    (0.78, 1.01, "Aft_0.78_1.00"),
)
SECTION_STATIONS: tuple[tuple[float, float, float], ...] = (
    (0.30, 0.28, 0.32),
    (0.50, 0.48, 0.52),
    (0.70, 0.68, 0.72),
    (0.85, 0.83, 0.87),
    (0.95, 0.935, 0.965),
)
PROFILE_EDGES: tuple[float, ...] = (
    0.00,
    0.025,
    0.05,
    0.10,
    0.15,
    0.25,
    0.40,
    0.60,
    0.78,
    0.85,
    0.90,
    0.95,
    0.98,
    1.001,
)


def _reference_row(j_val: float) -> dict[str, float] | None:
    matches = OPEN_WATER[np.isclose(OPEN_WATER[:, 0], j_val, atol=1e-4)]
    if not len(matches):
        return None
    row = matches[0]
    scale = 998.2 * (SHAFT_RPS**2) * (D_M**4)
    return {
        "J": float(row[0]),
        "KT": float(row[1]),
        "10KQ": float(row[2]),
        "eta_0": float(row[3]),
        "thrust_N": float(row[1] * scale),
        "torque_Nm": float((row[2] / 10.0) * scale * D_M),
    }


def solve_bem_reference(
    j_val: float,
    *,
    rho: float = 998.2,
    mu: float = 0.001003,
    n_rad: int = 24,
    n_chord_half: int = 36,
    roughness_kp_m: float = 0.0,
) -> dict[str, Any]:
    """Run 3D Morino BEM at matched open-water J and partition chordwise/spanwise loads."""
    geom = build_dtmb_p4119()
    cond = OperatingCondition(
        name=f"P4119_J{j_val:.3f}",
        ship_speed_ms=float(j_val) * SHAFT_RPS * D_M,
        thrust_req_N=30.0,
        shaft_rpm=SHAFT_RPS * 60.0,
        wake_fraction_eff=0.0,
        thrust_deduction=0.0,
        rho=rho,
        mu=mu,
    )
    sol = solve_steady_bem3d(
        geom,
        cond,
        wake=None,
        n_rad=n_rad,
        n_chord_half=n_chord_half,
        include_hub=True,
        roughness_kp_m=roughness_kp_m,
    )
    mesh = sol.mesh
    nr = mesh.n_rad
    nch = mesh.n_chord_half
    nw = 2 * nch
    nb = mesh.n_blade_panels
    copies = int(geom.Z)

    vin = _relative_inflow_velocity(
        mesh.centers[:nb],
        cond,
        sol.omega_rad_s,
        geom.hand,
        mesh.disk_center_cfd_m,
        wake=None,
        R_m=R_M,
        steady_circumferential_mean=True,
    ).reshape(nr, nw, 3)
    vin_sq = np.einsum("ijd,ijd->ij", vin, vin)
    vtan_sq = np.einsum("ijd,ijd->ij", sol.v_tan_blade, sol.v_tan_blade)
    dp = 0.5 * rho * (vin_sq - vtan_sq)

    nrm = mesh.normals[:nb].reshape(nr, nw, 3)
    areas = mesh.areas[:nb].reshape(nr, nw)
    # Outward blade normal into fluid matches Fluent blade_wall area_vector convention:
    # force of blade on water along +X equals reaction thrust on blade along -X.
    fp_x = copies * dp * nrm[:, :, 0] * areas
    ftot_x = -copies * sol.panel_forces_blade_cfd.reshape(nr, nw, 3)[:, :, 0]
    fvisc_x = ftot_x - fp_x

    xi_c = mesh.xi_wrap_centers
    xi_grid = np.broadcast_to(xi_c[None, :], (nr, nw))
    is_lower = np.zeros((nr, nw), dtype=bool)
    is_lower[:, :nch] = True
    is_upper = ~is_lower

    scale = rho * (SHAFT_RPS**2) * (D_M**4)
    chord_rows = []
    for x0, x1, label in CHORD_BINS:
        mb = (xi_grid >= x0) & (xi_grid < x1)
        ms = mb & is_upper
        mp = mb & is_lower
        chord_rows.append(
            {
                "region": label,
                "x_min_over_c": x0,
                "x_max_over_c": min(x1, 1.0),
                "pressure_N": float(fp_x[mb].sum()),
                "suction_pressure_N": float(fp_x[ms].sum()),
                "pressure_side_pressure_N": float(fp_x[mp].sum()),
                "viscous_plus_le_N": float(fvisc_x[mb].sum()),
                "thrust_N": float(ftot_x[mb].sum()),
            }
        )

    # Interpolate BEM radial dTp/d(r/R) and dTv/d(r/R) onto BAND_LIMITS for 1-to-1 band comparison
    dr_over_R = np.diff(mesh.r_edges_m) / R_M
    dtp_drr = fp_x.sum(axis=1) / dr_over_R
    dtv_drr = fvisc_x.sum(axis=1) / dr_over_R
    r_bem = sol.r_over_R
    radial_rows = []
    for r0, r1 in zip(BAND_LIMITS[:-1], BAND_LIMITS[1:], strict=True):
        rq = np.linspace(r0, r1, 17)
        tp_band = float(np.trapezoid(np.interp(rq, r_bem, dtp_drr), rq))
        tv_band = float(np.trapezoid(np.interp(rq, r_bem, dtv_drr), rq))
        radial_rows.append(
            {
                "r_min_over_R": r0,
                "r_max_over_R": r1,
                "pressure_N": tp_band,
                "shear_N": tv_band,
                "thrust_N": tp_band + tv_band,
            }
        )

    sections = {}
    xi_up = xi_c[nch:]
    xi_lo = xi_c[:nch][::-1]
    for r_nom, _, _ in SECTION_STATIONS:
        ir = int(np.argmin(np.abs(r_bem - r_nom)))
        sections[f"{r_nom:.2f}"] = {
            "r_over_R_actual": float(r_bem[ir]),
            "xi_suction": xi_up.tolist(),
            "cp_suction": sol.cp_blade[ir, nch:].tolist(),
            "xi_pressure": xi_lo.tolist(),
            "cp_pressure": sol.cp_blade[ir, :nch][::-1].tolist(),
        }

    return {
        "J": float(j_val),
        "n_rad": nr,
        "n_chord_half": nch,
        "roughness_kp_m": roughness_kp_m,
        "KT": float(sol.KT),
        "KT_pressure": float(sol.KT_pressure),
        "KT_viscous": float(sol.KT_viscous),
        "10KQ": float(sol.KQ10),
        "eta_0": float(sol.eta_0),
        "thrust_N": float(sol.T_N),
        "pressure_raw_panel_N": float(fp_x.sum()),
        "pressure_with_polhamus_N": float(sol.KT_pressure * scale),
        "viscous_N": float(sol.KT_viscous * scale),
        "torque_Nm": float(sol.Q_Nm),
        "suction_pressure_N": float(fp_x[is_upper].sum()),
        "pressure_side_pressure_N": float(fp_x[is_lower].sum()),
        "chord_regions": chord_rows,
        "radial_bands_interpolated": radial_rows,
        "sections": sections,
    }


def audit_checkpoint(stem: Path, *, bem_cache: dict[float, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Extract chordwise/spanwise Cp, Cf, approach turbulence decay, and BEM comparison for one saved stem."""
    stem = Path(stem)
    cas_path = stem.with_suffix(".cas.h5")
    dat_path = stem.with_suffix(".dat.h5")
    json_path = stem.with_suffix(".json")
    run = json.loads(json_path.read_text(encoding="utf-8"))
    rig = run["grid"]["domain"]["rig"]
    j_key = next(reversed(run["history"]))
    j_val = float(j_key)
    history_rows = run["history"][j_key]
    last = history_rows[-1]
    copies = int(run.get("sector_multiplier", 1))
    rho = float(rig["rho"])
    mu = float(rig["mu"])
    rps = float(rig["rps"])
    diameter = float(rig["diameter"])
    va = j_val * rps * diameter
    scale = rho * (rps**2) * (diameter**4)

    # Trailing 4-sample qualification average (matching STRUCTURED_VALIDATION.md)
    tail4 = history_rows[-4:] if len(history_rows) >= 4 else history_rows
    mean_thrust_4 = float(np.mean([r["loads"]["thrust_blade"] for r in tail4]))
    mean_torque_4 = float(np.mean([r["loads"]["torque_blade"] for r in tail4]))
    kt_4 = mean_thrust_4 / scale
    kq10_4 = 10.0 * mean_torque_4 / (scale * diameter)
    eta_4 = j_val * kt_4 * 10.0 / (2.0 * math.pi * kq10_4)

    bands_report = inspect_blade_bands(stem)

    with h5py.File(cas_path, "r") as f, h5py.File(dat_path, "r") as h:
        mesh = f["meshes/1"]
        (xyz_ds,) = mesh["nodes/coords"].values()
        (faces,) = mesh["faces/nodes"].values()
        xyz = xyz_ds[:]
        fields = h["results/1/phase-1/faces"]
        top = mesh["faces/zoneTopology"]
        names = top["name"][0].decode().split(";")

        def zone_range(zname: str) -> tuple[int, int]:
            zidx = names.index(zname)
            return int(top["minId"][zidx]), int(top["maxId"][zidx])

        # Boundary reference pressures and approach turbulence decay
        boundary_p = {}
        for bname in ("inflow", "outflow", "outer_slip"):
            blo, bhi = zone_range(bname)
            _, barea = _wall_area(xyz, faces, blo, bhi)
            bp = _face_values(fields, "SV_P", blo, bhi)
            boundary_p[bname] = float(np.average(bp, weights=barea))
        p_inf = boundary_p["inflow"]

        in_lo, in_hi = zone_range("inflow")
        _, in_area = _wall_area(xyz, faces, in_lo, in_hi)
        k_in = float(np.average(_face_values(fields, "SV_K", in_lo, in_hi), weights=in_area))
        has_o = "SV_O" in fields
        o_in = float(np.average(_face_values(fields, "SV_O", in_lo, in_hi), weights=in_area)) if has_o else None

        pm_lo, pm_hi = zone_range("periodic_minus")
        pm_centers, pm_area = _wall_area(xyz, faces, pm_lo, pm_hi)
        k_pm = _face_values(fields, "SV_K", pm_lo, pm_hi)
        o_pm = _face_values(fields, "SV_O", pm_lo, pm_hi) if has_o else None
        r_pm = np.hypot(pm_centers[:, 1], pm_centers[:, 2]) / R_M
        x_pm = pm_centers[:, 0] / diameter
        approach_profile = []
        for x_station in (-3.5, -2.0, -1.0, -0.5, -0.2):
            m_st = (np.abs(x_pm - x_station) < 0.12) & (r_pm >= 0.30) & (r_pm <= 1.00)
            if m_st.any():
                k_loc = float(np.average(k_pm[m_st], weights=pm_area[m_st]))
                ti_loc = 100.0 * math.sqrt(max(2.0 / 3.0 * k_loc, 0.0)) / max(va, 1e-9)
                o_loc = float(np.average(o_pm[m_st], weights=pm_area[m_st])) if o_pm is not None else None
                mut_ratio = (rho * k_loc / max(o_loc, 1e-12) / mu) if o_loc else None
                approach_profile.append(
                    {
                        "x_over_D": x_station,
                        "k_m2_s2": k_loc,
                        "TI_over_VA_pct": ti_loc,
                        "omega_1_s": o_loc,
                        "mut_over_mu_est": mut_ratio,
                    }
                )

        # Blade surface extraction
        blo, bhi = zone_range("blade_wall")
        centers, areas, area_vecs = _wall_area(xyz, faces, blo, bhi, vectors=True, moment_centers=True)
        p_raw = _face_values(fields, "SV_P", blo, bhi)
        shear = _face_values(fields, "SV_WALL_SHEAR", blo, bhi)
        yplus = _face_values(fields, "SV_WALL_YPLUS_UTAU", blo, bhi)

    # Isometric cylindrical section coordinates (r/R, x/c, y_sec/c)
    r_m = np.hypot(centers[:, 1], centers[:, 2])
    r_rel = np.clip(r_m / R_M, 0.2, 0.999999)
    theta = np.arctan2(centers[:, 1], centers[:, 2])
    st = station_data(r_rel)
    c_m = np.maximum(st["c_over_D"] * diameter, 1e-9)
    phi = np.arctan(st["P_over_D"] / (np.pi * r_rel))
    u_m = -r_m * theta
    s_m = centers[:, 0] * np.sin(phi) + u_m * np.cos(phi)
    y_m = -centers[:, 0] * np.cos(phi) + u_m * np.sin(phi)
    xi = 0.5 + s_m / c_m
    y_over_c = y_m / c_m

    e_u = np.column_stack([np.zeros_like(theta), -np.cos(theta), np.sin(theta)])
    e_x = np.column_stack([np.ones_like(theta), np.zeros_like(theta), np.zeros_like(theta)])
    e_s = np.sin(phi)[:, None] * e_x + np.cos(phi)[:, None] * e_u
    e_y = -np.cos(phi)[:, None] * e_x + np.sin(phi)[:, None] * e_u

    n_unit = area_vecs / areas[:, None]
    n_dot_s = np.einsum("ij,ij->i", n_unit, e_s)
    n_dot_y = np.einsum("ij,ij->i", n_unit, e_y)

    is_te = (xi > 0.995) & (n_dot_s > 0.80)
    is_suction = (~is_te) & (n_dot_y >= 0.0)
    is_pressure = (~is_te) & (n_dot_y < 0.0)

    p_rel = p_raw - p_inf
    q_rel = 0.5 * rho * (va**2 + (2.0 * math.pi * rps * r_m) ** 2)
    cp = p_rel / q_rel
    tau_vec = shear / areas[:, None]
    tau_s = np.einsum("ij,ij->i", tau_vec, e_s)  # wall-on-fluid force: negative opposes +e_s flow; positive = reversed boundary layer!
    cf = np.linalg.norm(tau_vec, axis=1) / q_rel

    fp_x = copies * p_rel * area_vecs[:, 0]
    fs_x = copies * shear[:, 0]

    # Exact conservation check against raw gauge integral and final monitor
    fp_x_raw_total = float(copies * np.dot(p_raw, area_vecs[:, 0]))
    if not math.isclose(float(fp_x.sum()), fp_x_raw_total, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"p_inf subtraction altered closed blade pressure thrust: {fp_x.sum()} vs {fp_x_raw_total}")
    if not math.isclose(float((fp_x + fs_x).sum()), last["loads"]["thrust_blade"], rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("Surface audit thrust does not match final blade monitor")

    def part_summary(mask: np.ndarray) -> dict[str, Any]:
        w = areas[mask]
        return {
            "faces": int(mask.sum()),
            "area_m2": float(copies * w.sum()),
            "pressure_N": float(fp_x[mask].sum()),
            "shear_N": float(fs_x[mask].sum()),
            "thrust_N": float((fp_x[mask] + fs_x[mask]).sum()),
            "mean_Cp": float(np.average(cp[mask], weights=w)) if mask.any() else None,
            "mean_Cf": float(np.average(cf[mask], weights=w)) if mask.any() else None,
            "mean_yplus": float(np.average(yplus[mask], weights=w)) if mask.any() else None,
            "max_yplus": float(yplus[mask].max()) if mask.any() else None,
        }

    # Aft suction-side reverse-flow / separation check (x/c in [0.85, 0.99], r/R in [0.30, 0.95])
    aft_suc = is_suction & (xi >= 0.85) & (xi <= 0.99) & (r_rel >= 0.30) & (r_rel <= 0.95)
    rev_suc = aft_suc & (tau_s > 0.0)
    aft_sep_area_pct = float(100.0 * areas[rev_suc].sum() / max(areas[aft_suc].sum(), 1e-12))

    # Chordwise regions
    if bem_cache is not None and round(j_val, 3) in bem_cache:
        bem = bem_cache[round(j_val, 3)]
    else:
        bem = solve_bem_reference(j_val, rho=rho, mu=mu)
        if bem_cache is not None:
            bem_cache[round(j_val, 3)] = bem

    chord_rows = []
    for (x0, x1, label), bem_row in zip(CHORD_BINS, bem["chord_regions"], strict=True):
        mb = (~is_te) & (xi >= (-0.01 if x0 == 0.0 else x0)) & (xi < x1)
        ms = mb & is_suction
        mp = mb & is_pressure
        tp_c = float(fp_x[mb].sum())
        ts_c = float(fs_x[mb].sum())
        chord_rows.append(
            {
                "region": label,
                "faces": int(mb.sum()),
                "area_m2": float(copies * areas[mb].sum()),
                "pressure_N": tp_c,
                "suction_pressure_N": float(fp_x[ms].sum()),
                "pressure_side_pressure_N": float(fp_x[mp].sum()),
                "shear_N": ts_c,
                "thrust_N": tp_c + ts_c,
                "bem_pressure_N": bem_row["pressure_N"],
                "delta_pressure_vs_bem_N": tp_c - bem_row["pressure_N"],
            }
        )
    te_tp = float(fp_x[is_te].sum())
    te_ts = float(fs_x[is_te].sum())
    chord_rows.append(
        {
            "region": "TE_blunt_cap",
            "faces": int(is_te.sum()),
            "area_m2": float(copies * areas[is_te].sum()),
            "pressure_N": te_tp,
            "suction_pressure_N": 0.0,
            "pressure_side_pressure_N": 0.0,
            "shear_N": te_ts,
            "thrust_N": te_tp + te_ts,
            "bem_pressure_N": 0.0,
            "delta_pressure_vs_bem_N": te_tp,
        }
    )

    # Radial bands comparison against BEM3D
    radial_rows = []
    for band_cfd, band_bem in zip(bands_report["bands"], bem["radial_bands_interpolated"], strict=True):
        dr = band_cfd["r_max_over_R"] - band_cfd["r_min_over_R"]
        radial_rows.append(
            {
                "r_min_over_R": band_cfd["r_min_over_R"],
                "r_max_over_R": band_cfd["r_max_over_R"],
                "cfd_pressure_N": band_cfd["pressure_N"],
                "cfd_shear_N": band_cfd["shear_N"],
                "cfd_thrust_N": band_cfd["thrust_N"],
                "bem_pressure_N": band_bem["pressure_N"],
                "bem_shear_N": band_bem["shear_N"],
                "bem_thrust_N": band_bem["thrust_N"],
                "delta_pressure_vs_bem_N": band_cfd["pressure_N"] - band_bem["pressure_N"],
                "delta_thrust_vs_bem_N": band_cfd["thrust_N"] - band_bem["thrust_N"],
                "cfd_dTp_drr_N": band_cfd["pressure_N"] / dr,
                "bem_dTp_drr_N": band_bem["pressure_N"] / dr,
            }
        )

    # Sectional chordwise Cp & Cf profiles + Birnbaum-Glauert circulation-mode fit at 0.70R
    sections = {}
    birnbaum_fit_07R = None
    for r_nom, r_lo, r_hi in SECTION_STATIONS:
        band = (r_rel >= r_lo) & (r_rel <= r_hi)
        bem_sec = bem["sections"][f"{r_nom:.2f}"]
        xi_bu = np.asarray(bem_sec["xi_suction"], dtype=float)
        cp_bu = np.asarray(bem_sec["cp_suction"], dtype=float)
        xi_bl = np.asarray(bem_sec["xi_pressure"], dtype=float)
        cp_bl = np.asarray(bem_sec["cp_pressure"], dtype=float)
        bins_out = []
        fit_x, fit_y = [], []
        for a0, a1 in zip(PROFILE_EDGES[:-1], PROFILE_EDGES[1:]):
            ms = band & is_suction & (xi >= (-0.01 if a0 == 0.0 else a0)) & (xi < a1)
            mp = band & is_pressure & (xi >= (-0.01 if a0 == 0.0 else a0)) & (xi < a1)
            if not (ms.any() and mp.any()):
                continue
            xm = 0.5 * (float(np.average(xi[ms], weights=areas[ms])) + float(np.average(xi[mp], weights=areas[mp])))
            cps_c = float(np.average(cp[ms], weights=areas[ms]))
            cpp_c = float(np.average(cp[mp], weights=areas[mp]))
            cfs_c = float(np.average(cf[ms], weights=areas[ms]))
            cfp_c = float(np.average(cf[mp], weights=areas[mp]))
            taus_s = float(np.average(tau_s[ms], weights=areas[ms]))
            taus_p = float(np.average(tau_s[mp], weights=areas[mp]))
            cps_b = float(np.interp(xm, xi_bu, cp_bu))
            cpp_b = float(np.interp(xm, xi_bl, cp_bl))
            dcp_c = cpp_c - cps_c
            dcp_b = cpp_b - cps_b
            ddcp = dcp_c - dcp_b
            if abs(r_nom - 0.70) < 1e-6 and 0.05 <= xm <= 0.78:
                fit_x.append(math.sqrt(max(1.0 - xm, 0.0) / max(xm, 1e-6)))
                fit_y.append(ddcp)
            bins_out.append(
                {
                    "x_min_over_c": a0,
                    "x_max_over_c": min(a1, 1.0),
                    "x_mid_over_c": xm,
                    "Cp_suction_cfd": cps_c,
                    "Cp_suction_bem": cps_b,
                    "Cp_pressure_cfd": cpp_c,
                    "Cp_pressure_bem": cpp_b,
                    "dCp_cfd": dcp_c,
                    "dCp_bem": dcp_b,
                    "delta_dCp_cfd_minus_bem": ddcp,
                    "Cf_suction_cfd": cfs_c,
                    "Cf_pressure_cfd": cfp_c,
                    "tau_s_suction_Pa": taus_s,
                    "tau_s_pressure_Pa": taus_p,
                }
            )
        mte = band & is_te
        te_cp = float(np.average(cp[mte], weights=areas[mte])) if mte.any() else None
        sections[f"{r_nom:.2f}"] = {"bins": bins_out, "te_blunt_Cp": te_cp}
        if abs(r_nom - 0.70) < 1e-6 and len(fit_x) >= 3:
            fx = np.asarray(fit_x)
            fy = np.asarray(fit_y)
            slope = float(np.dot(fx, fy) / np.dot(fx, fx))  # ddCp ~ slope * sqrt((1-x)/x), slope = 4 * d_alpha_rad
            ss_res = float(np.sum((fy - slope * fx) ** 2))
            ss_tot = float(np.sum((fy - np.mean(fy)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            birnbaum_fit_07R = {
                "mode_coeff_ddCp": slope,
                "effective_incidence_shift_deg": math.degrees(slope / 4.0),
                "r2_over_0.05_0.78": r2,
            }

    ref = _reference_row(j_val)
    ti_in_pct = 100.0 * math.sqrt(max(2.0 / 3.0 * k_in, 0.0)) / max(va, 1e-9)

    return {
        "stem": str(stem),
        "folder": stem.parent.name,
        "label": stem.name,
        "J": j_val,
        "solver_iteration": int(last["solver_iteration"]),
        "cells": int(run["cells"]),
        "transition_model": run.get("transition_model"),
        "grid_sha256": run["grid"]["sha256"],
        "case_sha256": digest(cas_path),
        "data_sha256": digest(dat_path),
        "history_sha256": digest(json_path),
        "trailing_4_sample_mean": {
            "KT": kt_4,
            "10KQ": kq10_4,
            "eta_0": eta_4,
            "thrust_N": mean_thrust_4,
            "torque_Nm": mean_torque_4,
            "KT_error_pct": (100.0 * (kt_4 - ref["KT"]) / ref["KT"]) if ref else None,
            "10KQ_error_pct": (100.0 * (kq10_4 - ref["10KQ"]) / ref["10KQ"]) if ref else None,
            "eta_0_error_pct": (100.0 * (eta_4 - ref["eta_0"]) / ref["eta_0"]) if ref else None,
        },
        "final_field_loads": {
            "KT": float(bands_report["KT"]),
            "KT_pressure": float(bands_report["KT_pressure"]),
            "KT_shear": float(bands_report["KT_shear"]),
            "10KQ": float(bands_report["10KQ"]),
            "pressure_N": float(bands_report["pressure_N"]),
            "shear_N": float(bands_report["shear_N"]),
            "thrust_N": float(bands_report["thrust_N"]),
            "torque_Nm": float(bands_report["torque_Nm"]),
            "deficit_vs_efd_N": (float(bands_report["thrust_N"]) - ref["thrust_N"]) if ref else None,
            "pressure_minus_efd_total_N": (float(bands_report["pressure_N"]) - ref["thrust_N"]) if ref else None,
        },
        "reference_efd": ref,
        "boundary_mean_pressure_Pa": boundary_p,
        "p_inf_Pa": p_inf,
        "approach_turbulence": {
            "inflow_k_m2_s2": k_in,
            "inflow_omega_1_s": o_in,
            "inflow_TI_over_VA_pct": ti_in_pct,
            "axial_decay_profile": approach_profile,
        },
        "surface_partitions": {
            "whole_blade": part_summary(np.ones(len(areas), dtype=bool)),
            "suction_side": part_summary(is_suction),
            "pressure_side": part_summary(is_pressure),
            "te_blunt_cap": part_summary(is_te),
            "aft_suction_reverse_shear_area_pct_0.85_0.99": aft_sep_area_pct,
        },
        "birnbaum_circulation_fit_07R": birnbaum_fit_07R,
        "chord_regions": chord_rows,
        "radial_bands": radial_rows,
        "sections": sections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saved",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", "")) / "hullres" / "validation44",
        help="Read-only validation44 archive directory (ignored if --stem is given).",
    )
    parser.add_argument("--stem", type=Path, nargs="*", help="Explicit checkpoint stem(s) without extension.")
    parser.add_argument("--output", type=Path, help="Optional JSON output file (outside validation44).")
    args = parser.parse_args()

    if args.output is not None:
        resolved_out = args.output.resolve()
        for protected in ("validation42", "validation43", "validation44", "validation45", "validation46"):
            if protected in [p.name.lower() for p in resolved_out.parents]:
                raise ValueError(f"Refusing to write inside protected archive {protected}: {resolved_out}")

    if args.stem:
        stems = [Path(s) for s in args.stem]
    else:
        base = args.saved
        stems = [
            base / "p-structured-coarse" / "transport",
            base / "p-structured-medium" / "transport",
            base / "p-structured-fine" / "transport",
            base / "p-structured-fine" / "structured-J0833",
        ]

    bem_cache: dict[float, dict[str, Any]] = {}
    cases = [audit_checkpoint(s, bem_cache=bem_cache) for s in stems]
    payload = {
        "study": "P4119 chordwise and spanwise Cp/Cf surface audit",
        "bem3d_baselines": {f"{j:.3f}": v for j, v in bem_cache.items()},
        "cases": cases,
    }

    for c in cases:
        fl = c["final_field_loads"]
        t4 = c["trailing_4_sample_mean"]
        sp = c["surface_partitions"]
        at = c["approach_turbulence"]
        ti_disk = at["axial_decay_profile"][-1]["TI_over_VA_pct"] if at["axial_decay_profile"] else None
        bf = c["birnbaum_circulation_fit_07R"]
        print(
            f"[{c['folder']}/{c['label']}] J={c['J']:.3f} iter={c['solver_iteration']} cells={c['cells']:,} "
            f"KT(4-avg)={t4['KT']:.6f} ({t4['KT_error_pct']:+.3f}%) 10KQ={t4['10KQ']:.6f} ({t4['10KQ_error_pct']:+.3f}%)"
        )
        print(
            f"  Final loads: Tp={fl['pressure_N']:+.4f} N, Ts={fl['shear_N']:+.4f} N, T={fl['thrust_N']:+.4f} N "
            f"(EFD deficit={fl['deficit_vs_efd_N']:+.4f} N) | TE_blunt={sp['te_blunt_cap']['pressure_N']:+.4f} N"
        )
        print(
            f"  Turbulence: TI_in={at['inflow_TI_over_VA_pct']:.3f}% -> TI(-0.2D)={ti_disk:.4f}% | "
            f"Aft suction reverse-shear area (0.85..0.99c)={sp['aft_suction_reverse_shear_area_pct_0.85_0.99']:.2f}%"
        )
        if bf:
            print(
                f"  0.70R Birnbaum circulation-deficit fit: d(alpha_eff)={bf['effective_incidence_shift_deg']:+.4f} deg "
                f"(R^2={bf['r2_over_0.05_0.78']:.4f})"
            )
        for cr in c["chord_regions"]:
            print(
                f"    {cr['region']:16s}: Tp={cr['pressure_N']:+8.4f} N (BEM={cr['bem_pressure_N']:+8.4f} N, "
                f"dTp={cr['delta_pressure_vs_bem_N']:+8.4f} N), Ts={cr['shear_N']:+7.4f} N"
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved JSON audit to {args.output}")


if __name__ == "__main__":
    main()
