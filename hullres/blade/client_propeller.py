"""
client_propeller.py — Systematic 4-Way Client Propeller Import, Geometry Reconstruction & Full Multi-Physics Evaluation.

Allows naval architects and commercial teams to input an existing client propeller design in any industry format:
1. ``cad``           — 3D Propeller CAD (``.step`` / ``.stp`` / ``.iges`` / ``.igs`` / ``.stl`` / ``.obj``, single blade or full rotor)
2. ``offsets``       — ITTC / ISO 484 Radial Geometry Offsets Table (``.csv`` / ``.xlsx`` / ``.pff``)
3. ``specs``         — Principal Drawing Box Particulars (``Z, D, d_h/D, P/D, AE/A0, Skew, Rake, RPM, Hand, Foil``)
4. ``openwater_csv`` — Experimental / Vendor Open-Water Curve (``.csv`` with ``J, KT, KQ``)

Reconstructs a manifold ``BladeGeometry``, preserves exact imported STEP geometry when provided, and runs the full
fixed-geometry certification chain (3D Morino Steady & Unsteady BEM, 360-deg Sheet Cavitation & Erosion ERI,
ISO 20283-5 Hull Pressure Pulses, 1/3-Octave URN, DNV/ABS Scantlings, 3D Tet10 Solid FEM, Campbell Diagram,
ISO 484 Tolerances, STEP/IGES/OpenUSD CAD, and PDF/HTML Dossier) without mutating the client's blade geometry,
making it immediately ready for PyFluent 3D Open-Water MRF, Behind-Hull 3D MRF VOF, and Head-to-Head Benchmarking.
"""

from __future__ import annotations

import copy
import csv
import math
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

from .. import propeller as pr
from . import (
    acoustics,
    bem3d,
    benchmarks,
    bollard as bollard_mod,
    cad,
    cavitation_urn,
    dossier,
    fspline,
    hub,
    implicit_fidget,
    iso484,
    lifting_line,
    nozzle_esd,
    radial_nurbs,
    rudder as rudder_mod,
    strength,
    wake_scaling,
)
from .spec import (
    BladeDesignResult,
    BladeDesignSpec,
    BladeGeometry,
    OperatingCondition,
    PropulsorKind,
    RadialStation,
    SpindleAxisSpec,
)


# Classic Wageningen B-Series normalized chord profile c(x) / c_0.7R across x = r/R in [0.2, 1.0]
_BSERIES_XR = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00], dtype=float)
_BSERIES_C_NORM = np.array([0.788, 0.892, 0.968, 1.015, 1.032, 1.000, 0.898, 0.692, 0.510, 0.000], dtype=float)
_KAPLAN_C_NORM = np.array([0.720, 0.790, 0.860, 0.925, 0.975, 1.000, 1.015, 1.010, 0.995, 0.960], dtype=float)
_BSERIES_TOC_BASE = np.array([0.205, 0.168, 0.136, 0.108, 0.084, 0.064, 0.048, 0.035, 0.028, 0.022], dtype=float)


def write_sample_client_offsets_csv(dest_path: str | Path, *, D_m: float = 0.250, Z: int = 4) -> Path:
    """Write a clean, self-documented ITTC radial propeller offset table template CSV."""
    p = Path(dest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Adriti Maritime Studio — Client Propeller Radial Geometry Table (D = {D_m:.4f} m, Z = {Z})",
        "# Columns: r_over_R, c_over_D, P_over_D, skew_deg, rake_over_D, t_over_c, f_over_c",
        "r_over_R,c_over_D,P_over_D,skew_deg,rake_over_D,t_over_c,f_over_c",
        "0.20,0.2150,0.8800,-2.5,0.0000,0.1950,0.0240",
        "0.30,0.2480,0.9350,-1.8,0.0035,0.1550,0.0265",
        "0.40,0.2740,0.9750,-0.4,0.0070,0.1220,0.0280",
        "0.50,0.2920,1.0000,2.0,0.0105,0.0950,0.0285",
        "0.60,0.2980,1.0100,5.2,0.0140,0.0740,0.0275",
        "0.70,0.2900,1.0000,9.0,0.0175,0.0580,0.0255",
        "0.80,0.2600,0.9750,13.2,0.0210,0.0450,0.0225",
        "0.90,0.1980,0.9350,17.5,0.0245,0.0350,0.0185",
        "0.95,0.1420,0.9100,19.8,0.0262,0.0300,0.0155",
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def build_geometry_from_specs(
    *,
    Z: int = 4,
    D_m: float = 2.0,
    hub_ratio: float = 0.18,
    P_D_07: float = 0.98,
    AE_A0: float = 0.55,
    skew_tip_deg: float = 12.0,
    rake_deg: float = 5.0,
    hand: str = "right",
    foil_family: str = "bseries",
    pitch_root_ratio: float = 0.88,
    pitch_tip_ratio: float = 0.94,
    disk_center_cfd_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> BladeGeometry:
    """Reconstruct a complete 3D ``BladeGeometry`` from standard propeller drawing box particulars."""
    Z_i = int(Z)
    D_f, hr, pd07, ae = map(float, (D_m, hub_ratio, P_D_07, AE_A0))
    sk_tip, rk_deg = float(skew_tip_deg), float(rake_deg)
    if Z_i < 2 or Z_i != float(Z) or not 0 < hr < .70:
        raise ValueError("a propeller needs at least two blades and a hub inside the 0.7R pitch station")
    if not all(math.isfinite(v) and v > 0 for v in (D_f, pd07, ae, pitch_root_ratio, pitch_tip_ratio)):
        raise ValueError("diameter, pitch and expanded area ratios must be positive and finite")
    if not math.isfinite(sk_tip) or not math.isfinite(rk_deg) or abs(rk_deg) >= 90:
        raise ValueError("invalid skew or rake angle")
    fam = str(foil_family or "bseries").strip().lower()
    c_prof = _KAPLAN_C_NORM if "kap" in fam else _BSERIES_C_NORM
    # Normalize on the actual station grid used by BladeGeometry. With x=r/R
    # and R=D/2, AE/A0 = (2Z/pi) integral (c/D) dx. Using 4Z/pi halves AE.
    xr_tab = hr + (0.994 - hr) * .5 * (1 - np.cos(np.linspace(0, math.pi, 15)))
    xr_tab[0] += min(.004, .5 * (xr_tab[1] - hr))
    shape = np.interp(xr_tab, _BSERIES_XR, c_prof)
    unit_ae = (2 * Z_i / math.pi) * float(np.trapezoid(shape, xr_tab))
    c_over_D = shape * (ae / unit_ae)

    # Radial pitch distribution anchored smoothly at 0.7R = pd07
    u_r = (xr_tab - 0.70) / 0.30
    p_mult = np.where(
        xr_tab <= 0.70,
        1.0 + (float(pitch_root_ratio) - 1.0) * ((np.maximum(0.70 - xr_tab, 0.0) / max(0.70 - hr, 0.15)) ** 1.4),
        1.0 + (float(pitch_tip_ratio) - 1.0) * (np.maximum(u_r, 0.0) ** 1.3),
    )
    P_over_D = pd07 * p_mult / np.interp(.70, xr_tab, p_mult)

    # Balanced skew profile (slight forward root sweep -> aft tip skew)
    s_norm = (xr_tab - hr) / (xr_tab[-1] - hr)
    skew_deg = sk_tip * (1.25 * (s_norm ** 2.1) - 0.25 * s_norm)
    rake_over_D = 0.5 * (xr_tab - hr) * math.tan(math.radians(rk_deg))
    t_over_c = np.clip(np.interp(xr_tab, _BSERIES_XR, _BSERIES_TOC_BASE) * (0.26 / np.maximum(c_over_D, 0.09)), 0.022, 0.22)
    f_over_c = np.clip(0.024 * (1.0 - 0.32 * ((xr_tab - 0.62) ** 2)), 0.008, 0.045)

    stations = [
        benchmarks.build_station_from_table_row(
            r_over_R=x, D_m=D_f, c_over_D=c, P_over_D=p, skew_deg=sk,
            rake_gen_over_D=rk, t_over_c=tc, f_over_c=fc, n_s=65,
        )
        for x, c, p, sk, rk, tc, fc in zip(xr_tab, c_over_D, P_over_D, skew_deg, rake_over_D, t_over_c, f_over_c)
    ]
    hp = hub.build_monobloc_fpp_hub(D_m=D_f, hub_ratio=hr, root_chord_axial_m=stations[0].chord_m * math.sin(stations[0].phi_rad))
    return BladeGeometry(
        kind=PropulsorKind.FPP,
        Z=Z_i,
        D_m=D_f,
        hub_ratio=hr,
        hand=str(hand or "right").lower(),
        stations=stations,
        spindle=SpindleAxisSpec(),
        disk_center_cfd_m=[float(x) for x in disk_center_cfd_m],
        hub_x_m=hp.x_m,
        hub_r_m=hp.r_m,
        metadata={
            "client_imported": True,
            "import_source": "specs",
            "foil_family": fam,
        },
    )


def build_geometry_from_offsets_file(
    path: str | Path,
    *,
    Z: int = 4,
    D_m: Optional[float] = None,
    hub_ratio: Optional[float] = None,
    hand: str = "right",
    disk_center_cfd_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> BladeGeometry:
    """Parse an ITTC / ISO 484 radial station table (``.csv``, ``.xlsx``, or ``.pff``) into ``BladeGeometry``."""
    fp = Path(path)
    if not fp.is_file():
        raise FileNotFoundError(f"Offsets file not found: {fp}")

    ext = fp.suffix.lower()
    if ext == ".pff":
        # Parse Propeller Free-Form (.pff) station headers if available, or tabular lines
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        rows_num: List[List[float]] = []
        d_found = D_m
        z_found = Z
        for ln in txt.splitlines():
            s = ln.strip()
            if not s or s.startswith(("#", "//", ";")):
                continue
            low = s.lower()
            if "diameter" in low and d_found is None:
                nums = [float(tok) for tok in s.replace("=", " ").replace(",", " ").split() if _is_num(tok)]
                if nums:
                    d_found = nums[0] / 1000.0 if nums[0] > 25.0 else nums[0]
            elif "blades" in low:
                nums = [int(float(tok)) for tok in s.replace("=", " ").replace(",", " ").split() if _is_num(tok)]
                if nums and 2 <= nums[0] <= 9:
                    z_found = nums[0]
            toks = [tok for tok in s.replace(",", " ").split() if _is_num(tok)]
            if len(toks) >= 5:
                vals = [float(x) for x in toks[:7]]
                if 0.12 <= vals[0] <= 1.001:
                    rows_num.append(vals)
        if len(rows_num) >= 3:
            arr = np.asarray(rows_num, dtype=float)
            d_eff = float(d_found or 1.0)
            hr_eff = float(hub_ratio if hub_ratio is not None else max(0.14, float(np.min(arr[:, 0])) - 0.01))
            table = {
                "r_over_R": arr[:, 0],
                "c_over_D": arr[:, 1],
                "P_over_D": arr[:, 2],
                "skew_deg": arr[:, 3],
                "rake_over_D": arr[:, 4],
                "t_over_c": arr[:, 5] if arr.shape[1] > 5 else np.interp(arr[:, 0], _BSERIES_XR, _BSERIES_TOC_BASE),
                "f_over_c": arr[:, 6] if arr.shape[1] > 6 else np.full(len(arr), 0.024),
            }
            stations = benchmarks._interpolate_benchmark_stations(table, d_eff, hr_eff, n_radial=15, n_s=65)
            hp = hub.build_monobloc_fpp_hub(D_m=d_eff, hub_ratio=hr_eff, root_chord_axial_m=stations[0].chord_m * math.sin(stations[0].phi_rad))
            return BladeGeometry(
                kind=PropulsorKind.FPP,
                Z=int(z_found),
                D_m=d_eff,
                hub_ratio=hr_eff,
                hand=str(hand or "right").lower(),
                stations=stations,
                spindle=SpindleAxisSpec(),
                disk_center_cfd_m=[float(x) for x in disk_center_cfd_m],
                hub_x_m=hp.x_m,
                hub_r_m=hp.r_m,
                metadata={"client_imported": True, "import_source": f"pff:{fp.name}"},
            )

    raw_rows: List[Dict[str, float]] = []
    if ext in (".xlsx", ".xlsm"):
        rows_iter: List[List[Any]] = []
        try:
            import openpyxl

            wb = openpyxl.load_workbook(str(fp), data_only=True)
            ws = wb.active
            rows_iter = [list(r) for r in ws.iter_rows(values_only=True)]
        except ModuleNotFoundError:
            import xml.etree.ElementTree as ET
            import zipfile

            with zipfile.ZipFile(str(fp), "r") as zf:
                shared_strings: List[str] = []
                if "xl/sharedStrings.xml" in zf.namelist():
                    ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                    for si in ss_root.findall(".//{*}si"):
                        shared_strings.append("".join(t.text or "" for t in si.findall(".//{*}t")))
                sheet_name = next((n for n in sorted(zf.namelist()) if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")), None)
                if sheet_name is None:
                    raise ValueError(f"{fp.name}: no worksheet XML found in .xlsx archive")
                sh_root = ET.fromstring(zf.read(sheet_name))
                for row_el in sh_root.findall(".//{*}sheetData/{*}row"):
                    r_vals: List[Any] = []
                    for c_el in row_el.findall("{*}c"):
                        c_type = c_el.attrib.get("t", "")
                        if c_type == "inlineStr":
                            t_el = c_el.find(".//{*}t")
                            r_vals.append(t_el.text if t_el is not None else "")
                        else:
                            v_el = c_el.find("{*}v")
                            if v_el is None or v_el.text is None:
                                r_vals.append(None)
                            elif c_type == "s":
                                idx_s = int(v_el.text)
                                r_vals.append(shared_strings[idx_s] if 0 <= idx_s < len(shared_strings) else v_el.text)
                            else:
                                r_vals.append(v_el.text)
                    rows_iter.append(r_vals)

        header: Optional[List[str]] = None
        for r in rows_iter:
            vals = [v for v in r]
            if not any(v is not None for v in vals):
                continue
            first_s = str(vals[0] or "").strip()
            if first_s.startswith("#"):
                continue
            if header is None and any(isinstance(v, str) and not _is_num(v) for v in vals if v is not None):
                header = [_norm_col(str(v or f"col{i}")) for i, v in enumerate(vals)]
                continue
            if header is not None:
                row_d = {}
                for k_col, v_cell in zip(header, vals):
                    if v_cell is not None and _is_num(str(v_cell)):
                        row_d[k_col] = float(v_cell)
                if row_d:
                    raw_rows.append(row_d)
    else:
        lines = [ln.strip() for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        reader = csv.reader(lines)
        rows_csv = list(reader)
        if len(rows_csv) < 3:
            raise ValueError(f"{fp.name}: expected header + at least 3 radial station rows")
        header = [_norm_col(c) for c in rows_csv[0]]
        for r in rows_csv[1:]:
            row_d = {}
            for k_col, v_cell in zip(header, r):
                if _is_num(v_cell):
                    row_d[k_col] = float(v_cell)
            if row_d:
                raw_rows.append(row_d)

    if len(raw_rows) < 3:
        raise ValueError(f"{fp.name}: need at least 3 valid numeric radial stations")

    # Auto-infer diameter D_m from dimensional r_mm / r_m columns when D_m was not explicitly supplied!
    if D_m is None or float(D_m) <= 0.0:
        r_mm_vals = [float(v) for rw in raw_rows for v in [_pick(rw, ("rmm", "radiusmm"))] if v is not None and v > 0.0]
        r_m_vals = [float(v) for rw in raw_rows for v in [_pick(rw, ("rm", "radiusm"))] if v is not None and v > 0.0]
        if r_mm_vals:
            d_eff = max(2.0 * (max(r_mm_vals) / 1000.0), 0.04)
        elif r_m_vals:
            d_eff = max(2.0 * max(r_m_vals), 0.04)
        else:
            d_eff = 1.0
    else:
        d_eff = max(float(D_m), 0.04)

    xr_list, cd_list, pd_list, sk_list, rk_list, tc_list, fc_list = [], [], [], [], [], [], []
    for rw in raw_rows:
        xr = _pick(rw, ("roverr", "r_r", "xr", "x", "radiusratio"))
        if xr is None:
            r_mm = _pick(rw, ("rmm", "radiusmm"))
            r_m_v = _pick(rw, ("rm", "radiusm"))
            if r_mm is not None:
                xr = (r_mm / 1000.0) / (0.5 * d_eff)
            elif r_m_v is not None:
                xr = r_m_v / (0.5 * d_eff)
        if xr is None or not (0.10 <= xr <= 1.001):
            continue

        cd = _pick(rw, ("coverd", "c_d", "chordoverd", "cd"))
        if cd is None:
            c_mm = _pick(rw, ("chordmm", "cmm"))
            c_m_v = _pick(rw, ("chordm", "cm"))
            cd = (c_mm / 1000.0) / d_eff if c_mm is not None else ((c_m_v / d_eff) if c_m_v is not None else 0.25)

        pd_v = _pick(rw, ("poverd", "p_d", "pitchoverd", "pitchratio", "pd"))
        if pd_v is None:
            p_mm = _pick(rw, ("pitchmm", "pmm"))
            p_m_v = _pick(rw, ("pitchm", "pm"))
            pd_v = (p_mm / 1000.0) / d_eff if p_mm is not None else ((p_m_v / d_eff) if p_m_v is not None else 1.0)

        sk = _pick(rw, ("skewdeg", "skew", "thetaskewdeg"), default=0.0)
        rk = _pick(rw, ("rakeoverd", "raked", "igoverd"))
        if rk is None:
            rk_mm = _pick(rw, ("rakemm", "igmm"))
            rk = (rk_mm / 1000.0) / d_eff if rk_mm is not None else 0.0

        tc = _pick(rw, ("toverc", "t_c", "tmaxoverc", "thicknessratio"))
        if tc is None:
            td = _pick(rw, ("toverd", "tmaxoverd"))
            t_mm = _pick(rw, ("tmaxmm", "tmm"))
            if td is not None:
                tc = td / max(cd, 1e-4)
            elif t_mm is not None:
                tc = (t_mm / 1000.0) / max(cd * d_eff, 1e-5)
            else:
                tc = float(np.interp(xr, _BSERIES_XR, _BSERIES_TOC_BASE))

        fc = _pick(rw, ("foverc", "f_c", "camberratio", "fmaxoverc"), default=0.024)

        xr_list.append(float(xr))
        cd_list.append(max(float(cd), 0.015))
        pd_list.append(float(np.clip(pd_v, 0.35, 2.2)))
        sk_list.append(float(sk))
        rk_list.append(float(rk))
        tc_list.append(float(np.clip(tc, 0.015, 0.28)))
        fc_list.append(float(np.clip(fc, 0.0, 0.08)))

    if len(xr_list) == 0:
        raise ValueError(f"{fp.name}: zero valid radial stations in r/R range [0.10, 1.00] (inferred D = {d_eff:.4f} m)")

    order = np.argsort(xr_list)
    xr_a = np.asarray(xr_list, dtype=float)[order]
    # Deduplicate monotonic r/R
    keep = np.r_[True, np.diff(xr_a) > 1e-4]
    xr_a = xr_a[keep]
    if len(xr_a) < 3:
        raise ValueError(f"{fp.name}: need at least 3 distinct monotonic radial stations, got {len(xr_a)}")
    hr_eff = float(hub_ratio if hub_ratio is not None else np.clip(float(xr_a[0]) - 0.015, 0.12, 0.35))
    table = {
        "r_over_R": xr_a,
        "c_over_D": np.asarray(cd_list, dtype=float)[order][keep],
        "P_over_D": np.asarray(pd_list, dtype=float)[order][keep],
        "skew_deg": np.asarray(sk_list, dtype=float)[order][keep],
        "rake_over_D": np.asarray(rk_list, dtype=float)[order][keep],
        "t_over_c": np.asarray(tc_list, dtype=float)[order][keep],
        "f_over_c": np.asarray(fc_list, dtype=float)[order][keep],
    }
    stations = benchmarks._interpolate_benchmark_stations(table, d_eff, hr_eff, n_radial=15, n_s=65)
    hp = hub.build_monobloc_fpp_hub(D_m=d_eff, hub_ratio=hr_eff, root_chord_axial_m=stations[0].chord_m * math.sin(stations[0].phi_rad))
    return BladeGeometry(
        kind=PropulsorKind.FPP,
        Z=int(np.clip(int(Z or 4), 2, 7)),
        D_m=d_eff,
        hub_ratio=hr_eff,
        hand=str(hand or "right").lower(),
        stations=stations,
        spindle=SpindleAxisSpec(),
        disk_center_cfd_m=[float(x) for x in disk_center_cfd_m],
        hub_x_m=hp.x_m,
        hub_r_m=hp.r_m,
        metadata={"client_imported": True, "import_source": f"offsets:{fp.name}"},
    )


load_geometry_from_offsets = build_geometry_from_offsets_file


def build_geometry_from_3d_cad(
    cad_path: str | Path,
    *,
    Z_override: Optional[int] = None,
    D_override_m: Optional[float] = None,
    units_scale: Optional[float] = None,
    hand: str = "right",
    disk_center_cfd_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[BladeGeometry, Dict[str, Any]]:
    """Import a client 3D Propeller CAD/scan file (`.step`, `.stp`, `.3dm`, `.stl`, `.obj`, `.iges`, `.igs`),
    auto-detect shaft axis, diameter `D`, hub ratio, blade count `Z`, and handedness, and reconstruct a live
    JIT-draggable parametric twin via PropForge's coaxial cylindrical slicer + JAX `L-BFGS-B` inverse fitter
    (zero OpenCASCADE required).
    """
    fp = Path(cad_path)
    if not fp.is_file():
        raise FileNotFoundError(f"3D propeller CAD file not found: {fp}")

    ext = fp.suffix.lower()
    if ext not in (".iges", ".igs"):
        from propforge.reverse_engineering.fitter import reverse_engineer_from_3d_cad

        re_res = reverse_engineer_from_3d_cad(
            fp,
            Z_override=Z_override,
            D_override_m=D_override_m,
            hand=hand,
            units_scale=units_scale,
            disk_center_cfd_m=disk_center_cfd_m,
        )
        geom = re_res.hullres_geometry
        cad_meta = {
            "file": fp.name,
            "engine": "propforge_jax_inverse_fitter",
            "source_format": re_res.source_format,
            "detected_Z": int(re_res.detected_Z),
            "detected_D_m": round(float(re_res.detected_D_m), 4),
            "detected_hub_ratio": round(float(re_res.detected_hub_ratio), 4),
            "detected_hand": str(re_res.detected_hand),
            "detected_P_D_07": round(float(geom.pitch_07_over_D), 4),
            "detected_AE_A0": round(float(geom.expanded_area_ratio), 4),
            "rms_error_mm": round(float(re_res.rms_error_mm), 5),
            "max_error_mm": round(float(re_res.max_error_mm), 5),
            "p95_error_mm": round(float(re_res.p95_error_mm), 5),
            "rms_over_D": round(float(re_res.rms_over_D), 7),
        }
        return geom, cad_meta

    import trimesh
    cad_already_in_metres = False
    if ext in (".step", ".stp"):
        import cadquery as cq
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.Interface import Interface_Static
        from OCP.STEPControl import STEPControl_Controller, STEPControl_Reader

        STEPControl_Controller.Init_s()
        prev_xc = str(Interface_Static.CVal_s("xstep.cascade.unit") or "MM")
        try:
            # Read STEP directly into exact SI metres honoring the STEP file's own LENGTH_UNIT / SI_UNIT header!
            Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
            reader = STEPControl_Reader()
            status = reader.ReadFile(str(fp))
            if status != IFSelect_RetDone:
                raise RuntimeError(f"STEPControl_Reader failed reading {fp}")
            reader.TransferRoots()
            ocp_shp = reader.OneShape()
        finally:
            Interface_Static.SetCVal_s("xstep.cascade.unit", prev_xc)
        shp = cq.Shape.cast(ocp_shp)
        bb = shp.BoundingBox()
        diag = max(bb.xlen, bb.ylen, bb.zlen) or 1.0
        v_raw, t_raw = shp.tessellate(0.0012 * diag, 0.08)
        mesh = trimesh.Trimesh(np.array([[p.x, p.y, p.z] for p in v_raw], dtype=float), np.asarray(t_raw, dtype=np.int64))
        cad_already_in_metres = True
    elif ext in (".iges", ".igs"):
        import cadquery as cq
        from .analytical_exchange import read_and_validate_iges

        ocp_shp, _, _ = read_and_validate_iges(fp)
        shp = cq.Shape.cast(ocp_shp)
        bb = shp.BoundingBox()
        diag = max(bb.xlen, bb.ylen, bb.zlen) or 1.0
        v_raw, t_raw = shp.tessellate(0.0015 * diag, 0.08)
        mesh = trimesh.Trimesh(np.array([[p.x, p.y, p.z] for p in v_raw], dtype=float), np.asarray(t_raw, dtype=np.int64))
        cad_already_in_metres = True
    else:
        loaded = trimesh.load(str(fp), force="mesh")
        mesh = loaded if isinstance(loaded, trimesh.Trimesh) else loaded.dump(concatenate=True)

    verts = np.asarray(mesh.vertices, dtype=float).copy()
    if len(verts) < 20:
        raise ValueError(f"{fp.name}: insufficient 3D vertices ({len(verts)})")

    spans = np.ptp(verts, axis=0)
    max_span = float(np.max(spans))
    # Auto-detect mm vs m ONLY for unitless mesh formats (STL/OBJ) or if STEP header was unitless/corrupted (> 40 m)
    if units_scale is not None and float(units_scale) > 0:
        u_scale = float(units_scale)
    elif cad_already_in_metres:
        u_scale = 0.001 if max_span > 40.0 else 1.0
    else:
        u_scale = 0.001 if max_span > 25.0 else 1.0
    verts *= u_scale
    spans = np.ptp(verts, axis=0)

    # Shaft axis is typically the shortest bounding-box extent on a full rotor (axial length ~ 0.2-0.45 D while Y,Z ~ 1.0 D)
    ratios = np.sort(spans)
    if ratios[2] > 0 and abs(spans[np.argsort(spans)[2]] - spans[np.argsort(spans)[1]]) / ratios[2] < 0.18:
        ax_idx = int(np.argmin(spans))
        is_single_blade = False
    else:
        ax_idx = 0
        is_single_blade = True

    rad_axes = [i for i in range(3) if i != ax_idx]
    center_rad = 0.5 * (np.min(verts[:, rad_axes], axis=0) + np.max(verts[:, rad_axes], axis=0))
    if is_single_blade:
        # Single blade: root sits closest to shaft axis (0, 0) if CAD is in rotor coordinates
        r_origin = np.hypot(verts[:, rad_axes[0]], verts[:, rad_axes[1]])
        if float(np.min(r_origin)) < 0.35 * float(np.max(r_origin)):
            center_rad = np.zeros(2, dtype=float)

    x_ax = verts[:, ax_idx] - float(np.median(verts[:, ax_idx]))
    y_r = verts[:, rad_axes[0]] - float(center_rad[0])
    z_r = verts[:, rad_axes[1]] - float(center_rad[1])
    radii = np.hypot(y_r, z_r)
    R_raw = float(np.percentile(radii, 99.8))
    if R_raw <= 1e-6:
        raise ValueError(f"{fp.name}: degenerate propeller radius")

    D_eff = float(D_override_m) if (D_override_m is not None and float(D_override_m) > 0) else (2.0 * R_raw)
    geom_rescale = (0.5 * D_eff) / R_raw
    x_ax *= geom_rescale
    y_r *= geom_rescale
    z_r *= geom_rescale
    radii *= geom_rescale
    R_eff = 0.5 * D_eff

    # Estimate hub ratio from inner dense ring
    r_over_R_all = radii / R_eff
    hub_cand = float(np.percentile(r_over_R_all[r_over_R_all > 0.04], 8.0)) if np.any(r_over_R_all > 0.04) else 0.18
    hr_eff = float(np.clip(hub_cand, 0.14, 0.34))

    # Detect blade count Z via angular density FFT in mid-span annulus r/R in [0.45, 0.85]
    mid_mask = (r_over_R_all >= 0.45) & (r_over_R_all <= 0.85)
    thetas_mid = np.mod(np.arctan2(z_r[mid_mask], y_r[mid_mask]), 2.0 * math.pi)
    ang_span = float(np.ptp(np.unwrap(np.sort(thetas_mid)))) if len(thetas_mid) > 10 else 0.0
    if Z_override is not None and int(Z_override) >= 2:
        Z_eff = int(np.clip(int(Z_override), 2, 7))
    elif len(thetas_mid) >= 60 and ang_span > 3.5:
        hist, _ = np.histogram(thetas_mid, bins=360, range=(0.0, 2.0 * math.pi))
        fft_mag = np.abs(np.fft.rfft(hist - np.mean(hist)))
        z_scores = {z_c: float(fft_mag[z_c]) for z_c in range(2, 8) if z_c < len(fft_mag)}
        Z_eff = max(z_scores, key=z_scores.get) if z_scores else 4
    else:
        is_single_blade = True
        Z_eff = 4

    # Isolate one primary blade sector so multi-blade vertices don't mix during cylindrical section fitting
    if not is_single_blade and len(thetas_mid) > 20:
        hist72, edges72 = np.histogram(thetas_mid, bins=72, range=(0.0, 2.0 * math.pi))
        pk_ang = 0.5 * (edges72[int(np.argmax(hist72))] + edges72[int(np.argmax(hist72)) + 1])
        sector_half = math.pi / float(Z_eff)
        ang_all = np.arctan2(z_r, y_r)
        d_ang = np.arctan2(np.sin(ang_all - pk_ang), np.cos(ang_all - pk_ang))
        blade_mask = np.abs(d_ang) <= 0.96 * sector_half
    else:
        pk_ang = float(np.median(np.arctan2(z_r[mid_mask], y_r[mid_mask]))) if np.any(mid_mask) else 0.0
        ang_all = np.arctan2(z_r, y_r)
        d_ang = np.arctan2(np.sin(ang_all - pk_ang), np.cos(ang_all - pk_ang))
        blade_mask = np.ones(len(radii), dtype=bool)

    xr_targets = np.array([0.24, 0.32, 0.42, 0.52, 0.62, 0.70, 0.80, 0.88, 0.95], dtype=float)
    xr_targets = xr_targets[xr_targets > hr_eff + 0.015]
    xr_ok, cd_ok, pd_ok, sk_ok, rk_ok, tc_ok, fc_ok = [], [], [], [], [], [], []

    for xr_t in xr_targets:
        band = blade_mask & (np.abs(r_over_R_all - xr_t) <= 0.038)
        if int(np.sum(band)) < 12:
            continue
        r_loc = float(xr_t) * R_eff
        x_b = x_ax[band]
        arc_b = r_loc * d_ang[band]
        pts_2d = np.column_stack([arc_b, x_b])
        mean_2d = np.mean(pts_2d, axis=0)
        centered = pts_2d - mean_2d
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, 1]
        if major[0] < 0:
            major = -major
        minor = np.array([-major[1], major[0]])
        s_coord = centered @ major
        y_coord = centered @ minor

        chord_m = float(np.percentile(s_coord, 99.0) - np.percentile(s_coord, 1.0))
        thick_m = float(np.percentile(y_coord, 98.0) - np.percentile(y_coord, 2.0))
        if chord_m <= 1e-4 * D_eff:
            continue

        phi_est = abs(math.atan2(abs(float(major[1])), max(abs(float(major[0])), 1e-4)))
        phi_est = float(np.clip(phi_est, math.radians(8.0), math.radians(62.0)))
        pd_est = (2.0 * math.pi * r_loc * math.tan(phi_est)) / D_eff
        skew_est = math.degrees(float(mean_2d[0]) / max(r_loc, 1e-6))
        rake_est = float(mean_2d[1]) / D_eff
        toc_est = float(np.clip(thick_m / chord_m, 0.020, 0.24))

        # Estimate camber from midline of upper/lower envelopes across 7 chord bins
        cam_vals = []
        for q_lo, q_hi in zip(np.linspace(-0.4, 0.25, 5), np.linspace(-0.25, 0.4, 5)):
            m_bin = (s_coord >= q_lo * chord_m) & (s_coord <= q_hi * chord_m)
            if int(np.sum(m_bin)) >= 4:
                cam_vals.append(0.5 * (float(np.percentile(y_coord[m_bin], 95)) + float(np.percentile(y_coord[m_bin], 5))))
        foc_est = float(np.clip((max(np.abs(cam_vals)) / chord_m) if cam_vals else 0.022, 0.008, 0.045))

        xr_ok.append(float(xr_t))
        cd_ok.append(float(np.clip(chord_m / D_eff, 0.025, 0.55)))
        pd_ok.append(float(np.clip(pd_est, 0.45, 1.85)))
        sk_ok.append(float(np.clip(skew_est, -25.0, 50.0)))
        rk_ok.append(float(np.clip(rake_est, -0.15, 0.18)))
        tc_ok.append(toc_est)
        fc_ok.append(foc_est)

    if len(xr_ok) < 3:
        # Fallback to bounding-box parametric fit if CAD surface is very coarse
        geom = build_geometry_from_specs(
            Z=Z_eff, D_m=D_eff, hub_ratio=hr_eff, P_D_07=0.98, AE_A0=0.55, hand=hand, disk_center_cfd_m=disk_center_cfd_m
        )
        geom.metadata.update(import_source=f"cad_bounds:{fp.name}", source_cad_path=str(fp.resolve()),
                             estimated_geometry=True)
    else:
        # Normalize root skew & rake to 0 at hub
        sk_arr = np.asarray(sk_ok, dtype=float) - float(sk_ok[0])
        rk_arr = np.asarray(rk_ok, dtype=float) - float(rk_ok[0])
        table = {
            "r_over_R": np.asarray(xr_ok, dtype=float),
            "c_over_D": np.asarray(cd_ok, dtype=float),
            "P_over_D": np.asarray(pd_ok, dtype=float),
            "skew_deg": sk_arr,
            "rake_over_D": rk_arr,
            "t_over_c": np.asarray(tc_ok, dtype=float),
            "f_over_c": np.asarray(fc_ok, dtype=float),
        }
        stations = benchmarks._interpolate_benchmark_stations(table, D_eff, hr_eff, n_radial=15, n_s=65)
        hp = hub.build_monobloc_fpp_hub(D_m=D_eff, hub_ratio=hr_eff, root_chord_axial_m=stations[0].chord_m * math.sin(stations[0].phi_rad))
        geom = BladeGeometry(
            kind=PropulsorKind.FPP,
            Z=Z_eff,
            D_m=D_eff,
            hub_ratio=hr_eff,
            hand=str(hand or "right").lower(),
            stations=stations,
            spindle=SpindleAxisSpec(),
            disk_center_cfd_m=[float(x) for x in disk_center_cfd_m],
            hub_x_m=hp.x_m,
            hub_r_m=hp.r_m,
            metadata={
                "client_imported": True,
                "import_source": f"cad:{fp.name}",
                "source_cad_path": str(fp.resolve()),
                "detected_single_blade": bool(is_single_blade),
            },
        )

    cad_meta = {
        "file": fp.name,
        "detected_Z": int(geom.Z),
        "detected_D_m": round(float(geom.D_m), 4),
        "detected_hub_ratio": round(float(geom.hub_ratio), 4),
        "detected_P_D_07": round(float(geom.pitch_07_over_D), 4),
        "detected_AE_A0": round(float(geom.expanded_area_ratio), 4),
        "single_blade_sector": bool(is_single_blade),
        "units_scale_applied": u_scale,
    }
    return geom, cad_meta


def measured_curve_from_result(result: BladeDesignResult) -> Optional[pr.OpenWater]:
    """Retrieve the original vendor data for a new rating without reopening a source file."""
    return pr.measured_curve_from_payload(
        result.bem3d_steady or {}, result.lifting_line or {}, result.geometry_running.metadata or {},
    )


def _engine_rating(spec: BladeDesignSpec, rpm: float, power_W: float) -> Dict[str, Any]:
    """Compare one shaft with the generic envelope only if both MCR inputs are known."""
    from .cpp_combinator import EngineLoadDiagram

    env = spec.engine
    if (not 0 < env.shaft_efficiency <= 1 or not 0 <= env.engine_margin < 1
            or not math.isfinite(env.sea_margin) or env.sea_margin < 0
            or not math.isfinite(env.gear_ratio) or env.gear_ratio <= 0):
        raise ValueError("invalid engine efficiency, gear ratio or margins")
    brake_W = power_W / env.shaft_efficiency
    service_W = brake_W * (1 + env.sea_margin)
    result = {"status": "unavailable", "brake_power_W": brake_W, "service_brake_power_W": service_W,
              "engine_rpm": rpm * env.gear_ratio, "required_mcr_W": service_W / (1 - env.engine_margin)}
    if env.P_mcr_W is None or env.rpm_mcr is None:
        return result
    if not all(math.isfinite(v) and v > 0 for v in (env.P_mcr_W, env.rpm_mcr)):
        raise ValueError("engine MCR power and speed must be positive")
    # Supplying the values directly avoids sizing an inferred engine to fit this very design.
    diagram = EngineLoadDiagram(P_mcr_W=env.P_mcr_W, rpm_mcr=env.rpm_mcr, gear_ratio=env.gear_ratio,
                                engine_margin=env.engine_margin, shaft_efficiency=env.shaft_efficiency)
    allowed = diagram.P_max_allowed(rpm)
    ok = diagram.rpm_min <= rpm <= diagram.rpm_max and 0 < service_W <= allowed
    result.update(status="within_envelope" if ok else "outside_envelope", model="generic_load_diagram",
                  allowed_service_brake_W=allowed, power_reserve_W=allowed - service_W,
                  shaft_rpm_min=diagram.rpm_min, shaft_rpm_max=diagram.rpm_max)
    return result


def _rate_operating_point(
    geom: BladeGeometry, spec: BladeDesignSpec, wake: wake_scaling.WakeField3D,
    measured: Optional[pr.OpenWater] = None,
) -> Tuple[bem3d.SteadyBEMSolution, Dict[str, Any]]:
    """Rate a fixed propeller at prescribed RPM or match thrust, always on one shaft."""
    from scipy.optimize import brentq

    cond = copy.deepcopy(spec.primary_condition)
    target = float(cond.thrust_req_N)  # already per shaft, including twin-screw vessels
    va = float(cond.ship_speed_ms) * (1.0 - float(wake.volumetric_mean_wa()))
    if not all(math.isfinite(v) and v > 0 for v in (target, cond.rho, geom.D_m, cond.eta_R)):
        raise ValueError("rating requires positive per-shaft thrust, density, diameter and relative rotative efficiency")
    if not math.isfinite(va) or va < 0:
        raise ValueError("rating requires a finite nonnegative speed of advance")
    fixed = cond.shaft_rpm is not None
    if fixed and (not math.isfinite(cond.shaft_rpm) or cond.shaft_rpm <= 0):
        raise ValueError("fixed shaft RPM must be positive")
    source = str(geom.metadata.get("import_source", "client_imported"))
    if measured is None and source.startswith("openwater_csv:"):
        raise ValueError("measured open-water data required for this imported design")

    def solve(rpm: float, nr: int = 16, nc: int = 20) -> bem3d.SteadyBEMSolution:
        point = copy.copy(cond)
        point.shaft_rpm = float(rpm)
        return bem3d.solve_steady_bem3d(geom, point, wake=wake, roughness_kp_m=spec.surface_roughness_kp_m,
                                       n_rad=nr, n_chord_half=nc, include_hub=True)

    if fixed:
        rpm = float(cond.shaft_rpm)
    elif measured is not None:
        rpm = 60 * pr.measured_n_for_thrust(target, va, geom.D_m, cond.rho, measured)
    else:
        # Bracket a root instead of accepting the last iterate of an RPM update.
        initial_J = max(0.55 * float(geom.pitch_07_over_D), 0.25)
        lo = hi = max(60 * va / (initial_J * geom.D_m), 30.0)
        def residual(speed: float) -> float:
            return float(solve(speed).T_N) / target - 1.0

        flo = fhi = residual(lo)
        for _ in range(12):
            if flo <= 0 <= fhi:
                break
            if flo > 0:
                lo /= 1.4
                flo = residual(lo)
            else:
                hi *= 1.4
                fhi = residual(hi)
        if not flo <= 0 <= fhi:
            raise ValueError("could not bracket the requested per-shaft thrust with the fixed geometry")
        rpm = brentq(residual, lo, hi, rtol=1e-5)

    n = rpm / 60
    J = va / (n * geom.D_m)
    if measured is not None:
        measured.check_advance_ratio(J)
        if measured.kq(J) <= 0:
            raise ValueError("measured table gives nonpositive torque at the operating point")
    sol = solve(rpm)
    sensitivity = bem3d.panel_sensitivity(solve(rpm, 12, 16), sol)
    if measured is not None:
        kt, kq, eta0 = measured.kt(J), measured.kq(J), measured.eta0(J)
        thrust = kt * cond.rho * n**2 * geom.D_m**4
        q0 = kq * cond.rho * n**2 * geom.D_m**5
    else:
        kt, kq, eta0 = float(sol.KT), float(sol.KQ), float(sol.eta_0)
        thrust, q0 = float(sol.T_N), float(sol.Q_Nm)
    # KQ is the open-water coefficient. As in lifting-line sizing, divide Q0
    # by the specified relative rotative efficiency for delivered shaft power.
    torque = q0 / cond.eta_R
    power = 2 * math.pi * n * torque
    if not all(math.isfinite(v) for v in (kt, kq, eta0, thrust, torque, power)):
        raise ValueError("non-finite load in fixed propeller rating")
    error = 100 * (thrust - target) / target
    return sol, {
        "source": "measured_table" if measured is not None else "bem",
        "curve_source": measured.source if measured is not None else None,
        "geometry_source": source,
        "estimated_geometry": bool(geom.metadata.get("estimated_geometry") or source.split(":")[0] in {"openwater_csv", "specs", "cad_bounds"}),
        "basis": "per_shaft", "fixed_rpm": fixed, "rpm": rpm, "J": J, "advance_speed_ms": va,
        "thrust_required_N": target, "thrust_N": thrust, "thrust_error_pct": error,
        "matched": abs(error) <= 1.5, "match_tolerance_pct": 1.5,
        "KT": kt, "KQ": kq, "eta_0": eta0, "eta_R": cond.eta_R,
        "open_water_torque_Nm": q0, "torque_Nm": torque, "delivered_power_W": power,
        "engine": _engine_rating(spec, rpm, power), "bem_panel_sensitivity": sensitivity,
    }


def evaluate_fixed_blade_geometry(
    geom: BladeGeometry,
    spec: BladeDesignSpec,
    *,
    work_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    custom_openwater: Optional[pr.OpenWater] = None,
    preserve_source_cad: Optional[Path] = None,
    export_cad: bool = True,
    write_dossier: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> BladeDesignResult:
    """Evaluate an imported/fixed client ``BladeGeometry`` with the complete 3D Morino BEM, Sheet Cavitation,
    URN, Hull Pulses, DNV/ABS Scantlings, 3D Tet10 FEM, STEP/OpenUSD CAD & Dossier chain WITHOUT altering
    the client's blade geometry.
    """
    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    cond = copy.deepcopy(spec.primary_condition)
    cth_est = 8.0 * cond.thrust_req_N / max(math.pi * cond.rho * (max(cond.V_A_mean, 0.1) ** 2) * (geom.D_m ** 2), 1e-6)
    if work_dir is not None and Path(work_dir).is_dir():
        wake = wake_scaling.load_wake_from_run(
            work_dir,
            hand=geom.hand,
            hub_ratio=geom.hub_ratio,
            n_propellers=spec.n_propellers,
            scale_to_ship=True,
            target_w_eff=cond.wake_fraction_eff,
            thrust_loading_cth=cth_est,
        )
    elif int(spec.n_propellers) >= 2:
        wake = wake_scaling.WakeField3D.twin_screw_parametric(
            w_mean=cond.wake_fraction_eff, hub_ratio=geom.hub_ratio, n_radial=14, hand=geom.hand,
        )
    else:
        wake = wake_scaling.WakeField3D.single_screw_parametric(
            w_mean=cond.wake_fraction_eff, hub_ratio=geom.hub_ratio, n_radial=14, hand=geom.hand,
        )

    _log("[client-blade] Matching per-shaft loads and checking BEM panel sensitivity...")
    bem_sol, rating = _rate_operating_point(geom, spec, wake, custom_openwater)
    rpm = rating["rpm"]
    cond = bem_sol.cond
    spec = copy.deepcopy(spec)
    if not spec.conditions:
        spec.conditions = [cond]
    spec.primary_condition.shaft_rpm = rpm
    _log(f"[client-blade] {rating['source']} at {rpm:.2f} RPM, thrust residual {rating['thrust_error_pct']:+.2f}% per shaft.")

    # Off-design open-water curve (use client's experimental/vendor CSV if provided, else 3D BEM/LL curve)
    if custom_openwater is not None:
        j_arr = np.asarray(custom_openwater.J, dtype=float)
        kt_arr = np.asarray(custom_openwater.KT, dtype=float)
        kq_arr = np.asarray(custom_openwater.KQ, dtype=float)
        eta_arr = np.divide(j_arr * kt_arr, 2.0 * math.pi * kq_arr, out=np.zeros_like(j_arr), where=kq_arr > 0)
        ow_ll = {
            "J": j_arr,
            "KT": kt_arr,
            "KQ": kq_arr,
            "10KQ": 10.0 * kq_arr,
            "eta_0": eta_arr,
            "kind": "measured_table",
            "source": custom_openwater.source,
        }
    else:
        j_max_est = max(1.15 * geom.pitch_07_over_D, bem_sol.J + 0.25)
        ow_ll = lifting_line.evaluate_off_design_curve(geom, cond, np.linspace(0.0, j_max_est, 12))

    # Suction peak Cp per station
    cp_b = np.asarray(bem_sol.cp_blade, dtype=float)
    nw_b = cp_b.shape[1]
    cp_interior = cp_b[:, 2:-2] if nw_b > 6 else cp_b
    st_xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
    cp_min_stations = np.interp(st_xr, bem_sol.r_over_R, np.min(cp_interior, axis=1))

    bem_steady_dict: Dict[str, Any] = {
        "rating": rating,
        "geometry_prediction": bem_sol.as_summary_dict(),
        "radial_load_source": "bem_geometry",
        "J": rating["J"],
        "T_N": rating["thrust_N"],
        "Q_Nm": rating["torque_Nm"],
        "P_D_W": rating["delivered_power_W"],
        "KT": rating["KT"],
        "KQ": rating["KQ"],
        "KQ10": 10 * rating["KQ"],
        "eta_0": rating["eta_0"],
        "Q_spindle_hydro_Nm": float(bem_sol.Q_spindle_hydro_Nm),
        "r_over_R": bem_sol.r_over_R,
        "dT_dr_Nm": bem_sol.dT_dr_Nm,
        "dQ_dr_N": bem_sol.dQ_dr_N,
        "cl_radial": bem_sol.cl_radial,
        "cp_min_radial": cp_min_stations,
        "open_water_curve": ow_ll,
    }

    _log("[client-blade] Evaluating unsteady 360-deg wake BEM, sheet cavitation, URN & hull pressure pulses...")
    bem_unsteady = bem3d.solve_unsteady_bem3d(
        geom, cond, wake, n_time_steps=18, n_rad=8, n_chord_half=10, include_hub=False, n_revolutions=1,
        roughness_kp_m=spec.surface_roughness_kp_m,
    )
    cav_urn_summary = cavitation_urn.evaluate_cavitation_urn_bundle(
        geom, cond, wake=wake, notation=spec.urn_notation, n_propellers=int(spec.n_propellers),
        pbcf_enabled=bool(spec.esd.pbcf_enabled), n_rad=9, n_chord_half=12, n_azimuth=12, max_cavity_iters=8,
    )
    stern_patch = acoustics.extract_stern_hull_patch_from_work_dir(work_dir, geom.disk_center_cfd_m, geom.D_m)
    pulses = acoustics.compute_hull_pressure_pulses(
        geom, cond, bem_unsteady,
        hull_points_cfd=(stern_patch or {}).get("hull_points_cfd"),
        hull_normals_cfd=(stern_patch or {}).get("hull_normals_cfd"),
        stern_clearances=stern_patch,
        wake=wake,
        max_pulse_limit_kPa=spec.max_pressure_pulse_kPa,
        n_propellers=int(spec.n_propellers),
    )
    tv_inc = acoustics.tip_vortex_inception(geom, cond, cl_radial=bem_sol.cl_radial, r_over_R=bem_sol.r_over_R)
    erosion = acoustics.cavitation_erosion_risk(geom, cond, bem_unsteady)
    acoustics_dict = {
        **{k: v for k, v in pulses.items() if not str(k).startswith("p_")},
        "dp_1BPF_kPa": float(pulses["Delta_p_1BPF_kPa"]),
        "dp_2BPF_kPa": float(pulses["Delta_p_2BPF_kPa"]),
        "dp_3BPF_kPa": float(pulses["Delta_p_3BPF_kPa"]),
        "hull_scattering_model": (stern_patch or {}).get("source", "flat_plate_analytical"),
        "tip_vortex": tv_inc,
        "erosion": erosion,
        "coupled_erosion": cav_urn_summary.get("erosion"),
        "coupled_tvi_cis": cav_urn_summary.get("tip_vortex_cis"),
        "urn_summary": {
            k: cav_urn_summary["urn"][k]
            for k in ("notation", "oaspl_dB_re_1uPa_1m", "band_63Hz_dB", "band_125Hz_dB", "margin_to_limit_dB", "compliant")
            if cav_urn_summary.get("urn") and k in cav_urn_summary["urn"]
        },
    }

    _log("[client-blade] Running DNV/ABS class scantlings & 3D Tet10 quadratic FEM...")
    p_kw = max(rating["delivered_power_W"] / 1000.0, 1.0e-5)
    scantling_rep = strength.evaluate_geometry_scantlings(
        geom, P_kW=p_kw, N_rpm=rpm, material=spec.material, class_society=spec.class_society,
        ice_class=spec.ice_class, include_foundry_allowance=True,
    )
    fem_raw = strength.solve_blade_tet10_fem(
        geom, rpm=rpm, thrust_total_N=bem_sol.T_N, torque_total_Nm=bem_sol.Q_Nm,
        r_load_m=bem_sol.r_over_R * geom.R_m, dT_dr_N_m=bem_sol.dT_dr_Nm, dQ_dr_Nm_m=bem_sol.dQ_dr_N,
        wake_torque_amp_ratio=0.15, material=spec.material, rho_water=cond.rho,
        n_rad_el=7, n_chord_el=7, n_thick_el=2, bem_solution=bem_sol, include_variable_fillet_root=True,
    )
    fillet_transient_rep = nozzle_esd.solve_fillet_resolved_transient_fem(
        geom, cond, unsteady_bem=bem_unsteady, modal_info=fem_raw.get("modal_analysis"), material=spec.material,
    )

    ijk_f = fem_raw["node_ijk"]
    r_f = fem_raw["r_fine"]
    vm_nodal = fem_raw["sigma_vm_nodal_MPa"]
    dp_nodal = fem_raw["disp_mag_mm"]
    vm_fine = np.array([float(np.max(vm_nodal[ijk_f[:, 0] == ir])) for ir in range(len(r_f))], dtype=float)
    dp_fine = np.array([float(np.mean(dp_nodal[ijk_f[:, 0] == ir])) for ir in range(len(r_f))], dtype=float)

    strength_summary = {
        "r_over_R": st_xr,
        "t_min_dnv_m": scantling_rep.get("t_min_class_m"),
        "t_min_abs_m": scantling_rep.get("t_min_class_m"),
        "t_min_required_m": scantling_rep.get("t_min_class_m"),
        "class_compliant": bool(scantling_rep.get("scantlings_passed", False)),
        "fem_load_source": "bem_geometry",
        "min_det_J": float(fem_raw["min_detJ"]),
        "hydroelastic_fsi": {"enabled": False, "unloaded_geometry_source": "copy_of_imported_geometry"},
        "fem_thrust_N": float(bem_sol.T_N),
        "fem_torque_Nm": float(bem_sol.Q_Nm),
        "engine_layout_check": rating["engine"],
        "min_thickness_margin_ratio": scantling_rep.get("min_thickness_margin_ratio"),
        "max_von_mises_MPa": float(fem_raw["sigma_vm_max_MPa"]),
        "max_principal_MPa": float(fem_raw["sigma_1_max_MPa"]),
        "sigma_vm_fillet_throat_MPa": float(fem_raw.get("sigma_vm_fillet_throat_MPa", fem_raw["sigma_vm_max_MPa"])),
        "yield_safety_factor": float(fem_raw["SF_yield"]),
        "fatigue_safety_factor": float(fem_raw["SF_fatigue"]),
        "fillet_transient_fem": fillet_transient_rep,
        "crash_astern": fem_raw["crash_astern"],
        "tip_deflection_mm": float(fem_raw["delta_tip_mm"]),
        "tip_pitch_twist_deg": float(fem_raw["delta_phi_elastic_deg"][-1]),
        "delta_phi_elastic_deg": fem_raw["delta_phi_elastic_deg"],
        "von_mises_radial_MPa": np.interp(st_xr, r_f, vm_fine),
        "disp_radial_mm": np.interp(st_xr, r_f, dp_fine),
        "blade_mass_kg": float(fem_raw["mass_one_blade_kg"]),
        "rotor_dry_mass_kg": float(fem_raw["mass_dry_total_kg"]),
        "modal_analysis": fem_raw.get("modal_analysis"),
        "mount_assessment": fem_raw["mount_assessment"],
    }

    geom_unloaded = copy.deepcopy(geom)
    iso_rep = iso484.evaluate_iso484_tolerances(
        geom_unloaded, spec.iso_class, rpm=rpm, mass_kg=fem_raw["mass_dry_total_kg"], material=spec.material,
    )
    iso_dict = iso_rep.as_dict() if hasattr(iso_rep, "as_dict") else vars(iso_rep)

    eta_d = rating["eta_0"] * (1.0 - cond.thrust_deduction) * cond.eta_R / max(1.0 - wake.volumetric_mean_wa(), 1e-6)
    bseries_bench = lifting_line._passive_bseries_benchmark(
        {
            "Z": geom.Z,
            "AE_A0": geom.expanded_area_ratio,
            "D_m": geom.D_m,
            "eta_D": eta_d,
            "P_D_total_W": rating["delivered_power_W"] * spec.n_propellers,
        },
        cond,
        int(spec.n_propellers),
        geom.D_m,
        rpm,
    )

    bollard_summary = bollard_mod.evaluate_static_bollard_pull(
        geom, cond, spec.nozzle, n_propellers=int(spec.n_propellers), t_bollard=float(spec.bollard_deduction_t),
    )
    rudder_summary = rudder_mod.evaluate_rudder_interaction_and_scantlings(
        geom, cond, spec.rudder, nozzle_spec=spec.nozzle,
        T_total_N=rating["thrust_N"], T_rotor_N=rating["thrust_N"], Q_Nm=rating["torque_Nm"],
        class_society=spec.class_society, n_propellers=int(spec.n_propellers),
    )
    sdf_raw = implicit_fidget.evaluate_sdf_clearance_and_safe_fillet(
        geom, spec.variable_fillet, spec.nozzle, verify_fidget_jit=True,
    )
    nurbs_payload = radial_nurbs.export_nurbs_curves_payload(geom, safe_fillet_cap_m=sdf_raw["safe_cap_m"])
    sdf_summary = {k: v for k, v in sdf_raw.items() if not hasattr(v, "shape")}

    cad_files: Dict[str, str] = {}
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        cmm_csv = od / "propeller_cmm_inspection.csv"
        iso484.generate_cmm_inspection_table(geom_unloaded, spec.iso_class, csv_path=cmm_csv)
        cad_files["cmm_csv"] = str(cmm_csv)
        cad_files["pff"] = fspline.export_pff(geom, od / "propeller_parametric_genericblade.pff")
        if preserve_source_cad is not None and preserve_source_cad.is_file():
            dst_orig = od / f"client_source_{preserve_source_cad.name}"
            if preserve_source_cad.resolve() != dst_orig.resolve():
                shutil.copy2(preserve_source_cad, dst_orig)
            cad_files["client_source_cad"] = str(dst_orig)
        if export_cad:
            _log("[client-blade] Exporting analytical STEP AP242, IGES 5.3 & 3D Full-Stern assembly solids...")
            bem_for_cad = {"r_over_R": bem_sol.r_over_R, "cp_blade": bem_sol.cp_blade}
            cad_info = cad.export_propeller_cad(
                geom, geom_unloaded, od, fem_result=fem_raw, bem_result=bem_for_cad,
                export_twin_pair=(int(spec.n_propellers) >= 2),
                nozzle_spec=spec.nozzle, esd_spec=spec.esd, rudder_spec=spec.rudder,
                helm_deg=spec.rudder.helm_preview_deg, rpm=rpm,
            )
            for k, v in cad_info.items():
                if isinstance(v, str) and k not in {"ocp_fillet_method", "tessellation_kernel"}:
                    cad_files[k] = v

    warnings: List[str] = []
    eri_raw = (cav_urn_summary.get("erosion") or {}).get("erosion_risk_index")
    eri_val = float(eri_raw) if eri_raw is not None else math.nan
    if not strength_summary["class_compliant"]:
        warnings.append("Client blade thickness falls below DNV/ABS minimum class scantling rule at one or more radii.")
    if eri_val >= 0.75:
        warnings.append(f"Client propeller exhibits elevated cavitation erosion risk (ERI = {eri_val:.2f}).")
    if float(pulses["Delta_p_1BPF_kPa"]) > float(spec.max_pressure_pulse_kPa):
        warnings.append(
            f"Client propeller 1xBPF hull pressure pulse ({float(pulses['Delta_p_1BPF_kPa']):.2f} kPa) exceeds limit ({spec.max_pressure_pulse_kPa:.2f} kPa)."
        )

    dc_client: Dict[str, Any] = {}
    lift_summary = {"open_water_curve": ow_ll, "rpm": rpm, "eta_0": rating["eta_0"], "eta_D": eta_d}
    try:
        from . import design_checks as _design_checks

        dc_client = _design_checks.evaluate_design_checks(
            geom,
            spec,
            bem_steady=bem_steady_dict,
            lifting_line_sol=lift_summary,
            strength_rep=strength_summary,
            cavitation_urn_rep=cav_urn_summary,
            acoustics_rep=acoustics_dict,
            bollard_rep=bollard_summary,
            source_tag="imported_client",
        )
        if len(dc_client.get("gates") or []) != 5 or "hard_gates_passed" not in dc_client:
            raise ValueError("incomplete design check report")
        for g_item in dc_client["gates"]:
            if str(g_item.get("status", "")).upper() == "FAIL":
                g_sum = str(g_item.get("summary") or g_item.get("name") or "").strip()
                if g_sum and g_sum not in warnings:
                    warnings.append(f"Gate {g_item.get('gate_number', '?')} ({g_item.get('name', 'Audit')}): {g_sum}")
    except Exception as exc:
        warnings.append(f"Design checks unavailable ({type(exc).__name__}: {exc}).")
        dc_client = {"hard_gates_passed": False, "failed_gate_ids": ["design_checks_unavailable"],
                     "gates": [], "overall_verdict": "INCOMPLETE", "error": str(exc)}

    failed_gate_ids = list(dc_client.get("failed_gate_ids") or [])
    def block(key: str, message: str) -> None:
        failed_gate_ids.append(key)
        warnings.append(message)

    if not rating["matched"]:
        block("thrust_balance", f"Thrust differs from the per-shaft target by {rating['thrust_error_pct']:+.2f}%.")
    if not rating["estimated_geometry"] and custom_openwater is not None:
        warnings.append("Shaft rating uses the supplied table. Pressure and structural loads come from the geometry BEM.")
    if rating["estimated_geometry"]:
        block("estimated_geometry", "Geometry is inferred. Pressure, cavitation and FEM results are estimates.")
    if not rating["bem_panel_sensitivity"]["within_limits"]:
        block("bem_panel_sensitivity", "BEM loads or trailing-edge pressure failed the two-grid sensitivity check.")
    if rating["engine"]["status"] == "outside_envelope":
        block("engine_load", "Required speed or service brake power lies outside the specified engine envelope.")
    if rating["torque_Nm"] <= 0 or rating["thrust_N"] <= 0 or not 0 <= rating["eta_0"] <= 1:
        block("operating_point", "Operating point is outside the forward propulsion regime.")
    if not (cav_urn_summary.get("sheet_cavity_bem") or {}).get("converged"):
        block("cavity_convergence", "Sheet cavity volume did not converge. Erosion and noise estimates are provisional.")
    if not math.isfinite(eri_val) or not 0 <= eri_val < 1:
        block("erosion_risk", "Cavitation erosion risk is missing or outside the screening limit.")
    if not strength_summary["class_compliant"]:
        failed_gate_ids.append("scantlings")
    hard_gates_ok = bool(dc_client.get("hard_gates_passed") and not failed_gate_ids)
    dc_client.update(hard_gates_passed=hard_gates_ok, failed_gate_ids=failed_gate_ids)
    if not hard_gates_ok and dc_client.get("overall_verdict") != "NON_COMPLIANT":
        dc_client["overall_verdict"] = "INCOMPLETE"

    unsteady_summary = {
        k: v for k, v in bem_unsteady.items()
        if k not in ("cp_key_theta", "key_blade_strip_forces_theta_cfd", "cavity_thickness_m")
    }
    cand_client = {
        "id": "CLIENT_IMPORTED",
        "stage": "client_imported",
        "Z": int(geom.Z),
        "D_m": float(geom.D_m),
        "rpm": float(rpm),
        "AE_A0": float(geom.expanded_area_ratio),
        "P_D_07R": float(geom.pitch_07_over_D),
        "skew_tip_deg": float(geom.skew_tip_deg),
        "P_D_kW": rating["delivered_power_W"] / 1000.0,
        "dp_1BPF_kPa": float(pulses["Delta_p_1BPF_kPa"]),
        "back_cavitation_pct": float(unsteady_summary.get("back_cavitation_max_pct") or 0.0),
        "eta_0": rating["eta_0"],
        "eta_D": eta_d,
        "feasible": hard_gates_ok,
        "is_pareto": True,
        "is_winner": True,
        "params": {},
    }

    res_kwargs: Dict[str, Any] = dict(
        spec=spec,
        geometry_running=geom,
        geometry_unloaded=geom_unloaded,
        wake_summary=wake.summary(),
        candidates=[cand_client],
        lifting_line=lift_summary,
        sections_report={"mode": str(geom.metadata.get("import_source", "client_imported"))},
        vlm_report={"mode": "client_fixed_geometry"},
        bem3d_steady=bem_steady_dict,
        bem3d_unsteady=unsteady_summary,
        acoustics=acoustics_dict,
        strength=strength_summary,
        iso484=iso_dict,
        cad_files=cad_files,
        bseries_benchmark=bseries_bench,
        parametric_optimization={"enabled": False, "candidates": [cand_client]},
        twin_summary={},
        rans_bem_coupling={"enabled": False},
        cpp_combinator={},
        cavitation_urn=cav_urn_summary,
        multifidelity={"enabled": False},
        nozzle_esd={},
        bollard_report=bollard_summary,
        rudder_report=rudder_summary,
        radial_nurbs=nurbs_payload,
        sdf_audit=sdf_summary,
        converged=hard_gates_ok,
        iterations=1,
        warnings=warnings,
    )
    res_fields = getattr(BladeDesignResult, "__dataclass_fields__", {})
    if "design_checks" in res_fields:
        res_kwargs["design_checks"] = dc_client
    if "bottleneck_gates" in res_fields and failed_gate_ids:
        res_kwargs["bottleneck_gates"] = failed_gate_ids
    res = BladeDesignResult(**res_kwargs)
    if "design_checks" not in res_fields:
        setattr(res, "design_checks", dc_client)
    if write_dossier and out_dir is not None:
        dos_files = dossier.generate_dossier(res, Path(out_dir))
        res.cad_files.update(dos_files)
    return res


def _is_num(val: Any) -> bool:
    try:
        x = float(str(val).strip())
        return math.isfinite(x)
    except Exception:
        return False


def _norm_col(raw: str) -> str:
    return "".join(ch for ch in raw.lower() if ch.isalnum() or ch == "_").replace("_", "")


def _pick(row: Dict[str, float], keys: Tuple[str, ...], default: Optional[float] = None) -> Optional[float]:
    for k in keys:
        if k in row:
            return float(row[k])
    return default
