"""
blade_plots.py — Interactive ``pyqtgraph`` Engineering Plot Suite for 3D Marine Propeller Synthesis & Certification.

Provides five Adriti-styled interactive analysis widgets embedded in ``BladeDesignPanel``:
1. ``ClickableParetoWidget`` — Multi-objective Sobol DoE / Pareto / Hilleary TSearch scatter explorer with live 3D rotor preview on click.
2. ``CavityPolarWidget`` — Smooth 360-deg azimuthal sheet-cavity thickness disk ``delta_cav(r, theta)`` on a 180x180 polar grid.
3. ``URNSpectrumWidget`` — 1/3-octave Underwater Radiated Noise (URN) spectrum (10 Hz - 20 kHz) with FW-H tones & 4 class limit overlays.
4. ``CampbellDiagramWidget`` — Wet/dry Tet10 modal resonance diagram with 1x..4x BPF fan & +-15% DNV exclusion bands.
5. ``LiveRansMonitorWidget`` — Live PyFluent 2026 R1 RANS residual + ``K_T / 10K_Q`` convergence & open-water ``J`` curve monitor.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres.blade import cavitation_urn as cav_mod
from hullres.blade import fspline
from hullres.blade.frames import blade_angles, cfd_to_cylindrical, section_to_3d_cylindrical

from .. import theme
from ..widgets import button, flow, guard_plot, hbox
from .solve_monitors import export_plot_data

NAVY_HEX = "#1B365D"
GRID_HEX = "#E2E8F0"
BORDER_HEX = "#CBD5E1"
AXIS_TEXT_HEX = "#334155"


def _style_academic_plot(
    pw: pg.PlotWidget,
    title_text: str,
    xlabel: str,
    ylabel: str,
    *,
    min_height: int = 300,
    add_legend: bool = True,
) -> pg.PlotWidget:
    """Apply crisp Adriti academic light theme to a ``pyqtgraph.PlotWidget``."""
    pw.setBackground("#FFFFFF")
    pi = pw.getPlotItem()
    pi.setTitle(title_text, color=NAVY_HEX, size="10.5pt", bold=True)
    for ax_name in ("bottom", "left"):
        ax = pi.getAxis(ax_name)
        ax.setPen(pg.mkPen(NAVY_HEX, width=1.2))
        ax.setTextPen(pg.mkPen(AXIS_TEXT_HEX))
    pi.setLabel("bottom", xlabel, color=NAVY_HEX)
    pi.setLabel("left", ylabel, color=NAVY_HEX)
    pi.showGrid(x=True, y=True, alpha=0.65)
    pi.getAxis("bottom").setGrid(160)
    pi.getAxis("left").setGrid(160)
    vb = pi.getViewBox()
    vb.setBackgroundColor("#FFFFFF")
    vb.setBorder(pg.mkPen(BORDER_HEX, width=1.0))
    pw.setMinimumHeight(min_height)
    if add_legend:
        pi.addLegend(
            offset=(10, 10),
            labelTextColor=AXIS_TEXT_HEX,
            brush=pg.mkBrush(255, 255, 255, 225),
            pen=pg.mkPen(GRID_HEX, width=1.0),
        )
    try:
        act = QtGui.QAction("Export chart data (CSV / JSON)…", pw)
        act.triggered.connect(lambda _c=False, w=pw, t=title_text: export_plot_data(w, w, t))
        vb.menu.addSeparator()
        vb.menu.addAction(act)
    except Exception:
        pass
    guard_plot(pw)
    return pw


def _info_strip_label(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet(
        f"QLabel {{ background: {theme.C['navy_50']}; color: {NAVY_HEX}; "
        f"border: 1px solid {theme.C['navy_200']}; padding: 5px 10px; font-size: 12px; }}"
    )
    return lab


def _badge_label(text: str = "—") -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setStyleSheet(
        f"QLabel {{ background: #F8FAFC; color: {NAVY_HEX}; border: 1px solid {BORDER_HEX}; "
        f"padding: 4px 10px; font-weight: 700; font-size: 12px; }}"
    )
    return lab


# ============================================================================
# Shared Azimuthal Cavity Reconstruction Helper (used by Polar Plot & 3D Scene)
# ============================================================================


def extract_azimuthal_cavity_grid_mm(
    cavitation_urn: Optional[Dict[str, Any]],
    bem_unsteady: Optional[Dict[str, Any]] = None,
    geom: Any = None,
    *,
    side: str = "back",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract or physically reconstruct 2D azimuthal-radial sheet-cavity thickness & chord bounds:
    returns ``(theta_rad (nt,), r_over_R (nr,), delta_2d_mm (nt, nr), xi_det_2d (nt, nr), xi_close_2d (nt, nr))``.
    """
    is_face = str(side or "back").strip().lower().startswith("f")
    sc = (cavitation_urn or {}).get("sheet_cavity_bem") or {}

    hub_r = float(getattr(geom, "hub_ratio", 0.18) or 0.18)
    D_m = float(getattr(geom, "D_m", 3.6) or 3.6)
    R_m = 0.5 * D_m

    theta_raw = sc.get("theta_rad")
    if theta_raw is None and bem_unsteady:
        theta_raw = bem_unsteady.get("theta_rad")
    theta = (
        np.asarray(theta_raw, dtype=float).ravel()
        if theta_raw is not None and len(theta_raw) >= 4
        else np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    )
    nt = len(theta)

    xr_raw = sc.get("r_over_R")
    if xr_raw is not None and len(xr_raw) >= 3:
        xr = np.asarray(xr_raw, dtype=float).ravel()
    elif geom is not None and getattr(geom, "stations", None):
        xr = np.array([float(s.r_over_R) for s in geom.stations], dtype=float)
    else:
        xr = np.linspace(hub_r + 0.02, 0.99, 12)
    nr = len(xr)

    det_key = "xi_det_face" if is_face else "xi_det_back"
    cls_key = "xi_close_face" if is_face else "xi_close_back"
    lcav_key = "l_cav_face_over_c" if is_face else "l_cav_back_over_c"

    def _coerce_nt_nr(arr_like: Any, default_val: float = 0.0) -> Optional[np.ndarray]:
        if arr_like is None:
            return None
        a = np.asarray(arr_like, dtype=float)
        if a.shape == (nt, nr):
            return a.copy()
        if a.shape == (nr, nt):
            return a.T.copy()
        return None

    xi_det = _coerce_nt_nr(sc.get(det_key))
    xi_close = _coerce_nt_nr(sc.get(cls_key))
    l_cav = _coerce_nt_nr(sc.get(lcav_key))

    # 1. Direct 2D thickness grid if present in cavitation_urn["sheet_cavity_bem"]
    d2d_key = "delta_cav_face_2d_mm" if is_face else "delta_cav_back_2d_mm"
    d3d_key = "delta_cav_face_m" if is_face else "delta_cav_back_m"
    delta_2d_mm = _coerce_nt_nr(sc.get(d2d_key))

    if delta_2d_mm is None and sc.get(d3d_key) is not None:
        d3 = np.asarray(sc[d3d_key], dtype=float)
        if d3.ndim == 3 and d3.shape[0] == nt and d3.shape[1] == nr:
            delta_2d_mm = 1000.0 * np.max(d3, axis=2)

    # 2. Reconstruct exact strip-azimuthal map from V_strip_m3, l_cav_over_c & max_delta_cav_mm
    if delta_2d_mm is None and sc:
        v_strip_key = "V_strip_face_m3" if is_face else "V_strip_back_m3"
        v_strip = _coerce_nt_nr(sc.get(v_strip_key))
        max_d_key = "max_delta_cav_face_mm" if is_face else "max_delta_cav_back_mm"
        max_d_raw = sc.get(max_d_key)

        chords = (
            np.asarray(sc["chord_strips_m"], dtype=float).ravel()
            if sc.get("chord_strips_m") is not None and len(sc["chord_strips_m"]) == nr
            else (
                np.interp(xr, [s.r_over_R for s in geom.stations], [s.chord_m for s in geom.stations])
                if geom is not None and getattr(geom, "stations", None)
                else np.full(nr, 0.24 * D_m)
            )
        )
        drs = (
            np.asarray(sc["dr_strips_m"], dtype=float).ravel()
            if sc.get("dr_strips_m") is not None and len(sc["dr_strips_m"]) == nr
            else np.maximum(np.gradient(xr * R_m), 1e-3)
        )

        if v_strip is not None:
            lc_eff = np.maximum(l_cav if l_cav is not None else 0.25, 0.04)
            # Riabouchinsky sheet profile has mean-to-peak thickness factor ~ 0.64 -> peak ~ 1.56 * V / (l_c * c * dr)
            denom = np.maximum(lc_eff * chords[None, :] * drs[None, :], 1e-8)
            est_mm = 1000.0 * 1.56 * np.maximum(v_strip, 0.0) / denom
            if max_d_raw is not None:
                md_arr = np.asarray(max_d_raw, dtype=float)
                strip_peaks_mm = np.max(md_arr, axis=-1) if md_arr.ndim == 2 and md_arr.shape[0] == nr else md_arr.ravel()
                if len(strip_peaks_mm) == nr:
                    est_peaks = np.max(est_mm, axis=0)
                    scale_r = np.where(est_peaks > 1e-9, strip_peaks_mm / np.maximum(est_peaks, 1e-9), 0.0)
                    est_mm = est_mm * scale_r[None, :]
            delta_2d_mm = np.maximum(est_mm, 0.0)
        else:
            area_key = "face_cav_area_pct" if is_face else "back_cav_area_pct"
            area_pct = np.asarray(sc.get(area_key, np.zeros(nt)), dtype=float).ravel()
            if len(area_pct) == nt and float(np.max(area_pct)) > 1e-6:
                u_span = np.clip((xr - hub_r) / max(1.0 - hub_r, 1e-6), 0.0, 1.0)
                rad_env = (u_span ** 1.4) * np.sqrt(np.maximum(1.0 - 0.85 * u_span, 0.05))
                rad_env /= max(float(np.max(rad_env)), 1e-9)
                peak_mm = 0.35 * float(np.max(area_pct)) * (D_m / 3.6)
                delta_2d_mm = peak_mm * (area_pct[:, None] / max(float(np.max(area_pct)), 1e-9)) * rad_env[None, :]

    # 3. Fallback to unsteady BEM V_cavity_m3 / back_cavitation_max_pct if sheet_cavity_bem was absent
    if delta_2d_mm is None:
        if not is_face and bem_unsteady:
            vcav = bem_unsteady.get("V_cavity_m3")
            b_pct = float(bem_unsteady.get("back_cavitation_max_pct") or 0.0)
            u_span = np.clip((xr - hub_r) / max(1.0 - hub_r, 1e-6), 0.0, 1.0)
            rad_env = np.clip((u_span - 0.35) / 0.65, 0.0, 1.0) ** 1.3 * np.sqrt(np.maximum(1.02 - u_span, 0.04))
            if float(np.max(rad_env)) > 0:
                rad_env /= float(np.max(rad_env))
            if vcav is not None and len(vcav) == nt and float(np.max(vcav)) > 1e-12:
                vc = np.maximum(np.asarray(vcav, dtype=float).ravel(), 0.0)
                peak_mm = max(0.40 * b_pct, 1000.0 * (float(np.max(vc)) / max(0.015 * (D_m ** 2), 1e-6)))
                delta_2d_mm = peak_mm * (vc[:, None] / float(np.max(vc))) * rad_env[None, :]
            elif b_pct > 1e-3:
                az_env = np.exp(-0.5 * (np.sin(0.5 * theta) / 0.28) ** 2)
                delta_2d_mm = (0.42 * b_pct) * az_env[:, None] * rad_env[None, :]
            else:
                delta_2d_mm = np.zeros((nt, nr), dtype=float)
        else:
            delta_2d_mm = np.zeros((nt, nr), dtype=float)

    if xi_det is None:
        xi_det = np.where(delta_2d_mm > 0.02, 0.02, 0.0)
    if xi_close is None:
        if l_cav is not None:
            xi_close = np.clip(xi_det + l_cav, 0.0, 0.98)
        else:
            d_ref = max(float(np.max(delta_2d_mm)), 1.0)
            xi_close = np.where(delta_2d_mm > 0.02, np.clip(0.08 + 0.52 * (delta_2d_mm / d_ref), 0.06, 0.72), 0.0)

    return theta, xr, np.maximum(delta_2d_mm, 0.0), xi_det, xi_close


def _coerce_nt_nr(arr_like: Any, nt: int, nr: int) -> Optional[np.ndarray]:
    if arr_like is None:
        return None
    a = np.asarray(arr_like, dtype=float)
    if a.shape == (nt, nr):
        return a.copy()
    if a.shape == (nr, nt):
        return a.T.copy()
    return None


# ============================================================================
# 1. Clickable Multi-Objective Pareto Explorer
# ============================================================================


class ClickableParetoWidget(QtWidgets.QWidget):
    """Interactive Sobol DoE + Pareto Front + Hilleary TSearch scatter explorer with live 3D blade preview."""

    candidateClicked = Signal(dict)
    restoreWinnerRequested = Signal()

    Y_METRICS: Tuple[Tuple[str, str, str], ...] = (
        ("1×BPF Hull Pulse [kPa]", "dp_1BPF_kPa", "1×BPF Hull Pressure Pulse [kPa]"),
        ("Back Cavitation Area [%]", "back_cavitation_pct", "Back Sheet-Cavitation Area [%]"),
        ("Open-Water Efficiency η_0", "eta_0", "Open-Water Efficiency η_0 [-]"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._candidates: List[Dict[str, Any]] = []
        self._selected_cand: Optional[Dict[str, Any]] = None
        self._pulse_limit_kpa: Optional[float] = None
        self._cav_limit_pct: Optional[float] = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        self.y_combo = QtWidgets.QComboBox()
        for label, key, _ylab in self.Y_METRICS:
            self.y_combo.addItem(label, key)
        self.y_combo.currentIndexChanged.connect(self._redraw)

        self.restore_btn = button(
            "Restore Certified Winner",
            self._on_restore_winner,
            tip="Clear candidate preview and restore the certified winning 3D propeller in the viewport",
        )
        ctrl_bar = hbox(QtWidgets.QLabel("Y-Axis:"), self.y_combo, self.restore_btn, stretch_last=True)
        lay.addWidget(ctrl_bar)

        self.inspector_lab = _info_strip_label(
            "Click any candidate dot on the Pareto scatter plot to preview its 3D blade live in the viewport"
        )
        lay.addWidget(self.inspector_lab)

        self.plot = _style_academic_plot(
            pg.PlotWidget(),
            "Multi-Objective Parametric Optimization & Pareto Frontier",
            "Delivered Shaft Power P_D [kW]",
            self.Y_METRICS[0][2],
            min_height=310,
        )
        lay.addWidget(self.plot, 1)

        self._highlight_ring: Optional[pg.ScatterPlotItem] = None

    @staticmethod
    def _normalize_cand(raw: Dict[str, Any], *, default_id: str, default_stage: str, fallback_geom=None, rpm_fallback: float = 115.0) -> Dict[str, Any]:
        c = dict(raw)
        cid = str(c.get("id") or c.get("design_id") or default_id)
        stage = str(c.get("stage") or default_stage)
        params = c.get("params")
        if not isinstance(params, dict) and fallback_geom is not None:
            p_fit = fspline.analyze_blade_to_fspline(fallback_geom, rpm=float(c.get("rpm") or rpm_fallback))
            params = p_fit.as_dict()
        params = dict(params or {})

        z_val = int(c.get("Z") or params.get("Z") or (fallback_geom.Z if fallback_geom is not None else 5))
        ae_val = float(c.get("AE_A0") or params.get("ae_a0") or (fallback_geom.expanded_area_ratio if fallback_geom is not None else 0.60))
        pd07_val = float(c.get("P_D_07R") or c.get("P_D") or params.get("pd_07") or (fallback_geom.pitch_07_over_D if fallback_geom is not None else 1.0))
        skew_val = float(c.get("skew_tip_deg") or params.get("skew_tip_deg") or (fallback_geom.skew_tip_deg if fallback_geom is not None else 25.0))
        pd_kw = float(c.get("P_D_kW") if c.get("P_D_kW") is not None else float(c.get("P_D_W") or 0.0) / 1000.0)
        pulse_kpa = float(c.get("dp_1BPF_kPa") if c.get("dp_1BPF_kPa") is not None else 0.0)
        cav_pct = float(c.get("back_cavitation_pct") if c.get("back_cavitation_pct") is not None else float(c.get("cav_area_pct") or 0.0))
        eta0 = float(c.get("eta_0") if c.get("eta_0") is not None else float(c.get("eta_viscous") or 0.65))

        return {
            **c,
            "id": cid,
            "design_id": cid,
            "stage": stage,
            "params": params,
            "Z": z_val,
            "AE_A0": ae_val,
            "P_D_07R": pd07_val,
            "skew_tip_deg": skew_val,
            "P_D_kW": pd_kw,
            "dp_1BPF_kPa": pulse_kpa,
            "back_cavitation_pct": cav_pct,
            "eta_0": eta0,
            "feasible": bool(c.get("feasible", True)),
            "is_pareto": bool(c.get("is_pareto", False)),
            "is_baseline": bool(c.get("is_baseline", False)),
            "is_winner": bool(c.get("is_winner", False)),
        }

    @classmethod
    def extract_candidates(cls, res: Any) -> List[Dict[str, Any]]:
        """Extract normalized candidate list from ``res.parametric_optimization`` with graceful fallback."""
        if res is None:
            return []
        c_opt = getattr(res, "parametric_optimization", None) or {}
        g_win = getattr(res, "geometry_running", None)
        rpm_def = float(getattr(getattr(res, "spec", None), "primary_condition", None).shaft_rpm or 115.0) if getattr(res, "spec", None) else 115.0

        raw_list = c_opt.get("candidates")
        out: List[Dict[str, Any]] = []
        if isinstance(raw_list, list) and len(raw_list) > 0:
            for idx, rc in enumerate(raw_list):
                if not isinstance(rc, dict):
                    continue
                cid_raw = str(rc.get("id") or rc.get("design_id") or f"Cand_{idx:03d}")
                st_guess = (
                    "Baseline 000" if ("000" in cid_raw or rc.get("is_baseline"))
                    else ("Certified Winner" if rc.get("is_winner") else ("TSearch" if "tsearch" in cid_raw.lower() else "Sobol DoE"))
                )
                nc = cls._normalize_cand(rc, default_id=cid_raw, default_stage=st_guess, fallback_geom=g_win if rc.get("is_winner") else None, rpm_fallback=rpm_def)
                if "000" in cid_raw and not any(x["is_baseline"] for x in out):
                    nc["is_baseline"] = True
                out.append(nc)
            if not any(x["is_winner"] for x in out) and out:
                out[-1]["is_winner"] = True
            return out

        # Synthesize from baseline_bem / winner_bem / optimum_bem / sobol_history / bem_history / direct result
        sob_hist = list(c_opt.get("sobol_history") or [])
        par_list = list(c_opt.get("pareto_designs") or [])
        bem_hist = list(c_opt.get("bem_history") or [])
        base_d = c_opt.get("baseline_bem")
        win_d = c_opt.get("winner_bem") or c_opt.get("optimum_bem")

        par_ids = {str(p.get("design_id") or p.get("id") or "") for p in par_list if isinstance(p, dict)}
        par_coords = {(round(float(p.get("P_D_kW", 0.0)), 3), round(float(p.get("dp_1BPF_kPa", 0.0)), 4)) for p in par_list if isinstance(p, dict)}

        seen_ids = set()
        for idx, m in enumerate(sob_hist):
            if not isinstance(m, dict):
                continue
            cid = str(m.get("design_id") or f"Sobol_{idx:03d}")
            if "000" in cid and base_d is not None:
                continue
            nc = cls._normalize_cand(m, default_id=cid, default_stage="Sobol DoE", rpm_fallback=rpm_def)
            coord = (round(nc["P_D_kW"], 3), round(nc["dp_1BPF_kPa"], 4))
            if cid in par_ids or coord in par_coords:
                nc["is_pareto"] = True
            seen_ids.add(cid)
            out.append(nc)

        for idx, m in enumerate(bem_hist):
            if not isinstance(m, dict):
                continue
            cid = str(m.get("design_id") or f"BEM_{idx:02d}")
            if cid in seen_ids or "000" in cid or "Optimum" in cid:
                continue
            stg = "TSearch 3D BEM" if "TSearch" in cid else "3D Morino BEM"
            nc = cls._normalize_cand(m, default_id=cid, default_stage=stg, rpm_fallback=rpm_def)
            seen_ids.add(cid)
            out.append(nc)

        if isinstance(base_d, dict):
            b_norm = cls._normalize_cand(base_d, default_id="Design_000_Baseline", default_stage="Baseline 000", rpm_fallback=rpm_def)
            b_norm["is_baseline"] = True
            out.append(b_norm)
        elif getattr(res, "candidates", None):
            # Fallback on direct synthesis explorer candidates
            for idx, ec in enumerate(res.candidates):
                if not isinstance(ec, dict):
                    continue
                p_ec = fspline.analyze_blade_to_fspline(g_win, rpm=float(ec.get("rpm") or rpm_def))
                p_ec.Z = int(ec.get("Z") or g_win.Z)
                p_ec.D_m = float(ec.get("D_m") or g_win.D_m)
                p_ec.ae_a0 = float(ec.get("AE_A0") or g_win.expanded_area_ratio)
                p_ec.pd_07 = float(ec.get("P_D_07") or ec.get("P_D") or g_win.pitch_07_over_D)
                nc = cls._normalize_cand(
                    {
                        "id": f"LL_Cand_Z{p_ec.Z}_{idx+1:02d}",
                        "stage": "Lifting-Line DoE",
                        "params": p_ec.as_dict(),
                        "Z": p_ec.Z,
                        "AE_A0": p_ec.ae_a0,
                        "P_D_07R": p_ec.pd_07,
                        "P_D_kW": float(ec.get("P_D_W") or 0.0) / 1000.0,
                        "dp_1BPF_kPa": float((getattr(res, "acoustics", None) or {}).get("dp_1BPF_kPa") or 1.5),
                        "back_cavitation_pct": float(ec.get("cav_area_pct") or 2.0),
                        "eta_0": float(ec.get("eta_viscous") or 0.65),
                        "feasible": bool(ec.get("cav_ok", True)),
                    },
                    default_id=f"LL_{idx+1:02d}",
                    default_stage="Lifting-Line DoE",
                    rpm_fallback=rpm_def,
                )
                if idx == 0:
                    nc["is_baseline"] = True
                out.append(nc)

        # Certified Winner (incorporating closed-loop ERI/URN mitigation if applied, else winner_bem / optimum_bem)
        mit_improved = bool((((getattr(res, "cavitation_urn", None) or {}).get("mitigation")) or {}).get("improved"))
        if g_win is not None and (mit_improved or not isinstance(win_d, dict)):
            bem_st = getattr(res, "bem3d_steady", None) or {}
            ac_st = getattr(res, "acoustics", None) or {}
            sc_st = ((getattr(res, "cavitation_urn", None) or {}).get("sheet_cavity_bem")) or {}
            p_win = fspline.analyze_blade_to_fspline(g_win, rpm=rpm_def, base_rake_deg=float(getattr(res.spec, "rake_deg", 0.0)))
            fsp_m = (g_win.metadata or {}).get("fspline_params")
            if isinstance(fsp_m, dict):
                for k_f, v_f in fsp_m.items():
                    if hasattr(p_win, k_f) and v_f is not None:
                        setattr(p_win, k_f, v_f)
            p_win.Z = int(g_win.Z)
            p_win.D_m = float(g_win.D_m)
            p_win.ae_a0 = float(g_win.expanded_area_ratio)
            p_win.pd_07 = float(g_win.pitch_07_over_D)
            p_win.skew_tip_deg = float(g_win.skew_tip_deg)
            cav_max = float(np.max(sc_st["back_cav_area_pct"])) if "back_cav_area_pct" in sc_st else float((win_d or {}).get("back_cavitation_pct") or 0.0)
            w_norm = cls._normalize_cand(
                {
                    "id": "Mitigated_Certified_Winner" if mit_improved else "Certified_Winner",
                    "stage": "Mitigated Winner" if mit_improved else "TSearch Winner",
                    "params": p_win.as_dict(),
                    "Z": g_win.Z,
                    "AE_A0": g_win.expanded_area_ratio,
                    "P_D_07R": g_win.pitch_07_over_D,
                    "skew_tip_deg": g_win.skew_tip_deg,
                    "P_D_kW": float(bem_st.get("P_D_W") or 0.0) / 1000.0,
                    "dp_1BPF_kPa": float(ac_st.get("dp_1BPF_kPa") or 0.0),
                    "back_cavitation_pct": cav_max,
                    "eta_0": float(bem_st.get("eta_0") or 0.65),
                    "feasible": True,
                    "is_winner": True,
                },
                default_id="Certified_Winner",
                default_stage="Certified Winner",
                fallback_geom=g_win,
                rpm_fallback=rpm_def,
            )
            w_norm["is_winner"] = True
            out.append(w_norm)
        elif isinstance(win_d, dict):
            w_norm = cls._normalize_cand(win_d, default_id="TSearch_Certified_Winner", default_stage="TSearch Winner", fallback_geom=g_win, rpm_fallback=rpm_def)
            w_norm["is_winner"] = True
            out.append(w_norm)

        # Ensure Pareto flags exist if none were marked
        if out and not any(c["is_pareto"] for c in out):
            feas_idx = [i for i, c in enumerate(out) if c["feasible"]] or list(range(len(out)))
            for i in feas_idx:
                xi, yi = out[i]["P_D_kW"], out[i]["dp_1BPF_kPa"]
                dom = any(
                    (out[j]["P_D_kW"] <= xi and out[j]["dp_1BPF_kPa"] <= yi)
                    and (out[j]["P_D_kW"] < xi or out[j]["dp_1BPF_kPa"] < yi)
                    for j in feas_idx if j != i
                )
                if not dom:
                    out[i]["is_pareto"] = True

        return out

    def populate_from_result(self, res: Any) -> None:
        self._selected_cand = None
        if res is not None and getattr(res, "spec", None) is not None:
            self._pulse_limit_kpa = float(res.spec.max_pressure_pulse_kPa)
            self._cav_limit_pct = float(res.spec.max_back_cavitation_pct)
        else:
            self._pulse_limit_kpa = None
            self._cav_limit_pct = None
        self._candidates = self.extract_candidates(res)
        self.inspector_lab.setText(
            "Click any candidate dot on the Pareto scatter plot to preview its 3D blade live in the viewport"
        )
        self._redraw()

    def _current_y_meta(self) -> Tuple[str, str]:
        idx = max(0, self.y_combo.currentIndex())
        _lbl, key, ylab = self.Y_METRICS[idx]
        return key, ylab

    def _compute_active_pareto_front(self, cands: Sequence[Dict[str, Any]], y_key: str) -> List[Dict[str, Any]]:
        """Compute non-dominated Pareto frontier for ``(minimize P_D_kW, minimize/maximize y_key)``."""
        if y_key == "dp_1BPF_kPa":
            preset = [c for c in cands if c.get("is_pareto")]
            if preset:
                return sorted(preset, key=lambda c: float(c["P_D_kW"]))
        pool = [c for c in cands if c.get("feasible")] or list(cands)
        maximize_y = y_key == "eta_0"
        front: List[Dict[str, Any]] = []
        for i, ci in enumerate(pool):
            xi = float(ci["P_D_kW"])
            yi = -float(ci.get(y_key, 0.0)) if maximize_y else float(ci.get(y_key, 0.0))
            dominated = False
            for j, cj in enumerate(pool):
                if i == j:
                    continue
                xj = float(cj["P_D_kW"])
                yj = -float(cj.get(y_key, 0.0)) if maximize_y else float(cj.get(y_key, 0.0))
                if (xj <= xi and yj <= yi) and (xj < xi or yj < yi):
                    dominated = True
                    break
            if not dominated:
                front.append(ci)
        return sorted(front, key=lambda c: float(c["P_D_kW"]))

    def _redraw(self) -> None:
        pi = self.plot.getPlotItem()
        pi.clear()
        self._highlight_ring = None
        if not self._candidates:
            return

        y_key, y_label = self._current_y_meta()
        pi.setLabel("left", y_label, color=NAVY_HEX)

        pareto_front = self._compute_active_pareto_front(self._candidates, y_key)
        pareto_ids = {id(c) for c in pareto_front}

        infeas = [c for c in self._candidates if not c["feasible"] and not c["is_baseline"] and not c["is_winner"]]
        feas = [
            c for c in self._candidates
            if c["feasible"] and id(c) not in pareto_ids and not c["is_baseline"] and not c["is_winner"]
        ]
        baselines = [c for c in self._candidates if c["is_baseline"] and not c["is_winner"]]
        winners = [c for c in self._candidates if c["is_winner"]]

        def _add_group(items: List[Dict[str, Any]], *, name: str, symbol: str, size: float, brush, pen) -> None:
            if not items:
                return
            xs = [float(c["P_D_kW"]) for c in items]
            ys = [float(c.get(y_key, 0.0)) for c in items]
            sp = pg.ScatterPlotItem(
                x=xs,
                y=ys,
                data=items,
                symbol=symbol,
                size=size,
                brush=brush,
                pen=pen,
                hoverable=True,
                tip=None,
                name=name,
            )
            sp.sigClicked.connect(self._on_scatter_clicked)
            pi.addItem(sp)

        _add_group(
            infeas,
            name="Infeasible Sobol",
            symbol="o",
            size=9,
            brush=pg.mkBrush(248, 250, 252, 80),
            pen=pg.mkPen("#94A3B8", width=1.4),
        )
        _add_group(
            feas,
            name="Feasible Sobol",
            symbol="o",
            size=10,
            brush=pg.mkBrush("#3B82F6"),
            pen=pg.mkPen("#1D4ED8", width=1.2),
        )

        if len(pareto_front) >= 2:
            px = [float(c["P_D_kW"]) for c in pareto_front]
            py = [float(c.get(y_key, 0.0)) for c in pareto_front]
            pi.plot(px, py, pen=pg.mkPen("#D97706", width=2.0, style=Qt.DashLine), name="Pareto Frontier")

        pareto_dots = [c for c in pareto_front if not c["is_winner"] and not c["is_baseline"]]
        _add_group(
            pareto_dots,
            name="Pareto Front",
            symbol="d",
            size=12,
            brush=pg.mkBrush("#F59E0B"),
            pen=pg.mkPen("#92400E", width=1.5),
        )
        _add_group(
            baselines,
            name="Design 000 Baseline",
            symbol="s",
            size=13,
            brush=pg.mkBrush(NAVY_HEX),
            pen=pg.mkPen("#0F172A", width=1.6),
        )
        _add_group(
            winners,
            name="Certified Winner",
            symbol="star",
            size=18,
            brush=pg.mkBrush("#10B981"),
            pen=pg.mkPen("#065F46", width=1.8),
        )

        if y_key == "dp_1BPF_kPa" and self._pulse_limit_kpa is not None:
            lim_line = pg.InfiniteLine(
                pos=float(self._pulse_limit_kpa),
                angle=0,
                pen=pg.mkPen("#DC2626", width=1.3, style=Qt.DotLine),
                label=f"ISO Pulse Limit {self._pulse_limit_kpa:.2f} kPa",
                labelOpts={"position": 0.85, "color": "#DC2626"},
            )
            pi.addItem(lim_line)
        elif y_key == "back_cavitation_pct" and self._cav_limit_pct is not None:
            lim_line = pg.InfiniteLine(
                pos=float(self._cav_limit_pct),
                angle=0,
                pen=pg.mkPen("#DC2626", width=1.3, style=Qt.DotLine),
                label=f"Back Cav Limit {self._cav_limit_pct:.1f}%",
                labelOpts={"position": 0.85, "color": "#DC2626"},
            )
            pi.addItem(lim_line)

        if self._selected_cand is not None:
            self._draw_highlight_ring(self._selected_cand)

    def _draw_highlight_ring(self, cand: Dict[str, Any]) -> None:
        pi = self.plot.getPlotItem()
        if self._highlight_ring is not None:
            try:
                pi.removeItem(self._highlight_ring)
            except Exception:
                pass
            self._highlight_ring = None
        y_key, _ = self._current_y_meta()
        xv = float(cand["P_D_kW"])
        yv = float(cand.get(y_key, 0.0))
        self._highlight_ring = pg.ScatterPlotItem(
            x=[xv],
            y=[yv],
            symbol="o",
            size=24,
            brush=pg.mkBrush(245, 158, 11, 45),
            pen=pg.mkPen("#DC2626", width=2.6),
        )
        self._highlight_ring.setZValue(50)
        pi.addItem(self._highlight_ring)

    def _on_scatter_clicked(self, _scatter_item, points, *_args) -> None:
        if points is None or len(points) == 0:
            return
        cand = points[0].data()
        if isinstance(cand, dict):
            self.select_candidate(cand)

    def select_candidate(self, cand_or_index: Any) -> Optional[Dict[str, Any]]:
        """Programmatically or interactively select a Pareto candidate, update inspector, and emit ``candidateClicked``."""
        if isinstance(cand_or_index, int):
            if not (0 <= cand_or_index < len(self._candidates)):
                return None
            cand = self._candidates[cand_or_index]
        elif isinstance(cand_or_index, dict):
            cand = cand_or_index
        else:
            return None

        self._selected_cand = cand
        self._draw_highlight_ring(cand)
        self.inspector_lab.setText(
            f"ID: {cand['id']}  |  Stage: {cand['stage']}  |  Z = {cand['Z']}  |  "
            f"AE/A0 = {cand['AE_A0']:.3f}  |  P/D(0.7R) = {cand['P_D_07R']:.3f}  |  "
            f"Skew = {cand['skew_tip_deg']:.1f}°  |  P_D = {cand['P_D_kW']:.1f} kW  |  "
            f"Pulse = {cand['dp_1BPF_kPa']:.2f} kPa"
        )
        self.candidateClicked.emit(dict(cand))
        return cand

    def _on_restore_winner(self) -> None:
        self._selected_cand = None
        if self._highlight_ring is not None:
            try:
                self.plot.getPlotItem().removeItem(self._highlight_ring)
            except Exception:
                pass
            self._highlight_ring = None
        self.inspector_lab.setText(
            "Restored Certified Winner in 3D viewport · Click any candidate dot to preview another variant."
        )
        self.restoreWinnerRequested.emit()


# ============================================================================
# 2. 360-deg Azimuthal Sheet-Cavity Polar Disk Widget
# ============================================================================


class CavityPolarWidget(QtWidgets.QWidget):
    """Interactive 360-deg azimuthal sheet-cavity thickness map ``delta_cav(r, theta)`` on a 180x180 Cartesian disk."""

    DISK_RES: int = 180
    CAVITY_STOPS = np.array([0.0, 0.22, 0.50, 0.78, 1.0], dtype=float)
    CAVITY_HEX = ("#F8FAFC", "#38BDF8", "#0284C7", "#F59E0B", "#DC2626")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._res = None
        self._hub_ratio: float = 0.18
        self._disk_values_mm: np.ndarray = np.full((self.DISK_RES, self.DISK_RES), np.nan, dtype=float)
        self._vmax_mm: float = 1.0

        rgb_stops = np.array(
            [[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16), 255] for h in self.CAVITY_HEX],
            dtype=np.ubyte,
        )
        self._cmap = pg.ColorMap(pos=self.CAVITY_STOPS, color=rgb_stops)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        self.side_combo = QtWidgets.QComboBox()
        self.side_combo.addItem("Suction Side (Back) δ_cav [mm]", "back")
        self.side_combo.addItem("Pressure Side (Face) δ_cav [mm]", "face")
        self.side_combo.currentIndexChanged.connect(self._redraw)

        self.summary_badge = _badge_label("Max δ_cav: — mm  ·  Max Back Area: —%  ·  ERI: —")
        lay.addWidget(flow(self.side_combo, self.summary_badge))

        self.hover_lab = _info_strip_label("θ = —° [0° = 12 o'clock TDC], r/R = —, δ_cav = — mm")
        lay.addWidget(self.hover_lab)

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground("#FFFFFF")
        self.glw.setMinimumHeight(330)
        guard_plot(self.glw)

        self.polar_plot = self.glw.addPlot(row=0, col=0)
        self.polar_plot.setTitle("360° Azimuthal Sheet-Cavity Thickness δ_cav(r, θ)", color=NAVY_HEX, size="10.5pt", bold=True)
        self.polar_plot.setAspectLocked(True, ratio=1.0)
        self.polar_plot.setRange(xRange=(-1.22, 1.22), yRange=(-1.20, 1.22), padding=0.0)
        self.polar_plot.getAxis("bottom").setLabel("Starboard (+x/R = r/R · sin θ)", color=NAVY_HEX)
        self.polar_plot.getAxis("left").setLabel("Vertical (+y/R = r/R · cos θ)", color=NAVY_HEX)
        for ax_n in ("bottom", "left"):
            self.polar_plot.getAxis(ax_n).setPen(pg.mkPen(NAVY_HEX, width=1.1))
            self.polar_plot.getAxis(ax_n).setTextPen(pg.mkPen(AXIS_TEXT_HEX))
        self.polar_plot.getViewBox().setBorder(pg.mkPen(BORDER_HEX, width=1.0))

        self.img_item = pg.ImageItem(axisOrder="col-major")
        self.polar_plot.addItem(self.img_item)

        self.colorbar = pg.ColorBarItem(
            values=(0.0, 1.0),
            colorMap=self._cmap,
            label="Sheet Cavity δ_cav [mm]",
            interactive=False,
            width=16,
        )
        self.colorbar.getAxis("right").setPen(pg.mkPen(NAVY_HEX, width=1.0))
        self.colorbar.getAxis("right").setTextPen(pg.mkPen(AXIS_TEXT_HEX))
        self.colorbar.getAxis("right").setLabel("δ_cav [mm]", color=NAVY_HEX)
        self.glw.addItem(self.colorbar, row=0, col=1)

        lay.addWidget(self.glw, 1)
        self.glw.scene().sigMouseMoved.connect(self._on_scene_mouse_moved)

    def populate_from_result(self, res: Any) -> None:
        self._res = res
        if res is not None and getattr(res, "geometry_running", None) is not None:
            self._hub_ratio = float(res.geometry_running.hub_ratio)
        self._redraw()

    def _redraw(self) -> None:
        self.polar_plot.clear()
        self.polar_plot.addItem(self.img_item)

        res = self._res
        if res is None:
            return
        geom = res.geometry_running
        self._hub_ratio = float(geom.hub_ratio)
        side = str(self.side_combo.currentData() or "back")
        cav_urn = getattr(res, "cavitation_urn", None) or {}
        sc = cav_urn.get("sheet_cavity_bem") or {}
        eri_d = cav_urn.get("erosion") or {}

        theta_src, xr_src, delta_2d_mm, _, _ = extract_azimuthal_cavity_grid_mm(
            cav_urn, getattr(res, "bem3d_unsteady", None), geom, side=side,
        )

        # Pad radial domain cleanly across [hub_ratio, 1.0] and wrap azimuth [0, 2*pi]
        xr_pad = np.r_[self._hub_ratio, xr_src, 1.0] if (xr_src[0] > self._hub_ratio + 1e-4 or xr_src[-1] < 0.999) else xr_src
        if len(xr_pad) != len(xr_src):
            d_pad = np.column_stack([delta_2d_mm[:, [0]] * 0.5, delta_2d_mm, delta_2d_mm[:, [-1]] * 0.25])
        else:
            d_pad = delta_2d_mm
        th_wrap = np.r_[theta_src, 2.0 * math.pi]
        d_wrap = np.vstack([d_pad, d_pad[0:1, :]])

        # Interpolate onto 180 x 180 Cartesian disk: x_disk = (r/R)*sin(theta), y_disk = (r/R)*cos(theta)
        n_px = self.DISK_RES
        u_lin = np.linspace(-1.0, 1.0, n_px)
        X, Y = np.meshgrid(u_lin, u_lin, indexing="ij")
        R_disk = np.hypot(X, Y)
        TH_disk = np.arctan2(X, Y) % (2.0 * math.pi)

        # Fast vectorized bilinear lookup on (th_wrap, xr_pad)
        it_hi = np.clip(np.searchsorted(th_wrap, TH_disk), 1, len(th_wrap) - 1)
        it_lo = it_hi - 1
        wt = np.clip((TH_disk - th_wrap[it_lo]) / np.maximum(th_wrap[it_hi] - th_wrap[it_lo], 1e-12), 0.0, 1.0)

        ir_hi = np.clip(np.searchsorted(xr_pad, np.clip(R_disk, xr_pad[0], xr_pad[-1])), 1, len(xr_pad) - 1)
        ir_lo = ir_hi - 1
        wr = np.clip((R_disk - xr_pad[ir_lo]) / np.maximum(xr_pad[ir_hi] - xr_pad[ir_lo], 1e-12), 0.0, 1.0)

        v00 = d_wrap[it_lo, ir_lo]
        v10 = d_wrap[it_hi, ir_lo]
        v01 = d_wrap[it_lo, ir_hi]
        v11 = d_wrap[it_hi, ir_hi]
        interp_mm = (1.0 - wt) * ((1.0 - wr) * v00 + wr * v01) + wt * ((1.0 - wr) * v10 + wr * v11)
        interp_mm = np.maximum(interp_mm, 0.0)

        in_annulus = (R_disk >= self._hub_ratio) & (R_disk <= 1.0)
        in_hub = R_disk < self._hub_ratio
        self._disk_values_mm = np.where(in_annulus, interp_mm, np.nan)

        peak_mm = float(np.nanmax(self._disk_values_mm)) if np.any(in_annulus) else 0.0
        self._vmax_mm = max(peak_mm, 0.50)

        norm_v = np.clip(np.where(in_annulus, interp_mm, 0.0) / self._vmax_mm, 0.0, 1.0)
        rgba = self._cmap.map(norm_v, mode="byte").reshape(n_px, n_px, 4)
        rgba[in_hub] = np.array([226, 232, 240, 235], dtype=np.ubyte)
        rgba[R_disk > 1.0] = np.array([255, 255, 255, 0], dtype=np.ubyte)

        self.img_item.setImage(rgba, autoLevels=False)
        self.img_item.setRect(QtCore.QRectF(-1.0, -1.0, 2.0, 2.0))
        self.colorbar.setLevels((0.0, self._vmax_mm))

        # Concentric radii at r/R = hub, 0.5, 0.7, 0.9, 1.0
        ang_c = np.linspace(0.0, 2.0 * math.pi, 181)
        for rad_r in (self._hub_ratio, 0.5, 0.7, 0.9, 1.0):
            if rad_r < self._hub_ratio - 1e-4:
                continue
            is_bound = abs(rad_r - self._hub_ratio) < 1e-4 or abs(rad_r - 1.0) < 1e-4
            pen_c = pg.mkPen(NAVY_HEX, width=1.6) if is_bound else pg.mkPen("#94A3B8", width=1.0, style=Qt.DashLine)
            self.polar_plot.plot(rad_r * np.sin(ang_c), rad_r * np.cos(ang_c), pen=pen_c)

        # Spoke lines every 30 deg
        for deg_s in range(0, 360, 30):
            th_s = math.radians(deg_s)
            xs_l = [self._hub_ratio * math.sin(th_s), 1.0 * math.sin(th_s)]
            ys_l = [self._hub_ratio * math.cos(th_s), 1.0 * math.cos(th_s)]
            self.polar_plot.plot(xs_l, ys_l, pen=pg.mkPen("#CBD5E1", width=0.9, style=Qt.DotLine))

        # Projected Z-blade outline contours
        self._draw_blade_contours(geom)

        # Azimuthal cardinal annotations
        for txt, px, py, anch in (
            ("0° TDC (Wake Peak)", 0.0, 1.13, (0.5, 0.5)),
            ("180° BDC", 0.0, -1.13, (0.5, 0.5)),
            ("90° Stbd", 1.13, 0.0, (0.0, 0.5)),
            ("270° Port", -1.13, 0.0, (1.0, 0.5)),
        ):
            ti = pg.TextItem(txt, color=NAVY_HEX, anchor=anch)
            ti.setFont(theme.body_font(11, bold=True))
            ti.setPos(px, py)
            self.polar_plot.addItem(ti)

        max_back_pct = (
            float(np.max(sc["back_cav_area_pct"]))
            if "back_cav_area_pct" in sc
            else float((getattr(res, "bem3d_unsteady", None) or {}).get("back_cavitation_max_pct") or 0.0)
        )
        eri_val = float(eri_d.get("erosion_risk_index") or 0.0)
        self.summary_badge.setText(
            f"Max δ_cav: {peak_mm:.2f} mm  ·  Max Back Area: {max_back_pct:.2f}%  ·  ERI: {eri_val:.3f}"
        )

    def _draw_blade_contours(self, geom: Any) -> None:
        if geom is None or not getattr(geom, "stations", None):
            return
        R = max(float(geom.R_m), 1e-9)
        dc = geom.disk_center_cfd_m
        yp, zp = float(dc[1]), float(dc[2])
        thetas = blade_angles(geom.Z, hand=geom.hand, theta0=0.0)
        for idx_b, th_b in enumerate(thetas):
            le_pts = []
            te_pts = []
            for st in geom.stations:
                p_le = section_to_3d_cylindrical(
                    np.array([st.s_upper[0]]), np.array([st.y_upper[0]]),
                    r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad, rake_gen_m=st.rake_gen_m,
                    hand=geom.hand, theta_blade_rad=float(th_b), disk_center=dc,
                )[0]
                p_te = section_to_3d_cylindrical(
                    np.array([st.s_upper[-1]]), np.array([st.y_upper[-1]]),
                    r=st.r_m, phi_rad=st.phi_rad, skew_rad=st.skew_rad, rake_gen_m=st.rake_gen_m,
                    hand=geom.hand, theta_blade_rad=float(th_b), disk_center=dc,
                )[0]
                le_pts.append(((p_le[1] - yp) / R, (p_le[2] - zp) / R))
                te_pts.append(((p_te[1] - yp) / R, (p_te[2] - zp) / R))
            loop = le_pts + te_pts[::-1] + [le_pts[0]]
            lx = [p[0] for p in loop]
            ly = [p[1] for p in loop]
            pen_b = pg.mkPen(NAVY_HEX, width=1.6) if idx_b == 0 else pg.mkPen("#475569", width=1.1, style=Qt.DashLine)
            self.polar_plot.plot(lx, ly, pen=pen_b)

    def _on_scene_mouse_moved(self, pos) -> None:
        vb = self.polar_plot.getViewBox()
        if not self.polar_plot.sceneBoundingRect().contains(pos):
            return
        pt = vb.mapSceneToView(pos)
        self.update_hover_at_disk_xy(float(pt.x()), float(pt.y()))

    def update_hover_at_disk_xy(self, x_d: float, y_d: float) -> str:
        r_ov_r = math.hypot(x_d, y_d)
        th_deg = math.degrees(math.atan2(x_d, y_d)) % 360.0
        n_px = self.DISK_RES
        ix = int(np.clip(round(0.5 * (x_d + 1.0) * (n_px - 1)), 0, n_px - 1))
        iy = int(np.clip(round(0.5 * (y_d + 1.0) * (n_px - 1)), 0, n_px - 1))
        val = float(self._disk_values_mm[ix, iy])
        if r_ov_r < self._hub_ratio:
            txt = f"θ = {th_deg:05.1f}° [0° = 12 o'clock TDC], r/R = {r_ov_r:.3f} (Hub bossing)"
        elif r_ov_r > 1.0 or not math.isfinite(val):
            txt = f"θ = {th_deg:05.1f}° [0° = 12 o'clock TDC], r/R = {r_ov_r:.3f} (Outside rotor disk)"
        else:
            txt = f"θ = {th_deg:05.1f}° [0° = 12 o'clock TDC], r/R = {r_ov_r:.3f}, δ_cav = {val:.3f} mm"
        self.hover_lab.setText(txt)
        return txt


# ============================================================================
# 3. 1/3-Octave Underwater Radiated Noise (URN) Spectrum Widget
# ============================================================================


class URNSpectrumWidget(QtWidgets.QWidget):
    """Interactive 1/3-octave Underwater Radiated Noise (10 Hz - 10+ kHz) spectrum with class limit overlays."""

    CLASS_CURVES: Tuple[Tuple[str, str, str, QtCore.Qt.PenStyle], ...] = (
        ("DNV_SILENT_E", "DNV SILENT-E", "#B91C1C", Qt.DashLine),
        ("DNV_SILENT_R", "DNV SILENT-R", "#7C3AED", Qt.DashDotLine),
        ("ABS_URN", "ABS URN", "#047857", Qt.DashLine),
        ("IMO_MEPC833", "IMO MEPC.833", "#B45309", Qt.DotLine),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._urn: Dict[str, Any] = {}
        self._f_hz: np.ndarray = np.array([], dtype=float)
        self._spl_total_db: np.ndarray = np.array([], dtype=float)
        self._primary_limit_db: np.ndarray = np.array([], dtype=float)
        self._active_notation: str = "DNV_SILENT_E"

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        self.limit_cbs: Dict[str, QtWidgets.QCheckBox] = {}
        cb_widgets: List[QtWidgets.QWidget] = [QtWidgets.QLabel("Class Limits:")]
        for code, label, _color, _st in self.CLASS_CURVES:
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(code in ("DNV_SILENT_E", "IMO_MEPC833"))
            cb.toggled.connect(self._redraw)
            self.limit_cbs[code] = cb
            cb_widgets.append(cb)
        self.summary_badge = _badge_label("OASPL: — dB  ·  Margin: — dB")
        cb_widgets.append(self.summary_badge)
        lay.addWidget(flow(*cb_widgets))

        self.hover_lab = _info_strip_label("Hover spectrum: f = — Hz  ·  SPL = — dB re 1 µPa² @ 1 m  ·  Margin = — dB")
        lay.addWidget(self.hover_lab)

        self.plot = _style_academic_plot(
            pg.PlotWidget(),
            "1/3-Octave Underwater Radiated Noise (URN) Source Level Spectrum",
            "1/3-Octave Center Frequency f [Hz]",
            "Source Level SPL [dB re 1 µPa² @ 1 m]",
            min_height=310,
        )
        self.plot.getPlotItem().setLogMode(x=True, y=False)
        lay.addWidget(self.plot, 1)

        self._vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#94A3B8", width=1.0, style=Qt.DashLine))
        self._hline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#94A3B8", width=1.0, style=Qt.DashLine))
        self.plot.scene().sigMouseMoved.connect(self._on_mouse_moved)

    def populate_from_result(self, res: Any) -> None:
        cav_urn = (getattr(res, "cavitation_urn", None) or {}) if res is not None else {}
        urn = dict(cav_urn.get("urn") or {})
        if not urn and res is not None and getattr(res, "geometry_running", None) is not None:
            # Synthesize physical URN bundle if caller loaded an older result without cavitation_urn
            cond = res.spec.primary_condition
            pbcf_on = bool(getattr(getattr(res.spec, "esd", None), "pbcf_enabled", False))
            bun = cav_mod.evaluate_cavitation_urn_bundle(
                res.geometry_running,
                cond,
                notation=str(getattr(res.spec, "urn_notation", "DNV_SILENT_E")),
                n_propellers=int(getattr(res.spec, "n_propellers", 1) or 1),
                pbcf_enabled=pbcf_on,
                n_rad=8,
                n_chord_half=10,
                n_azimuth=18,
                max_cavity_iters=2,
            )
            urn = dict(bun["urn"])

        self._urn = urn
        if urn:
            not_key = str(urn.get("notation") or "DNV_SILENT_E").strip().upper().replace("-", "_")
            self._active_notation = not_key
            if not_key in self.limit_cbs and not self.limit_cbs[not_key].isChecked():
                self.limit_cbs[not_key].blockSignals(True)
                self.limit_cbs[not_key].setChecked(True)
                self.limit_cbs[not_key].blockSignals(False)
        self._redraw()

    def _redraw(self) -> None:
        pi = self.plot.getPlotItem()
        pi.clear()
        urn = self._urn
        if not urn:
            return

        f_c = np.asarray(urn.get("f_center_hz", cav_mod.ISO_29_THIRD_OCTAVE_HZ), dtype=float)
        spl_raw = urn.get("spl_1_3_octave_dB")
        if spl_raw is None:
            spl_raw = urn.get("spl_third_octave_dB")
        if spl_raw is None or len(spl_raw) == 0:
            return
        spl_tot = np.asarray(spl_raw, dtype=float)

        # Keep 10 Hz .. 20 kHz (with default X-view focused cleanly across 10 Hz - 10 kHz / 20 kHz)
        self._f_hz = f_c
        self._spl_total_db = spl_tot
        lim_raw = urn.get("limit_curve_dB")
        self._primary_limit_db = (
            np.asarray(lim_raw, dtype=float)
            if lim_raw is not None and len(lim_raw) == len(f_c)
            else cav_mod._urn_class_limit_curve_dB(f_c, self._active_notation)
        )

        valid_tot = np.isfinite(spl_tot)
        y_floor = max(float(np.min(spl_tot[valid_tot])) - 18.0, 65.0) if np.any(valid_tot) else 75.0

        # Component broadband curves
        for key, label, color, style, width in (
            ("tip_vortex_hump_dB", "Tip-Vortex Hump", "#0284C7", Qt.DashDotLine, 1.8),
            ("sheet_collapse_broadband_dB", "Sheet-Cavity Collapse", "#D97706", Qt.DashLine, 1.8),
            ("bpm_turbulent_te_dB", "BPM Turbulent TE", "#0F766E", Qt.DotLine, 1.7),
        ):
            arr = urn.get(key)
            if arr is not None and len(arr) == len(f_c):
                y_c = np.maximum(np.asarray(arr, dtype=float), y_floor)
                if float(np.max(arr)) > y_floor + 1.0:
                    pi.plot(f_c, y_c, pen=pg.mkPen(color, width=width, style=style), name=label)

        # FW-H Tonal BPF Harmonics (stem lines + markers)
        bpf_f = np.asarray(urn.get("bpf_harmonics_hz") or [], dtype=float)
        bpf_l = np.asarray(urn.get("bpf_harmonics_dB") or [], dtype=float)
        if len(bpf_f) > 0 and len(bpf_f) == len(bpf_l):
            keep_h = (bpf_f >= 8.0) & (bpf_l > y_floor)
            if np.any(keep_h):
                fh = bpf_f[keep_h]
                lh = bpf_l[keep_h]
                stem_x = np.empty(2 * len(fh), dtype=float)
                stem_y = np.empty(2 * len(fh), dtype=float)
                stem_x[0::2] = fh
                stem_x[1::2] = fh
                stem_y[0::2] = y_floor
                stem_y[1::2] = lh
                pi.plot(stem_x, stem_y, connect="pairs", pen=pg.mkPen("#DC2626", width=1.8))
                pi.plot(
                    fh,
                    lh,
                    pen=None,
                    symbol="t1",
                    symbolSize=9,
                    symbolBrush=pg.mkBrush("#DC2626"),
                    symbolPen=pg.mkPen("#7F1D1D", width=1.1),
                    name="FW-H BPF Tones",
                )

        # Total 1/3-octave URN curve
        pi.plot(
            f_c,
            spl_tot,
            pen=pg.mkPen(NAVY_HEX, width=2.7),
            symbol="o",
            symbolSize=5,
            symbolBrush=pg.mkBrush(NAVY_HEX),
            symbolPen=pg.mkPen(NAVY_HEX),
            name="Total 1/3-Oct URN",
        )

        # Class limit overlays
        for code, label, color, style in self.CLASS_CURVES:
            cb = self.limit_cbs.get(code)
            if cb is not None and cb.isChecked():
                lim_y = (
                    self._primary_limit_db
                    if code == self._active_notation and len(self._primary_limit_db) == len(f_c)
                    else cav_mod._urn_class_limit_curve_dB(f_c, code)
                )
                lw = 2.2 if code == self._active_notation else 1.5
                pi.plot(f_c, lim_y, pen=pg.mkPen(color, width=lw, style=style), name=f"Limit: {label}")

        pi.addItem(self._vline, ignoreBounds=True)
        pi.addItem(self._hline, ignoreBounds=True)
        pi.setXRange(math.log10(10.0), math.log10(10000.0), padding=0.03)

        oaspl = float(urn.get("oaspl_dB_re_1uPa_1m") or 0.0)
        mrg = float(urn.get("margin_to_limit_dB") or 0.0)
        status = "PASS" if urn.get("compliant", mrg >= 0.0) else "EXCEEDS"
        self.summary_badge.setText(
            f"OASPL: {oaspl:.1f} dB  ·  {self._active_notation}: {mrg:+.1f} dB ({status})"
        )

    def _on_mouse_moved(self, pos) -> None:
        if len(self._f_hz) == 0 or not self.plot.sceneBoundingRect().contains(pos):
            return
        pt = self.plot.getPlotItem().getViewBox().mapSceneToView(pos)
        log_f = float(pt.x())
        f_query = 10.0 ** np.clip(log_f, 0.5, 4.5)
        self.update_hover_at_hz(f_query)

    def update_hover_at_hz(self, f_query: float) -> str:
        if len(self._f_hz) == 0:
            return ""
        idx = int(np.argmin(np.abs(np.log10(self._f_hz) - math.log10(max(f_query, 1.0)))))
        f_b = float(self._f_hz[idx])
        spl_b = float(self._spl_total_db[idx])
        lim_b = float(self._primary_limit_db[idx])
        mrg_b = lim_b - spl_b
        self._vline.setPos(math.log10(f_b))
        self._hline.setPos(spl_b)
        txt = (
            f"Band f = {f_b:g} Hz  ·  SPL = {spl_b:.1f} dB re 1 µPa² @ 1 m  ·  "
            f"{self._active_notation} Limit = {lim_b:.1f} dB  ·  Margin = {mrg_b:+.1f} dB"
        )
        self.hover_lab.setText(txt)
        return txt


# ============================================================================
# 4. Campbell Resonance & Wet/Dry Modal Diagram Widget
# ============================================================================


class CampbellDiagramWidget(QtWidgets.QWidget):
    """Interactive Campbell diagram sweeping shaft speed ``0 .. 1.35 * RPM_design`` against wet/dry natural modes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._res = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        self.summary_badge = _badge_label("f1,wet: — Hz  ·  1×BPF: — Hz  ·  DNV ±15% Margin: —")
        self.hover_lab = _info_strip_label("Hover diagram: Shaft speed n = — RPM  ·  Frequency f = — Hz")
        lay.addWidget(flow(self.summary_badge))
        lay.addWidget(self.hover_lab)

        self.plot = _style_academic_plot(
            pg.PlotWidget(),
            "Campbell Resonance & Wet/Dry Tet10 Modal Diagram",
            "Shaft Speed n [RPM]",
            "Frequency f [Hz]",
            min_height=310,
        )
        lay.addWidget(self.plot, 1)
        self.plot.scene().sigMouseMoved.connect(self._on_mouse_moved)

    def populate_from_result(self, res: Any) -> None:
        self._res = res
        pi = self.plot.getPlotItem()
        pi.clear()
        if res is None or getattr(res, "geometry_running", None) is None:
            return

        geom = res.geometry_running
        Z = int(geom.Z)
        rpm_des = float(res.spec.primary_condition.shaft_rpm or 120.0)
        rpm_max = 1.35 * max(rpm_des, 10.0)
        n_sweep = np.linspace(0.0, rpm_max, 120)

        st = getattr(res, "strength", None) or {}
        mod = st.get("modal_analysis") or {}
        f_wet = [float(x) for x in (mod.get("f_wet_hz") or [])[:4]]
        f_dry = [float(x) for x in (mod.get("f_dry_hz") or [])[:2]]
        if not f_wet:
            bpf1_est = Z * rpm_des / 60.0
            f_wet = [round(3.8 * bpf1_est, 1), round(6.5 * bpf1_est, 1), round(9.4 * bpf1_est, 1)]
            f_dry = [round(1.55 * f_wet[0], 1), round(1.50 * f_wet[1], 1)]

        # 1. Shaded +-15% DNV resonance exclusion bands + Wet natural frequency lines
        wet_colors = ("#0F766E", "#0369A1", "#1D4ED8", "#047857")
        for idx_w, fw in enumerate(f_wet):
            band = pg.LinearRegionItem(
                values=(0.85 * fw, 1.15 * fw),
                orientation="horizontal",
                brush=pg.mkBrush(15, 118, 110, 26 if idx_w == 0 else 16),
                pen=pg.mkPen(15, 118, 110, 75, style=Qt.DotLine),
                movable=False,
            )
            band.setZValue(-10)
            pi.addItem(band)
            pi.plot(
                [0.0, rpm_max],
                [fw, fw],
                pen=pg.mkPen(wet_colors[idx_w % len(wet_colors)], width=2.2 if idx_w == 0 else 1.7),
                name=f"Wet Mode {idx_w + 1} ({fw:.1f} Hz)",
            )

        # 2. Dry natural frequencies f_dry_hz[0..1]
        for idx_d, fd in enumerate(f_dry):
            pi.plot(
                [0.0, rpm_max],
                [fd, fd],
                pen=pg.mkPen("#64748B", width=1.5, style=Qt.DashLine),
                name=f"Dry Mode {idx_d + 1} ({fd:.1f} Hz)",
            )

        # 3. Excitation order fan: 1xBPF .. 4xBPF
        order_styles = (
            (1, NAVY_HEX, Qt.SolidLine, 2.3),
            (2, "#2563EB", Qt.SolidLine, 1.9),
            (3, "#D97706", Qt.DashLine, 1.7),
            (4, "#9333EA", Qt.DashDotLine, 1.5),
        )
        op_pts_x: List[float] = []
        op_pts_y: List[float] = []
        for k_ord, col, pstyle, lw in order_styles:
            f_line = (float(k_ord * Z) * n_sweep) / 60.0
            pi.plot(
                n_sweep,
                f_line,
                pen=pg.mkPen(col, width=lw, style=pstyle),
                name=f"{k_ord}×BPF ({k_ord * Z}n/60)",
            )
            op_pts_x.append(rpm_des)
            op_pts_y.append((float(k_ord * Z) * rpm_des) / 60.0)

        # 4. Operating RPM vertical dashed line & intersection markers
        op_line = pg.InfiniteLine(
            pos=rpm_des,
            angle=90,
            pen=pg.mkPen("#DC2626", width=1.8, style=Qt.DashLine),
            label=f"Design {rpm_des:.1f} RPM",
            labelOpts={"position": 0.90, "color": "#DC2626"},
        )
        pi.addItem(op_line)
        pi.plot(
            op_pts_x,
            op_pts_y,
            pen=None,
            symbol="o",
            symbolSize=8,
            symbolBrush=pg.mkBrush("#DC2626"),
            symbolPen=pg.mkPen("#FFFFFF", width=1.2),
        )

        f1_w = float(f_wet[0])
        f_1bpf = float(Z) * rpm_des / 60.0
        min_sep = float(mod.get("min_separation_margin_pct") or (abs(f1_w - f_1bpf) / max(f_1bpf, 1e-6) * 100.0))
        res_ok = bool(mod.get("resonance_free_15pct_dnv", min_sep >= 15.0))

        callout = pg.TextItem(
            f"Min BPF Margin: {min_sep:.1f}% ({'PASS ≥15%' if res_ok else 'CHECK <15%'})",
            color="#065F46" if res_ok else "#B45309",
            anchor=(0.0, 1.0),
            fill=pg.mkBrush(255, 255, 255, 220),
            border=pg.mkPen(BORDER_HEX),
        )
        callout.setPos(0.04 * rpm_max, max(1.18 * f1_w, op_pts_y[-1] * 0.85))
        pi.addItem(callout)

        y_top = max(
            float(op_pts_y[-1]) * 1.12,
            float(f_wet[min(len(f_wet) - 1, 1)]) * 1.22,
            float(f_dry[0]) * 1.10 if f_dry else 0.0,
        )
        pi.setXRange(0.0, rpm_max, padding=0.02)
        pi.setYRange(0.0, max(y_top, 10.0), padding=0.04)

        self.summary_badge.setText(
            f"f1,wet: {f1_w:.1f} Hz  ·  1×BPF: {f_1bpf:.2f} Hz  ·  "
            f"DNV Margin: {min_sep:.1f}% ({'PASS' if res_ok else 'CHECK'})"
        )

    def _on_mouse_moved(self, pos) -> None:
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        pt = self.plot.getPlotItem().getViewBox().mapSceneToView(pos)
        self.hover_lab.setText(f"Shaft speed n = {max(0.0, float(pt.x())):.1f} RPM  ·  Frequency f = {max(0.0, float(pt.y())):.2f} Hz")


# ============================================================================
# 5. Live Fluent 2026 R1 RANS Residual & K_T / 10K_Q Monitor Widget
# ============================================================================


class LiveRansMonitorWidget(QtWidgets.QWidget):
    """Interactive Live Ansys Fluent 2026 R1 RANS Residual & Thrust/Torque / Open-Water Monitor."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._kt_target: float = 0.20
        self._live_iters: List[int] = []
        self._live_cont_log10: List[float] = []
        self._live_mom_log10: List[float] = []
        self._live_kt: List[float] = []
        self._live_kq10: List[float] = []
        self._ow_curve: Dict[str, List[float]] = {}
        self._rans_point: Optional[Dict[str, float]] = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Live Iteration Convergence (Residuals & K_T / 10K_Q)", "live")
        self.mode_combo.addItem("Open-Water Characteristics K_T(J), 10K_Q(J), η_0(J)", "ow_curve")
        self.mode_combo.currentIndexChanged.connect(self._redraw)
        self.status_badge = _badge_label("Ready for 3D RANS Sign-Off or Open-Water Inspection")
        lay.addWidget(flow(self.mode_combo, self.status_badge))

        plots_row = QtWidgets.QWidget()
        pr_lay = QtWidgets.QHBoxLayout(plots_row)
        pr_lay.setContentsMargins(0, 0, 0, 0)
        pr_lay.setSpacing(8)

        self.res_plot = _style_academic_plot(
            pg.PlotWidget(),
            "Log10 Scaled RANS Residuals",
            "Iteration",
            "log₁₀(Scaled Residual)",
            min_height=280,
        )
        self.kt_plot = _style_academic_plot(
            pg.PlotWidget(),
            "Thrust K_T,RANS vs Target & 10·K_Q",
            "Iteration",
            "K_T  /  10·K_Q  [-]",
            min_height=280,
        )
        pr_lay.addWidget(self.res_plot, 1)
        pr_lay.addWidget(self.kt_plot, 1)
        lay.addWidget(plots_row, 1)

    def reset_for_live_run(self, kt_target: float) -> None:
        """Clear live buffers and prepare dual plots for streaming PyFluent 2026 R1 iterations."""
        self._kt_target = float(kt_target)
        self._live_iters.clear()
        self._live_cont_log10.clear()
        self._live_mom_log10.clear()
        self._live_kt.clear()
        self._live_kq10.clear()
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentIndex(0)
        self.mode_combo.blockSignals(False)
        self.status_badge.setText(f"Live RANS running · K_T,target = {self._kt_target:.4f}")
        self._redraw()

    def append_live_sample(self, sample: Dict[str, Any]) -> None:
        """Append one live iteration sample ``{iter, continuity, momentum, KT, KQ10, ...}``."""
        if not isinstance(sample, dict):
            return
        it = int(sample.get("iter") if sample.get("iter") is not None else (sample.get("iteration") or (len(self._live_iters) + 1)))
        res_sub = sample.get("residuals") if isinstance(sample.get("residuals"), dict) else sample

        cont_raw = res_sub.get("continuity")
        mom_raw = res_sub.get("momentum")
        if mom_raw is None:
            m_vals = [float(res_sub[k]) for k in ("x-velocity", "y-velocity", "z-velocity", "x_velocity", "y_velocity", "z_velocity") if res_sub.get(k) is not None]
            mom_raw = max(m_vals) if m_vals else None

        def _to_log10(v: Any) -> float:
            if v is None:
                return float("nan")
            fv = float(v)
            if not math.isfinite(fv):
                return float("nan")
            return math.log10(max(abs(fv), 1e-16)) if fv > -0.25 else fv

        kt_v = sample.get("KT") if sample.get("KT") is not None else sample.get("KT_rans")
        kq10_v = sample.get("KQ10") if sample.get("KQ10") is not None else sample.get("10KQ")
        if kq10_v is None and sample.get("KQ") is not None:
            kq10_v = 10.0 * float(sample["KQ"])
        if sample.get("KT_target") is not None:
            self._kt_target = float(sample["KT_target"])

        self._live_iters.append(it)
        self._live_cont_log10.append(_to_log10(cont_raw))
        self._live_mom_log10.append(_to_log10(mom_raw))
        self._live_kt.append(float(kt_v) if kt_v is not None else float("nan"))
        self._live_kq10.append(float(kq10_v) if kq10_v is not None else float("nan"))

        kt_txt = f"{self._live_kt[-1]:.4f}" if math.isfinite(self._live_kt[-1]) else "—"
        kq_txt = f"{self._live_kq10[-1]:.4f}" if math.isfinite(self._live_kq10[-1]) else "—"
        self.status_badge.setText(
            f"Iter {it}  ·  K_T,RANS = {kt_txt} (target {self._kt_target:.4f})  ·  10K_Q = {kq_txt}"
        )
        self._redraw()

    def populate_from_result(self, res: Any, rans_rep: Optional[Dict[str, Any]] = None) -> None:
        """Populate open-water curves & RANS sign-off point from ``BladeDesignResult`` and optional ``rans_rep``."""
        if res is None:
            return
        rep = rans_rep or getattr(res, "cfd_openwater", None) or {}
        bem = getattr(res, "bem3d_steady", None) or {}
        ll = getattr(res, "lifting_line", None) or {}

        cond = res.spec.primary_condition
        n_rps = max(float(cond.shaft_rpm or 120.0) / 60.0, 1e-4)
        D = float(res.geometry_running.D_m)
        self._kt_target = float(bem.get("KT") or (float(cond.thrust_req_N) / max(float(cond.rho) * (n_rps ** 2) * (D ** 4), 1e-12)))

        # Extract open-water curve from rans CSV if available, else 3D BEM / lifting-line off-design curve
        ow_loaded = False
        csv_p = rep.get("open_water_csv") if isinstance(rep, dict) else None
        if csv_p and Path(csv_p).is_file():
            try:
                from hullres import propeller as pr_mod

                ow_obj = pr_mod.read_table(csv_p)
                eta_arr = np.where(ow_obj.KQ > 1e-12, ow_obj.J * ow_obj.KT / (2.0 * math.pi * ow_obj.KQ), 0.0)
                self._ow_curve = {
                    "J": ow_obj.J.tolist(),
                    "KT": ow_obj.KT.tolist(),
                    "10KQ": (10.0 * ow_obj.KQ).tolist(),
                    "eta_0": np.clip(eta_arr, 0.0, 1.0).tolist(),
                }
                ow_loaded = True
            except Exception:
                ow_loaded = False

        if not ow_loaded:
            ow_raw = bem.get("open_water_curve") or ll.get("open_water_curve") or {}
            if ow_raw.get("J") is not None and ow_raw.get("KT") is not None:
                j_a = np.asarray(ow_raw["J"], dtype=float)
                kt_a = np.asarray(ow_raw["KT"], dtype=float)
                kq10_a = (
                    np.asarray(ow_raw["10KQ"], dtype=float)
                    if ow_raw.get("10KQ") is not None
                    else 10.0 * np.asarray(ow_raw.get("KQ", np.zeros_like(j_a)), dtype=float)
                )
                eta_a = (
                    np.asarray(ow_raw["eta_0"], dtype=float)
                    if ow_raw.get("eta_0") is not None
                    else np.where(kq10_a > 1e-9, j_a * kt_a / (0.2 * math.pi * kq10_a), 0.0)
                )
                self._ow_curve = {
                    "J": j_a.tolist(),
                    "KT": kt_a.tolist(),
                    "10KQ": kq10_a.tolist(),
                    "eta_0": np.clip(eta_a, 0.0, 1.0).tolist(),
                }

        if isinstance(rep, dict) and rep.get("KT_rans") is not None:
            self._rans_point = {
                "J": float(rep.get("J_design") or bem.get("J") or 0.6),
                "KT": float(rep["KT_rans"]),
                "10KQ": float(rep.get("10KQ_rans") or 0.0),
                "eta_0": float(rep.get("eta_0_rans") or 0.0),
            }
            if isinstance(rep.get("live_history"), list) and not self._live_iters:
                for smp in rep["live_history"]:
                    self.append_live_sample(smp)
        else:
            self._rans_point = None

        if not self._live_iters and self._ow_curve:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(1)
            self.mode_combo.blockSignals(False)
            self.status_badge.setText(
                f"Open-Water Curve Ready · K_T,target = {self._kt_target:.4f}"
                + (f" · 3D RANS K_T = {self._rans_point['KT']:.4f}" if self._rans_point else " (Click 'Run PyFluent 3D RANS sign-off' for viscous CFD)")
            )
        self._redraw()

    def _redraw(self) -> None:
        pi_res = self.res_plot.getPlotItem()
        pi_kt = self.kt_plot.getPlotItem()
        pi_res.clear()
        pi_kt.clear()

        # Left Plot: always show live residual history if present (or baseline target guide)
        if self._live_iters:
            it_arr = np.asarray(self._live_iters, dtype=float)
            c_arr = np.asarray(self._live_cont_log10, dtype=float)
            m_arr = np.asarray(self._live_mom_log10, dtype=float)
            ok_c = np.isfinite(c_arr)
            ok_m = np.isfinite(m_arr)
            if np.any(ok_c):
                pi_res.plot(it_arr[ok_c], c_arr[ok_c], pen=pg.mkPen(NAVY_HEX, width=2.2), name="continuity")
            if np.any(ok_m):
                pi_res.plot(it_arr[ok_m], m_arr[ok_m], pen=pg.mkPen("#D97706", width=2.0), name="momentum")
            pi_res.addItem(pg.InfiniteLine(pos=-4.0, angle=0, pen=pg.mkPen("#059669", width=1.2, style=Qt.DotLine)))

        mode = str(self.mode_combo.currentData() or "live")
        if mode == "live" and self._live_iters:
            pi_kt.setTitle("Thrust K_T,RANS vs Target & 10·K_Q", color=NAVY_HEX, size="10.5pt", bold=True)
            pi_kt.setLabel("bottom", "Iteration", color=NAVY_HEX)
            pi_kt.setLabel("left", "K_T  /  10·K_Q  [-]", color=NAVY_HEX)
            it_arr = np.asarray(self._live_iters, dtype=float)
            kt_arr = np.asarray(self._live_kt, dtype=float)
            kq_arr = np.asarray(self._live_kq10, dtype=float)
            pi_kt.plot(
                [float(it_arr[0]), float(max(it_arr[-1], it_arr[0] + 1))],
                [self._kt_target, self._kt_target],
                pen=pg.mkPen("#10B981", width=2.0, style=Qt.DashLine),
                name="K_T,target",
            )
            ok_t = np.isfinite(kt_arr)
            ok_q = np.isfinite(kq_arr)
            if np.any(ok_t):
                pi_kt.plot(it_arr[ok_t], kt_arr[ok_t], pen=pg.mkPen(NAVY_HEX, width=2.4), name="K_T,RANS")
            if np.any(ok_q):
                pi_kt.plot(it_arr[ok_q], kq_arr[ok_q], pen=pg.mkPen("#D97706", width=2.1), name="10·K_Q,RANS")
        elif self._ow_curve.get("J"):
            pi_kt.setTitle("Open-Water Characteristics K_T(J), 10K_Q(J), η_0(J)", color=NAVY_HEX, size="10.5pt", bold=True)
            pi_kt.setLabel("bottom", "Advance Ratio J = V_A / (n·D) [-]", color=NAVY_HEX)
            pi_kt.setLabel("left", "K_T  /  10·K_Q  /  η_0  [-]", color=NAVY_HEX)
            j_a = np.asarray(self._ow_curve["J"], dtype=float)
            kt_a = np.asarray(self._ow_curve["KT"], dtype=float)
            kq_a = np.asarray(self._ow_curve["10KQ"], dtype=float)
            eta_a = np.asarray(self._ow_curve["eta_0"], dtype=float)
            pi_kt.plot(j_a, kt_a, pen=pg.mkPen(NAVY_HEX, width=2.4), name="K_T(J)")
            pi_kt.plot(j_a, kq_a, pen=pg.mkPen("#D97706", width=2.1), name="10·K_Q(J)")
            pi_kt.plot(j_a, eta_a, pen=pg.mkPen("#10B981", width=2.1, style=Qt.DashLine), name="η_0(J)")
            if self._rans_point is not None:
                jp = self._rans_point["J"]
                pi_kt.plot(
                    [jp, jp, jp],
                    [self._rans_point["KT"], self._rans_point["10KQ"], self._rans_point["eta_0"]],
                    pen=None,
                    symbol="star",
                    symbolSize=14,
                    symbolBrush=pg.mkBrush("#DC2626"),
                    symbolPen=pg.mkPen("#7F1D1D", width=1.2),
                    name="3D RANS Sign-Off",
                )
        else:
            pi_kt.plot([0.0, 100.0], [self._kt_target, self._kt_target], pen=pg.mkPen("#10B981", width=2.0, style=Qt.DashLine), name="K_T,target")
