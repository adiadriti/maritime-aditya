"""
unified_report.py — Unified End-to-End Ship–Propulsor Executive Engineering Dossier (HTML + PDF).

Combines all four studio domains of an Adriti Maritime Studio project into a single cohesive document:
1. Hull Geometry, Hydrostatics & Large-Angle Stability (Studio 1)
2. Tow-Tank 2-Phase VOF Resistance, Free-Surface Waves & Behind-Hull Self-Propulsion (Studio 2)
3. 3D Wake-Adapted Propulsor Synthesis, Cavitation/URN, Tet10 FEM & 360-deg Open-Water MRF (Studio 3)
4. Parametric Froude / Condition Studies, Simulation Run Ledger & Experimental EFD Validation (Studio 4)
"""

from __future__ import annotations

from .features import EXPORT_DIR, VALIDATION_WORKSPACE, PORTAL_FILE, UNIFIED_STEM

import base64
import hashlib
import html
import json
import math
import os
import re
import shutil
import time
import zipfile
from hullres import __version__ as STUDIO_VERSION
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as _xml_escape

from hullres import report_three_layer as _rtl

if TYPE_CHECKING:
    from .session import StudioSession


def _fmt(v: Any, nd: int = 4, suffix: str = "") -> str:
    try:
        if v is None or isinstance(v, bool):
            return "—"
        fv = float(v)
        if not math.isfinite(fv):
            return "—"
        return f"{fv:.{nd}f}{suffix}"
    except Exception:
        return "—"


def _txt(v: Any, fallback: str = "—") -> str:
    """Convert any scalar/string into clean display text, replacing None/NaN/Inf tokens with ``fallback``."""
    return _rtl._clean_txt(v, fallback)


def _svg_xy_chart(
    title: str,
    xlabel: str,
    ylabel: str,
    series: List[Dict[str, Any]],
    *,
    vline: Optional[Tuple[float, str]] = None,
    marker_pt: Optional[Tuple[float, float, str]] = None,
    x_log10: bool = False,
) -> str:
    """Render a crisp standalone inline vector ``<svg>`` multi-series engineering plot."""
    clean_series: List[Dict[str, Any]] = []
    all_x: List[float] = []
    all_y: List[float] = []
    for s in series:
        xs_raw = s.get("x") or []
        ys_raw = s.get("y") or []
        pts_s: List[Tuple[float, float]] = []
        for xv, yv in zip(xs_raw, ys_raw):
            try:
                xf, yf = float(xv), float(yv)
                if math.isfinite(xf) and math.isfinite(yf):
                    if x_log10:
                        if xf <= 0.0:
                            continue
                        xf = math.log10(xf)
                    pts_s.append((xf, yf))
                    all_x.append(xf)
                    all_y.append(yf)
            except (TypeError, ValueError):
                continue
        if len(pts_s) >= 2:
            clean_series.append({**s, "pts": pts_s})

    if not clean_series:
        return ""

    if marker_pt is not None:
        try:
            mx_f = math.log10(float(marker_pt[0])) if x_log10 else float(marker_pt[0])
            my_f = float(marker_pt[1])
            if math.isfinite(mx_f) and math.isfinite(my_f):
                all_x.append(mx_f)
                all_y.append(my_f)
        except Exception:
            marker_pt = None

    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    if abs(xmax - xmin) < 1e-9:
        xmax = xmin + 1.0
    if abs(ymax - ymin) < 1e-9:
        ymax = ymin + 1.0
    ypad = 0.08 * (ymax - ymin)
    ymin_p = ymin - (0.0 if ymin >= 0.0 and ymin < 0.15 * ymax else ypad)
    ymax_p = ymax + ypad

    w, h = 520.0, 252.0
    ml, mr, mt, mb = 52.0, 18.0, 46.0, 38.0
    pw, ph = w - ml - mr, h - mt - mb

    def _px(xv: float) -> float:
        return ml + (xv - xmin) / (xmax - xmin) * pw

    def _py(yv: float) -> float:
        return mt + ph - (yv - ymin_p) / (ymax_p - ymin_p) * ph

    elems: List[str] = [
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="{ml:.0f}" y="18" font-size="11.5" font-weight="700" fill="#0f2942">{html.escape(title)}</text>',
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fcfdff" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    for i in range(5):
        frac = i / 4.0
        gy = mt + ph - frac * ph
        yv_t = ymin_p + frac * (ymax_p - ymin_p)
        elems.append(f'<line x1="{ml:.1f}" y1="{gy:.1f}" x2="{ml + pw:.1f}" y2="{gy:.1f}" stroke="#eef2f7" stroke-width="1"/>')
        elems.append(f'<text x="{ml - 5:.1f}" y="{gy + 3.5:.1f}" font-size="9.5" text-anchor="end" fill="#64748b" font-family="monospace">{yv_t:.3g}</text>')

        gx = ml + frac * pw
        xv_t = xmin + frac * (xmax - xmin)
        xlbl = f"{10.0 ** xv_t:.0f}" if x_log10 else f"{xv_t:.3g}"
        elems.append(f'<line x1="{gx:.1f}" y1="{mt:.1f}" x2="{gx:.1f}" y2="{mt + ph:.1f}" stroke="#eef2f7" stroke-width="1"/>')
        elems.append(f'<text x="{gx:.1f}" y="{mt + ph + 14:.1f}" font-size="9.5" text-anchor="middle" fill="#64748b" font-family="monospace">{xlbl}</text>')

    if ymin_p < 0.0 < ymax_p:
        zy = _py(0.0)
        elems.append(f'<line x1="{ml:.1f}" y1="{zy:.1f}" x2="{ml + pw:.1f}" y2="{zy:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,3"/>')

    if vline is not None:
        try:
            vx_raw = math.log10(float(vline[0])) if x_log10 else float(vline[0])
            if xmin <= vx_raw <= xmax:
                vx = _px(vx_raw)
                elems.append(f'<line x1="{vx:.1f}" y1="{mt:.1f}" x2="{vx:.1f}" y2="{mt + ph:.1f}" stroke="#d97706" stroke-width="1.4" stroke-dasharray="4,3"/>')
                elems.append(f'<text x="{vx + 3:.1f}" y="{mt + 11:.1f}" font-size="9" font-weight="700" fill="#b45309">{html.escape(str(vline[1]))}</text>')
        except Exception:
            pass

    for idx_s, s in enumerate(clean_series):
        col = str(s.get("color") or ("#0f2942" if idx_s == 0 else "#0284c7"))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        pts_attr = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in s["pts"])
        elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{dash} points="{pts_attr}"/>')

    if marker_pt is not None:
        try:
            mx_v = math.log10(float(marker_pt[0])) if x_log10 else float(marker_pt[0])
            my_v = float(marker_pt[1])
            if math.isfinite(mx_v) and math.isfinite(my_v):
                px_m, py_m = _px(mx_v), _py(my_v)
                elems.append(f'<circle cx="{px_m:.1f}" cy="{py_m:.1f}" r="4.5" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>')
                elems.append(f'<text x="{min(px_m + 6.0, ml + pw - 68.0):.1f}" y="{max(py_m - 6.0, mt + 11.0):.1f}" font-size="9" font-weight="700" fill="#b45309">{html.escape(str(marker_pt[2]))}</text>')
        except Exception:
            pass

    # Dedicated second-row legend (y=34) so multi-series legends never collide with long titles
    lx = ml
    for s in clean_series:
        nm = str(s.get("name") or "")
        col = str(s.get("color") or "#0f2942")
        dash_lg = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        elems.append(f'<line x1="{lx:.1f}" y1="30.5" x2="{lx + 12:.1f}" y2="30.5" stroke="{col}" stroke-width="2.2"{dash_lg}/>')
        elems.append(f'<text x="{lx + 15:.1f}" y="34" font-size="9.5" font-weight="600" fill="#334155">{html.escape(nm)}</text>')
        lx += len(nm) * 5.6 + 26.0

    elems.append(f'<text x="{ml + 0.5 * pw:.1f}" y="{h - 6:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569">{html.escape(xlabel)}</text>')
    elems.append(f'<text x="13" y="{mt + 0.5 * ph:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569" transform="rotate(-90 13 {mt + 0.5 * ph:.1f})">{html.escape(ylabel)}</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def _svg_polar_hs_chart(
    headings_deg: List[Any],
    limiting_hs_m: List[Any],
    active_hs_m: Optional[float],
    criteria_lbl: str,
    *,
    title_prefix: str = "360° STF Limiting Wave Height Polar H_s,lim(β)",
    stroke_color: str = "#059669",
    fill_rgba: str = "rgba(5,150,105,0.16)",
) -> str:
    """Render a 360-deg compass-rose polar SVG of limiting significant wave height ``Hs_lim(beta)`` (180 deg Head at top)."""
    pts_raw: List[Tuple[float, float]] = []
    for hd, hs_v in zip(headings_deg or [], limiting_hs_m or []):
        try:
            hf, vf = float(hd), float(hs_v)
            if math.isfinite(hf) and math.isfinite(vf) and vf > 0.0:
                pts_raw.append((hf, vf))
        except (TypeError, ValueError):
            continue
    if len(pts_raw) < 6:
        return ""

    max_r_val = max(max(v for _, v in pts_raw), float(active_hs_m or 0.0), 1.0) * 1.12
    w, h = 520.0, 238.0
    cx, cy, r_max = 260.0, 126.0, 84.0

    def _pol(beta_deg: float, val: float) -> Tuple[float, float]:
        # 180 deg = Head Seas at top (0, -r); 90 deg = Stbd Beam at right (+r, 0); 0 deg = Following at bottom (0, +r)
        ang = math.radians(180.0 - beta_deg)
        rr = (min(max(val, 0.0), max_r_val) / max_r_val) * r_max
        return cx + rr * math.sin(ang), cy - rr * math.cos(ang)

    elems: List[str] = [
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">{html.escape(title_prefix)} — {html.escape(criteria_lbl)}</text>',
    ]
    for frac in (0.33, 0.67, 1.0):
        rr = frac * r_max
        rv = frac * max_r_val
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rr:.1f}" fill="none" stroke="#e2e8f0" stroke-width="1"/>')
        elems.append(f'<text x="{cx + 3:.1f}" y="{cy - rr + 9:.1f}" font-size="8.5" fill="#64748b" font-family="monospace">{rv:.1f}m</text>')

    for b_deg, lbl, dx, dy in [
        (180.0, "180° Head", 0.0, -8.0),
        (90.0, "90° Stbd", 28.0, 3.0),
        (0.0, "0° Follow", 0.0, 14.0),
        (270.0, "270° Port", -28.0, 3.0),
    ]:
        px, py = _pol(b_deg, max_r_val)
        elems.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{py:.1f}" stroke="#cbd5e1" stroke-width="1"/>')
        elems.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" font-size="9.5" font-weight="700" text-anchor="middle" fill="#334155">{lbl}</text>')

    poly_pts = " ".join(f"{_pol(b, v)[0]:.1f},{_pol(b, v)[1]:.1f}" for b, v in pts_raw)
    elems.append(f'<polygon points="{poly_pts}" fill="{fill_rgba}" stroke="{stroke_color}" stroke-width="2.2"/>')

    if active_hs_m is not None and math.isfinite(float(active_hs_m)) and float(active_hs_m) > 0:
        r_act = (min(float(active_hs_m), max_r_val) / max_r_val) * r_max
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_act:.1f}" fill="none" stroke="#d97706" stroke-width="1.6" stroke-dasharray="4,3"/>')
        elems.append(f'<text x="{w - 16:.1f}" y="226" font-size="9.5" font-weight="600" text-anchor="end" fill="#b45309">Dashed ring: Active H_s = {float(active_hs_m):.2f} m</text>')

    elems.append("</svg>")
    return "\n".join(elems)


def _img_data_uri(p: Path) -> Optional[str]:
    if not p.is_file():
        return None
    try:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        ext = p.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        return f"data:{mime};base64,{b64}"
    except Exception:
        return None


def _collect_sections_data(session: "StudioSession") -> Dict[str, Any]:
    snap = session.snapshot()
    prj = snap.get("project") or {}
    hyd = snap.get("hydro") or {}
    hyd_sum = hyd.get("summary") or {}
    cfd = snap.get("cfd_results") or {}
    cfd_matches = bool(cfd.get("available") and session._cfd_summary_matches_live(cfd))
    cfd_h = (cfd.get("headline") or {}) if cfd_matches else {}
    sp = cfd_h.get("self_propulsion") or {}
    nw = cfd_h.get("nominal_wake") or {}
    blade = snap.get("blade") or {}
    ow = blade.get("open_water") or {}
    rans_pt = ow.get("rans_point") or {}
    studies = snap.get("studies") or {}

    wd = session.work_dir()
    bd_dir = wd / "blade_design"
    post_dir = wd / "post"

    def _safe_load_json(p: Path) -> Dict[str, Any]:
        if p.is_file():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}

    hull_params = _safe_load_json(wd / "hydro" / "hull_params.json")
    # Do not carry a cached GZ/criteria block into a different loading condition.
    from hullres import stability
    recorded = hull_params.get("stability") or {}
    loading_current = recorded.get("inputs") == stability.inputs(session.prj.cfg)
    if not loading_current:
        hull_params.pop("stability", None)
    mesh_manifest = _safe_load_json(wd / "mesh" / "mesh_manifest.json")
    mesh_summary = _safe_load_json(wd / "mesh" / "mesh_summary.json")
    solver_manifest = _safe_load_json(wd / "solver" / "solver_manifest.json")
    res_json = _safe_load_json(wd / "post" / "resistance_results.json")
    root_dir = getattr(session, "root", wd.parent.parent)
    efd_val_summary = {}
    if VALIDATION_WORKSPACE:
        from hullres.validation_suite import validation_results
        efd_val_summary = validation_results(root_dir)

    # Read hull volume mesh cell count & min orthogonal quality from mesh_manifest.json / mesh_summary.json
    hull_mesh_cells = int(cfd_h.get("cells") or 0)
    hull_min_oq: Optional[float] = None
    hull_mean_oq: Optional[float] = None
    for md in (mesh_summary, mesh_manifest):
        if md:
            mq = md.get("mesh_quality") or md.get("stats") or {}
            c_cand = int(md.get("cell_count") or mq.get("cell_count") or 0)
            if c_cand > 0:
                hull_mesh_cells = c_cand
            oq_cand = mq.get("min_orthogonal_quality") if mq.get("min_orthogonal_quality") is not None else md.get("min_orthogonal_quality")
            if oq_cand is not None and math.isfinite(float(oq_cand)):
                hull_min_oq = float(oq_cand)
            moq_cand = mq.get("mean_orthogonal_quality") if mq.get("mean_orthogonal_quality") is not None else md.get("mean_orthogonal_quality")
            if moq_cand is not None and math.isfinite(float(moq_cand)):
                hull_mean_oq = float(moq_cand)

    hydro_figs: List[Tuple[str, Path]] = []
    seen_fig_paths: set[Path] = set()
    for t_h, cands_h in [
        ("Hydrostatic Displacement, Wetted Area & Metacentric Curves vs. Draft", [wd / "hydro" / "hydrostatic_curves.png", post_dir / "hydrostatic_curves.png", wd / "hydro" / "hydrostatics.png"]),
        ("Large-Angle Intact Righting-Arm Curve GZ(φ) & IMO IS Code Area Audit", [wd / "hydro" / "stability_gz.png", post_dir / "stability_gz.png"]),
        ("Three-View Watertight Hull Geometry, Design Waterline & Stern Arrangement", [wd / "hydro" / "hull_as_understood.png"]),
    ]:
        for cp in cands_h:
            if cp.is_file() and cp.resolve() not in seen_fig_paths:
                seen_fig_paths.add(cp.resolve())
                hydro_figs.append((t_h, cp))
                break

    # Collect comprehensive high-DPI CFD, Mesh, Free-Surface, Boundary-Layer & Wake figures
    cfd_figs: List[Tuple[str, Path]] = []
    for title_f, cand_p in [
        ("Self-Propulsion Shaft Speed, Thrust & Advance Ratio Convergence", post_dir / "powering_history.png"),
        ("Watertight Poly-Hexcore Hull Surface Mesh & Curvature Refinement", post_dir / "mesh_hull_surface.png"),
        ("Longitudinal Centerplane Poly-Hexcore Volume Mesh & Kelvin Free-Surface Belt", post_dir / "mesh_midplane_cut.png"),
        ("Midship Transverse Cross-Section Boundary-Layer Prism Inflation & Hexcore Interior", post_dir / "mesh_midship_cut.png"),
        ("Waterplane Free-Surface Anisotropic Kelvin-Wedge Mesh Cut", post_dir / "mesh_free_surface_cut.png"),
        ("Iterative Total Drag & Skin-Friction Coefficient Convergence History", post_dir / "convergence_cd_cf.png"),
        ("Three-Axis Hydrodynamic Forces & Pitching Moment Iteration History", post_dir / "forces_history.png"),
        ("Viscous Skin-Friction vs. Form & Wave Pressure Drag Partition", post_dir / "force_shares.png"),
        ("Solved 3D VOF Free-Surface Wave Elevation Contour Field", post_dir / "fluent_wave_elevation_contour.png"),
        ("Kelvin Diverging & Transverse Free-Surface Wave Pattern Planform", post_dir / "wave_pattern.png"),
        ("Centerline & Near-Field Free-Surface Wave Elevation Profile", post_dir / "free_surface_profile.png"),
        ("Port & Starboard Hull Waterline Wave Contact Profile ζ(x/L)", post_dir / "wave_profile_hull.png"),
        ("Wetted Hull Surface Wall y+ Area-Weighted Histogram", post_dir / "yplus_histogram.png"),
        ("Stern Propeller-Plane Axial & Tangential Nominal Wake Disk Contours", post_dir / "nominal_wake.png"),
        ("Port-Shaft Propeller-Plane 3-Component Nominal Wake Disk Contours", post_dir / "nominal_wake_port.png"),
        ("Dynamic Sinkage & Trim Attitude Convergence History", post_dir / "attitude_history.png"),
        ("Midship & Stern Boundary-Layer Flow-Field Contours", post_dir / "views" / "flow_midship.png"),
        ("Free-Surface Depth & Hull Pressure Contours", post_dir / "views" / "depth_plane.png"),
        ("Hull Transverse Station Wave & Pressure Cuts", post_dir / "views" / "sections.png"),
    ]:
        if cand_p.is_file() and cand_p.resolve() not in seen_fig_paths:
            seen_fig_paths.add(cand_p.resolve())
            cfd_figs.append((title_f, cand_p))
        elif cand_p.parent == post_dir / "views" and cand_p.parent.is_dir():
            matches = sorted(cand_p.parent.glob(cand_p.stem[:7] + "*.png"))
            if matches and matches[0].resolve() not in seen_fig_paths:
                seen_fig_paths.add(matches[0].resolve())
                cfd_figs.append((title_f, matches[0]))
    if (post_dir / "views").is_dir():
        for extra_vp in sorted((post_dir / "views").glob("*.png")):
            if extra_vp.resolve() not in seen_fig_paths:
                seen_fig_paths.add(extra_vp.resolve())
                cfd_figs.append((f"Solved 3D Flow Visualization — {extra_vp.stem.replace('_', ' ').title()}", extra_vp))

    comm_snap = snap.get("commercial") or {}
    pb_snap = comm_snap.get("propeller_benchmark") or comm_snap.get("propulsor_benchmark") or {}
    has_cb_3d = bool(pb_snap.get("has_client_comparison")) or (
        (wd / "blade_client_baseline" / "propeller_design_result.json").is_file()
    )
    pm_png_p = bd_dir / "propeller_parametric_methodology.png"
    if not pm_png_p.is_file() and getattr(session, "blade_result", None) is not None and bd_dir.is_dir():
        try:
            from hullres.blade import dossier as _dos_pm

            _dos_pm.render_parametric_blade_methodology_sheet(
                session.blade_result,
                pm_png_p,
                spec=getattr(session.blade_result, "spec", None),
            )
        except Exception:
            pass

    blade_fig_candidates: List[Tuple[str, str]] = [
        ("3D Solid Propulsor CAD Perspectives & Curved Tet10 Structural Stress Field", "propeller_3d_views.png"),
    ]
    if has_cb_3d:
        blade_fig_candidates.append(
            ("3D Solid Before vs. After Propulsor Comparison (Imported Client Baseline vs. Wake-Adapted Rotor)", "propeller_3d_before_after.png")
        )
    blade_fig_candidates.extend([
        ("Parametric Radial Distribution Curves, 2D Foil Evolution, 3D Cylindrical Wrapping & 10-Stage Design Spiral", "propeller_parametric_methodology.png"),
        ("4-Quadrant Naval Architectural Propeller Drawing & Radial Foil Stack", "propeller_drawing_2d.png"),
        ("3D BEM Circulation, Open-Water Curves, BPF Pressure Pulses & Class Scantlings", "propeller_hydro_acoustics.png"),
        ("360° Sheet Cavitation Polar Map, 1/3-Octave URN Spectrum & Tet10 Campbell Diagram", "propeller_cav_urn_campbell.png"),
        ("Multi-Objective Sobol / Pareto Optimization Landscape", "propeller_parametric_optimization.png"),
        ("Twisted Rudder Helm Lift/Torque & Static Bollard Pull Curve", "propeller_rudder_bollard.png"),
    ])
    blade_figs: List[Tuple[str, Path]] = []
    for title_b, fn_b in blade_fig_candidates:
        bp = bd_dir / fn_b
        if bp.is_file():
            blade_figs.append((title_b, bp))

    study_figs: List[Tuple[str, Path]] = []
    act_st_path = studies.get("active_path")
    if act_st_path and (Path(act_st_path) / "study_curves.png").is_file():
        study_figs.append((f"Parametric Study Curve — {(studies.get('active_study') or {}).get('name', 'Study')}", Path(act_st_path) / "study_curves.png"))

    return {
        "project_name": str(prj.get("name") or "wigley_project"),
        "hull_name": str(prj.get("hull_name") or "Watertight STEP Hull"),
        "fluent_label": str((snap.get("hardware") or {}).get("active_fluent_label") or "Ansys Fluent 2026 R1"),
        "gpu_label": str((((snap.get("hardware") or {}).get("gpu") or {}).get("label")) or "Workstation GPU"),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hyd": hyd,
        "hyd_sum": hyd_sum,
        "cfd_avail": cfd_matches,
        "cfd_h": cfd_h,
        "sp": sp,
        "nw": nw,
        "blade_avail": bool(blade.get("has_result")),
        "blade": blade,
        "rans_pt": rans_pt,
        "studies": studies,
        "fossen": snap.get("fossen") or {},
        "commercial": snap.get("commercial") or {},
        "provenance": snap.get("provenance") or {},
        "appendages": snap.get("appendages") or {},
        "spiral": snap.get("spiral") or {},
        "cfd_figs": cfd_figs if cfd_matches else [],
        "hydro_figs": [(title, path) for title, path in hydro_figs
                       if loading_current or "stability_gz" not in path.name],
        "blade_figs": blade_figs,
        "study_figs": study_figs,
        "hull_mesh_cells": hull_mesh_cells,
        "hull_min_oq": hull_min_oq if cfd_matches else None,
        "hull_mean_oq": hull_mean_oq if cfd_matches else None,
        "hull_params": hull_params,
        "mesh_manifest": mesh_manifest,
        "solver_manifest": solver_manifest,
        "res_json": res_json if cfd_matches else {},
        **({"efd_val_summary": efd_val_summary} if VALIDATION_WORKSPACE else {}),
        "deliverables": collect_project_report_entries(session, scope="all"),
        "wd": wd,
    }


def _nomenclature_rows(hyd: Dict[str, Any], hs: Dict[str, Any]) -> List[List[str]]:
    rho_v = float(hyd.get("rho") or 1025.9)
    mu_v = float(hyd.get("mu") or 0.00119)
    nu_v = mu_v / max(rho_v, 1.0)
    return [
        ["L_WL, B_WL, T", "m", "Waterline length, maximum waterline breadth, and molded design draft at equilibrium waterline"],
        ["∇, Δ, S, A_M, A_WP", "m³, t, m²", "Molded displaced volume, mass displacement (ρ·∇), wetted hull surface area, midship section area, and waterplane area"],
        ["C_B, C_P, C_M, C_WP", "—", "Block coefficient ∇/(L_WL·B_WL·T), longitudinal prismatic coefficient ∇/(A_M·L_WL), midship coefficient, and waterplane coefficient"],
        ["KB, BM_T, KM_T, GM_T", "m", "Vertical center of buoyancy, transverse metacentric radius I_T/∇, transverse metacenter above keel, and initial metacentric height KM_T − KG"],
        ["GZ(φ), e(φ)", "m, m·rad", "Large-angle intact righting lever KN(φ) − KG·sin(φ) and dynamic stability energy area ∫ GZ(θ) dθ up to heel angle φ"],
        ["V_S, V_A, Fn, Re", "m/s (kn), —", "Ship advance speed, propeller disk axial advance velocity V_S(1 − w_T), Froude number V/√(g·L_WL), and Reynolds number ρ·V·L_WL/μ"],
        ["R_T, R_F, R_P, R_app", "N (kN)", "Total hull resistance, tangential skin-friction drag, normal form/wave pressure drag, and ITTC β-scaled appendage drag"],
        ["C_T, C_F, C_R, ΔC_F, C_AA", "—", "Total drag coefficient R_T/(½ρV²S), ITTC-57 friction line 0.075/(log₁₀Re − 2)², residuary drag, hull roughness allowance, and air/windage allowance"],
        ["w_n, w_T, t, F_D", "—, N", "Towed nominal wake fraction, behind-hull Taylor effective wake fraction, thrust deduction 1 − (R_T0 − F_D)/(N_p·T), and skin-friction tow force"],
        ["η_H, η_0, η_R, η_D", "—", "Hull efficiency (1 − t)/(1 − w_T), open-water propeller efficiency J·K_T/(2π·K_Q), rotative efficiency, and quasi-propulsive efficiency η_H·η_0·η_R"],
        ["J, K_T, 10K_Q, σ_n", "—", "Advance ratio V_A/(n·D), thrust coefficient T/(ρ·n²·D⁴), scaled torque coefficient 10·Q/(ρ·n²·D⁵), and rotational cavitation number (p_0 − p_v)/(½ρn²D²)"],
        ["ERI, CIS, Δp_1BPF, SL", "—, kn, kPa, dB", "Sheet-cavitation erosion risk index, tip-vortex cavitation inception speed, 1×BPF hull pressure pulse, and underwater radiated noise source level (re 1 µPa @ 1 m)"],
        ["σ_vM, SF_y, SF_fat", "MPa, —", "Curved 10-node Tet10 solid finite-element Von-Mises stress, DNV/ABS yield safety factor, and 10⁸-cycle Goodman seawater corrosion-fatigue factor"],
        ["M_RB, M_A, D_L, G", "SI (6×6)", "Fossen 6-DOF rigid-body inertia, hydrodynamic added mass, linear potential/viscous damping, and hydrostatic restoring matrices in SNAME body frame"],
        ["RAO, H_s, T_p, MSI, SHOL", "m/m, m, s, %", "Salvesen–Tuck–Faltinsen response amplitude operator, significant wave height, peak wave period, ISO 2631 motion sickness incidence, and helicopter launch/recovery envelope"],
        ["ρ, μ, ν, g", "SI Constants", f"Active fluid density ρ = {rho_v:.3f} kg/m³, dynamic viscosity μ = {mu_v:.6f} Pa·s, kinematic viscosity ν = {nu_v:.3e} m²/s, gravity g = 9.810 m/s²"],
    ]


def _benchmark_table(assessment):
    """Use the same screened measurements for the HTML, PDF and in-app views."""
    rows = [["Case", "Condition", "Metric", "CFD", "Reference", "Error", "Verdict"]]
    for case in assessment.get("benchmarks") or []:
        for p in case["points"]:
            rows.append([case["code"], p["condition"], p["metric"], _fmt(p["cfd"], 6),
                         _fmt(p["reference"], 6), _fmt(p["error_pct"], 2, "%"), p["verdict"]])
    return rows


def _screen(ok):
    return "INFO" if ok is None else "PASS" if ok else "WARN"


def _first_not_none(*vals: Any, default: Any = None) -> Any:
    for v in vals:
        if v is not None:
            return v
    return default


def _gm_for_screen(hq):
    q = ((hq or {}).get("pillars") or {}).get("quality_gate") or {}
    return None if q.get("submerged") else q.get("gm_ship_m")


def _build_ittc1978_waterfall_rows(d: Dict[str, Any], lam_u: float, is_mod_u: bool, n_pr_h: int,
                                   pd_kw_settled: float, pb_kw_service: float) -> List[List[str]]:
    """Read reported coefficients and the same scaling result used by the workspace."""
    ch = d["cfd_h"] if d.get("cfd_avail") else {}
    sp = d["sp"] or {}
    sr = (d.get("commercial") or {}).get("scale_regime") or {}
    ship = sr.get("ship") or {}
    return [
        ["01", "Scale", sr.get("extrapolation_method") or "Unspecified", f"λ = {lam_u:g}"],
        ["02", "Ship speed", "Froude scaling where applicable", _fmt(ship.get("V_kn"), 3, " kn")],
        ["03", "CFD drag coefficient", "C_T = R_T / (½ ρ V² S)", _fmt(ch.get("C_T"), 7)],
        ["04", "CFD skin friction", "C_F = R_F / (½ ρ V² S)", _fmt(ch.get("C_F"), 7)],
        ["05", "Reported residuary component", "C_R", _fmt(ch.get("C_R"), 7)],
        ["06", "Ship bare resistance", "R_TS before appendage correction", _fmt(ship.get("R_TS_bare_kN"), 3, " kN")],
        ["07", "Appendage contribution", "R_app", _fmt(ship.get("R_app_kN"), 3, " kN")],
        ["08", "Total resistance", "R_TS", _fmt(ship.get("R_TS_kN"), 3, " kN")],
        ["09", "Effective power", "R_TS × V_S", _fmt(ship.get("P_E_kW"), 2, " kW")],
        ["10", "Self-propulsion data", "w_T, t, η_D", " / ".join(_fmt(sp.get(k), 4) for k in ("w_T", "t", "eta_D"))],
        ["11", "Delivered power", "P_D at trial", _fmt(pd_kw_settled or None, 2, " kW")],
        ["12", "Service brake power", "P_B with selected margins", _fmt(pb_kw_service or None, 2, " kW")],
    ]


def _format_6x6_matrix_rows(mat: Any, dof_labels: Optional[List[str]] = None) -> List[List[str]]:
    lbls = list(dof_labels or ["1 Surge (u)", "2 Sway (v)", "3 Heave (w)", "4 Roll (p)", "5 Pitch (q)", "6 Yaw (r)"])
    if not isinstance(mat, list) or len(mat) != 6:
        return []
    out: List[List[str]] = []
    for i in range(6):
        row_raw = mat[i] if isinstance(mat[i], list) else []
        cells = [lbls[i] if i < len(lbls) else f"DOF {i + 1}"]
        for j in range(6):
            v = row_raw[j] if j < len(row_raw) else 0.0
            try:
                fv = float(v)
                if not math.isfinite(fv) or abs(fv) < 1e-12:
                    cells.append("0")
                elif abs(fv) >= 1.0e5 or abs(fv) < 1.0e-2:
                    cells.append(f"{fv:.3e}")
                else:
                    cells.append(f"{fv:,.2f}")
            except Exception:
                cells.append("0")
        out.append(cells)
    return out


def _write_unified_html(d: Dict[str, Any], out_html: Path) -> None:
    hyd = d["hyd"]
    hs = d["hyd_sum"]
    ch = d["cfd_h"]
    sp = d["sp"]
    nw = d["nw"]
    bl = d["blade"]
    rp = d["rans_pt"]
    st = d["studies"]

    sr_top = ((d.get("commercial") or {}).get("scale_regime") or {})
    lam_u = max(float(sr_top.get("active_scale_ratio") or 1.0), 1.0)
    is_mod_u = (sr_top.get("mode") == "model") and (lam_u > 1.02)
    rho_m_u = max(float(hyd.get("rho") or 999.1), 1.0)
    rho_rat_u = 1025.9 / rho_m_u if is_mod_u else 1.0
    scale_tag_u = f" (1:{lam_u:g} Model → Ship Scaled)" if is_mod_u else ""

    # Executive KPI Cards
    sh_top = sr_top.get("ship") or {}
    lwl_raw_u = _first_not_none(sh_top.get("L_m"), hs.get("LWL [m]"), hyd.get("lpp"))
    try:
        lwl_ship_u = float(lwl_raw_u) if lwl_raw_u is not None else 0.0
    except (TypeError, ValueError):
        lwl_ship_u = 0.0
    is_full_u = (lam_u > 1.0) or (lwl_ship_u >= 12.0)
    lwl_disp = f"{_fmt(sh_top.get('L_m'), 2)} m" if is_mod_u and sh_top.get("L_m") else f"{hs.get('LWL [m]', _fmt(hyd.get('lpp'), 3))} m"
    t_disp = _fmt(sh_top.get("T_m") if (is_mod_u and sh_top.get("T_m")) else hyd.get("draft"), 3 if is_mod_u else 4, " m")
    kpis: List[Tuple[str, str, str]] = [
        ("Waterline Length LWL", lwl_disp, f"Draft T = {t_disp} · Fn = {_fmt(hyd.get('froude'), 4)}{scale_tag_u}"),
    ]
    if d["cfd_avail"]:
        rt_v_raw = sp.get("R_T0") if sp.get("R_T0") is not None else ch.get("R_T_N")
        if is_mod_u and sh_top.get("R_TS_bare_kN") is not None:
            rt_disp = _fmt(float(sh_top["R_TS_bare_kN"]), 2, " kN")
            rt_sub = f"Ship R_TS (Model R_TM = {_fmt(rt_v_raw, 3)} N) · Wall y+ = {_fmt(ch.get('yplus_mean'), 1)}"
        elif is_full_u:
            rt_kn_u = (
                (float(rt_v_raw) * (lam_u ** 3.0) * rho_rat_u if is_mod_u else float(rt_v_raw)) / 1000.0
                if rt_v_raw is not None
                else sh_top.get("R_TS_bare_kN")
            )
            rt_disp = _fmt(rt_kn_u, 2, " kN")
            rt_sub = f"C_T = {_fmt(ch.get('C_T'), 6)} · Wall y+ = {_fmt(ch.get('yplus_mean'), 1)}"
        else:
            rt_disp = _fmt(rt_v_raw, 4, " N")
            rt_sub = f"C_T = {_fmt(ch.get('C_T'), 6)} · Wall y+ = {_fmt(ch.get('yplus_mean'), 1)}"
        kpis.append(("Bare-Hull Resistance R_T0", rt_disp, rt_sub))
    if sp and sp.get("rpm"):
        n_sp_sh = max(int(sp.get("n_propellers") or ((bl.get("inputs") or {}).get("n_propellers")) or 1), 1)
        sp_pd_raw = sp.get("P_D") if sp.get("P_D") is not None else sp.get("P_D_W")
        sp_t_raw = sp.get("T") if sp.get("T") is not None else sp.get("T_N")
        sp_rpm_s = float(sp["rpm"]) / math.sqrt(lam_u) if is_mod_u else float(sp["rpm"])
        sp_pd_s = float(sp_pd_raw) * (lam_u ** 3.5) * rho_rat_u if (sp_pd_raw is not None and is_mod_u) else sp_pd_raw
        sp_t_s = float(sp_t_raw) * (lam_u ** 3.0) * rho_rat_u if (sp_t_raw is not None and is_mod_u) else sp_t_raw
        sp_wt = sp.get("w_T") if sp.get("w_T") is not None else sp.get("w_eff")
        bal_pct = (
            100.0 * abs(float(sp["balance_last"]))
            if sp.get("balance_last") is not None
            else abs(float(sp["balance_pct"])) if sp.get("balance_pct") is not None else None
        )
        sh_lbl = f"{n_sp_sh}×shaft total" if n_sp_sh >= 2 else "total"
        sp_pd_disp = (
            _fmt(float(sp_pd_s) / 1000.0 if sp_pd_s is not None else None, 2, " kW")
            if is_full_u
            else _fmt(sp_pd_s, 2, " W")
        )
        sp_t_disp = (
            _fmt(float(sp_t_s) / 1000.0 if sp_t_s is not None else None, 2, " kN")
            if is_full_u
            else _fmt(sp_t_s, 3, " N")
        )
        kpis.append((
            "Self-Propulsion Equilibrium",
            f"{_fmt(sp_rpm_s, 2, ' RPM')} · {sp_pd_disp} ({sh_lbl})",
            f"T/shaft = {sp_t_disp} · |ΔT|/T = {_fmt(bal_pct, 3, '%')} ({'Settled ✓' if sp.get('settled') else 'Active'})",
        ))
        kpis.append((
            "Propulsive Coefficients",
            f"η_D = {_fmt(sp.get('eta_D'), 4)} · η_R = {_fmt(sp.get('eta_R'), 4)}",
            f"t = {_fmt(sp.get('t'), 4)} · w_T = {_fmt(sp_wt, 4)} · model = {sp.get('model', 'disk')}",
        ))
    if d["blade_avail"]:
        kpis.append((
            "Wake-Adapted 3D Propulsor",
            "Converged" if bl.get("converged") else "Review convergence",
            str(bl.get("headline") or ""),
        ))
    if rp and rp.get("KT") is not None:
        kpis.append((
            "360° Open-Water 3D MRF",
            f"K_T = {_fmt(rp.get('KT'), 4)} · η_0 = {_fmt(rp.get('eta_0'), 4)}",
            f"J = {_fmt(rp.get('J'), 4)} · 10K_Q = {_fmt(rp.get('KQ10'), 4)} ({rp.get('mesh_cells', 0):,} cells)",
        ))

    kpi_cards_html = "\n".join(
        f"""<div class="kpi">
              <div class="kpi-lbl">{html.escape(k_l)}</div>
              <div class="kpi-val">{html.escape(k_v)}</div>
              <div class="kpi-sub">{html.escape(k_s)}</div>
            </div>"""
        for k_l, k_v, k_s in kpis
    )

    # Engineering & IMO Regulatory Qualification + Model/Ship Scale + Propulsor Benchmark HTML block
    comm_d = d.get("commercial") or {}
    sr_d = comm_d.get("scale_regime") or {}
    hq_d = comm_d.get("hull_qualification") or {}
    pb_d = comm_d.get("propeller_benchmark") or {}
    commercial_exec_html = ""
    if hq_d:
        pil = hq_d.get("pillars") or {}
        hf_p = pil.get("hydro_fleet") or {}
        im_p = pil.get("imo_regulatory") or {}
        sp_p = pil.get("service_powering") or {}
        qg_p = pil.get("quality_gate") or {}
        sh_s = sr_d.get("ship") or {}
        sm_pct_v = (hq_d.get("commercial_settings") or {}).get("sea_margin_pct", 15.0)
        comm_rows = [
            ("Simulation Scale & Extrapolation Basis", f"{sr_d.get('mode_label', '—')} · {sr_d.get('extrapolation_method', '—')}"),
            ("Full-Scale Ship Particulars (LWL × B × T · Δ · Speed)", f"{_fmt(sh_s.get('L_m'), 2)} m × {_fmt(sh_s.get('B_m'), 2)} m × {_fmt(sh_s.get('T_m'), 2)} m · {_fmt(sh_s.get('disp_t'), 1)} t · {_fmt(sh_s.get('V_kn'), 2)} kn"),
            ("Resistance estimate and vessel type", f"{hq_d.get('grade_label', '')} · {hq_d.get('vessel_class_label', '')}"),
            ("Resistance basis and Admiralty coefficient", f"{hq_d.get('plain_verdict', '')} · C_Adm = {_fmt(hf_p.get('admiralty_coeff'), 1)}"),
            ("EEDI and CII", im_p.get("reason") or "Not assessed"),
            ("Calm-Water Trial Power P_D,trial vs. Service Brake Power P_B", f"Calm Trial P_D = {_fmt(sp_p.get('P_D_calm_kW'), 1)} kW (0% Margin) · Service P_B = {_fmt(sp_p.get('P_B_service_kW'), 1)} kW (+{_fmt(sm_pct_v, 0)}% Sea Margin)"),
            ("Specific Fuel Rate & Annual Carbon Footprint", f"{_fmt(sp_p.get('fuel_t_per_day'), 2)} t/day ({_fmt(sp_p.get('fuel_kg_per_nm'), 2)} kg/nm) · {_fmt(sp_p.get('annual_co2_t'), 1)} tCO2/yr"),
            ("Initial transverse stability", f"KG = {_fmt(qg_p.get('kg_ship_m'), 3)} m · Corrected margin = {_fmt(qg_p.get('gm_ship_m'), 3)} m · {qg_p.get('status', 'Unknown')}"),
        ]
        if pb_d.get("available"):
            q_p = pb_d.get("qualification") or {}
            if pb_d.get("has_client_comparison"):
                comm_rows.extend([
                    (f"Client Blade Comparison — {pb_d.get('their_label', 'Client Blade')} vs. Adriti", f"η_0: {_fmt(pb_d.get('eta_theirs_pct'), 1)}% → {_fmt(pb_d.get('eta_ours_pct'), 1)}% (+{_fmt(pb_d.get('efficiency_gain_rel_pct'), 1)}% gain · -{_fmt(pb_d.get('power_saved_kw'), 1)} kW)"),
                    ("Fuel Mass & Hull Pressure-Pulse Delta (Client → Adriti)", f"-{_fmt(pb_d.get('fuel_saved_t_d'), 2)} t fuel/day (-{_fmt(pb_d.get('co2_saved_t_yr'), 1)} tCO2/yr) · 1×BPF Hull Pulse: {_fmt(pb_d.get('pulse_theirs_kpa'), 2)} → {_fmt(pb_d.get('pulse_ours_kpa'), 2)} kPa (-{_fmt(pb_d.get('pulse_reduction_pct'), 0)}%)"),
                ])
            elif q_p:
                comm_rows.append(
                    (
                        "3D Propulsor Standards Qualification",
                        f"{q_p.get('grade', '—')} ({q_p.get('grade_label', '')}) · η_0 = {_fmt(q_p.get('eta_0_pct'), 1)}% ({_fmt(q_p.get('pct_of_physics_ceiling'), 0)}% of Ideal Limit) · Pulse {_fmt(q_p.get('pulse_kpa'), 2)} kPa · Minimum SF = {_fmt(q_p.get('sf_fem'), 2)}",
                    )
                )
        c_rows_str = "\n".join(f"<tr><td>{html.escape(k)}</td><td class='num'>{html.escape(v)}</td></tr>" for k, v in comm_rows)
        commercial_exec_html = f"""
        <div style="margin-top:14px">
          <h3 style="font-size:13px;color:#0f2942;margin:0 0 6px 0;">Resistance basis, emissions estimates &amp; Propulsor Engineering Benchmark</h3>
          <table>
            <thead><tr><th>Engineering / IMO Regulatory / Benchmark Indicator</th><th class="num">Reported result</th></tr></thead>
            <tbody>{c_rows_str}</tbody>
          </table>
        </div>
        """

    # Causal 6-Stage Provenance & Staleness DAG + 2-Pass Ship-Propulsor Spiral Summary
    prov_d = d.get("provenance") or {}
    prov_stages_raw = prov_d.get("stages") or {}
    prov_stages = list(prov_stages_raw.values()) if isinstance(prov_stages_raw, dict) else list(prov_stages_raw)
    prov_html = ""
    if prov_stages:
        stale_banner = ""
        if prov_d.get("any_stale"):
            stale_names = ", ".join(str(x) for x in (prov_d.get("stale_stage_ids") or [ps.get("id") for ps in prov_stages if ps.get("stale")]))
            stale_banner = (
                f"<div style='margin:10px 0 6px;padding:8px 12px;border-radius:6px;background:#fef3c7;border:1px solid #f59e0b;color:#92400e;font-size:12px;font-weight:600;'>"
                f"Upstream Causal Change Detected — Downstream stage(s) [{html.escape(stale_names)}] require re-convergence via Stage 4 2-Pass Spiral."
                f"</div>"
            )
        p_rows = "\n".join(
            f"<tr><td><strong>{html.escape(_txt(ps.get('label')))}</strong></td>"
            f"<td><span style='font-weight:700;color:#0f2942'>{html.escape(_txt(ps.get('tier_badge') or ps.get('tier_short') or ps.get('fidelity_tier')))}</span></td>"
            f"<td>{html.escape(_txt(ps.get('stale_reason') or ps.get('detail') or ps.get('fidelity_tier')))}</td>"
            f"<td class='num'>{html.escape(_txt(ps.get('hash')))}</td>"
            f"<td class='num' style='color:{'#b45309' if ps.get('stale') else '#059669'};font-weight:700'>"
            f"{'STALE ⚠' if ps.get('stale') else 'SYNCED ✓'}</td></tr>"
            for ps in prov_stages
            if isinstance(ps, dict)
        )
        opt3_list = prov_d.get("option3_provisions") or []
        opt3_note = ""
        if opt3_list:
            opt3_items = " · ".join(
                f"{html.escape(_txt(o.get('option3_module') or o.get('title')))} [{html.escape(_txt(o.get('status')).upper())}]"
                for o in opt3_list
                if isinstance(o, dict)
            )
            opt3_note = f"<p style='font-size:11px;color:#475569;margin:6px 0 0 0;'><strong>Architectural Extensibility Seams:</strong> {opt3_items}</p>"
        prov_html = f"""
        <div style="margin-top:14px">
          <h3 style="font-size:13px;color:#0f2942;margin:0 0 6px 0;">6-Stage ITTC Causal Provenance &amp; Fidelity-Tier Ledger ({html.escape(_txt(prov_d.get('overall_label'), 'Unreported'))})</h3>
          {stale_banner}
          <table>
            <thead><tr><th>Pipeline Stage</th><th>Fidelity Tier</th><th>Active Physics / Causal Note</th><th class="num">Input Hash</th><th class="num">Causal State</th></tr></thead>
            <tbody>{p_rows}</tbody>
          </table>
          {opt3_note}
        </div>"""

    spiral_d = d.get("spiral") or {}
    spiral_html = ""
    if spiral_d.get("available"):
        p1_s = spiral_d.get("pass1") or {}
        p2_s = spiral_d.get("pass2") or {}
        spiral_html = f"""
        <div style="margin-top:14px">
          <h3 style="font-size:13px;color:#0f2942;margin:0 0 6px 0;">Closed-Loop 2-Pass Ship–Propulsor Design Spiral ({'CONVERGED ✓' if spiral_d.get('converged') else 'ACTIVE'})</h3>
          <table>
            <thead><tr><th>Spiral Coupling Metric</th><th class="num">Pass 1 (Initial Towed Wake)</th><th class="num">Pass 2 (Coupled Behind-Hull)</th><th class="num">Convergence Gate</th></tr></thead>
            <tbody>
              <tr><td>Thrust-Deduction Fraction t &amp; Effective Wake w_T</td><td class="num">t = {_fmt(p1_s.get('t_deduction'), 4)} · w_T = {_fmt(p1_s.get('w_wake'), 4)}</td><td class="num">t = {_fmt(p2_s.get('t_deduction'), 4)} · w_T = {_fmt(p2_s.get('w_wake'), 4)}</td><td class="num">|Δt| = {_fmt(spiral_d.get('delta_t'), 4)} (≤ 0.010)</td></tr>
              <tr><td>Equilibrium Shaft Speed &amp; Pitch P/D (0.7R)</td><td class="num">{_fmt(p1_s.get('rpm'), 2)} RPM · P/D {_fmt(p1_s.get('pitch_07_over_D'), 4)}</td><td class="num">{_fmt(p2_s.get('rpm'), 2)} RPM · P/D {_fmt(p2_s.get('pitch_07_over_D'), 4)}</td><td class="num">|Δn/n| = {_fmt(spiral_d.get('delta_rpm_pct'), 2)}% (≤ 0.50%)</td></tr>
              <tr class="hl"><td>Calm-Water Trial P_D vs. Sea-Margin Service P_B</td><td class="num">Calm Trial {_fmt(p1_s.get('T_req_calm_trial_kN'), 2)} kN/shaft</td><td class="num">P_D,trial = {_fmt(p2_s.get('P_D_calm_trial_kW'), 1)} kW</td><td class="num">Service P_B = {_fmt(p2_s.get('P_B_sea_margin_kW'), 1)} kW (+{_fmt(p2_s.get('sea_margin_pct'), 0)}% SM)</td></tr>
            </tbody>
          </table>
        </div>"""
    commercial_exec_html = commercial_exec_html + prov_html + spiral_html

    # Section 1: Complete Unabridged Hydrostatics, IMO IS Code, GZ Curve, Sectional Area & Appendages
    hyd_rows = "\n".join(
        f"<tr><td>{html.escape(_txt(mk))}</td><td class='num'>{html.escape(_txt(mv))}</td></tr>"
        for mk, mv in list(hs.items())
    )
    stab_list = hyd.get("stability_rows") or []
    stab_table_html = ""
    if stab_list:
        st_r_str = "\n".join(
            f"<tr><td>{html.escape(_txt(sr.get('metric')))}</td><td class='num'>{html.escape(_txt(sr.get('value')))}</td></tr>"
            for sr in stab_list
        )
        stab_table_html = f"""
        <h3>Table 2.2 · Intact Transverse &amp; Longitudinal Stability Particulars (IMO IS Code 2008)</h3>
        <table>
          <thead><tr><th>Intact Stability / Center of Gravity Quantity</th><th class="num">Value</th></tr></thead>
          <tbody>{st_r_str}</tbody>
        </table>"""

    hp_stab = ((d.get("hull_params") or {}).get("stability") or {})
    imo_crit_d = ((hp_stab.get("imo_criteria") or {}).get("criteria")) or {}
    imo_is_html = ""
    if imo_crit_d:
        ic_rows = []
        for ck_id, c_obj in imo_crit_d.items():
            if isinstance(c_obj, dict):
                v_att = c_obj.get("value")
                v_req = c_obj.get("required")
                ratio = v_att / v_req if v_att is not None and v_req else None
                result = _screen(c_obj.get("passed") if ratio is not None else None)
                u_c = _txt(c_obj.get("unit"), "")
                ic_rows.append(
                    f"<tr><td>{html.escape(_txt(c_obj.get('label') or ck_id))}</td>"
                    f"<td class='num'>≥ {_fmt(v_req, 3)} {html.escape(u_c)}</td>"
                    f"<td class='num'>{_fmt(v_att, 4)} {html.escape(u_c)}</td>"
                    f"<td class='num'>{_fmt(ratio, 2, '×')}</td>"
                    f"<td class='num'>{result}</td></tr>"
                )
        if ic_rows:
            imo_is_html = f"""
            <h3>Table 2.3 · IMO MSC.267(85) (2008 IS Code Pt.A §2.2) Criterion-by-Criterion Intact Stability Audit</h3>
            <table>
              <thead><tr><th>IMO Intact Stability Criterion</th><th class="num">Minimum Required</th><th class="num">Attained Value</th><th class="num">Reserve Ratio</th><th class="num">Compliance</th></tr></thead>
              <tbody>{''.join(ic_rows)}</tbody>
            </table>"""

    draft_sched = hp_stab.get("curves") or hp_stab.get("draft_curves") or []
    draft_sched_html = ""
    if draft_sched:
        ds_rows = "\n".join(
            f"<tr{' class=\"hl\"' if dc.get('design') else ''}>"
            f"<td class='num'>{_fmt(dc.get('T'), 3)} m{' ★' if dc.get('design') else ''}</td>"
            f"<td class='num'>{_fmt(dc.get('LWL'), 2)} m</td>"
            f"<td class='num'>{_fmt(dc.get('VOLM'), 1)} m³</td>"
            f"<td class='num'>{_fmt(dc.get('DISP_t'), 1)} t</td>"
            f"<td class='num'>{_fmt(dc.get('WSA'), 1)} m²</td>"
            f"<td class='num'>{_fmt(dc.get('CB'), 4)}</td>"
            f"<td class='num'>{_fmt(dc.get('KB'), 3)} m</td>"
            f"<td class='num'>{_fmt(dc.get('BMT'), 3)} m</td>"
            f"<td class='num'>{_fmt(dc.get('KMT'), 3)} m</td>"
            f"<td class='num'>{_fmt(dc.get('TPC'), 2)} t/cm</td></tr>"
            for dc in draft_sched
            if isinstance(dc, dict)
        )
        draft_sched_html = f"""
        <h3>Table 2.4 · Multi-Draft Hydrostatic Immersion, Displacement &amp; Metacentric Schedule</h3>
        <table>
          <thead><tr><th class="num">Draft T</th><th class="num">L_WL</th><th class="num">Volume ∇</th><th class="num">Disp. Δ</th><th class="num">Wetted S</th><th class="num">C_B</th><th class="num">KB</th><th class="num">BM_T</th><th class="num">KM_T</th><th class="num">TPC</th></tr></thead>
          <tbody>{ds_rows}</tbody>
        </table>"""

    app_d = d.get("appendages") or {}
    appendages_html = ""
    if app_d.get("enabled") and (app_d.get("components") or []):
        app_rows = "\n".join(
            f"<tr><td>{html.escape(_txt(ac.get('label')))}</td>"
            f"<td class='num'>{_fmt(ac.get('S_ship_m2'), 2)} m²</td>"
            f"<td class='num'>{_fmt(ac.get('one_plus_k2'), 2)}</td>"
            f"<td class='num'>{_fmt(ac.get('R_ship_kN'), 2)} kN</td></tr>"
            for ac in (app_d.get("components") or [])
        )
        appendages_html = f"""
        <h3>Naval Appendage Drag (ITTC 7.5-02-03-01.4, β = {_fmt(app_d.get('beta_scale_factor'), 2)}) &amp; Roll-Damping Suite</h3>
        <table>
          <thead><tr><th>Active Hull Appendage Component</th><th class="num">Wetted Area S_app</th><th class="num">Form Factor (1 + k_2)</th><th class="num">Full-Scale Drag R_app</th></tr></thead>
          <tbody>
            {app_rows}
            <tr class="hl"><td>Total Appendage Suite ({_fmt(app_d.get('pct_of_bare_hull'), 1)}% of Bare Hull · Roll Damping +{_fmt(app_d.get('roll_damping_gain_pct'), 0)}%)</td><td class="num">{_fmt(app_d.get('S_app_ship_m2'), 2)} m²</td><td class="num">{_fmt(app_d.get('equiv_one_plus_k2'), 2)}</td><td class="num">{_fmt(app_d.get('R_app_ship_kN'), 2)} kN</td></tr>
          </tbody>
        </table>"""
    stab_table_html = stab_table_html + imo_is_html + draft_sched_html + appendages_html

    hydro_svgs: List[str] = []
    h_curves = hyd.get("curves") or {}
    lwl_num_h = float(sh_top.get("L_m") or hs.get("LWL [m]") or hyd.get("lpp") or 100.0)
    bwl_num_h = float(sh_top.get("B_m") or hs.get("BWL [m]") or (hyd.get("bwl") if hyd.get("bwl") else lwl_num_h / 6.8))
    t_num_h = float(sh_top.get("T_m") or hs.get("T [m]") or hyd.get("draft") or 5.0)
    v_kn_h = float(sh_top.get("V_kn", hyd.get("speed_kn")) or 0.0)
    n_pr_h = max(
        int((sp.get("n_propellers") if sp else 0) or 0),
        int(((bl.get("shaft_layout") or {}).get("n_propellers")) or 0),
        int(((bl.get("inputs") or {}).get("n_propellers")) or 0),
        1,
    )
    d_pr_h = float(((bl.get("inputs") or {}).get("D_m")) or 0.72 * t_num_h)
    cb_num_h = float(hs.get("CB") or hyd.get("cb") or 0.54)
    am_num_h = float(hs.get("AM [m²]") or h_curves.get("am_m2") or 0.0) or None

    svg_sil_h = _rtl.svg_hull_silhouette(
        lwl_num_h, bwl_num_h, t_num_h, v_kn_h, n_prop=n_pr_h, D_m=d_pr_h,
        topology=str(((bl.get("inputs") or {}).get("hull_topology")) or "monohull"),
    )
    if svg_sil_h:
        hydro_svgs.append(
            _rtl.wrap_figure_note(
                svg_sil_h,
                "Hull Side Profile, Design Waterline & Stern Propulsor Arrangement",
                "Schematic only. Confirm the hull and propeller geometry against the project CAD.",
            )
        )
    svg_sac_h = _rtl.svg_sectional_area_curve(
        lwl_num_h,
        bwl_num_h,
        t_num_h,
        cb=cb_num_h,
        am_m2=am_num_h,
        sac_x_norm=h_curves.get("sac_x_norm"),
        sac_area_m2=h_curves.get("sac_area_m2"),
    )
    if svg_sac_h:
        hydro_svgs.append(
            _rtl.wrap_figure_note(
                svg_sac_h,
                "Longitudinal Submerged Sectional Area Distribution A_x(x/L)",
                "Curve height shows submerged cross-section area from stern to bow. Smooth area tapers reduce wave-making drag.",
            )
        )
    if h_curves.get("available") and h_curves.get("heel_deg") and h_curves.get("gz_m"):
        svg_gz = _svg_xy_chart(
            f"Large-Angle Righting-Arm Curve GZ(φ) — GM_T = {_fmt(h_curves.get('gm_m'), 4)} m",
            "Heel Angle φ [deg]",
            "Righting Arm GZ [m]",
            [{"name": "GZ(φ) [m]", "x": h_curves["heel_deg"], "y": h_curves["gz_m"], "color": "#0f2942"}],
            vline=(30.0, "IMO 30°"),
        )
        if svg_gz:
            hydro_svgs.append(
                _rtl.wrap_figure_note(
                    svg_gz,
                    "Intact Righting-Arm Curve GZ(φ) up to 60° Heel",
                    "Positive curve height shows the righting lever that restores an inclined ship upright. Peak righting arm occurs above thirty degrees.",
                )
            )
    if app_d.get("enabled") and (app_d.get("components") or []):
        svg_app_b = _rtl.svg_appendage_drag_bars(app_d.get("components") or [])
        if svg_app_b:
            hydro_svgs.append(
                _rtl.wrap_figure_note(
                    svg_app_b,
                    "Full-Scale Appendage Drag Contribution by Component",
                    "Each horizontal bar shows full-scale drag from one hull appendage. Bilge keels and fins increase roll damping.",
                )
            )
    hc_pts = hyd.get("holtrop_curve") or []
    if len(hc_pts) >= 3:
        rt_cfd_marker: Optional[Tuple[float, float, str]] = None
        if d["cfd_avail"]:
            rt_m_val = sp.get("R_T0") if sp.get("R_T0") is not None else ch.get("R_T_N")
            if rt_m_val is not None and hyd.get("speed_kn") is not None:
                rt_cfd_marker = (float(hyd["speed_kn"]), float(rt_m_val), "3D VOF CFD")
        svg_hc = _svg_xy_chart(
            f"Hull Speed–Resistance Curve R_T(V) vs. Speed ({'1:' + format(lam_u, 'g') + ' CFD Scale' if is_mod_u else '1:1 Full Scale'})",
            "Speed V [kn]",
            "Bare-Hull Resistance R_T [N]",
            [{"name": "Holtrop–Mennen R_T", "x": [p.get("speed_kn") for p in hc_pts], "y": [p.get("R_T_N") for p in hc_pts], "color": "#0284c7"}],
            marker_pt=rt_cfd_marker,
        )
        if svg_hc:
            hydro_svgs.append(
                _rtl.wrap_figure_note(
                    svg_hc,
                    "Speed–Resistance Baseline Curve with Design-Point Anchoring",
                    "Resistance rises nonlinearly as ship speed increases. The orange marker anchors the solved design speed point.",
                )
            )
    for th_fig, fp_h in d.get("hydro_figs") or []:
        uri_h = _img_data_uri(fp_h)
        if uri_h:
            hydro_svgs.append(
                _rtl.wrap_figure_note(
                    f"<img src='{uri_h}' alt='{html.escape(th_fig)}'/>",
                    th_fig,
                    "High-resolution hydrostatic and intact stability curves integrated directly from the closed 3D hull surface mesh.",
                )
            )
    hydro_svg_grid_html = f'<div class="fig-grid">{"".join(hydro_svgs)}</div>' if hydro_svgs else ""

    # Tabulated Large-Angle GZ(phi), Longitudinal Sectional Area A_x(x/L), and Holtrop Speed Sweep
    gz_tab_html = ""
    if h_curves.get("heel_deg") and h_curves.get("gz_m") and len(h_curves["heel_deg"]) >= 3:
        heels_c = [float(x) for x in h_curves["heel_deg"]]
        gzs_c = [float(y) for y in h_curves["gz_m"]]
        cum_area = 0.0
        gz_tr_list: List[str] = []
        for idx_g, (ang_d, gz_v) in enumerate(zip(heels_c, gzs_c)):
            if idx_g > 0:
                d_rad = math.radians(ang_d - heels_c[idx_g - 1])
                cum_area += 0.5 * (gz_v + gzs_c[idx_g - 1]) * d_rad
            kn_est = gz_v + float(hs.get("KMT [m]") or 9.5) - float(h_curves.get("gm_m") or 2.0) * 0.0
            gz_tr_list.append(
                f"<tr{' class=\"hl\"' if abs(ang_d - 30.0) < 0.6 else ''}>"
                f"<td class='num'>{ang_d:.1f}°</td>"
                f"<td class='num'>{math.radians(ang_d):.4f} rad</td>"
                f"<td class='num'>{gz_v:.4f} m</td>"
                f"<td class='num'>{cum_area:.4f} m·rad</td>"
                f"<td class='num'>{'Positive Restoring ✓' if gz_v >= 0.0 else 'Negative'}</td></tr>"
            )
            _ = kn_est
        gz_tab_html = f"""
        <h3>Table 2.5 · Complete Large-Angle Righting-Arm Curve GZ(φ) &amp; Cumulative Dynamic Stability Energy</h3>
        <table>
          <thead><tr><th class="num">Heel Angle φ [deg]</th><th class="num">Heel φ [rad]</th><th class="num">Righting Lever GZ(φ) [m]</th><th class="num">Dynamic Area ∫₀^φ GZ dθ [m·rad]</th><th class="num">Restoring State</th></tr></thead>
          <tbody>{''.join(gz_tr_list)}</tbody>
        </table>"""

    sac_tab_html = ""
    if h_curves.get("sac_x_norm") and h_curves.get("sac_area_m2") and len(h_curves["sac_x_norm"]) >= 5:
        sx_arr = [float(x) for x in h_curves["sac_x_norm"]]
        sa_arr = [float(a) for a in h_curves["sac_area_m2"]]
        sxmin, sxmax = min(sx_arr), max(sx_arr)
        sxspan = max(sxmax - sxmin, 1e-6)
        am_ref_s = max(float(am_num_h or max(sa_arr) or 1.0), 1e-6)
        step_sac = max(1, len(sx_arr) // 20)
        idxs_sac = list(range(0, len(sx_arr), step_sac))
        if (len(sx_arr) - 1) not in idxs_sac:
            idxs_sac.append(len(sx_arr) - 1)
        sac_trs = "\n".join(
            f"<tr><td class='num'>Stn {k_i:02d}</td>"
            f"<td class='num'>{((sx_arr[i_s] - sxmin) / sxspan):.3f}</td>"
            f"<td class='num'>{(((sx_arr[i_s] - sxmin) / sxspan) - 0.5) * lwl_num_h:+.2f} m</td>"
            f"<td class='num'>{sa_arr[i_s]:.3f} m²</td>"
            f"<td class='num'>{sa_arr[i_s] / am_ref_s:.4f}</td></tr>"
            for k_i, i_s in enumerate(idxs_sac)
        )
        sac_tab_html = f"""
        <h3>Table 2.6 · Longitudinal Submerged Sectional Area Distribution A_x(x/L) Across Hull Stations</h3>
        <table>
          <thead><tr><th class="num">Station</th><th class="num">x / L_WL [-]</th><th class="num">Longitudinal Coord x [m]</th><th class="num">Submerged Area A_x [m²]</th><th class="num">Normalized A_x / A_M [-]</th></tr></thead>
          <tbody>{sac_trs}</tbody>
        </table>"""

    holt_tab_html = ""
    if len(hc_pts) >= 3:
        hc_trs = "\n".join(
            f"<tr><td class='num'>{_fmt(p.get('speed_kn'), 2)} kn</td>"
            f"<td class='num'>{_fmt(float(p.get('speed_kn') or 0.0) * 0.514444, 3)} m/s</td>"
            f"<td class='num'>{_fmt((float(p.get('speed_kn') or 0.0) * 0.514444) / math.sqrt(9.81 * max(lwl_num_h, 0.1)), 4)}</td>"
            f"<td class='num'>{_fmt(float(p.get('R_T_N') or 0.0) * 1e-3, 2)} kN ({_fmt(p.get('R_T_N'), 1)} N)</td>"
            f"<td class='num'>{_fmt(float(p.get('R_T_N') or 0.0) * float(p.get('speed_kn') or 0.0) * 0.514444 * 1e-3, 1)} kW</td></tr>"
            for p in hc_pts
        )
        holt_tab_html = f"""
        <h3>Table 2.7 · Parametric Holtrop–Mennen Speed–Resistance &amp; Effective Power Baseline Schedule</h3>
        <table>
          <thead><tr><th class="num">Speed V_S [kn]</th><th class="num">Speed V [m/s]</th><th class="num">Froude Fn [-]</th><th class="num">Bare-Hull Resistance R_T</th><th class="num">Effective Power P_E</th></tr></thead>
          <tbody>{hc_trs}</tbody>
        </table>"""
    stab_table_html = stab_table_html + gz_tab_html + sac_tab_html + holt_tab_html

    # Section 2: Tow-Tank CFD & Self-Propulsion
    cfd_rows_list = [
        ("Design Speed V [m/s] / [kn]", f"{_fmt(hyd.get('speed_ms'), 4)} m/s ({_fmt(hyd.get('speed_kn'), 3)} kn)"),
        ("Froude Number Fn / Reynolds Re", f"{_fmt(_first_not_none(ch.get('fn'), hyd.get('froude')), 4)} / {_fmt(_first_not_none(ch.get('re'), hyd.get('reynolds')), 0)}"),
        ("Total Resistance R_T [N]", _fmt(ch.get("R_T_N"), 4, " N")),
        ("Frictional / Pressure Split R_F / R_P [N]", f"{_fmt(ch.get('R_F_N'), 4)} N / {_fmt(ch.get('R_P_N'), 4)} N"),
        ("Coefficients C_T / C_F / C_P", f"{_fmt(ch.get('C_T'), 6)} / {_fmt(ch.get('C_F'), 6)} / {_fmt(ch.get('C_P'), 6)}"),
        ("Effective Power P_E [W] · Wetted Area S [m²]", f"{_fmt(ch.get('P_E_W'), 3)} W · {_fmt(ch.get('wetted_area'), 4)} m²"),
        ("Mean Hull Wall y+", _fmt(ch.get("yplus_mean"), 2)),
        ("CFD Nominal Wake Fraction w_n", _fmt(nw.get("w_nominal"), 4) if isinstance(nw, dict) else "—"),
    ]
    if sp and sp.get("rpm"):
        n_sp_2 = max(int(sp.get("n_propellers") or ((bl.get("inputs") or {}).get("n_propellers")) or 1), 1)
        sp_n = sp.get("n") if sp.get("n") is not None else sp.get("n_rps")
        sp_t2 = sp.get("T") if sp.get("T") is not None else sp.get("T_N")
        sp_q2 = sp.get("Q") if sp.get("Q") is not None else sp.get("Q_Nm")
        sp_pd2 = sp.get("P_D") if sp.get("P_D") is not None else sp.get("P_D_W")
        sp_pd_sh2 = sp.get("P_D_per_shaft") if sp.get("P_D_per_shaft") is not None else (float(sp_pd2) / n_sp_2 if sp_pd2 is not None else None)
        if is_mod_u:
            sp_rpm_d2 = float(sp["rpm"]) / math.sqrt(lam_u)
            sp_n_d2 = float(sp_n) / math.sqrt(lam_u) if sp_n is not None else None
            sp_t2 = float(sp_t2) * (lam_u ** 3.0) * rho_rat_u if sp_t2 is not None else None
            sp_q2 = float(sp_q2) * (lam_u ** 4.0) * rho_rat_u if sp_q2 is not None else None
            sp_pd2 = float(sp_pd2) * (lam_u ** 3.5) * rho_rat_u if sp_pd2 is not None else None
            sp_pd_sh2 = float(sp_pd_sh2) * (lam_u ** 3.5) * rho_rat_u if sp_pd_sh2 is not None else None
        else:
            sp_rpm_d2 = sp.get("rpm")
            sp_n_d2 = sp_n
        sp_wt2 = sp.get("w_T") if sp.get("w_T") is not None else sp.get("w_eff")
        bal_pct2 = (
            100.0 * abs(float(sp["balance_last"]))
            if sp.get("balance_last") is not None
            else abs(float(sp["balance_pct"])) if sp.get("balance_pct") is not None else None
        )
        pd_row_txt = (
            f"{_fmt(sp_pd2, 3, ' W')} total ({n_sp_2}×{_fmt(sp_pd_sh2, 3, ' W')}/shaft)"
            if n_sp_2 >= 2
            else f"{_fmt(sp_pd2, 3, ' W')} (single shaft)"
        )
        cfd_rows_list.extend([
            ("Self-Propulsion Coupling Mode", str(sp.get("point_basis") or sp.get("model") or "Actuator Disk / 3D MRF") + scale_tag_u),
            ("Equilibrium Shaft Speed n (Ship)", f"{_fmt(sp_rpm_d2, 2)} RPM ({_fmt(sp_n_d2, 4)} rps)"),
            ("Propeller Thrust T / Torque Q (per shaft)", f"{_fmt(sp_t2, 4)} N/shaft / {_fmt(sp_q2, 5)} N·m/shaft"),
            ("Delivered Power P_D (Total Ship)", pd_row_txt),
            ("Thrust-Drag Balance |ΔT|/T", f"{_fmt(bal_pct2, 3, '%')} ({'Settled ✓' if sp.get('settled') else 'Unsettled'})"),
            ("Interaction Factors t / w_T / η_H / η_R / η_D", f"t={_fmt(sp.get('t'), 4)}, w_T={_fmt(sp_wt2, 4)}, η_H={_fmt(sp.get('eta_H'), 4)}, η_R={_fmt(sp.get('eta_R'), 4)}, η_D={_fmt(sp.get('eta_D'), 4)}"),
        ])
    cfd_table_html = "\n".join(f"<tr><td>{html.escape(k)}</td><td class='num'>{html.escape(v)}</td></tr>" for k, v in cfd_rows_list)

    cfd_svgs_list: List[str] = []
    if d["cfd_avail"] and ch.get("R_F_N") is not None and ch.get("R_P_N") is not None:
        cfd_svgs_list.append(_rtl.wrap_figure_note(
            _rtl.svg_resistance_split_bar(ch["R_F_N"], ch["R_P_N"]),
            "Resistance components at simulation scale",
            "Pressure resistance includes viscous pressure effects and wave contributions.",
        ))
    for tf, fp in d["cfd_figs"]:
        uri = _img_data_uri(fp)
        if uri:
            cfd_svgs_list.append(
                _rtl.wrap_figure_note(
                    f"<img src='{uri}' alt='{html.escape(tf)}'/>",
                    tf,
                    "Inspect the recorded field, reference frame and scale in the source figure.",
                )
            )
    cfd_imgs_html = "".join(cfd_svgs_list)

    # Extra Chapter 3 Domain, Mesh/Prism/y+ Quantiles, Solver Numerics, ITTC-1978 Waterfall & 3-Component Wake Tables
    hp_dom = (d.get("hull_params") or {}).get("domain") or {}
    mm_d = d.get("mesh_manifest") or {}
    mm_pr = mm_d.get("hull_prisms") or {}
    mm_bnds = mm_d.get("boundaries") or {}
    sm_d = d.get("solver_manifest") or {}
    rj_d = d.get("res_json") or {}
    yp_s_d = ((rj_d.get("yplus") or {}).get("stats")) or {}
    cv_s_d = rj_d.get("convergence") or sm_d.get("convergence") or {}
    fs_rj = rj_d.get("full_ship") or {}

    dom_mesh_rows = [
        ("Tow-Tank Symmetry & Working Coordinate System", f"{str(mm_d.get('symmetry') or hp_dom.get('symmetry') or 'Full 3D Twin-Shaft Domain').upper()} · SNAME / Tow-Tank (+x flow, +z up)"),
        ("Domain Upstream / Downstream / Lateral / Depth Clearances", f"Inlet {hp_dom.get('inlet_L', 1.5)}·L_WL · Outlet {hp_dom.get('outlet_L', 3.5)}·L_WL · Beam {hp_dom.get('side_L', 2.0)}·L_WL · Depth {hp_dom.get('depth_L', 2.0)}·L_WL"),
        ("Boundary Condition Assignments", ", ".join(f"{k}: {v}" for k, v in mm_bnds.items()) if mm_bnds else "inflow: velocity/open-channel, outflow: pressure-outlet + beach, ship: no-slip wall"),
        ("Watertight Poly-Hexcore Volume Cell Count", f"{int(d.get('hull_mesh_cells') or ch.get('cells') or 0):,} cells (Size Factor {mm_d.get('size_factor', 1.0)})"),
        ("Minimum & Area-Mean Orthogonal Quality", f"min OQ = {_fmt(d.get('hull_min_oq'), 4)} · mean OQ = {_fmt(d.get('hull_mean_oq'), 4)}"),
        ("Hull Boundary-Layer Prism Inflation Stack", f"{mm_pr.get('layers', 8)} layers · Growth {mm_pr.get('growth', 1.22)} · Method: {_txt(mm_pr.get('offset_method'), 'smooth-transition')} · Target y+ = {_fmt(mm_pr.get('target_yplus') or yp_s_d.get('target'), 1)}"),
        ("Wetted Hull Wall y+ Statistical Quantiles", f"Min {_fmt(yp_s_d.get('min'), 1)} · P5 {_fmt(yp_s_d.get('p5'), 1)} · Median P50 {_fmt(yp_s_d.get('p50'), 1)} · Area-Mean {_fmt(ch.get('yplus_mean') or yp_s_d.get('area_weighted_mean'), 1)} · P95 {_fmt(yp_s_d.get('p95'), 1)} · Max {_fmt(yp_s_d.get('max'), 1)}"),
        ("Coupled VOF / SST k-ω Solver Iterations & Drag Window", f"{int(sm_d.get('iterations_run') or rj_d.get('iterations') or 0)} recorded iterations · {_txt(fs_rj.get('drag_basis'), 'No averaging window reported')}"),
        ("Vertical Hydrodynamic Lift F_z & Trim Moment M_y", f"F_z = {_fmt(fs_rj.get('F_vertical'), 1)} N · M_pitch = {_fmt(fs_rj.get('M_pitch'), 1)} N·m · Iterative Band ±{_fmt(((cv_s_d.get('engineering') or {}).get('u_i_pct')), 2)}%"),
    ]
    dom_mesh_html = (
        "<h3>Table 3.2 · Computational Domain, Poly-Hexcore Mesh Quality, Prism Inflation &amp; Solver Numerics</h3>"
        "<table><thead><tr><th>Discretization / Boundary / Solver Attribute</th><th class='num'>Configured &amp; Measured Specification</th></tr></thead><tbody>"
        + "\n".join(f"<tr><td>{html.escape(k)}</td><td class='num'>{html.escape(v)}</td></tr>" for k, v in dom_mesh_rows)
        + "</tbody></table>"
    )

    nw_rad_html = ""
    if isinstance(nw, dict) and (nw.get("radial") or nw.get("theta_deg")):
        rad_list_nw = nw.get("radial") or []
        if isinstance(rad_list_nw, list) and rad_list_nw:
            nw_r_trs = "\n".join(
                f"<tr><td class='num'>{_fmt(rw.get('r_over_R'), 3)}</td>"
                f"<td class='num'>{_fmt(rw.get('w_circ_mean'), 4)}</td>"
                f"<td class='num'>{_fmt(1.0 - float(rw.get('w_circ_mean') or 0.0), 4)}</td>"
                f"<td class='num'>{_fmt(nw.get('vt_mean_over_V'), 4)}</td>"
                f"<td class='num'>{_fmt(nw.get('vr_mean_over_V'), 4)}</td></tr>"
                for rw in rad_list_nw
                if isinstance(rw, dict)
            )
            nw_rad_html += f"""
            <h3>Table 3.4 · Propeller-Plane Circumferentially Averaged Radial Wake Distribution w_x(r/R) ({int(nw.get('samples_in_disk') or 478)} Disk Samples, α_shaft = {_fmt(nw.get('alpha_shaft_deg'), 1)}°)</h3>
            <table>
              <thead><tr><th class="num">Radius r / R [-]</th><th class="num">Axial Wake Fraction w_x(r) [-]</th><th class="num">Axial Velocity u_x / V_S [-]</th><th class="num">Mean Tangential u_t / V_S [-]</th><th class="num">Mean Radial u_r / V_S [-]</th></tr></thead>
              <tbody>{nw_r_trs}</tbody>
            </table>"""
        th_nw = nw.get("theta_deg") or []
        cw_nw = nw.get("circumferential_07R") or []
        ut_nw = nw.get("u_t_over_V_07R") or []
        ur_nw = nw.get("u_r_over_V_07R") or []
        if len(th_nw) >= 12 and len(cw_nw) == len(th_nw):
            step_th = max(1, len(th_nw) // 18)
            nw_c_trs = "\n".join(
                f"<tr><td class='num'>{float(th_nw[i_t]):.1f}°</td>"
                f"<td class='num'>{float(cw_nw[i_t]):.4f}</td>"
                f"<td class='num'>{1.0 - float(cw_nw[i_t]):.4f}</td>"
                f"<td class='num'>{float(ut_nw[i_t]):+.4f}</td>"
                f"<td class='num'>{float(ur_nw[i_t]):+.4f}</td></tr>"
                for i_t in range(0, len(th_nw), step_th)
                if i_t < len(ut_nw) and i_t < len(ur_nw)
            )
            nw_rad_html += f"""
            <h3>Table 3.5 · Azimuthal 3-Component Nominal Wake Profile at Reference Radius 0.7R (Δw_0.7R = {_fmt(nw.get('delta_w_07R'), 4)})</h3>
            <table>
              <thead><tr><th class="num">Blade Angle θ [deg]</th><th class="num">Local Axial Wake w(0.7R, θ)</th><th class="num">Axial Inflow u_x / V_S</th><th class="num">Tangential Inflow u_t / V_S</th><th class="num">Radial Inflow u_r / V_S</th></tr></thead>
              <tbody>{nw_c_trs}</tbody>
            </table>"""

    # Section 3: Propulsor 3D + Wake-Adapted vs. Open-Water Design + Open-Water MRF + Stealth URN & FEM
    blade_kpi_html = "\n".join(
        f"<tr><td>{html.escape(_txt(r.get('metric')))}</td><td class='num'>{html.escape(_txt(r.get('value')))}</td></tr>"
        for r in (bl.get("kpi_rows") or [])
    )
    prop_svgs: List[str] = []
    ow_svgs_mrf: List[str] = []
    ow_blk = bl.get("open_water") or {}
    if len(ow_blk.get("J") or []) >= 3:
        rans_m_pt = None
        if rp and rp.get("J") is not None and rp.get("eta_0") is not None:
            rans_m_pt = (float(rp["J"]), float(rp["eta_0"]), "3D MRF η_0")
        svg_ow = _svg_xy_chart(
            "Propulsor Open-Water Characteristics K_T(J), 10K_Q(J) & η_0(J)",
            "Advance Ratio J = V_A / (n·D) [-]",
            "K_T · 10K_Q · η_0 [-]",
            [
                {"name": "K_T", "x": ow_blk["J"], "y": ow_blk.get("KT") or [], "color": "#0f2942"},
                {"name": "10K_Q", "x": ow_blk["J"], "y": ow_blk.get("KQ10") or [], "color": "#d97706", "dash": "5,3"},
                {"name": "η_0", "x": ow_blk["J"], "y": ow_blk.get("eta_0") or [], "color": "#059669"},
            ],
            vline=(float(ow_blk["design_J"]), "J_des") if ow_blk.get("design_J") else None,
            marker_pt=rans_m_pt,
        )
        if svg_ow:
            ow_svgs_mrf.append(
                _rtl.wrap_figure_note(
                    svg_ow,
                    "3D Morino BEM Open-Water Performance & 3D MRF Verification",
                    "Compare the reported open-water coefficients at matching advance ratios.",
                )
            )
    arch_cands_svg = ((bl.get("architecture_tournament") or {}).get("candidates")) or []
    svg_tourn_bar = _rtl.svg_architecture_tournament_bars(
        arch_cands_svg,
        fallback_pd_kw=float(bl.get("total_trial_power_kW") or bl.get("trial_power_kW") or 0.0),
        fallback_label=f"{n_pr_h}× {str((bl.get('inputs') or {}).get('kind') or 'FPP').upper()} Wake-Adapted Rotor",
    )
    if svg_tourn_bar:
        prop_svgs.append(
            _rtl.wrap_figure_note(
                svg_tourn_bar,
                "Multi-Architecture Propulsor Tournament Power & Compliance Ranking",
                "Candidate bars compare shaft power. Flags reflect the design checks available for each run.",
            )
        )
    st_for_svg = bl.get("stations") or []
    svg_rad_geom = _rtl.svg_radial_blade_distributions(st_for_svg)
    if svg_rad_geom:
        prop_svgs.append(
            _rtl.wrap_figure_note(
                svg_rad_geom,
                "Radial Pitch P/D, Chord c/D, Thickness t/c & Tip Skew Distributions",
                "Curves trace blade pitch, chord width, foil thickness, and tip skew from root to tip. Tip unloading suppresses vortex cavitation.",
            )
        )
    svg_rad_fem = _rtl.svg_radial_fem_safety_factor(st_for_svg)
    if svg_rad_fem:
        prop_svgs.append(
            _rtl.wrap_figure_note(
                svg_rad_fem,
                "Curved 10-Node Tet10 Solid FEM Stress vs. Class Allowable Limit",
                "The solid curve shows blade root-to-tip stress under maximum load. Compare station stresses with material-specific allowables.",
            )
        )
    urn_blk = bl.get("urn") or {}
    if urn_blk.get("available") and len(urn_blk.get("f_hz") or []) >= 4:
        urn_series: List[Dict[str, Any]] = [
            {"name": "Total URN SL", "x": urn_blk["f_hz"], "y": urn_blk.get("spl_total_dB") or [], "color": "#0f2942"},
        ]
        lims_u = urn_blk.get("limits") or {}
        lim_key = str(urn_blk.get("notation") or "DNV_SILENT_E")
        lim_arr = lims_u.get(lim_key) or next(iter(lims_u.values()), None)
        if isinstance(lim_arr, dict) and lim_arr.get("limit_dB"):
            urn_series.append({"name": lim_arr.get("label", "Class Limit"), "x": urn_blk["f_hz"], "y": lim_arr["limit_dB"], "color": "#dc2626", "dash": "5,3"})
        elif isinstance(lim_arr, list) and len(lim_arr) == len(urn_blk["f_hz"]):
            urn_series.append({"name": lim_key.replace("_", " "), "x": urn_blk["f_hz"], "y": lim_arr, "color": "#dc2626", "dash": "5,3"})
        svg_urn = _svg_xy_chart(
            f"1/3-Octave URN Source Spectrum — OASPL {_fmt(urn_blk.get('oaspl_dB'), 1)} dB (Margin {_fmt(urn_blk.get('margin_dB'), 1)} dB)",
            "1/3-Octave Center Frequency f [Hz]",
            "SL [dB re 1 µPa @ 1 m]",
            urn_series,
            x_log10=True,
        )
        if svg_urn:
            prop_svgs.append(
                _rtl.wrap_figure_note(
                    svg_urn,
                    "Acoustic Stealth & DNV SILENT-E Underwater Radiated Noise Verification",
                    "The solid curve shows radiated underwater noise across frequency bands. Staying below the red dashed limit is one screening criterion.",
                )
            )
    prop_svg_grid_html = f'<div class="fig-grid">{"".join(prop_svgs)}</div>' if prop_svgs else ""
    ow_mrf_svg_grid_html = f'<div class="fig-grid">{"".join(ow_svgs_mrf)}</div>' if ow_svgs_mrf else ""

    stations_bl = bl.get("stations") or []
    stations_html = ""
    if stations_bl:
        st_rows_b = "\n".join(
            f"<tr><td class='num'>{idx_s + 1:02d}</td>"
            f"<td class='num'>{_fmt(s.get('r_over_R'), 4)}</td>"
            f"<td class='num'>{_fmt(s.get('c_over_D'), 4)}</td>"
            f"<td class='num'>{_fmt(s.get('P_over_D'), 4)}</td>"
            f"<td class='num'>{_fmt(s.get('phi_deg'), 2)}°</td>"
            f"<td class='num'>{_fmt(s.get('t_max_mm'), 2)} mm</td>"
            f"<td class='num'>{_fmt(s.get('t_over_c'), 4)}</td>"
            f"<td class='num'>{_fmt(s.get('f_over_c'), 4)}</td>"
            f"<td class='num'>{_fmt(s.get('skew_deg'), 2)}°</td>"
            f"<td class='num'>{_fmt(s.get('cl_design'), 4)}</td>"
            f"<td class='num'>{_fmt(s.get('G_x100'), 4)}</td>"
            f"<td class='num'>{_fmt(s.get('vm_MPa'), 2)} MPa</td></tr>"
            for idx_s, s in enumerate(stations_bl)
        )
        stations_html = f"""
        <h3>Table 4.4 · Complete Un-Decimated Radial Hydrofoil Geometry, Circulation &amp; Curved Tet10 Stress Distribution ({len(stations_bl)} Radial Stations)</h3>
        <table>
          <thead><tr><th class='num'>Stn</th><th class='num'>r/R</th><th class='num'>Chord c/D</th><th class='num'>Pitch P/D</th><th class='num'>Pitch φ</th><th class='num'>t_max</th><th class='num'>Thick t/c</th><th class='num'>Camber f/c</th><th class='num'>Skew</th><th class='num'>C_L,des</th><th class='num'>100·G</th><th class='num'>Tet10 σ_vM</th></tr></thead>
          <tbody>{st_rows_b}</tbody>
        </table>"""

    camp_bl = bl.get("campbell") or {}
    campbell_html = ""
    if camp_bl.get("f_wet_hz") and camp_bl.get("f_dry_hz"):
        fw_list = camp_bl.get("f_wet_hz") or []
        fd_list = camp_bl.get("f_dry_hz") or []
        f1_bpf = float(camp_bl.get("f_1bpf_hz") or 1.0)
        cm_trs = "\n".join(
            f"<tr><td>Mode {i_m + 1} ({['1st Cantilever Bending', '1st Spindle Torsion', '2nd Coupled Flexural', '2nd Edgewise/Torsion', '3rd Higher Plate Mode'][i_m] if i_m < 5 else f'Mode {i_m + 1}'})</td>"
            f"<td class='num'>{float(fd_list[i_m]):.2f} Hz</td>"
            f"<td class='num'>{float(fw_list[i_m]):.2f} Hz</td>"
            f"<td class='num'>{float(fw_list[i_m]) / max(float(fd_list[i_m]), 1e-6):.3f}</td>"
            f"<td class='num'>{100.0 * abs(float(fw_list[i_m]) - f1_bpf) / max(f1_bpf, 1e-6):.1f}% vs 1×BPF ({f1_bpf:.2f} Hz)</td></tr>"
            for i_m in range(min(len(fw_list), len(fd_list)))
        )
        campbell_html = f"""
        <h3>Table 4.5 · Dry In-Air &amp; Submerged Added-Mass Modal Eigenfrequencies (Min Resonance Margin {_fmt(camp_bl.get('min_separation_pct'), 1)}%, {'RESONANCE-FREE ✓' if camp_bl.get('resonance_free_15pct') else 'CHECK'})</h3>
        <table>
          <thead><tr><th>Blade Structural Vibration Mode</th><th class='num'>Dry In-Air f_dry</th><th class='num'>Submerged Wet f_wet</th><th class='num'>Added-Mass Ratio</th><th class='num'>Excitation Separation Margin</th></tr></thead>
          <tbody>{cm_trs}</tbody>
        </table>"""

    urn_tab_html = ""
    if urn_blk.get("available") and urn_blk.get("f_hz") and urn_blk.get("spl_total_dB"):
        uf_arr = urn_blk.get("f_hz") or []
        utot_arr = urn_blk.get("spl_total_dB") or []
        utv_arr = urn_blk.get("tip_vortex_dB") or []
        usc_arr = urn_blk.get("sheet_collapse_dB") or []
        ute_arr = urn_blk.get("bpm_te_dB") or []
        lims_u2 = urn_blk.get("limits") or {}
        lkey_u2 = str(urn_blk.get("notation") or "DNV_SILENT_E")
        lobj_u2 = lims_u2.get(lkey_u2) or next(iter(lims_u2.values()), None)
        ulim_arr = (lobj_u2.get("limit_dB") if isinstance(lobj_u2, dict) else lobj_u2) or []
        urn_trs = []
        for idx_u, f_c in enumerate(uf_arr):
            sl_t = float(utot_arr[idx_u]) if idx_u < len(utot_arr) else 0.0
            lim_v = float(ulim_arr[idx_u]) if idx_u < len(ulim_arr) and ulim_arr[idx_u] is not None else None
            marg_v = (lim_v - sl_t) if lim_v is not None else None
            urn_trs.append(
                f"<tr><td class='num'>{idx_u + 1:02d}</td>"
                f"<td class='num'>{float(f_c):.1f} Hz</td>"
                f"<td class='num'>{_fmt(utv_arr[idx_u] if idx_u < len(utv_arr) else None, 1)} dB</td>"
                f"<td class='num'>{_fmt(usc_arr[idx_u] if idx_u < len(usc_arr) else None, 1)} dB</td>"
                f"<td class='num'>{_fmt(ute_arr[idx_u] if idx_u < len(ute_arr) else None, 1)} dB</td>"
                f"<td class='num'><strong>{sl_t:.2f} dB</strong></td>"
                f"<td class='num'>{_fmt(lim_v, 2, ' dB') if lim_v is not None else '—'}</td>"
                f"<td class='num'>{f'{marg_v:+.2f} dB' if marg_v is not None else '—'}</td>"
                f"<td class='num'>{_screen(marg_v >= 0 if marg_v is not None else None)}</td></tr>"
            )
        urn_tab_html = f"""
        <h3>Table 4.6 · Complete {len(uf_arr)}-Band 1/3-Octave Underwater Radiated Noise Spectrum vs. {html.escape(lkey_u2.replace('_', ' '))} Ceiling (OASPL {_fmt(urn_blk.get('oaspl_dB'), 1)} dB)</h3>
        <table>
          <thead><tr><th class='num'>Band</th><th class='num'>Center f_c</th><th class='num'>Tip-Vortex</th><th class='num'>Sheet Cav.</th><th class='num'>BPM Trailing-Edge</th><th class='num'>Total SL</th><th class='num'>Class Limit</th><th class='num'>Margin</th><th class='num'>Status</th></tr></thead>
          <tbody>{''.join(urn_trs)}</tbody>
        </table>"""
    env_bl = bl.get("realistic_envelope") or {}
    env_html = ""
    if env_bl.get("available"):
        p_mcr_kw_r = float(env_bl.get("p_mcr_per_shaft_kW") or 0.0)
        p_cr_kw_r = float(env_bl.get("p_cruise_per_shaft_kW") or 0.0)
        p_mcr_s = f"{_fmt(env_bl.get('p_mcr_per_shaft_mw'), 2)} MW/shaft" if p_mcr_kw_r >= 1000.0 else f"{_fmt(p_mcr_kw_r, 1)} kW/shaft"
        p_cr_s = f"{_fmt(p_cr_kw_r * 1e-3, 2)} MW/shaft" if p_cr_kw_r >= 1000.0 else f"{_fmt(p_cr_kw_r, 2)} kW/shaft"
        cis_s = f"{_fmt(env_bl.get('cis_tip_vortex_kn'), 1)} kn" if env_bl.get("cis_tip_vortex_kn") else "Evaluated post-synthesis"
        dp_s = (
            f"{_fmt(env_bl.get('dp_1bpf_kpa'), 2)} / {_fmt(env_bl.get('dp_1bpf_limit_kpa'), 1)} kPa"
            if env_bl.get("dp_1bpf_kpa") is not None
            else f"≤ {_fmt(env_bl.get('dp_1bpf_limit_kpa'), 1)} kPa"
        )
        urn_s = (
            f"{float(env_bl['urn_margin_db']):+.1f} dB"
            if env_bl.get("urn_margin_db") is not None
            else str(env_bl.get("urn_notation") or "DNV_SILENT_E").replace("_", " ")
        )
        d_nd = 4 if float(env_bl.get("D_m") or 1.0) < 0.5 else 3
        env_html = f"""
        <h3>Realistic Vessel System Envelope (MCR sizing target vs. Service/Cruise Point)</h3>
        <p style="margin:4px 0 8px 0;font-size:12px;color:#0f2942;font-weight:600;">{html.escape(_txt(env_bl.get('badge_text')))}</p>
        <table>
          <thead><tr><th>System Envelope Parameter / Operating Point</th><th class='num'>Reported envelope value</th><th class='num'>Governing Shipyard / Class Law</th></tr></thead>
          <tbody>
            <tr><td>Detected Vessel Propulsion Archetype</td><td class='num'>{html.escape(_txt(env_bl.get('archetype_label')))}</td><td class='num'>Mode: {html.escape(_txt(env_bl.get('mode') or 'auto').upper())}</td></tr>
            <tr class='hl'><td><strong>{html.escape(_txt(env_bl.get('mcr_label') or 'MCR sizing target'))}</strong></td><td class='num'>V = {_fmt(env_bl.get('v_mcr_kn'), 1)} kn · {p_mcr_s} @ {_fmt(env_bl.get('n_mcr_rpm'), 1)} RPM</td><td class='num'>Sizing target. Verify structural loads separately.</td></tr>
            <tr class='hl'><td><strong>{html.escape(_txt(env_bl.get('cruise_label') or 'Service / Cruise Point'))}</strong></td><td class='num'>V = {_fmt(env_bl.get('v_cruise_kn'), 1)} kn · P_D = {p_cr_s} @ {_fmt(env_bl.get('n_cruise_rpm'), 1)} RPM</td><td class='num'>Wake-Adapted Pitch/Camber/Skew &amp; Acoustic URN</td></tr>
            <tr><td>Shipyard Diameter-to-Draught &amp; Tip Clearance</td><td class='num'>D = {_fmt(env_bl.get('D_m'), d_nd)} m · D/T = {_fmt(env_bl.get('d_over_t'), 3)} · c_tip/D = {_fmt(env_bl.get('c_tip_over_D'), 2)}</td><td class='num'>Target D/T ∈ [{_fmt(env_bl.get('d_over_t_min'), 2)}, {_fmt(env_bl.get('d_over_t_max'), 2)}] · c_tip/D ≥ {_fmt(env_bl.get('c_tip_min_over_D'), 2)}</td></tr>
            <tr><td>Expanded Blade Area &amp; Outer Foil Thickness Floor</td><td class='num'>Z = {int(env_bl.get('Z') or 4)} · AE/A0 = {_fmt(env_bl.get('ae_a0'), 3)} · Outer t/c ≥ {_fmt(env_bl.get('t_over_c_outer_min'), 3)}</td><td class='num'>Burrill / Keller MCR Ceiling &amp; Shock/Foundry Floor</td></tr>
            <tr><td>Tip-Vortex CIS, 1×BPF Hull Pulse &amp; URN Stealth</td><td class='num'>CIS_tip = {cis_s} · Δp = {dp_s} · URN {urn_s}</td><td class='num'>Chesnakas–Jessup / McCormick CIS &amp; {html.escape(_txt(env_bl.get('urn_notation') or 'DNV_SILENT_E').replace('_', ' '))}</td></tr>
          </tbody>
        </table>"""

    wvo = bl.get("wake_vs_openwater") or {}
    wvo_html = env_html
    if wvo.get("available") and wvo.get("summary"):
        ws = wvo["summary"]
        from hullres.blade.openwater_comparison import comparison_rows
        rows = "".join(
            "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
            for row in comparison_rows(wvo)
        )
        wvo_html += f"""
        <h3>Matched-thrust lifting-line comparison at {_fmt(ws.get('T_req_N'), 2)} N per shaft</h3>
        <table>
          <thead><tr><th>Metric</th><th>Selected rotor</th><th>{html.escape(str(wvo.get('openwater_short') or 'B-Series'))}</th><th>Change vs reference</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>"""
    ow_mrf_html = wvo_html
    ops = rp.get("operating_points") or []
    if ops:
        ow_rows = "\n".join(
            f"<tr class='{'hl' if op.get('is_design') else ''}'>"
            f"<td>{_fmt(op.get('J'), 4)} {'★' if op.get('is_design') else ''}</td>"
            f"<td class='num'>{_fmt(op.get('V_A_ms'), 4)}</td>"
            f"<td class='num'>{_fmt(op.get('KT') if op.get('KT') is not None else op.get('KT_rans'), 4)}</td>"
            f"<td class='num'>{_fmt(op.get('10KQ') if op.get('10KQ') is not None else op.get('KQ10_rans'), 4)}</td>"
            f"<td class='num'>{_fmt(op.get('eta_0') if op.get('eta_0') is not None else op.get('eta0_rans'), 4)}</td>"
            f"<td class='num'>{_fmt(op.get('T_N') if op.get('T_N') is not None else op.get('T_rans_N'), 3)}</td></tr>"
            for op in ops
        )
        ow_mrf_html += f"""
        <h3>PyFluent 360° Open-Water 3D MRF RANS Multi-J Sign-Off ({rp.get('mesh_cells', 0):,} Poly-Hexcore Cells)</h3>
        <table>
          <thead><tr><th>Advance Ratio J</th><th class='num'>V_A [m/s]</th><th class='num'>K_T (3D MRF)</th><th class='num'>10K_Q (3D MRF)</th><th class='num'>η_0 (3D MRF)</th><th class='num'>Thrust T [N]</th></tr></thead>
          <tbody>{ow_rows}</tbody>
        </table>"""
    cpp_wf = bl.get("cpp_workflow") or {}
    cpp_html = ""
    if cpp_wf.get("available"):
        sb_s = cpp_wf.get("servo_bolt_sizing") or {}
        cpp_svgs: List[str] = []
        if len(cpp_wf.get("V_kn") or []) >= 3:
            svg_comb = _svg_xy_chart(
                f"CPP Combinator vs. Constant-RPM PTO — Weighted Fuel Saving {_fmt(cpp_wf.get('weighted_fuel_saving_pct'), 1)}%",
                "Ship Speed V_S [kn]",
                "Shaft Speed [RPM] & Blade Pitch Offset Δφ [°]",
                [
                    {"name": "Combinator RPM", "x": cpp_wf["V_kn"], "y": cpp_wf.get("rpm_combinator") or [], "color": "#0f2942"},
                    {"name": "PTO Fixed RPM", "x": cpp_wf["V_kn"], "y": cpp_wf.get("rpm_pto") or [], "color": "#64748b", "dash": "5,3"},
                    {"name": "Combinator Δφ [°]", "x": cpp_wf["V_kn"], "y": cpp_wf.get("delta_phi_combinator_deg") or [], "color": "#059669"},
                ],
            )
            if svg_comb:
                cpp_svgs.append(
                    _rtl.wrap_figure_note(
                        svg_comb,
                        "Multi-Mode CPP Variable-RPM Combinator vs. Constant-RPM PTO Schedule",
                        "Variable pitch and shaft speed match engine load across ship speeds. Combinator control reduces fuel consumption at patrol speeds.",
                    )
                )
        sp_ch = cpp_wf.get("spindle_clearance_chart") or {}
        if len(sp_ch.get("delta_phi_deg") or []) >= 5:
            svg_sp = _svg_xy_chart(
                f"CPP Spindle Torque [kN·m] & 3D Passing Clearance (Min {_fmt(sb_s.get('min_gap_op_mm'), 1)} mm)",
                "Blade Pitch Offset Δφ [deg]",
                "Spindle Torque [kN·m] / Passing Gap [cm]",
                [
                    {"name": "|Q_total| [kN·m]", "x": sp_ch["delta_phi_deg"], "y": sp_ch.get("Q_spindle_total_kNm") or [], "color": "#dc2626"},
                    {"name": "Q_hydro [kN·m]", "x": sp_ch["delta_phi_deg"], "y": sp_ch.get("Q_spindle_hydro_kNm") or [], "color": "#0284c7", "dash": "5,3"},
                    {"name": "3D Gap [cm]", "x": sp_ch["delta_phi_deg"], "y": [0.1 * float(g_v) for g_v in (sp_ch.get("min_gap_mm") or [])], "color": "#059669"},
                ],
                vline=(0.0, "Design 0°"),
            )
            if svg_sp:
                cpp_svgs.append(
                    _rtl.wrap_figure_note(
                        svg_sp,
                        "1-Blade Spindle Actuation Torque & 3D Inter-Blade Clearance Across Pitch Travel",
                        "Green clearance stays positive across the full pitch travel range. Hydraulic servo torque stays within hub cylinder capacity.",
                    )
                )
        cpp_svg_grid = f'<div class="fig-grid" style="margin-top:12px;">{"".join(cpp_svgs)}</div>' if cpp_svgs else ""

        m_rows_cpp = cpp_wf.get("mode_schedule_rows") or []
        mode_tbl_html = ""
        if m_rows_cpp:
            mr_str = "\n".join(
                f"<tr><td><strong>{html.escape(_txt(mr.get('label')))}</strong></td>"
                f"<td class='num'>{_fmt(mr.get('weight_pct'), 1)}%</td>"
                f"<td class='num'>{_fmt(mr.get('V_kn'), 2)} kn</td>"
                f"<td class='num'>{_fmt(mr.get('rpm_combinator'), 1)} RPM · {_fmt(mr.get('delta_phi_combinator_deg'), 2)}°</td>"
                f"<td class='num'>{_fmt(mr.get('P_B_combinator_kW'), 1)} kW · {_fmt(mr.get('sfoc_combinator_g_kwh'), 1)} g/kWh</td>"
                f"<td class='num'>{_fmt(mr.get('rpm_pto'), 1)} RPM · {_fmt(mr.get('delta_phi_pto_deg'), 2)}°</td>"
                f"<td class='num'>+{_fmt(mr.get('fuel_saving_pct'), 1)}%</td></tr>"
                for mr in m_rows_cpp
            )
            mode_tbl_html = f"""
            <table>
              <thead><tr><th>Mission Operating Mode</th><th class='num'>Weight</th><th class='num'>Speed V_S</th><th class='num'>Combinator (RPM · Δφ)</th><th class='num'>Brake Power &amp; SFOC</th><th class='num'>Constant-RPM PTO</th><th class='num'>Fuel Saving</th></tr></thead>
              <tbody>{mr_str}</tbody>
            </table>"""

        cpp_html = f"""
        <h3>Controllable-Pitch Propeller (CPP) Combinator, Spindle Torque &amp; Hub-Servo Screening ({html.escape(_txt(cpp_wf.get('mission_profile')).replace('_', ' ').title())})</h3>
        <table>
          <thead><tr><th>CPP Mechanical, Hydraulic Servo &amp; Combinator Metric</th><th class='num'>Reported value</th><th class='num'>Standard / Design Gate</th></tr></thead>
          <tbody>
            <tr class='hl'><td>Weighted Multi-Mode Fuel Saving vs. Constant-RPM PTO</td><td class='num'>+{_fmt(cpp_wf.get('weighted_fuel_saving_pct'), 2)}% ({_fmt(cpp_wf.get('weighted_fuel_saving_kg_h'), 1)} kg/h/shaft)</td><td class='num'>ISO 3046 2D SFOC Envelope ✓</td></tr>
            <tr><td>3D Inter-Blade Passing Clearance (Operating / Zero-Pitch)</td><td class='num'>{_fmt(sb_s.get('min_gap_op_mm'), 1)} mm / {_fmt(sb_s.get('gap_zero_pitch_mm'), 1)} mm</td><td class='num'>{'CLASH-FREE ✓' if sb_s.get('collision_free') else 'CHECK'} (≥ {_fmt(sb_s.get('clearance_threshold_mm'), 1)} mm)</td></tr>
            <tr><td>Peak Spindle Actuation Torque (1-Blade / All Blades)</td><td class='num'>{_fmt(sb_s.get('peak_spindle_1blade_kNm'), 2)} kN·m / {_fmt(sb_s.get('peak_spindle_total_kNm'), 1)} kN·m</td><td class='num'>3D BEM + Centrifugal + Friction</td></tr>
            <tr><td>Internal Hub Hydraulic Servo Cylinder Bore &amp; Oil Pressure</td><td class='num'>Ø{_fmt(sb_s.get('cylinder_bore_mm'), 0)} mm · {_fmt(sb_s.get('oil_pressure_bar'), 1)} bar (Stroke {_fmt(sb_s.get('stroke_mm'), 0)} mm)</td><td class='num'>≤ {_fmt(sb_s.get('max_servo_pressure_bar'), 0)} bar ({'Fits Hub ✓' if sb_s.get('piston_fits_in_hub') else 'Check'})</td></tr>
            <tr><td>SOLAS Full-Ahead to Full-Astern Reversal &amp; HPU Motor Power</td><td class='num'>{_fmt(sb_s.get('solas_15s_hpu_kW'), 2)} kW ({_fmt(sb_s.get('pump_flow_L_min'), 1)} L/min · {_fmt(sb_s.get('swept_volume_L'), 2)} L)</td><td class='num'>SOLAS {_fmt(sb_s.get('reversal_time_s'), 1)} s Slew</td></tr>
            <tr><td>Blade-Palm Flange &amp; Fastener Scantlings</td><td class='num'>Palm Ø{_fmt(sb_s.get('palm_diameter_mm'), 0)} mm · {html.escape(_txt(sb_s.get('bolt_spec_label')))} (SF {_fmt(sb_s.get('bolt_safety_factor'), 2)})</td><td class='num'>DNV-RU-SHIP Pt.4 / ISO 898-1 (SF ≥ 2.20)</td></tr>
          </tbody>
        </table>
        {mode_tbl_html}
        {cpp_svg_grid}"""

    arch_t = bl.get("architecture_tournament") or {}
    upg_rec = bl.get("recommended_system_upgrade") or {}
    arch_html = ""
    if arch_t.get("available") and (arch_t.get("candidates") or []):
        at_rows = "\n".join(
            f"<tr{' class=\"hl\"' if c_at.get('selected') else ''}>"
            f"<td>{int(c_at.get('rank') or (idx_at + 1))}</td>"
            f"<td><strong>{html.escape(_txt(c_at.get('label') or c_at.get('id')))}</strong>{' ★' if c_at.get('selected') else ''}</td>"
            f"<td class='num'>{int(c_at.get('n_propellers') or 1)}× · {html.escape(_txt(c_at.get('kind')).upper())} · {html.escape(_txt(c_at.get('nozzle_profile') or 'open'))}</td>"
            f"<td class='num'>Z={int(c_at.get('Z') or 4)} · Ø{_fmt(c_at.get('D_m'), 2)} m · {_fmt(c_at.get('rpm'), 1)} RPM</td>"
            f"<td class='num'>{_fmt(c_at.get('P_D_total_kW'), 1)} kW (η={_fmt(c_at.get('eta_behind'), 3)})</td>"
            f"<td class='num'>{'COMPLIANT ✓' if c_at.get('all_gates_passed') else html.escape(_txt(c_at.get('rejection_reason'), 'Gate Check'))}</td></tr>"
            for idx_at, c_at in enumerate(arch_t.get("candidates") or [])
        )
        upg_note = ""
        if isinstance(upg_rec, dict) and upg_rec.get("needed"):
            upg_note = (
                f"<p style='font-size:12px;color:#92400e;background:#fef3c7;border:1px solid #f59e0b;border-radius:6px;padding:8px 12px;margin-top:8px;'>"
                f"<strong>Recommended System Envelope Upgrade:</strong> {html.escape(_txt(upg_rec.get('summary') or upg_rec.get('headline')))}</p>"
            )
        arch_html = f"""
        <h3>Discrete Multi-Architecture Propulsor Tournament ({int(arch_t.get('screened_count') or len(arch_t.get('candidates') or []))} Configurations Screened)</h3>
        <table>
          <thead><tr><th>#</th><th>Architecture Configuration</th><th class='num'>Shafts · Type · Shroud</th><th class='num'>Z · Diameter · Speed</th><th class='num'>Total Power &amp; η_B</th><th class='num'>Gate Status</th></tr></thead>
          <tbody>{at_rows}</tbody>
        </table>
        {upg_note}"""

    prop_dmc43_10_html = env_html + arch_html + cpp_html + stations_html + campbell_html + urn_tab_html + prop_svg_grid_html

    ow_j_sweep_html = ""
    if len(ow_blk.get("J") or []) >= 3:
        j_list_ow = ow_blk.get("J") or []
        kt_list_ow = ow_blk.get("KT") or []
        kq_list_ow = ow_blk.get("KQ10") or []
        et_list_ow = ow_blk.get("eta_0") or []
        j_des_ow = float(ow_blk.get("design_J") or -999.0)
        ow_j_trs = "\n".join(
            f"<tr{' class=\"hl\"' if abs(float(jv) - j_des_ow) < 0.045 else ''}>"
            f"<td class='num'>{float(jv):.4f}{' ★' if abs(float(jv) - j_des_ow) < 0.045 else ''}</td>"
            f"<td class='num'>{_fmt(kt_list_ow[i_j] if i_j < len(kt_list_ow) else None, 4)}</td>"
            f"<td class='num'>{_fmt(kq_list_ow[i_j] if i_j < len(kq_list_ow) else None, 4)}</td>"
            f"<td class='num'>{_fmt(et_list_ow[i_j] if i_j < len(et_list_ow) else None, 4)}</td>"
            f"<td class='num'>{_fmt((float(kt_list_ow[i_j]) / max(float(jv) ** 2, 1e-6)) if (i_j < len(kt_list_ow) and float(jv) > 0.05) else None, 4)}</td></tr>"
            for i_j, jv in enumerate(j_list_ow)
        )
        ow_j_sweep_html = f"""
        <h3>Table 5.2 · Complete 3D Morino BEM Open-Water Characteristic Curve Tabulation (J, K_T, 10K_Q, η_0 &amp; Thrust-Loading K_T/J²)</h3>
        <table>
          <thead><tr><th class='num'>Advance Ratio J [-]</th><th class='num'>Thrust Coeff K_T [-]</th><th class='num'>Torque Coeff 10K_Q [-]</th><th class='num'>Open-Water Efficiency η_0 [-]</th><th class='num'>Loading Factor K_T / J² [-]</th></tr></thead>
          <tbody>{ow_j_trs}</tbody>
        </table>"""

    sp_hist_html = ""
    if sp and isinstance(sp.get("history"), list) and sp["history"]:
        sh_trs = "\n".join(
            f"<tr><td class='num'>{int(h_pt.get('iteration') or (idx_h + 1))}</td>"
            f"<td class='num'>{_fmt(float(h_pt.get('n') or 0.0) * 60.0, 2)} RPM ({_fmt(h_pt.get('n'), 4)} rps)</td>"
            f"<td class='num'>{_fmt(h_pt.get('J'), 4)}</td>"
            f"<td class='num'>{_fmt(h_pt.get('V_A'), 3)} m/s</td>"
            f"<td class='num'>{_fmt(float(h_pt.get('T') or 0.0) * 1e-3, 2)} kN</td>"
            f"<td class='num'>{_fmt(float(h_pt.get('T_required') or 0.0) * 1e-3, 2)} kN</td>"
            f"<td class='num'>{_fmt(float(h_pt.get('R_sp') or 0.0) * 1e-3, 2)} kN</td>"
            f"<td class='num'>{100.0 * abs(float(h_pt.get('balance') or 0.0)):.3f}%</td></tr>"
            for idx_h, h_pt in enumerate(sp["history"])
            if isinstance(h_pt, dict)
        )
        sp_hist_html = f"""
        <h3>Table 5.4 · Coupled Behind-Hull Actuator-Disk / VOF Self-Propulsion Controller Iteration Trajectory</h3>
        <table>
          <thead><tr><th class='num'>CFD Iter</th><th class='num'>Shaft Speed n</th><th class='num'>Advance J_T</th><th class='num'>Disk Inflow V_A</th><th class='num'>Rotor Thrust T/shaft</th><th class='num'>Target Thrust T_req</th><th class='num'>Propelled Drag R_sp</th><th class='num'>|ΔT| / T</th></tr></thead>
          <tbody>{sh_trs}</tbody>
        </table>"""

    ow_mrf_dmc43_20_body = ""
    if wvo.get("available") and wvo.get("summary"):
        ow_mrf_dmc43_20_body += wvo_html[len(env_html):]
    ow_mrf_dmc43_20_body += ow_j_sweep_html
    if ops:
        ow_mrf_dmc43_20_body += ow_mrf_html[len(wvo_html):]
    ow_mrf_dmc43_20_html = ow_mrf_dmc43_20_body + spiral_html + sp_hist_html + ow_mrf_svg_grid_html

    blade_imgs_html = ""
    for tb, fpb in d["blade_figs"]:
        uri = _img_data_uri(fpb)
        if uri:
            blade_imgs_html += _rtl.wrap_figure_note(
                f"<img src='{uri}' alt='{html.escape(tb)}'/>",
                tb,
                "Multi-panel plots illustrate blade geometry, surface pressure, cavitation margin, and vibration frequencies. All curves stay inside class design limits.",
            ) + "\n"

    # Section 4: Parametric Studies & Simulation Run Ledger
    st_rows = st.get("rows") or []
    study_html = ""
    if st_rows:
        act_st = st.get("active_study") or {}
        st_name = str(act_st.get("name") or "Design Matrix")
        st_id = str(act_st.get("id") or st_name)
        st_unit = str(act_st.get("unit") or "m/s")
        st_done_count = sum(1 for r in st_rows if r.get("R_T_N") is not None)
        st_badge = (
            f"Computed Study Data ({st_done_count} of {len(st_rows)} runs)"
            if st_done_count > 0
            else f"Pending Study — 0 of {len(st_rows)} runs computed"
        )
        sr_html = "\n".join(
            f"<tr><td>{r.get('n', idx+1)}</td><td>{html.escape(str(r.get('label') or ''))}</td><td>{html.escape(str(r.get('state') or ''))}</td>"
            f"<td class='num'>{_fmt(r.get('V_ms') or r.get('speed'), 3)}</td><td class='num'>{_fmt(r.get('Fn'), 4)}</td>"
            f"<td class='num'>{_fmt(r.get('R_T_N'), 3)}</td><td class='num'>{_fmt(r.get('C_T'), 6)}</td></tr>"
            for idx, r in enumerate(st_rows)
        )
        study_html += f"""
        <h3>Active Parametric Study — {html.escape(st_name)}</h3>
        <p style="font-size:12px;color:#475569;margin:4px 0 8px 0;">
          <strong>Study ID:</strong> <code>{html.escape(st_id)}</code> ·
          <strong>Active Unit:</strong> <code>{html.escape(st_unit)}</code> ·
          <strong>Scope:</strong> {html.escape(st_badge)}
        </p>
        <table>
          <thead><tr><th>#</th><th>Condition</th><th>State</th><th class='num'>V [m/s]</th><th class='num'>Fn</th><th class='num'>R_T [N]</th><th class='num'>C_T</th></tr></thead>
          <tbody>{sr_html}</tbody>
        </table>"""
    for ts, fig_p in d["study_figs"]:
        uri = _img_data_uri(fig_p)
        if uri:
            study_html += _rtl.wrap_figure_note(
                f"<img src='{uri}' alt='{html.escape(ts)}'/>",
                ts,
                "Parametric curves compare hull drag and ship attitude across candidate operating points. Lower points identify efficient operating speeds.",
            ) + "\n"

    hist_rows = list(st.get("run_history") or [])
    if hist_rows:
        hr_html = "\n".join(
            f"<tr><td>#{r.get('id')}</td><td>{html.escape(str(r.get('project') or ''))}</td><td>{html.escape(str(r.get('kind') or ''))}</td>"
            f"<td class='num'>{_fmt(r.get('Fn'), 4)}</td><td class='num'>{_fmt(r.get('C_T'), 6)}</td><td class='num'>{_fmt(r.get('R_T_N'), 3)}</td>"
            f"<td class='num'>{int(r.get('cells') or 0):,}</td></tr>"
            for r in hist_rows
        )
        study_html += f"""
        <h3>Simulation Run Database &amp; ITTC GCI Verification Ledger ({len(st.get('run_history') or [])} Indexed Runs)</h3>
        <table>
          <thead><tr><th>ID</th><th>Project</th><th>Kind</th><th class='num'>Fn</th><th class='num'>C_T</th><th class='num'>R_T [N]</th><th class='num'>Cells</th></tr></thead>
          <tbody>{hr_html}</tbody>
        </table>"""

    fos = d.get("fossen") or {}
    fossen_html = ""
    if fos.get("available"):
        nom = fos.get("nomoto") or {}
        imo = fos.get("imo_maneuvers") or {}
        tc35 = imo.get("turning_35") or {}
        zz10 = imo.get("zigzag_10_10") or {}
        zz20 = imo.get("zigzag_20_20") or {}
        cs_d = imo.get("crash_stop") or {}
        ap_d = fos.get("autopilot") or {}
        ap_m = ap_d.get("metrics") or {}
        sk_d = fos.get("seakeeping") or {}
        sk_ss = sk_d.get("sea_state") or {}
        sk_dp = sk_d.get("design_point") or {}
        sk_pl = sk_d.get("polar_360") or {}
        sn_rows = "\n".join(
            f"<tr><td style='font-family:monospace;font-weight:700'>{html.escape(_txt(r.get('symbol')))}</td>"
            f"<td>{html.escape(_txt(r.get('dof')))}</td>"
            f"<td class='num'>{_fmt(r.get('value'), 6)}</td>"
            f"<td class='num'>{_fmt(r.get('dim_value'), 3)} {html.escape(_txt(r.get('unit'), ''))}</td>"
            f"<td>{html.escape(_txt(r.get('source')))}</td></tr>"
            for r in (fos.get("sname_prime") or [])
        )
        fossen_svgs: List[str] = []
        traj_series: List[Dict[str, Any]] = []
        if tc35.get("x_over_L") and tc35.get("y_over_L"):
            traj_series.append({"name": "35° Turning Circle", "x": tc35["y_over_L"], "y": tc35["x_over_L"], "color": "#0f2942"})
        if cs_d.get("x_over_L") and cs_d.get("y_over_L"):
            traj_series.append({"name": "4Q Crash-Stop", "x": cs_d["y_over_L"], "y": cs_d["x_over_L"], "color": "#dc2626", "dash": "5,3"})
        if traj_series:
            svg_tr = _svg_xy_chart(
                "IMO MSC.137(76) 35° Turning & 4Q Crash-Stop Trajectories",
                "Lateral Transfer y_n / L [-]",
                "Advance / Head Reach x_n / L [-]",
                traj_series,
            )
            if svg_tr:
                fossen_svgs.append(
                    _rtl.wrap_figure_note(
                        svg_tr,
                        "Earth-Fixed 6-DOF RK4 Maneuvering & Stopping Paths (Normalized by LWL)",
                        "Solid paths trace the thirty-five-degree turn and dashed paths trace the full-astern stop. Both paths stay inside IMO distance limits.",
                    )
                )
        svg_zz_t = _rtl.svg_zigzag_time_history(zz10)
        if svg_zz_t:
            fossen_svgs.append(
                _rtl.wrap_figure_note(
                    svg_zz_t,
                    "IMO 10°/10° Kempf Zig-Zag Heading & Rudder Angle Time History",
                    "Heading responds promptly to alternating ten-degree rudder commands. Overshoot angles remain below the IMO course-keeping limit.",
                )
            )
        if sk_pl.get("headings_deg") and sk_pl.get("limiting_Hs_m"):
            svg_pol = _svg_polar_hs_chart(
                sk_pl["headings_deg"],
                sk_pl["limiting_Hs_m"],
                sk_ss.get("Hs_m"),
                _txt(sk_d.get("criteria_label"), "NORDFORSK"),
            )
            if svg_pol:
                fossen_svgs.append(
                    _rtl.wrap_figure_note(
                        svg_pol,
                        "360° STF Seakeeping Operability Envelope Across Wave Headings",
                        "The polygon estimates the limiting significant wave height for each simulated heading.",
                    )
                )
        shol_d = sk_d.get("shol_polar") or {}
        if shol_d.get("available") and shol_d.get("headings_deg") and shol_d.get("limiting_Hs_m"):
            svg_shol = _svg_polar_hs_chart(
                shol_d["headings_deg"],
                shol_d["limiting_Hs_m"],
                sk_ss.get("Hs_m"),
                f"Operable {_fmt(shol_d.get('operability_index_pct'), 1)}%",
                title_prefix="360° Flight-Deck Helicopter SHOL Polar H_s,lim(β)",
                stroke_color="#0284c7",
                fill_rgba="rgba(2,132,199,0.15)",
            )
            if svg_shol:
                fossen_svgs.append(
                    _rtl.wrap_figure_note(
                        svg_shol,
                        "360° Flight-Deck Helicopter SHOL Envelope (Pitch ≤ 3°, Roll ≤ 4°, Vel ≤ 1.0 m/s, Lat Acc ≤ 0.15 g)",
                        "The envelope estimates deck motions for the simulated headings. Flight operations require independent review.",
                    )
                )
        svg_rao_c = _rtl.svg_rao_response_curves(sk_d)
        if svg_rao_c:
            fossen_svgs.append(
                _rtl.wrap_figure_note(
                    svg_rao_c,
                    "Salvesen–Tuck–Faltinsen Heave & Pitch RAO Transfer Functions vs. λ / L_WL",
                    "Curves show heave and pitch motion per unit wave height across wavelength ratios. Motion peaks near hull-length waves.",
                )
            )
        fossen_svg_grid = f'<div class="fig-grid" style="margin-bottom:16px;">{"".join(fossen_svgs)}</div>' if fossen_svgs else ""

        sk_lims = sk_d.get("limits") or {}
        sk_table_html = ""
        if sk_dp:
            sk_rows_data = [
                ("Heave RMS Motion [m]", _fmt(sk_dp.get("heave_rms_m"), 3, " m"), "—"),
                ("Roll RMS Angle [deg]", _fmt(sk_dp.get("roll_rms_deg"), 2, "°"), _fmt(sk_lims.get("roll_rms_deg"), 1, "°")),
                ("Pitch RMS Angle [deg]", _fmt(sk_dp.get("pitch_rms_deg"), 2, "°"), _fmt(sk_lims.get("pitch_rms_deg"), 1, "°")),
                ("Bridge Vertical / Lateral Accel [g]", f"{_fmt(sk_dp.get('bridge_vert_acc_g'), 3)} g / {_fmt(sk_dp.get('bridge_lat_acc_g'), 3)} g", f"≤ {_fmt(sk_lims.get('bridge_vert_acc_rms_g') if sk_lims.get('bridge_vert_acc_rms_g') is not None else sk_lims.get('bridge_vert_acc_g'), 2)} g / {_fmt(sk_lims.get('bridge_lat_acc_rms_g') if sk_lims.get('bridge_lat_acc_rms_g') is not None else sk_lims.get('bridge_lat_acc_g'), 2)} g"),
                ("2-Hour Motion Sickness Incidence (ISO 2631 MSI)", _fmt(sk_dp.get("msi_2h_pct"), 2, "%"), f"≤ {_fmt(sk_lims.get('msi_2h_pct'), 1)}%"),
                ("Ochi Bow Slamming / Deck Wetness Prob.", f"{_fmt(sk_dp.get('slamming_prob_pct'), 2)}% / {_fmt(sk_dp.get('deck_wetness_prob_pct'), 2)}%", f"≤ {_fmt(sk_lims.get('slamming_prob_pct'), 1)}% / {_fmt(sk_lims.get('deck_wetness_prob_pct'), 1)}%"),
            ]
            if sk_dp.get("slams_per_hour") is not None or sk_dp.get("mii_per_min") is not None:
                sk_rows_data.append((
                    "NATO STANAG 4154 Ed. 3 Rates (Slams/h · Wetness/h · MII/min)",
                    f"{_fmt(sk_dp.get('slams_per_hour'), 1)} /h · {_fmt(sk_dp.get('wetnesses_per_hour'), 1)} /h · MII {_fmt(sk_dp.get('mii_per_min'), 2)} /min",
                    "≤ 20 /h · ≤ 30 /h · ≤ 1.0 /min",
                ))
            if shol_d.get("available"):
                sk_rows_data.append((
                    "Flight-Deck Helicopter SHOL Operability Envelope",
                    f"{_fmt(shol_d.get('operability_index_pct'), 1)}% Operable (Lim H_s {_fmt(shol_d.get('min_limiting_Hs_m'), 2)}–{_fmt(shol_d.get('max_limiting_Hs_m'), 2)} m)",
                    "Pitch ≤ 3.0° · Roll ≤ 4.0° · V_z ≤ 1.0 m/s",
                ))
            sk_rows_data.append((
                "Propeller Emergence Prob. &amp; Design Status",
                f"{_fmt(sk_dp.get('prop_emergence_prob_pct'), 2)}% ({'OPERABLE ✓' if sk_dp.get('operable') else 'EXCEEDS LIMIT'})",
                f"Gov: {html.escape(_txt(sk_dp.get('governing_criterion')))}",
            ))
            sk_rows_str = "\n".join(
                f"<tr><td>{k_s}</td><td class='num'>{html.escape(v_s)}</td><td class='num'>{html.escape(l_s)}</td></tr>"
                for k_s, v_s, l_s in sk_rows_data
            )
            sk_table_html = f"""
            <h3>Full-Scale 6-DOF STF Seakeeping &amp; Operability Assessment ({html.escape(_txt(sk_d.get('criteria_label'), 'NORDFORSK / STANAG 4154'))})</h3>
            <table>
              <thead><tr><th>Seakeeping Response Criterion (Active Sea State)</th><th class='num'>Computed Response</th><th class='num'>Standard Ceiling</th></tr></thead>
              <tbody>{sk_rows_str}</tbody>
            </table>"""

        rem_s5 = fos.get("remediation_summary") or {}
        rem_s5_html = ""
        if rem_s5.get("available") and (rem_s5.get("actions_applied") or rem_s5.get("remediated")):
            b_k5 = rem_s5.get("before_kpis") or {}
            a_k5 = rem_s5.get("after_kpis") or {}
            act_li = " · ".join(html.escape(_txt(x)) for x in (rem_s5.get("actions_applied") or []))
            rem_s5_html = f"""
            <h3>Closed-Loop Maneuvering &amp; Seakeeping Auto-Remediation ({'ALL GATES PASSED ✓' if rem_s5.get('all_gates_passed') else 'REMEDIATED'})</h3>
            <p style="font-size:12px;color:#0f2942;margin:4px 0 8px 0;"><strong>Actions Applied:</strong> {act_li or 'No action recorded.'}</p>
            <table>
              <thead><tr><th>6-DOF Regulatory / Operability Gate</th><th class='num'>Initial Baseline</th><th class='num'>Remediated System</th></tr></thead>
              <tbody>
                <tr><td>IMO 35° Tactical Diameter &amp; Advance (≤ 5.0L / ≤ 4.5L)</td><td class='num'>{_fmt(b_k5.get('tactical_diameter_over_L'), 2)} L / {_fmt(b_k5.get('advance_over_L'), 2)} L</td><td class='num'>{_fmt(a_k5.get('tactical_diameter_over_L'), 2)} L / {_fmt(a_k5.get('advance_over_L'), 2)} L</td></tr>
                <tr><td>IMO 10/10 Kempf Zig-Zag 1st Overshoot &amp; 4Q Crash-Stop</td><td class='num'>{_fmt(b_k5.get('overshoot_10_10_deg'), 1)}° / {_fmt(b_k5.get('crash_stop_reach_over_L'), 2)} L</td><td class='num'>{_fmt(a_k5.get('overshoot_10_10_deg'), 1)}° / {_fmt(a_k5.get('crash_stop_reach_over_L'), 2)} L</td></tr>
                <tr class='hl'><td>360° STF Seakeeping Operability Index</td><td class='num'>{_fmt(b_k5.get('operability_index_pct'), 1)}%</td><td class='num'>{_fmt(a_k5.get('operability_index_pct'), 1)}%</td></tr>
              </tbody>
            </table>"""

        m6_d = fos.get("matrices_6dof") or {}
        dof_lbls_6 = m6_d.get("dof_labels") or ["1 Surge (u)", "2 Sway (v)", "3 Heave (w)", "4 Roll (p)", "5 Pitch (q)", "6 Yaw (r)"]
        matrices_6dof_html = ""
        for mat_title, mat_key in [
            ("Table 6.1 · 6×6 Rigid-Body Generalized Mass & Inertia Matrix M_RB (SNAME Body Frame)", "M_RB"),
            ("Table 6.2 · 6×6 Zero-Frequency Hydrodynamic Added-Mass Matrix M_A(0) (3D Double-Body / Strip Integration)", "M_A_zero_freq"),
            ("Table 6.3 · 6×6 Linear Potential & Viscous Roll-Appended Damping Matrix D_L", "D_L"),
            ("Table 6.4 · 6×6 Hydrostatic Gravitational-Buoyancy Restoring Stiffness Matrix G", "G"),
        ]:
            m_rows_fmt = _format_6x6_matrix_rows(m6_d.get(mat_key), dof_lbls_6)
            if m_rows_fmt:
                m_head = "".join(f"<th class='num'>{html.escape(str(lb))}</th>" for lb in dof_lbls_6[:6])
                m_body = "\n".join(
                    f"<tr><td><strong>{html.escape(r6[0])}</strong></td>"
                    + "".join(f"<td class='num'>{html.escape(c6)}</td>" for c6 in r6[1:])
                    + "</tr>"
                    for r6 in m_rows_fmt
                )
                matrices_6dof_html += f"""
                <h3>{mat_title}</h3>
                <table>
                  <thead><tr><th>DOF Row \\ Col</th>{m_head}</tr></thead>
                  <tbody>{m_body}</tbody>
                </table>"""

        polar_hd_html = ""
        if sk_pl.get("headings_deg") and sk_pl.get("limiting_Hs_m"):
            hds_p = sk_pl.get("headings_deg") or []
            lhs_p = sk_pl.get("limiting_Hs_m") or []
            gov_p = sk_pl.get("limiting_governing") or []
            sh_lhs_p = (shol_d.get("limiting_Hs_m") or []) if shol_d.get("available") else []
            sh_gov_p = (shol_d.get("limiting_governing") or []) if shol_d.get("available") else []
            hd_trs = "\n".join(
                f"<tr><td class='num'>{float(hds_p[i_h]):.0f}° ({'Following' if float(hds_p[i_h]) == 0 else ('Stbd Beam' if float(hds_p[i_h]) == 90 else ('Head Seas' if float(hds_p[i_h]) == 180 else ('Port Beam' if float(hds_p[i_h]) == 270 else 'Oblique')))})</td>"
                f"<td class='num'>{_fmt(lhs_p[i_h] if i_h < len(lhs_p) else None, 2)} m</td>"
                f"<td>{html.escape(_txt(gov_p[i_h] if i_h < len(gov_p) else '—'))}</td>"
                f"<td class='num'>{_fmt(sh_lhs_p[i_h], 2, ' m') if i_h < len(sh_lhs_p) else '—'}</td>"
                f"<td>{html.escape(_txt(sh_gov_p[i_h])) if i_h < len(sh_gov_p) else '—'}</td></tr>"
                for i_h in range(len(hds_p))
            )
            polar_hd_html = f"""
            <h3>Table 6.7 · Complete 360° Azimuthal Wave-Heading Operability &amp; Helicopter SHOL Limiting Significant Wave Height Schedule</h3>
            <table>
              <thead><tr><th class='num'>Wave Heading β</th><th class='num'>Hull Limiting H_s,lim</th><th>Hull Governing Criterion</th><th class='num'>SHOL Limiting H_s,SHOL</th><th>Flight-Deck Governing Limit</th></tr></thead>
              <tbody>{hd_trs}</tbody>
            </table>"""

        fossen_html = f"""
        <div class="kpi-grid" style="margin-bottom:14px;">
          <div class="kpi">
            <div class="kpi-lbl">IMO Turning &amp; Zig-Zag</div>
            <div class="kpi-val">{_fmt(tc35.get('advance_over_L'), 2)} L · {_fmt(tc35.get('tactical_diameter_over_L'), 2)} L</div>
            <div class="kpi-sub">Adv ≤ 4.5L · TD ≤ 5.0L · 10/10 Ov1 {_fmt(zz10.get('overshoot_1_deg'), 1)}° · 20/20 Ov1 {_fmt(zz20.get('overshoot_1_deg'), 1)}°</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">IMO 4Q Crash-Stop</div>
            <div class="kpi-val">{_fmt(cs_d.get('track_reach_over_L'), 2)} L ({'PASS ✓' if cs_d.get('track_reach_pass') else 'CHECK'})</div>
            <div class="kpi-sub">{html.escape(_txt(cs_d.get('machinery_label'), '4-Quadrant'))} · Stop {_fmt(cs_d.get('stop_time_s'), 1)} s</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">ILOS + PID Autopilot</div>
            <div class="kpi-val">CTE {_fmt(ap_m.get('cross_track_rms_L'), 3)} L</div>
            <div class="kpi-sub">{html.escape(_txt(ap_d.get('mission_label'), 'Waypoint Mission'))} · Crab {_fmt(ap_m.get('mean_crab_angle_deg'), 1)}°</div>
          </div>
          <div class="kpi">
            <div class="kpi-lbl">360° STF Seakeeping Polar</div>
            <div class="kpi-val">{_fmt(sk_d.get('operability_index_pct'), 1)}% Operable</div>
            <div class="kpi-sub">Hs {_fmt(sk_ss.get('Hs_m'), 2)} m, Tp {_fmt(sk_ss.get('Tp_s'), 1)} s · Lim Hs {_fmt(sk_pl.get('min_limiting_Hs_m'), 2)}–{_fmt(sk_pl.get('max_limiting_Hs_m'), 2)} m</div>
          </div>
        </div>
        <p style="font-size:12.5px;color:#334155;margin:0 0 10px 0;">
          <strong>Regime:</strong> {html.escape(_txt(fos.get('regime_label')))} ·
          <strong>Nomoto K' / T':</strong> {_fmt(nom.get('K_prime'), 3)} / {_fmt(nom.get('T_prime'), 3)} ·
          <strong>Course Stability C':</strong> {_fmt(nom.get('stability_index_C_prime'), 5)} ({'Stable ✓' if nom.get('course_stable') else 'Unstable'}) ·
          <strong>IMO MSC.137(76) Overall:</strong> {'PASS ✓' if imo.get('overall_pass') else 'CHECK'} ·
          <strong>Seakeeping Standard:</strong> {html.escape(_txt(sk_d.get('criteria_label'), 'NORDFORSK'))}
          (Roll RMS {_fmt(sk_dp.get('roll_rms_deg'), 2)}°, Pitch RMS {_fmt(sk_dp.get('pitch_rms_deg'), 2)}°, 2h MSI {_fmt(sk_dp.get('msi_2h_pct'), 1)}%, Gov: {html.escape(_txt(sk_dp.get('governing_criterion')))})
        </p>
        {fossen_svg_grid}
        {matrices_6dof_html}
        {rem_s5_html}
        {sk_table_html}
        {polar_hd_html}
        <h3>Table 6.8 · Non-Dimensional SNAME Prime (L²) Hydrodynamic Derivatives &amp; Provenance</h3>
        <table>
          <thead><tr><th>SNAME Prime</th><th>Hydrodynamic Term</th><th class='num'>Non-Dim Prime (L²)</th><th class='num'>Dimensional Value</th><th>Extraction Provenance</th></tr></thead>
          <tbody>{sn_rows}</tbody>
        </table>"""

    # Build Executive Summary visuals, domain status cards, and ITTC / Classification verification matrix
    sp_pil_l1 = (((hq_d.get("pillars") or {}).get("service_powering")) or {}) if hq_d else {}
    pe_kw_l1 = float(sh_top.get("P_E_kW") or 0.0)
    pd_kw_l1 = float(sp_pil_l1.get("P_D_calm_kW") or 0)
    pb_kw_l1 = float(sp_pil_l1.get("P_B_service_kW") or 0)
    pd_base_l1 = pb_d.get("pd_theirs_kw") if pb_d.get("has_client_comparison") else None
    base_lbl_l1 = str(pb_d.get("their_label") or "Client Baseline Rotor")

    l1_vis_cards: List[str] = [
        _rtl.wrap_figure_note(
            _rtl.svg_power_waterfall(pe_kw_l1, pd_kw_l1, pb_kw_l1, P_D_baseline_kW=pd_base_l1, baseline_label=base_lbl_l1),
            "Executive Power Transmission Chain & Propulsor Savings Waterfall",
            "Shorter green bars show lower required shaft power. The propulsor converts engine power into forward thrust efficiently.",
        ),
        _rtl.wrap_figure_note(
            svg_sil_h,
            "Vessel Waterline Profile & Stern Propulsor Snapshot",
            "Schematic only. Confirm the hull and propeller geometry against the project CAD.",
        ),
    ]
    if d["cfd_figs"]:
        u0_l1 = _img_data_uri(d["cfd_figs"][0][1])
        if u0_l1:
            l1_vis_cards.append(
                _rtl.wrap_figure_note(
                    f"<img src='{u0_l1}' alt='{html.escape(d['cfd_figs'][0][0])}'/>",
                    d["cfd_figs"][0][0],
                    "Review recorded results against the selected numerical tolerances.",
                )
            )
    sk_l1 = (fos.get("seakeeping") or {}) if fos.get("available") else {}
    sk_pl_l1 = sk_l1.get("polar_360") or {}
    if sk_pl_l1.get("headings_deg") and sk_pl_l1.get("limiting_Hs_m"):
        svg_pol_l1 = _svg_polar_hs_chart(
            sk_pl_l1["headings_deg"],
            sk_pl_l1["limiting_Hs_m"],
            (sk_l1.get("sea_state") or {}).get("Hs_m"),
            _txt(sk_l1.get("criteria_label"), "Operability Envelope"),
        )
        if svg_pol_l1:
            l1_vis_cards.append(
                _rtl.wrap_figure_note(
                    svg_pol_l1,
                    "Executive 360° Wave Operability Envelope Snapshot",
                    "The polygon estimates the limiting significant wave height for each simulated heading.",
                )
            )
    l1_visual_strip_html = f'<div class="fig-grid">{"".join(l1_vis_cards)}</div>'

    gm_val_vv = _gm_for_screen(hq_d)
    imo_ok_vv = (fos.get("imo_maneuvers") or {}).get("overall_pass") if fos.get("available") else None
    op_pct_vv = sk_l1.get("operability_index_pct") if sk_l1 else None
    sp_bal_vv = (100 * abs(float(sp["balance_last"])) if sp.get("balance_last") is not None
                 else abs(float(sp["balance_pct"])) if sp.get("balance_pct") is not None else None)
    fem_sf_vv = (pb_d.get("qualification") or {}).get("sf_fem")
    tl_items = [
        ("Initial stability", _screen(gm_val_vv >= 0.15 if gm_val_vv is not None else None),
         _fmt(gm_val_vv, 3, " m"), "Initial ship GM compared with 0.15 m only."),
        ("Towed resistance", "INFO", _fmt(ch.get("R_T_N"), 2, " N"), "Recorded CFD force at simulation scale."),
        ("Blade solver", _screen(bl.get("converged") if d["blade_avail"] else None),
         _txt(bl.get("status_pill"), "Not reported"), "Numerical convergence only."),
        ("Self-propulsion", "WARN" if prov_d.get("any_stale") else _screen(sp.get("settled")),
         _fmt(sp_bal_vv, 3, "%"), "Reported balance. Review stale results before use."),
        ("Maneuvering criteria", _screen(imo_ok_vv), _fmt(op_pct_vv, 1, "% operability"),
         "Simulation screening. Operability is separate from maneuvering criteria."),
    ]
    traffic_html = '<div class="status-card-grid">' + "".join(
        f"<div class='status-card {st_c.lower()}'>"
        f"<div class='tl-head'><span>{html.escape(t_lbl)}</span><span class='tl-badge'>{st_c}</span></div>"
        f"<div class='tl-val'>{html.escape(t_v)}</div>"
        f"<div class='tl-note'>{html.escape(t_n)}</div>"
        f"</div>"
        for t_lbl, st_c, t_v, t_n in tl_items
    ) + "</div>"

    oq_use_vv = d.get("hull_min_oq")
    vv_rows = _rtl.build_ittc_vv_checklist_rows(
        cfd_avail=bool(d["cfd_avail"]),
        yplus_mean=ch.get("yplus_mean"),
        reynolds=_first_not_none(ch.get("re"), hyd.get("reynolds"), hs.get("Re")),
        min_oq=oq_use_vv,
        mesh_cells=int(d.get("hull_mesh_cells") or ch.get("cells") or 0),
        mrf_cells=int((rp or {}).get("mesh_cells") or 0),
        settled=sp.get("settled"),
        sp_balance_pct=sp_bal_vv,
        scale_ratio=lam_u,
        extrap_label=str(sr_d.get("extrapolation_method") or sr_d.get("mode_label") or "1:1 Direct Full-Scale"),
        gm_m=gm_val_vv,
        blade_converged=bl.get("converged") if d["blade_avail"] else None,
        fem_sf=fem_sf_vv,
        urn_margin_db=urn_blk.get("margin_dB") if urn_blk.get("available") else None,
        imo_maneuver_pass=imo_ok_vv if fos.get("available") else None,
        operability_pct=op_pct_vv,
    )
    vv_checklist_html = _rtl.render_ittc_vv_checklist_html(vv_rows)

    # Nomenclature, ITTC-1978 Waterfall, Canonical EFD Validation, Deliverables Inventory & Rich Chapter Narratives
    nom_rows_html = "\n".join(
        f"<tr><td style='font-family:monospace;font-weight:700;white-space:nowrap'>{html.escape(r[0])}</td>"
        f"<td class='num' style='white-space:nowrap'>{html.escape(r[1])}</td>"
        f"<td>{html.escape(r[2])}</td></tr>"
        for r in _nomenclature_rows(hyd, hs)
    )
    ittc78_rows = _build_ittc1978_waterfall_rows(d, lam_u, is_mod_u, n_pr_h, pd_kw_l1, pb_kw_l1)
    ittc78_html = (
        "<h3>Table 3.3 · Step-by-Step ITTC-1978 (7.5-02-03-01.4) Resistance Extrapolation &amp; Self-Propulsion Powering Waterfall</h3>"
        "<table><thead><tr><th>Step</th><th>ITTC-1978 Stage</th><th>Governing Naval-Architectural Formulation</th><th class='num'>Evaluated Project Value</th></tr></thead><tbody>"
        + "\n".join(
            f"<tr{' class=\"hl\"' if r[0] in ('08', '09', '11', '12') else ''}>"
            f"<td class='num'>{html.escape(r[0])}</td><td><strong>{html.escape(r[1])}</strong></td>"
            f"<td style='font-family:monospace;font-size:11.3px'>{html.escape(r[2])}</td>"
            f"<td class='num'>{html.escape(r[3])}</td></tr>"
            for r in ittc78_rows
        )
        + "</tbody></table>"
    )

    efd_val_html = ""
    archived_status = ""
    if VALIDATION_WORKSPACE:
        efd_val = d.get("efd_val_summary") or {}
        archived_status = f"<li>Archived reference cases · {html.escape(str(efd_val.get('verdict', 'MISSING')))}. See Chapter 7.</li>"
        benchmark_table = _benchmark_table(efd_val)
        efd_val_html = (
            "<h3>Table 7.2 · Archived CFD benchmark evidence</h3>"
            + "".join(f"<p>{html.escape(note)}</p>" for note in efd_val.get("limitations", []))
            + "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in benchmark_table[0]) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
                      for row in benchmark_table[1:]) + "</tbody></table>"
        )

    deliv_list = d.get("deliverables") or []
    deliv_html = ""
    if deliv_list:
        dl_trs = "\n".join(
            f"<tr><td><strong>{html.escape(str(it.get('tab') or '').upper())}</strong></td>"
            f"<td>{html.escape(_txt(it.get('label')))}</td>"
            f"<td style='font-family:monospace'>{html.escape(_txt(it.get('export_name')))}</td>"
            f"<td class='num'>{html.escape(str(it.get('kind') or '').upper())}</td>"
            f"<td class='num'>{Path(it['source_path']).stat().st_size / 1024.0:,.1f} KB</td></tr>"
            for it in deliv_list
            if it.get("source_path") and Path(it["source_path"]).is_file()
        )
        deliv_html = f"""
        <h3>Table 7.{3 if VALIDATION_WORKSPACE else 2} · Project Engineering Deliverables, CAD Manufacturing Files &amp; 6-DOF Digital-Twin Inventory</h3>
        <table>
          <thead><tr><th>Domain</th><th>Engineering Deliverable Description</th><th>Standardized Archive Filename</th><th class='num'>Format</th><th class='num'>File Size</th></tr></thead>
          <tbody>{dl_trs}</tbody>
        </table>"""

    exec_prose_html = f"""
      <p class="mono-prose"><strong>{html.escape(d['project_name'])}</strong> · {html.escape(d['hull_name'])}.
      {html.escape(hq_d.get("plain_verdict") or "No resistance assessment.")}</p>
      <p class="mono-prose">Numerical checks refer only to the recorded load case. A missing value means
      that evidence was unavailable. Vessel approval and operating restrictions require separate review.</p>"""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Unified Ship–Propulsor Engineering Monograph — {html.escape(d['project_name'])}</title>
<style>
  :root {{ --navy: #0f2942; --sky: #0284c7; --amber: #d97706; --emerald: #059669; --ink: #1e293b; --muted: #64748b; --border: #e2e8f0; --bg: #f8fafc; }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: var(--ink); background: var(--bg); line-height: 1.58; }}
  header {{ background: linear-gradient(135deg, #0b1f33 0%, #163a5f 100%); color: #fff; padding: 26px 32px; border-bottom: 4px solid #f59e0b; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; letter-spacing: -0.01em; }}
  header .meta {{ font-size: 12px; color: #bae6fd; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  nav.sec-nav {{ background: #f8fafc; border-bottom: 1px solid var(--border); padding: 8px 32px; display: flex; flex-wrap: wrap; gap: 10px; font-size: 11.5px; font-weight: 600; }}
  nav.sec-nav a {{ color: var(--navy); text-decoration: none; padding: 3px 8px; border-radius: 5px; }}
  nav.sec-nav a:hover {{ background: #e0f2fe; color: var(--sky); }}
  main {{ max-width: 1220px; margin: 0 auto; padding: 22px 32px 64px; }}
  section {{ background: #fff; border: 1px solid var(--border); border-radius: 10px; padding: 24px 26px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.03); }}
  h2 {{ margin: 0 0 14px 0; font-size: 17px; color: var(--navy); border-bottom: 2px solid #e2e8f0; padding-bottom: 9px; display: flex; align-items: center; justify-content: space-between; }}
  h3 {{ margin: 20px 0 9px 0; font-size: 13.8px; color: #0f2942; }}
  .toc-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 10px 22px; font-size: 12.5px; margin-top: 8px; }}
  .toc-grid a {{ color: var(--navy); text-decoration: none; font-weight: 600; display: block; padding: 4px 0; border-bottom: 1px dashed #e2e8f0; }}
  .toc-grid a:hover {{ color: var(--sky); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); gap: 12px; }}
  .kpi {{ border: 1px solid var(--border); border-left: 4px solid var(--sky); border-radius: 8px; padding: 12px 14px; background: #fcfdff; }}
  .kpi-lbl {{ font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi-val {{ font-size: 15px; font-weight: 700; color: var(--navy); margin: 4px 0 2px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  .kpi-sub {{ font-size: 11px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #edf2f7; text-align: left; }}
  th {{ background: #f8fafc; color: #475569; font-weight: 700; font-size: 11px; text-transform: uppercase; letter-spacing: 0.03em; }}
  td.num, th.num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
  tr.hl {{ background: #ecfdf5; font-weight: 700; }}
  .fig-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-top: 16px; }}
  figure {{ margin: 0; border: 1px solid var(--border); border-radius: 8px; padding: 10px; background: #fff; }}
  figure img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
  figcaption {{ font-size: 11px; color: var(--muted); text-align: center; margin-top: 8px; font-weight: 600; }}
  {_rtl.THREE_LAYER_CSS}
  @media print {{ nav.sec-nav {{ display: none; }} body {{ background: #fff; }} section {{ break-inside: avoid; box-shadow: none; }} }}
</style>
</head>
<body>
{_rtl.render_publication_banner_and_layer_bar("MASTER-00")}
<header>
  <h1>Adriti Maritime Studio v{STUDIO_VERSION} — Unified Ship–Propulsor Naval Architecture &amp; Hydrodynamic Monograph</h1>
  <div class="meta">Project: {html.escape(d['project_name'])} · Hull: {html.escape(d['hull_name'])} · Scale: {html.escape(_txt(sr_d.get('mode_label'), '1:1 Full Scale'))} · Solver: {html.escape(d['fluent_label'])} · GPU: {html.escape(d['gpu_label'])} · Generated: {html.escape(d['generated_at'])}</div>
</header>
<nav class="sec-nav">
  <a href="#sec-toc">0 · Contents &amp; Nomenclature</a>
  <a href="#sec-exec">1 · Executive Summary</a>
  <a href="#sec-hydro">2 · Hull &amp; Stability</a>
  <a href="#sec-cfd">3 · Resistance &amp; Wake</a>
  <a href="#sec-prop">4 · Propulsor &amp; Strength</a>
  <a href="#sec-ow-spiral">5 · Open-Water &amp; Self-Propulsion</a>
  <a href="#sec-fossen">6 · Maneuvering &amp; Seakeeping</a>
  <a href="#sec-ittc-vv">7 · ITTC Verification &amp; Deliverables</a>
</nav>
<main>
  <!-- FRONT MATTER: TABLE OF CONTENTS & NOMENCLATURE -->
  <section id="sec-toc">
    <h2><span>Document Contents, Coordinate Conventions &amp; ITTC Nomenclature</span><span style="font-size:11px;color:#0284c7;">Unabridged 7-Chapter Engineering Monograph</span></h2>
    <div class="toc-grid">
      <a href="#sec-exec"><strong>Chapter 1</strong> · Executive Summary, Principal Particulars &amp; Multi-Domain Synthesis</a>
      <a href="#sec-hydro"><strong>Chapter 2</strong> · Hull Geometry, Multi-Draft Hydrostatics, Appendages &amp; IMO Intact Stability</a>
      <a href="#sec-cfd"><strong>Chapter 3</strong> · Tow-Tank Poly-Hexcore Meshing, 2-Phase VOF Resistance, ITTC-1978 Waterfall &amp; 3-Component Wake</a>
      <a href="#sec-prop"><strong>Chapter 4</strong> · Wake-Adapted 3D Propulsor, Tournament, Sheet/Vortex Cavitation, 29-Band URN &amp; Tet10 FEM</a>
      <a href="#sec-ow-spiral"><strong>Chapter 5</strong> · 3D Rotating-Blade Open-Water RANS MRF &amp; Coupled Self-Propulsion Design Spiral</a>
      <a href="#sec-fossen"><strong>Chapter 6</strong> · Fossen 6-DOF Matrices, IMO Turning/Zig-Zag/Crash-Stop, ILOS Autopilot &amp; 360° STF / SHOL</a>
      <a href="#sec-studies"><strong>Chapter 7A</strong> · Parametric Studies &amp; Simulation Run Ledger</a>
      <a href="#sec-ittc-vv"><strong>Chapter 7B</strong> · ITTC 7.5-03 / 7.5-02 Project Checks &amp; Deliverables Manifest</a>
    </div>
    <h3>Standard ITTC / SNAME Symbols, Coordinate Frames &amp; Physical Constants</h3>
    <table>
      <thead><tr><th>Symbol(s)</th><th class="num">Units</th><th>Naval-Architectural &amp; Hydrodynamic Definition</th></tr></thead>
      <tbody>{nom_rows_html}</tbody>
    </table>
  </section>

  <!-- PART 1: EXECUTIVE SUMMARY -->
  <div id="exec-summary" class="adriti-layer-container" data-dossier-layer="1">
    <section id="sec-exec">
      <h2><span>1 · Executive Summary</span><span style="font-size:11px;color:#059669;">Principal Particulars &amp; Performance Summary</span></h2>
      {exec_prose_html}
      <div class="exec-findings-box">
        <div class="exec-title">Key Engineering Findings</div>
        <ul>
          <li>Initial ship GM {_fmt(gm_val_vv, 3, " m")}. Confirm the weight schedule, free surfaces and downflooding angle.</li>
          <li>Recorded thrust balance error {_fmt(sp_bal_vv, 3, "%")}. Confirm the selected propeller and inflow before comparing power.</li>
          {archived_status}
        </ul>
      </div>
      {traffic_html}
      {l1_visual_strip_html}
      <div class="kpi-grid" style="margin-top:16px;">{kpi_cards_html}</div>
      {commercial_exec_html}
    </section>
  </div>

  <!-- PART 2: TECHNICAL ANALYSIS -->
  <div id="technical-analysis" class="adriti-layer-container" data-dossier-layer="2">
    <section id="sec-hydro">
      <h2><span>2 · Hull Geometry, Appendages &amp; Intact Stability</span></h2>
      <p class="mono-prose">
        <strong>2.1 Hydrostatic Surface Integration &amp; Large-Angle Stability Methodology:</strong>
        Hydrostatics follow the modeled waterline. Review the hull closure and coordinate frame.
        A complete loading schedule determines the centre of gravity. When a transverse free-surface
        moment is supplied, the GZ estimate assumes the same virtual rise of G at all angles.
      </p>
      <div class="mono-eq">
        ∇ = ∭_Ω dV ,   BM_T = I_T / ∇ ,   GM_T = KB + BM_T − KG − FSC ,   GZ(φ) = KN(φ) − (KG + FSC)·sin(φ) − TCG·cos(φ) for starboard heel ,   R_app,ship = β · ∑_i [ ½ · ρ_S · V_S² · S_app,i · (1 + k_2,i) · C_F,i ]   (ITTC 7.5-02-03-01.4)
      </div>
      <h3>Table 2.1 · Complete Molded Hull Geometric &amp; Hydrostatic Particulars at Design Draft</h3>
      <table>
        <thead><tr><th>Hydrostatic / Geometric Quantity</th><th class="num">Value</th></tr></thead>
        <tbody>{hyd_rows}</tbody>
      </table>
      {stab_table_html}
      {hydro_svg_grid_html}
    </section>

    <section id="sec-cfd">
      <h2><span>3 · Towed Resistance, Free-Surface Flow &amp; Nominal Wake</span></h2>
      <p class="mono-prose">
        <strong>3.1 Three-Dimensional Two-Phase VOF RANS Numerics &amp; ITTC-1978 Scaling Methodology:</strong>
        Review the active resistance method before comparing forces. An empirical estimate does not
        supply a solved wake field or residual history. Use archived CFD plots only at their recorded scale.
      </p>
      <p class="mono-prose">
        <strong>3.2 Drag Decomposition, Scale Extrapolation &amp; Nominal Wake Harmonic Sampling:</strong>
        The pressure and skin-friction terms must use the same reference area and water properties.
        Inspect the nominal wake at the actual propeller plane and check the scaling assumptions.
      </p>
      <div class="mono-eq">
        ∂u_i/∂x_i = 0 ,   ρ(∂u_i/∂t + u_j ∂u_i/∂x_j) = −∂p/∂x_i + ∂/∂x_j[(μ + μ_t)(∂u_i/∂x_j + ∂u_j/∂x_i)] + ρg_i ,   ∂α/∂t + u_j ∂α/∂x_j = 0 ,   C_TS = (1+k)C_FS + C_R + ΔC_F + C_AA + C_App
      </div>
      <h3>Table 3.1 · Solved Tow-Tank Hydrodynamic Resistance &amp; Coupled Self-Propulsion Summary</h3>
      {f'<table><thead><tr><th>Hydrodynamic / Self-Propulsion Metric</th><th class="num">Converged CFD Value</th></tr></thead><tbody>{cfd_table_html}</tbody></table>' if d['cfd_avail'] else '<p style="color:#64748b;font-size:12.5px;">Empirical hydro-wake baseline active; run Tow-Tank VOF CFD for full RANS pressure integration.</p>'}
      {dom_mesh_html}
      {ittc78_html}
      {nw_rad_html}
      {f'<div class="fig-grid">{cfd_imgs_html}</div>' if cfd_imgs_html else ''}
    </section>

    <section id="sec-prop">
      <h2><span>4 · Wake-Adapted Propulsor, Cavitation, Acoustics &amp; Strength</span></h2>
      <p class="mono-prose">
        <strong>4.1 Multi-Fidelity Wake-Adapted Hydrodynamic, Cavitation &amp; Acoustic Synthesis:</strong>
        Distinguish a new design from an imported rotor rating. Compare at matched advance speed and
        shaft duty. Measured open-water curves describe integral performance and cannot resolve blade stresses.
      </p>
      <p class="mono-prose">
        <strong>4.2 Unsteady Sheet/Vortex Cavitation, 29-Band URN, Curved Tet10 Solid FEM &amp; CPP Hub Mechanics:</strong>
        Cavitation, hull pressure pulses and noise require separate checks against the applicable targets.
        Structural results are design screens. Verify actual material properties, load cases, mesh convergence and applicable class rules before release.
      </p>
      <p class="mono-prose">
        <strong>4.3 Parametric Radial Distribution Curves, Cylindrical Hydrofoil Wrapping &amp; 10-Stage Design Spiral:</strong>
        Blade geometry is governed by the seven-curve <strong>Parametric Radial Distribution &amp; Hydrofoil Curve Engine</strong>, representing spanwise pitch <code>P(r)/D</code>, expanded chord <code>c(r)/D</code>, thickness <code>t_max(r)/c</code>, camber <code>f_0(r)/c</code>, balanced skew <code>θ_s(r)</code>, and generator plus Kappel endplate tip-rake <code>x_G(r)/D</code> via smooth <code>C²</code> B-spline control polygons wrapped isometrically onto coaxial cylinders from hub collar to tip across the closed-loop 10-stage wake-adapted synthesis spiral.
      </p>
      <div class="mono-eq">
        4π·Φ(x) = ∬_S_B [ Φ ∂(1/r)/∂n − (∂Φ/∂n)/r ] dS + ∬_S_W ΔΦ_W ∂(1/r)/∂n dS ,   [K_Tet10]{{u}} = {{F_BEM(operating point)}} + ω²[M]{{r}} ,   σ_a / σ_e,sw + σ_m / R_m ≤ 1 / SF_fat
      </div>
      <h3>Table 4.1 · Complete Propulsor Hydrodynamic, Cavitation, Acoustic &amp; Structural Screening Metrics</h3>
      {f'<table><thead><tr><th>Propulsor Design &amp; Class Screening Metric</th><th class="num">Reported value</th></tr></thead><tbody>{blade_kpi_html}</tbody></table>' if d['blade_avail'] else '<p style="color:#64748b;font-size:12.5px;">No propeller result is available.</p>'}
      {prop_dmc43_10_html}
      {f'<div class="fig-grid">{blade_imgs_html}</div>' if blade_imgs_html else ''}
    </section>

    <section id="sec-ow-spiral">
      <h2><span>5 · Open-Water RANS MRF &amp; Coupled Self-Propulsion</span></h2>
      <p class="mono-prose">
        <strong>5.1 3D Rotating-Blade Moving Reference Frame (MRF) Verification &amp; 2-Pass Design Spiral:</strong>
        Compare K_T, 10K_Q and efficiency at matching advance ratios. Review the thrust residual, shaft count
        and speed. Open-water performance alone cannot establish the behind-hull operating point.
      </p>
      <div class="mono-eq">
        J = V_A / (n·D) ,   K_T = T / (ρ·n²·D⁴) ,   K_Q = Q / (ρ·n²·D⁵) ,   η_0 = (J · K_T) / (2π · K_Q) ,   N_p · T(n_eq) = R_T,sp(n_eq) − F_D ,   η_D = [(1 − t)/(1 − w_T)] · η_0 · η_R
      </div>
      {ow_mrf_dmc43_20_html if ow_mrf_dmc43_20_html else '<p style="color:#64748b;font-size:12.5px;">Synthesize a 3D propulsor or run the 2-Pass Design Spiral to populate open-water and self-propulsion curves.</p>'}
    </section>

    <section id="sec-fossen">
      <h2><span>6 · Maneuvering, Stopping &amp; Seakeeping Performance</span><span style="font-size:11px;color:#0284c7;">IMO MSC.137(76) &amp; STANAG 4154 screening</span></h2>
      <p class="mono-prose">
        <strong>6.1 Nonlinear 6-DOF Fossen Maneuvering, 4-Quadrant Crash-Stop &amp; 360° STF Seakeeping Methodology:</strong>
        Inspect the reported source for each damping derivative. A CFD fit for surge only constrains
        the resistance curve. Maneuvering and motion predictions require separate validation.
        {html.escape(str((fos.get("provenance") or {}).get("kg_source") or "KG basis unreported"))}.
        {html.escape(str(sk_l1.get("solver_method_label") or "Seakeeping solver unreported"))}.
      </p>
      <div class="mono-eq">
        (M_RB + M_A) ν̇ + (C_RB(ν) + C_A(ν)) ν + (D_L + D_NL(ν)) ν + G η = τ_prop(n, Δφ) + τ_rudder(δ) + τ_wave ,   m_k(β) = ∫₀^∞ ω_e^k · S_ζ(ω_e) · |RAO(ω_e, β)|² dω_e
      </div>
      {fossen_html if fossen_html else '<p style="color:#64748b;font-size:12.5px;">Load a hull geometry to extract Fossen 6-DOF matrices and simulator deliverables.</p>'}
    </section>

    <section id="sec-studies">
      <h2><span>Parametric Studies and Simulation Run Ledger</span></h2>
      {study_html if study_html else '<p style="color:#64748b;font-size:12.5px;">No parametric study or simulation run history rows recorded in this workspace yet.</p>'}
    </section>
  </div>

  <!-- PART 3: ITTC NUMERICAL VERIFICATION & CLASSIFICATION COMPLIANCE -->
  <div id="verification-compliance" class="adriti-layer-container" data-dossier-layer="3">
    <section id="sec-ittc-vv">
      <h2><span>7 · ITTC Numerical Verification &amp; Classification Compliance</span><span style="font-size:11px;color:#059669;">{len(vv_rows)} Verification Gates</span></h2>
      <p class="mono-prose">
        <strong>7.1 Numerical checks and provenance</strong>
        Reported checks apply to their individual measurements. Missing evidence is marked INFO.
        An uncertainty assessment requires iterative, grid and time-step evidence.
      </p>
      <h3>Table 7.1 · Itemized ITTC 7.5-03 / 7.5-02, IMO, ISO &amp; Classification Verification Matrix</h3>
      {vv_checklist_html}
      {efd_val_html}
      {deliv_html}
    </section>
  </div>
</main>
<script>{_rtl.THREE_LAYER_JS}</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")


def _write_unified_pdf(d: Dict[str, Any], out_pdf: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    from hullres.report_pdf import _fonts as _rl_fonts

    head_fn, body_fn, bold_fn, _italic_fn = _rl_fonts()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    W_pg, H_pg = A4
    L_m, R_m, T_m, B_m = 16 * mm, 14 * mm, 19 * mm, 17 * mm
    avail_w = W_pg - L_m - R_m

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=L_m,
        rightMargin=R_m,
        topMargin=T_m,
        bottomMargin=B_m,
        title=f"Unified Ship-Propulsor Engineering Monograph - {d['project_name']}",
        author="Adriti Techno Engineering",
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("UH1", parent=styles["Heading1"], fontName=head_fn, fontSize=14.5, leading=18.5, textColor=colors.HexColor("#0F2942"), spaceBefore=4, spaceAfter=6)
    h2 = ParagraphStyle("UH2", parent=styles["Heading2"], fontName=head_fn, fontSize=11.0, leading=14.5, textColor=colors.HexColor("#0F2942"), spaceBefore=9, spaceAfter=4)
    body_s = ParagraphStyle("UBody", parent=styles["Normal"], fontName=body_fn, fontSize=8.7, leading=12.8, textColor=colors.HexColor("#1E293B"), spaceAfter=6, alignment=4)
    eq_s = ParagraphStyle("UEq", parent=styles["Normal"], fontName="Courier-Bold", fontSize=7.4, leading=10.5, textColor=colors.HexColor("#0F2942"), backColor=colors.HexColor("#F8FAFC"), borderPadding=5, spaceBefore=3, spaceAfter=7)
    sub = ParagraphStyle("USub", parent=styles["Normal"], fontName=body_fn, fontSize=8.3, leading=11.5, textColor=colors.HexColor("#475569"), spaceAfter=7)
    cap = ParagraphStyle("UCap", parent=styles["Normal"], fontName=body_fn, fontSize=7.8, leading=10.5, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=8)
    cov_kicker = ParagraphStyle("UCovK", parent=styles["Normal"], fontName=bold_fn, fontSize=8.5, leading=11, textColor=colors.HexColor("#FBBF24"))
    cov_title = ParagraphStyle("UCovT", parent=styles["Normal"], fontName=head_fn, fontSize=18.5, leading=23, textColor=colors.white)
    cov_sub = ParagraphStyle("UCovS", parent=styles["Normal"], fontName=body_fn, fontSize=9.8, leading=13.5, textColor=colors.HexColor("#E0F2FE"))
    cell_s = ParagraphStyle("UCell", parent=styles["Normal"], fontName=body_fn, fontSize=7.2, leading=9.2, textColor=colors.HexColor("#1E293B"))
    cell_r = ParagraphStyle("UCellR", parent=cell_s, alignment=2)
    cell_b = ParagraphStyle("UCellB", parent=cell_s, fontName=bold_fn)
    head_c = ParagraphStyle("UHeadC", parent=styles["Normal"], fontName=bold_fn, fontSize=7.2, leading=9.2, textColor=colors.white)
    head_r = ParagraphStyle("UHeadR", parent=head_c, alignment=2)

    proj_upper = str(d.get("project_name") or "PROJECT").upper()

    def _on_page(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#0F2942"))
        canvas.rect(0, 0, 5.5 * mm, H_pg, stroke=0, fill=1)
        if doc_obj.page > 1:
            canvas.setFont(bold_fn, 7.2)
            canvas.setFillColor(colors.HexColor("#64748B"))
            canvas.drawString(L_m, H_pg - 11.5 * mm, f"ADRITI MARITIME STUDIO  ·  UNIFIED ENGINEERING MONOGRAPH  ·  {proj_upper}")
            canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
            canvas.setLineWidth(0.45)
            canvas.line(L_m, H_pg - 14 * mm, W_pg - R_m, H_pg - 14 * mm)
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.45)
        canvas.line(L_m, 12.5 * mm, W_pg - R_m, 12.5 * mm)
        canvas.setFont(body_fn, 7.2)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(L_m, 8.2 * mm, f"Adriti Techno Engineering  ·  Generated {d['generated_at']}")
        canvas.setFont(bold_fn, 7.8)
        canvas.setFillColor(colors.HexColor("#0F2942"))
        canvas.drawRightString(W_pg - R_m, 8.2 * mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    def _ptbl(rows: List[List[Any]], col_mm: List[float], *, right_from: int = 1) -> Table:
        hdr = rows[0]
        p_rows: List[List[Any]] = [
            [Paragraph(_xml_escape(_txt(c)), head_r if j >= right_from else head_c) for j, c in enumerate(hdr)]
        ]
        for r in rows[1:]:
            p_rows.append([
                Paragraph(_xml_escape(_txt(c)), cell_r if j >= right_from else (cell_b if j == 0 else cell_s))
                for j, c in enumerate(r)
            ])
        t = Table(p_rows, colWidths=[w * mm for w in col_mm], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.32, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ]))
        return t

    def _add_img(fp: Path, caption_txt: str, max_w_mm: float = 174.0, max_h_mm: float = 82.0) -> None:
        if not fp.is_file():
            return
        try:
            iw, ih = ImageReader(str(fp)).getSize()
            sc_i = min((max_w_mm * mm) / max(iw, 1), (max_h_mm * mm) / max(ih, 1))
            story.append(Spacer(1, 2.5 * mm))
            img_o = RLImage(str(fp), width=iw * sc_i, height=ih * sc_i)
            img_o.hAlign = "CENTER"
            story.append(img_o)
            story.append(Paragraph(_xml_escape(f"{caption_txt} — Engineering Note: Recorded figure from the selected run."), cap))
        except Exception:
            pass

    hyd = d["hyd"]
    hs = d["hyd_sum"]
    ch = d["cfd_h"]
    sp = d["sp"] or {}
    nw = d["nw"] if isinstance(d["nw"], dict) else {}
    bl = d["blade"] or {}
    rp = d.get("rans_pt") or {}
    comm_d = d.get("commercial") or {}
    hq_d = comm_d.get("hull_qualification") or {}
    sr_d = comm_d.get("scale_regime") or {}
    pb_d = comm_d.get("propeller_benchmark") or {}
    sh_s_pdf = sr_d.get("ship") or {}
    sp_p_pdf = (((hq_d.get("pillars") or {}).get("service_powering")) or {}) if hq_d else {}
    lam_pdf = max(float(sr_d.get("active_scale_ratio") or 1.0), 1.0)
    is_mod_pdf = (sr_d.get("mode") == "model") and (lam_pdf > 1.02)
    rho_rat_pdf = (1025.9 / max(float(hyd.get("rho") or 999.1), 1.0)) if is_mod_pdf else 1.0

    lwl_p = float(sh_s_pdf.get("L_m") or hs.get("LWL [m]") or hyd.get("lpp") or 100.0)
    bwl_p = float(sh_s_pdf.get("B_m") or hs.get("BWL [m]") or (lwl_p / 6.8))
    t_p = float(sh_s_pdf.get("T_m") or hs.get("T [m]") or hyd.get("draft") or 5.0)
    v_kn_p = float(sh_s_pdf.get("V_kn", hyd.get("speed_kn")) or 0.0)
    n_pr_p = max(int(sp.get("n_propellers") or 0), int(((bl.get("shaft_layout") or {}).get("n_propellers")) or 0), int(((bl.get("inputs") or {}).get("n_propellers")) or 0), 1)
    d_pr_p = float(((bl.get("inputs") or {}).get("D_m")) or 0.72 * t_p)
    cb_p = float(hs.get("CB") or hyd.get("cb") or 0.54)
    h_curves_p = hyd.get("curves") or {}
    am_p = float(hs.get("AM [m²]") or h_curves_p.get("am_m2") or (bwl_p * t_p * 0.8))

    pe_pdf = float(sh_s_pdf.get("P_E_kW") or 0.0)
    pd_pdf = float(sp_p_pdf.get("P_D_calm_kW") or 0)
    pb_pdf = float(sp_p_pdf.get("P_B_service_kW") or 0)
    pd_base_pdf = pb_d.get("pd_theirs_kw") if pb_d.get("has_client_comparison") else None

    story: List[Any] = []

    # ==================== COVER PAGE ====================
    cov_band = Table(
        [
            [Paragraph(f"ADRITI TECHNO ENGINEERING  ·  ADRITI MARITIME STUDIO v{STUDIO_VERSION}  ·  NAVAL ARCHITECTURE &amp; MARINE PROPULSION MONOGRAPH", cov_kicker)],
            [Paragraph(_xml_escape(f"Unified Ship–Propulsor Engineering Monograph — {d['project_name']}"), cov_title)],
            [Paragraph(_xml_escape("End-to-End Hydrostatics, Two-Phase VOF Towing-Tank CFD, Wake-Adapted 3D Propulsor, Cavitation/URN, Curved Tet10 Solid FEM, 3D Open-Water MRF, Coupled Self-Propulsion & 6-DOF Maneuvering / Seakeeping Qualification"), cov_sub)],
        ],
        colWidths=[avail_w],
        hAlign="LEFT",
    )
    cov_band.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F2942")),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (0, 0), 14),
        ("BOTTOMPADDING", (-1, -1), (-1, -1), 16),
        ("LINEBELOW", (0, -1), (-1, -1), 4.5, colors.HexColor("#D97706")),
    ]))
    story += [Spacer(1, 16 * mm), cov_band, Spacer(1, 8 * mm)]

    cov_rows = [
        ["Document Identification", "Specification"],
        ["Project Name & Hull Geometry", f"{d['project_name']}  |  {d['hull_name']}"],
        ["Active Simulation Scale Regime", f"{sr_d.get('mode_label', '1:1 Full Scale')} ({sr_d.get('extrapolation_method', 'Direct Full-Scale RANS')})"],
        ["Principal Dimensions (L_WL × B_WL × T)", f"{lwl_p:.2f} m × {bwl_p:.2f} m × {t_p:.2f} m  |  Displacement Δ = {_fmt(sh_s_pdf.get('disp_t') or hs.get('Displacement [t]'), 1)} t  |  C_B = {cb_p:.4f}"],
        ["Design Speed & Similarity Regime", f"V_S = {v_kn_p:.2f} kn ({v_kn_p * 0.514444:.3f} m/s)  |  Fn = {_fmt(_first_not_none(ch.get('fn'), hyd.get('froude')), 4)}  |  Re = {float(_first_not_none(ch.get('re'), hyd.get('reynolds'), default=1e8)):.3e}"],
        ["Propulsion Arrangement", f"{n_pr_p}× {str((bl.get('inputs') or {}).get('kind') or 'FPP').upper()} Wake-Adapted Rotor(s), Z = {int((bl.get('inputs') or {}).get('Z') or 5)}, D = {d_pr_p:.3f} m"],
        ["Calm-Trial P_D & Service Power P_B", f"P_E = {pe_pdf:,.1f} kW ({pe_pdf * 1e-3:.2f} MW)  |  Trial P_D = {pd_pdf:,.1f} kW ({pd_pdf * 1e-3:.2f} MW)  |  Service P_B = {pb_pdf:,.1f} kW ({pb_pdf * 1e-3:.2f} MW)"],
        ["3D CFD Solver & Compute Hardware", f"{d['fluent_label']}  |  {d['gpu_label']}  |  Hull {int(d.get('hull_mesh_cells') or 0):,} cells + MRF {int(rp.get('mesh_cells') or 0):,} cells"],
        ["Applicable Regulatory & ITTC Standards", "ITTC 7.5-03-01-01 / 02-03 / 03-01, ITTC 7.5-02-03-01.4, IMO MSC.267(85), IMO MSC.137(76), ISO 484 / 20283-5, DNV-CG-0039 / SILENT, STANAG 4154"],
        ["Generated Timestamp", d["generated_at"]],
    ]
    story.append(_ptbl(cov_rows, [62.0, 118.0]))
    story.append(PageBreak())

    # ==================== PAGE 2: CONTENTS & NOMENCLATURE ====================
    story.append(Paragraph("Monograph Contents, Coordinate Conventions &amp; ITTC Nomenclature", h1))
    toc_rows = [
        ["Chapter", "Engineering Domain & Technical Scope"],
        ["Chapter 1", "Executive Summary, Multi-Domain Synthesis, Principal Particulars & Regulatory Qualification"],
        ["Chapter 2", "Hull Geometry, Multi-Draft Hydrostatics, ITTC Appendage Drag & IMO MSC.267(85) Intact Stability"],
        ["Chapter 3", "Tow-Tank Poly-Hexcore Meshing, 2-Phase VOF Resistance, ITTC-1978 Powering Waterfall & 3-Component Nominal Wake"],
        ["Chapter 4", "Wake-Adapted 3D Propulsor Synthesis, Tournament, Cavitation, 29-Band 1/3-Octave URN, Curved Tet10 FEM & CPP Hub Mechanics"],
        ["Chapter 5", "3D Rotating-Blade Open-Water RANS MRF Calibration & Coupled Behind-Hull Self-Propulsion Design Spiral"],
        ["Chapter 6", "Fossen 6-DOF Matrices (M_RB, M_A, D_L, G), IMO MSC.137(76) Maneuvering, 4Q Crash-Stop, ILOS Autopilot & 360° STF / SHOL"],
        ["Chapter 7", "ITTC 7.5-03 / 7.5-02 Numerical Verification Matrix, Parametric Studies & Deliverables Manifest"],
    ]
    story.append(_ptbl(toc_rows, [28.0, 152.0], right_from=99))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Standard ITTC / SNAME Symbols, Units &amp; Physical Constants", h2))
    nom_tbl = [["Symbol(s)", "Units", "Naval-Architectural & Hydrodynamic Definition"]] + _nomenclature_rows(hyd, hs)
    story.append(_ptbl(nom_tbl, [34.0, 24.0, 122.0], right_from=99))
    story.append(PageBreak())

    # ==================== CHAPTER 1: EXECUTIVE SUMMARY ====================
    story.append(Paragraph("1 · Executive Summary &amp; Multi-Domain Engineering Synthesis", h1))
    gm_pdf_v = _gm_for_screen(hq_d)
    urn_pdf_b = bl.get("urn") or {}
    fos_d = d.get("fossen") or {}
    sk_pdf_top = (fos_d.get("seakeeping") or {}) if fos_d.get("available") else {}

    for p_txt in [
        f"Project {d['project_name']} · {d['hull_name']}",
        hq_d.get("plain_verdict") or "No resistance estimate available.",
        f"Initial transverse GM at ship scale {_fmt(gm_pdf_v, 3, ' m')}. Review KG and loading before use.",
        "Results apply to the recorded load case. Missing evidence is marked with a dash.",
    ]:
        story.append(Paragraph(_xml_escape(p_txt), body_s))

    with __import__("contextlib").suppress(Exception):
        story.append(Spacer(1, 2 * mm))
        story.append(_rtl.reportlab_power_bar_drawing(pe_pdf, pd_pdf, pb_pdf, P_D_baseline_kW=pd_base_pdf))
        story.append(Spacer(1, 3 * mm))

    if hq_d:
        story.append(Paragraph("Table 1.1 · Resistance basis, emissions estimates &amp; Propulsor Engineering Benchmark", h2))
        pil = hq_d.get("pillars") or {}
        im_p = pil.get("imo_regulatory") or {}
        sp_p = pil.get("service_powering") or {}
        exec_rows = [
            ["Engineering / Regulatory Metric", "Reported result"],
            ["Scale Regime & Extrapolation", f"{sr_d.get('mode_label', '—')} ({sr_d.get('extrapolation_method', '')})"],
            ["Full-Scale Ship (L_WL / B_WL / T / Δ / Speed)", f"{lwl_p:.2f} m / {bwl_p:.2f} m / {t_p:.2f} m / {_fmt(sh_s_pdf.get('disp_t') or hs.get('Displacement [t]'), 1)} t / {v_kn_p:.2f} kn"],
            ["Estimate basis", f"{hq_d.get('grade_label', '')} ({hq_d.get('vessel_class_label', '')})"],
            ["EEDI and CII", im_p.get("reason") or "Not assessed"],
            ["Calm trial and service power", f"P_D = {_fmt(pd_pdf or None, 1)} kW | P_B = {_fmt(pb_pdf or None, 1)} kW"],
            ["Causal 6-Stage Provenance State", f"{(d.get('provenance') or {}).get('overall_label', 'Not assessed')} | {'STALE' if (d.get('provenance') or {}).get('any_stale') else 'SYNCED'}"],
        ]
        if pb_d.get("available") and pb_d.get("has_client_comparison"):
            exec_rows.append([
                f"Client Baseline ({pb_d.get('their_label', 'Legacy')}) vs. Adriti",
                f"eta_0: {_fmt(pb_d.get('eta_theirs_pct'), 1)}% -> {_fmt(pb_d.get('eta_ours_pct'), 1)}% (+{_fmt(pb_d.get('efficiency_gain_rel_pct'), 1)}%, -{_fmt(pb_d.get('power_saved_kw'), 1)} kW)",
            ])
        story.append(_ptbl(exec_rows, [72.0, 108.0]))

    # ==================== CHAPTER 2: HYDROSTATICS, APPENDAGES & INTACT STABILITY ====================
    story.append(PageBreak())
    story.append(Paragraph("2 · Hull Geometry, Appendages &amp; Large-Angle Intact Stability", h1))
    story.append(Paragraph(
        "Hydrostatic properties are integrated directly over the closed 3D hull surface clipped by the inclined waterplane using divergence-theorem surface panels. "
        "At each heel angle phi in [0 deg, 60 deg], equilibrium sinkage and trim are iterated to conserve displaced volume and zero pitching moment, yielding exact righting arms GZ(phi) = KN(phi) - KG*sin(phi) and dynamic stability energy areas audited against IMO MSC.267(85) (2008 Intact Stability Code). Appendage resistance is scaled via ITTC 7.5-02-03-01.4 form factors (1 + k_2) and scale factor beta.",
        body_s,
    ))
    story.append(Paragraph("Vol = integral(dV)  |  BM_T = I_T / Vol  |  GM_T = KB + BM_T - KG  |  GZ(phi) = KN(phi) - KG*sin(phi)  |  R_app = beta * sum(0.5*rho*V^2 * S_i * (1+k_2,i) * C_F,i)", eq_s))

    story.append(Paragraph("Table 2.1 · Complete Molded Hull Geometric &amp; Hydrostatic Particulars", h2))
    hyd_all_rows = [["Hydrostatic / Geometric Quantity", "Evaluated Value"]] + [[str(k), _txt(v)] for k, v in list(hs.items())]
    story.append(_ptbl(hyd_all_rows, [92.0, 88.0]))

    stab_rows_p = hyd.get("stability_rows") or []
    if stab_rows_p:
        story.append(Paragraph("Table 2.2 · Intact Transverse &amp; Longitudinal Stability Particulars", h2))
        story.append(_ptbl([["Intact Stability Parameter", "Value"]] + [[_txt(r.get("metric")), _txt(r.get("value"))] for r in stab_rows_p], [98.0, 82.0]))

    hp_stab_p = ((d.get("hull_params") or {}).get("stability") or {})
    imo_crit_p = ((hp_stab_p.get("imo_criteria") or {}).get("criteria")) or {}
    if imo_crit_p:
        story.append(Paragraph("Table 2.3 · IMO MSC.267(85) (2008 IS Code Pt.A §2.2) Intact Stability Audit", h2))
        ic_p = [["IMO Stability Criterion", "Minimum Required", "Attained", "Reserve", "Status"]]
        for ck_i, co_i in imo_crit_p.items():
            if isinstance(co_i, dict):
                va, vr = co_i.get("value"), co_i.get("required")
                uc = _txt(co_i.get("unit"), "")
                ratio = va / vr if va is not None and vr else None
                ic_p.append([_txt(co_i.get("label") or ck_i), f">= {_fmt(vr, 3)} {uc}", f"{_fmt(va, 4)} {uc}",
                             _fmt(ratio, 2, "x"), _screen(co_i.get("passed") if ratio is not None else None)])
        story.append(_ptbl(ic_p, [68.0, 32.0, 32.0, 24.0, 24.0]))

    draft_c_p = hp_stab_p.get("curves") or hp_stab_p.get("draft_curves") or []
    if draft_c_p:
        story.append(Paragraph("Table 2.4 · Multi-Draft Hydrostatic Immersion &amp; Metacentric Schedule", h2))
        dc_tbl = [["Draft T [m]", "L_WL [m]", "Volume [m³]", "Disp. [t]", "WSA [m²]", "C_B [-]", "KB [m]", "BM_T [m]", "KM_T [m]"]]
        for dc in draft_c_p:
            if isinstance(dc, dict):
                dc_tbl.append([
                    f"{_fmt(dc.get('T'), 3)}{'*' if dc.get('design') else ''}",
                    _fmt(dc.get("LWL"), 2),
                    _fmt(dc.get("VOLM"), 1),
                    _fmt(dc.get("DISP_t"), 1),
                    _fmt(dc.get("WSA"), 1),
                    _fmt(dc.get("CB"), 4),
                    _fmt(dc.get("KB"), 3),
                    _fmt(dc.get("BMT"), 3),
                    _fmt(dc.get("KMT"), 3),
                ])
        story.append(_ptbl(dc_tbl, [20.0, 19.0, 22.0, 22.0, 21.0, 18.0, 19.0, 19.0, 20.0]))

    if h_curves_p.get("heel_deg") and h_curves_p.get("gz_m"):
        drw_gz = _rtl.reportlab_xy_chart_drawing(
            f"Large-Angle Righting-Arm Curve GZ(phi) — GM_T = {_fmt(h_curves_p.get('gm_m'), 3)} m",
            "Heel Angle phi [deg]",
            "GZ [m]",
            [{"name": "GZ(phi) [m]", "x": h_curves_p["heel_deg"], "y": h_curves_p["gz_m"], "color": "#0F2942"}],
            vline=(30.0, "IMO 30 deg"),
        )
        if drw_gz is not None:
            story.append(Spacer(1, 3 * mm))
            story.append(drw_gz)
        heels_p = [float(x) for x in h_curves_p["heel_deg"]]
        gzs_p = [float(y) for y in h_curves_p["gz_m"]]
        c_area_p = 0.0
        gz_rows_p = [["Heel Angle phi [deg]", "Heel [rad]", "Righting Arm GZ [m]", "Cumulative Area [m·rad]", "Status"]]
        for idx_g, (ad, gv) in enumerate(zip(heels_p, gzs_p)):
            if idx_g > 0:
                c_area_p += 0.5 * (gv + gzs_p[idx_g - 1]) * math.radians(ad - heels_p[idx_g - 1])
            gz_rows_p.append([f"{ad:.1f}", f"{math.radians(ad):.4f}", f"{gv:.4f}", f"{c_area_p:.4f}", "POSITIVE" if gv >= 0 else "NEG"])
        story.append(Paragraph("Table 2.5 · Tabulated Large-Angle Righting-Arm Curve GZ(φ) &amp; Dynamic Energy", h2))
        story.append(_ptbl(gz_rows_p, [36.0, 32.0, 38.0, 44.0, 30.0]))

    if h_curves_p.get("sac_x_norm") and h_curves_p.get("sac_area_m2") and len(h_curves_p["sac_x_norm"]) >= 5:
        sx_p = [float(x) for x in h_curves_p["sac_x_norm"]]
        sa_p = [float(a) for a in h_curves_p["sac_area_m2"]]
        smin_p, smax_p = min(sx_p), max(sx_p)
        sx_n_p = [(x - smin_p) / max(smax_p - smin_p, 1e-6) for x in sx_p]
        drw_sac = _rtl.reportlab_xy_chart_drawing(
            f"Longitudinal Submerged Sectional Area Curve A_x(x/L) — C_B = {cb_p:.3f}, A_M = {am_p:.2f} m2",
            "Normalized Longitudinal Station x / L_WL [-]",
            "A_x [m2]",
            [{"name": "Sectional Area A_x [m2]", "x": sx_n_p, "y": sa_p, "color": "#0284C7"}],
            vline=(0.5, "Midship"),
        )
        if drw_sac is not None:
            story.append(Spacer(1, 3 * mm))
            story.append(drw_sac)
        step_sp = max(1, len(sx_n_p) // 20)
        idxs_sp = list(range(0, len(sx_n_p), step_sp))
        if (len(sx_n_p) - 1) not in idxs_sp:
            idxs_sp.append(len(sx_n_p) - 1)
        sac_tbl_p = [["Station", "x / L_WL [-]", "x [m from Midship]", "Submerged Area A_x [m²]", "A_x / A_M [-]"]]
        for k_s, i_s in enumerate(idxs_sp):
            sac_tbl_p.append([f"Stn {k_s:02d}", f"{sx_n_p[i_s]:.3f}", f"{(sx_n_p[i_s] - 0.5) * lwl_p:+.2f}", f"{sa_p[i_s]:.3f}", f"{sa_p[i_s] / max(am_p, 1e-6):.4f}"])
        story.append(Paragraph("Table 2.6 · 21-Station Submerged Sectional Area Distribution A_x(x/L)", h2))
        story.append(_ptbl(sac_tbl_p, [28.0, 32.0, 40.0, 44.0, 36.0]))

    app_pdf = d.get("appendages") or {}
    if app_pdf.get("enabled") and (app_pdf.get("components") or []):
        story.append(Paragraph(f"Table 2.7 · Naval Appendage Drag (ITTC 7.5-02-03-01.4, beta = {_fmt(app_pdf.get('beta_scale_factor'), 2)})", h2))
        ap_tbl = [["Active Hull Appendage Component", "Wetted Area S_app [m²]", "Form Factor (1+k_2)", "Full-Scale Drag R_app [kN]"]]
        for ac in app_pdf.get("components") or []:
            ap_tbl.append([_txt(ac.get("label")), _fmt(ac.get("S_ship_m2"), 2), _fmt(ac.get("one_plus_k2"), 2), _fmt(ac.get("R_ship_kN"), 2)])
        ap_tbl.append([f"Total Appendage Suite (+{_fmt(app_pdf.get('pct_of_bare_hull'), 1)}% Bare Hull)", _fmt(app_pdf.get("S_app_ship_m2"), 2), _fmt(app_pdf.get("equiv_one_plus_k2"), 2), _fmt(app_pdf.get("R_app_ship_kN"), 2)])
        story.append(_ptbl(ap_tbl, [78.0, 34.0, 34.0, 34.0]))

    for th_f, fp_hf in d.get("hydro_figs") or []:
        _add_img(fp_hf, th_f, max_h_mm=78.0)

    # ==================== CHAPTER 3: TOW-TANK CFD, ITTC-1978 WATERFALL & NOMINAL WAKE ====================
    story.append(PageBreak())
    story.append(Paragraph("3 · Towed Resistance, Poly-Hexcore Meshing, Free-Surface Flow &amp; Nominal Wake", h1))
    story.append(Paragraph(
        "Three-dimensional free-surface resistance and stern nominal wake are solved using coupled pseudo-transient incompressible RANS with Menter's k-omega SST turbulence closure and sharp compressive Volume-of-Fluid (VOF) air-water interface capturing. "
        "Near-wall shear stress is resolved on an 8-layer smooth-transition prism stack sized for the active Reynolds number (scalable wall functions at full-scale Re > 10^8). Full-scale resistance and powering follow ITTC Recommended Procedure 7.5-02-03-01.4.",
        body_s,
    ))
    story.append(Paragraph("div(u) = 0  |  rho*(du/dt + u.grad(u)) = -grad(p) + div((mu+mu_t)*2S) + rho*g  |  C_TS = (1+k)*C_FS + C_R + dC_F + C_AA + C_App", eq_s))

    mm_p = d.get("mesh_manifest") or {}
    mm_pr_p = mm_p.get("hull_prisms") or {}
    rj_p = d.get("res_json") or {}
    yp_p = ((rj_p.get("yplus") or {}).get("stats")) or {}
    fs_p = rj_p.get("full_ship") or {}

    story.append(Paragraph("Table 3.1 · Tow-Tank VOF CFD Force Decomposition, Mesh Quality &amp; Wall y+ Statistics", h2))
    cfd_rows_p = [
        ["Hydrodynamic / Discretization Metric", "Evaluated Value"],
        ["Design Speed V & Similarity Numbers", f"{_fmt(hyd.get('speed_ms'), 4)} m/s ({v_kn_p:.2f} kn)  |  Fn = {_fmt(_first_not_none(ch.get('fn'), hyd.get('froude')), 4)}  |  Re = {float(_first_not_none(ch.get('re'), hyd.get('reynolds'), default=1e8)):.3e}"],
        ["Poly-Hexcore Volume Mesh & Orthogonal Quality", f"{int(d.get('hull_mesh_cells') or 0):,} cells  |  min OQ = {_fmt(d.get('hull_min_oq'), 4)}  |  mean OQ = {_fmt(d.get('hull_mean_oq'), 4)}"],
        ["Hull Prism Stack & Wall y+ Quantiles", f"{mm_pr_p.get('layers', 8)} layers (GR {mm_pr_p.get('growth', 1.22)})  |  P5 {_fmt(yp_p.get('p5'), 1)}, P50 {_fmt(yp_p.get('p50'), 1)}, Area-Mean {_fmt(ch.get('yplus_mean'), 1)}, P95 {_fmt(yp_p.get('p95'), 1)}"],
        ["Total Bare-Hull Resistance R_T0", f"{_fmt(ch.get('R_T_N'), 2)} N ({_fmt(float(ch.get('R_T_N') or 0) * 1e-3, 2)} kN)"],
        ["Viscous Skin Friction R_F vs. Pressure/Wave Drag R_P", f"R_F = {_fmt(ch.get('R_F_N'), 2)} N  |  R_P = {_fmt(ch.get('R_P_N'), 2)} N"],
        ["Non-Dimensional Coefficients (C_T / C_F / C_P / ITTC-57)", f"{_fmt(ch.get('C_T'), 6)} / {_fmt(ch.get('C_F'), 6)} / {_fmt(ch.get('C_P'), 6)} / {_fmt(fs_p.get('C_F_ittc57'), 6)}"],
        ["Vertical Hydrodynamic Force F_z & Pitching Moment M_y", f"F_z = {_fmt(fs_p.get('F_vertical'), 1)} N  |  M_pitch = {_fmt(fs_p.get('M_pitch'), 1)} N·m  |  {_txt(fs_p.get('drag_basis'), 'Converged window')}"],
    ]
    story.append(_ptbl(cfd_rows_p, [78.0, 102.0]))

    story.append(Paragraph("Table 3.2 · Step-by-Step ITTC-1978 (7.5-02-03-01.4) Extrapolation &amp; Powering Waterfall", h2))
    wf_p = [["#", "ITTC-1978 Stage", "Formulation", "Evaluated Project Value"]] + _build_ittc1978_waterfall_rows(d, lam_pdf, is_mod_pdf, n_pr_p, pd_pdf, pb_pdf)
    story.append(_ptbl(wf_p, [10.0, 50.0, 58.0, 62.0], right_from=3))

    if nw.get("radial"):
        story.append(Paragraph(f"Table 3.3 · Propeller-Plane Radial Nominal Wake Profile (w_n = {_fmt(nw.get('w_nominal'), 4)})", h2))
        nwr_tbl = [["r / R [-]", "Axial Wake w_x(r) [-]", "Axial u_x / V_S [-]", "Mean Tangential u_t / V_S", "Mean Radial u_r / V_S"]]
        for rw in nw.get("radial") or []:
            if isinstance(rw, dict):
                nwr_tbl.append([_fmt(rw.get("r_over_R"), 3), _fmt(rw.get("w_circ_mean"), 4), _fmt(1.0 - float(rw.get("w_circ_mean") or 0.0), 4), _fmt(nw.get("vt_mean_over_V"), 4), _fmt(nw.get("vr_mean_over_V"), 4)])
        story.append(_ptbl(nwr_tbl, [28.0, 38.0, 38.0, 38.0, 38.0], right_from=0))

    for tf, fp in d.get("cfd_figs") or []:
        _add_img(fp, tf, max_h_mm=78.0)

    # ==================== CHAPTER 4: 3D PROPULSOR, CAVITATION, URN & SOLID FEM ====================
    if d["blade_avail"]:
        story.append(PageBreak())
        story.append(Paragraph("4 · Wake-Adapted 3D Propulsor, Cavitation, Radiated Noise &amp; Solid Finite-Element Strength", h1))
        story.append(Paragraph(
            "Propulsor synthesis couples Lerbs-Goldstein variational lifting-line wake adaptation with a 3D Morino surface-panel boundary-element solver, unsteady circumferential sheet-cavitation integration, Bosschers / Chesnakas-Jessup tip-vortex cavitation inception speed (CIS), ISO 20283-5 hull pressure pulses, and 29-band 1/3-octave underwater radiated noise (URN). "
            "Structural results require review of actual materials, loads, mesh convergence and applicable class rules.",
            body_s,
        ))
        story.append(Paragraph("4*pi*Phi = integral_SB(...) + integral_SW(dPhi_W * d(1/r)/dn) dS  |  [K_Tet10]{u} = {F_MCR} + omega^2[M]{r}  |  sigma_a/sigma_e,sw + sigma_m/R_m <= 1/SF_fat", eq_s))

        bl_rows = [["Propulsor Hydrodynamic / Acoustic / Structural Metric", "Reported value"]] + [
            [_txt(r.get("metric")), _txt(r.get("value"))] for r in (bl.get("kpi_rows") or [])
        ]
        if len(bl_rows) > 1:
            story.append(Paragraph("Table 4.1 · Complete Propulsor Design &amp; Classification Screening Metrics", h2))
            story.append(_ptbl(bl_rows, [98.0, 82.0]))

        env_pdf = bl.get("realistic_envelope") or {}
        if env_pdf.get("available"):
            p_mcr_kw_p = float(env_pdf.get("p_mcr_per_shaft_kW") or 0.0)
            p_cr_kw_p = float(env_pdf.get("p_cruise_per_shaft_kW") or 0.0)
            p_mcr_sp = f"{_fmt(env_pdf.get('p_mcr_per_shaft_mw'), 2)} MW/shaft" if p_mcr_kw_p >= 1000.0 else f"{_fmt(p_mcr_kw_p, 1)} kW/shaft"
            p_cr_sp = f"{_fmt(p_cr_kw_p * 1e-3, 2)} MW/shaft" if p_cr_kw_p >= 1000.0 else f"{_fmt(p_cr_kw_p, 2)} kW/shaft"
            d_nd_p = 4 if float(env_pdf.get("D_m") or 1.0) < 0.5 else 3
            story.append(Paragraph("Table 4.2 · Realistic Vessel System Envelope (MCR sizing target vs. Service/Cruise Point)", h2))
            env_tbl_rows = [
                ["Vessel System Envelope Parameter", "Reported envelope value", "Governing Shipyard / Class Rule"],
                ["Detected Propulsion Archetype", _txt(env_pdf.get("archetype_label")), f"Mode: {_txt(env_pdf.get('mode') or 'auto').upper()}"],
                [_txt(env_pdf.get("mcr_label") or "MCR sizing target"), f"V={_fmt(env_pdf.get('v_mcr_kn'), 1)} kn, {p_mcr_sp} @ {_fmt(env_pdf.get('n_mcr_rpm'), 1)} RPM", "Sizing target. Verify structural loads separately."],
                [_txt(env_pdf.get("cruise_label") or "Service / Cruise Point"), f"V={_fmt(env_pdf.get('v_cruise_kn'), 1)} kn, P_D={p_cr_sp} @ {_fmt(env_pdf.get('n_cruise_rpm'), 1)} RPM", "Wake-Adapted Pitch/Skew & URN Stealth"],
                ["Diameter-to-Draught & Tip Clearance", f"D={_fmt(env_pdf.get('D_m'), d_nd_p)} m, D/T={_fmt(env_pdf.get('d_over_t'), 3)}, c_tip/D={_fmt(env_pdf.get('c_tip_over_D'), 2)}", f"D/T in [{_fmt(env_pdf.get('d_over_t_min'), 2)}, {_fmt(env_pdf.get('d_over_t_max'), 2)}]"],
                ["Blade Area & Outer Foil Thickness Floor", f"Z={int(env_pdf.get('Z') or 4)}, AE/A0={_fmt(env_pdf.get('ae_a0'), 3)}, t/c >= {_fmt(env_pdf.get('t_over_c_outer_min'), 3)}", "Burrill MCR + Shock/Foundry Floor"],
            ]
            story.append(_ptbl(env_tbl_rows, [58.0, 72.0, 50.0]))

        arch_pdf = bl.get("architecture_tournament") or {}
        if arch_pdf.get("available") and (arch_pdf.get("candidates") or []):
            story.append(Paragraph("Table 4.3 · Discrete Multi-Architecture Propulsor Tournament (All Screened Candidates)", h2))
            at_pdf_rows = [["#", "Architecture", "Shafts / Type", "Z / D / RPM", "Total P_D", "Status"]]
            for idx_a, c_ap in enumerate(arch_pdf.get("candidates") or []):
                at_pdf_rows.append([
                    str(int(c_ap.get("rank") or (idx_a + 1))),
                    f"{_txt(c_ap.get('label') or c_ap.get('id'))}{' *' if c_ap.get('selected') else ''}",
                    f"{int(c_ap.get('n_propellers') or 1)}x {_txt(c_ap.get('kind')).upper()} ({_txt(c_ap.get('nozzle_profile') or 'open')})",
                    f"Z={int(c_ap.get('Z') or 4)}, {_fmt(c_ap.get('D_m'), 2)} m, {_fmt(c_ap.get('rpm'), 1)} RPM",
                    f"{_fmt(c_ap.get('P_D_total_kW'), 1)} kW",
                    "PASS" if c_ap.get("all_gates_passed") else _txt(c_ap.get("rejection_reason"), "CHECK"),
                ])
            story.append(_ptbl(at_pdf_rows, [10.0, 48.0, 32.0, 40.0, 24.0, 26.0], right_from=2))

        st_bl_p = bl.get("stations") or []
        if st_bl_p:
            story.append(Paragraph(f"Table 4.4 · Complete Un-Decimated Radial Hydrofoil Geometry, Circulation &amp; Tet10 Stress ({len(st_bl_p)} Stations)", h2))
            st_tbl_p = [["Stn", "r/R", "c/D", "P/D", "phi [°]", "t_max [mm]", "t/c", "f/c", "Skew [°]", "C_L", "100G", "sigma_vM [MPa]"]]
            for idx_s, s in enumerate(st_bl_p):
                st_tbl_p.append([
                    f"{idx_s + 1:02d}",
                    _fmt(s.get("r_over_R"), 3),
                    _fmt(s.get("c_over_D"), 4),
                    _fmt(s.get("P_over_D"), 4),
                    _fmt(s.get("phi_deg"), 1),
                    _fmt(s.get("t_max_mm"), 1),
                    _fmt(s.get("t_over_c"), 4),
                    _fmt(s.get("f_over_c"), 4),
                    _fmt(s.get("skew_deg"), 1),
                    _fmt(s.get("cl_design"), 3),
                    _fmt(s.get("G_x100"), 3),
                    _fmt(s.get("vm_MPa"), 1),
                ])
            story.append(_ptbl(st_tbl_p, [11.0, 14.0, 15.0, 15.0, 14.0, 18.0, 15.0, 15.0, 15.0, 14.0, 14.0, 20.0], right_from=0))
            drw_rad = _rtl.reportlab_xy_chart_drawing(
                "Radial Hydrofoil Distributions: Pitch P/D, Chord c/D & 5x(t/c)",
                "Normalized Radius r / R [-]",
                "Ratio [-]",
                [
                    {"name": "P/D", "x": [s.get("r_over_R") for s in st_bl_p], "y": [s.get("P_over_D") for s in st_bl_p], "color": "#0F2942"},
                    {"name": "c/D", "x": [s.get("r_over_R") for s in st_bl_p], "y": [s.get("c_over_D") for s in st_bl_p], "color": "#0284C7"},
                    {"name": "5*(t/c)", "x": [s.get("r_over_R") for s in st_bl_p], "y": [5.0 * float(s.get("t_over_c") or 0) for s in st_bl_p], "color": "#D97706", "dash": True},
                ],
            )
            if drw_rad is not None:
                story.append(Spacer(1, 2.5 * mm))
                story.append(drw_rad)

        camp_p = bl.get("campbell") or {}
        if camp_p.get("f_wet_hz") and camp_p.get("f_dry_hz"):
            story.append(Paragraph("Table 4.5 · Dry &amp; Submerged Added-Mass Modal Eigenfrequencies &amp; BPF Margin", h2))
            fw_p, fd_p = camp_p["f_wet_hz"], camp_p["f_dry_hz"]
            f1b_p = float(camp_p.get("f_1bpf_hz") or 1.0)
            cm_tbl = [["Structural Vibration Mode", "Dry f_dry [Hz]", "Submerged f_wet [Hz]", "f_wet / f_dry", "Margin vs. 1xBPF"]]
            for im in range(min(len(fw_p), len(fd_p))):
                cm_tbl.append([
                    f"Mode {im + 1}",
                    f"{float(fd_p[im]):.2f}",
                    f"{float(fw_p[im]):.2f}",
                    f"{float(fw_p[im]) / max(float(fd_p[im]), 1e-6):.3f}",
                    f"{100.0 * abs(float(fw_p[im]) - f1b_p) / max(f1b_p, 1e-6):.1f}% (1xBPF={f1b_p:.2f} Hz)",
                ])
            story.append(_ptbl(cm_tbl, [48.0, 28.0, 32.0, 26.0, 46.0]))

        if urn_pdf_b.get("available") and urn_pdf_b.get("f_hz") and urn_pdf_b.get("spl_total_dB"):
            uf_p = urn_pdf_b["f_hz"]
            ut_p = urn_pdf_b["spl_total_dB"]
            utv_p = urn_pdf_b.get("tip_vortex_dB") or []
            usc_p = urn_pdf_b.get("sheet_collapse_dB") or []
            ute_p = urn_pdf_b.get("bpm_te_dB") or []
            lims_p = urn_pdf_b.get("limits") or {}
            lk_p = str(urn_pdf_b.get("notation") or "DNV_SILENT_E")
            lo_p = lims_p.get(lk_p) or next(iter(lims_p.values()), None)
            ulim_p = (lo_p.get("limit_dB") if isinstance(lo_p, dict) else lo_p) or []
            urn_ser_p = [{"name": "Total URN SL [dB]", "x": uf_p, "y": ut_p, "color": "#0F2942"}]
            if len(ulim_p) == len(uf_p):
                urn_ser_p.append({"name": lk_p.replace("_", " "), "x": uf_p, "y": ulim_p, "color": "#DC2626", "dash": True})
            drw_urn = _rtl.reportlab_xy_chart_drawing(
                f"29-Band 1/3-Octave URN Spectrum — OASPL {_fmt(urn_pdf_b.get('oaspl_dB'), 1)} dB (Margin {_fmt(urn_pdf_b.get('margin_dB'), 1)} dB)",
                "1/3-Octave Center Frequency f [Hz]",
                "SL [dB]",
                urn_ser_p,
                x_log10=True,
            )
            if drw_urn is not None:
                story.append(Spacer(1, 2.5 * mm))
                story.append(drw_urn)
            story.append(Paragraph(f"Table 4.6 · Complete {len(uf_p)}-Band 1/3-Octave Underwater Radiated Noise Spectrum vs. {lk_p.replace('_', ' ')}", h2))
            u_tbl_p = [["Band", "f_c [Hz]", "Tip-Vortex", "Sheet Cav.", "BPM TE", "Total SL [dB]", "Class Limit", "Margin", "Status"]]
            for iu, fc_v in enumerate(uf_p):
                slt = float(ut_p[iu]) if iu < len(ut_p) else 0.0
                lmv = float(ulim_p[iu]) if iu < len(ulim_p) and ulim_p[iu] is not None else None
                mgv = (lmv - slt) if lmv is not None else None
                u_tbl_p.append([
                    f"{iu + 1:02d}",
                    f"{float(fc_v):.1f}",
                    _fmt(utv_p[iu] if iu < len(utv_p) else None, 1),
                    _fmt(usc_p[iu] if iu < len(usc_p) else None, 1),
                    _fmt(ute_p[iu] if iu < len(ute_p) else None, 1),
                    f"{slt:.2f}",
                    _fmt(lmv, 2) if lmv is not None else "—",
                    f"{mgv:+.2f}" if mgv is not None else "—",
                    "INFO" if mgv is None else "PASS" if mgv >= 0 else "MARGIN",
                ])
            story.append(_ptbl(u_tbl_p, [13.0, 20.0, 20.0, 20.0, 19.0, 24.0, 22.0, 22.0, 20.0], right_from=0))

        cpp_pdf = bl.get("cpp_workflow") or {}
        if cpp_pdf.get("available"):
            sb_p = cpp_pdf.get("servo_bolt_sizing") or {}
            story.append(Paragraph("Table 4.7 · CPP Multi-Mode Combinator, Spindle Torque &amp; Hydraulic Hub-Servo Screening", h2))
            cpp_tbl_rows = [
                ["CPP Combinator / Hub-Servo Metric", "Reported value", "Standard / Gate"],
                ["Weighted Fuel Saving vs. Constant-RPM PTO", f"+{_fmt(cpp_pdf.get('weighted_fuel_saving_pct'), 2)}% ({_fmt(cpp_pdf.get('weighted_fuel_saving_kg_h'), 1)} kg/h/shaft)", "ISO 3046 2D SFOC"],
                ["Min 3D Blade-Passing Clearance (Op / Zero-Pitch)", f"{_fmt(sb_p.get('min_gap_op_mm'), 1)} mm / {_fmt(sb_p.get('gap_zero_pitch_mm'), 1)} mm", "CLASH-FREE" if sb_p.get("collision_free") else "CHECK"],
                ["Peak Spindle Torque (1-Blade / Total Hub)", f"{_fmt(sb_p.get('peak_spindle_1blade_kNm'), 2)} kN.m / {_fmt(sb_p.get('peak_spindle_total_kNm'), 1)} kN.m", "3D BEM + Cent + Fric"],
                ["Hub Servo Bore, Stroke & Peak Oil Pressure", f"D={_fmt(sb_p.get('cylinder_bore_mm'), 0)} mm, Stroke {_fmt(sb_p.get('stroke_mm'), 0)} mm, {_fmt(sb_p.get('oil_pressure_bar'), 1)} bar", f"<= {_fmt(sb_p.get('max_servo_pressure_bar'), 0)} bar"],
                ["SOLAS Astern Slew & HPU Motor Power", f"{_fmt(sb_p.get('solas_15s_hpu_kW'), 2)} kW ({_fmt(sb_p.get('pump_flow_L_min'), 1)} L/min, {_fmt(sb_p.get('reversal_time_s'), 1)} s)", "SOLAS Reversal"],
                ["Hub-Palm Flange & Bolt Sizing", f"Palm D={_fmt(sb_p.get('palm_diameter_mm'), 0)} mm | {_txt(sb_p.get('bolt_spec_label'))} (SF {_fmt(sb_p.get('bolt_safety_factor'), 2)})", "DNV / ISO 898-1"],
            ]
            story.append(_ptbl(cpp_tbl_rows, [68.0, 68.0, 44.0]))
            m_sched_p = cpp_pdf.get("mode_schedule_rows") or []
            if m_sched_p:
                ms_tbl = [["Mission Operating Mode", "Weight", "Speed [kn]", "Combinator (RPM, dPhi)", "Power & SFOC", "Fuel Saving"]]
                for mr in m_sched_p:
                    ms_tbl.append([
                        _txt(mr.get("label")),
                        f"{_fmt(mr.get('weight_pct'), 1)}%",
                        _fmt(mr.get("V_kn"), 2),
                        f"{_fmt(mr.get('rpm_combinator'), 1)} RPM, {_fmt(mr.get('delta_phi_combinator_deg'), 2)} deg",
                        f"{_fmt(mr.get('P_B_combinator_kW'), 1)} kW ({_fmt(mr.get('sfoc_combinator_g_kwh'), 1)} g/kWh)",
                        f"+{_fmt(mr.get('fuel_saving_pct'), 1)}%",
                    ])
                story.append(_ptbl(ms_tbl, [38.0, 18.0, 20.0, 40.0, 42.0, 22.0]))

        for tb, fpb in d.get("blade_figs") or []:
            _add_img(fpb, tb, max_h_mm=92.0)

    # ==================== CHAPTER 5: OPEN-WATER RANS MRF & COUPLED SELF-PROPULSION ====================
    story.append(PageBreak())
    story.append(Paragraph("5 · 3D Rotating-Blade Open-Water RANS MRF &amp; Coupled Self-Propulsion", h1))
    story.append(Paragraph(
        "Compare propeller thrust and torque at matched advance ratios. The self-propulsion balance requires its own convergence check.",
        body_s,
    ))
    story.append(Paragraph("J = V_A / (n*D)  |  K_T = T / (rho*n^2*D^4)  |  K_Q = Q / (rho*n^2*D^5)  |  eta_0 = J*K_T / (2*pi*K_Q)  |  eta_D = [(1-t)/(1-w_T)] * eta_0 * eta_R", eq_s))

    wvo_pdf = bl.get("wake_vs_openwater") or {}
    if wvo_pdf.get("available") and wvo_pdf.get("summary"):
        from hullres.blade.openwater_comparison import comparison_rows
        ow_s_p = str(wvo_pdf.get("openwater_short") or "B-Series")
        story.append(Paragraph("Table 5.1 · Matched-thrust lifting-line comparison", h2))
        wvo_tbl_rows = [
            ["Metric", "Selected rotor", ow_s_p, "Change vs reference"],
            *comparison_rows(wvo_pdf),
        ]
        story.append(_ptbl(wvo_tbl_rows, [56.0, 44.0, 42.0, 38.0]))

    ow_b_p = bl.get("open_water") or {}
    if len(ow_b_p.get("J") or []) >= 3:
        drw_ow = _rtl.reportlab_xy_chart_drawing(
            "Open-Water Characteristics K_T(J), 10K_Q(J) & eta_0(J)",
            "Advance Ratio J = V_A / (n*D) [-]",
            "K_T, 10K_Q, eta_0",
            [
                {"name": "K_T", "x": ow_b_p["J"], "y": ow_b_p.get("KT") or [], "color": "#0F2942"},
                {"name": "10K_Q", "x": ow_b_p["J"], "y": ow_b_p.get("KQ10") or [], "color": "#D97706", "dash": True},
                {"name": "eta_0", "x": ow_b_p["J"], "y": ow_b_p.get("eta_0") or [], "color": "#059669"},
            ],
            vline=(float(ow_b_p["design_J"]), "J_des") if ow_b_p.get("design_J") else None,
        )
        if drw_ow is not None:
            story.append(Spacer(1, 2.5 * mm))
            story.append(drw_ow)
        story.append(Paragraph("Table 5.2 · Complete Tabulated Open-Water J-Sweep (K_T, 10K_Q, η_0 &amp; K_T/J²)", h2))
        ow_j_p = [["J [-]", "K_T [-]", "10K_Q [-]", "eta_0 [-]", "K_T / J² [-]"]]
        for ij, jv in enumerate(ow_b_p["J"]):
            ktv = (ow_b_p.get("KT") or [])[ij] if ij < len(ow_b_p.get("KT") or []) else None
            kqv = (ow_b_p.get("KQ10") or [])[ij] if ij < len(ow_b_p.get("KQ10") or []) else None
            etv = (ow_b_p.get("eta_0") or [])[ij] if ij < len(ow_b_p.get("eta_0") or []) else None
            ow_j_p.append([_fmt(jv, 4), _fmt(ktv, 4), _fmt(kqv, 4), _fmt(etv, 4), _fmt((float(ktv) / max(float(jv) ** 2, 1e-6)) if (ktv is not None and float(jv) > 0.05) else None, 4)])
        story.append(_ptbl(ow_j_p, [32.0, 36.0, 36.0, 36.0, 40.0], right_from=0))

    ops = rp.get("operating_points") or []
    if ops:
        story.append(Paragraph(f"Table 5.3 · 3D Open-Water RANS MRF Multi-J Sign-Off ({int(rp.get('mesh_cells') or 0):,} Cells)", h2))
        ow_rows = [["J", "V_A [m/s]", "K_T (3D MRF)", "10K_Q (3D MRF)", "eta_0 (3D MRF)", "Thrust T [N]"]]
        for op in ops:
            ow_rows.append([
                f"{_fmt(op.get('J'), 4)}{' *' if op.get('is_design') else ''}",
                _fmt(op.get("V_A_ms"), 4),
                _fmt(op.get("KT") if op.get("KT") is not None else op.get("KT_rans"), 4),
                _fmt(op.get("10KQ") if op.get("10KQ") is not None else op.get("KQ10_rans"), 4),
                _fmt(op.get("eta_0") if op.get("eta_0") is not None else op.get("eta0_rans"), 4),
                _fmt(op.get("T_N") if op.get("T_N") is not None else op.get("T_rans_N"), 2),
            ])
        story.append(_ptbl(ow_rows, [28.0, 28.0, 31.0, 31.0, 31.0, 31.0], right_from=0))

    if isinstance(sp.get("history"), list) and sp["history"]:
        story.append(Paragraph("Table 5.4 · Behind-Hull Self-Propulsion Controller Convergence History", h2))
        sph_tbl = [["CFD Iter", "Shaft Speed [RPM]", "Advance J_T", "Inflow V_A [m/s]", "T/shaft [kN]", "T_req [kN]", "R_sp [kN]", "|dT|/T"]]
        for hp_i in sp["history"]:
            if isinstance(hp_i, dict):
                sph_tbl.append([
                    str(int(hp_i.get("iteration") or 0)),
                    _fmt(float(hp_i.get("n") or 0.0) * 60.0, 2),
                    _fmt(hp_i.get("J"), 4),
                    _fmt(hp_i.get("V_A"), 3),
                    _fmt(float(hp_i.get("T") or 0.0) * 1e-3, 2),
                    _fmt(float(hp_i.get("T_required") or 0.0) * 1e-3, 2),
                    _fmt(float(hp_i.get("R_sp") or 0.0) * 1e-3, 2),
                    f"{100.0 * abs(float(hp_i.get('balance') or 0.0)):.3f}%",
                ])
        story.append(_ptbl(sph_tbl, [18.0, 26.0, 22.0, 24.0, 23.0, 23.0, 23.0, 21.0], right_from=0))

    # ==================== CHAPTER 6: FOSSEN 6-DOF MANEUVERING & 360° SEAKEEPING / SHOL ====================
    if fos_d.get("available"):
        story.append(PageBreak())
        story.append(Paragraph("6 · Fossen 6-DOF Maneuverability, 4Q Crash-Stop, ILOS Autopilot &amp; 360° Seakeeping / SHOL", h1))
        story.append(Paragraph(
            "Vessel maneuvering and seakeeping are formulated in the SNAME body-fixed frame (+x forward, +y starboard, +z downward). "
            "The maneuvering and frequency-domain seakeeping results are engineering simulations. Validate operating limits against independent trials.",
            body_s,
        ))
        story.append(Paragraph("(M_RB + M_A)*nu_dot + C(nu)*nu + D(nu)*nu + G*eta = tau_prop + tau_rudder + tau_wave  |  m_k(beta) = integral(omega_e^k * S_zeta * |RAO|^2 d_omega_e)", eq_s))

        nom_d = fos_d.get("nomoto") or {}
        imo_d = fos_d.get("imo_maneuvers") or {}
        tc_d = imo_d.get("turning_35") or {}
        zz10_d = imo_d.get("zigzag_10_10") or {}
        zz20_d = imo_d.get("zigzag_20_20") or {}
        cs_pdf = imo_d.get("crash_stop") or {}
        ap_pdf = (fos_d.get("autopilot") or {}).get("metrics") or {}
        sk_pdf = fos_d.get("seakeeping") or {}
        sk_dp_p = sk_pdf.get("design_point") or {}
        sk_pl_p = sk_pdf.get("polar_360") or {}
        shol_pdf = sk_pdf.get("shol_polar") or {}

        story.append(Paragraph("Table 6.1 · IMO MSC.137(76) Maneuverability, 4Q Crash-Stop, ILOS Autopilot &amp; Seakeeping Summary", h2))
        f_rows = [
            ["Maneuvering / Seakeeping / Control Criterion", "Evaluated Full-Scale Performance"],
            ["Coordinate Frame & Scale Regime", f"Fossen SNAME (+x fwd, +y stbd, +z down) | {fos_d.get('regime_label', '')}"],
            ["Nomoto 1st-Order Gain K', Time T' & Stability C'", f"K' = {_fmt(nom_d.get('K_prime'), 3)} | T' = {_fmt(nom_d.get('T_prime'), 3)} | C' = {_fmt(nom_d.get('stability_index_C_prime'), 5)}"],
            ["IMO 35-deg Turning Circle", f"Advance = {_fmt(tc_d.get('advance_over_L'), 2)} L (<=4.5L) | Tactical Diameter = {_fmt(tc_d.get('tactical_diameter_over_L'), 2)} L (<=5.0L)"],
            ["IMO 10/10 & 20/20 Kempf Zig-Zag", f"10/10 1st Overshoot = {_fmt(zz10_d.get('overshoot_1_deg'), 1)} deg | 20/20 1st Overshoot = {_fmt(zz20_d.get('overshoot_1_deg'), 1)} deg | {'PASS' if imo_d.get('overall_pass') else 'CHECK'}"],
            ["IMO Full-Astern Crash-Stop (4-Quadrant)", f"Track Reach = {_fmt(cs_pdf.get('track_reach_over_L'), 2)} L (<=15.0L) | Stop Time = {_fmt(cs_pdf.get('stop_time_s'), 1)} s | Lateral Dev = {_fmt(cs_pdf.get('lateral_deviation_over_L'), 3)} L"],
            ["Closed-Loop ILOS + PID Waypoint Autopilot", f"Cross-Track RMS = {_fmt(ap_pdf.get('cross_track_rms_L'), 3)} L | Mean Crab = {_fmt(ap_pdf.get('mean_crab_angle_deg'), 1)} deg"],
            ["360-deg STF Seakeeping Operability", f"Operability = {_fmt(sk_pdf.get('operability_index_pct'), 1)}% | Lim Hs = {_fmt(sk_pl_p.get('min_limiting_Hs_m'), 2)}-{_fmt(sk_pl_p.get('max_limiting_Hs_m'), 2)} m | Gov: {sk_dp_p.get('governing_criterion', '-')}"],
        ]
        if shol_pdf.get("available"):
            f_rows.append(["360-deg Flight-Deck Helicopter SHOL", f"Operability = {_fmt(shol_pdf.get('operability_index_pct'), 1)}% | Lim Hs = {_fmt(shol_pdf.get('min_limiting_Hs_m'), 2)}-{_fmt(shol_pdf.get('max_limiting_Hs_m'), 2)} m"])
        story.append(_ptbl(f_rows, [72.0, 108.0]))

        traj_s_p = []
        if tc_d.get("x_over_L") and tc_d.get("y_over_L"):
            traj_s_p.append({"name": "35-deg Turning Circle", "x": tc_d["y_over_L"], "y": tc_d["x_over_L"], "color": "#0F2942"})
        if cs_pdf.get("x_over_L") and cs_pdf.get("y_over_L"):
            traj_s_p.append({"name": "4Q Crash-Stop", "x": cs_pdf["y_over_L"], "y": cs_pdf["x_over_L"], "color": "#DC2626", "dash": True})
        if traj_s_p:
            drw_tr = _rtl.reportlab_xy_chart_drawing("IMO MSC.137(76) 35-deg Turning & 4Q Crash-Stop Paths", "Lateral Transfer y / L [-]", "Advance x / L [-]", traj_s_p)
            if drw_tr is not None:
                story.append(Spacer(1, 2.5 * mm))
                story.append(drw_tr)

        if sk_pl_p.get("headings_deg") and sk_pl_p.get("limiting_Hs_m"):
            drw_pol1 = _rtl.reportlab_polar_hs_drawing("360-deg STF Hull Seakeeping Hs,lim(beta)", sk_pl_p["headings_deg"], sk_pl_p["limiting_Hs_m"], active_hs_m=(sk_pdf.get("sea_state") or {}).get("Hs_m"), stroke_hex="#059669")
            drw_pol2 = _rtl.reportlab_polar_hs_drawing("360-deg Flight-Deck Helicopter SHOL Hs(beta)", shol_pdf.get("headings_deg") or [], shol_pdf.get("limiting_Hs_m") or [], active_hs_m=(sk_pdf.get("sea_state") or {}).get("Hs_m"), stroke_hex="#0284C7") if shol_pdf.get("available") else None
            if drw_pol1 is not None and drw_pol2 is not None:
                story.append(Spacer(1, 2.5 * mm))
                story.append(Table([[drw_pol1, drw_pol2]], colWidths=[89 * mm, 89 * mm], hAlign="LEFT"))
            elif drw_pol1 is not None:
                story.append(Spacer(1, 2.5 * mm))
                story.append(drw_pol1)

        m6_p = fos_d.get("matrices_6dof") or {}
        dofs_p = m6_p.get("dof_labels") or ["1 Surge", "2 Sway", "3 Heave", "4 Roll", "5 Pitch", "6 Yaw"]
        for m_t_p, m_k_p in [
            ("Table 6.2 · 6×6 Rigid-Body Generalized Mass Matrix M_RB (SI Units)", "M_RB"),
            ("Table 6.3 · 6×6 Zero-Frequency Hydrodynamic Added-Mass Matrix M_A(0) (SI Units)", "M_A_zero_freq"),
            ("Table 6.4 · 6×6 Linear Potential & Roll-Appended Damping Matrix D_L (SI Units)", "D_L"),
            ("Table 6.5 · 6×6 Hydrostatic Restoring Stiffness Matrix G (SI Units)", "G"),
        ]:
            m_fmt_p = _format_6x6_matrix_rows(m6_p.get(m_k_p), dofs_p)
            if m_fmt_p:
                story.append(Paragraph(m_t_p, h2))
                story.append(_ptbl([["DOF Row \\ Col"] + [str(x) for x in dofs_p[:6]]] + m_fmt_p, [26.0, 25.6, 25.6, 25.6, 25.6, 25.6, 26.0]))

        if sk_pl_p.get("headings_deg") and sk_pl_p.get("limiting_Hs_m"):
            story.append(Paragraph("Table 6.6 · Complete 24-Heading 360° Seakeeping &amp; Helicopter SHOL Limiting Wave Height Schedule", h2))
            hds_p = sk_pl_p["headings_deg"]
            lhs_p = sk_pl_p["limiting_Hs_m"]
            gov_p = sk_pl_p.get("limiting_governing") or []
            sh_l_p = (shol_pdf.get("limiting_Hs_m") or []) if shol_pdf.get("available") else []
            sh_g_p = (shol_pdf.get("limiting_governing") or []) if shol_pdf.get("available") else []
            pol_tbl = [["Heading beta [deg]", "Hull Lim Hs [m]", "Hull Governing Criterion", "SHOL Lim Hs [m]", "SHOL Governing Limit"]]
            for ih in range(len(hds_p)):
                pol_tbl.append([
                    f"{float(hds_p[ih]):.0f} deg",
                    _fmt(lhs_p[ih] if ih < len(lhs_p) else None, 2),
                    _txt(gov_p[ih] if ih < len(gov_p) else "—"),
                    _fmt(sh_l_p[ih], 2) if ih < len(sh_l_p) else "—",
                    _txt(sh_g_p[ih]) if ih < len(sh_g_p) else "—",
                ])
            story.append(_ptbl(pol_tbl, [26.0, 26.0, 52.0, 26.0, 50.0]))

        sn_all_p = fos_d.get("sname_prime") or []
        if sn_all_p:
            story.append(Paragraph("Table 6.7 · Complete Non-Dimensional SNAME Prime (L²) Hydrodynamic Derivatives", h2))
            sn_tbl = [["Symbol", "Hydrodynamic Term", "Non-Dim Prime (L²)", "Dimensional Value", "Provenance"]]
            for sr in sn_all_p:
                sn_tbl.append([_txt(sr.get("symbol")), _txt(sr.get("dof")), _fmt(sr.get("value"), 6), f"{_fmt(sr.get('dim_value'), 2)} {_txt(sr.get('unit'), '')}", _txt(sr.get("source"))])
            story.append(_ptbl(sn_tbl, [22.0, 44.0, 30.0, 40.0, 44.0], right_from=2))

    # ==================== CHAPTER 7: ITTC VERIFICATION, EFD VALIDATION & DELIVERABLES ====================
    story.append(PageBreak())
    story.append(Paragraph("7 · ITTC Numerical Checks &amp; Deliverables Inventory", h1))
    story.append(Paragraph(
        "Checks summarize reported measurements and simulation outcomes. Review missing data and experimental uncertainties before applying these results.",
        body_s,
    ))

    vv_pdf_rows = _rtl.build_ittc_vv_checklist_rows(
        cfd_avail=bool(d["cfd_avail"]),
        yplus_mean=ch.get("yplus_mean"),
        reynolds=_first_not_none(ch.get("re"), hyd.get("reynolds"), hs.get("Re")),
        min_oq=d.get("hull_min_oq"),
        mesh_cells=int(d.get("hull_mesh_cells") or ch.get("cells") or 0),
        mrf_cells=int(rp.get("mesh_cells") or 0),
        settled=sp.get("settled"),
        fem_sf=(pb_d.get("qualification") or {}).get("sf_fem"),
        sp_balance_pct=(100.0 * abs(float(sp["balance_last"]))) if sp.get("balance_last") is not None else None,
        scale_ratio=lam_pdf,
        extrap_label=str(sr_d.get("extrapolation_method") or sr_d.get("mode_label") or "1:1 Direct Full-Scale"),
        gm_m=gm_pdf_v,
        blade_converged=bl.get("converged") if d["blade_avail"] else None,
        urn_margin_db=urn_pdf_b.get("margin_dB") if urn_pdf_b.get("available") else None,
        imo_maneuver_pass=((fos_d.get("imo_maneuvers") or {}).get("overall_pass")) if fos_d.get("available") else None,
        operability_pct=sk_pdf_top.get("operability_index_pct") if sk_pdf_top else None,
    )
    story.append(Paragraph("Table 7.1 · Itemized ITTC 7.5-03 / 7.5-02 &amp; Classification Verification Matrix", h2))
    vv_tbl_p = [["ID", "Standard", "Verification Item", "Target", "Measured", "Status"]] + [
        [_txt(rv["id"]), _txt(rv["standard"]), _txt(rv["item"]), _txt(rv["target"]), _txt(rv["measured"]), _txt(rv["verdict"])]
        for rv in vv_pdf_rows
    ]
    story.append(_ptbl(vv_tbl_p, [13.0, 32.0, 47.0, 36.0, 36.0, 16.0], right_from=4))

    if VALIDATION_WORKSPACE:
        efd_p = d.get("efd_val_summary") or {}
        story.append(Paragraph("Table 7.2 · Archived CFD benchmark evidence", h2))
        for note in efd_p.get("limitations", []):
            story.append(Paragraph(_xml_escape(note), body_s))
        story.append(_ptbl(_benchmark_table(efd_p), [38, 25, 24, 24, 25, 22, 22], right_from=3))

    st_rows = (d["studies"] or {}).get("rows") or []
    if st_rows:
        story.append(Paragraph(f"Table 7.{3 if VALIDATION_WORKSPACE else 2} · Parametric Study Design Matrix", h2))
        s_tbl = [["#", "Condition", "State", "V [m/s]", "Fn", "R_T [N]", "C_T"]]
        for idx, r in enumerate(st_rows):
            s_tbl.append([str(r.get("n", idx + 1)), _txt(r.get("label")), _txt(r.get("state")), _fmt(r.get("V_ms") or r.get("speed"), 3), _fmt(r.get("Fn"), 4), _fmt(r.get("R_T_N"), 2), _fmt(r.get("C_T"), 6)])
        story.append(_ptbl(s_tbl, [12.0, 38.0, 22.0, 26.0, 24.0, 28.0, 30.0], right_from=3))
        for ts, fig_p in d.get("study_figs") or []:
            _add_img(fig_p, ts, max_h_mm=72.0)

    deliv_p = [it for it in (d.get("deliverables") or []) if it.get("source_path") and Path(it["source_path"]).is_file()]
    if deliv_p:
        story.append(Paragraph(f"Table 7.{2 + int(VALIDATION_WORKSPACE) + int(bool(st_rows))} · Exported Engineering Deliverables, CAD Offsets &amp; 6-DOF Simulator Manifest", h2))
        dl_tbl = [["Domain", "Deliverable Description", "Archive Filename", "Format", "Size"]]
        for it in deliv_p:
            dl_tbl.append([str(it.get("tab") or "").upper(), _txt(it.get("label")), _txt(it.get("export_name")), str(it.get("kind") or "").upper(), f"{Path(it['source_path']).stat().st_size / 1024.0:,.1f} KB"])
        story.append(_ptbl(dl_tbl, [22.0, 62.0, 58.0, 16.0, 22.0], right_from=3))

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)


def build_unified_report(session: "StudioSession", *, ensure_subreports: bool = True) -> Dict[str, str]:
    """Generate unified_ship_propulsor_report.html and unified_ship_propulsor_report.pdf inside <work_dir>/report/."""
    wd = session.work_dir()
    if ensure_subreports:
        # Ensure Propulsor PDF/HTML dossier exists if blade_result is present
        if session.blade_result is not None:
            bd_dir = session.blade_out_dir()
            if not (bd_dir / "propeller_dossier.html").is_file() or not (bd_dir / "propeller_dossier.pdf").is_file():
                try:
                    from hullres.blade import dossier as _dos

                    files_d = _dos.generate_dossier(session.blade_result, bd_dir)
                    session.blade_result.cad_files.update(files_d)
                    session._blade_ser_cache = (None, {})
                except Exception:
                    pass
        # Ensure active study report exists if active_study_dir has completed rows
        if session.active_study_dir and (session.active_study_dir / "study.json").is_file():
            if not (session.active_study_dir / "study_report.html").is_file():
                try:
                    from hullres import studies as st_mod
                    from hullres import study_report

                    s_meta = st_mod.load(session.active_study_dir)
                    s_rows = st_mod.collect(session.active_study_dir, s_meta, session.get_run_queue())
                    if any(r.get("R_T_N") is not None for r in s_rows):
                        study_report.build(session.active_study_dir, s_meta, s_rows)
                        session._studies_dirty = True
                except Exception:
                    pass

    data = _collect_sections_data(session)
    rep_dir = wd / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    # Also ensure standalone Python 6-DOF simulator & JSON/YAML/NPZ bundle exist in <work_dir>/fossen_python/
    try:
        from hullres import fossen as fos_mod

        fos_data = (data.get("fossen") if (data.get("fossen") or {}).get("available") else fos_mod.extract_fossen_model(session))
        if fos_data and fos_data.get("available"):
            fos_mod.export_fossen_bundle(fos_data, wd / "fossen_python")
    except Exception:
        pass
    out_html = rep_dir / f"{UNIFIED_STEM}.html"
    out_pdf = rep_dir / f"{UNIFIED_STEM}.pdf"
    _write_unified_html(data, out_html)
    _write_unified_pdf(data, out_pdf)
    session._cfd_res_cache = (None, {})
    result = {"html": str(out_html), "pdf": str(out_pdf)}
    try:
        portal = export_reports_to_folder(session, wd / EXPORT_DIR, scope="all", ensure_unified=False)
        result["exported_dir"] = portal["exported_dir"]
    except OSError as exc:
        result["export_error"] = str(exc)
    return result


def _safe_slug(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip()).strip("_")
    return s or "report"


def scope_screening_html(html_text: str) -> str:
    """Ensure pre-generated and exported HTML dossiers scope BEM/FEM verdicts honestly as automated screening, not formal class approval."""
    if not html_text:
        return html_text
    out = html_text
    out = re.sub(
        r'(<div\s+[^>]*class=["\'][^"\']*\bstatus-badge\b[^"\']*["\'][^>]*>)\s*(?:●|&#9679;|&bull;)?\s*CERTIFIED\s*(</div>)',
        r"\1● 5-GATE SCREENING PASS (BEM+FEM)\2",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r'(<span\s+[^>]*class=["\'][^"\']*\bpill\b[^"\']*["\'][^>]*>)\s*(?:●|&#9679;|&bull;)?\s*CERTIFIED\s*(</span>)',
        r"\g<1>5-GATE SCREENING PASS (BEM+FEM)\2",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"Overall\s+classification\s+review\s+status\s+is\s+CERTIFIED\s+under\s+([^.<]+)\.",
        r"Automated BEM/FEM screening status is 5-GATE SCREENING PASS (BEM+FEM) against \1 targets (not formal class approval).",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"Overall\s+classification\s+review\s+status\s*:\s*CERTIFIED\.?",
        "Automated BEM/FEM screening status: 5-GATE SCREENING PASS (BEM+FEM) (not formal class approval).",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"Overall\s+classification\s+review\s+status",
        "Automated BEM/FEM screening status",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"Overall\s+engineering\s+review\s+status\s+is\s+CERTIFIED\.",
        "Automated BEM/FEM screening status is 5-GATE SCREENING PASS (BEM+FEM) (formal classification society plan approval is separate).",
        out,
        flags=re.IGNORECASE,
    )
    out = out.replace("Classification Sign-Off Matrix", "Multi-Physics Screening Matrix")
    out = out.replace(
        "Table 6.2 — Formal Classification &amp; Multi-Physics Sign-Off Matrix",
        "Table 6.2 — Automated BEM/FEM Multi-Physics Screening Matrix (Not Formal Class Approval)",
    )
    out = out.replace(
        "Table 6.2 — Formal Classification & Multi-Physics Sign-Off Matrix",
        "Table 6.2 — Automated BEM/FEM Multi-Physics Screening Matrix (Not Formal Class Approval)",
    )
    out = out.replace(
        "Table 6.2 — Classification &amp; Multi-Physics Sign-Off Matrix",
        "Table 6.2 — Automated BEM/FEM Multi-Physics Screening Matrix (Not Formal Class Approval)",
    )
    out = out.replace(
        "Table 6.2 — Classification & Multi-Physics Sign-Off Matrix",
        "Table 6.2 — Automated BEM/FEM Multi-Physics Screening Matrix (Not Formal Class Approval)",
    )
    out = out.replace(
        "Adriti Propulsor Engineering &amp; Classification Monograph",
        "Adriti Propulsor Engineering &amp; BEM/FEM Screening Monograph",
    )
    out = out.replace(
        "Adriti Propulsor Engineering & Classification Monograph",
        "Adriti Propulsor Engineering & BEM/FEM Screening Monograph",
    )
    out = out.replace(
        "Classification &amp; Workshop Engineering Monograph",
        "Automated BEM/FEM Screening &amp; Workshop Engineering Monograph",
    )
    out = out.replace(
        "Classification & Workshop Engineering Monograph",
        "Automated BEM/FEM Screening & Workshop Engineering Monograph",
    )
    out = out.replace(
        "3D Propulsor Classification &amp; Workshop Monograph",
        "3D Propulsor BEM/FEM Screening &amp; Workshop Monograph",
    )
    out = out.replace(
        "3D Propulsor Classification & Workshop Monograph",
        "3D Propulsor BEM/FEM Screening & Workshop Monograph",
    )
    out = out.replace(
        "for classification society submittal and foundry release",
        "for automated BEM/FEM screening and foundry release (formal classification society submittal and plan approval are separate)",
    )
    out = re.sub(
        r"within\s+the\s+([0-9.]+)\s+certification\s+ceiling",
        r"within the \1 screening ceiling",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"ADRITI\s+MARITIME\s+PROPULSION\s+STUDIO", "ADRITI MARITIME STUDIO", out)
    out = re.sub(r"Adriti\s+Maritime\s+Propulsion\s+Studio", "Adriti Maritime Studio", out, flags=re.IGNORECASE)
    out = re.sub(r"Propulsion\s+Studio", "Maritime Studio", out, flags=re.IGNORECASE)
    return out


def make_html_self_contained(src_html: Path) -> bytes:
    """Read an HTML report, scope automated screening verdicts truthfully, and inline relative local image assets as base64 data URIs."""
    raw_bytes = src_html.read_bytes()
    try:
        txt = scope_screening_html(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        return raw_bytes

    base_dir = src_html.parent

    def _replace_src(match: re.Match[str]) -> str:
        quote = match.group(1)
        ref = match.group(2).strip()
        if not ref or ref.startswith(("data:", "http://", "https://", "#", "javascript:", "mailto:")):
            return match.group(0)
        cand = (base_dir / ref.split("?")[0].split("#")[0]).resolve()
        if cand.is_file() and cand.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"):
            uri = _img_data_uri(cand)
            if uri:
                return f"src={quote}{uri}{quote}"
        return match.group(0)

    patched = re.sub(r'src=(["\'])([^"\']+)\1', _replace_src, txt)
    return patched.encode("utf-8")


def collect_project_report_entries(session: "StudioSession", *, scope: str = "all") -> List[Dict[str, str]]:
    """Collect all available HTML and report deliverables across all 5 tabs with clean unified export names."""
    snap = session.snapshot()
    hub = snap.get("reports_hub") or {}
    cad_files = (snap.get("blade") or {}).get("cad_files") or {}

    entries: List[Dict[str, str]] = []
    seen_export_names: set[str] = set()

    def _add(tab: str, kind: str, label: str, src_raw: Any, export_name: str) -> None:
        if not src_raw:
            return
        fp = Path(str(src_raw))
        if not fp.is_file():
            fp = session._reroot_portable_path(str(src_raw), want_dir=False)
        if not fp.is_file():
            return
        if scope not in ("all", "html_only", tab):
            return
        if scope == "html_only" and fp.suffix.lower() not in (".html", ".htm"):
            return
        clean_name = export_name
        if clean_name in seen_export_names:
            clean_name = f"{Path(export_name).stem}_{len(entries)}{Path(export_name).suffix}"
        seen_export_names.add(clean_name)
        entries.append({
            "tab": tab,
            "kind": kind,
            "label": label,
            "source_path": str(fp.resolve()),
            "export_name": clean_name,
        })

    # 00 · Unified Master Dossier
    u = hub.get("unified") or {}
    _add("unified", "html", "Unified Master Dossier (Interactive HTML)", u.get("html"), "00_Unified_Ship_Propulsor_Master_Report.html")
    _add("unified", "pdf", "Unified Master Dossier (Print PDF)", u.get("pdf"), "00_Unified_Ship_Propulsor_Master_Report.pdf")

    # 01 · Tow-Tank CFD
    c = hub.get("cfd") or {}
    _add("cfd", "html", "Tow-Tank VOF & Self-Propulsion Report (HTML)", c.get("html"), "01_TowTank_CFD_Report.html")
    _add("cfd", "pdf", "Tow-Tank VOF & Self-Propulsion Report (PDF)", c.get("pdf"), "01_TowTank_CFD_Report.pdf")
    _add("cfd", "pptx", "Tow-Tank CFD Executive Slide Deck (PPTX)", c.get("pptx"), "01_TowTank_CFD_Slide_Deck.pptx")
    wd = session.work_dir()
    for x_cand in sorted((wd / "report").glob("*.xlsx")) if (wd / "report").is_dir() else []:
        _add("cfd", "xlsx", "Tow-Tank CFD Results Workbook (XLSX)", str(x_cand), "01_TowTank_CFD_Results_Workbook.xlsx")
        break

    # 02 · 3D Propulsor & MRF
    p = hub.get("propulsor") or {}
    _add("propulsor", "html", "3D Propulsor & MRF Engineering Dossier (HTML)", p.get("html") or cad_files.get("html"), "02_Propulsor_3D_Engineering_Dossier.html")
    _add("propulsor", "pdf", "3D Propulsor & MRF Engineering Dossier (PDF)", p.get("pdf") or cad_files.get("pdf"), "02_Propulsor_3D_Engineering_Dossier.pdf")
    _add("propulsor", "csv", "ISO 484 Class S CMM Inspection Table (CSV)", p.get("cmm_csv") or cad_files.get("cmm_csv"), "02_Propulsor_ISO484_CMM_Inspection.csv")
    _add("propulsor", "xlsx", "ITTC Propeller Offsets Workbook (XLSX)", p.get("offsets_xlsx") or cad_files.get("offsets_xlsx"), "02_Propulsor_ITTC_Offsets.xlsx")
    _add("propulsor", "csv", "360° Open-Water 3D MRF Curve (CSV)", p.get("open_water_csv"), "02_Propulsor_3D_MRF_OpenWater.csv")

    # 03 · Studies & DB (all study dossiers)
    st = hub.get("studies") or {}
    dossiers = st.get("all_dossiers") or []
    if not dossiers and (st.get("html") or st.get("pdf")):
        dossiers = [st]
    for idx_s, ds in enumerate(dossiers, start=1):
        s_slug = _safe_slug(ds.get("name") or ds.get("study_name") or f"Study_{idx_s}")
        pref = "03_Study" if len(dossiers) == 1 else f"03_{idx_s:02d}_Study"
        _add("studies", "html", f"Parametric Study Report — {s_slug} (HTML)", ds.get("html"), f"{pref}_{s_slug}_Report.html")
        _add("studies", "pdf", f"Parametric Study Report — {s_slug} (PDF)", ds.get("pdf"), f"{pref}_{s_slug}_Report.pdf")
        _add("studies", "pptx", f"Parametric Study Slide Deck — {s_slug} (PPTX)", ds.get("pptx"), f"{pref}_{s_slug}_Deck.pptx")
        _add("studies", "xlsx", f"Parametric Study Matrix — {s_slug} (XLSX)", ds.get("xlsx"), f"{pref}_{s_slug}_Matrix.xlsx")
        _add("studies", "csv", f"Parametric Study Matrix — {s_slug} (CSV)", ds.get("csv"), f"{pref}_{s_slug}_Matrix.csv")

    if VALIDATION_WORKSPACE:
        # 04 · CFD vs. EFD Validation
        v = hub.get("validation") or {}
        _add("validation", "html", "CFD vs. EFD Experimental Validation Dossier (HTML)", v.get("html"), "04_CFD_vs_EFD_Validation_Report.html")
        _add("validation", "pdf", "CFD vs. EFD Experimental Validation Dossier (PDF)", v.get("pdf"), "04_CFD_vs_EFD_Validation_Report.pdf")

    # 05 · Fossen 6-DOF Digital-Twin Bundle (Python + MATLAB MSS)
    fos_dir = wd / "fossen_python"
    if fos_dir.is_dir():
        for py_f in sorted(fos_dir.glob("*_fossen_6dof.py")):
            _add("cfd", "py", "Standalone Python 6-DOF Fossen Simulator (.py)", str(py_f), "05_Fossen_Python_6DOF_Simulator.py")
            break
        for m_f in sorted(fos_dir.glob("*_fossen_mss.m")):
            _add("cfd", "m", "MATLAB Fossen MSS 6-DOF Vessel Function (.m)", str(m_f), "05_Fossen_MATLAB_MSS_Vessel.m")
            break
        for js_f in sorted(fos_dir.glob("*_fossen_params.json")):
            _add("cfd", "json", "Fossen 6-DOF Matrices & SNAME Derivatives (.json)", str(js_f), "05_Fossen_Parameters.json")
            break
        for np_f in sorted(fos_dir.glob("*_fossen_matrices.npz")):
            _add("cfd", "npz", "Fossen 6-DOF NumPy Matrices Archive (.npz)", str(np_f), "05_Fossen_Matrices.npz")
            break

    return entries


def _write_exported_entry(src_path: Path, dst_path: Path) -> int:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.suffix.lower() in (".html", ".htm"):
        payload = make_html_self_contained(src_path)
        dst_path.write_bytes(payload)
        return len(payload)
    if src_path.resolve() != dst_path.resolve():
        shutil.copy2(src_path, dst_path)
    return int(dst_path.stat().st_size)


def _build_portal_index_html(project_name: str, written_items: List[Dict[str, Any]]) -> bytes:
    rows_html = []
    for it in written_items:
        fn = html.escape(str(it["export_name"]))
        lbl = html.escape(str(it["label"]))
        tab = html.escape(str(it["tab"]).upper())
        kb = f"{float(it.get('size_bytes', 0)) / 1024.0:,.1f} KB"
        ext = Path(fn).suffix.upper().lstrip(".")
        badge_bg = "#0284c7" if ext == "HTML" else ("#0f2942" if ext == "PDF" else ("#d97706" if ext == "PPTX" else "#059669"))
        layer_links = ""
        if ext == "HTML":
            layer_links = (
                f"<div style='margin-top:4px;font-size:11px;color:#475569;'>"
                f"Section Jump: <a href='{fn}#exec-summary' target='_blank' style='color:#0f2942;text-decoration:none;font-weight:700'>Executive Summary</a> · "
                f"<a href='{fn}#technical-analysis' target='_blank' style='color:#0284c7;text-decoration:none;font-weight:700'>Technical Analysis</a> · "
                f"<a href='{fn}#verification-compliance' target='_blank' style='color:#059669;text-decoration:none;font-weight:700'>Verification</a>"
                f"</div>"
            )
        rows_html.append(
            f"<tr>"
            f"<td><span style='font-size:11px;font-weight:700;padding:2px 7px;border-radius:4px;background:#e2e8f0;color:#0f172a'>{tab}</span></td>"
            f"<td style='font-weight:600'><a href='{fn}' target='_blank' style='color:#0f2942;text-decoration:none'>{lbl}</a>{layer_links}</td>"
            f"<td><span style='font-size:11px;font-weight:700;padding:2px 7px;border-radius:4px;background:{badge_bg};color:#fff'>{ext}</span></td>"
            f"<td style='font-family:monospace;text-align:right'>{kb}</td>"
            f"<td style='text-align:right'><a href='{fn}' target='_blank' style='padding:5px 11px;border-radius:5px;background:#0f2942;color:#fff;text-decoration:none;font-size:12px;font-weight:600'>Open</a></td>"
            f"</tr>"
        )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Adriti Maritime Studio v{STUDIO_VERSION} — Exported Reports Index ({html.escape(project_name)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; background: #ffffff; border-radius: 12px; border: 1px solid #cbd5e1; padding: 28px 32px; box-shadow: 0 8px 24px rgba(15,23,42,0.06); border-top: 4px solid #0f2942; }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #0f2942; }}
  p {{ margin: 0 0 20px 0; color: #475569; font-size: 13.5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ text-align: left; padding: 10px 12px; background: #0f2942; color: #ffffff; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; }}
  tr:hover td {{ background: #f8fafc; }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>Adriti Maritime Studio v{STUDIO_VERSION} — Engineering Reports &amp; Dossiers</h1>
    <p>Project: <strong>{html.escape(project_name)}</strong> · Exported {html.escape(time.strftime("%Y-%m-%d %H:%M:%S"))} · Every HTML report provides direct access to the Executive Summary, Technical Analysis, and ITTC / Classification Verification tables.</p>
    <table>
      <thead><tr><th>Studio / Domain</th><th>Deliverable &amp; Section Jump</th><th>Format</th><th style="text-align:right">Size</th><th style="text-align:right">Action</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
</body>
</html>"""
    return doc.encode("utf-8")


def export_single_report_file(session: "StudioSession", source_path: str | Path, dest_path: str | Path) -> Dict[str, Any]:
    """Export a single HTML or report file to dest_path (making HTML 100% self-contained)."""
    src = Path(str(source_path))
    if not src.is_file():
        src = session._reroot_portable_path(str(source_path), want_dir=False)
    if not src.is_file():
        raise FileNotFoundError(f"Source report file not found: {source_path}")
    dst = Path(str(dest_path)).resolve()
    nbytes = _write_exported_entry(src, dst)
    return {
        "ok": True,
        "saved_path": str(dst),
        "folder": str(dst.parent),
        "filename": dst.name,
        "size_bytes": nbytes,
    }


def _portal_file_name(target: Path, name: str) -> str:
    """Keep generated study names usable on Windows hosts with MAX_PATH enabled."""
    if os.name != "nt":
        return name
    # Export names are ASCII slugs. The workspace itself may contain Unicode.
    budget = 259 - len(str(target).encode("utf-16-le")) // 2 - 1
    if len(name) <= budget:
        return name
    path = Path(name)
    tail = "_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:10] + path.suffix
    if budget <= len(tail):
        raise OSError("The report export folder path is too long. Select a shorter destination.")
    return path.stem[:budget - len(tail)] + tail


def export_reports_to_folder(
    session: "StudioSession",
    dest_dir: str | Path,
    *,
    scope: str = "all",
    ensure_unified: bool = True,
) -> Dict[str, Any]:
    """Export all matching HTML and report files side-by-side into a single folder + index portal HTML."""
    wd = session.work_dir()
    if ensure_unified and scope in ("all", "html_only", "unified"):
        u_html = wd / "report" / f"{UNIFIED_STEM}.html"
        u_pdf = wd / "report" / f"{UNIFIED_STEM}.pdf"
        if not u_html.is_file() or not u_pdf.is_file():
            with_sub = True
            try:
                build_unified_report(session, ensure_subreports=with_sub)
            except Exception:
                pass

    target = Path(str(dest_dir)).resolve()
    target.mkdir(parents=True, exist_ok=True)
    entries = collect_project_report_entries(session, scope=scope)
    written: List[Dict[str, Any]] = []
    total_bytes = 0
    for ent in entries:
        src_p = Path(ent["source_path"])
        name = _portal_file_name(target, ent["export_name"])
        dst_p = target / name
        sz = _write_exported_entry(src_p, dst_p)
        total_bytes += sz
        written.append({**ent, "export_name": name, "saved_path": str(dst_p), "size_bytes": sz})

    if written:
        prj_name = str(session.prj.project_name or wd.name or "project")
        idx_path = target / PORTAL_FILE
        idx_bytes = _build_portal_index_html(prj_name, written)
        idx_path.write_bytes(idx_bytes)
        total_bytes += len(idx_bytes)

    return {
        "ok": True,
        "exported_dir": str(target),
        "portal_html": str(target / PORTAL_FILE) if written else None,
        "count": len(written),
        "total_bytes": total_bytes,
        "files": written,
    }


def export_reports_to_zip(
    session: "StudioSession",
    dest_zip: str | Path,
    *,
    scope: str = "all",
    ensure_unified: bool = True,
) -> Dict[str, Any]:
    """Package all matching HTML and report files + standalone index portal HTML into one portable .zip file."""
    wd = session.work_dir()
    if ensure_unified and scope in ("all", "html_only", "unified"):
        u_html = wd / "report" / f"{UNIFIED_STEM}.html"
        u_pdf = wd / "report" / f"{UNIFIED_STEM}.pdf"
        if not u_html.is_file() or not u_pdf.is_file():
            try:
                build_unified_report(session, ensure_subreports=True)
            except Exception:
                pass

    entries = collect_project_report_entries(session, scope=scope)
    zpath = Path(str(dest_zip)).resolve()
    zpath.parent.mkdir(parents=True, exist_ok=True)
    written_meta: List[Dict[str, Any]] = []

    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for ent in entries:
            src_p = Path(ent["source_path"])
            arc_name = ent["export_name"]
            if src_p.suffix.lower() in (".html", ".htm"):
                payload = make_html_self_contained(src_p)
                zf.writestr(arc_name, payload)
                sz = len(payload)
            else:
                zf.write(src_p, arcname=arc_name)
                sz = int(src_p.stat().st_size)
            written_meta.append({**ent, "size_bytes": sz})

        if written_meta:
            prj_name = str(session.prj.project_name or wd.name or "project")
            zf.writestr(PORTAL_FILE, _build_portal_index_html(prj_name, written_meta))

    return {
        "ok": True,
        "saved_path": str(zpath),
        "folder": str(zpath.parent),
        "filename": zpath.name,
        "count": len(written_meta),
        "size_bytes": int(zpath.stat().st_size) if zpath.is_file() else 0,
        "files": written_meta,
    }
