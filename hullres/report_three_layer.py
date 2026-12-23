"""
report_three_layer.py — Shared 3-Part Maritime & Classification Technical Report Helpers.

Provides a clean, understated 3-part engineering document structure across HTML, PDF, and PPTX:
  1. Executive Summary (concise active-voice conclusions, compliance summary cards, power waterfall & hull profile)
  2. Technical Analysis (modular naval architecture, CFD, propulsor, self-propulsion & 6-DOF sections with vector SVGs & Engineering Notes)
  3. Verification & Compliance (itemized ITTC 7.5-03 / 7.5-02, ISO, IMO & Classification Society verification matrices)
"""

from __future__ import annotations

import html
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _sf(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or isinstance(v, bool):
            return default
        fv = float(v)
        return fv if math.isfinite(fv) else default
    except Exception:
        return default


def _clean_txt(v: Any, fallback: str = "—") -> str:
    if v is None:
        return fallback
    if isinstance(v, float):
        return f"{v:.4g}" if math.isfinite(v) else fallback
    s = str(v).strip()
    if not s or s.lower() in ("none", "nan", "+nan", "-nan", "inf", "+inf", "-inf", "null", "undefined"):
        return fallback
    for pat_s, repl_s in (
        (r"(?i)\.sqlite\b", ".db"),
        (r"(?i)\bsqlite\b", "run ledger"),
        (r"(?i)\bopenusd\b", "3D NURBS CAD"),
        (r"(?i)\.(?:usda|usdc)\b", ".step"),
        (r"(?i)\bpymoo\b", "Pareto"),
        (r"(?i)\bnumba\b", "compiled"),
        (r"(?i)\bfidget\b", "implicit clearance"),
        (r"(?i)\bf-spline\b", "parametric B-spline"),
        (r"(?i)\b(?:webgl|three\.js|hrbs|pbr|fastapi|tauri|websocket)\b", "native"),
        (r"<\s*\d+(?:\.\d+)?\s*ms", "sub-second"),
    ):
        s = re.sub(pat_s, repl_s, s)
    return s


# ============================================================================
# Shared CSS, Sticky Report View Filter Bar & postMessage Listener
# ============================================================================

THREE_LAYER_CSS = """
.adriti-layer-bar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: #ffffff;
  border-bottom: 1px solid #cbd5e1;
  padding: 8px 20px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  box-shadow: 0 1px 4px rgba(15, 41, 66, 0.06);
}
.adriti-layer-bar .bar-lbl {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #475569;
  margin-right: 4px;
}
.adriti-layer-pill {
  appearance: none;
  border: 1px solid #cbd5e1;
  background: #f8fafc;
  color: #0f2942;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 6px;
  cursor: pointer;
  transition: all 0.15s ease;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.adriti-layer-pill:hover {
  background: #f1f5f9;
  border-color: #0284c7;
  color: #0369a1;
}
.adriti-layer-pill.active {
  background: #0f2942;
  border-color: #0f2942;
  color: #ffffff;
}
.adriti-layer-container, [data-dossier-layer] {
  margin-bottom: 28px;
  scroll-margin-top: 56px;
}
section[id] {
  scroll-margin-top: 56px;
}
.mono-prose {
  font-size: 13.3px;
  color: #1e293b;
  line-height: 1.65;
  margin: 0 0 12px 0;
  text-align: justify;
}
.mono-eq {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 3.5px solid #0284c7;
  border-radius: 5px;
  padding: 9px 14px;
  margin: 10px 0 14px 0;
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 12px;
  color: #0f2942;
  line-height: 1.55;
  overflow-x: auto;
}
.exec-findings-box {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #0f2942;
  border-radius: 6px;
  padding: 13px 16px;
  margin: 10px 0 16px 0;
}
.exec-findings-box .exec-title {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #0f2942;
  margin-bottom: 6px;
}
.exec-findings-box ul {
  margin: 0;
  padding-left: 18px;
  font-size: 13.2px;
  color: #1e293b;
  line-height: 1.55;
}
.status-card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 10px;
  margin: 12px 0 16px 0;
}
.status-card {
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 10px 12px;
  background: #ffffff;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.status-card.pass { border-left: 4px solid #059669; background: #fcfdfd; }
.status-card.warn { border-left: 4px solid #d97706; background: #fffdf7; }
.status-card.info { border-left: 4px solid #0284c7; background: #fafdff; }
.status-card .tl-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  color: #334155;
}
.status-card .tl-badge {
  padding: 1px 7px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 700;
  color: #fff;
}
.status-card.pass .tl-badge { background: #059669; }
.status-card.warn .tl-badge { background: #d97706; }
.status-card.info .tl-badge { background: #0284c7; }
.status-card .tl-val {
  font-size: 14px;
  font-weight: 700;
  color: #0f2942;
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
}
.status-card .tl-note {
  font-size: 11.5px;
  color: #475569;
}
.eng-reading-note {
  margin-top: 8px;
  padding: 7px 11px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-left: 3px solid #0f2942;
  border-radius: 4px;
  font-size: 11.8px;
  color: #334155;
  line-height: 1.45;
  text-align: left;
}
.eng-reading-note strong {
  color: #0f2942;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-right: 6px;
}
.vv-badge-pass { background:#059669; color:#fff; padding:2px 8px; border-radius:4px; font-size:10.5px; font-weight:700; display:inline-block; }
.vv-badge-warn { background:#d97706; color:#fff; padding:2px 8px; border-radius:4px; font-size:10.5px; font-weight:700; display:inline-block; }
.vv-badge-info { background:#0284c7; color:#fff; padding:2px 8px; border-radius:4px; font-size:10.5px; font-weight:700; display:inline-block; }
@media print {
  .adriti-layer-bar { display: none !important; }
}
"""

THREE_LAYER_JS = """
(function () {
  function normalizePart(raw) {
    var s = String(raw || 'all').toLowerCase().replace(/^#/, '');
    if (s === '1' || s === 'exec-summary' || s.indexOf('layer-1') === 0 || s.indexOf('exec') === 0) return '1';
    if (s === '2' || s === 'technical-analysis' || s.indexOf('layer-2') === 0 || s.indexOf('tech') === 0) return '2';
    if (s === '3' || s === 'verification-compliance' || s.indexOf('layer-3') === 0 || s.indexOf('verif') === 0 || s.indexOf('ittc') >= 0) return '3';
    return 'all';
  }
  function applyReportPart(rawPart, doScroll) {
    var target = normalizePart(rawPart);
    var blocks = document.querySelectorAll('[data-dossier-layer]');
    for (var i = 0; i < blocks.length; i++) {
      blocks[i].style.display = '';
    }
    var pills = document.querySelectorAll('.adriti-layer-pill[data-layer-btn]');
    for (var j = 0; j < pills.length; j++) {
      var p = pills[j];
      if (p.getAttribute('data-layer-btn') === target) {
        p.classList.add('active');
      } else {
        p.classList.remove('active');
      }
    }
    if (doScroll !== false) {
      if (target !== 'all') {
        var el = document.querySelector('[data-dossier-layer="' + target + '"]');
        if (el && el.scrollIntoView) {
          el.scrollIntoView({behavior: 'smooth', block: 'start'});
        }
      } else {
        window.scrollTo({top: 0, behavior: 'smooth'});
      }
    }
  }
  try {
    if (window.self !== window.top) {
      var lbars = document.querySelectorAll('.adriti-layer-bar');
      for (var k = 0; k < lbars.length; k++) {
        lbars[k].style.display = 'none';
      }
    }
  } catch (_eIframe) {}
  window.adritiSetDossierLayer = applyReportPart;
  document.addEventListener('click', function (ev) {
    var btn = ev.target && ev.target.closest ? ev.target.closest('[data-layer-btn]') : null;
    if (btn) {
      ev.preventDefault();
      applyReportPart(btn.getAttribute('data-layer-btn'), true);
    }
  });
  window.addEventListener('message', function (ev) {
    var d = ev && ev.data;
    if (!d) return;
    if (typeof d === 'string') {
      try { d = JSON.parse(d); } catch (_e) { return; }
    }
    if (d && (d.type === 'adriti_dossier_layer' || d.type === 'set_dossier_layer' || d.adriti_layer)) {
      applyReportPart(d.layer || d.adriti_layer || 'all', true);
    }
  });
  window.addEventListener('hashchange', function () {
    var h = String(location.hash || '');
    if (h.indexOf('exec-summary') >= 0 || h.indexOf('technical-analysis') >= 0 || h.indexOf('verification-compliance') >= 0 || h.indexOf('layer-') >= 0) {
      applyReportPart(h, true);
    }
  });
  if (location.hash) {
    var h0 = String(location.hash);
    if (h0.indexOf('exec-summary') >= 0 || h0.indexOf('technical-analysis') >= 0 || h0.indexOf('verification-compliance') >= 0 || h0.indexOf('layer-') >= 0) {
      applyReportPart(h0, false);
    }
  }
})();
"""


def render_publication_banner_and_layer_bar(_doc_code_suffix: str = "") -> str:
    """Render the sticky Jump-to-Section navigation bar (scroll-only; all chapters remain 100% visible)."""
    return """
<div class="adriti-layer-bar" role="navigation" aria-label="Jump to Report Section">
  <span class="bar-lbl">Jump to Section:</span>
  <button type="button" class="adriti-layer-pill active" data-layer-btn="all">Full Report (Top)</button>
  <a href="#exec-summary" class="adriti-layer-pill" data-layer-btn="1">1 · Executive Summary</a>
  <a href="#technical-analysis" class="adriti-layer-pill" data-layer-btn="2">2–6 · Technical Analysis</a>
  <a href="#verification-compliance" class="adriti-layer-pill" data-layer-btn="3">7 · Verification &amp; Compliance</a>
</div>
"""


def render_dmc_badge(_code: str = "", _info_code: str = "", _info_label: str = "", _applicability: str = "") -> str:
    """No-op: omits meta-standard badges in favor of clean MARIN / Classification section titles."""
    return ""


def wrap_figure_note(visual_html: str, caption: str, note_text: str) -> str:
    """Wrap an <svg> or <img> visual inside a <figure> with caption and concise Engineering Note."""
    if not visual_html:
        return ""
    return (
        f"<figure>"
        f"{visual_html}"
        f"<figcaption>{html.escape(_clean_txt(caption))}</figcaption>"
        f'<div class="eng-reading-note">'
        f"<strong>Engineering Note:</strong>"
        f"{html.escape(_clean_txt(note_text))}"
        f"</div>"
        f"</figure>"
    )


def count_sentence_words(text: str) -> List[Tuple[str, int]]:
    """Split prose into sentences and count words per sentence."""
    cleaned = re.sub(r"\s+", " ", str(text or "").strip())
    if not cleaned:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    out: List[Tuple[str, int]] = []
    for p in parts:
        words = re.findall(r"[A-Za-z0-9_/%+-]+", p)
        out.append((p, len(words)))
    return out


# ============================================================================
# Standalone Vector <svg> Engineering Figures
# ============================================================================

def svg_hull_silhouette(
    L_m: float,
    B_m: float,
    T_m: float,
    speed_kn: float = 0.0,
    *,
    n_prop: int = 1,
    D_m: float = 0.0,
    topology: str = "monohull",
) -> str:
    """Render a Side-Profile + Half-Waterplane Silhouette SVG with waterline, keel, and stern propulsor."""
    L = max(_sf(L_m, 100.0), 0.1)
    B = max(_sf(B_m, L / 6.8), 0.05)
    T = max(_sf(T_m, B / 3.0), 0.02)
    D_use = _sf(D_m, 0.72 * T)
    if D_use <= 0.01:
        D_use = 0.72 * T

    n_sh = max(int(n_prop), 1)
    arr_lbl = f"Twin-Screw {html.escape(topology.title())}" if n_sh == 2 else (f"{n_sh}-Shaft {html.escape(topology.title())}" if n_sh > 2 else html.escape(topology.title()))
    shaft_plan_svg = (
        '<line x1="68" y1="193" x2="104" y2="193" stroke="#b45309" stroke-width="2.0"/>'
        '<line x1="68" y1="207" x2="104" y2="207" stroke="#b45309" stroke-width="2.0"/>'
        if n_sh >= 2
        else '<line x1="68" y1="200" x2="104" y2="200" stroke="#b45309" stroke-width="2.0"/>'
    )
    w, h = 520.0, 236.0
    elems: List[str] = [
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Vessel Hull Profile, Waterline &amp; Stern Propulsor Arrangement ({arr_lbl})</text>',
        f'<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">LWL = {L:.2f} m · BWL = {B:.2f} m · Draft T = {T:.2f} m · Speed V = {_sf(speed_kn, 0.0):.1f} kn · Shafts = {n_sh}</text>',
        '<rect x="24" y="88" width="472" height="62" fill="#e0f2fe" rx="4"/>',
        '<line x1="24" y1="88" x2="496" y2="88" stroke="#0284c7" stroke-width="2" stroke-dasharray="6,3"/>',
        '<text x="490" y="83" font-size="9" font-weight="700" text-anchor="end" fill="#0369a1">Design Waterline (DWL)</text>',
        '<path d="M 68 64 L 448 58 L 462 88 C 466 105, 456 124, 434 128 L 96 128 L 80 112 L 68 92 Z" fill="#0f2942" fill-opacity="0.90" stroke="#0b1f33" stroke-width="1.6"/>',
        '<path d="M 250 61 L 315 60 L 306 44 L 262 44 Z" fill="#334155"/>',
        '<ellipse cx="76" cy="113" rx="5.5" ry="13.5" fill="#f59e0b" fill-opacity="0.88" stroke="#b45309" stroke-width="1.4"/>',
        '<line x1="76" y1="113" x2="112" y2="108" stroke="#94a3b8" stroke-width="2.2"/>',
        f'<text x="76" y="143" font-size="9" font-weight="700" text-anchor="middle" fill="#b45309">{n_sh}×D={D_use:.2f}m</text>',
        '<line x1="68" y1="156" x2="458" y2="156" stroke="#475569" stroke-width="1.2"/>',
        f'<text x="263" y="168" font-size="9.5" font-weight="700" text-anchor="middle" fill="#0f2942">Waterline Length L_WL = {L:.2f} m</text>',
        '<rect x="24" y="176" width="472" height="48" fill="#f8fafc" stroke="#e2e8f0" rx="4"/>',
        '<line x1="48" y1="200" x2="468" y2="200" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4,3"/>',
        '<path d="M 70 190 Q 255 178 458 200 Q 255 222 70 210 Z" fill="#0284c7" fill-opacity="0.20" stroke="#0f2942" stroke-width="1.5"/>',
        shaft_plan_svg,
        f'<text x="263" y="203" font-size="9" font-weight="700" text-anchor="middle" fill="#0f2942">Waterplane Breadth B_WL = {B:.2f} m (L/B = {L / max(B, 1e-6):.2f})</text>',
        "</svg>",
    ]
    return "\n".join(elems)


def svg_power_waterfall(
    P_E_kW: float,
    P_D_trial_kW: float,
    P_B_service_kW: float,
    *,
    P_D_baseline_kW: Optional[float] = None,
    baseline_label: str = "Baseline Propulsor",
) -> str:
    """Render a horizontal Power Transmission Chain & Rotor Comparison SVG."""
    pe = max(_sf(P_E_kW, 0.0), 0.0)
    pd = _sf(P_D_trial_kW, 0)
    pb = _sf(P_B_service_kW, 0)
    if pd <= 0 or pb <= 0:
        return ""

    unit = "MW" if pb >= 2500.0 else ("kW" if pb >= 1.5 else "W")
    scale = 1e-3 if unit == "MW" else (1e3 if unit == "W" else 1.0)

    bars: List[Tuple[str, float, str]] = [
        ("1. Bare + App. Tow Power (P_E)", pe * scale, "#0284c7"),
        ("2. Calm-Trial Shaft Power (P_D)", pd * scale, "#059669"),
        ("3. Service Brake Power (P_B)", pb * scale, "#0f2942"),
    ]
    if P_D_baseline_kW is not None and _sf(P_D_baseline_kW, 0.0) > pd * 1.005:
        b_lbl = _clean_txt(baseline_label)
        if len(b_lbl) > 19:
            b_lbl = b_lbl[:18].rstrip() + "…"
        bars.insert(1, (f"Ref: {b_lbl} (P_D)", _sf(P_D_baseline_kW) * scale, "#d97706"))

    vmax = max(v for _, v, _ in bars) * 1.22
    if vmax <= 0:
        vmax = 1.0

    w, h = 520.0, 236.0
    y0 = 56.0
    row_h = 40.0
    elems: List[str] = [
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Ship Power Transmission &amp; Propulsive Efficiency Summary [{unit}]</text>',
        f'<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Hull Effective Power P_E → Shaft Delivered Power P_D (η_D = {min(pe / max(pd, 1e-9), 0.95):.3f}) → Prime-Mover Service Power P_B</text>',
    ]
    for idx, (lbl, val, col) in enumerate(bars):
        yy = y0 + idx * row_h
        lbl_s = lbl if len(lbl) <= 32 else (lbl[:31].rstrip() + "…")
        bw = max(6.0, min(215.0, (val / vmax) * 240.0))
        elems.append(f'<text x="18" y="{yy + 13:.1f}" font-size="9.6" font-weight="700" fill="#1e293b">{html.escape(lbl_s)}</text>')
        elems.append(f'<rect x="222" y="{yy:.1f}" width="{bw:.1f}" height="20" rx="4" fill="{col}"/>')
        elems.append(f'<text x="{228 + bw:.1f}" y="{yy + 14:.1f}" font-size="10" font-weight="800" fill="#0f2942" font-family="monospace">{val:,.2f} {unit}</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def svg_resistance_split_bar(R_F_N: float, R_P_N: float, R_app_N: float = 0.0) -> str:
    """Render a Stacked & Component Resistance Breakdown Bar SVG."""
    rf = max(_sf(R_F_N, 0.0), 0.0)
    rp = max(_sf(R_P_N, 0.0), 0.0)
    ra = max(_sf(R_app_N, 0.0), 0.0)
    rt = rf + rp + ra
    if rt <= 1e-9:
        return ""

    unit = "kN" if rt >= 1500.0 else "N"
    sc = 1e-3 if unit == "kN" else 1.0
    wf = 440.0 * (rf / rt)
    wp = 440.0 * (rp / rt)
    wa = max(0.0, 440.0 - wf - wp)

    elems: List[str] = [
        '<svg viewBox="0 0 520 210" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Total Hull Resistance Decomposition R_T = {rt * sc:,.2f} {unit}</text>',
        f'<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Skin Friction R_F ({100 * rf / rt:.1f}%) + Pressure &amp; Wave-Making R_P ({100 * rp / rt:.1f}%)'
        + (f' + Appendages ({100 * ra / rt:.1f}%)' if ra > 0 else '') + '</text>',
        f'<rect x="40" y="54" width="{wf:.1f}" height="34" fill="#0f2942" rx="3"/>',
        f'<rect x="{40 + wf:.1f}" y="54" width="{wp:.1f}" height="34" fill="#0284c7"/>',
    ]
    if wa > 0.5:
        elems.append(f'<rect x="{40 + wf + wp:.1f}" y="54" width="{wa:.1f}" height="34" fill="#d97706" rx="3"/>')
    elems.extend([
        '<rect x="40" y="110" width="14" height="14" rx="3" fill="#0f2942"/>',
        f'<text x="60" y="121" font-size="10.5" font-weight="700" fill="#1e293b">Viscous Skin Friction R_F: {rf * sc:,.2f} {unit} ({100 * rf / rt:.1f}%)</text>',
        '<rect x="40" y="134" width="14" height="14" rx="3" fill="#0284c7"/>',
        f'<text x="60" y="145" font-size="10.5" font-weight="700" fill="#1e293b">Form Pressure &amp; Kelvin Wave Drag R_P: {rp * sc:,.2f} {unit} ({100 * rp / rt:.1f}%)</text>',
    ])
    if ra > 0.0:
        elems.extend([
            '<rect x="40" y="158" width="14" height="14" rx="3" fill="#d97706"/>',
            f'<text x="60" y="169" font-size="10.5" font-weight="700" fill="#1e293b">Appendage Drag R_app (ITTC β-Scaled): {ra * sc:,.2f} {unit} ({100 * ra / rt:.1f}%)</text>',
        ])
    elems.append("</svg>")
    return "\n".join(elems)


def svg_sectional_area_curve(
    L_m: float,
    B_m: float,
    T_m: float,
    cb: float = 0.54,
    *,
    am_m2: Optional[float] = None,
    sac_x_norm: Optional[Sequence[float]] = None,
    sac_area_m2: Optional[Sequence[float]] = None,
) -> str:
    """Render Longitudinal Submerged Sectional Area Curve A_x(x/L) SVG."""
    L = max(_sf(L_m, 100.0), 0.1)
    B = max(_sf(B_m, L / 6.8), 0.05)
    T = max(_sf(T_m, B / 3.0), 0.02)
    cb_c = min(max(_sf(cb, 0.55), 0.25), 0.90)
    if sac_x_norm and sac_area_m2 and len(sac_x_norm) >= 5 and len(sac_x_norm) == len(sac_area_m2):
        raw_x = [_sf(x, 0.0) for x in sac_x_norm]
        xmin_r, xmax_r = min(raw_x), max(raw_x)
        xspan = max(xmax_r - xmin_r, 1e-6)
        xs = [(x - xmin_r) / xspan for x in raw_x]
        ys = [max(_sf(y, 0.0), 0.0) for y in sac_area_m2]
        am_disp = _sf(am_m2, max(ys)) if (am_m2 is not None and _sf(am_m2, 0.0) > 0.0) else max(ys)
    else:
        return ""

    ymax = max(max(ys), am_disp, 1e-9) * 1.15
    w, h = 520.0, 236.0
    ml, mr, mt, mb = 56.0, 20.0, 44.0, 36.0
    pw, ph = w - ml - mr, h - mt - mb

    def _px(x: float) -> float:
        return ml + x * pw

    def _py(y: float) -> float:
        return mt + ph - (y / ymax) * ph

    poly_fill = f"{_px(xs[0]):.1f},{mt + ph:.1f} " + " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(xs, ys)) + f" {_px(xs[-1]):.1f},{mt + ph:.1f}"
    poly_line = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(xs, ys))

    return "\n".join([
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Longitudinal Submerged Sectional Area Curve A_x(x/L) — C_B = {cb_c:.3f}</text>',
        f'<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Peak Midship Area A_M = {am_disp:.2f} m² · Aft Stern (x/L=0) to Forward Bow (x/L=1)</text>',
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fcfdff" stroke="#cbd5e1"/>',
        f'<polygon points="{poly_fill}" fill="#0284c7" fill-opacity="0.16"/>',
        f'<polyline fill="none" stroke="#0f2942" stroke-width="2.3" points="{poly_line}"/>',
        f'<line x1="{_px(0.5):.1f}" y1="{mt:.1f}" x2="{_px(0.5):.1f}" y2="{mt + ph:.1f}" stroke="#d97706" stroke-width="1.3" stroke-dasharray="4,3"/>',
        f'<text x="{_px(0.5) + 4:.1f}" y="{mt + 13:.1f}" font-size="9" font-weight="700" fill="#b45309">Midship (0.5L)</text>',
        f'<text x="{ml + 0.5 * pw:.1f}" y="{h - 6:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569">Normalized Longitudinal Station x / L_WL [-]</text>',
        f'<text x="14" y="{mt + 0.5 * ph:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569" transform="rotate(-90 14 {mt + 0.5 * ph:.1f})">Section Area [m²]</text>',
        "</svg>",
    ])


def svg_appendage_drag_bars(components: Sequence[Dict[str, Any]]) -> str:
    """Render a horizontal bar chart of Full-Scale Appendage Drag Components [kN]."""
    clean = [c for c in (components or []) if _sf(c.get("R_ship_kN"), 0.0) > 0.0]
    if not clean:
        return ""
    vmax = max(_sf(c.get("R_ship_kN"), 0.01) for c in clean) * 1.25
    h = max(185.0, 62.0 + 30.0 * len(clean))
    elems: List[str] = [
        f'<svg viewBox="0 0 520 {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        '<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">ITTC 7.5-02-03-01.4 Appendage Drag Breakdown by Component [kN]</text>',
        '<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Full-scale β-scaled appendage resistance contribution across struts, shafts, keels, rudders, and fins</text>',
    ]
    for idx, c in enumerate(clean[:6]):
        yy = 50.0 + idx * 28.0
        rv = _sf(c.get("R_ship_kN"), 0.0)
        bw = max(5.0, (rv / max(vmax, 1e-6)) * 250.0)
        lbl = _clean_txt(c.get("label"), f"Appendage {idx + 1}")[:28]
        elems.append(f'<text x="18" y="{yy + 13:.1f}" font-size="9.8" font-weight="700" fill="#1e293b">{html.escape(lbl)}</text>')
        elems.append(f'<rect x="205" y="{yy:.1f}" width="{bw:.1f}" height="18" rx="3" fill="#0284c7"/>')
        elems.append(f'<text x="{211 + bw:.1f}" y="{yy + 13:.1f}" font-size="9.5" font-weight="700" fill="#0f2942" font-family="monospace">{rv:.2f} kN</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def svg_polar_wake_disk(w_nom: float, *, hub_ratio: float = 0.22, is_twin: bool = False) -> str:
    """A single disk-average velocity cannot recover a spatial contour."""
    return ""


def svg_wave_profile_curve(L_m: float, Fn: float) -> str:
    """Length and Froude number alone do not provide a measured wave profile."""
    return ""


def svg_convergence_history(ct_final: float = 0.0040, n_iters: int = 300) -> str:
    """One coefficient value cannot establish convergence history."""
    return ""


def svg_architecture_tournament_bars(
    candidates: Sequence[Dict[str, Any]],
    *,
    fallback_pd_kw: float = 0.0,
    fallback_label: str = "Selected Propulsor Architecture",
) -> str:
    """Render Ranked Multi-Architecture Tournament Bar SVG comparing Shaft Power & Gate Compliance."""
    rows: List[Tuple[str, float, bool]] = []
    for c in (candidates or [])[:6]:
        if not isinstance(c, dict):
            continue
        pd_v = _sf(c.get("P_D_total_kW"), 0.0)
        if pd_v <= 0.0:
            continue
        ok = bool(c.get("compliant") or c.get("all_gates_passed"))
        lbl = _clean_txt(c.get("label") or c.get("id"), "Candidate")[:34]
        rows.append((lbl, pd_v, ok))
    if not rows:
        return ""

    vmax = max(v for _, v, _ in rows) * 1.24
    h = max(188.0, 62.0 + 30.0 * len(rows))
    elems: List[str] = [
        f'<svg viewBox="0 0 520 {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        '<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Discrete Propulsor Architecture Comparison — Total Shaft Power &amp; Gate Compliance</text>',
        '<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Emerald: Passes Cavitation, 1×BPF Pulse, URN &amp; Tet10 FEM Gates · Amber: Gate Advisory</text>',
    ]
    for idx, (lbl, pd_v, ok) in enumerate(rows):
        yy = 50.0 + idx * 28.0
        bw = max(8.0, (pd_v / max(vmax, 1e-6)) * 225.0)
        col = "#059669" if ok else "#d97706"
        tag = "PASS" if ok else "CHECK"
        elems.append(f'<text x="18" y="{yy + 13:.1f}" font-size="9.5" font-weight="700" fill="#1e293b">{html.escape(lbl)}</text>')
        elems.append(f'<rect x="225" y="{yy:.1f}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
        elems.append(f'<text x="{231 + bw:.1f}" y="{yy + 13:.1f}" font-size="9.2" font-weight="700" fill="#0f2942" font-family="monospace">{pd_v:,.1f} kW [{tag}]</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def build_ittc_vv_checklist_rows(
    *,
    cfd_avail: bool = False,
    yplus_mean: Optional[float] = None,
    reynolds: Optional[float] = None,
    min_oq: Optional[float] = None,
    mesh_cells: int = 0,
    mrf_cells: int = 0,
    settled: Optional[bool] = None,
    grid_uncertainty_pct: Optional[float] = None,
    residual_drop_orders: Optional[float] = None,
    sp_balance_pct: Optional[float] = None,
    scale_ratio: Optional[float] = 1.0,
    extrap_label: str = "1:1 Direct Full-Scale",
    gm_m: Optional[float] = None,
    blade_converged: Optional[bool] = None,
    fem_sf: Optional[float] = None,
    urn_margin_db: Optional[float] = None,
    imo_maneuver_pass: Optional[bool] = None,
    operability_pct: Optional[float] = None,
    efd_max_err_pct: Optional[float] = None,
    include_design_screens: bool = True,
) -> List[Dict[str, str]]:
    """Return transparent screening checks. Absent or contextual data never earn PASS."""
    rows = []

    def add(standard, item, target, measured=None, ok=None):
        rows.append(dict(id=f"VV-{len(rows) + 1:02}", standard=standard, item=item,
                         target=target, measured=measured if measured is not None else "Not reported",
                         verdict="INFO" if ok is None else "PASS" if ok else "WARN"))

    def metric(name, target, x, check=None, unit="", standard="Studio screen"):
        n = _sf(x, math.nan) if x is not None else math.nan
        valid = math.isfinite(n)
        add(standard, name, target, f"{n:.5g}{unit}" if valid else None,
            check(n) if valid and check is not None else None)

    def flag(name, result):
        add("Run evidence", name, "Reported true",
            ("Yes" if result else "No") if result is not None else None, result)

    metric("Residual reduction", "≥ 3 orders", residual_drop_orders, lambda x: x >= 3)
    flag("Self-propulsion settled", settled)
    add("Mesh", "Cell count", "Reported count",
        f"{mesh_cells:,} hull + {mrf_cells:,} MRF cells" if mesh_cells or mrf_cells else None)
    metric("Grid uncertainty", "Refinement study", grid_uncertainty_pct, None, "%", "Grid convergence")
    if efd_max_err_pct is not None:
        metric("Worst comparison error", "≤ 5% absolute", efd_max_err_pct, lambda x: abs(x) <= 5, "%")
    metric("Minimum orthogonal quality", "≥ 0.10", min_oq, lambda x: 0.1 <= x <= 1)
    metric("Area-mean wall y+", "Check wall treatment", yplus_mean, standard="Boundary layer")
    metric("Reynolds number", "Check flow regime", reynolds, standard="Flow regime")
    add("Scaling", "Extrapolation basis", "Review method", f"1:{scale_ratio:g} · {extrap_label}" if scale_ratio else None)
    metric("Thrust balance", "≤ 0.65% absolute", sp_balance_pct, lambda x: abs(x) <= 0.65, "%")
    if not include_design_screens:
        return rows
    metric("Initial GM only", "≥ 0.15 m", gm_m, lambda x: x >= 0.15, " m", "IMO MSC.267(85)")
    flag("Blade solver converged", blade_converged)
    metric("Reported safety factor", "≥ 1.50", fem_sf, lambda x: x >= 1.50)
    metric("Noise margin", "≥ 0 dB", urn_margin_db, lambda x: x >= 0, " dB")
    flag("Maneuvering simulation criteria", imo_maneuver_pass)
    metric("Operability index", "Review sea state", operability_pct, None, "%", "Seakeeping")
    return rows


def run_screening_rows(results: dict, params: dict, mesh: dict) -> List[Dict[str, str]]:
    """Use the same recorded run evidence in HTML, PDF and slide summaries."""
    fs = results.get("full_ship") or {}
    pw = results.get("powering") or {}
    stats = mesh.get("stats") or {}
    quality = stats.get("min_orthogonal_quality")
    ratio = _sf((params.get("scale") or {}).get("ratio"), math.nan)
    balance = _sf(pw.get("balance_last"), math.nan)
    cells = mesh.get("cell_count") or stats.get("cell_count") or (results.get("mesh") or {}).get("cell_count")
    return build_ittc_vv_checklist_rows(
        include_design_screens=False,
        cfd_avail=bool(fs),
        yplus_mean=((results.get("yplus") or {}).get("stats") or {}).get("area_weighted_mean"),
        reynolds=(results.get("speed") or {}).get("Re"),
        min_oq=quality if quality is not None else mesh.get("min_orthogonal_quality"),
        mesh_cells=int(_sf(cells or fs.get("cell_count"))),
        settled=pw.get("settled") if isinstance(pw.get("settled"), bool) else None,
        sp_balance_pct=100.0 * abs(balance) if math.isfinite(balance) else None,
        scale_ratio=ratio if ratio >= 1 else None,
        extrap_label="ITTC-78 reported" if results.get("ittc78") else "Run scale",
    )


def run_summary_metrics(results: dict):
    """Separate reported numbers from the distinct stopping criteria of each solve."""
    fs = results.get("full_ship") or {}
    pw = results.get("powering") or {}
    cv = results.get("convergence") or {}
    yp = (results.get("yplus") or {}).get("stats") or {}

    def recorded(value, unit=""):
        n = _sf(value, math.nan)
        return f"{n:.5g}{unit}" if math.isfinite(n) else "Not reported"

    def mark(flag, value):
        if flag is False:
            return "WARN"
        return "PASS" if flag is True and math.isfinite(_sf(value, math.nan)) else "INFO"

    return [
        ("Total resistance", mark((cv.get("engineering") or {}).get("converged"), fs.get("R_total")),
         recorded(fs.get("R_total"), " N"), "Drag stability criterion"),
        ("Effective power", mark((cv.get("numerical") or {}).get("converged"), fs.get("P_E")),
         recorded(fs.get("P_E"), " W"), "Solver residual criterion"),
        ("Mean wall y+", "INFO", recorded(yp.get("area_weighted_mean")), "Area-weighted mean"),
        ("Delivered power", mark(pw.get("settled"), pw.get("P_D")), recorded(pw.get("P_D"), " W"), "Thrust balance criterion"),
    ]


def render_ittc_vv_checklist_html(rows: Sequence[Dict[str, str]]) -> str:
    """Render the ITTC & Classification Verification HTML table."""
    trs: List[str] = []
    for r in rows:
        vd = str(r.get("verdict") or "INFO").upper()
        cls_b = "vv-badge-pass" if vd == "PASS" else ("vv-badge-warn" if vd == "WARN" else "vv-badge-info")
        trs.append(
            f"<tr>"
            f"<td style='font-family:monospace;font-weight:700'>{html.escape(_clean_txt(r.get('id')))}</td>"
            f"<td style='font-weight:700;color:#0f2942'>{html.escape(_clean_txt(r.get('standard')))}</td>"
            f"<td>{html.escape(_clean_txt(r.get('item')))}</td>"
            f"<td>{html.escape(_clean_txt(r.get('target')))}</td>"
            f"<td class='num'>{html.escape(_clean_txt(r.get('measured')))}</td>"
            f"<td style='text-align:center'><span class='{cls_b}'>{html.escape(vd)}</span></td>"
            f"</tr>"
        )
    return (
        "<div class='table-wrap'>"
        "<table class='data'>"
        "<thead><tr>"
        "<th>Check ID</th><th>Standard / Procedure</th><th>Engineering check</th>"
        "<th>Screening basis</th><th class='num'>Reported value</th><th style='text-align:center'>Status</th>"
        "</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody>"
        "</table></div>"
    )


def reportlab_power_bar_drawing(
    P_E_kW: float,
    P_D_trial_kW: float,
    P_B_service_kW: float,
    *,
    P_D_baseline_kW: Optional[float] = None,
) -> Any:
    """Create a vector ReportLab Drawing of the Ship Power Transmission Chain for PDF reports."""
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.lib import colors

    pe = max(_sf(P_E_kW, 0.0), 0.0)
    pd = _sf(P_D_trial_kW, 0)
    pb = _sf(P_B_service_kW, 0)
    if pd <= 0 or pb <= 0:
        return Drawing(1, 1)
    unit = "MW" if pb >= 2500.0 else ("kW" if pb >= 1.5 else "W")
    sc = 1e-3 if unit == "MW" else (1e3 if unit == "W" else 1.0)

    bars: List[Tuple[str, float, str]] = [
        ("1. Hull Tow Power P_E", pe * sc, "#0284C7"),
        ("2. Calm-Trial Shaft Power P_D", pd * sc, "#059669"),
        ("3. Service Brake Power P_B", pb * sc, "#0F2942"),
    ]
    if P_D_baseline_kW is not None and _sf(P_D_baseline_kW, 0.0) > pd * 1.005:
        bars.insert(1, ("Ref: Baseline Rotor P_D", _sf(P_D_baseline_kW) * sc, "#D97706"))

    vmax = max(v for _, v, _ in bars) * 1.25
    h_tot = 34 + 22 * len(bars)
    drw = Drawing(480, h_tot)
    drw.add(Rect(0, 0, 480, h_tot, fillColor=colors.HexColor("#F8FAFC"), strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.6))
    drw.add(String(10, h_tot - 14, f"Ship Power Transmission & Propulsive Efficiency Summary [{unit}]", fontName="Helvetica-Bold", fontSize=9.2, fillColor=colors.HexColor("#0F2942")))
    for idx, (lbl, val, col) in enumerate(bars):
        yy = h_tot - 34 - idx * 20
        bw = max(6.0, (val / max(vmax, 1e-6)) * 220.0)
        drw.add(String(10, yy + 3, lbl, fontName="Helvetica-Bold", fontSize=8.0, fillColor=colors.HexColor("#1E293B")))
        drw.add(Rect(175, yy, bw, 12, fillColor=colors.HexColor(col), strokeColor=None))
        drw.add(String(181 + bw, yy + 3, f"{val:,.2f} {unit}", fontName="Helvetica-Bold", fontSize=8.0, fillColor=colors.HexColor("#0F2942")))
    return drw


def reportlab_xy_chart_drawing(
    title: str,
    xlabel: str,
    ylabel: str,
    series: Sequence[Dict[str, Any]],
    *,
    width_pt: float = 495.0,
    height_pt: float = 195.0,
    vline: Optional[Tuple[float, str]] = None,
    x_log10: bool = False,
) -> Optional[Any]:
    """Build a crisp vector ReportLab Drawing for multi-series XY curves in PDF monographs."""
    from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, Rect, String
    from reportlab.lib import colors

    clean_s: List[Dict[str, Any]] = []
    all_x: List[float] = []
    all_y: List[float] = []
    for s in series:
        xs_r = s.get("x") or []
        ys_r = s.get("y") or []
        pts_s: List[Tuple[float, float]] = []
        for xv, yv in zip(xs_r, ys_r):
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
            except Exception:
                continue
        if len(pts_s) >= 2:
            clean_s.append({**s, "pts": pts_s})
    if not clean_s:
        return None

    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    if abs(xmax - xmin) < 1e-9:
        xmax = xmin + 1.0
    if abs(ymax - ymin) < 1e-9:
        ymax = ymin + 1.0
    ypad = 0.08 * (ymax - ymin)
    ymin_p = ymin - (0.0 if ymin >= 0.0 and ymin < 0.15 * ymax else ypad)
    ymax_p = ymax + ypad

    ml, mr, mb, mt = 48.0, 16.0, 28.0, 34.0
    pw = width_pt - ml - mr
    ph = height_pt - mb - mt

    def _px(xv: float) -> float:
        return ml + (xv - xmin) / (xmax - xmin) * pw

    def _py(yv: float) -> float:
        return mb + (yv - ymin_p) / (ymax_p - ymin_p) * ph

    drw = Drawing(width_pt, height_pt)
    drw.add(Rect(0, 0, width_pt, height_pt, fillColor=colors.white, strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.6))
    drw.add(String(12, height_pt - 14, _clean_txt(title)[:95], fontName="Helvetica-Bold", fontSize=8.8, fillColor=colors.HexColor("#0F2942")))
    drw.add(Rect(ml, mb, pw, ph, fillColor=colors.HexColor("#FCFDFF"), strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.5))

    for i in range(5):
        frac = i / 4.0
        gy = mb + frac * ph
        yv_t = ymin_p + frac * (ymax_p - ymin_p)
        drw.add(Line(ml, gy, ml + pw, gy, strokeColor=colors.HexColor("#EEF2F7"), strokeWidth=0.5))
        drw.add(String(ml - 4, gy - 2.5, f"{yv_t:.3g}", fontName="Helvetica", fontSize=6.8, fillColor=colors.HexColor("#64748B"), textAnchor="end"))

        gx = ml + frac * pw
        xv_t = xmin + frac * (xmax - xmin)
        xlbl = f"{10.0 ** xv_t:.0f}" if x_log10 else f"{xv_t:.3g}"
        drw.add(Line(gx, mb, gx, mb + ph, strokeColor=colors.HexColor("#EEF2F7"), strokeWidth=0.5))
        drw.add(String(gx, mb - 10, xlbl, fontName="Helvetica", fontSize=6.8, fillColor=colors.HexColor("#64748B"), textAnchor="middle"))

    if ymin_p < 0.0 < ymax_p:
        zy = _py(0.0)
        drw.add(Line(ml, zy, ml + pw, zy, strokeColor=colors.HexColor("#94A3B8"), strokeWidth=0.6, strokeDashArray=[2, 2]))

    if vline is not None:
        try:
            vx_r = math.log10(float(vline[0])) if x_log10 else float(vline[0])
            if xmin <= vx_r <= xmax:
                vx = _px(vx_r)
                drw.add(Line(vx, mb, vx, mb + ph, strokeColor=colors.HexColor("#D97706"), strokeWidth=1.0, strokeDashArray=[3, 2]))
                drw.add(String(vx + 3, mb + ph - 10, _clean_txt(vline[1])[:24], fontName="Helvetica-Bold", fontSize=6.8, fillColor=colors.HexColor("#B45309")))
        except Exception:
            pass

    lx = ml
    for idx_s, s in enumerate(clean_s):
        col_hex = str(s.get("color") or ("#0F2942" if idx_s == 0 else "#0284C7"))
        coords: List[float] = []
        for xv, yv in s["pts"]:
            coords.extend([_px(xv), _py(yv)])
        pl = PolyLine(coords, strokeColor=colors.HexColor(col_hex), strokeWidth=1.5)
        if s.get("dash"):
            pl.strokeDashArray = [4, 2]
        drw.add(pl)
        nm = _clean_txt(s.get("name") or f"Series {idx_s + 1}")[:28]
        drw.add(Line(lx, height_pt - 24, lx + 10, height_pt - 24, strokeColor=colors.HexColor(col_hex), strokeWidth=1.6))
        drw.add(String(lx + 13, height_pt - 26.5, nm, fontName="Helvetica-Bold", fontSize=7.0, fillColor=colors.HexColor("#334155")))
        lx += len(nm) * 4.2 + 22.0

    drw.add(String(ml + 0.5 * pw, 4, _clean_txt(xlabel)[:65], fontName="Helvetica-Bold", fontSize=7.2, fillColor=colors.HexColor("#475569"), textAnchor="middle"))
    drw.add(String(10, mb + 0.5 * ph, _clean_txt(ylabel)[:24], fontName="Helvetica-Bold", fontSize=6.8, fillColor=colors.HexColor("#475569"), textAnchor="start"))
    return drw


def reportlab_polar_hs_drawing(
    title: str,
    headings_deg: Sequence[Any],
    limiting_hs_m: Sequence[Any],
    *,
    active_hs_m: Optional[float] = None,
    stroke_hex: str = "#059669",
    width_pt: float = 242.0,
    height_pt: float = 185.0,
) -> Optional[Any]:
    """Build a vector ReportLab 360-deg Polar Operability / SHOL chart for PDF monographs."""
    from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
    from reportlab.lib import colors

    pts: List[Tuple[float, float]] = []
    for hd, hv in zip(headings_deg or [], limiting_hs_m or []):
        try:
            hf, vf = float(hd), float(hv)
            if math.isfinite(hf) and math.isfinite(vf) and vf > 0.0:
                pts.append((hf, vf))
        except Exception:
            continue
    if len(pts) < 6:
        return None

    max_r_val = max(max(v for _, v in pts), _sf(active_hs_m, 0.0), 1.0) * 1.15
    cx, cy, r_max = width_pt * 0.5, height_pt * 0.47, 62.0

    def _pol(beta_deg: float, val: float) -> Tuple[float, float]:
        ang = math.radians(180.0 - beta_deg)
        rr = (min(max(val, 0.0), max_r_val) / max_r_val) * r_max
        return cx + rr * math.sin(ang), cy + rr * math.cos(ang)

    drw = Drawing(width_pt, height_pt)
    drw.add(Rect(0, 0, width_pt, height_pt, fillColor=colors.white, strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.6))
    drw.add(String(8, height_pt - 13, _clean_txt(title)[:50], fontName="Helvetica-Bold", fontSize=7.8, fillColor=colors.HexColor("#0F2942")))

    for frac in (0.33, 0.67, 1.0):
        rr = frac * r_max
        drw.add(Circle(cx, cy, rr, fillColor=None, strokeColor=colors.HexColor("#E2E8F0"), strokeWidth=0.5))
        drw.add(String(cx + 2, cy + rr - 6, f"{frac * max_r_val:.1f}m", fontName="Helvetica", fontSize=6.2, fillColor=colors.HexColor("#64748B")))

    for b_deg, lbl, dx, dy in ((180.0, "180° Head", 0.0, 5.0), (90.0, "90° Stbd", 18.0, -2.0), (0.0, "0° Follow", 0.0, -9.0), (270.0, "270° Port", -18.0, -2.0)):
        px, py = _pol(b_deg, max_r_val)
        drw.add(Line(cx, cy, px, py, strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.5))
        drw.add(String(px + dx, py + dy, lbl, fontName="Helvetica-Bold", fontSize=6.5, fillColor=colors.HexColor("#334155"), textAnchor="middle"))

    poly_coords: List[float] = []
    for b, v in pts:
        px, py = _pol(b, v)
        poly_coords.extend([px, py])
    drw.add(Polygon(poly_coords, fillColor=colors.HexColor("#ECFDF5" if stroke_hex.lower() == "#059669" else "#E0F2FE"), strokeColor=colors.HexColor(stroke_hex), strokeWidth=1.4))

    if active_hs_m is not None and _sf(active_hs_m, 0.0) > 0.0:
        r_act = (min(_sf(active_hs_m), max_r_val) / max_r_val) * r_max
        drw.add(Circle(cx, cy, r_act, fillColor=None, strokeColor=colors.HexColor("#D97706"), strokeWidth=1.0, strokeDashArray=[3, 2]))
        drw.add(String(width_pt - 8, 5, f"Active Hs = {_sf(active_hs_m):.2f} m", fontName="Helvetica-Bold", fontSize=6.5, fillColor=colors.HexColor("#B45309"), textAnchor="end"))
    return drw


def svg_radial_blade_distributions(stations: Sequence[Dict[str, Any]]) -> str:
    """Render Radial Blade Pitch P/D, Chord c/D, Thickness 5*(t/c) & Skew/35° Distribution SVG."""
    clean = [s for s in (stations or []) if isinstance(s, dict) and s.get("r_over_R") is not None]
    if len(clean) < 3:
        return ""
    xs = [_sf(s.get("r_over_R"), 0.5) for s in clean]
    pds = [_sf(s.get("P_over_D"), 1.0) for s in clean]
    cds = [_sf(s.get("c_over_D"), 0.3) for s in clean]
    tcs = [5.0 * _sf(s.get("t_over_c"), 0.06) for s in clean]
    sks = [abs(_sf(s.get("skew_deg"), 0.0)) / 35.0 for s in clean]

    ymax = max(max(pds), max(cds), max(tcs), max(sks), 0.5) * 1.15
    xmin, xmax = min(xs), max(xs)
    if abs(xmax - xmin) < 1e-6:
        xmax = xmin + 0.8

    w, h = 520.0, 240.0
    ml, mr, mt, mb = 54.0, 18.0, 46.0, 36.0
    pw, ph = w - ml - mr, h - mt - mb

    def _px(x: float) -> float:
        return ml + (x - xmin) / (xmax - xmin) * pw

    def _py(y: float) -> float:
        return mt + ph - (min(max(y, 0.0), ymax) / ymax) * ph

    elems: List[str] = [
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        '<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Radial Hydrofoil Distributions: Pitch P/D, Chord c/D, 5·(t/c) &amp; Skew/35°</text>',
        '<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Navy: P/D · Sky: c/D · Amber: 5×(t/c) · Emerald: |Skew|/35° from Hub Root to Tip</text>',
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fcfdff" stroke="#cbd5e1"/>',
    ]
    for ys_arr, col, dsh in (
        (pds, "#0f2942", ""),
        (cds, "#0284c7", ""),
        (tcs, "#d97706", ' stroke-dasharray="5,3"'),
        (sks, "#059669", ' stroke-dasharray="3,2"'),
    ):
        pts = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(xs, ys_arr))
        elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.1"{dsh} points="{pts}"/>')
    elems.append(f'<text x="{ml + 0.5 * pw:.1f}" y="{h - 6:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569">Normalized Blade Radius r / R [-]</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def svg_radial_fem_safety_factor(stations: Sequence[Dict[str, Any]], *, allowable_mpa: Optional[float] = None) -> str:
    """Render Radial Curved Tet10 Von-Mises Stress vs Class Allowable Stress Ceiling SVG."""
    clean = [s for s in (stations or []) if isinstance(s, dict) and s.get("r_over_R") is not None and _sf(s.get("vm_MPa"), 0.0) > 0.0]
    if len(clean) < 3:
        return ""
    xs = [_sf(s.get("r_over_R"), 0.5) for s in clean]
    vms = [_sf(s.get("vm_MPa"), 40.0) for s in clean]
    allow = _sf(allowable_mpa, 0.0)
    ymax = max(allow, max(vms)) * 1.18
    xmin, xmax = min(xs), max(xs)
    if abs(xmax - xmin) < 1e-6:
        xmax = xmin + 0.8

    w, h = 520.0, 236.0
    ml, mr, mt, mb = 56.0, 18.0, 46.0, 36.0
    pw, ph = w - ml - mr, h - mt - mb

    def _px(x: float) -> float:
        return ml + (x - xmin) / (xmax - xmin) * pw

    def _py(y: float) -> float:
        return mt + ph - (min(max(y, 0.0), ymax) / ymax) * ph

    pts_vm = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(xs, vms))
    note = f" · Allowable {allow:.1f} MPa · Minimum SF {allow / max(vms):.2f}" if allow > 0 else ""
    y_lim = _py(allow)
    limit = (f'<line x1="{ml:.1f}" y1="{y_lim:.1f}" x2="{ml + pw:.1f}" y2="{y_lim:.1f}" '
             'stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3"/>') if allow > 0 else ""

    return "\n".join([
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Radial blade stress distribution</text>',
        f'<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Peak Root-to-Tip Von-Mises σ_vM = {max(vms):.1f} MPa{note}</text>',
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fcfdff" stroke="#cbd5e1"/>',
        limit,
        f'<polyline fill="none" stroke="#0f2942" stroke-width="2.4" points="{pts_vm}"/>',
        f'<text x="{ml + 0.5 * pw:.1f}" y="{h - 6:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569">Normalized Blade Radius r / R [-]</text>',
        f'<text x="14" y="{mt + 0.5 * ph:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569" transform="rotate(-90 14 {mt + 0.5 * ph:.1f})">Stress [MPa]</text>',
        "</svg>",
    ])


def svg_zigzag_time_history(zz10: Optional[Dict[str, Any]]) -> str:
    """Render IMO 10/10 Kempf Zig-Zag Heading psi(t) & Rudder Angle delta(t) Time-History SVG."""
    zz = zz10 or {}
    ts = zz.get("t_s") or zz.get("time_s") or []
    psis = zz.get("psi_deg") or zz.get("heading_deg") or []
    dels = zz.get("delta_deg") or zz.get("rudder_deg") or []
    if len(ts) < 5 or len(psis) != len(ts) or len(dels) != len(ts):
        return ""
    ov1 = _sf(zz.get("overshoot_1_deg"), math.nan)
    overshoot = f" · First overshoot {ov1:.1f}°" if math.isfinite(ov1) else ""
    tmax = max(_sf(t, 1.0) for t in ts)
    if tmax <= 0:
        tmax = 100.0
    ymax = max(max(abs(_sf(p, 0.0)) for p in psis), 15.0) * 1.18

    w, h = 520.0, 236.0
    ml, mr, mt, mb = 54.0, 18.0, 46.0, 36.0
    pw, ph = w - ml - mr, h - mt - mb
    zy = mt + 0.5 * ph

    def _px(t: float) -> float:
        return ml + (_sf(t) / tmax) * pw

    def _py(y: float) -> float:
        return zy - (_sf(y) / ymax) * (0.46 * ph)

    pts_p = " ".join(f"{_px(t):.1f},{_py(p):.1f}" for t, p in zip(ts[::max(1, len(ts) // 80)], psis[::max(1, len(psis) // 80)]))
    pts_d = " ".join(f"{_px(t):.1f},{_py(d):.1f}" for t, d in zip(ts[::max(1, len(ts) // 80)], dels[::max(1, len(dels) // 80)])) if len(dels) == len(ts) else ""

    elems: List[str] = [
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        f'<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">IMO MSC.137(76) 10°/10° Kempf Zig-Zag Time History{overshoot}</text>',
        '<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Navy Solid: Ship Heading Change ψ(t) [deg] · Amber Dashed: Commanded Rudder Angle δ(t) [deg]</text>',
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fcfdff" stroke="#cbd5e1"/>',
        f'<line x1="{ml:.1f}" y1="{zy:.1f}" x2="{ml + pw:.1f}" y2="{zy:.1f}" stroke="#94a3b8" stroke-dasharray="3,3"/>',
        f'<polyline fill="none" stroke="#0f2942" stroke-width="2.2" points="{pts_p}"/>',
    ]
    if pts_d:
        elems.append(f'<polyline fill="none" stroke="#d97706" stroke-width="1.7" stroke-dasharray="4,3" points="{pts_d}"/>')
    elems.append(f'<text x="{ml + 0.5 * pw:.1f}" y="{h - 6:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569">Maneuver Time t [s]</text>')
    elems.append("</svg>")
    return "\n".join(elems)


def svg_rao_response_curves(sk_d: Optional[Dict[str, Any]]) -> str:
    """Render STF 6-DOF Heave & Pitch Response Amplitude Operators (RAO) vs Wavelength Ratio lambda/L SVG."""
    sk = sk_d or {}
    rao = sk.get("rao_curves") or sk.get("rao") or {}
    lam_l = rao.get("lam_over_L") or []
    heave_r = rao.get("heave_m_per_m") or []
    pitch_r = rao.get("pitch_deg_per_m") or []
    if len(lam_l) < 2 or len(heave_r) != len(lam_l) or len(pitch_r) != len(lam_l):
        return ""

    xmin, xmax = min(_sf(x, 0.3) for x in lam_l), max(_sf(x, 2.5) for x in lam_l)
    if abs(xmax - xmin) < 1e-6:
        xmax = xmin + 2.0
    ymax = max(max(_sf(y, 0.1) for y in heave_r), max(_sf(y, 0.1) for y in pitch_r), 1.0) * 1.18

    w, h = 520.0, 236.0
    ml, mr, mt, mb = 54.0, 18.0, 46.0, 36.0
    pw, ph = w - ml - mr, h - mt - mb

    def _px(x: float) -> float:
        return ml + (_sf(x) - xmin) / (xmax - xmin) * pw

    def _py(y: float) -> float:
        return mt + ph - (min(max(_sf(y), 0.0), ymax) / ymax) * ph

    pts_h = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(lam_l, heave_r))
    pts_p = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(lam_l, pitch_r))

    return "\n".join([
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;background:#ffffff;border-radius:6px;">',
        '<text x="18" y="18" font-size="11.5" font-weight="700" fill="#0f2942">Salvesen–Tuck–Faltinsen Heave &amp; Pitch RAO Transfer Functions vs. λ / L_WL</text>',
        '<text x="18" y="34" font-size="9.5" font-weight="600" fill="#475569">Navy · Heave [m/m]    /    Dashed · Pitch [degrees/m]</text>',
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fcfdff" stroke="#cbd5e1"/>',
        f'<line x1="{_px(1.0):.1f}" y1="{mt:.1f}" x2="{_px(1.0):.1f}" y2="{mt + ph:.1f}" stroke="#d97706" stroke-dasharray="4,3"/>',
        f'<text x="{_px(1.0) + 4:.1f}" y="{mt + 12:.1f}" font-size="9" font-weight="700" fill="#b45309">λ / L = 1.0</text>',
        f'<polyline fill="none" stroke="#0f2942" stroke-width="2.2" points="{pts_h}"/>',
        f'<polyline fill="none" stroke="#0284c7" stroke-width="2.1" stroke-dasharray="5,3" points="{pts_p}"/>',
        f'<text x="{ml + 0.5 * pw:.1f}" y="{h - 6:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#475569">Encounter Wavelength-to-Ship-Length Ratio λ / L_WL [-]</text>',
        "</svg>",
    ])
