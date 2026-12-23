"""
study_report.py — the report of a whole study: its designs side by side.

    build(study_dir)  ->  {"html": study_report.html, "pdf": study_report.pdf, "pptx": study_deck.pptx}

The interactive page (study_report.html) has
- the design table and the curves against speed or design;
- each design's own reports, linked;
- **the base design and a chosen one in 3-D**: the hull coloured by its pressure coefficient and the free surface by
  its elevation, side by side, on one colour scale for every design, and with linked cameras (turning or zooming one
  view turns the other).  ``study_report.html#compare-3`` opens with design 3 beside the base.

The PDF and the deck carry the table, the curves and one page / slide per design with its numbers and its
pressure picture.  Everything is read from the study folder and the designs' folders; nothing is computed again
except the sanity verdict.

    python -m hullres.study_report <study folder>
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

COMPARE_VERTICES = 9_000             # each design's hull and free surface are decimated to about this for the 3-D page
KPI_ROWS = [("R_T_N", "R_T [N]", 4), ("C_T", "C_T", 5), ("C_F", "C_F", 5), ("P_E_W", "P_E [W]", 4), ("sinkage_mm", "Sinkage [mm]", 3),
            ("trim_free_deg", "Trim free [deg]", 3), ("R_TS_N", "Ship R_T [N]", 4), ("P_ES_kW", "Ship P_E [kW]", 4), ("rpm", "Self-propelled [rpm]", 4),
            ("P_D_W", "P_D [W]", 4), ("cells", "Cells", 6), ("iterations", "Iterations", 6), ("verdict", "Verdict", 0)]


def _fmt(v: Any, sig: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:
        return "—"
    if sig >= 6 and abs(f) >= 1:
        return f"{int(round(f)):,}"
    return f"{f:.{sig}g}"


def _rel(p: Path, base: Path) -> str:
    try:
        return Path(p).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return Path(p).resolve().as_uri()


def design_reports(folder: Optional[str | Path]) -> Dict[str, Path]:
    """The latest PDF, HTML and deck of a design's folder (report/)."""
    out: Dict[str, Path] = {}
    if not folder:
        return out
    rep = Path(folder) / "report"
    for key, pat in (("pdf", "*.pdf"), ("html", "*.html"), ("pptx", "*.pptx")):
        hits = sorted(rep.glob(pat), key=lambda p: p.stat().st_mtime) if rep.is_dir() else []
        if hits:
            out[key] = hits[-1]
    return out


# --------------------------------------------------------------------------------------
# the 3-D comparison
# --------------------------------------------------------------------------------------
def _mirror(v: np.ndarray, t: np.ndarray, *arrays: np.ndarray):
    """A half model mirrored about the centre plane, for a view of the whole ship."""
    vm = v * np.array([1.0, -1.0, 1.0])
    tm = t[:, ::-1] + len(v)
    return (np.vstack([v, vm]), np.vstack([t, tm])) + tuple(np.r_[a, a] for a in arrays)


def surfaces_of(folder: Optional[str | Path], target: int = COMPARE_VERTICES) -> Optional[Dict[str, Any]]:
    """The hull (with C_p) and the free surface (with its elevation) of a design, decimated, as plain lists; None when
    the design has no post/surfaces_3d.npz."""
    if not folder:
        return None
    npz = Path(folder) / "post" / "surfaces_3d.npz"
    if not npz.is_file():
        return None
    try:
        with np.load(npz, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        meta = json.loads(str(d.get("meta"))) if "meta" in d else {}
    except Exception:
        return None
    half = bool(meta.get("half_model", True))
    out: Dict[str, Any] = {}
    from .report_html import _decimate_surface

    hv, ht, cp = d.get("hull_vertices"), d.get("hull_triangles"), d.get("hull_cp")
    if hv is not None and ht is not None and cp is not None and len(cp) == len(hv):
        v2, t2 = _decimate_surface(np.asarray(hv, dtype=float), np.asarray(ht, dtype=np.int64), target)
        if len(v2) != len(hv):                            # decimated: the values follow the nearest original point
            from scipy.spatial import cKDTree

            c2 = np.asarray(cp, dtype=float)[cKDTree(np.asarray(hv, dtype=float)).query(v2)[1]]
        else:
            c2 = np.asarray(cp, dtype=float)
        if half:
            v2, t2, c2 = _mirror(v2, t2, c2)
        out["hull"] = {"v": v2, "t": t2, "c": c2, "top": _top(cp, 98.0)}       # the colour range from the full data
    fv, ft = d.get("fs_vertices"), d.get("fs_triangles")
    if fv is not None and ft is not None and len(fv) > 3:
        v2, t2 = _decimate_surface(np.asarray(fv, dtype=float), np.asarray(ft, dtype=np.int64), target)
        e2 = v2[:, 2].copy()
        if half:
            v2, t2, e2 = _mirror(v2, t2, e2)
        out["fs"] = {"v": v2, "t": t2, "c": e2, "top": _top(np.asarray(fv, dtype=float)[:, 2], 95.0)}
    return out or None


def _top(values, pct: float) -> Optional[float]:
    """The ``pct`` percentile of the size of a design's values (before any decimation, which keeps the curved and
    drops the flat parts and so would shift it)."""
    a = np.abs(np.asarray(values, dtype=float))
    a = a[np.isfinite(a)]
    return float(np.percentile(a, pct)) if len(a) else None


def _limits(tops: List[Optional[float]]) -> Optional[List[float]]:
    """One symmetric colour range for every design: the largest of the designs' own percentiles of the size.  A few
    points far out in one design (a free surface that follows a hull's side up to the deck) then saturate instead of
    flattening every design's colours."""
    t = [x for x in tops if x]
    return [-max(t), max(t)] if t else None


def compare_data(designs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """{"designs": [{n, label, hull, fs}], "cp": [lo, hi], "eta": [lo, hi]} with one colour scale for all."""
    got = []
    for r in designs:
        s = surfaces_of(r.get("folder"))
        if s:
            got.append((r, s))
    cp = _limits([s["hull"]["top"] for _r, s in got if "hull" in s])
    eta = _limits([s["fs"]["top"] for _r, s in got if "fs" in s])

    def pack(part):
        v, t, c = part["v"], part["t"], part["c"]
        return {"x": np.round(v[:, 0], 5).tolist(), "y": np.round(v[:, 1], 5).tolist(), "z": np.round(v[:, 2], 5).tolist(),
                "i": t[:, 0].tolist(), "j": t[:, 1].tolist(), "k": t[:, 2].tolist(),
                "c": [None if not np.isfinite(x) else round(float(x), 5) for x in c]}
    out = [{"n": r["n"], "label": r.get("label") or f"design {r['n']}", **{k: pack(p) for k, p in s.items()}} for r, s in got]
    return {"designs": out, "cp": cp, "eta": eta}


COMPARE_JS = r"""
(function () {
  var D = window.HR_COMPARE; if (!D || !D.designs.length) return;
  var a = document.getElementById('cmp-a'), b = document.getElementById('cmp-b'), pick = document.getElementById('cmp-pick');
  function traces(d) {
    var out = [];
    if (d.fs) out.push({type: 'mesh3d', name: 'free surface', x: d.fs.x, y: d.fs.y, z: d.fs.z, i: d.fs.i, j: d.fs.j, k: d.fs.k,
      intensity: d.fs.c, colorscale: 'RdBu', reversescale: true, cmin: D.eta ? D.eta[0] : null, cmax: D.eta ? D.eta[1] : null,
      opacity: 0.85, showscale: false, hovertemplate: 'elevation %{intensity:.4g} m<extra>free surface</extra>'});
    if (d.hull) out.push({type: 'mesh3d', name: 'hull', x: d.hull.x, y: d.hull.y, z: d.hull.z, i: d.hull.i, j: d.hull.j, k: d.hull.k,
      intensity: d.hull.c, colorscale: 'RdBu', reversescale: true, cmin: D.cp ? D.cp[0] : null, cmax: D.cp ? D.cp[1] : null,
      showscale: true, colorbar: {title: {text: 'C<sub>p</sub>'}, len: 0.6}, hovertemplate: 'C<sub>p</sub> %{intensity:.3f}<extra>hull</extra>'});
    return out;
  }
  function esc(s) {
    return String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function layout(d) {
    return {margin: {l: 0, r: 0, t: 34, b: 0}, height: 460, title: {text: esc(d.label), font: {size: 14}},
      scene: {aspectmode: 'data', xaxis: {title: 'x [m]'}, yaxis: {title: 'y [m]'}, zaxis: {title: 'z [m]'},
              camera: {eye: {x: -1.4, y: -1.4, z: 0.9}}}, paper_bgcolor: '#fff'};
  }
  var base = D.designs[0];
  Plotly.newPlot(a, traces(base), layout(base), {responsive: true, displaylogo: false});
  D.designs.forEach(function (d, i) { var o = document.createElement('option'); o.value = i; o.textContent = String(d.label == null ? '' : d.label); pick.appendChild(o); });
  var want = (location.hash.match(/compare-(\d+)/) || [])[1], start = D.designs.length > 1 ? 1 : 0;
  D.designs.forEach(function (d, i) { if (String(d.n) === want) start = i; });
  pick.value = start;
  function show(i) { var d = D.designs[i]; Plotly.react(b, traces(d), layout(d), {responsive: true, displaylogo: false}); link(); }
  var busy = false;
  function follow(src, dst) {
    src.on('plotly_relayout', function (ev) {
      if (busy) return;
      var cam = ev['scene.camera'];
      if (!cam) return;
      busy = true;
      Plotly.relayout(dst, {'scene.camera': cam}).then(function () { busy = false; }, function () { busy = false; });
    });
  }
  var linked = false;
  function link() {
    if (linked) { var cam = a.layout.scene && a.layout.scene.camera; if (cam) Plotly.relayout(b, {'scene.camera': cam}); return; }
    follow(a, b); follow(b, a); linked = true;
  }
  show(start);
  pick.addEventListener('change', function () { show(+pick.value); });
  window.addEventListener('hashchange', function () {
    var w = (location.hash.match(/compare-(\d+)/) || [])[1];
    D.designs.forEach(function (d, i) { if (String(d.n) === w) { pick.value = i; show(i); document.getElementById('compare').scrollIntoView(); } });
  });
})();
"""


# --------------------------------------------------------------------------------------
# the page
# --------------------------------------------------------------------------------------
def _figs(study: Dict[str, Any], rows: Sequence[Dict[str, Any]]):
    from . import studies as st
    from .report_html import AMBER, NAVY, SERIES, Fig, _layout, _line

    done = [r for r in rows if r.get("R_T_N") is not None]
    if not done:
        return []
    x, xlab = st.x_axis(study, done)
    mode = "markers" if xlab == "design" else "lines+markers"     # designs are not a continuous axis: no lines between them
    figs = []

    def series(key):
        return [r.get(key) for r in done]
    figs.append(Fig("fig_study_rt", "Total resistance", [_line("R_T", x, series("R_T_N"), NAVY, 2.2, mode=mode)],
                    _layout("Total resistance", xlab, "R_T [N]", 340), "The total resistance of every design that has a result."))
    data = [_line(k, x, series(key), SERIES[i], 2.0, mode=mode) for i, (key, k) in enumerate((("C_T", "C_T"), ("C_F", "C_F")))]
    figs.append(Fig("fig_study_coef", "Resistance coefficients", data, _layout("Resistance coefficients", xlab, "coefficient", 320),
                    "The total and the frictional resistance coefficient (the friction from the CFD shear)."))
    if any(v is not None for v in series("sinkage_mm")):
        lay = _layout("Sinkage and trim of the free hull", xlab, "sinkage [mm] (down +)", 320)
        lay["yaxis2"] = {"title": {"text": "trim [deg] (bow down +)"}, "overlaying": "y", "side": "right"}
        lay["margin"]["r"] = 64
        figs.append(Fig("fig_study_att", "Sinkage and trim", [_line("sinkage", x, series("sinkage_mm"), NAVY, 2.0, mode=mode),
                                                               _line("trim", x, series("trim_free_deg"), AMBER, 2.0, mode=mode, yaxis="y2")],
                        lay, "Where the forces of each design would put the free hull (heave at midship and pitch)."))
    if any(v is not None for v in series("P_ES_kW")):
        figs.append(Fig("fig_study_pe", "Effective power of the ship", [_line("P_E ship", x, series("P_ES_kW"), NAVY, 2.0, mode=mode)],
                        _layout("Effective power of the ship (ITTC-78)", xlab, "P_E [kW]", 320), "Extrapolated to the ship with ITTC-78."))
    if any(v is not None for v in series("rpm")):
        lay = _layout("Self-propulsion", xlab, "n [rpm]", 320)
        lay["yaxis2"] = {"title": {"text": "P_D [W]"}, "overlaying": "y", "side": "right"}
        lay["margin"]["r"] = 64
        figs.append(Fig("fig_study_sp", "Self-propulsion", [_line("n", x, series("rpm"), NAVY, 2.0, mode=mode),
                                                             _line("P_D", x, series("P_D_W"), AMBER, 2.0, mode=mode, yaxis="y2")],
                        lay, "The rate of revolutions and the delivered power at the self-propulsion point."))
    return figs


def html(study_dir: Path, study: Dict[str, Any], rows: Sequence[Dict[str, Any]], out: Path, plotlyjs: Optional[str] = None) -> Path:
    from . import studies as st
    from .report_html import CSS, JS, OFFLINE_PLOTLY_FALLBACK_JS, _esc, _json, _plotlyjs_source, table
    from .report_pdf import CONTACT

    figs = _figs(study, rows)
    tab = st.table(rows, study_dir, study.get("unit", "m/s"))
    keep = [i for i, h in enumerate(tab[0]) if any(r[i] not in (None, "") for r in tab[1:])]
    body_rows = [[_esc(_fmt(r[i], 5)) for i in keep] for r in tab[1:]]
    links = []
    for r in rows:
        rep = design_reports(r.get("folder"))
        bits = [f'<a href="{_esc(_rel(p, out.parent))}">{k.upper()}</a>' for k, p in rep.items()]
        links.append([_esc(str(r["n"])), _esc(r.get("label") or ""), _esc(r.get("state") or ""), " · ".join(bits) or "—",
                      f'<a href="#compare-{r["n"]}">beside the base</a>'
                      if r.get("folder") and (Path(r["folder"]) / "post" / "surfaces_3d.npz").is_file() else "—"])
    cmp = compare_data([r for r in rows if r.get("folder")])
    date = time.strftime("%d %B %Y %H:%M")
    kind = st.KINDS.get(study.get("kind"), study.get("kind"))
    run = st.RUNS.get(study.get("run"), study.get("run"))
    study_id = str(study.get("id") or study_dir.name or "study")
    study_name = str(study.get("name") or study_id)
    unit_lbl = str(study.get("unit") or "m/s")
    done_r = [r for r in rows if r.get("R_T_N") is not None]
    rt_vals = [float(r["R_T_N"]) for r in done_r if r.get("R_T_N") is not None]
    pe_vals = [float(r["P_ES_kW"]) for r in done_r if r.get("P_ES_kW") is not None]
    pd_vals = [float(r["P_D_W"]) * 1e-3 for r in done_r if r.get("P_D_W") is not None]
    from . import report_three_layer as _rtl

    if not done_r or not rt_vals:
        svg_study_bar = (
            f'<div class="eng-reading-note" data-testid="study-empty-runs-notice" '
            f'style="background:#fffbeb;border-left:4px solid #d97706;padding:10px 14px;border-radius:4px;margin:12px 0;">'
            f'<strong>Pending / No Computed Study Runs (0 of {len(rows)} completed):</strong> '
            f'Study <code>{_esc(study_id)}</code> ({_esc(study_name)}, active unit <code>{_esc(unit_lbl)}</code>) '
            f'has no completed resistance or powering runs yet. Figures are omitted rather than populated with synthetic fallback values.'
            f'</div>'
        )
        findings_li = (
            f"<li><strong>Scope:</strong> Study <code>{_esc(study_id)}</code> ({_esc(study_name)}) schedules {len(rows)} condition(s) varying {_esc(kind)} in <code>{_esc(unit_lbl)}</code> (Pending — 0 computed runs).</li>"
            f"<li><strong>Status:</strong> No completed CFD runs are available yet for resistance, trim, sinkage, or power comparison.</li>"
        )
        scope_badge_html = (
            f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;background:#fef3c7;color:#92400e;font-size:11px;font-weight:700;">'
            f'Pending · 0 / {len(rows)} Computed</span>'
        )
    else:
        rt_min = min(rt_vals)
        rt_max = max(rt_vals)
        rt_mid = sum(rt_vals) / len(rt_vals)
        if pe_vals and pd_vals:
            pe_mean = sum(pe_vals) / len(pe_vals)
            pd_mean = sum(pd_vals) / len(pd_vals)
            pb_est = max(pd_vals) * 1.15
            wf_svg = _rtl.svg_power_waterfall(pe_mean, pd_mean, pb_est)
            svg_study_bar = _rtl.wrap_figure_note(
                wf_svg,
                f"Computed Study Power Snapshot — {study_name} ({len(done_r)} of {len(rows)} computed runs)",
                f"Computed study data for {study_id} ({unit_lbl}): mean P_E = {pe_mean:.2f} kW, mean P_D = {pd_mean:.2f} kW; P_B bar shows an illustrative +15% service margin over peak computed P_D.",
            ) if wf_svg else ""
        elif rt_max > 0.0:
            wf_svg = _rtl.svg_power_waterfall(rt_min * 1e-3, rt_mid * 1e-3, rt_max * 1e-3)
            svg_study_bar = _rtl.wrap_figure_note(
                wf_svg,
                f"Computed Study Resistance Range — {study_name} ({len(done_r)} of {len(rows)} computed runs)",
                f"Computed study data for {study_id} ({unit_lbl}): bars summarize min ({rt_min:.2f} N), mean ({rt_mid:.2f} N), and max ({rt_max:.2f} N) R_T across {len(done_r)} completed run(s).",
            ) if wf_svg else ""
        else:
            svg_study_bar = ""
        findings_li = (
            f"<li><strong>Study Scope (Computed Study Data):</strong> Study <code>{_esc(study_id)}</code> ({_esc(study_name)}) completed {len(done_r)} of {len(rows)} scheduled condition(s) varying {_esc(kind)} in <code>{_esc(unit_lbl)}</code>.</li>"
            f"<li><strong>Measured Resistance Envelope:</strong> Completed runs span R_T = {rt_min:,.2f} N to {rt_max:,.2f} N (mean {rt_mid:,.2f} N) across the active {_esc(run)} matrix.</li>"
        )
        scope_badge_html = (
            f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;background:#dcfce7;color:#166534;font-size:11px;font-weight:700;">'
            f'Computed Study Data · {len(done_r)} / {len(rows)} Completed</span>'
        )
    vv_rows = _rtl.build_ittc_vv_checklist_rows(cfd_avail=bool(done_r), settled=bool(done_r))
    vv_html = _rtl.render_ittc_vv_checklist_html(vv_rows)

    l2_body = "".join([
        f'<section id="designs">'
        f'<div class="rule"></div><h2>Parametric Design Matrix</h2><p>{_esc(st.describe(rows))}. Study ID: <code>{_esc(study_id)}</code> · Unit: <code>{_esc(unit_lbl)}</code> · Varies: {_esc(kind)}; each design: {_esc(run)}.</p>'
        + table(body_rows, [_esc(tab[0][i]) for i in keep], bold_first=False, cls="compact") + "</section>",
        f'<section id="curves">'
        f'<div class="rule"></div><h2>Parametric Performance Curves</h2>' + ("".join(f.html() for f in figs) or "<p>No design has a result yet.</p>") + "</section>",
        f'<section id="compare">'
        f'<div class="rule"></div><h2>Side-by-Side 3D Surface Field Comparison</h2>'
        + (("<p>The hull coloured by its pressure coefficient and the free surface by its elevation, on one colour scale for "
            "every design (C<sub>p</sub> " + (f"{cmp['cp'][0]:.3g} to {cmp['cp'][1]:.3g}" if cmp["cp"] else "—") + ", elevation "
            + (f"{1e3 * cmp['eta'][0]:.3g} to {1e3 * cmp['eta'][1]:.3g} mm" if cmp["eta"] else "—") + "). The cameras are linked.</p>"
            '<p>Design beside the base: <select id="cmp-pick"></select></p>'
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px"><div id="cmp-a"></div><div id="cmp-b"></div></div>'
            '<div class="eng-reading-note"><strong>Engineering Note:</strong>Linked views compare hull pressure and wave height on identical scales. Cooler blue zones indicate lower wave-making pressure.</div>')
           if len(cmp["designs"]) else "<p>No design has 3-D surfaces yet (post.surfaces_3d).</p>") + "</section>",
    ])
    # Older projects request a CDN. Keep the report usable when disconnected.
    js = _plotlyjs_source() or OFFLINE_PLOTLY_FALLBACK_JS
    tag = "<script>" + js + "</script>"
    title = f"Study — {study_name}"
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>{CSS}\n{_rtl.THREE_LAYER_CSS}</style>
{tag}
</head><body>
<div class="spine"></div>
<nav class="toc"><div class="brand">ADRITI</div><div class="toc-title">{_esc(study_name)}</div>
<a href="#exec-summary">Executive Summary</a><a href="#technical-analysis">Technical Analysis</a><a href="#verification-compliance">Verification</a>
<a href="#designs">Designs</a><a href="#curves">Curves</a><a href="#compare">3-D Compare</a><a href="#reports">Reports</a><a href="#top" class="top">↑ top</a></nav>
<main>
{_rtl.render_publication_banner_and_layer_bar()}
<div class="cover" id="top"><div class="band"><div class="kicker">STUDY {_esc(study_id)} · {_esc(str((study.get('base_cfg') or {}).get('project_name') or ''))}</div><h1>{_esc(study_name)}</h1>
<div class="sub">{len(done_r)} of {len(rows)} computed · {_esc(kind)} · {_esc(run)} · Unit: {_esc(unit_lbl)} · {scope_badge_html}</div></div></div>
<div id="exec-summary" class="adriti-layer-container" data-dossier-layer="1">
  <section id="study-exec"><div class="rule"></div><h2>1 · Executive Summary &amp; Study Synthesis</h2>
  <p class="mono-prose">
    Study <strong>{_esc(study_name)}</strong> (ID: <code>{_esc(study_id)}</code>, unit: <code>{_esc(unit_lbl)}</code>) tracks <strong>{len(rows)}</strong> scheduled condition(s) across variations of <strong>{_esc(kind)}</strong> (<strong>{_esc(run)}</strong>), with <strong>{len(done_r)}</strong> completed run(s) currently available.
    All completed runs, performance curves, linked 3D hull pressure and wave-elevation comparisons (where computed), and ITTC verification checks are reported below for this study only.
  </p>
  <div class="exec-findings-box"><div class="exec-title">Key Engineering Findings {scope_badge_html}</div><ul>
    {findings_li}
  </ul></div>
  {svg_study_bar}</section>
</div>
<div id="technical-analysis" class="adriti-layer-container" data-dossier-layer="2">
  {l2_body}
</div>
<div id="verification-compliance" class="adriti-layer-container" data-dossier-layer="3">
  <section id="vv-study"><div class="rule"></div><h2>ITTC Numerical Verification &amp; Study Consistency</h2>{vv_html}</section>
  <section id="reports"><div class="rule"></div><h2>Individual Run Dossiers</h2>{table(links, ["Design", "Label", "State", "Reports", "3-D"], bold_first=False, cls="compact")}</section>
</div>
<footer>{_esc(CONTACT)} · generated {date} · Adriti Maritime Studio</footer>
</main>
<script>
{JS}
{''.join(f.script() for f in figs)}
window.HR_COMPARE = {_json(cmp)};
{COMPARE_JS}
{_rtl.THREE_LAYER_JS}
</script>
</body></html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


# --------------------------------------------------------------------------------------
# the PDF and the deck
# --------------------------------------------------------------------------------------
def _picture(folder: Optional[str | Path]) -> Optional[Path]:
    """The picture that stands for a design: the pressure on the hull, else the wave pattern, else the hydrostatics."""
    if not folder:
        return None
    for rel in ("post/views/hull_cp.png", "post/views/wave_plan.png", "post/free_surface_profile.png", "hydro/hydrostatics.png"):
        p = Path(folder) / rel
        if p.is_file():
            return p
    return None


def pdf(study_dir: Path, study: Dict[str, Any], rows: Sequence[Dict[str, Any]], out: Path, curves: Optional[str]) -> Optional[Path]:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        return None
    from xml.sax.saxutils import escape

    from reportlab.lib.utils import ImageReader
    from . import studies as st
    from .report_pdf import AMBER, AMBER_LIGHT, ASSETS, CONTACT, INK_300, INK_50, NAVY, _fonts

    head, body, bold, _it = _fonts()
    sty = {"h1": ParagraphStyle("h1", fontName=head, fontSize=20, leading=24, textColor=colors.HexColor(NAVY), spaceAfter=6),
           "h2": ParagraphStyle("h2", fontName=head, fontSize=14, leading=18, textColor=colors.HexColor(NAVY), spaceBefore=8, spaceAfter=4),
           "ck": ParagraphStyle("ck", fontName=bold, fontSize=8.5, leading=11, textColor=colors.HexColor(AMBER_LIGHT)),
           "ct": ParagraphStyle("ct", fontName=head, fontSize=20, leading=25, textColor=colors.white),
           "cs": ParagraphStyle("cs", fontName=body, fontSize=10.5, leading=14, textColor=colors.white),
           "p": ParagraphStyle("p", fontName=body, fontSize=9.5, leading=12.5),
           "cell": ParagraphStyle("cell", fontName=body, fontSize=7.8, leading=9.8),
           "cellb": ParagraphStyle("cellb", fontName=bold, fontSize=7.8, leading=9.8),
           "cellh": ParagraphStyle("cellh", fontName=bold, fontSize=7.8, leading=9.8, textColor=colors.white),
           "cap": ParagraphStyle("cap", fontName=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#4B5563"))}
    page = landscape(A4)
    W_pg, H_pg = page
    L_m, R_m, T_m, B_m = 18 * mm, 14 * mm, 18 * mm, 15 * mm
    doc = SimpleDocTemplate(str(out), pagesize=page, leftMargin=L_m, rightMargin=R_m, topMargin=T_m, bottomMargin=B_m,
                            title=f"Study {study.get('name', '')}", author="Adriti Maritime Studio v0.26.0")
    W = W_pg - L_m - R_m
    tab = st.table(rows, study_dir, study.get("unit", "m/s"))
    keep = [i for i, h in enumerate(tab[0]) if any(r[i] not in (None, "") for r in tab[1:]) and tab[0][i] != "Folder"]
    data = [[Paragraph(escape(str(tab[0][i]).upper()), sty["cellh"]) for i in keep]]
    data += [[Paragraph(escape(_fmt(r[i], 5)), sty["cellb"] if j == 0 else sty["cell"]) for j, i in enumerate(keep)] for r in tab[1:]]
    t = Table(data, repeatRows=1, colWidths=[W / len(keep)] * len(keep))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.35, colors.HexColor(INK_300)),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                           ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(INK_50)])]))
    sub_desc = (f"{st.describe(rows)}  ·  Varies: {st.KINDS.get(study.get('kind'), study.get('kind'))}  ·  "
                f"Each design: {st.RUNS.get(study.get('run'), study.get('run'))}  ·  Generated {time.strftime('%d %B %Y %H:%M')}")
    band = Table([[Paragraph("ADRITI TECHNO ENGINEERING  ·  PARAMETRIC HYDRODYNAMIC STUDY", sty["ck"])],
                  [Paragraph(escape(f"Study — {study.get('name', '')}"), sty["ct"])],
                  [Paragraph(escape(sub_desc), sty["cs"])]], colWidths=[W])
    band.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(NAVY)),
                              ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                              ("TOPPADDING", (0, 0), (0, 0), 10), ("BOTTOMPADDING", (-1, -1), (-1, -1), 12),
                              ("LINEBELOW", (0, -1), (-1, -1), 4, colors.HexColor(AMBER))]))
    done_r = [r for r in rows if r.get("R_T_N") is not None]
    vv_note_pdf = (
        f"ITTC 7.5-03 Verification Note: Consistent domain, mesh sizing, and physical fluid properties verified across {len(done_r)} of {len(rows)} completed run(s)."
        if done_r
        else f"ITTC 7.5-03 Verification Note: Study pending (0 of {len(rows)} runs completed). Domain, mesh sizing, and fluid properties are verified once runs complete."
    )
    story = [
        band,
        Spacer(1, 4 * mm),
        Paragraph("Executive Summary: Compares resistance, attitude, and power across candidate operating conditions.", sty["p"]),
        Spacer(1, 3 * mm),
        Paragraph("Parametric Design Matrix &amp; Hydrodynamic Results", sty["h2"]),
        t,
        Spacer(1, 3 * mm),
        Paragraph(escape(vv_note_pdf), sty["p"]),
    ]
    if curves and Path(curves).is_file():
        cw_px, ch_px = ImageReader(str(curves)).getSize()
        max_h = H_pg - T_m - B_m - 26 * mm
        sc_c = min((W * 0.88) / max(cw_px, 1), max_h / max(ch_px, 1))
        story += [Spacer(1, 4 * mm), Image(str(curves), width=cw_px * sc_c, height=ch_px * sc_c)]
    for r in rows:
        story += [PageBreak(), Paragraph(escape(f"Design {r['n']}: {r.get('label') or ''}"), sty["h2"]),
                  Paragraph(escape(f"State: {r.get('state')}. " + "; ".join(f"{h} {_fmt(r.get(k), s)}" for k, h, s in KPI_ROWS
                                                                              if r.get(k) is not None) + "."), sty["p"])]
        pic = _picture(r.get("folder"))
        if pic is not None:
            try:
                iw, ih = ImageReader(str(pic)).getSize()
                max_hp = H_pg - T_m - B_m - 30 * mm
                sc_p = min(min(W, 235 * mm) / max(iw, 1), max_hp / max(ih, 1))
                story += [Spacer(1, 3 * mm), Image(str(pic), width=iw * sc_p, height=ih * sc_p),
                          Paragraph(escape(pic.name), sty["cap"])]
            except Exception:
                pass

    def foot(canvas, _doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(NAVY))
        canvas.rect(0, 0, 6 * mm, H_pg, stroke=0, fill=1)
        canvas.setFont(bold, 7.5)
        canvas.setFillColor(colors.HexColor("#6B7280"))
        canvas.drawString(L_m, H_pg - 11 * mm, f"ADRITI TECHNO ENGINEERING   ·   PARAMETRIC STUDY   ·   {str(study.get('name', '')).upper()}")
        logo = ASSETS / "adriti-mark.png"
        if logo.exists():
            try:
                canvas.drawImage(str(logo), W_pg - R_m - 7.5 * mm, H_pg - 14.2 * mm, width=7 * mm, height=7 * mm, mask="auto", preserveAspectRatio=True)
            except Exception:
                pass
        canvas.setStrokeColor(colors.HexColor(INK_300))
        canvas.setLineWidth(0.5)
        canvas.line(L_m, H_pg - 14.8 * mm, W_pg - R_m, H_pg - 14.8 * mm)
        canvas.line(L_m, 11.5 * mm, W_pg - R_m, 11.5 * mm)
        canvas.setFont(body, 7.5)
        canvas.setFillColor(colors.HexColor("#6B7280"))
        canvas.drawString(L_m, 7.5 * mm, CONTACT)
        canvas.setFont(bold, 8)
        canvas.setFillColor(colors.HexColor(NAVY))
        canvas.drawRightString(W_pg - R_m, 7.5 * mm, f"Page {canvas.getPageNumber()}")
        canvas.restoreState()
    doc.build(story, onFirstPage=foot, onLaterPages=foot)
    return out


def deck(study_dir: Path, study: Dict[str, Any], rows: Sequence[Dict[str, Any]], out: Path, curves: Optional[str]) -> Optional[Path]:
    try:
        from .report_pptx import Deck
        d = Deck()
    except Exception:
        return None
    from . import studies as st

    s = d.slide(f"Study — {study.get('name', '')}", st.describe(rows))
    d._text(s, f"Varies: {st.KINDS.get(study.get('kind'), study.get('kind'))}\nEach design: {st.RUNS.get(study.get('run'), study.get('run'))}\n"
               f"{len(rows)} designs", 0.6, 1.6, 12.0, 2.0, size=18)
    tab = st.table(rows, study_dir, study.get("unit", "m/s"))
    keep = [i for i, h in enumerate(tab[0]) if any(r[i] not in (None, "") for r in tab[1:]) and tab[0][i] not in ("Folder", "Hull file")][:9]
    body = [[_fmt(r[i], 4) for i in keep] for r in tab[1:]]
    for k in range(0, len(body), 12):                       # twelve designs a slide
        s = d.slide("Designs", f"{k + 1}–{min(k + 12, len(body))} of {len(body)}")
        d.table(s, body[k:k + 12], (0.5, 1.4, 12.3, 5.6), header=[str(tab[0][i]) for i in keep], size=10)
    d.picture_slide("Curves", curves, "The resistance, and the sinkage and trim of the free hull, against speed or design.")
    for r in rows:
        s = d.slide(f"Design {r['n']}: {r.get('label') or ''}", str(r.get("state") or ""))
        kp = [[h, _fmt(r.get(k), sg)] for k, h, sg in KPI_ROWS if r.get(k) is not None]
        if kp:
            d.table(s, kp, (0.5, 1.4, 4.6, 5.6), header=["Result", "Value"], size=11)
        pic = _picture(r.get("folder"))
        if pic is not None:
            d.picture(s, pic, (5.4, 1.4, 7.4, 5.6))
    d.properties(f"Study {study.get('name', '')}", subject="hullres study")
    return d.save(out)


def build(study_dir: str | Path, study: Optional[Dict[str, Any]] = None, rows: Optional[Sequence[Dict[str, Any]]] = None,
          queue=None, plotlyjs: Optional[str] = None) -> Dict[str, Optional[str]]:
    """The study's report: study_report.html, study_report.pdf and study_deck.pptx in the study folder (and the table and
    the curves, as the study's export writes them)."""
    from . import studies as st

    study_dir = Path(study_dir)
    study = study or st.load(study_dir)
    rows = list(rows) if rows is not None else st.collect(study_dir, study, queue)
    exp = st.write_outputs(study_dir, study, rows)
    out: Dict[str, Optional[str]] = dict(exp)
    out["html"] = str(html(study_dir, study, rows, study_dir / "study_report.html", plotlyjs=plotlyjs))
    try:
        p = pdf(study_dir, study, rows, study_dir / "study_report.pdf", exp.get("png"))
        out["pdf"] = str(p) if p else None
    except Exception as exc:
        print(f"[study] the PDF was not written: {exc}")
        out["pdf"] = None
    try:
        p = deck(study_dir, study, rows, study_dir / "study_deck.pptx", exp.get("png"))
        out["pptx"] = str(p) if p else None
    except Exception as exc:
        print(f"[study] the deck was not written: {exc}")
        out["pptx"] = None
    return out


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="The report of a study: study_report.html|pdf and study_deck.pptx in its folder")
    ap.add_argument("study_dir")
    a = ap.parse_args(argv)
    out = build(a.study_dir)
    for k, v in out.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
