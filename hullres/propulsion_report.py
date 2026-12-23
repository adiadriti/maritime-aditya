"""
propulsion_report.py — the propulsion chapter of the reports: one source for the PDF, the HTML report and the deck.

``chapter(work)`` reads a run folder and returns its sections; each section is a title and a list of blocks:

    {"kind": "p", "text": ...}                                   a paragraph
    {"kind": "bullets", "items": [...], "numbered": bool}        a list
    {"kind": "table", "title": ..., "header": [...], "rows": [[...]], "widths": [relative widths]}
    {"kind": "figure", "path": ..., "caption": ...}
    {"kind": "callout", "label": ..., "text": ..., "tone": "navy" | "danger"}

What the chapter holds, as far as the run has it: the propellers on the hull (positions, hands, every clearance with its
requirement and source, a figure); how the propeller is modelled (the body-force disk, its loading, the open-water
curve); the self-propulsion procedure with the run's own numbers (the bare hull, F_D, the speed of advance, the rpm
loop); the point at model scale, per propeller and in total; the hull's forces with and without the propellers; the
ship's powering by ITTC-78 step by step; the propulsion factors against Holtrop's and the typical ranges; and the
propeller recommendation: its basis, the procedure, the decision matrix, the blade-area steps, the reasons for the
choice and how close it was, the same design on Holtrop's factors, Burrill's chart, the powers and margins, and what
is not assessed.  The words are built from the run's data and the coded rules only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

TYPICAL_SOURCE = "MAN, Basic principles of ship propulsion, table 2.02"


# ----------------------------------------------------------------------------------------------------------- helpers
def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) != float("inf") else None


def g(v, fmt: str = "{:.4g}") -> str:
    x = _f(v)
    return fmt.format(x) if x is not None else "—"


def _pw(x) -> str:
    x = _f(x)
    if x is None:
        return "—"
    return f"{x / 1e6:.4g} MW" if abs(x) >= 1e7 else (f"{x / 1e3:.4g} kW" if abs(x) >= 1e4 else f"{x:.4g} W")


def _fo(x) -> str:
    x = _f(x)
    if x is None:
        return "—"
    return f"{x / 1e3:.4g} kN" if abs(x) >= 1e4 else f"{x:.4g} N"


def _pct(x, digits: int = 1) -> str:
    x = _f(x)
    return "—" if x is None else f"{100 * x:+.{digits}f} %"


def _name(Z, AE) -> str:
    return f"B{int(Z)}-{100 * float(AE):.0f}" if Z is not None and AE is not None else "—"


def _p(text: str) -> Dict[str, Any]:
    return {"kind": "p", "text": text}


def _bul(items: List[str], numbered: bool = False) -> Dict[str, Any]:
    return {"kind": "bullets", "items": [i for i in items if i], "numbered": numbered}


def _tab(header: List[str], rows: List[List[Any]], widths: Optional[List[float]] = None, title: str = "") -> Dict[str, Any]:
    return {"kind": "table", "title": title, "header": header, "rows": [[str(c) for c in r] for r in rows], "widths": widths}


def _fig(path, caption: str, work: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    from .report_cover import resolve_figure_path

    p = resolve_figure_path(path, work)
    return {"kind": "figure", "path": str(p), "caption": caption} if p else None


def _call(label: str, text: str, tone: str = "navy") -> Dict[str, Any]:
    return {"kind": "callout", "label": label, "text": text, "tone": tone}


def _read_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else None
    except Exception:
        return None


def _report_file(path: Path) -> Dict[str, List[float]]:
    """A Fluent report file as columns by name."""
    cols: Dict[str, List[float]] = {}
    names: List[str] = []
    if not Path(path).is_file():
        return cols
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("(") and "Iteration" in s:
            names = [t.strip('"') for t in s.strip("()").split('" "')]
            names = [n.strip('"').strip() for n in names]
            cols = {n: [] for n in names}
            continue
        parts = s.split()
        if names and len(parts) == len(names):
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                continue
            for n, v in zip(names, vals):
                cols[n].append(v)
    return cols


# ------------------------------------------------------------------------------------------------------- the inputs
class Run:
    """What the chapter reads from a run folder."""

    def __init__(self, work, results: Optional[dict] = None, params: Optional[dict] = None, cfg: Optional[dict] = None):
        self.work = Path(work)
        self.results = results if results is not None else (_read_json(self.work / "post" / "resistance_results.json") or {})
        self.params = params if params is not None else (_read_json(self.work / "hydro" / "hull_params.json") or {})
        if cfg is None:
            try:
                import yaml

                cp = self.work / "config_run.yaml"
                cfg = yaml.safe_load(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
            except Exception:
                cfg = {}
        self.cfg = cfg or {}
        from . import scene_words

        self.design = scene_words.design_data(self.results) or _read_json(self.work / "post" / "propeller_design.json") or {}
        pw = self.results.get("powering") or {}
        if not pw.get("rpm"):
            pw = _read_json(self.work / "post" / "powering.json") or pw
        self.pw = pw if pw.get("rpm") is not None else {}
        self.ship = self.pw.get("ship") or {}
        self.pre = _read_json(self.work / "pre_run_propeller_design.json")
        from . import arrangement as arr_mod

        self.arr = arr_mod.from_params(self.params)
        self.N = int(self.pw.get("n_propellers") or self.design.get("n_propellers") or (self.arr.n_propellers if self.arr else 1))
        self.lam = float(((self.results.get("ittc78") or {}).get("scale")) or ((self.design.get("basis") or {}).get("scale")) or 1.0)
        self.out = self.work / "post" / "propulsion"

    @property
    def twin(self) -> bool:
        return self.N >= 2

    def open_water_name(self) -> str:
        dp = self.pw.get("disk_propeller") or {}
        if dp.get("Z") and dp.get("P_D"):                         # the propeller the program chose for the disk
            return f"Wageningen {_name(dp['Z'], dp.get('AE_A0'))}, P/D {g(dp.get('P_D'), '{:.4g}')}"
        ow = ((self.cfg.get("propeller") or {}).get("open_water")) or {}
        if str(ow.get("source") or "").lower() == "bseries" and ow.get("Z"):
            return f"Wageningen {_name(ow['Z'], ow.get('AE_A0'))}, P/D {g(ow.get('P_D'), '{:.4g}')}"
        return str(self.pw.get("open_water") or ow.get("source") or "the open-water curve given")


# ----------------------------------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figure_arrangement(run: Run) -> Optional[Path]:
    """Looking forward at the disk plane (the hull's section, the disks, their turning) and the stern in profile."""
    if run.arr is None:
        return None
    stl = run.work / "hydro" / "hull_cfd_frame_full.stl"
    try:
        import numpy as np
        import trimesh

        hull = trimesh.load(str(stl), force="mesh") if stl.is_file() else None
        plt = _plt()
        from matplotlib.patches import Circle, FancyArrowPatch

        from .features import _section_polys
    except Exception:
        return None
    disks = run.arr.disks
    d0 = disks[0]
    f = run.params.get("features") or {}
    z_keel = _f(f.get("z_keel"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
    # the section at the disk plane, looking forward (starboard on the right: +y)
    if hull is not None:
        for poly in _section_polys(hull, float(d0.x)):
            try:
                xs, ys = poly.exterior.xy
                a1.fill(xs, ys, color="#c9ced6", ec="#4b5563", lw=1.0, zorder=1)
            except Exception:
                pass
    ymax = max(abs(d.y) + 0.8 * d.diameter for d in disks)
    B2 = 0.5 * float((run.params.get("hydrostatics") or {}).get("BWL") or 2 * ymax)
    ymax = max(ymax, B2 * 1.08)
    for d in disks:
        a1.add_patch(Circle((d.y, d.z), d.radius, fill=True, fc="#f59e0b44", ec="#b45309", lw=1.6, zorder=3))
        a1.add_patch(Circle((d.y, d.z), 0.5 * d.hub_diameter, fill=True, fc="#b45309", ec="#7c2d12", lw=0.8, zorder=4))
        # the turning seen from aft is clockwise for a right-handed screw; looking forward (this view) it is anticlockwise
        sgn = 1.0 if str(d.hand).startswith("r") else -1.0
        th0, th1 = (math.radians(120), math.radians(40)) if sgn > 0 else (math.radians(60), math.radians(140))
        r = 0.78 * d.radius
        p0 = (d.y + r * math.cos(th0), d.z + r * math.sin(th0))
        p1 = (d.y + r * math.cos(th1), d.z + r * math.sin(th1))
        a1.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={-0.35 * sgn}", arrowstyle="-|>", mutation_scale=12, color="#7c2d12", lw=1.2,
                                     zorder=5))
        a1.text(d.y, d.z - d.radius - 0.08 * d.diameter, ("starboard" if d.y > 0 else ("port" if d.y < 0 else "centre line")) + f", {d.hand}-handed",
                ha="center", va="top", fontsize=8, color="#7c2d12")
    a1.axhline(0.0, color="#2563eb", lw=1.0, ls="--")
    a1.text(-ymax * 0.98, 0.0, " still water", color="#2563eb", fontsize=8, va="bottom")
    if z_keel is not None:
        a1.axhline(z_keel, color="#6b7280", lw=0.8, ls=":")
        a1.text(-ymax * 0.98, z_keel, " base line", color="#6b7280", fontsize=8, va="bottom")
    a1.axvline(0.0, color="#9ca3af", lw=0.6)
    a1.set_xlim(-ymax, ymax)
    zt = 0.25 * abs(z_keel or d0.z)
    z_low = min(z_keel if z_keel is not None else 0.0, min(d.z - d.radius for d in disks))
    a1.set_ylim(z_low - 0.45 * d0.diameter, zt)                 # room under the disks for their labels
    a1.set_aspect("equal")
    a1.set_xlabel("y [m] (starboard +)")
    a1.set_ylabel("z [m]")
    a1.set_title(f"Looking forward at the disk plane, x = {d0.x:.4g} m", fontsize=10)
    # the stern in profile: the buttock through the shaft and the centre line
    x_st = _f(f.get("x_stern")) or d0.x
    L = _f(f.get("LWL")) or 1.0
    if hull is not None:
        cuts = [(0.0, "#4b5563", "centre line")] + ([(abs(d0.y), "#b45309", f"buttock y = {abs(d0.y):.3g} m")] if abs(d0.y) > 1e-9 else [])
        for yy, col, lab in cuts:
            try:
                sec = hull.section(plane_origin=[0.0, yy, 0.0], plane_normal=[0.0, 1.0, 0.0])
                if sec is None:
                    continue
                first = True
                for ent in sec.discrete:
                    pts = np.asarray(ent)
                    keep = pts[:, 0] >= x_st - 0.3 * L
                    if keep.sum() < 2:
                        continue
                    a2.plot(pts[:, 0], pts[:, 2], color=col, lw=1.2, label=lab if first else None)
                    first = False
            except Exception:
                pass
    for d in disks[:1]:
        a2.plot([d.x, d.x], [d.z - d.radius, d.z + d.radius], color="#b45309", lw=4, solid_capstyle="butt", label="propeller disk")
        a2.plot([d.x - 0.6 * d.diameter, d.x], [d.z, d.z], color="#7c2d12", lw=1.0)
    a2.axhline(0.0, color="#2563eb", lw=1.0, ls="--")
    if z_keel is not None:
        a2.axhline(z_keel, color="#6b7280", lw=0.8, ls=":")
    a2.set_xlim(x_st - 0.3 * L, x_st + 0.06 * L)
    a2.set_ylim(a1.get_ylim())
    a2.set_aspect("equal")
    a2.set_xlabel("x [m] (aft +)")
    a2.set_title("The stern in profile", fontsize=10)
    a2.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    run.out.mkdir(parents=True, exist_ok=True)
    p = run.out / "propulsion_arrangement.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def figure_open_water(run: Run) -> Optional[Path]:
    """The tested propeller's open-water curves with its operating points (the model behind the hull, the ship)."""
    if not run.pw:
        return None
    try:
        import numpy as np

        from . import propeller as pr

        from . import powering as pw_mod

        dp = run.pw.get("disk_propeller")
        ow = pw_mod.disk_curve(dp, run.cfg) if dp else pr.curve_from_cfg(run.cfg, run.work)
        plt = _plt()
    except Exception:
        return None
    J = np.linspace(0.0, float(ow.j_zero_thrust()) * 0.995, 120)
    kt, kq = np.array([ow.kt(j) for j in J]), np.array([ow.kq(j) for j in J])
    eta = np.where(kq > 0, J * kt / (2 * math.pi * np.maximum(kq, 1e-12)), 0.0)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(J, kt, color="#1d4ed8", lw=1.8, label="K_T")
    ax.plot(J, 10 * kq, color="#b45309", lw=1.8, label="10 K_Q")
    ax.plot(J, eta, color="#047857", lw=1.8, label="η_0")
    pts = [("model, behind the hull", _f(run.pw.get("J_T")), "#111827", "o")]
    if run.ship.get("J_TS") is not None:
        pts.append(("ship (ITTC-78)", _f(run.ship.get("J_TS")), "#dc2626", "s"))
    for lab, j, c, m in pts:
        if j is None:
            continue
        ax.axvline(j, color=c, lw=0.8, ls=":")
        ax.plot([j, j, j], [ow.kt(j), 10 * ow.kq(j), j * ow.kt(j) / (2 * math.pi * ow.kq(j))], m, color=c, ms=6, label=f"{lab}: J {j:.3f}")
    ax.set_xlabel("advance ratio J = V_A / (n D)")
    ax.set_ylim(0, max(1.0, float(np.nanmax(10 * kq)) * 1.05))
    ax.set_title(f"Open-water curves: {run.open_water_name()}", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    run.out.mkdir(parents=True, exist_ok=True)
    p = run.out / "propulsion_open_water.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def figure_factors(run: Run, rows: List[Dict[str, Any]]) -> Optional[Path]:
    """w, t and eta_R: the typical range, Holtrop's value and the CFD's."""
    rows = [r for r in rows if r.get("range")]
    if not rows:
        return None
    try:
        plt = _plt()
    except Exception:
        return None
    fig, ax = plt.subplots(figsize=(7.4, 1.0 + 0.45 * len(rows)))
    for i, r in enumerate(rows):
        lo, hi = r["range"]
        ax.plot([lo, hi], [i, i], color="#9ca3af", lw=10, solid_capstyle="butt", alpha=0.6)
        if r.get("cfd_range"):
            a, b = r["cfd_range"]
            ax.plot([a, b], [i, i], color="#dc2626", lw=2.0, alpha=0.7, label="CFD, the range" if i == 1 or len(rows) == 1 else None)
        for key, col, m, lab in (("holtrop", "#1d4ed8", "D", "Holtrop"), ("cfd", "#dc2626", "o", "CFD")):
            v = _f(r.get(key))
            if v is not None:
                ax.plot([v], [i], m, color=col, ms=8, label=lab if i == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows])
    ax.set_title("The propulsion factors against the typical range (grey: MAN, table 2.02)", fontsize=9)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    run.out.mkdir(parents=True, exist_ok=True)
    p = run.out / "propulsion_factors.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def figure_burrill(run: Run) -> Optional[Path]:
    """Burrill's chart: tau_c against sigma_0.7R, the 2.5 / 5 / 10 % lines, each candidate and its blade-area steps."""
    d = run.design
    cands = [c for c in (d.get("candidates_at_shaft_speed") or d.get("candidates") or []) if c.get("burrill")]
    if not cands:
        return None
    try:
        import numpy as np

        from . import naval_arch as na

        plt = _plt()
    except Exception:
        return None
    sig = [c["burrill"]["sigma_07R"] for c in cands] + [t["sigma_07R"] for c in cands for t in (c.get("area_trail") or []) if t.get("sigma_07R")]
    s0, s1 = max(0.1, 0.6 * min(sig)), 1.6 * max(sig)
    S = np.linspace(s0, s1, 100)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for line, ls in (("2.5", ":"), ("5", "-"), ("10", "--")):
        try:
            ax.plot(S, [na.burrill_limit(s, line) for s in S], color="#6b7280", ls=ls, lw=1.2, label=f"{line} % back cavitation")
        except Exception:
            pass
    rec = d.get("recommended") or {}
    cols = ["#1d4ed8", "#047857", "#b45309", "#7c3aed", "#dc2626", "#0891b2"]
    for i, c in enumerate(cands):
        col = cols[i % len(cols)]
        tr = c.get("area_trail") or []
        if tr:
            ax.plot([t["sigma_07R"] for t in tr], [t["tau_c"] for t in tr], "-", color=col, lw=0.8, alpha=0.6)
            ax.plot([t["sigma_07R"] for t in tr[:-1]], [t["tau_c"] for t in tr[:-1]], "x", color=col, ms=6, alpha=0.7)
        b = c["burrill"]
        is_rec = bool(rec) and int(c["Z"]) == int(rec.get("Z", -1)) and abs(float(c.get("AE_A0", 0)) - float(rec.get("AE_A0", -1))) < 1e-9
        ax.plot([b["sigma_07R"]], [b["tau_c"]], "*" if is_rec else "o", color=col, ms=14 if is_rec else 7,
                label=_name(c["Z"], c.get("AE_A0")) + (" (recommended)" if is_rec else ""))
    ax.set_xlabel("cavitation number at 0.7 R, σ_0.7R")
    ax.set_ylabel("thrust loading coefficient τ_c")
    ax.set_title("Burrill's chart: each candidate (x: the blade areas tried and rejected)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    run.out.mkdir(parents=True, exist_ok=True)
    p = run.out / "propulsion_burrill.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------------------------------------- sections
def _summary(run: Run) -> Dict[str, Any]:
    pw, sh, d = run.pw, run.ship, run.design
    rec = d.get("recommended") or {}
    N = run.N
    blocks: List[Dict[str, Any]] = []
    kind = (f"{N} propellers, twin screws" + (f", {run.arr.twin_hand}-turning" if run.arr and run.arr.twin_hand else "")) if run.twin else "1 propeller, a single screw"
    words = [f"The ship has {kind}."]
    if pw:
        words.append(f"This run computed the self-propulsion point with a body-force disk ({run.open_water_name()}): at model scale "
                     f"{g(pw.get('rpm'), '{:.4g}')} rpm, thrust {_fo(pw.get('T'))}" + (" per propeller" if run.twin else "")
                     + f", thrust deduction t {g(pw.get('t'), '{:.3f}')}, effective wake w_T {g(pw.get('w_T'), '{:.3f}')}.")
        if sh:
            words.append(f"Taken to the ship by ITTC-78: {g(sh.get('rpm'), '{:.4g}')} rpm and a delivered power of {_pw(sh.get('P_DS'))}"
                         + (f" ({_pw(sh.get('P_DS_per_shaft'))} per shaft)." if run.twin else "."))
        tr = t_range(run)
        if tr and abs(tr["t_last"] - tr["t_run"]) > 0.02:
            words.append(f"The thrust deduction is uncertain in this run: {min(tr['t_run'], tr['t_last']):.3f} to {max(tr['t_run'], tr['t_last']):.3f} "
                         "depending on which whole period of the drifting bare-hull drag is averaged (see the self-propulsion point).")
    else:
        words.append("This run computed the resistance only: no working propeller was modelled, so the propulsion factors are "
                     "Holtrop's statistics" + (" and the CFD's nominal wake at the disk." if (run.results.get("nominal_wake") or {}).get("w_nominal") is not None else "."))
    if rec:
        words.append(f"The recommended propeller is {'2 × ' if run.twin else ''}{_name(rec['Z'], rec['AE_A0'])} (Wageningen B-series), D "
                     f"{g(rec['D'], '{:.4g}')} m, P/D {g(rec['P_D'], '{:.3f}')}, {g(rec['rpm'], '{:.4g}')} rpm, η_D {g(rec['eta_D'], '{:.3f}')}, "
                     f"P_D {_pw(rec['P_D_W'])}" + (f" in total ({_pw(rec.get('P_D_shaft_W'))} per shaft)." if run.twin else "."))
    elif d.get("no_recommendation"):
        words.append("No propeller is recommended: " + str(d["no_recommendation"]))
    blocks.append(_p(" ".join(words)))
    fd = _fd_check(run)
    if fd and fd.get("inconsistent"):
        blocks.append(_call("Note on F_D", fd["text"], "danger"))
    # the sets of numbers in this chapter: which propeller, which basis
    rows = []
    if pw and sh:
        rows.append(["Tested in this CFD run (ship by ITTC-78)", run.open_water_name(), g(sh.get("rpm"), "{:.4g}"), _pw(sh.get("P_DS")),
                     _pw(sh.get("P_DS_per_shaft")) if run.twin else "—", g(sh.get("eta_D"), "{:.3f}"),
                     f"CFD point: w_TS {g(sh.get('w_TS'), '{:.3f}')}, t {g(sh.get('t'), '{:.3f}')}"])
    pre = (run.pre or {}).get("recommended") or {}
    if pre:
        pf = (run.pre or {}).get("factors") or {}
        rows.append(["Predicted before the run", f"{_name(pre['Z'], pre['AE_A0'])}, P/D {g(pre['P_D'], '{:.4g}')}", g(pre.get("rpm"), "{:.4g}"),
                     _pw(pre.get("P_D_W")), _pw(pre.get("P_D_shaft_W")) if run.twin else "—", g(pre.get("eta_D"), "{:.3f}"),
                     f"{str(pf.get('source') or '').split(':')[0]}: w {g(pf.get('w'), '{:.3f}')}, t {g(pf.get('t'), '{:.3f}')}"])
    if rec:
        f = d.get("factors") or {}
        rows.append(["Recommended from this run", f"{_name(rec['Z'], rec['AE_A0'])}, P/D {g(rec['P_D'], '{:.4g}')}", g(rec.get("rpm"), "{:.4g}"),
                     _pw(rec.get("P_D_W")), _pw(rec.get("P_D_shaft_W")) if run.twin else "—", g(rec.get("eta_D"), "{:.3f}"),
                     f"{_short(f.get('source'))}: w {g(f.get('w'), '{:.3f}')}, t {g(f.get('t'), '{:.3f}')}"])
    alt = ((d.get("alternatives") or {}).get("holtrop")) or {}
    ar = alt.get("recommended") or {}
    if ar:
        rows.append(["The same design on Holtrop's factors", f"{_name(ar['Z'], ar['AE_A0'])}, P/D {g(ar['P_D'], '{:.4g}')}", g(ar.get("rpm"), "{:.4g}"),
                     _pw(ar.get("P_D_W")), _pw(ar.get("P_D_shaft_W")) if run.twin else "—", g(ar.get("eta_D"), "{:.3f}"),
                     f"Holtrop: w {g(alt.get('w'), '{:.3f}')}, t {g(alt.get('t'), '{:.3f}')}"])
    if rows:
        blocks.append(_p("The chapter has more than one set of numbers. Each is for a given propeller on a given basis; the table "
                         "keeps them apart (all at the ship's scale" + (f", λ {run.lam:g}" if run.lam > 1 else "") + ")."))
        blocks.append(_tab(["Set", "Propeller", "rpm", "P_D total", "P_D per shaft", "η_D", "Basis (w, t)"], rows, [2.6, 2.4, 0.9, 1.3, 1.3, 1.0, 3.0],
                           "The sets of numbers in this chapter"))
    return {"id": "prop-summary", "title": "Propulsion: summary", "blocks": blocks}


def _short(src) -> str:
    s = str(src or "")
    if s.startswith("Holtrop"):
        return "Holtrop 1982 (twin)" if "1982" in s else "Holtrop 1984"
    if "self-propulsion" in s:
        return "the CFD point"
    if "nominal" in s:
        return "the CFD nominal wake"
    return s[:40]


def _fd_check(run: Run) -> Optional[Dict[str, Any]]:
    """The run's F_D against its value from the ITTC-78 parts (a run before 0.18.0 could mix two bases of C_T)."""
    pw = run.pw
    e = run.results.get("ittc78") or {}
    fs = run.results.get("full_ship") or {}
    if not pw or not e or _f(pw.get("F_D")) is None:
        return None
    from . import propeller as pr

    water = ((run.params.get("fluids") or {}).get("water")) or {}
    rho = _f(water.get("rho")) or 998.2
    V = _f(fs.get("speed")) or _f((run.params.get("speed") or {}).get("V"))
    S = _f(fs.get("wetted_area"))
    if not V or not S:
        return None
    q = 0.5 * rho * V * V
    F = pr.friction_correction(e, _f(fs.get("C_T")) or 0.0, q, S)
    used = float(pw["F_D"])
    out = {"used": used, "consistent": F, "q": q, "S": S, "inconsistent": abs(used - F) > 0.01 * max(abs(F), 1e-12)}
    if out["inconsistent"]:
        R0 = _f(pw.get("R_T0")) or 0.0
        N = run.N
        out["text"] = (f"This run's F_D was {used:.4g} N; from the ITTC-78 parts, (1+k)(C_FM - C_FS) - ΔC_F - C_A, it is {F:.4g} N. "
                       "Before 0.18.0, F_D = q S (C_TM - C_TS) took C_TM from the last iteration and C_TS from the period mean, two "
                       f"different bases. So each propeller was asked for (R - {used:.3g} N)/{N} instead of (R - {F:.3g} N)/{N}: "
                       f"{100 * ((R0 - used) / (R0 - F) - 1):.0f} % more thrust at the bare hull's resistance. The model-scale point "
                       "(rpm, T, Q, P_D) is at that heavier loading, and t and w_T were measured there. The ship's powering by "
                       "ITTC-78 takes the ship's loading from C_TS, not from F_D, so it holds as far as t and w do. A rerun gives "
                       "the point at the right loading.")
    return out


def _arrangement(run: Run) -> Optional[Dict[str, Any]]:
    arr = run.arr
    if arr is None:
        return None
    from . import sternroom

    pr = run.params.get("propeller") or {}
    room = pr.get("room") or {}
    req = room.get("requirements") or {}
    h = run.params.get("hydrostatics") or {}
    f = run.params.get("features") or {}
    B = _f(h.get("BWL"))
    T = _f(h.get("T"))
    L = _f(h.get("LWL")) or _f(f.get("LWL"))
    x_st = _f(f.get("x_stern"))
    z_keel = _f(f.get("z_keel"))
    s = max(arr.disks, key=lambda d: d.y)
    lam = run.lam
    rows = [["Propellers", (f"{arr.n_propellers}, twin screws, mirrored about the centre plane" if arr.n_propellers >= 2 else "1, a single screw on the centre line")],
            ["Turning (seen from aft, going ahead)", ", ".join(f"{('starboard' if d.y > 0 else 'port' if d.y < 0 else 'centre')}: {d.hand}-handed" for d in arr.disks)
             + (f" ({arr.twin_hand}-turning: the blade tops move " + ("away from" if arr.twin_hand == "outward" else "towards") + " the centre line)" if arr.twin_hand else "")],
            ["Diameter D / hub", f"{s.diameter:.4g} m model" + (f", {lam * s.diameter:.4g} m ship" if lam > 1 else "") + f"; hub {s.hub_diameter / s.diameter:.3f} D"
             + (f"; D/T {s.diameter / T:.3f}" if T else "")],
            ["Disk plane x", f"{s.x:.4g} m behind midship" + (f", {(x_st - s.x) / L * 100:.1f} % L ahead of the waterline's aft end ({(x_st - s.x) / s.diameter:+.2f} D)"
                                                               if x_st is not None and L else "")],
            ["Shaft centre", f"z {s.z:.4g} m (still water 0)" + (f", {s.z - z_keel:.4g} m above the base line" if z_keel is not None else "")]]
    if arr.n_propellers >= 2:
        rows.append(["Shafts out from the centre line", f"y ±{s.y:.4g} m" + (f" ({s.y / B:.3f} B)" if B else "") + f"; shafts {2 * s.y:.4g} m apart, the tips {(2 * s.y - s.diameter) / s.diameter:.2f} D apart"])
    blocks: List[Dict[str, Any]] = [_tab(["Item", "Value"], rows, [1.4, 3.6], "Where the propellers are")]
    src = sternroom.sources(arr.n_propellers)
    cl = []

    def add(name, key_meas, key_req, src_key, fmt="{:.3f} D", higher=True):
        m, r = _f(room.get(key_meas)), _f(req.get(key_req))
        if m is None and r is None:
            return
        ok = None if (m is None or r is None) else (m >= r - 1e-3 if higher else m <= r + 1e-3)
        cl.append([name, g(m, fmt), g(r, fmt), "met" if ok else ("NOT met" if ok is False else "—"), src.get(src_key, "")])
    add("Tip to the hull", "tip_clearance_over_D", "tip_clearance_over_D", "tip_clearance_over_D")
    add("0.7 R circle to the hull", "clearance_07R_over_D", "clearance_07R_over_D", "clearance_07R_over_D")
    add("Tip above the base line", "baseline_clearance_over_D", "baseline_clearance_over_D", "baseline_clearance_over_D")
    add("Tip under the still water", "tip_immersion_over_D", "tip_immersion_over_D", "tip_immersion_over_D")
    if arr.n_propellers >= 2:
        tt = (2 * s.y - s.diameter) / s.diameter
        r = _f(req.get("tip_to_tip_over_D")) or 0.25
        cl.append(["Between the two tips", f"{tt:.3f} D", f"{r:.3f} D", "met" if tt >= r - 1e-3 else "NOT met", src.get("tip_to_tip_over_D", "")])
        if B:
            out_tip = s.y + 0.5 * s.diameter - 0.5 * B
            cl.append(["Outer tip inside the waterline beam", f"{-out_tip:.4g} m inside" if out_tip <= 0 else f"{out_tip:.4g} m outside", "inside",
                       "met" if out_tip <= 1e-9 else "NOT met", src.get("beam_margin_over_D", "")])
        cl.append(["Under the hull", "yes" if room.get("under_hull", True) and not room.get("no_room_under_hull") else "no (behind the hull)",
                   "the hull above each disk", "met" if room.get("under_hull", True) and not room.get("no_room_under_hull") else "NOT met",
                   src.get("lateral_position", "")])
    if cl:
        blocks.append(_tab(["Clearance", "Measured", "Asked", "", "Source"], cl, [1.6, 0.9, 0.9, 0.6, 4.0], "Clearances to the hull, measured on the placed disk"))
    if pr.get("rule"):
        blocks.append(_p("How the position was found: " + str(pr["rule"]) + "."))
    fp = _fig(figure_arrangement(run), "Left: the hull's section at the disk plane, looking forward, with the disks, their hubs and the way "
                                       "they turn. Right: the stern in profile, the hull's centre line and the buttock through the shaft.")
    if fp:
        blocks.append(fp)
    return {"id": "prop-arrangement", "title": "The propellers on the hull", "blocks": blocks}


def _model(run: Run) -> Optional[Dict[str, Any]]:
    pw = run.pw
    if not pw:
        return None
    from . import powering as pmod

    s = pmod.settings(run.cfg)
    D = None
    if run.arr:
        D = run.arr.disks[0].diameter
    th = float(s.get("thickness_over_D") or 0.05)
    boxes = [b for b in ((run.params.get("domain") or {}).get("bois") or []) if str(b.get("name", "")).startswith(("boi_propdisk", "boi_propeller_disk"))]
    cell = _f(boxes[0].get("size_mesh")) if boxes else None
    rows = [["Model", "a body-force (actuator) disk: momentum sources in the cells of a thin cylinder where the propeller is; no blades"],
            ["Thrust per unit volume", "f_x = T / (k R^2) · r* √(1 − r*), r* = (r/R − r_h)/(1 − r_h): Hough and Ordway's distribution, zero at the hub "
                                       "and the tip, the largest at r* = 2/3"],
            ["Tangential (torque) source", "f_θ = Q / (k R^3) · r* √(1 − r*) / (r/R), turning the way the propeller's hand gives"],
            ["Disk thickness", f"{th:g} D" + (f" = {th * D * 1e3:.3g} mm" if D else "")],
            ["Cells across the thickness", (f"{th * D / cell:.1f} (cells of {cell * 1e3:.3g} mm in the disk's own refinement cylinder)" if (cell and D) else "—")],
            ["Load set each update", f"T and Q from the open-water curve at the current rpm and the measured speed of advance; the cells "
                                     f"carried {g(pw.get('renorm'), '{:.4f}')} times the load set" + (" (each disk: " + ", ".join(g(v, '{:.4f}') for v in pw.get("renorms")) + ")" if isinstance(pw.get("renorms"), list) and len(pw["renorms"]) > 1 else "")],
            ["Open-water curve", run.open_water_name()],
            ["Disks in the domain", str(pw.get("disk") or "—") + (f"; {len(run.arr.modelled('half' if (run.results.get('symmetry') or {}).get('domain') == 'half' else 'full'))} "
                                                                    f"modelled of {run.N}" if run.arr else "")]]
    blocks = [_tab(["Item", "Value"], rows, [1.4, 3.6], "The propeller model"),
              _p("What a body-force disk does not model: the blades and their unsteady loads, the hub and its vortex, the shaft, "
                 "the shaft brackets or bossings and the rudder. η_R is 1 by construction (the disk takes its torque from the "
                 "open-water curve at the behind-hull thrust). The appendages raise the wake and the thrust deduction of a real "
                 "ship, so this run's t and w are those of the bare hull with ideal disks.")]
    fo = _fig(figure_open_water(run), "The tested propeller's open-water curves (K_T, 10 K_Q, η_0 against J) with the operating points: "
                                      "the model behind the hull (thrust identity) and the ship after the ITTC-78 correction.")
    if fo:
        blocks.append(fo)
    return {"id": "prop-model", "title": "How the propeller is modelled", "blocks": blocks}


def _procedure(run: Run) -> Optional[Dict[str, Any]]:
    pw = run.pw
    if not pw:
        return None
    from . import powering as pmod

    s = pmod.settings(run.cfg)
    fd = _fd_check(run) or {}
    e = run.results.get("ittc78") or {}
    N = run.N
    steps = [f"Phase 1, the bare hull: up to {int(s.get('bare_iterations') or 0)} iterations; its resistance R_T0 = {_fo(pw.get('R_T0'))} "
             f"({pw.get('R_T0_basis') or 'the mean of the last iterations'}).",
             f"The skin-friction correction F_D = ½ ρ V² S [(1+k)(C_FM − C_FS) − ΔC_F − C_A] (ITTC-78), the force the model "
             f"has too much because its friction is relatively higher than the ship's: {_fo(pw.get('F_D'))} in the run"
             + (f" (1+k {g(e.get('one_plus_k'), '{:.4g}')}, C_FM {g(e.get('C_FM'), '{:.5f}')}, C_FS {g(e.get('C_FS'), '{:.5f}')}, ΔC_F "
                f"{g(e.get('delta_C_F'), '{:.5f}')}, q S {g(fd.get('q', 0) * fd.get('S', 0), '{:.4g}')} N)" if e else "")
             + (f"; from the parts, {fd['consistent']:.4g} N (see the note above)" if fd.get("inconsistent") else "") + ".",
             f"Phase 2, the disk on: each propeller is asked for T = (R_sp − F_D)/{N}, where R_sp is the resistance of the "
             "self-propelled hull, read from the CFD at every update (the propeller's suction raises it).",
             f"The speed of advance V_A is the area mean of the axial velocity on a plane {g(pw.get('inflow_offset_over_D') or s.get('inflow_offset_over_D'), '{:.3g}')} D "
             "upstream of the disk, less the disk's own induction there (actuator-disk theory), so it is the velocity the "
             f"propeller works in; the last value {g(pw.get('V_A'), '{:.4g}')} m/s.",
             f"The rpm moves towards the balance: the open-water curve gives the n at which the thrust at V_A is the asked "
             f"T; each step is relaxed ({g(s.get('relax'), '{:.2g}')}) and at most {100 * float(s.get('max_step') or 0):.0f} %. The loop "
             f"has settled when the balance holds within {100 * float(s.get('tolerance') or 0):.1f} % for two updates and the drag has "
             f"settled: here {'settled' if pw.get('settled') else 'NOT settled'} after {pw.get('updates')} updates.",
             "The point: " + str(pw.get("point_basis") or "the last update") + (f"; the drag swings with a period of {g(pw.get('drag_period'), '{:.0f}')} iterations, "
                                                                                 "so the means are taken over whole periods" if pw.get("drag_period") else "") + "."]
    blocks = [_bul(steps, numbered=True)]
    if pw.get("figure"):
        fp = _fig(pw["figure"], "The rpm loop at every update: the rate of revolutions, the thrust against the resistance less F_D, and "
                                "the advance ratio.", work=run.work)
        if fp:
            blocks.append(fp)
    return {"id": "prop-procedure", "title": "The self-propulsion procedure", "blocks": blocks}


CHOICE_WORDS = {
    "given": "the propeller given in the configuration (its open-water curve and diameter)",
    "before_run": "designed by the program before the run, from Holtrop and Mennen's estimate of the resistance, w and t",
    "after_bare_hull": "redesigned after the bare hull from its CFD resistance (extrapolated to the ship), with Holtrop's w and t, "
                       "before the disk was switched on",
    "second_pass": "redesigned after the bare hull, then run again with the propeller recommended from the CFD resistance and the "
                   "CFD's own w and t, on the same mesh and from the flow of the pass before",
}


def _short_basis(src) -> str:
    """The resistance a design used, in a few words."""
    s = str(src or "")
    if "CFD" in s:
        return "CFD, extrapolated (ITTC-78)" if "ITTC" in s else "CFD"
    if "Holtrop" in s:
        return "Holtrop and Mennen's estimate"
    return s[:40]


def _choice(run: Run) -> Optional[Dict[str, Any]]:
    """How the disk's propeller was chosen: the option, each design step, the diameter rule, the shaft speed, the mesh, and
    the passes of a second-pass run."""
    pw = run.pw
    if not pw:
        return None
    mode = str(pw.get("propeller_update") or "given")
    blocks: List[Dict[str, Any]] = [_p("The propeller the disk carried: " + CHOICE_WORDS.get(mode, mode) + ".")]
    steps = pw.get("propeller_steps") or []
    if steps:
        rows = []
        for st in steps:
            rows.append([str(st.get("when") or ""), _short_basis(st.get("basis")), _short(st.get("factors")), _name(st.get("Z"), st.get("AE_A0"))
                         + f", P/D {g(st.get('P_D'), '{:.3f}')}", f"{g(st.get('D'), '{:.3g}')} m", g(st.get("rpm"), "{:.4g}"), g(st.get("eta_D"), "{:.3f}")])
        blocks.append(_tab(["When", "Resistance", "w and t", "Propeller", "D (ship)", "rpm (ship)", "eta_D"], rows, [1.5, 1.4, 1.4, 1.3, 0.8, 0.8, 0.7],
                           title="Each design of the disk's propeller"))
    dp = pw.get("disk_propeller") or {}
    s = (run.design.get("settings") or {}) if run.design else {}
    if dp.get("diameter_why"):
        blocks.append(_p("The diameter: " + str(dp["diameter_why"]) + "."))
    if s.get("shaft_rpm"):
        blocks.append(_p(f"Shaft speed given: {g(s['shaft_rpm'], '{:.4g}')} rpm (the ship's); the diameter is the best at that speed, at most "
                         "the largest that fits."))
    note = dp.get("rpm_note") or (run.design or {}).get("rpm_note")
    if note:
        blocks.append(_call("Shaft speed", str(note), "navy"))
    D_mesh, D = _f(pw.get("D_mesh")), _f(pw.get("D"))
    con = pw.get("computed_on") or {}
    if con:
        blocks.append(_p(f"The disk's diameter, {g(con.get('D_model'), '{:.4g}')} m at model scale, was {g(con.get('ratio_to_first_mesh'), '{:.2f}')} "
                         f"of the disk the first mesh was built for: below the same-mesh floor, so a new mesh was made around it "
                         f"(the run's {con.get('folder')}), started from {con.get('started_from')}."))
    elif D_mesh and D:
        blocks.append(_p(f"The mesh was built around the largest disk that fits the stern ({g(D_mesh, '{:.4g}')} m at model scale); the disk "
                         f"ran at {g(D, '{:.4g}')} m ({D / D_mesh:.2f} of it) on the same shaft centre, its thickness that of the mesh's disk."))
    passes = pw.get("passes") or []
    if passes:
        rows = [[str(r.get("pass")), str(r.get("propeller")), f"{g(r.get('D'), '{:.3g}')} m", g(r.get("rpm"), "{:.4g}"), g(r.get("rpm_ship"), "{:.4g}"),
                 g(r.get("t"), "{:.3f}"), g(r.get("w_T"), "{:.3f}"), _pw(r.get("P_DS")), "yes" if r.get("settled") else "no"] for r in passes]
        blocks.append(_tab(["Pass", "Propeller", "D (ship)", "rpm (model)", "rpm (ship)", "t", "w_T", "P_DS (ship)", "Settled"], rows,
                           [0.5, 1.5, 0.8, 0.8, 0.8, 0.6, 0.6, 1.0, 0.7], title="The passes"))
        if pw.get("passes_ended"):
            blocks.append(_p("The passes ended because " + str(pw["passes_ended"]) + "."))
    return {"id": "prop-choice", "title": "How the propeller was chosen", "blocks": blocks}


def _point(run: Run) -> Optional[Dict[str, Any]]:
    pw = run.pw
    if not pw:
        return None
    N = run.N
    T_tot = _f(pw.get("T_total")) or ((_f(pw.get("T")) or 0.0) * N)
    rows = [["Rate of revolutions n", f"{g(pw.get('rpm'), '{:.4g}')} rpm ({g(pw.get('n'), '{:.4g}')} 1/s)", "same", "the loop's result"],
            ["Thrust T", _fo(pw.get("T")), _fo(T_tot), "from the open-water curve at the point"],
            ["Torque Q", f"{g(pw.get('Q'), '{:.4g}')} N·m", "—", "K_Q ρ n² D⁵ / η_R"],
            ["Delivered power P_D = 2π n Q", _pw(pw.get("P_D_per_shaft") if N >= 2 else pw.get("P_D")), _pw(pw.get("P_D")), ""],
            ["Advance ratio J_T", g(pw.get("J_T"), "{:.4f}"), "", "J = V_A/(n D), from K_T by thrust identity"],
            ["K_T / K_Q behind", f"{g(pw.get('KT_behind'), '{:.4f}')} / {g(pw.get('KQ_behind'), '{:.5f}')}", "", ""],
            ["Bare-hull resistance R_T0", "", _fo(pw.get("R_T0")), str(pw.get("R_T0_basis") or "")],
            ["Friction correction F_D", "", _fo(pw.get("F_D")), "ITTC-78"],
            ["Thrust deduction t", "", g(pw.get("t"), "{:.4f}"), f"t = (N T − (R_T0 − F_D)) / (N T), N = {N}"],
            ["Effective wake w_T", g(pw.get("w_T"), "{:.4f}"), "", "w_T = 1 − J_T n D / V (thrust identity)"],
            ["Open-water efficiency η_0", g(pw.get("eta_0"), "{:.4f}"), "", "J K_T / (2π K_Q) at J_T"],
            ["Hull efficiency η_H", "", g(pw.get("eta_H"), "{:.4f}"), "(1 − t)/(1 − w_T)"],
            ["Relative rotative efficiency η_R", g(pw.get("eta_R"), "{:.4f}"), "", "1 for a body-force disk"],
            ["Quasi-propulsive efficiency η_D", "", g(pw.get("eta_D"), "{:.4f}"), "η_0 η_H η_R"]]
    if _f(pw.get("eta_D_from_powers")) is not None:
        rows.append(["η_D from the powers", "", g(pw.get("eta_D_from_powers"), "{:.4f}"), "(R_T0 − F_D) V / P_D"])
    blocks = [_tab(["Quantity", "Each propeller" if N >= 2 else "Value", "All propellers" if N >= 2 else "", "How it is found"], rows,
                   [2.2, 1.4, 1.2, 2.6], "The self-propulsion point at model scale")]
    hf = _hull_forces(run)
    if hf:
        blocks.append(hf)
        blocks.append(_p("The thrust deduction is the rise of the hull's drag when the propellers work, over their thrust. "
                         "The table shows the hull's own forces with and without them, over the last whole period of each phase."))
    tr = t_range(run)
    if tr and abs(tr["t_last"] - tr["t_run"]) > 0.02:
        blocks.append(_call("How well t is known",
                            f"The bare hull's drag was still drifting: its mean over the period the run used (R_T0 {tr['R0_run']:.4g} N) and over "
                            f"its last whole period ({tr['R0_last']:.4g} N) differ by {100 * tr['drift']:+.1f} %. The thrust deduction is the small "
                            f"difference of two such means: with the run's R_T0 it is {tr['t_run']:.3f}; with the last whole period of each phase "
                            f"(the self-propelled hull {tr['Rsp_last']:.4g} N) it is {tr['t_last']:.3f}. Here t is known only to within that "
                            "range; a longer bare-hull phase, until the drag's whole-period means agree, narrows it.", "danger"))
    return {"id": "prop-point", "title": "The self-propulsion point (model scale)", "blocks": blocks}


def t_range(run: Run) -> Optional[Dict[str, float]]:
    """t two ways: the run's (its R_T0) and from the hull's drag over the last whole period of each phase.  The thrust
    deduction is the small difference of two means of a swinging drag, so where they differ it is known only that well."""
    pw = run.pw
    a = _report_file(run.work / "solver" / "coefficients.out")
    b = _report_file(run.work / "solver" / "selfprop" / "coefficients.out")
    if not pw or "rt_drag_force" not in a or "rt_drag_force" not in b or _f(pw.get("t")) is None:
        return None
    win = int(_f(pw.get("drag_period")) or _f(pw.get("window")) or 200)
    fac = float(((run.results.get("symmetry") or {}).get("force_factor")) or 1.0)
    va, vb = a["rt_drag_force"][-win:], b["rt_drag_force"][-win:]
    if not va or not vb:
        return None
    R0_last, Rsp_last = fac * sum(va) / len(va), fac * sum(vb) / len(vb)
    F_D = float(_f(pw.get("F_D")) or 0.0)
    if Rsp_last - F_D <= 0:
        return None
    t_last = (Rsp_last - R0_last) / (Rsp_last - F_D)
    R0 = float(_f(pw.get("R_T0")) or R0_last)
    return {"t_run": float(pw["t"]), "t_last": t_last, "R0_run": R0, "R0_last": R0_last, "Rsp_last": Rsp_last, "window": win,
            "drift": (R0 - R0_last) / R0_last if R0_last else 0.0}


def _hull_forces(run: Run) -> Optional[Dict[str, Any]]:
    a = _report_file(run.work / "solver" / "coefficients.out")
    b = _report_file(run.work / "solver" / "selfprop" / "coefficients.out")
    if not a or not b or "rt_drag_force" not in a or "rt_drag_force" not in b:
        return None
    win = int(_f(run.pw.get("drag_period")) or _f(run.pw.get("window")) or 200)
    fac = float(((run.results.get("symmetry") or {}).get("force_factor")) or 1.0)

    def mean(c, k, n):
        v = c.get(k) or []
        if not v:
            return None
        v = v[-max(1, min(n, len(v))):]
        return sum(v) / len(v)
    rows = []
    for k, lab, scale, fmt in (("rt_drag_force", "Hull drag [N]", fac, "{:.4g}"), ("cz_vertical", "Vertical force coefficient C_z", 1.0, "{:.4g}"),
                               ("cm_pitch", "Pitch moment coefficient C_m", 1.0, "{:.4g}"), ("cf_friction", "Friction coefficient C_F", 1.0, "{:.5f}")):
        m0, m1 = mean(a, k, win), mean(b, k, win)
        if m0 is None or m1 is None:
            continue
        ch = (m1 - m0) / abs(m0) if abs(m0) > 1e-15 else None
        rows.append([lab, fmt.format(m0 * scale), fmt.format(m1 * scale), _pct(ch)])
    if not rows:
        return None
    return _tab(["Hull force (means over the last " + str(win) + " iterations)", "Bare hull", "With the propellers", "Change"], rows,
                [2.6, 1.2, 1.4, 1.0], "The hull's forces with and without the propellers")


def _ship(run: Run) -> Optional[Dict[str, Any]]:
    sh, pw = run.ship, run.pw
    if not sh:
        why = (pw or {}).get("ship_not_computed")
        return {"id": "prop-ship", "title": "The ship's powering", "blocks": [_p("Not computed: " + str(why))]} if why else None
    N = int(sh.get("n_propellers") or run.N)
    dk = sh.get("dK") or {}
    rows = [["Ship speed V_S / scale λ", f"{g(sh.get('V_S'), '{:.4g}')} m/s ({g((_f(sh.get('V_S')) or 0) / 0.5144444, '{:.3g}')} kn) / {g(sh.get('scale'), '{:.4g}')}"],
            ["Total resistance coefficient C_TS", f"{g(sh.get('C_TS'), '{:.5f}')} (the resistance extrapolation)"],
            ["Effective power P_ES", _pw(sh.get("P_ES"))],
            ["Thrust deduction t and η_R", f"{g(sh.get('t'), '{:.4f}')} and {g(sh.get('eta_R'), '{:.4f}')}: the model's"],
            ["Full-scale wake w_TS", f"{g(sh.get('w_TS'), '{:.4f}')}: {sh.get('w_TS_rule') or 'from w_TM by the ITTC-78 scaling'} (w_TM {g(sh.get('w_TM'), '{:.4f}')})"],
            ["Propeller curve, ship", f"{sh.get('curve_correction') or '—'}" + (f" (ΔK_T {g(dk.get('dKT'), '{:+.5f}')}, ΔK_Q {g(dk.get('dKQ'), '{:+.6f}')})" if dk else "")],
            ["Loading of each propeller", f"K_T/J² = S_S C_TS / (2 N D_S² (1 − t)(1 − w_TS)²) = {g(sh.get('load_KT_J2'), '{:.4f}')}, N = {N}, D_S {g(sh.get('D_S'), '{:.4g}')} m"],
            ["Advance ratio J_TS / K_T / K_Q", f"{g(sh.get('J_TS'), '{:.4f}')} / {g(sh.get('KT_S'), '{:.4f}')} / {g(sh.get('KQ_S'), '{:.5f}')}"],
            ["Rate of revolutions n_S", f"{g(sh.get('rpm'), '{:.4g}')} rpm"],
            ["Thrust T_S", f"{_fo(sh.get('T_S'))} each" + (f", {_fo((_f(sh.get('T_S')) or 0) * N)} in total" if N >= 2 else "")],
            ["Torque Q_S", f"{g((_f(sh.get('Q_S')) or 0) / 1e3, '{:.4g}')} kN·m each"],
            ["Delivered power P_DS", f"{_pw(sh.get('P_DS'))} in total" + (f", {_pw(sh.get('P_DS_per_shaft'))} per shaft" if N >= 2 else "")],
            ["η_0 / η_H / η_D", f"{g(sh.get('eta_0'), '{:.4f}')} / {g(sh.get('eta_H'), '{:.4f}')} / {g(sh.get('eta_D'), '{:.4f}')} (η_D = P_ES / P_DS)"]]
    if sh.get("P_DS_bseries_reynolds"):
        per = sh.get("P_DS_bseries_reynolds_per_shaft")
        rows.append(["Cross-check: the B-series' own Reynolds correction",
                     (f"{_pw(sh['P_DS_bseries_reynolds'])} in total, {_pw(per)} per shaft" if per is not None else
                      f"{_pw(sh['P_DS_bseries_reynolds'])} (per shaft: a run before 0.18.0)" if N >= 2 else _pw(sh["P_DS_bseries_reynolds"]))
                     + f", at {g(sh.get('rpm_bseries_reynolds'), '{:.4g}')} rpm"])
    blocks = [_p("The ship's powering follows from the model's point by the ITTC-78 performance prediction method (ITTC "
                 "7.5-02-03-01.4, 2021): t and η_R are the model's, the wake is taken to full scale, the open-water curve is "
                 "corrected for the blade sections' lower drag at the ship's Reynolds number, and the ship's own loading K_T/J² "
                 "(with the ship's C_TS, divided among the propellers) gives the operating point. F_D does not enter it."),
              _tab(["Step", "Value"], rows, [1.7, 3.3], "ITTC-78, step by step")]
    chain = _power_chain(run, _f(sh.get("P_DS")), N)
    if chain:
        blocks.append(chain)
    return {"id": "prop-ship", "title": "The ship's powering (ITTC-78)", "blocks": blocks}


def _power_chain(run: Run, P_D: Optional[float], N: int, title: str = "From the delivered power to the engine rating (the tested propeller)") -> Optional[Dict[str, Any]]:
    if not P_D:
        return None
    s = (run.design.get("settings") or {})
    eta_s = _f(s.get("shaft_efficiency")) or 0.99
    sea = _f(s.get("sea_margin"))
    eng = _f(s.get("engine_margin"))
    sea = 0.15 if sea is None else sea
    eng = 0.10 if eng is None else eng
    P_B = P_D / eta_s
    P_sv = P_B * (1 + sea)
    P_m = P_sv / (1 - eng)
    rows = [["Delivered power P_D", _pw(P_D), _pw(P_D / N) if N >= 2 else "—", "at the propeller"],
            ["Brake power P_B = P_D / η_S", _pw(P_B), _pw(P_B / N) if N >= 2 else "—", f"shaft efficiency η_S {eta_s:g}"],
            ["Service power P_B (1 + sea margin)", _pw(P_sv), _pw(P_sv / N) if N >= 2 else "—", f"sea margin {100 * sea:.0f} % (MAN)"],
            ["Engine rating MCR = service / (1 − engine margin)", _pw(P_m), _pw(P_m / N) if N >= 2 else "—", f"engine margin {100 * eng:.0f} % (MAN)"]]
    return _tab(["Power", "Total", "Per shaft", "Note"], rows, [2.6, 1.0, 1.0, 1.8], title)


def _context(run: Run) -> Optional[Dict[str, Any]]:
    d = run.design
    hp = ((d.get("factors") or {}).get("holtrop")) or {}
    rng = hp.get("typical_ranges") or {}
    pw, sh = run.pw, run.ship
    if not hp and not pw:
        return None
    nm = run.results.get("nominal_wake") or {}

    def verdict(v, r):
        v = _f(v)
        if v is None or not r:
            return "—"
        return "inside" if r[0] <= v <= r[1] else ("below" if v < r[0] else "above")
    cfd_w = _f(sh.get("w_TS")) if sh else _f(pw.get("w_T"))
    tr = t_range(run) if pw else None
    t_rng = (min(tr["t_run"], tr["t_last"]), max(tr["t_run"], tr["t_last"])) if (tr and abs(tr["t_last"] - tr["t_run"]) > 0.02) else None
    items = [{"name": "wake w", "cfd": cfd_w, "holtrop": hp.get("w"), "range": rng.get("w")},
             {"name": "thrust deduction t", "cfd": _f(pw.get("t")) if pw else None, "holtrop": hp.get("t"), "range": rng.get("t"), "cfd_range": t_rng},
             {"name": "η_R", "cfd": _f(pw.get("eta_R")) if pw else None, "holtrop": hp.get("eta_R"), "range": rng.get("eta_R")}]
    rows = []
    for it in items:
        r = it["range"]
        cfd_txt = g(it["cfd"], "{:.3f}") + (f" ({it['cfd_range'][0]:.3f} to {it['cfd_range'][1]:.3f})" if it.get("cfd_range") else "")
        v = verdict(it["cfd"], r)
        if it.get("cfd_range") and r:
            v = verdict(it["cfd_range"][1], r) if verdict(it["cfd_range"][0], r) != verdict(it["cfd_range"][1], r) else v
            v = "below to " + v if v != "below" and verdict(it["cfd_range"][0], r) == "below" else v
        rows.append([it["name"], cfd_txt, g(it["holtrop"], "{:.3f}"), f"{r[0]:g} – {r[1]:g}" if r else "—", v])
    if pw:
        eh_h = (1 - (_f(hp.get("t")) or 0)) / (1 - (_f(hp.get("w")) or 0)) if hp else None
        rows.append(["η_H", g(sh.get("eta_H") if sh else pw.get("eta_H"), "{:.3f}"), g(eh_h, "{:.3f}"), "—", "—"])
    if nm.get("w_nominal") is not None:
        rows.append(["nominal wake w_n (CFD, model)", g(nm.get("w_nominal"), "{:.3f}"), "—", "—", "the towed hull's wake at the disk, no propeller"])
    blocks = [_tab(["Factor", "CFD (this run)", str(hp.get("method") or "Holtrop").split(",")[0], f"Typical ({TYPICAL_SOURCE})", "CFD vs typical"], rows,
                   [1.6, 1.0, 1.4, 1.4, 1.6], "The propulsion factors in context")]
    low = [r[0] for r in rows[:2] if str(r[4]).startswith("below")]
    if pw and low:
        said = " and ".join(f"{r[0]} is {'below' if r[4] == 'below' else str(r[4]).replace('below to inside', 'below or just inside')} it"
                            for r in rows[:2] if str(r[4]).startswith("below"))
        blocks.append(_p(f"Against the typical range, the CFD's {said}. The typical ranges and Holtrop's formulas come "
                         "from model tests of ships with their appendages: shafts, brackets or bossings, rudders. This run models the "
                         "bare hull with ideal body-force disks, which leaves out the appendages' own wake and their share of the "
                         "suction; so its t and w are the bare hull's. Whether the difference is only that is not shown here: a run "
                         "with the appendages would tell."))
    fp = _fig(figure_factors(run, items), "The wake, the thrust deduction and η_R: the typical range (grey), Holtrop's value and this run's.")
    if fp:
        blocks.append(fp)
    return {"id": "prop-context", "title": "The propulsion factors in context", "blocks": blocks}


def _recommendation(run: Run) -> Optional[Dict[str, Any]]:
    d = run.design
    if not d:
        return None
    b, f, rm, rq, s = d.get("basis") or {}, d.get("factors") or {}, d.get("room") or {}, d.get("required") or {}, d.get("settings") or {}
    rec = d.get("recommended") or {}
    N = int(d.get("n_propellers") or run.N)
    pool = d.get("candidates_at_shaft_speed") or d.get("candidates") or []
    blocks: List[Dict[str, Any]] = []
    dch = d.get("diameter_choice") or {}
    if dch.get("why"):
        blocks.append(_p("The diameter: " + str(dch["why"]) + "."))
    if d.get("rpm_note"):
        blocks.append(_call("Shaft speed", str(d["rpm_note"]), "navy"))
    # the basis
    line = str(s.get("cavitation_line") or "5")
    rows = [["Designed for", f"{b.get('at')}: V {g(b.get('V'), '{:.4g}')} m/s ({g(b.get('knots'), '{:.3g}')} kn)"],
            ["Resistance R_T / effective power P_E", f"{_fo(b.get('R_T'))} / {_pw(b.get('P_E'))}: {b.get('R_T_source')}"],
            ["Wake w and thrust deduction t", f"{g(f.get('w'), '{:.4f}')} and {g(f.get('t'), '{:.4f}')}: {f.get('source')}"],
            ["Hull efficiency η_H", g(f.get("eta_H"), "{:.4f}")],
            ["Propellers N", f"{N}" + (" (twin screws: each carries 1/2 of the thrust)" if N >= 2 else "")],
            ["Thrust asked T = R_T / ((1 − t) N)", f"{_fo(rq.get('T'))} each" + (f", {_fo(rq.get('T_total'))} in total" if N >= 2 else "")],
            ["Speed of advance V_A = V (1 − w)", f"{g(rq.get('V_A'), '{:.4g}')} m/s"],
            ["Diameter D", f"{g(rm.get('D'), '{:.4g}')} m (D/T {g(rm.get('D_over_T'), '{:.3f}')}): the largest that keeps the clearances at "
                          f"this stern, from {g(rm.get('max_diameter_over_T'), '{:.2f}')} T down"],
            ["Shaft immersion h", f"{g(rq.get('h_shaft'), '{:.4g}')} m under the still water"],
            ["Blade numbers tried", ", ".join(str(int(z)) for z in (s.get("blades") or [])) or "—"],
            ["Cavitation criterion", f"Burrill's {line} % back-cavitation line at 0.7 R"],
            ["Keller's constant K", g(s.get("keller_K"), "{:.2g}") if s.get("keller_K") is not None else ("0.1 (twin screws)" if N >= 2 else "0.2 (single screw)")],
            ["Tie tolerance / preferred blade number", f"{100 * float(s.get('tie_tolerance') or 0):.1f} % / " + (str(s.get("prefer_blades")) if s.get("prefer_blades") else "none")]]
    if s.get("shaft_rpm"):
        rows.append(["Shaft speed given", f"{g(s['shaft_rpm'], '{:.4g}')} rpm (the diameter then {g(s.get('behind_diameter_factor'), '{:.2f}')} of the open-water optimum, at most the room)"])
    blocks.append(_tab(["Item", "Value"], rows, [1.6, 3.4], "The design basis"))
    # the procedure, as the code does it
    blocks.append(_bul([
        "For each blade number Z: start from Keller's minimum blade-area ratio for the thrust and the shaft's immersion "
        "(rounded up to 0.05), within the B-series' range for Z.",
        ("At the shaft speed given, the pitch ratio that gives the thrust; otherwise, at" if s.get("shaft_rpm") else "At")
        + " the diameter, the pitch ratio P/D (0.5 to 1.4) with the best open-water efficiency η_0 that delivers the thrust at V_A "
          "(the B-series polynomials).",
        f"Burrill's check at 0.7 R at that operating point; while the thrust loading τ_c is above the {line} % line, the blade area is "
        "raised by 0.05 and the pitch found again.",
        "A candidate passes when it is below the line within the series, and Keller's minimum is within the series. An optimum "
        "at the series' pitch edge (0.5 or 1.4) lies outside the tested propellers: it is used only if nothing else passes.",
        "η_D = η_0 η_H η_R of each candidate gives its delivered power, P_D = P_E / η_D; of those that pass, the highest η_D wins.",
        f"Candidates within {100 * float(s.get('tie_tolerance') or 0):.1f} % of the best η_D count as equal; then a preferred blade number decides "
        "(five for a conventional single-screw stern, ABS; none for twin screws, ABS)."], numbered=True))
    # the decision matrix
    if pool:
        blocks.append(_matrix(d, pool, N, line))
        blocks.append(_area_steps(pool, line))
    # the reasons
    why = _why(run, d, pool, N, line)
    if why:
        blocks.append(_p("Why this propeller:"))
        blocks.append(_bul(why))
    # the basis matters: the same design on Holtrop's factors
    sens = _sensitivity(d, N)
    if sens:
        blocks += sens
    fb = _fig(figure_burrill(run), f"Burrill's chart: the thrust loading τ_c of each candidate against the cavitation number at 0.7 R, with "
                                   f"the 2.5, 5 and 10 % back-cavitation lines; the star is the recommended propeller, the crosses the "
                                   f"blade areas tried before it.")
    if fb:
        blocks.append(fb)
    if d.get("figure"):
        fd = _fig(d["figure"], "Left: the recommended propeller's open-water curves and operating point. Right: η_D and the delivered "
                               "power of each candidate.", work=run.work)
        if fd:
            blocks.append(fd)
    if rec:
        ch = _power_chain(run, _f(rec.get("P_D_W")), N, "From the delivered power to the engine rating (the recommended propeller)")
        if ch:
            blocks.append(ch)
    blocks.append(_p("Not assessed by these design data (for the propeller designer): the blade sections and strength, "
                     "skew and the cavitation types Burrill's chart does not cover (sheet extent, tip vortex, erosion), the hull "
                     "pressure pulses and the vibration margins (the hull's and the shafting's natural frequencies are not known "
                     "here), noise, and the matching to the engine and gearbox."))
    if d.get("blade_number_note"):
        blocks.append(_p(str(d["blade_number_note"])))
    if d.get("out_of_scope"):
        blocks.append(_p("Out of scope of this tool: " + str(d["out_of_scope"])))
    if not rec and d.get("no_recommendation"):
        blocks.insert(0, _call("No recommendation", str(d["no_recommendation"]), "danger"))
    return {"id": "prop-recommendation", "title": "The propeller recommendation", "blocks": blocks}


def _rank(pool: List[dict]) -> Dict[int, int]:
    ok = [c for c in pool if c.get("passes")]
    inside = [c for c in ok if not c.get("at_series_edge")] or ok
    order = sorted(inside, key=lambda c: -float(c.get("eta_D") or 0))
    return {id(c): i + 1 for i, c in enumerate(order)}


def _matrix(d: dict, pool: List[dict], N: int, line: str) -> Dict[str, Any]:
    rec = d.get("recommended") or {}
    best = max((float(c.get("eta_D") or 0) for c in pool if c.get("passes")), default=None)
    rank = _rank(pool)

    def is_rec(c):
        return bool(rec) and int(c["Z"]) == int(rec["Z"]) and abs(float(c.get("AE_A0") or 0) - float(rec["AE_A0"])) < 1e-9 and c.get("passes")

    def col(fn):
        return [fn(c) for c in pool]
    yes = lambda b: "yes" if b else "NO"  # noqa: E731
    rows = [
        ["Blades Z", *col(lambda c: str(c["Z"]))],
        ["Blade-area ratio A_E/A_0 (chosen)", *col(lambda c: g(c.get("AE_A0"), "{:.2f}"))],
        ["Keller's minimum A_E/A_0", *col(lambda c: g(c.get("AE_keller"), "{:.3f}"))],
        [f"Burrill's minimum A_E/A_0 ({line} %)", *col(lambda c: g((c.get("burrill") or {}).get("AE_min"), "{:.3f}"))],
        ["Series range of A_E/A_0", *col(lambda c: "–".join(g(v, "{:.2f}") for v in (c.get("AE_series") or [])) or "—")],
        ["Pitch ratio P/D (best η_0)", *col(lambda c: g(c.get("P_D"), "{:.3f}"))],
        ["P/D at the series' edge (0.5 / 1.4)", *col(lambda c: "yes" if c.get("at_series_edge") else "no")],
        ["Diameter D [m]", *col(lambda c: g(c.get("D"), "{:.4g}"))],
        ["Rate of revolutions [rpm]", *col(lambda c: g(c.get("rpm"), "{:.4g}"))],
        ["Advance ratio J", *col(lambda c: g(c.get("J"), "{:.3f}"))],
        ["K_T / 10 K_Q", *col(lambda c: f"{g(c.get('KT'), '{:.3f}')} / {g(10 * (_f(c.get('KQ')) or 0), '{:.3f}') if c.get('KQ') is not None else '—'}")],
        ["Open-water efficiency η_0", *col(lambda c: g(c.get("eta_0"), "{:.4f}"))],
        ["η_H × η_R", *col(lambda c: f"{g(c.get('eta_H'), '{:.3f}')} × {g(c.get('eta_R'), '{:.3f}')}")],
        ["Quasi-propulsive efficiency η_D", *col(lambda c: g(c.get("eta_D"), "{:.4f}"))],
        ["η_D against the best", *col(lambda c: ("best" if abs(float(c["eta_D"]) - best) < 1e-12 else _pct((float(c["eta_D"]) - best) / best))
                                      if (best and c.get("eta_D")) else "—")],
        ["Delivered power P_D, total", *col(lambda c: _pw(c.get("P_D_W")))],
        ["P_D per shaft" if N >= 2 else "Brake power P_B", *col(lambda c: _pw(c.get("P_D_shaft_W") if N >= 2 else c.get("P_B_W")))],
        ["Engine rating (MCR) per shaft" if N >= 2 else "Engine rating (MCR)", *col(lambda c: _pw(c.get("P_MCR_shaft_W") if N >= 2 else c.get("P_MCR_W")))],
        ["Torque per shaft [kN·m]", *col(lambda c: g((_f(c.get("Q")) or 0) / 1e3, "{:.4g}") if c.get("Q") is not None else "—")],
        ["Cavitation number σ_0.7R", *col(lambda c: g((c.get("burrill") or {}).get("sigma_07R"), "{:.3f}"))],
        ["Thrust loading τ_c / the line's", *col(lambda c: f"{g((c.get('burrill') or {}).get('tau_c'), '{:.3f}')} / {g((c.get('burrill') or {}).get('tau_limit'), '{:.3f}')}")],
        ["Burrill margin (+: below the line)", *col(lambda c: _pct((c.get("burrill") or {}).get("margin")))],
        ["Tip speed [m/s]", *col(lambda c: g(c.get("tip_speed"), "{:.3g}"))],
        ["Blade-rate frequency Z n [Hz]", *col(lambda c: g(c.get("blade_rate_Hz"), "{:.3g}"))],
        ["Keller within the series", *col(lambda c: yes((_f(c.get("AE_keller")) or 9) <= ((c.get("AE_series") or [0, 9])[1] + 1e-9)))],
        [f"Below Burrill's {line} % line", *col(lambda c: yes(c.get("cavitation_ok")))],
        ["Passes", *col(lambda c: yes(c.get("passes")))],
        ["Rank by η_D (of those that pass)", *col(lambda c: str(rank.get(id(c), "—")))],
        ["Outcome", *col(lambda c: "RECOMMENDED" if is_rec(c) else ("; ".join(c.get("reasons") or []) or ("passes" if c.get("passes") else "fails")))]]
    names = [_name(c["Z"], c.get("AE_A0")) for c in pool]
    w = [2.4] + [1.4] * len(pool)
    return _tab(["Criterion"] + names, rows, w, "The decision matrix: every candidate against every criterion")


def _area_steps(pool: List[dict], line: str) -> Dict[str, Any]:
    rows = []
    for c in pool:
        tr = c.get("area_trail") or []
        for i, t in enumerate(tr):
            last = i == len(tr) - 1
            rows.append([f"B{c['Z']}", g(t["AE_A0"], "{:.2f}"), g(t["P_D"], "{:.3f}"), g(t["rpm"], "{:.4g}"), g(t["eta_0"], "{:.4f}"),
                         f"{g(t['tau_c'], '{:.3f}')} / {g(t['tau_limit'], '{:.3f}')}", _pct(t["margin"]),
                         ("kept" if (last and t["margin"] >= 0) else ("the series' largest: fails" if last else "above the line: raise the area"))])
        if not tr:
            rows.append([f"B{c['Z']}", g(c.get("AE_A0"), "{:.2f}"), g(c.get("P_D"), "{:.3f}"), g(c.get("rpm"), "{:.4g}"), g(c.get("eta_0"), "{:.4f}"),
                         "—", _pct((c.get("burrill") or {}).get("margin")), "(steps not recorded in this run's data)"])
    return _tab(["Z", "A_E/A_0 tried", "P/D", "rpm", "η_0", "τ_c / line", "Margin", "Decision"], rows, [0.6, 1.0, 0.8, 0.8, 0.8, 1.2, 0.9, 2.2],
                f"How each blade area was reached (Keller's minimum first, then 0.05 steps until below Burrill's {line} % line)")


def _why(run: Run, d: dict, pool: List[dict], N: int, line: str) -> List[str]:
    rec = d.get("recommended") or {}
    if not rec or not pool:
        return []
    s = d.get("settings") or {}
    dec = d.get("decision") or {}
    passing = [c for c in pool if c.get("passes")]
    failing = [c for c in pool if not c.get("passes")]
    rc = next((c for c in passing if int(c["Z"]) == int(rec["Z"]) and abs(float(c["AE_A0"]) - float(rec["AE_A0"])) < 1e-9), None)
    if rc is None:
        return []
    out = []
    out.append(f"Feasible: {len(passing)} of {len(pool)} blade numbers pass every check ("
               + ", ".join(_name(c["Z"], c["AE_A0"]) for c in passing) + ")"
               + (". Out: " + "; ".join(f"B{c['Z']}: " + ", ".join(c.get("reasons") or ["fails"]) for c in failing) if failing else "")
               + ".")
    order = sorted(passing, key=lambda c: -float(c["eta_D"]))
    best = float(order[0]["eta_D"])
    out.append("Ranked by η_D, which sets the delivered power for the same effective power: "
               + ", ".join(f"{_name(c['Z'], c['AE_A0'])} {float(c['eta_D']):.3f}" + ("" if c is order[0] else f" ({100 * (float(c['eta_D']) - best) / best:+.1f} %)")
                           for c in order) + ".")
    eh = {round(float(c.get("eta_H") or 0), 9) for c in passing}
    er = {round(float(c.get("eta_R") or 0), 9) for c in passing}
    e0 = sorted(passing, key=lambda c: -float(c["eta_0"]))
    if len(eh) == 1 and len(er) == 1:
        out.append(f"η_H and η_R are the same for every candidate here (η_H {float(passing[0]['eta_H']):.3f}, η_R {float(passing[0]['eta_R']):.3f}), so the "
                   f"ranking is that of the open-water efficiency η_0: {_name(e0[0]['Z'], e0[0]['AE_A0'])} has the highest, {float(e0[0]['eta_0']):.4f}, "
                   f"against {float(e0[-1]['eta_0']):.4f} to {float(e0[1]['eta_0']):.4f} for the others.")
    else:
        e0_txt = ", ".join("B%d %.4f" % (int(c["Z"]), float(c["eta_0"])) for c in e0)
        out.append("η_R differs between the candidates (Holtrop's η_R depends on the blade area and the pitch), so η_D is not "
                   f"η_0's ranking alone: η_0 {e0_txt}.")
    tr = rc.get("area_trail") or []
    if tr:
        first = tr[0]
        if len(tr) > 1:
            prev = tr[-2]
            out.append(f"Its blade area {float(rc['AE_A0']):.2f} is set by cavitation, not by Keller's minimum ({float(rc['AE_keller']):.3f}): "
                       f"at {float(prev['AE_A0']):.2f} it is {abs(100 * float(prev['margin'])):.1f} % above Burrill's {line} % line, at "
                       f"{float(rc['AE_A0']):.2f} {100 * float(rc['burrill']['margin']):.1f} % below it. A larger area costs efficiency "
                       f"(η_0 {float(first['eta_0']):.4f} at {float(first['AE_A0']):.2f}, {float(rc['eta_0']):.4f} at {float(rc['AE_A0']):.2f}).")
        else:
            out.append(f"Its blade area {float(rc['AE_A0']):.2f} is the first one tried (Keller's minimum {float(rc['AE_keller']):.3f}, rounded up within the "
                       f"series), and it is already {100 * float(rc['burrill']['margin']):.1f} % below Burrill's {line} % line.")
    rm = d.get("room") or {}
    out.append(f"Its diameter, {float(rc['D']):.4g} m, is the same for every candidate: the largest the stern allows with the clearances "
               f"(D/T {g(rm.get('D_over_T'), '{:.3f}')}; {g(rm.get('max_diameter_over_T'), '{:.2f}')} T was asked). Its pitch ratio "
               f"{float(rc['P_D']):.3f} is the one with the best η_0 for the thrust at that diameter, giving {float(rc['rpm']):.4g} rpm.")
    tol = float(s.get("tie_tolerance") or 0.0)
    near = [c for c in passing if float(c["eta_D"]) >= best * (1 - tol) and c is not order[0]]
    pref = s.get("prefer_blades")
    # the tie rule decided when it says so, or (design data from before 0.18.0) when the recommended is not the best eta_D
    if str(dec.get("decided_by") or "").startswith("blade") or rc is not order[0]:
        gap = 100 * (best - float(rc["eta_D"])) / best
        out.append(f"The tie rule decided: candidates within {100 * tol:.1f} % of the best η_D count as equal, and {pref} blades are preferred"
                   + (" for a conventional single-screw stern (ABS)" if N == 1 and str(pref) == "5" else " (propeller_design.prefer_blades)")
                   + f", so {_name(rc['Z'], rc['AE_A0'])} was chosen over {_name(order[0]['Z'], order[0]['AE_A0'])}, {gap:.1f} % below it in η_D "
                   f"({_pw(float(rc['P_D_W']) - float(order[0]['P_D_W']))} more delivered power).")
    elif near:
        out.append(f"{', '.join(_name(c['Z'], c['AE_A0']) for c in near)} {'is' if len(near) == 1 else 'are'} within the {100 * tol:.1f} % tie tolerance, "
                   + (f"but no blade number is preferred ({'twin screws, ABS' if N >= 2 else 'prefer_blades none'}), so the highest η_D stands." if pref is None
                      else f"and the preferred blade number ({pref}) is not among them, so the highest η_D stands."))
    else:
        nxt = order[1] if len(order) > 1 else None
        out.append("No other candidate is within the " + f"{100 * tol:.1f} % tie tolerance"
                   + (f" (the nearest, {_name(nxt['Z'], nxt['AE_A0'])}, is {100 * (best - float(nxt['eta_D'])) / best:.1f} % below)" if nxt else "")
                   + (", and no blade number is preferred for twin screws (ABS)" if (N >= 2 and pref is None) else "")
                   + ": the highest η_D decides.")
    if len(order) > 1:
        spread = (best - float(order[-1]["eta_D"])) / best
        P_lo, P_hi = float(order[0]["P_D_W"]), max(float(c["P_D_W"]) for c in order)
        txt = (f"How close it is: the feasible candidates span {100 * spread:.1f} % of η_D, {_pw(P_hi - P_lo)} on {_pw(P_lo)}. A choice this close "
               "is decided by the efficiency only because nothing else is computed; the other criteria below can outweigh it.")
        alt = ((d.get("alternatives") or {}).get("holtrop")) or {}
        ar = alt.get("recommended") or {}
        if ar:
            dp = (float(ar["P_D_W"]) - float(rec["P_D_W"])) / float(rec["P_D_W"])
            same = int(ar["Z"]) == int(rec["Z"]) and abs(float(ar["AE_A0"]) - float(rec["AE_A0"])) < 1e-9
            txt += (f" The basis matters more: on Holtrop's factors (w {float(alt['w']):.3f}, t {float(alt['t']):.3f}) the delivered power is "
                    f"{_pw(ar['P_D_W'])}, {100 * dp:+.1f} %, and the choice " + ("is the same propeller" if same else f"becomes {_name(ar['Z'], ar['AE_A0'])}")
                    + f" at P/D {float(ar['P_D']):.3f} and {float(ar['rpm']):.4g} rpm.")
            mg = [float(c["margin"]) for c in alt.get("candidates") or [] if c.get("passes") and c.get("margin") is not None]
            if mg:
                txt += (f" On that basis the heavier thrust leaves every candidate {100 * min(mg):.1f} to {100 * max(mg):.1f} % below Burrill's line, "
                        "so the blade areas have little cavitation reserve if the appendages raise the wake and the thrust deduction as "
                        "Holtrop's statistics expect.")
        out.append(txt)
    oc = sorted(passing, key=lambda c: -float((c.get("burrill") or {}).get("margin") or -9))
    out.append("The other criteria, for the designer's judgement (computed, but not part of the rule): cavitation margin "
               + ", ".join(f"B{c['Z']} {_pct((c.get('burrill') or {}).get('margin'))}" for c in oc)
               + "; shaft speed and torque per shaft "
               + ", ".join(f"B{c['Z']} {float(c['rpm']):.4g} rpm / {(_f(c.get('Q')) or 0) / 1e3:.4g} kN·m" for c in passing)
               + " (a lower speed means a higher torque for the same power: a heavier shaft and gearbox); blade-rate frequency Z n "
               + ", ".join(f"B{c['Z']} {float(c['blade_rate_Hz']):.3g} Hz" for c in passing)
               + " (ABS asks it to be at least 20 % from the hull's and the shafting's natural frequencies, which are not known here).")
    room_tip = _f(((run.params.get("propeller") or {}).get("room") or {}).get("tip_clearance_over_D"))
    if room_tip is not None and room_tip <= 0.26:
        out.append(f"The tip clearance is at the minimum asked ({room_tip:.2f} D), so the hull's pressure pulses need a check before the "
                   "blade number is fixed; this tool does not compute them.")
    out.append("What would change the choice: a shaft speed given (propeller_design.shaft_rpm, for a chosen engine and gearbox), "
               "a preferred blade number (propeller_design.prefer_blades), another cavitation line (cavitation_line: 10 % for modern "
               "sections, ABS), another wake basis (wake_source), or the propulsion factors of a run with the appendages.")
    return out


def _sensitivity(d: dict, N: int) -> List[Dict[str, Any]]:
    alt = ((d.get("alternatives") or {}).get("holtrop")) or {}
    if not alt or alt.get("error"):
        return []
    rec, ar = d.get("recommended") or {}, alt.get("recommended") or {}
    f = d.get("factors") or {}
    rows = [["w / t", f"{g(f.get('w'), '{:.4f}')} / {g(f.get('t'), '{:.4f}')}", f"{g(alt.get('w'), '{:.4f}')} / {g(alt.get('t'), '{:.4f}')}"],
            ["Thrust asked, each", _fo((d.get("required") or {}).get("T")), _fo((alt.get("required") or {}).get("T"))],
            ["Recommended", _name(rec.get("Z"), rec.get("AE_A0")) if rec else "none", _name(ar.get("Z"), ar.get("AE_A0")) if ar else "none"],
            ["P/D / rpm", f"{g(rec.get('P_D'), '{:.3f}')} / {g(rec.get('rpm'), '{:.4g}')}", f"{g(ar.get('P_D'), '{:.3f}')} / {g(ar.get('rpm'), '{:.4g}')}"],
            ["η_D", g(rec.get("eta_D"), "{:.4f}"), g(ar.get("eta_D"), "{:.4f}")],
            ["P_D total", _pw(rec.get("P_D_W")), _pw(ar.get("P_D_W"))]]
    if N >= 2:
        rows.append(["MCR per shaft", _pw(rec.get("P_MCR_shaft_W")), _pw(ar.get("P_MCR_shaft_W"))])
    for c in alt.get("candidates") or []:
        mine = next((x for x in (d.get("candidates") or []) if int(x["Z"]) == int(c["Z"])), None)
        rows.append([f"B{c['Z']}: η_D, Burrill margin", f"{g((mine or {}).get('eta_D'), '{:.4f}')}, {_pct(((mine or {}).get('burrill') or {}).get('margin'))}",
                     f"{g(c.get('eta_D'), '{:.4f}')}, {_pct(c.get('margin'))}"])
    return [_p("The same design on Holtrop's propulsion factors instead of this run's, everything else equal: how much the basis matters."),
            _tab(["", f"This basis ({_short(f.get('source'))})", "Holtrop's factors"], rows, [1.8, 1.6, 1.6], "The recommendation on two bases")]


def _symbols() -> Dict[str, Any]:
    rows = [["N", "propellers on the ship"], ["n, rpm", "rate of revolutions"], ["D, R, r_h", "diameter, radius, hub radius ratio"],
            ["T, Q", "thrust, torque (of each propeller)"], ["V, V_A", "ship speed, speed of advance (the flow into the propeller)"],
            ["J = V_A/(n D)", "advance ratio"], ["K_T = T/(ρ n² D⁴), K_Q = Q/(ρ n² D⁵)", "thrust and torque coefficients"],
            ["η_0 = J K_T/(2π K_Q)", "open-water efficiency"], ["t", "thrust deduction: the hull's added drag over the thrust"],
            ["w, w_T, w_n", "wake fraction: effective (thrust identity), nominal (no propeller)"], ["η_H = (1 − t)/(1 − w)", "hull efficiency"],
            ["η_R", "relative rotative efficiency (behind-hull over open-water torque)"], ["η_D = η_0 η_H η_R = P_E/P_D", "quasi-propulsive efficiency"],
            ["P_E, P_D, P_B", "effective, delivered and brake power"], ["MCR", "the engine's maximum continuous rating"],
            ["R_T0, R_sp", "the bare hull's resistance; the self-propelled hull's"], ["F_D", "skin-friction correction: the model's excess friction (ITTC-78)"],
            ["C_TS, C_FM, C_FS", "the ship's total and the model's and ship's friction coefficients"], ["λ", "scale ratio, ship / model"],
            ["A_E/A_0", "expanded blade-area ratio"], ["P/D", "pitch ratio"], ["σ_0.7R, τ_c", "Burrill's cavitation number and thrust loading at 0.7 R"]]
    return {"id": "prop-symbols", "title": "Propulsion symbols", "blocks": [_tab(["Symbol", "Meaning"], rows, [1.6, 3.4])]}


# ------------------------------------------------------------------------------------------------------------ public
def chapter(work, results: Optional[dict] = None, params: Optional[dict] = None, cfg: Optional[dict] = None) -> List[Dict[str, Any]]:
    """The propulsion chapter of a run folder; [] when the run has neither a propeller point nor design data."""
    run = Run(work, results, params, cfg)
    if not run.pw and not run.design:
        return []
    out = []
    for fn in (_summary, _arrangement, _model, _procedure, _choice, _point, _ship, _context, _recommendation):
        try:
            sec = fn(run)
        except Exception as exc:                                  # a section that fails says so; the others stay
            sec = {"id": f"prop-{fn.__name__.strip('_')}", "title": fn.__name__.strip("_").replace("_", " ").capitalize(),
                   "blocks": [_p(f"This section could not be made: {type(exc).__name__}: {exc}")]}
        if sec and sec.get("blocks"):
            sec["blocks"] = [b for b in sec["blocks"] if b]
            out.append(sec)
    out.append(_symbols())
    return out
