"""
yplus.py — prism-layer calculator and y+ statistics for the hull boundary layer.

The calculator answers the question the meshing engineer asks before every run:
*how high must the first prism layer be so that the wall cells sit at the y+ the
turbulence model wants, at the highest speed of the sweep?*

Flat-plate estimate (ITTC-57 friction line, the same line the resistance
decomposition uses):

    Re      = rho V L / mu
    C_F     = 0.075 / (log10 Re - 2)^2
    tau_w   = 0.5 rho V^2 C_F                 (mean wall shear stress on the hull)
    u_tau   = sqrt(tau_w / rho) = V sqrt(C_F / 2)
    y_c     = y+ nu / u_tau                   (distance of the first cell centroid)
    h_1     = 2 y_c                           (height of the first prism layer)

The relation is used both ways: a target y+ gives the first height, and a first
height gives the y+ every speed of the sweep will produce.  Because y+ grows
roughly with V^0.9, sizing the layer for the *highest* speed keeps every lower
speed below the target, which is what the user asked for.

Everything is plain Python/NumPy so the GUI can evaluate it live while the user
types.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import naval_arch as na


# --------------------------------------------------------------------------------------
# flat-plate wall quantities
# --------------------------------------------------------------------------------------
def _bollard_ref_speed(length: float) -> float:
    """Slipstream-induced reference speed [m/s] for boundary-layer sizing at static bollard (V == 0)."""
    return max(0.35 * math.sqrt(9.81 * max(float(length), 0.1)), 0.5)


def wall_quantities(speed: float, length: float, rho: float, mu: float, *, allow_bollard: bool = False) -> Dict[str, float]:
    """Re, C_F (ITTC-57), tau_w, u_tau and nu for a hull of waterline length ``length``."""
    if (speed < 0.0 if allow_bollard else speed <= 0.0) or length <= 0.0 or rho <= 0.0 or mu <= 0.0:
        raise ValueError(f"speed, length, rho and mu must all be positive (got V={speed}, L={length}, rho={rho}, mu={mu})")
    v_eff = float(speed) if float(speed) > 1e-9 else _bollard_ref_speed(length)
    re = na.reynolds_number(v_eff, length, rho, mu)
    cf = na.ittc57_cf(re)
    tau_w = 0.5 * rho * v_eff**2 * cf
    u_tau = math.sqrt(tau_w / rho)
    return {"Re": re, "Cf": cf, "tau_w": tau_w, "u_tau": u_tau, "nu": mu / rho}


def first_cell_centroid_for_yplus(yplus: float, speed: float, length: float, rho: float, mu: float) -> float:
    """Wall-normal distance ``y_1 = y+ * nu / u_tau`` [m] of the first cell centroid."""
    w = wall_quantities(speed, length, rho, mu, allow_bollard=(speed == 0.0))
    return float(yplus) * w["nu"] / w["u_tau"]


def first_height_for_yplus(yplus: float, speed: float, length: float, rho: float, mu: float) -> float:
    """Height of the first prism layer (metres, ``h_1 = 2 * y_1``) that puts the cell centroid at ``yplus``."""
    return 2.0 * first_cell_centroid_for_yplus(yplus, speed, length, rho, mu)


def yplus_for_first_height(first_height: float, speed: float, length: float, rho: float, mu: float) -> float:
    """y+ of the first cell centroid for a given first layer height (metres)."""
    w = wall_quantities(speed, length, rho, mu, allow_bollard=(speed == 0.0))
    return 0.5 * first_height * w["u_tau"] / w["nu"]


def boundary_layer_thickness(speed: float, length: float, rho: float, mu: float) -> float:
    """Turbulent flat-plate boundary-layer thickness at x = L  (Schlichting: 0.37 L Re^-1/5)."""
    v_eff = float(speed) if float(speed) > 1e-9 else _bollard_ref_speed(length)
    re = na.reynolds_number(v_eff, length, rho, mu)
    return 0.37 * length / re**0.2


# --------------------------------------------------------------------------------------
# prism stack design
# --------------------------------------------------------------------------------------
@dataclass
class PrismDesign:
    speed: float
    length: float
    rho: float
    mu: float
    target_yplus: float
    Re: float
    Cf: float
    tau_w: float
    u_tau: float
    first_height: float          # m
    n_layers: int
    growth: float
    total_thickness: float       # m
    last_height: float           # m
    bl_thickness: float          # m, flat-plate estimate at x = L
    bl_coverage: float           # total_thickness / bl_thickness
    surface_size: Optional[float]  # m, hull face size the stack transitions into
    transition_ratio: Optional[float]  # last_height / surface_size (aim 0.5 .. 1)
    yplus_by_speed: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    rules: List[str] = field(default_factory=list)   # how the target y+ and the layer count were chosen

    def as_dict(self) -> dict:
        d = asdict(self)
        d["first_centroid_y"] = 0.5 * float(self.first_height)
        return d


def layers_until(first_height: float, growth: float, thickness: Optional[float], last_height: Optional[float],
                 n_min: int = 3, n_max: int = 40) -> int:
    """Smallest layer count whose stack reaches ``thickness`` *or* whose last layer
    reaches ``last_height`` (whichever comes first), clamped to [n_min, n_max]."""
    n = n_min
    while n < n_max:
        total = na.prism_band_thickness(first_height, n, growth)
        last = first_height * growth ** (n - 1)
        if (thickness is not None and total >= thickness) or (last_height is not None and last >= last_height):
            break
        n += 1
    return int(n)


def design_prism_layers(speed: float, length: float, rho: float, mu: float, target_yplus: float = 50.0,
                        growth: float = 1.2, n_layers: Optional[int] = None, surface_size: Optional[float] = None,
                        other_speeds: Iterable[float] = (), first_height: Optional[float] = None, n_max: int = 40) -> PrismDesign:
    """Size a uniform-growth prism stack on the hull for a target y+ at ``speed``.

    ``n_layers`` None: the count is chosen so that the stack covers the estimated
    boundary-layer thickness or the last layer reaches ~0.8 x the surface mesh size
    (whichever first), between 3 and 40 layers.  ``first_height`` (metres) fixes the
    first layer instead of deriving it from the target y+; the reported target y+ is
    then the value that height produces at ``speed``.
    """
    w = wall_quantities(speed, length, rho, mu, allow_bollard=True)
    fixed_notes: List[str] = []
    if first_height:
        h1 = float(first_height)
        target_yplus = yplus_for_first_height(h1, speed, length, rho, mu)
        fixed_notes.append("first height fixed in the config; the target y+ shown is the value it produces")
    else:
        h1 = 2.0 * target_yplus * w["nu"] / w["u_tau"]
    delta = boundary_layer_thickness(speed, length, rho, mu)
    if n_layers is None:
        n_layers = layers_until(h1, growth, delta, 0.8 * surface_size if surface_size else None, n_max=n_max)
    n_layers = int(max(1, n_layers))
    total = na.prism_band_thickness(h1, n_layers, growth)
    last = h1 * growth ** (n_layers - 1)
    notes: List[str] = list(fixed_notes)
    if target_yplus < 5:
        notes.append("wall-resolved target (y+ < 5): SST runs in low-Re mode; expect many more cells")
    elif 5 <= target_yplus < 30:
        notes.append("y+ between 5 and 30 lies in the buffer layer; Fluent's automatic wall treatment blends, but 30-100 or < 1 is the safer choice")
    if surface_size and last > 1.5 * surface_size:
        notes.append("last prism layer is much larger than the surface mesh size: reduce the growth rate or the layer count")
    if surface_size and last < 0.3 * surface_size:
        notes.append("last prism layer is much smaller than the surface mesh size: the transition into the poly-hexcore core will be abrupt")
    if total < 0.3 * delta:
        notes.append("the stack covers less than 30 % of the estimated boundary layer; more layers or a higher growth rate are advisable")
    yplus_by_speed = {f"{v:.4g}": yplus_for_first_height(h1, v, length, rho, mu) for v in other_speeds}
    return PrismDesign(speed=speed, length=length, rho=rho, mu=mu, target_yplus=target_yplus, Re=w["Re"], Cf=w["Cf"],
                       tau_w=w["tau_w"], u_tau=w["u_tau"], first_height=h1, n_layers=n_layers, growth=growth, total_thickness=total,
                       last_height=last, bl_thickness=delta, bl_coverage=total / delta if delta > 0 else float("nan"),
                       surface_size=surface_size, transition_ratio=(last / surface_size) if surface_size else None,
                       yplus_by_speed=yplus_by_speed, notes=notes)


YPLUS_LOG_LOW, YPLUS_LOG_HIGH = 30.0, 300.0      # the log layer: where wall functions are valid
FIRST_CELL_OVER_DELTA = 0.2                       # the first cell must stay a small part of the boundary layer


def recommend_yplus(speeds: Sequence[float], length: float, rho: float, mu: float, features: Optional[dict] = None,
                    cb: Optional[float] = None, growth: float = 1.2) -> Dict[str, object]:
    """The hull y+ to aim for, worked out for any hull from its own numbers (length, speeds, fluid, form); no table
    of hulls.

    * Wall functions (first cell in the log layer, y+ 30-300) are the normal choice for resistance.  The target at
      the highest speed is set so that the lowest speed of a sweep still gives y+ >= 30 (with a 20 % margin; y+
      follows the friction velocity), never below 50 (the ITTC-recommended 30-100 band, centred), and rising with the
      Reynolds number at full scale (a first cell the prism stack can still reach).
    * Wall functions need the first cell to be a small part of the boundary layer (below 20 % of its flat-plate
      thickness at 10 % of the length, where it is thin) and the target to stay below 300: when either fails (small or
      slow models), a wall-resolved first cell (y+ about 1) is recommended instead.
    * The other approach is always given as the alternative, with its first cell and layer count; for full forms, an
      immersed transom or a run that ends abruptly, the wall-resolved first cell is noted as the better choice for the
      stern flow and the wake (wall functions are adequate for the resistance).
    """
    from . import autosize as az

    raw_list = [float(v) for v in speeds if v is not None]
    if not raw_list:
        raise ValueError("no speed")
    V = sorted(float(v) for v in raw_list if v > 1e-9)
    if not V:
        # Static bollard (all speeds == 0): size from slipstream reference velocity
        V = [_bollard_ref_speed(length)]
    v_lo, v_hi = V[0], V[-1]
    w = wall_quantities(v_hi, length, rho, mu, allow_bollard=True)
    Re = w["Re"]
    why: List[str] = []
    h_probe = 1e-4 * length
    ratio = yplus_for_first_height(h_probe, v_lo, length, rho, mu) / yplus_for_first_height(h_probe, v_hi, length, rho, mu)
    target = max(50.0, 1.2 * YPLUS_LOG_LOW / ratio)
    if ratio < 0.999:
        why.append(f"the speeds run from {v_lo:.3g} to {v_hi:.3g} m/s: y+ at the lowest is {ratio:.2f} of the highest, so the target at the "
                   f"highest is at least {1.2 * YPLUS_LOG_LOW / ratio:.0f} to keep every speed above {YPLUS_LOG_LOW:.0f}")
    y_re, rule = az.yplus_target(50.0, Re)
    if y_re > target:
        target = y_re
        why.append(f"Re {Re:.2g}: {rule}")
    # the boundary layer near the bow, where it is thinnest
    x = 0.1 * length
    re_x = rho * v_hi * x / mu
    delta_x = 0.37 * x * re_x ** -0.2
    cf_x = 0.0592 * re_x ** -0.2                       # local turbulent flat-plate friction
    u_tau_x = v_hi * math.sqrt(0.5 * cf_x)
    h_wf = 2.0 * target * w["nu"] / w["u_tau"]
    frac = h_wf / delta_x
    regime = "wall functions"
    if target > YPLUS_LOG_HIGH:
        regime = "wall resolved"
        why.append(f"a wall-function target of {target:.0f} would leave the log layer (above {YPLUS_LOG_HIGH:.0f})")
    elif frac > FIRST_CELL_OVER_DELTA:
        regime = "wall resolved"
        why.append(f"a first cell for y+ {target:.0f} ({1e3 * h_wf:.3g} mm) would be {100 * frac:.0f} % of the boundary layer at 0.1 L "
                   f"({1e3 * delta_x:.3g} mm thick): too coarse for wall functions on this hull and speed")
    else:
        why.append(f"Re {Re:.2g}: the boundary layer is thick enough for wall functions (the first cell is {100 * frac:.0f} % of it at 0.1 L, "
                   f"its edge at y+ {delta_x * u_tau_x / w['nu']:.0f} there)")
    form: List[str] = []
    ft = features or {}
    tr = ft.get("transom") or {}
    if cb is not None and cb >= 0.75:
        form.append(f"a full form (C_B {cb:.2f})")
    if tr.get("immersed"):
        form.append("an immersed transom")
    pb = ft.get("parallel_body")
    if pb and cb is not None and cb >= 0.7 and isinstance(pb, (list, tuple)) and len(pb) == 2 and abs(pb[1] - pb[0]) > 0.3 * length:
        form.append("a long parallel body ending in a short run")

    def design(y: float) -> PrismDesign:
        return design_prism_layers(v_hi, length, rho, mu, target_yplus=y, growth=growth, n_layers=None, n_max=60)

    wf, wr = design(target), design(1.0)
    rec = wr if regime == "wall resolved" else wf
    alt = wf if regime == "wall resolved" else wr
    alt_note = ("wall functions" if regime == "wall resolved" else
                "wall resolved: SST resolves the viscous sublayer; " + (f"better for the stern flow and the wake of {', '.join(form)}; " if form else "")
                + f"about {wr.n_layers} layers instead of {wf.n_layers}, so more cells and a slower solve")
    return {"recommended": float(rec.target_yplus), "regime": regime, "first_height_m": float(rec.first_height), "layers": int(rec.n_layers),
            "speed": v_hi, "Re": Re, "why": why, "form": form,
            "alternative": {"yplus": float(alt.target_yplus), "regime": "wall resolved" if regime == "wall functions" else "wall functions",
                            "first_height_m": float(alt.first_height), "layers": int(alt.n_layers), "note": alt_note}}


def recommendation_text(rec: Dict[str, object]) -> str:
    """One paragraph for the GUI and the checks."""
    a = rec["alternative"]
    return (f"Recommended for this hull: y+ {rec['recommended']:.0f} ({rec['regime']}), first cell {1e3 * rec['first_height_m']:.3g} mm, "
            f"about {rec['layers']} layers at {rec['speed']:.3g} m/s. Why: " + "; ".join(rec["why"]) + ". "
            f"Alternative: y+ {a['yplus']:.0f} ({a['note']}), first cell {1e3 * a['first_height_m']:.3g} mm.")


def design_from_config(cfg: dict, speed: float, length: float, rho: float, mu: float, sizing_speeds: Sequence[float] = (),
                       first_height: Optional[float] = None, surface_size: Optional[float] = None,
                       lock_layers: bool = False) -> PrismDesign:
    """Prism design for the ``mesh.hull_prisms`` block of the config at ``speed``.

    With ``mesh.auto_size`` (default) and ``hull_prisms.auto`` (default) the block follows the scale of the
    ship: the target y+ rises with the Reynolds number above 1e7 (wall functions at full scale), rises when
    needed to keep the lowest sweep speed out of the buffer layer (>= 30, clamped <= 300), and a fixed
    layer count that would end below 0.3 of the hull face size (a model-scale count on a full-scale ship)
    gives way to the automatic count unless ``lock_layers`` is set.  ``surface_size``: the hull face size
    when the caller has sized it."""
    from . import autosize as az

    ms = cfg.get("mesh", {}) or {}
    hp = ms.get("hull_prisms", {}) or {}
    locked = bool(lock_layers or hp.get("lock_layers", False))
    ref_L = float(ms.get("reference_length", 3.014))
    scale = length / ref_L if ms.get("scale_with_length", True) else 1.0
    # the refinement study scales every surface size with mesh.size_factor; the transition from
    # the last prism layer into the surface mesh must be judged against the scaled size
    face = float(surface_size) if surface_size else float(ms.get("face_size_ship", 0.01)) * scale * float(ms.get("size_factor", 1.0) or 1.0)
    layers = hp.get("layers")
    if first_height is None and hp.get("first_height"):
        first_height = float(hp["first_height"])
    # exact: the target y+ is used as it is; the layer count is still chosen so the stack reaches the face size
    exact = str(hp.get("target_mode", "auto")).lower() == "exact"
    auto = bool(ms.get("auto_size", True)) and bool(ms.get("scale_with_length", True)) and bool(hp.get("auto", True))
    y_cfg, growth = float(hp.get("target_yplus", 50.0)), float(hp.get("growth", 1.2))
    if exact and not first_height:
        y_t, y_rule = y_cfg, "exactly the value set (no change for the Reynolds number or the mesh quality)"
    else:
        y_t, y_rule = az.yplus_target(y_cfg, na.reynolds_number(speed, length, rho, mu)) if (auto and not first_height) else (y_cfg, "configured value")
    rules = [f"target y+ {y_t:.0f}: {y_rule}"]
    # the mesh quality level (mesh.yplus_factor: coarse > 1 > fine) moves the first cell with the rest of the mesh.  A
    # wall-function mesh stays inside 30..300 (below 30 lies the buffer layer); a wall-resolved one (y+ < 5) is left alone
    yf = float(ms.get("yplus_factor", 1.0) or 1.0)
    if abs(yf - 1.0) > 1e-9 and not first_height and y_t >= 5.0 and not exact:
        y_new = min(max(y_t * yf, 30.0), max(300.0, y_t))
        rules = [f"target y+ {y_new:.0f}: {y_rule}, times {yf:.2f} for the mesh quality level (kept inside the wall-function range 30-300)"]
        y_t = y_new
    if auto and not exact and not first_height and y_t >= YPLUS_LOG_LOW:
        lows = [float(v) for v in sizing_speeds if v and 0.0 < float(v) < speed * (1.0 - 1e-9)]
        if lows:
            v_lo = min(lows)
            h_cur = first_height_for_yplus(y_t, speed, length, rho, mu)
            y_lo = yplus_for_first_height(h_cur, v_lo, length, rho, mu)
            if 0.0 < y_lo < YPLUS_LOG_LOW:
                y_raised = min(YPLUS_LOG_HIGH, y_t * (YPLUS_LOG_LOW / y_lo) * (1.0 + 1e-6))
                if y_raised > y_t:
                    y_t = y_raised
                    rules = [f"target y+ {y_t:.0f}: raised so the lowest sweep speed ({v_lo:.3g} m/s) stays >= {YPLUS_LOG_LOW:.0f}"]
    d = design_prism_layers(speed, length, rho, mu, target_yplus=y_t, growth=growth, n_layers=int(layers) if layers else None,
                            surface_size=face, other_speeds=sizing_speeds, first_height=first_height)
    if layers:
        rules.append(f"{int(layers)} layers: configured" + (" (locked across refinement levels)" if locked else ""))
    else:
        rules.append(f"{d.n_layers} layers: until the boundary layer is covered or the last layer reaches 0.8 of the face size")
    if auto and not locked and layers and d.transition_ratio is not None and d.transition_ratio < 0.3:
        ratio = d.transition_ratio
        d = design_prism_layers(speed, length, rho, mu, target_yplus=y_t, growth=growth, n_layers=None, surface_size=face,
                                other_speeds=sizing_speeds, first_height=first_height, n_max=60)
        n = d.n_layers
        while d.transition_ratio is not None and d.transition_ratio < 0.3 and n < 60:      # the boundary layer is covered: go on to a smooth step
            n += 1
            d = design_prism_layers(speed, length, rho, mu, target_yplus=y_t, growth=growth, n_layers=n, surface_size=face,
                                    other_speeds=sizing_speeds, first_height=first_height)
        rules[-1] = (f"{d.n_layers} layers: automatic, because the configured {int(layers)} would end at {ratio:.2g} of the hull face size "
                     "(an abrupt step into the core mesh)")
    d.rules = rules
    return d


# --------------------------------------------------------------------------------------
# y+ statistics from a solved case
# --------------------------------------------------------------------------------------
def yplus_statistics(values: np.ndarray, areas: Optional[np.ndarray] = None, target: Optional[float] = None,
                     band: Optional[Sequence[float]] = None) -> Dict[str, object]:
    """Summary of a y+ field on the hull (face values, optionally area weighted).

    ``band`` is the acceptable range, default [target/2, 2 target] (or [30, 300]
    when no target is given); ``fraction_in_band`` is area weighted when areas
    are supplied.
    """
    v = np.asarray(values, dtype=float).ravel()
    finite = np.isfinite(v)
    a = None
    if areas is not None:
        a_all = np.asarray(areas, dtype=float).ravel()
        a = a_all[finite] if a_all.size == v.size else None     # the same mask keeps areas and values aligned
    v = v[finite]
    if v.size == 0:
        return {"n": 0}
    if band is None:
        band = (0.5 * target, 2.0 * target) if target else (30.0, 300.0)
    lo, hi = float(band[0]), float(band[1])
    in_band = (v >= lo) & (v <= hi)
    frac = float(a[in_band].sum() / a.sum()) if a is not None and a.sum() > 0 else float(in_band.mean())
    below = (v < lo)
    above = (v > hi)
    frac_below = float(a[below].sum() / a.sum()) if a is not None and a.sum() > 0 else float(below.mean())
    frac_above = float(a[above].sum() / a.sum()) if a is not None and a.sum() > 0 else float(above.mean())
    pos = v[v > 0]
    edges = np.logspace(math.floor(math.log10(max(pos.min(), 1e-3))), math.ceil(math.log10(max(pos.max(), 1.0))), 41) if pos.size else np.array([0.0, 1.0])
    hist, _ = np.histogram(v, bins=edges, weights=a if a is not None else None)
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "area_weighted_mean": float((v * a).sum() / a.sum()) if a is not None and a.sum() > 0 else float(v.mean()),
        "min": float(v.min()), "max": float(v.max()),
        "p5": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
        "target": target, "band": [lo, hi],
        "fraction_in_band": frac, "fraction_below": frac_below, "fraction_above": frac_above,
        "histogram": {"edges": edges.tolist(), "counts": hist.tolist()},
    }


def verdict(stats: Dict[str, object]) -> str:
    """One-word quality verdict used by the report and the GUI pill."""
    if not stats or stats.get("n", 0) == 0:
        return "unknown"
    f = float(stats.get("fraction_in_band", 0.0))
    if f >= 0.9:
        return "good"
    if f >= 0.7:
        return "acceptable"
    return "poor"


def yplus_figure(stats: Dict[str, object], out_path, title: str = "Wall y+ on the hull") -> Optional[str]:
    """Histogram of the y+ distribution with the target band shaded (Adriti palette)."""
    if not stats or stats.get("n", 0) == 0:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    edges = np.asarray(stats["histogram"]["edges"])
    counts = np.asarray(stats["histogram"]["counts"], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="#4A6FA5", edgecolor="#1B365D", linewidth=0.4)
    lo, hi = stats["band"]
    ax.axvspan(lo, hi, color="#E8A15A", alpha=0.25, label=f"target band {lo:g} .. {hi:g}")
    if stats.get("target"):
        ax.axvline(stats["target"], color="#B45309", lw=1.5, label=f"target y+ = {stats['target']:g}")
    ax.set_xscale("log")
    ax.set_xlabel("y+ (first cell centroid)")
    ax.set_ylabel("hull area [m²]" if stats.get("area_weighted_mean") != stats.get("mean") else "faces")
    ax.set_title(f"{title}: mean {stats['area_weighted_mean']:.1f}, p5 {stats['p5']:.1f}, p95 {stats['p95']:.1f}, "
                 f"{100 * stats['fraction_in_band']:.0f} % in band", fontsize=10, color="#1B365D")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def calculator_table(d: PrismDesign) -> List[tuple]:
    """Rows for a key/value table (GUI and report)."""
    rows = [
        ("Sizing speed [m/s]", d.speed), ("Re", d.Re), ("ITTC-57 C_F", d.Cf), ("Wall shear tau_w [Pa]", d.tau_w), ("u_tau [m/s]", d.u_tau),
        ("Target y+", d.target_yplus), ("First layer height [mm]", d.first_height * 1e3), ("Layers", d.n_layers), ("Growth", d.growth),
        ("Stack thickness [mm]", d.total_thickness * 1e3), ("Last layer height [mm]", d.last_height * 1e3),
        ("Boundary layer at stern (flat plate) [mm]", d.bl_thickness * 1e3), ("Stack / boundary layer", d.bl_coverage),
    ]
    if d.surface_size:
        rows += [("Hull face size [mm]", d.surface_size * 1e3), ("Last layer / face size", d.transition_ratio)]
    for v, yp in d.yplus_by_speed.items():
        rows.append((f"y+ at {v} m/s", yp))
    return rows
