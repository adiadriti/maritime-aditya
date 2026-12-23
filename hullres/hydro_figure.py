"""The hydrostatics picture of the hydro stage.

The hull as it floats in the run (the CFD frame: midship at x = 0, the bow at -x, the waterline at z = 0), seen from
the side and from ahead, with the centre of buoyancy B, the centre of flotation F, the centre of gravity G when the
configuration gives it, the transverse metacentre M, and the main values in a table beside the views.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WATER = "#2563EB"
HULL = "#94A3B8"


def _mass(kg: float) -> str:
    return f"{kg / 1000.0:.4g} t" if abs(kg) >= 1000.0 else f"{kg:.4g} kg"


def rows(params: Dict[str, Any], cg: Optional[Dict[str, Any]] = None) -> List[Tuple[str, str]]:
    """The values printed beside the views."""
    h = params["hydrostatics"]
    ba = params.get("baseline_adjustment") or {}
    out = [("Waterline length LWL", f"{h['LWL']:.4g} m"), ("Waterline beam BWL", f"{h['BWL']:.4g} m"),
           ("Draught T", f"{h['T']:.4g} m"), ("Trim (bow down +)", f"{float(ba.get('trim_deg', 0.0) or 0.0):.3g} deg"),
           ("Volume", f"{h['VOLM']:.4g} m³"), ("Displacement", _mass(float(h["DISP"]))),
           ("Wetted surface", f"{h['WSA']:.4g} m²"), ("Waterplane area", f"{h['AWP']:.4g} m²"),
           ("LCB, + forward of midship", f"{h['LCB']:.4g} m"), ("LCB in % of LWL", f"{h['LCB_pct']:.3g} %"),
           ("KB", f"{h['VCB']:.4g} m"), ("LCF, + forward of midship", f"{h['LCF']:.4g} m"),
           ("BM_T / BM_L", f"{h['BMT']:.4g} / {h['BML']:.4g} m"), ("C_B / C_P", f"{h['CB']:.3f} / {h['CP']:.3f}"),
           ("C_M / C_WP", f"{h['CM']:.3f} / {h['CWP']:.3f}")]
    st = (params.get("stability") or {}).get("static") or {}
    if cg and cg.get("kg") is not None:
        out.append(("KG", f"{float(cg['kg']):.4g} m"))
    if st.get("GM_T") is not None:
        out.append(("GM_T / GM_L", f"{st['GM_T']:.4g} / {st['GM_L']:.4g} m"))
    return out


def figure(stl: Path, params: Dict[str, Any], cfg: Dict[str, Any], out_png: Path) -> Optional[str]:
    """Draw the picture into ``out_png``; returns its path, or None when the hull file is missing."""
    stl = Path(stl)
    if not stl.exists():
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh
    from matplotlib.collections import PolyCollection

    from . import stability as stab_mod

    h = params["hydrostatics"]
    mesh = trimesh.load(str(stl), force="mesh")
    tri = np.asarray(mesh.vertices, dtype=float)[np.asarray(mesh.faces)]
    try:
        cg = stab_mod.centre_of_gravity(stab_mod.inputs(cfg), h, params.get("baseline_adjustment"))
    except Exception:
        cg = None
    T = float(h["T"])
    xB, yB, zB = -float(h["LCB"]), float(h.get("TCB", 0.0) or 0.0), float(h["VCB"]) - T
    xF = -float(h["LCF"])
    zM = float(h["KMT"]) - T

    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    span = hi - lo
    z_top = max(hi[2], zM, float(cg["z_cfd"]) if cg and cg.get("z_cfd") is not None else hi[2])   # M and G inside the frame
    z0, z1 = min(lo[2], 0.0) - 0.15 * span[2], z_top + 0.25 * span[2]
    x_pad, y_pad = 0.04 * span[0], 0.25 * span[1]
    # a long, low hull would be a thin line at true scale: its heights are stretched (stated in the title) so that the
    # side view is at least about a quarter as high as it is long
    stretch = max(1.0, float(np.floor(0.25 * (span[0] + 2 * x_pad) / (z1 - z0))))
    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.25], hspace=0.45, wspace=0.12)
    side, front, tab = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    views = ((side, (0, 2), x_pad, stretch, "Side, bow to the right" + (f" (heights drawn × {stretch:g})" if stretch > 1 else "")),
             (front, (1, 2), y_pad, 1.0, "From ahead (to scale)"))
    for ax, (i, j), pad, k, title in views:
        ax.add_collection(PolyCollection(tri[:, :, [i, j]], facecolors=HULL, edgecolors="none", zorder=1))
        ax.axhspan(z0, 0.0, color=WATER, alpha=0.18, zorder=2, lw=0)
        ax.axhline(0.0, color=WATER, lw=1.4, zorder=3)
        ax.set_xlim(lo[i] - pad, hi[i] + pad)
        ax.set_ylim(z0, z1)
        ax.set_aspect(k, adjustable="box")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("z [m] (waterline 0)")
        ax.grid(alpha=0.25)
    side.invert_xaxis()                                    # the bow (-x) on the right
    side.set_xlabel("x [m] from midship (CFD frame, bow at -x)")
    front.set_xlabel("y [m]")
    side.plot([xB], [zB], "o", color="#B91C1C", ms=7, zorder=5, label="B, centre of buoyancy")
    side.plot([xF], [0.0], "^", color="#047857", ms=8, zorder=5, label="F, centre of flotation")
    front.plot([yB], [zB], "o", color="#B91C1C", ms=7, zorder=5)
    front.plot([0.0], [zM], "s", color="#7C3AED", ms=6, zorder=5, label="M, transverse metacentre")
    if cg is not None:
        if cg.get("z_cfd") is not None:
            side.plot([cg["x_cfd"]], [cg["z_cfd"]], "X", color="black", ms=8, zorder=6, label="G, centre of gravity")
            front.plot([cg["y_cfd"]], [cg["z_cfd"]], "X", color="black", ms=8, zorder=6)
        else:
            side.axvline(float(cg["x_cfd"]), color="black", ls="--", lw=1, zorder=4, label="LCG (KG not given)")
    side.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.32), ncol=4, frameon=False)
    front.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.2), frameon=False)
    tab.axis("off")
    tab.set_title("Hydrostatics at this waterline", fontsize=10, loc="left")
    tb = tab.table(cellText=[[a, b] for a, b in rows(params, cg)], cellLoc="left", loc="upper left", colWidths=[0.58, 0.42])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1.0, 1.3)
    for cell in tb.get_celld().values():
        cell.set_edgecolor("#CBD5E1")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)
