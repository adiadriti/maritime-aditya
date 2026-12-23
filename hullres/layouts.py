"""
layouts.py — pictures that are read together: a scene of the solution next to the chart that goes with it.

Each layout names two pictures of a run folder: a view of post/views/ (cfd_views) or a chart of post/.  The GUI's
Results page shows them one above the other; :func:`resolve` says which of them a run has.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# key, title, [(kind, name)] with kind "view" (post/views, by view key) or "post" (a PNG of post/)
LAYOUTS: List[Tuple[str, str, List[Tuple[str, str]]]] = [
    ("free_surface", "Free surface and the wave profile on the hull", [("view", "wave_plan"), ("post", "wave_profile_hull.png")]),
    ("pressure", "Pressure on the hull and the resistance along it", [("view", "hull_cp"), ("view", "resistance_x")]),
    ("friction", "Skin friction and the shear share of the drag", [("view", "hull_friction"), ("post", "force_shares.png")]),
    ("yplus", "Wall y+ on the hull and its distribution", [("view", "hull_yplus"), ("post", "yplus_histogram.png")]),
    ("wake", "The propeller plane and the nominal wake", [("view", "wake_plane"), ("post", "nominal_wake.png")]),
    ("convergence", "The drag and the sinkage and trim as the solve went on", [("post", "convergence_cd_cf.png"), ("post", "attitude_history.png")]),
    ("cost", "Where the drag comes from, and what the solve cost", [("post", "force_shares.png"), ("post", "wall_time.png")]),
]
POST_TITLES = {"wave_profile_hull.png": "Wave profile on the hull", "force_shares.png": "Shear and pressure shares of the drag",
               "yplus_histogram.png": "Distribution of y+ over the hull", "nominal_wake.png": "Nominal wake at the propeller plane",
               "convergence_cd_cf.png": "Drag and friction coefficient monitors", "attitude_history.png": "Sinkage and trim at every iteration",
               "wall_time.png": "Wall time of the solve"}


def resolve(work, key: str, views: Optional[Dict[str, dict]] = None) -> List[Dict[str, Any]]:
    """The pictures of layout ``key`` in run folder ``work``: [{title, png (None when the run has none), caption}]."""
    from . import cfd_views, scene_words

    work = Path(work)
    if views is None:
        views = cfd_views.available(work)
    lay = next((entry for entry in LAYOUTS if entry[0] == key), None)
    if lay is None:
        return []
    out = []
    for kind, name in lay[2]:
        if kind == "view":
            v = views.get(name) or {}
            out.append({"title": v.get("title") or cfd_views.TITLES.get(name, name), "png": v.get("png"), "caption": v.get("caption", "")})
        else:
            p = work / "post" / name
            cap = {"force_shares.png": scene_words.SHARES, "wall_time.png": scene_words.WALL_TIME}.get(name, "")
            out.append({"title": POST_TITLES.get(name, name), "png": str(p) if p.is_file() else None, "caption": cap})
    return out


def available(work, views: Optional[Dict[str, dict]] = None) -> List[Tuple[str, str]]:
    """(key, title) of the layouts of which the run has at least one picture."""
    return [(k, t) for k, t, _parts in LAYOUTS if any(p.get("png") for p in resolve(work, k, views))]
