"""
boundaries.py — named boundaries of the half domain and their Fluent types.

The geometry stage names every face of the two fluid blocks by the plane it
lies on; the meshing stage turns the names into Fluent boundary types.  The
GUI lets the user click a face and change its role or its type — those choices
are stored under ``boundaries:`` in the config and resolved here, so the CLI
and the GUI always agree.

    boundaries:
      types:                  # Fluent type per named selection (overrides the defaults below)
        side: symmetry
        top: symmetry
        bottom: symmetry
      hull_face_groups:       # extra named selections on the hull, picked in the GUI
        transom: [[1.49, 0.02, -0.05]]        # CFD-frame centroids of the picked CAD faces
        deck:    [[0.0, 0.05, 0.19]]

The domain sides themselves are fixed by construction: inflow is always the
x_min face (the hull is re-oriented so the bow faces it), outflow x_max,
midplane y = 0, side y_max, bottom z_min, top z_max, free surface z = 0.  If a
user picks the opposite end face as the inflow, the GUI flips
``hull.length_axis`` instead — the domain never has to be rebuilt by hand.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

DOMAIN_SIDES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
SIDE_TO_NAME = {"x_min": "inflow", "x_max": "outflow", "y_min": "midplane", "y_max": "side", "z_min": "bottom", "z_max": "top"}
NAME_TO_SIDE = {v: k for k, v in SIDE_TO_NAME.items()}

DEFAULT_TYPES: Dict[str, str] = {
    "inflow": "pressure-inlet",
    "outflow": "pressure-outlet",
    "ship": "wall",
    "hull": "wall",
    "rotor_wall": "wall",
    "mrf_interface": "internal",
    "interface": "internal",
    "side": "symmetry",
    "midplane_finer": "symmetry",
    "midplane": "symmetry",
    "top": "symmetry",
    "bottom": "symmetry",
}
ALLOWED_TYPES = ("wall", "symmetry", "pressure-inlet", "pressure-outlet", "velocity-inlet", "internal", "interior", "pressure-far-field")
# which types make sense for which boundary (GUI drop-downs)
TYPE_CHOICES = {
    "inflow": ["pressure-inlet"],              # the solver sets up the open-channel inflow as a pressure inlet only
    "outflow": ["pressure-outlet"],
    "side": ["symmetry", "pressure-outlet", "wall"],
    "top": ["symmetry", "pressure-outlet", "wall"],
    "bottom": ["symmetry", "wall"],
    "midplane": ["symmetry"],
    "midplane_finer": ["symmetry"],
    "interface": ["internal"],
    "ship": ["wall"],
}
ROLE_COLORS = {  # viewport colours (hex) per role
    "inflow": "#4fc3f7", "outflow": "#ff8a65", "side": "#b0bec5", "midplane": "#ce93d8", "midplane_finer": "#ba68c8",
    "top": "#90a4ae", "bottom": "#78909c", "interface": "#4dd0e1", "ship": "#ffd54f", "boi": "#aed581",
}


def side_names(symmetry: str = "half") -> Dict[str, str]:
    """Domain side -> named selection; in a full domain the y_min face is a second 'side'."""
    names = dict(SIDE_TO_NAME)
    if str(symmetry).lower().startswith("full"):
        names["y_min"] = "side"
    return names


def resolve_types(cfg: dict) -> Dict[str, str]:
    """Prefix -> Fluent type mapping, defaults overridden by ``boundaries.types``."""
    out = dict(DEFAULT_TYPES)
    for name, typ in ((cfg.get("boundaries") or {}).get("types") or {}).items():
        if typ not in ALLOWED_TYPES:
            raise ValueError(f"boundaries.types.{name}: unknown Fluent type {typ!r}; allowed: {ALLOWED_TYPES}")
        out[name] = typ
    return out


def type_for_label(label: str, types: Dict[str, str]) -> Optional[str]:
    """Fluent type for a Fluent Meshing label — longest matching prefix wins
    (``midplane_finer`` before ``midplane``, ``ship_transom`` -> ``ship``)."""
    best = None
    for prefix, typ in types.items():
        if label == prefix or label.startswith(prefix):
            if best is None or len(prefix) > len(best[0]):
                best = (prefix, typ)
    return best[1] if best else None


def hull_face_groups(cfg: dict) -> Dict[str, np.ndarray]:
    """Named groups of hull faces as picked in the GUI.  One row per CAD face, in the CFD
    frame: either the centroid alone (3 values, older projects) or centroid + bounding-box
    minimum + maximum (9 values)."""
    raw = (cfg.get("boundaries") or {}).get("hull_face_groups") or {}
    out = {}
    for name, pts in raw.items():
        arr = np.asarray(pts, dtype=float)
        if arr.size == 0:
            continue
        arr = arr.reshape(1, -1) if arr.ndim == 1 else arr.reshape(-1, arr.shape[-1])
        if arr.shape[1] not in (3, 9):
            raise ValueError(f"boundaries.hull_face_groups[{name}]: rows need 3 (centroid) or 9 (centroid, bbox min, bbox max) values, got {arr.shape[1]}")
        out[name if name.startswith("ship") else f"ship_{name}"] = arr
    return out


def assign_group(centroid, groups: Dict[str, np.ndarray], tol: float, bbox=None, mirror_y: bool = False) -> Optional[str]:
    """Group of a hull face (fragment) after the boolean subtraction.

    A 9-value row (centroid, bounding-box min and max of the CAD face picked in the GUI)
    matches when the fragment's bounding box lies inside the CAD face's box (+tol): the
    subtraction cuts every hull face at the waterline (and the midplane), so the fragment
    centroids are not the picked ones.  The tightest containing face wins.  A 3-value row
    (older projects) falls back to the nearest stored centroid within ``tol``.  With
    ``mirror_y`` (full domain built from a half hull) the y-mirrored box is tried as well."""
    c = np.asarray(centroid, dtype=float)
    boxes = []
    if bbox is not None:
        lo, hi = np.asarray(bbox[0], dtype=float), np.asarray(bbox[1], dtype=float)
        boxes.append((lo, hi))
        if mirror_y:
            boxes.append((np.array([lo[0], -hi[1], lo[2]]), np.array([hi[0], -lo[1], hi[2]])))
    best, best_vol = None, None
    for name, arr in groups.items():
        for row in arr:
            if row.size < 9:
                continue
            rlo, rhi = row[3:6], row[6:9]
            for lo, hi in boxes:
                if np.all(lo >= rlo - tol) and np.all(hi <= rhi + tol):
                    vol = float(np.prod(np.maximum(rhi - rlo, tol)))
                    if best_vol is None or vol < best_vol:
                        best, best_vol = name, vol
    if best is not None:
        return best
    best_d = tol
    for name, arr in groups.items():
        cands = [c] + ([np.array([c[0], -c[1], c[2]])] if mirror_y else [])
        d = min(float(np.min(np.linalg.norm(arr[:, :3] - cc, axis=1))) for cc in cands)
        if d < best_d:
            best, best_d = name, d
    return best


def moving_wall_roles(cfg: dict) -> List[str]:
    """Non-hull domain boundary roles configured as 'wall' (towing-tank walls/floor/lid moving at ship speed V)."""
    t = resolve_types(cfg)
    return [role for role in ("bottom", "side", "top", "midplane", "midplane_finer") if t.get(role) == "wall"]


def summary(cfg: dict) -> List[str]:
    t = resolve_types(cfg)
    lines = [
        f"{SIDE_TO_NAME[s]:16s} ({s:5s}) -> {t[SIDE_TO_NAME[s]]}"
        + (" (moving wall at ship speed V)" if t[SIDE_TO_NAME[s]] == "wall" else "")
        for s in DOMAIN_SIDES
    ]
    lines.append(f"{'interface':16s} (z=0  ) -> {t['interface']}")
    lines.append(f"{'ship':16s} (hull ) -> {t['ship']}")
    for g in hull_face_groups(cfg):
        lines.append(f"{g:16s} (hull ) -> {type_for_label(g, t)}")
    return lines
