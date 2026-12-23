"""Persistent Semantic CFD Boundary Patch IDs (`OriginalID` <-> Named Patch Registry).

Matches AGENTS.md Section 2 & Section 4.5:
Every triangle output by `manifold3d` carries an `OriginalID` mapped deterministically to one of the 9
named CFD boundary patches:
    `blade_suction`, `blade_pressure`, `blade_le`, `blade_te`, `blade_tip`,
    `root_fillet`, `hub`, `duct`, `mrf_fluid`.
"""

from __future__ import annotations

from typing import Dict, Tuple

import manifold3d as m3d
import numpy as np

SEMANTIC_PATCH_NAMES: Tuple[str, ...] = (
    "blade_suction",
    "blade_pressure",
    "blade_le",
    "blade_te",
    "blade_tip",
    "root_fillet",
    "hub",
    "duct",
    "mrf_fluid",
    "pbcf",
    "stator",
    "palm_flange",
    "periodic_theta_minus",
    "periodic_theta_plus",
    "inlet",
    "outlet",
    "outer_farfield",
    "boss_cap",
)

PATCH_ALIASES: Dict[str, str] = {
    "cpp_palm": "palm_flange",
}

PATCH_INDEX_MAP: Dict[str, int] = {name: idx for idx, name in enumerate(SEMANTIC_PATCH_NAMES)}
for _alias, _canon in PATCH_ALIASES.items():
    PATCH_INDEX_MAP[_alias] = PATCH_INDEX_MAP[_canon]

# Distinct CAD/CFD display palette (RGB in [0, 1]) used by OBJ/MTL and Studio Semantic CFD Zones shader
PATCH_COLORS_RGB: Dict[str, Tuple[float, float, float]] = {
    "blade_suction": (0.14, 0.68, 0.92),         # Cyan-Blue (Suction / Back)
    "blade_pressure": (0.96, 0.56, 0.18),        # Amber-Orange (Pressure / Face)
    "blade_le": (0.95, 0.22, 0.36),              # Crimson (Leading-Edge Cosine Cluster)
    "blade_te": (0.94, 0.84, 0.20),              # Gold (Finite Blunt Trailing Edge)
    "blade_tip": (0.68, 0.36, 0.96),             # Violet (G2 Super-Elliptic Tip Cap)
    "root_fillet": (0.16, 0.84, 0.48),           # Emerald Green (Implicit C2 Variable Root Fillet)
    "hub": (0.54, 0.62, 0.72),                   # Steel Slate (Clocked Hub Barrel)
    "duct": (0.24, 0.48, 0.88),                  # Cobalt Blue (Kort Nozzle / Pump-Jet Shroud)
    "mrf_fluid": (0.36, 0.82, 0.80),             # Translucent Teal (MRF Rotating Fluid Boundary)
    "pbcf": (0.92, 0.42, 0.74),                  # Magenta-Rose (Propeller Boss Cap Fins)
    "stator": (0.42, 0.78, 0.34),                # Lime-Sage (Upstream Pre-Swirl / Pump-Jet Stator)
    "palm_flange": (0.86, 0.68, 0.32),           # Bronze-Gold (CPP Circular Blade Palm Flange)
    "cpp_palm": (0.86, 0.68, 0.32),              # Backward-compatible alias for palm_flange
    "periodic_theta_minus": (0.28, 0.62, 0.96),  # Sky-Blue (1/Z Helical Periodic Theta- Boundary)
    "periodic_theta_plus": (0.96, 0.38, 0.58),   # Coral-Pink (1/Z Helical Periodic Theta+ Boundary)
    "inlet": (0.22, 0.86, 0.72),                 # Mint (Upstream CFD Velocity Inlet)
    "outlet": (0.94, 0.62, 0.24),                # Tangerine (Downstream CFD Pressure Outlet)
    "outer_farfield": (0.48, 0.54, 0.68),        # Cool Gray (Outer Cylindrical Farfield)
    "boss_cap": (0.44, 0.56, 0.78),              # Maritime Blue-Slate (Aft Boss / Fairwater Cap)
}


def canonical_patch_name(patch_name: str) -> str:
    """Resolve legacy patch aliases (e.g. `'cpp_palm'` -> `'palm_flange'`) to canonical `SEMANTIC_PATCH_NAMES`."""
    return PATCH_ALIASES.get(patch_name, patch_name)


class SemanticIDRegistry:
    """Allocates `manifold3d` `OriginalID`s and decodes `Mesh64` boolean triangle runs back to patch names."""

    def __init__(self) -> None:
        self._orig_to_patch: Dict[int, str] = {}

    def allocate(self, patch_name: str) -> int:
        canon = canonical_patch_name(patch_name)
        if canon not in PATCH_INDEX_MAP:
            raise ValueError(f"Unknown semantic CFD patch '{patch_name}'. Valid: {SEMANTIC_PATCH_NAMES}")
        oid = int(m3d.Manifold.reserve_ids(1))
        self._orig_to_patch[oid] = canon
        return oid

    def register_existing(self, orig_id: int, patch_name: str) -> None:
        canon = canonical_patch_name(patch_name)
        if canon not in PATCH_INDEX_MAP:
            raise ValueError(f"Unknown semantic CFD patch '{patch_name}'. Valid: {SEMANTIC_PATCH_NAMES}")
        self._orig_to_patch[int(orig_id)] = canon

    def decode_mesh64_patches(self, mesh: m3d.Mesh64, fallback_patch: str = "hub") -> Tuple[np.ndarray, Dict[str, int]]:
        """Map every triangle in `mesh` to its integer `PATCH_INDEX_MAP` code via `run_index` & `run_original_id`."""
        n_tris = int(len(mesh.tri_verts))
        fb_canon = canonical_patch_name(fallback_patch)
        fallback_code = PATCH_INDEX_MAP[fb_canon]
        tri_codes = np.full(n_tris, fallback_code, dtype=np.int32)

        run_idx = np.asarray(mesh.run_index, dtype=np.int64)
        run_oid = np.asarray(mesh.run_original_id, dtype=np.int64)

        for r in range(len(run_oid)):
            t_start = int(run_idx[r]) // 3
            t_end = int(run_idx[r + 1]) // 3
            oid = int(run_oid[r])
            pname = self._orig_to_patch.get(oid, fb_canon)
            tri_codes[t_start:t_end] = PATCH_INDEX_MAP[pname]

        counts = {
            name: int(np.sum(tri_codes == PATCH_INDEX_MAP[name]))
            for name in SEMANTIC_PATCH_NAMES
            if np.any(tri_codes == PATCH_INDEX_MAP[name])
        }
        for alias, canon in PATCH_ALIASES.items():
            if canon in counts and counts[canon] > 0:
                counts[alias] = counts[canon]
        return tri_codes, counts
