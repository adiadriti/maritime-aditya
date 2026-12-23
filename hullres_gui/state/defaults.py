"""Default configuration loading and schema-migration merging for GUI projects."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
MAX_RECENT = 8


def _default_config_path(root: Optional[Path] = None) -> Path:
    base = Path(root) if root is not None else ROOT
    cand = base / "hullres" / "data" / "default_config.yaml"
    return cand if cand.is_file() else (base / "config.yaml")


def _load_default_config(root: Optional[Path] = None) -> dict:
    with open(_default_config_path(root), encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _merge_defaults(defaults: dict, user: dict, top: bool = True) -> dict:
    """Project files written by an older version get the new keys from config.yaml."""
    out = copy.deepcopy(defaults)
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_defaults(out[k], v, top=False)
        else:
            out[k] = v
    if top and "stability" not in user and isinstance(out.get("stability"), dict):
        # A project from before stability inputs: its CG is unknown, not config.yaml's example.
        out["stability"].update({"lcg": None, "kg": None, "tcg": 0.0, "tow_height": None})
    return out
