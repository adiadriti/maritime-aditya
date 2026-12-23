"""Backward-compatible facade for MeshPanel and mesh quality helpers."""

from __future__ import annotations

from .panels.mesh import QUALITY, MeshPanel, _load_json, quality_of, quality_summary

__all__ = ["QUALITY", "quality_of", "quality_summary", "_load_json", "MeshPanel"]
