"""3D viewport subpackage (PyVista/VTK inside Qt)."""

from __future__ import annotations

def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import viewport
    value = getattr(viewport, name)
    globals()[name] = value
    return value

__all__ = ["Viewport", "Entity"]
