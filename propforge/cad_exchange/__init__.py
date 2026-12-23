"""Pure-Python Permissive Analytical Untessellated CAD Exchange (`STEP AP242`, `IGES 5.3`, `.3dm`, `usd-brep`).

Zero OpenCASCADE (`OCP` / `cadquery`) and zero GPL dependencies. All exports strictly use SI metres (`M`).
"""

from __future__ import annotations

from .iges_53 import (
    IGES53Writer,
    export_blade_geometry_iges53,
    export_cpp_blade_palm_iges53,
    export_propforge_iges53,
)
from .step_ap242 import (
    STEPAP242Builder,
    add_cpp_blade_palm_brep_solid,
    add_monobloc_rotor_brep_solid,
    audit_step_ap242_topology,
    build_unloaded_fpp_monobloc_manifold,
    export_blade_geometry_step_ap242,
    export_cpp_blade_palm_step_ap242,
    export_cpp_rotor_with_palms_step_ap242,
    export_propforge_monobloc_step_ap242,
    export_propforge_step_ap242,
    parse_step_bspline_surfaces,
)

__all__ = [
    "IGES53Writer",
    "STEPAP242Builder",
    "add_cpp_blade_palm_brep_solid",
    "add_monobloc_rotor_brep_solid",
    "audit_step_ap242_topology",
    "build_unloaded_fpp_monobloc_manifold",
    "export_blade_geometry_iges53",
    "export_blade_geometry_step_ap242",
    "export_cpp_blade_palm_iges53",
    "export_cpp_blade_palm_step_ap242",
    "export_cpp_rotor_with_palms_step_ap242",
    "export_propforge_iges53",
    "export_propforge_monobloc_step_ap242",
    "export_propforge_step_ap242",
    "parse_step_bspline_surfaces",
]
