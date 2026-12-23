"""Pure functional JAX (`float64`) differentiable mathematical geometry kernel for PropForge.

Invariant (AGENTS.md Section 2):
- `jax_enable_x64 = True` is enforced on import.
- Zero CAD/meshing/GUI imports inside `propforge.math_kernel` so every function is 100% side-effect-free
  and differentiable via `jax.jacfwd`.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

from .hydrofoils import (
    cosine_chord_grid,
    estimate_osculating_le_radius,
    synthesize_cst_explicit_jax,
    synthesize_foil_section,
    synthesize_foil_section_jax,
    synthesize_naca66_mod_jax,
)
from .metasurface import (
    blade_angles_ittc,
    blade_clocking_angles_math,
    clocked_sector_seams_math,
    evaluate_metasurface_grid_jax,
    evaluate_surface_and_jacobian,
    g2_tip_cap_factor,
    hand_sign,
    span_xi_from_v,
)
from .nurbs_fit import (
    averaged_clamped_knots_jax,
    evaluate_nurbs_grid_jax,
    fit_bicubic_nurbs_jax,
    to_geomdl_surface,
    to_rhino3dm_surface,
)
from .jit_session import (
    JITRadialNurbsSession,
    PersistentJITBladeKernel,
    get_cached_jit_radial_nurbs_session,
    rodrigues_spindle_rotate_jax,
)
from .radial_laws import (
    bspline_basis_and_derivs_jax,
    bspline_basis_and_derivs_np,
    clamped_greville_abscissae_np,
    eval_bernstein,
    eval_bernstein_d1,
    eval_bernstein_d2,
    eval_clamped_nurbs_1d_jax,
    eval_clamped_nurbs_1d_np,
    eval_cubic_bspline,
    eval_cubic_bspline_d1,
    eval_cubic_bspline_d2,
    eval_radial_law_jax,
    evaluate_radial_laws_bundle,
    make_clamped_knots_np,
    radial_fairness_energy_bernstein,
    radial_fairness_energy_bspline,
    total_radial_fairness_energy_jax,
)

__all__ = [
    "JITRadialNurbsSession",
    "PersistentJITBladeKernel",
    "bspline_basis_and_derivs_jax",
    "bspline_basis_and_derivs_np",
    "clamped_greville_abscissae_np",
    "cosine_chord_grid",
    "estimate_osculating_le_radius",
    "eval_bernstein",
    "eval_bernstein_d1",
    "eval_bernstein_d2",
    "eval_clamped_nurbs_1d_jax",
    "eval_clamped_nurbs_1d_np",
    "eval_cubic_bspline",
    "eval_cubic_bspline_d1",
    "eval_cubic_bspline_d2",
    "eval_radial_law_jax",
    "evaluate_radial_laws_bundle",
    "get_cached_jit_radial_nurbs_session",
    "make_clamped_knots_np",
    "radial_fairness_energy_bernstein",
    "radial_fairness_energy_bspline",
    "rodrigues_spindle_rotate_jax",
    "synthesize_cst_explicit_jax",
    "synthesize_foil_section",
    "synthesize_foil_section_jax",
    "synthesize_naca66_mod_jax",
    "total_radial_fairness_energy_jax",
]
