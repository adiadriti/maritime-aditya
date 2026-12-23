"""PropForge Controllable-Pitch Propeller (CPP) 3D JAX Kinematics, Spherical Hub/Palm Assembly & Clash Engine."""

from .kinematics import (
    CPPClashSweepResult,
    CPPHubPalmAssemblyResult,
    build_cpp_hub_palm_manifold,
    evaluate_cpp_articulated_blade_and_jacobians,
    export_cpp_rotor_step_ap242,
    rodrigues_matrix_jax,
    rodrigues_rotate_points_jax,
    rodrigues_rotate_vectors_jax,
    spindle_origin_and_axis_jax,
    sweep_cpp_astern_passthrough_clash,
)

__all__ = [
    "CPPClashSweepResult",
    "CPPHubPalmAssemblyResult",
    "build_cpp_hub_palm_manifold",
    "evaluate_cpp_articulated_blade_and_jacobians",
    "export_cpp_rotor_step_ap242",
    "rodrigues_matrix_jax",
    "rodrigues_rotate_points_jax",
    "rodrigues_rotate_vectors_jax",
    "spindle_origin_and_axis_jax",
    "sweep_cpp_astern_passthrough_clash",
]
