"""Run the local numerical, simulated solver, storage and API regression suite.

Usage: python tools/offline_regression.py
       python tools/offline_regression.py --studio

Use explicit test modules so adding a new licensed or interactive test does
not automatically include it. Each invocation creates fresh temporary storage.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODULES = """
any_hull api_paths audit_fixes budget cad_open_temp cfd_physics_upgrades
concurrency_rundb continue_run critic_fixes design_matrix disk_modes divergence_retry
flowfield fluent_mpi fluent_scenes fossen_extraction geometry_labels headline_mean
heal hull_figure hydrostatics_wigley live_findings mesh_sequence
naval_arch_propulsion_upgrades new_features numerical_beach openwater powering
progress_convergence propdesign propdesign_chain propeller propeller_accuracy
propeller_choice propulsion_report quick_queue_mesh repoint report_html
results_leftovers retry_report_file review_fixes selfprop_live_fixes
selfprop_sweep_fixes smoke_mock_sessions stability_views stop_file_interrupt
studies studio_backend_integrity study_report_parallel sweep_drag_mean
swing_range templates theory tow_tank_inputs tow_tank_reports twin_powering
twin_skeg wave_sides
""".split()

STUDIO = """
test_qualification.py
test_project_only.py
test_numerical_sensitivity.py
blade/test_control_volume.py
test_device_check.py
test_adaptive_grid.py
test_optimisation.py
test_studio_exploration.py
test_v025_studio_api_and_ansys_compat.py::test_ansys_forward_compatibility_bridge_for_future_2027_r1
test_recovery.py
test_studio_startup.py
test_assessment_evidence.py
blade/test_p4119_reference.py
blade/test_openwater_integrity.py
blade/test_bem_panel_refinement.py
test_ka470_reference.py
test_benchmark_recheck.py
test_grid_convergence.py
test_grid_evidence.py
test_structured_validation.py
test_nozzle_bands.py
test_blade_bands.py
test_angular_transport.py
blade/test_p4119_panel_evidence.py
blade/test_structured_mesh.py
test_validation_grid_reports.py
test_v024_waves_gpu_and_synth_injection.py
test_v032_pre_mesh_preview_button.py
test_v032_mesh_cuts_and_fluent_fixes.py
test_v033_live_telemetry_and_vortex_isosurfaces.py
test_v034_propeller_openwater_and_behind_mrf.py::test_openwater_multi_j_schedule_orders_and_brackets_design_j
test_v034_propeller_openwater_and_behind_mrf.py::test_blade_bridge_serializes_multi_j_rans_curve_and_enriched_point
test_v034_propeller_openwater_and_behind_mrf.py::test_behind_hull_mrf_model_flags_and_bore_closure
test_v034_propeller_openwater_and_behind_mrf.py::test_solver_discover_zones_isolates_rotor_and_mrf_fluid_from_ship_and_moving_walls
test_v034_propeller_openwater_and_behind_mrf.py::test_session_exposes_auto_run_mrf_and_mrf_blade_config
blade/test_bd1_foundations.py
blade/test_bd4_bem3d_and_benchmarks.py
blade/test_bd7_cfd_verifiers.py
blade/test_bd14_multifidelity_cokriging.py
blade/test_fixed_client_rating.py
test_v0452_backend_and_demos.py
test_v0452_physics_fixes.py
""".split()


def main() -> int:
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--studio", action="store_true", help="Run the separate Studio and blade checks.")
    args = options.parse_args()
    cases = [f"tests/test_{name}.py" for name in MODULES]
    cases.extend([
        "tests/test_cli_paths.py::test_resolve_config_paths",
        "tests/test_cli_paths.py::test_the_default_run_follows_the_configuration",
        "tests/test_v025_studio_api_and_ansys_compat.py::test_ansys_version_parsing_past_present_and_future",
        "tests/test_v025_studio_api_and_ansys_compat.py::test_ansys_forward_compatibility_bridge_for_future_2027_r1",
    ])
    if args.studio:
        cases = ["tests/" + case for case in STUDIO]
    with tempfile.TemporaryDirectory(prefix="ms-offline-") as tmp:
        env = dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp,
                   PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                   QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        args = [
            sys.executable, "-m", "pytest", "-q", "--tb=short", "--disable-warnings",
            "-p", "no:cacheprovider", "--basetemp", str(Path(tmp) / "pytest"), *cases,
        ]
        return subprocess.call(args, env=env, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
