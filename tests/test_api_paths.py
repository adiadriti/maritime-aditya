"""API path validation against generated PyFluent 2026 R1 (261) solver settings and meshing classes."""

from __future__ import annotations

import pytest

pytest.importorskip("ansys.fluent.core")

from tools import validate_api_paths as vap  # noqa: E402


def test_solver_261_api_paths_all_present():
    missing, optional = vap.check_solver("261")
    assert missing == [], f"Missing 261 solver paths: {missing}"
    assert len(optional) >= 1
    # Ensure v0.19+ 261-critical paths are explicitly covered by SOLVER_PATHS
    expected_substrings = (
        "p_v_controls",
        "single_valued_expression",
        "turbulence_damping",
        "numerical_beach",
        "run_calculation.interrupt",
        "file.interpolate",
        "report_definitions.volume",
        "results.graphics.mesh",
        "results.graphics.pathline",
        "phase[m].sources",
    )
    joined = " ".join(vap.SOLVER_PATHS)
    for sub in expected_substrings:
        assert sub in joined, f"Expected {sub!r} to be validated in SOLVER_PATHS"


def test_meshing_261_workflow_arguments_all_present():
    missing = vap.check_meshing("261")
    assert missing == [], f"Missing 261 meshing workflow arguments: {missing}"


def test_command_and_command_arguments_resolve_cleanly():
    import importlib

    s261 = importlib.import_module("ansys.fluent.core.generated.solver.settings_261")
    cmd_cls = vap._resolve(s261.root, "solution.run_calculation.interrupt")
    arg_cls = vap._resolve(s261.root, "solution.run_calculation.interrupt.interrupt_at")
    assert cmd_cls is not None and arg_cls is not None
    assert vap._resolve(s261.root, "file.interpolate.write_data.binary_format") is not None
    assert vap._resolve(s261.root, "mesh.adapt.set.dynamic_adaption.enable") is not None
