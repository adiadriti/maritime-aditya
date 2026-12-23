"""Evidence, validity and sign conventions in the matched propeller comparison."""
import pytest

from hullres.blade import benchmarks, design_checks, dossier, openwater_comparison as study, spec


def _result(code="P4119"):
    case = benchmarks.get_benchmark(code)
    geometry = case.geometry_builder(15)
    return spec.BladeDesignResult(
        spec=spec.BladeDesignSpec(conditions=[case.operating_condition()]),
        geometry_running=geometry, geometry_unloaded=geometry,
        bem3d_steady={"eta_0": case.design_eta0_exp, "KT": case.design_KT_exp},
        wake_summary={"r_over_R": [.2, .6, 1], "w_a_mean": [.12, .08, .02], "w_volumetric_mean": .06},
    )


@pytest.mark.parametrize("code", ["P4119", "P4381", "VP1304"])
def test_comparison_uses_both_calculated_powers_and_real_radial_wake(code, monkeypatch):
    result = _result(code)
    points = []
    solve = study._solve_fixed_blade_in_wake

    def capture(**kwargs):
        point = solve(**kwargs)
        points.append(point)
        return point

    monkeypatch.setattr(study, "_solve_fixed_blade_in_wake", capture)
    comp = study.compute_wake_vs_openwater_comparison(result)
    assert comp["available"] and comp["wake_basis"] == "circumferential_mean"
    assert comp["radial_profiles"]["wake_w_r"][0] > comp["radial_profiles"]["wake_w_r"][-1]
    assert comp["power_method"] == "matched_thrust_lifting_line"
    stock, selected = points
    for point in points:
        assert point["T_N"] == pytest.approx(result.spec.primary_condition.thrust_req_N, rel=.005)
    signed = 100 * (1 - selected["P_D_W"] / stock["P_D_W"])
    summary = comp["summary"]
    assert summary["power_saved_pct"] == pytest.approx(signed, abs=.005)
    if code == "P4381":
        assert signed < 0  # the selected propeller can lose
    assert summary["pulse_ow_kpa"] is summary["pulse_cut_pct"] is summary["eri_ow"] is None
    rows = study.comparison_rows(comp)
    assert rows[3][3] == f"{-summary['power_saved_pct']:+.2f}%"
    assert rows[4][2] == rows[5][2] == "Unavailable"


def test_unmatched_comparison_and_missing_audit_do_not_generate_positive_claims(monkeypatch):
    result = _result()
    monkeypatch.setattr(study, "_solve_fixed_blade_in_wake", lambda **kw: {
        "P_D_W": 500, "T_N": .25 * kw["T_req_N"], "rpm": 300,
    })
    assert not study.compute_wake_vs_openwater_comparison(result)["available"]
    svg, _ = dossier._svg_layer1_before_after_bars(result)
    assert "Baseline: Unavailable" in svg
    result.design_checks = {"error": "missing", "hard_gates_passed": False}
    assert dossier._evaluate_signoff_status(result)[0] == "CHECK REQUIRED"
    assert all(row[-1] == "CHECK" for row in dossier._build_five_gate_audit_rows(result, {}))
    checks = dossier._build_ittc_vv_checklist_rows(result)
    for index in (1, 2, 3, 5, 6, 7, 8, 9, 10, 12):
        assert checks[index - 1][-1] == "CHECK"


@pytest.mark.parametrize("sf", [None, 0, float("nan")])
def test_safety_factor_and_convergence_reports_fail_closed(sf):
    result = _result()
    report = design_checks.evaluate_design_checks(
        result.geometry_running, result.spec,
        strength_rep={"min_detJ": 0, "scantlings_passed": True, "SF_yield": sf, "SF_fatigue": 3,
                      "hydroelastic_fsi": {"enabled": True, "converged": False}},
        cavitation_urn_rep={"sheet_cavity_bem": {"converged": False}, "erosion": {"erosion_risk_index": .04}},
    )
    checks = {check["id"]: check for gate in report["gates"] for check in gate["checks"]}
    for key in ("non_folding_2d_sections", "sheet_cavity_convergence", "hydroelastic_convergence",
                "governing_scantlings_and_safety_factors"):
        assert not checks[key]["hard_pass"]
