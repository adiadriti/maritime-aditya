"""Regression tests for transparent assessment. These tests never launch a CFD solver."""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from hullres import fossen, report_three_layer as reports, stability, validation_suite as validation
from hullres_api import commercial_benchmarks as commercial


ROOT = Path(__file__).resolve().parents[1]
HYD = dict(DISP=10000, T=1.2, LWL=10, LCB=0, VCB=0.85, BMT=1.15, BML=7.15, KMT=2.0, AWP=25)


def test_archived_results_include_off_design_failures():
    assessment = validation.validation_results(ROOT)
    wigley, p4119, kort = assessment["benchmarks"]
    assert assessment["verdict"] == "FAIL"
    assert [c["verdict"] for c in (wigley, p4119, kort)] == ["PASS", "FAIL", "FAIL"]
    assert p4119["worst_error_pct"] == pytest.approx(28.2941, abs=0.001)
    assert kort["worst_error_pct"] == pytest.approx(20.9309, abs=0.001)
    assert [len(c["points"]) for c in (wigley, p4119, kort)] == [3, 9, 10]
    json.dumps(assessment, allow_nan=False)


def test_run_reports_keep_drag_residual_and_thrust_checks_separate():
    run = {"full_ship": {"R_total": 2.5, "P_E": 4.0},
           "convergence": {"numerical": {"converged": True}, "engineering": {"converged": False}}}
    summary = {label: (status, value) for label, status, value, _ in reports.run_summary_metrics(run)}
    assert summary["Total resistance"] == ("WARN", "2.5 N")
    assert summary["Effective power"] == ("PASS", "4 W")
    assert summary["Delivered power"] == ("INFO", "Not reported")
    mesh = {"stats": {"min_orthogonal_quality": 0.0}}
    checks = {r["item"]: r for r in reports.run_screening_rows(run, {}, mesh)}
    assert checks["Self-propulsion settled"]["verdict"] == "INFO"
    assert checks["Minimum orthogonal quality"]["verdict"] == "WARN"
    assert checks["Extrapolation basis"]["measured"] == "Not reported"
    run["powering"] = {"P_D": 7, "settled": False}
    assert reports.run_summary_metrics(run)[-1][1:3] == ("WARN", "7 W")


def test_partial_corrupt_evidence_and_stale_error_columns(tmp_path):
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    result = validation.validation_results(tmp_path)
    assert result["verdict"] == "MISSING"
    assert all(c["worst_error_pct"] is None for c in result["benchmarks"])
    sample = {"Fn": 0.267, "C_T_cfd": 1.10, "C_T_efd": 1, "C_T_err_pct": 0,
              "C_R_cfd": "NaN", "C_R_efd": 1, "C_F_cfd": 0.1, "C_F_ittc57": 0}
    summary = {"benchmarks": {"wigley_fn0267_vof": sample}}
    (folder / "validation_summary.json").write_text(json.dumps(summary))
    result = validation.validation_results(tmp_path)
    assert [p["verdict"] for p in result["benchmarks"][0]["points"]] == ["REVIEW", "MISSING", "MISSING"]
    assert result["verdict"] == "MISSING"
    json.dumps(result, allow_nan=False)
    html = validation.build_validation_html_report(summary, tmp_path / "assessment.html").read_text(encoding="utf-8")
    assert "MISSING" in html and "+10.00%" in html and "3 / 3 PASS" not in html
    pdf = validation.build_validation_pdf_report(summary, tmp_path / "assessment.pdf")
    assert pdf.read_bytes().startswith(b"%PDF-")


def test_weight_schedule_changes_gm_without_moving_moment_monitor():
    st = {"loading_items": [
        {"mass_t": 6, "kg_m": 1, "lcg_m": 1, "tcg_m": 0.2},
        {"mass_t": 4, "kg_m": 2, "lcg_m": -1.5, "tcg_m": -0.3, "free_surface_moment_tm": 2},
    ]}
    cfg = {"stability": st}
    out = stability.compute(cfg, HYD)
    assert out["moment_centre_cfd"] == pytest.approx([0, 0, 0.2])
    assert out["cg"]["kg"] == pytest.approx(1.4)
    assert out["cg"]["loading_matches_displacement"]
    assert out["static"]["GM_T_uncorrected"] == pytest.approx(0.6)
    assert out["static"]["GM_T"] == pytest.approx(0.4)
    assert out["static"]["GM_L"] == pytest.approx(6.6)
    assert commercial._initial_stability(cfg, NS(**HYD), 10)["gm_ship_m"] == 4
    st["loading_items"][0]["mass_t"] = 4
    assert not stability.compute(cfg, HYD)["cg"]["loading_matches_displacement"]
    assert commercial._initial_stability(cfg, NS(**HYD), 10)["gm_ship_m"] is None
    st["free_surface_moment_tm"] = 2
    with pytest.raises(ValueError, match="double counting"):
        stability.inputs(cfg)


@pytest.mark.parametrize("kg, expected", [(None, None), (0, 2), (2.2, -0.2)])
def test_preserve_missing_zero_and_unstable_kg(kg, expected):
    cfg = {"stability": {"kg": kg}}
    checked = commercial._initial_stability(cfg, NS(**HYD), 1)
    assert checked["gm_ship_m"] == expected
    if kg is None:
        assert checked["imo_gm_compliant"] is None
        submerged = stability.compute(cfg, dict(HYD, submerged=True, AWP=0))
        assert submerged["static"]["BG"] is None and "imo_criteria" not in submerged
    else:
        assert checked["imo_gm_compliant"] == (expected > 0)


def test_unreported_metrics_never_pass_or_create_fake_graphs():
    rows = reports.build_ittc_vv_checklist_rows(cfd_avail=True, mesh_cells=1000000)
    assert all(row["verdict"] == "INFO" for row in rows)
    assert reports.svg_convergence_history(0.004, 200) == ""
    assert reports.svg_zigzag_time_history({}) == ""
    assert reports.svg_rao_response_curves({}) == ""
    assert reports.svg_architecture_tournament_bars([], fallback_pd_kw=1700) == ""
    assert reports.svg_sectional_area_curve(100, 18, 6) == ""
    assert reports.svg_sectional_area_curve(100, 18, 6, sac_x_norm=[0, .2, .4, .6, .8], sac_area_m2=[1, 3, 5, 4, 2])
    assert reports.svg_rao_response_curves({"rao_curves": {"lam_over_L": [0.7, 1.1], "heave_m_per_m": [0, 1], "pitch_deg_per_m": [1, 2]}})


def test_surge_fit_uses_one_distinct_speed_series_at_a_time():
    def row(v, r):
        return dict(V_ms=v, R_T_N=r, state="done")

    sweep = [row(1, 3), row(2, 12), row(3, 27)]
    study = [row(1, 2), row(2, 8), row(3, 18)]
    def fit(series, other):
        return fossen._fit_surge_damping(2, 1000, 10, 5, [], {"available": True, "sweep_points": series},
                                         {"rows": other}, 1, 1)

    actual = fit(sweep, study)
    assert actual["cfd_point_count"] == 3 and actual["R_T_at_U0_N"] == pytest.approx(12, rel=0.01)
    selected_study = fit(sweep[:2] + [sweep[0]], study)
    assert "study" in selected_study["source"]
    assert selected_study["R_T_at_U0_N"] == pytest.approx(8, rel=0.01)
    fallback = fit(sweep[:2], study[:2] + [dict(study[2], heel_deg=5)])
    assert fallback["cfd_point_count"] == 0 and fallback["tier"].startswith("Tier 1")


def test_solver_request_is_separate_from_effective_method():
    from hullres_gui.state import Project, _load_default_config

    prj = Project(_load_default_config(ROOT), ROOT, None)
    prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.stl", preserve_config=True)
    requested = "cummins_weakly_nonlinear_td"
    result = fossen.extract_fossen_model(prj, scale_mode="ship", seakeeping_solver_tier=requested)
    sk = result["seakeeping"]
    assert sk["solver_tier"] == "close_fit_stf_2p5d"
    assert sk["solver_tier_requested"] == requested
    assert sk["solver_tier_status"] != "active" and not sk["cummins_ready"]
    assert sk["solver_tiers_available"] == [sk["solver_tier"]]


def test_propeller_benchmark_reads_real_keys_and_preserves_missing_data():
    spec = NS(primary_condition=NS(wake_fraction_eff=.15, thrust_deduction=.08), esd=None)
    geom = NS(metadata={}, D_m=2.0, Z=4, pitch_07_over_D=1.1, expanded_area_ratio=.6, skew_tip_deg=22)
    blade = NS(geometry_running=geom, spec=spec, bem3d_steady={"eta_0": .63}, acoustics={},
               cavitation_urn={}, strength={}, bseries_benchmark={})

    def run():
        return commercial._compute_propeller_head_to_head(
            session=NS(blade_result=blade), blade_snap={"has_result": True}, comm={},
            scale_regime={"active_scale_ratio": 1, "ship": {"L_m": 70, "V_ms": 6, "R_TS_kN": 200}}
        )["qualification"]

    q = run()
    assert all(q[k] is None for k in ("pulse_kpa", "sf_fem", "eri", "urn_ok", "eta_bseries_ref_pct"))
    assert q["eta_0_pct"] == 63
    blade.bseries_benchmark = {"available": True, "eta_0": 0.655, "Z": 5, "AE_A0": .65, "P_D_ratio": 1.05}
    q = run()
    assert q["eta_bseries_ref_pct"] == 65.5
    assert "B5-65" in q["bseries_ref_label"]


@pytest.mark.parametrize("speed", [0.0, 1.5])
def test_no_regulatory_rating_from_design_power(monkeypatch, speed):
    monkeypatch.setattr(commercial, "detect_cad_native_scale", lambda _: {"cad_origin": "model", "l_native_m": 10})
    p = NS(cfg={"stability": {"kg": 2.2}, "propeller_design": {"sea_margin": 0}}, scale_ratio=1,
           hyd=NS(**HYD), L=10, B=3, T=1.2, speed_ms=speed, g=9.81, rho=1000, mu=.001)
    result = commercial.build_commercial_and_scale_snapshot(NS(prj=p, blade_result=None), {}, {})
    hq = result["hull_qualification"]
    assert hq["commercial_settings"]["sea_margin_pct"] == 0
    assert hq["pillars"]["imo_regulatory"]["cii_rating"] is None
    assert hq["pillars"]["imo_regulatory"]["eedi_compliant"] is None
    assert hq["pillars"]["quality_gate"]["imo_gm_compliant"] is False
    if speed == 0:
        assert hq["pillars"]["service_powering"]["fuel_kg_per_nm"] is None
        assert hq["pillars"]["service_powering"]["P_D_calm_kW"] is None


def test_session_schedule_invalidates_previews_and_rejects_partial_updates():
    from hullres_api.session import StudioSession

    session = StudioSession(ROOT)
    first = session.update_hydro({"stability": {"kg_unknown": True}})
    assert first["hydro"]["kg_unknown"]
    assert first["hydro"]["curves"]["gm_m"] is None
    assert first["hydro"]["curves"]["gz_m"] == []
    mass = first["hydro"]["curves"]["displacement_t"]
    row = {"name": "Lightship", "kg_m": .09, "mass_t": mass, "lcg_m": 0}
    direct = session.update_hydro({"stability": {"loading_items": [row], "free_surface_moment_tm": 0}})
    corrected = session.update_hydro({"stability": {"free_surface_moment_tm": .02 * mass}})
    assert not corrected["hydro"]["kg_unknown"]
    a, b = direct["hydro"]["curves"], corrected["hydro"]["curves"]
    assert a["gm_m"] - b["gm_m"] == pytest.approx(.02, abs=1e-4)
    assert len(b["gz_m"]) == len(a["gz_m"]) > 2
    idx = a["heel_deg"].index(30.0)
    assert a["gz_m"][idx] - b["gz_m"][idx] == pytest.approx(.01, abs=2e-6)
    assert not corrected["fossen"]["provenance"]["kg_assumed"]
    with pytest.raises(ValueError):
        session.update_hydro({"stability": {"loading_items": [dict(row, mass_t=-1)]}})
    assert session.prj.cfg["stability"]["loading_items"] == [row]


def test_blade_stress_allowable_cannot_move_up_to_hide_failure():
    stations = [{"r_over_R": x, "vm_MPa": 200 * x} for x in (.3, .5, 1.)]
    svg = reports.svg_radial_fem_safety_factor(stations, allowable_mpa=150)
    assert "Minimum SF 0.75" in svg
    assert "Allowable" not in reports.svg_radial_fem_safety_factor(stations)
