"""What the live 100-iteration runs of three new hulls found (11 November 2026), made general for any hull: the
divergence check catches a late, fast blow-up; physical sanity limits mark results that cannot be right; the hull y+
recommended for a hull from its own numbers, and an exact target the custom settings keep."""
import math

import pytest

from hullres import sanity
from hullres import yplus as yp
from hullres.convergence import ConvergenceMonitor, ConvergenceSettings


def _feed(m, its, res, cd):
    for it in its:
        m.feed({"iteration": it, "residuals": {"continuity": res(it), "k": 1e-3}, "monitors": {"cd_drag": cd(it)}})


# ---------------------------------------------------------------------------------------------- divergence
def test_a_late_fast_blow_up_is_caught_within_a_few_iterations():
    """As in the live run: scaled residuals near 0.1-0.16 for 86 iterations, then a jump to several units and a drag
    running from +0.009 to -1.2 within 13 iterations."""
    m = ConvergenceMonitor(ConvergenceSettings())
    _feed(m, range(1, 87), lambda it: 0.1 + 0.0007 * it, lambda it: 0.02 * math.exp(-it / 60) + 0.008)
    assert m.diverged() is None
    seen = None
    for it in range(87, 101):
        k = it - 86
        _feed(m, [it], lambda _i: 0.9 * 1.2 ** k, lambda _i: 0.009 - 0.11 * 1.25 ** k)
        if seen is None and m.diverged():
            seen = it
    assert seen is not None and seen <= 93
    assert "diverged" in m.diverged()


def test_a_runaway_drag_alone_is_caught():
    m = ConvergenceMonitor(ConvergenceSettings())
    _feed(m, range(1, 61), lambda it: 0.05, lambda it: 0.006)
    _feed(m, range(61, 70), lambda it: 0.05, lambda it: 0.006 * 1.6 ** (it - 60))
    said = m.diverged()
    assert said and "ran away" in said


def test_an_oscillating_drag_and_a_brief_spike_are_not_divergence():
    """A wet transom sheds an unsteady wake: the drag swings by tens of per cent around its mean; a mesh adaption
    lifts the residuals above 1 for a few iterations.  Neither is a divergence."""
    m = ConvergenceMonitor(ConvergenceSettings())
    _feed(m, range(1, 301), lambda it: 0.08 * 0.995 ** it + 0.01, lambda it: 0.007 * (1 + 0.6 * math.sin(it / 7.0)))
    assert m.diverged() is None
    _feed(m, range(301, 304), lambda it: 2.5, lambda it: 0.007)          # 3 iterations above 1, then back
    _feed(m, range(304, 320), lambda it: 0.02, lambda it: 0.007)
    assert m.diverged() is None
    early = ConvergenceMonitor(ConvergenceSettings())                      # the start-up of a free-surface solve
    _feed(early, range(1, 26), lambda it: 3.0 / it, lambda it: 0.05 * 1.1 ** it)
    assert early.diverged() is None


# ---------------------------------------------------------------------------------------------- sanity limits
def _results(**over):
    r = {"full_ship": {"R_total": 26.0, "C_T": 0.0073, "C_F": 0.0035, "C_F_ittc57": 0.0032, "fn": 0.23, "F_vertical": -180.0, "rho": 998.2, "g": 9.81},
         "fluent": {"buoyancy_full": 4080.0, "wetted_area_model": 1.70, "wetted_area_dynamic_model": 1.68},
         "hydrostatics": {"T": 0.25, "VOLM": 0.4166},
         "attitude_estimate": {"sinkage_m": 0.0096, "trim_deg": 0.11},
         "nominal_wake": {"w_nominal": 0.044}, "holtrop_mennen": {"C_T": 0.0068},
         "convergence": {"numerical": {"residual_max": 0.09, "worst_equation": "continuity"}}}
    for k, v in over.items():
        r[k] = {**r.get(k, {}), **v}
    return r


def test_a_plausible_run_passes():
    s = sanity.check(_results())
    assert s["verdict"] == "plausible" and not s["items"]
    assert sanity.attitude_credible({"full_ship": {}})                   # nothing to judge: shown as it is


def test_the_diverged_live_run_is_not_valid():
    r = _results(full_ship={"R_total": -4127.0, "C_T": -1.17, "F_vertical": 57544.0}, fluent={"buoyancy_full": 2847.0},
                 hydrostatics={"T": 0.22}, attitude_estimate={"sinkage_m": -3.78, "trim_deg": 166.8},
                 convergence={"numerical": {"residual_max": 6.56, "worst_equation": "continuity"}})
    s = sanity.check(r)
    names = {i["name"] for i in s["items"] if i["status"] == "invalid"}
    assert s["verdict"] == "invalid" and s["summary"].startswith("NOT VALID")
    assert names >= {"Total resistance", "Vertical force", "Sinkage and trim estimate", "Residuals"}
    assert not sanity.attitude_credible(r)
    assert sanity.of({**r, "sanity": None})["verdict"] == "invalid"      # results written before the limits: worked out


@pytest.mark.parametrize("over, name, status", [
    ({"full_ship": {"C_T": 0.0015}}, "Total resistance", "invalid"),       # below the friction of a flat plate
    ({"full_ship": {"C_T": 0.12}}, "Total resistance", "invalid"),         # 37 x the friction
    ({"full_ship": {"C_F": 0.0012}}, "Friction", "check"),                 # wall resolution off
    ({"full_ship": {"C_T": 0.038}}, "Total resistance", "check"),          # 12 x the friction: not settled
    ({"holtrop_mennen": {"C_T": 0.0025}}, "Against Holtrop-Mennen", "check"),
    ({"full_ship": {"F_vertical": 1500.0}}, "Vertical force", "check"),
    ({"attitude_estimate": {"sinkage_m": 0.09, "trim_deg": 0.5}}, "Sinkage and trim estimate", "check"),
    ({"fluent": {"wetted_area_dynamic_model": 2.4}}, "Wetted area", "check"),
    ({"nominal_wake": {"w_nominal": 0.95}}, "Nominal wake", "check"),
])
def test_each_limit_is_relative_to_the_same_hull(over, name, status):
    s = sanity.check(_results(**over))
    assert any(i["name"] == name and i["status"] == status for i in s["items"]), s


def test_planing_speeds_are_not_held_to_displacement_lift():
    s = sanity.check(_results(full_ship={"fn": 1.4, "F_vertical": 3000.0}))
    assert all(i["name"] != "Vertical force" for i in s["items"])


# ---------------------------------------------------------------------------------------------- y+
RHO, MU = 998.2, 0.00089


@pytest.mark.parametrize("speeds, L, regime, lo, hi", [
    ([1.45], 3.0, "wall functions", 50, 50),          # a towing-tank model: the ITTC band
    ([2.3], 3.5, "wall functions", 50, 50),
    ([0.8, 1.2, 1.6], 4.0, "wall functions", 60, 80),  # a sweep: the slowest speed stays above 30
    ([7.7], 320.0, "wall functions", 150, 300),       # full scale: a first cell the prism stack can reach
    ([0.3], 1.0, "wall resolved", 1, 1),              # small and slow: the boundary layer is too thin for wall functions
])
def test_the_recommended_yplus_follows_from_the_hull_and_its_speeds(speeds, L, regime, lo, hi):
    r = yp.recommend_yplus(speeds, L, RHO, MU)
    assert r["regime"] == regime and lo <= r["recommended"] <= hi, r
    a = r["alternative"]
    assert a["regime"] != regime and a["layers"] > 0 and a["first_height_m"] > 0
    if regime == "wall functions":                    # every speed of the sweep inside the log layer
        y_lo = yp.yplus_for_first_height(r["first_height_m"], min(speeds), L, RHO, MU)
        assert y_lo >= 30.0 * 0.999
    assert "Recommended for this hull" in yp.recommendation_text(r)


def test_the_form_of_the_hull_is_named_in_the_alternative():
    r = yp.recommend_yplus([1.26], 5.0, RHO, MU, features={"transom": {"immersed": True}}, cb=0.8)
    assert "full form" in r["alternative"]["note"] and "immersed transom" in r["alternative"]["note"]


def _cfg(target, mode, size_factor=1.0):
    return {"mesh": {"face_size_ship": 0.01, "size_factor": size_factor, "yplus_factor": size_factor, "reference_length": 3.014,
                     "hull_prisms": {"enabled": True, "target_yplus": target, "target_mode": mode, "growth": 1.2, "layers": 8}}}


def test_an_exact_target_is_kept_whatever_the_reynolds_number_and_the_mesh_quality():
    full_scale = dict(speed=7.7, length=320.0, rho=RHO, mu=MU)
    auto = yp.design_from_config(_cfg(50.0, "auto", 0.71), **full_scale)
    exact = yp.design_from_config(_cfg(50.0, "exact", 0.71), **full_scale)
    assert auto.target_yplus > 100                                      # scaled for the Reynolds number
    assert exact.target_yplus == pytest.approx(50.0) and "exactly" in exact.rules[0]
    one = yp.design_from_config(_cfg(1.0, "exact", 1.41), speed=1.45, length=3.0, rho=RHO, mu=MU)
    assert one.target_yplus == pytest.approx(1.0)
    assert yp.yplus_for_first_height(one.first_height, 1.45, 3.0, RHO, MU) == pytest.approx(1.0, rel=1e-6)


# ---------------------------------------------------------------------------------------------- hull extents check
def test_the_hull_extent_check_compares_only_a_separate_mesh_file(capsys):
    import run_hull_resistance as rhr

    params = {"baseline_adjustment": {"hull_bounds_cfd_frame": [[-1.75, -0.25, -0.14], [1.75, 0.25, 0.112]]},
              "hydrostatics": {"LWL": 3.5}, "source_mesh": "run/hydro/hull_tessellated.stl"}
    loose = {"hull_bbox_cfd": [[-1.8157, -0.0005, -0.1403], [1.7505, 0.251, 0.1128]]}     # loose CAD boxes of free-form faces
    rhr._compare_hull_boxes(params, loose, {"hull": {"mesh_file": None}})                  # the CAD tessellated: same hull
    assert capsys.readouterr().out == ""
    sep = dict(params, source_mesh="hull.stl")
    rhr._compare_hull_boxes(sep, loose, {"hull": {"mesh_file": "hull.stl"}})               # within 5 % of L
    assert capsys.readouterr().out == ""
    mm = {"hull_bbox_cfd": [[v * 1000 for v in c] for c in loose["hull_bbox_cfd"]]}       # a file in millimetres
    rhr._compare_hull_boxes(sep, mm, {"hull": {"mesh_file": "hull.stl"}})
    assert "WARNING" in capsys.readouterr().out


def test_an_exact_target_still_gets_enough_layers_to_reach_the_face_size():
    for target, V, L in ((1.0, 1.26, 5.0), (300.0, 7.7, 320.0)):
        d = yp.design_from_config(_cfg(target, "exact"), speed=V, length=L, rho=RHO, mu=MU)
        assert d.target_yplus == pytest.approx(target)
        assert d.n_layers > 8 and d.transition_ratio >= 0.3, (target, d.n_layers, d.transition_ratio)


def test_a_drag_that_has_not_settled_is_marked_to_check_on_the_summary():
    """The live cruiser-stern rerun (time-scale factor 0.05, 200 iterations) was plausible in every physical limit
    while its drag was still falling: the summary must not give that resistance as a settled value."""
    eng = {"converged": False, "window": 200, "window_used": 200, "min_iterations": 200, "tolerance_pct": 0.5,
           "band_pct": 343.9, "drift_pct": 60.9, "trend_pct": 134.3, "samples": 200}
    s = sanity.check({**_results(convergence={"engineering": eng}), "iterations": 200})
    (item,) = s["items"]
    assert s["verdict"] == "check" and item["name"] == "Steady drag" and "has not settled" in item["detail"]
    assert "344 %" in item["detail"] and "0.5 %" in item["detail"] and s["summary"].startswith("Plausible, with values to check")
    short = {"converged": False, "window": 200, "min_iterations": 200, "tolerance_pct": 0.5, "band_pct": 380.1, "samples": 100}
    s = sanity.check({**_results(convergence={"engineering": short}), "iterations": 100})
    assert s["verdict"] == "check" and "only 100 iterations" in s["items"][0]["detail"] and "at least 200" in s["items"][0]["detail"]
    held = {"converged": True, "window": 534, "band_pct": 0.41, "drift_pct": 0.01, "trend_pct": 0.08, "tolerance_pct": 0.5}
    s = sanity.check(_results(convergence={"engineering": held}))
    assert s["verdict"] == "plausible" and "the drag has settled" in s["summary"]
    assert "settled" not in sanity.check(_results())["summary"]           # results without the mark: no claim either way


def test_a_recovered_blow_up_is_marked_to_check_and_named_in_the_reports():
    from hullres.convergence import retry_words

    rr = [{"detected_at": 100, "restarted_from": 60, "time_scale_factor": 0.05, "previous_factor": 0.1, "said": "x", "superseded": 40}]
    s = sanity.check({**_results(), "divergence_retries": rr})
    assert s["verdict"] == "check" and s["items"][0]["name"] == "Recovered blow-up" and "back to 60" in s["items"][0]["detail"]
    assert retry_words({"divergence_retries": rr}) == "recovered from 1 blow-up (at iteration 100 back to iteration 60 with the time-scale factor 0.05)"
    assert retry_words({}) == ""
