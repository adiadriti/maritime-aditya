"""17 November, asked: a single run's headline resistance is the mean over the whole swing of its drag (as the sweep's
table and the ship's ITTC-78 extrapolation already take it), not the last iteration, which lands anywhere on a swing
of ±15 to 20 %.  The last iteration's values are kept beside it."""
import copy
import json

import pytest

from hullres import post_pyfluent as post
from hullres import report_pdf, report_pptx
from hullres import sweep as sw


def _results(period=361.0):
    fs = {"fn": 0.1756, "re": 4.94e6, "C_T": 0.00541, "C_F": 0.00362, "C_P": 0.00179, "C_R": 0.00179, "C_F_ittc57": 0.0036,
          "C_W_estimate": 0.0012, "R_total": 11.15, "R_viscous": 7.46, "R_pressure": 3.69, "P_E": 12.26, "one_plus_k": 1.1,
          "F_vertical": -5.2, "M_pitch": 0.4, "wetted_area": 1.35}
    pm = {"period": period, "window": 361 if period else 200, "basis": "1 whole period of 361 iterations, between the drag's mean crossings"
          if period else "no oscillation found: the last iterations", "C_T": 0.00581, "C_T_min": 0.00500, "C_T_max": 0.00701,
          "C_F": 0.003657, "C_P": 0.00581 - 0.003657, "R_total": 11.96, "R_total_min": 10.3, "R_total_max": 14.43, "iterations": [287, 647],
          "u_i_pct": 17.3, "last_vs_mean_pct": -6.8}
    return {"full_ship": fs, "coefficients_period_mean": pm, "holtrop_mennen": {"C_T": 0.00571, "R_T": 11.75, "P_E": 12.93}, "fluent": {}}


def test_the_headline_becomes_the_mean_over_the_whole_swing():
    r = _results()
    last = copy.deepcopy(r["full_ship"])
    assert post.headline_from_period_mean(r) and post.headline_is_mean(r)
    fs = r["full_ship"]
    assert r["full_ship_last"] == last                                       # the last iteration's, kept as they were
    assert fs["C_T"] == pytest.approx(0.00581) and fs["R_total"] == pytest.approx(11.96) and fs["C_F"] == pytest.approx(0.003657)
    assert fs["C_P"] == pytest.approx(fs["C_T"] - fs["C_F"]) and fs["C_R"] == pytest.approx(fs["C_P"])
    assert fs["C_W_estimate"] == pytest.approx(0.0012 + 0.00581 - 0.00541)     # the friction line does not move
    assert fs["P_E"] == pytest.approx(12.26 * 0.00581 / 0.00541)
    assert fs["R_viscous"] == pytest.approx(7.46 * 0.003657 / 0.00362) and fs["R_pressure"] + fs["R_viscous"] == pytest.approx(fs["R_total"])
    assert (fs["F_vertical"], fs["M_pitch"], fs["C_F_ittc57"], fs["one_plus_k"]) == (-5.2, 0.4, 0.0036, 1.1)   # the free hull's inputs stay
    assert fs["drag_basis"] == "the mean over 1 whole period of 361 iterations (iterations 287 to 647)"
    # a repeat (the recompute tool) starts from the last iteration's again: the same result, never the mean of a mean
    once = copy.deepcopy(fs)
    assert post.headline_from_period_mean(r) and r["full_ship"] == once and r["full_ship_last"] == last
    # a repeat that finds no whole swing goes back to the last iteration
    r["coefficients_period_mean"] = dict(r["coefficients_period_mean"], period=None)
    assert not post.headline_from_period_mean(r) and r["full_ship"] == last and "full_ship_last" not in r and not post.headline_is_mean(r)


def test_no_whole_swing_keeps_the_last_iteration_and_says_so():
    r = _results(period=None)
    assert not post.headline_from_period_mean(r) and r["full_ship"]["R_total"] == 11.15 and "full_ship_last" not in r
    note = post.headline_note(r)
    assert note.startswith("R_T and the coefficients are the last iteration's: no whole swing of the drag was found; over the last 200 iterations")
    assert "R_T ran from 10.3 N to 14.43 N, mean 11.96 N" in note


def test_the_reports_and_the_gui_call_the_headline_a_mean(tmp_path):
    r = _results()
    post.headline_from_period_mean(r)
    note = post.headline_note(r)
    assert note == ("R_T and the coefficients are means over 1 whole period of 361 iterations (iterations 287 to 647): "
                    "R_T runs from 10.3 N to 14.43 N over it (the last iteration 11.15 N).")
    assert report_pdf.headline_words(r) == "the mean over the whole swing"
    rows = report_pdf.swing_rows(r)
    assert rows[0][3].endswith("; the last iteration 11.15") and "run's coefficients" in rows[1][3]
    deck = report_pptx.result_rows(r)
    assert deck[0] == ["Total resistance R_T (the mean over the whole swing)", "11.96 N (the last iteration 11.15 N)"]
    md = post.period_mean_markdown(r["coefficients_period_mean"])
    assert md and any("R_T min 10.3 N, mean 11.96 N, max 14.43 N" in ln for ln in md)
    pytest.importorskip("qtpy.QtWidgets")
    from hullres_gui import panels_run

    r.update(speed={"V": 1.1, "Fn": 0.1756}, hydrostatics={"LWL": 4.0})
    text = panels_run.bottom_line(r)
    assert "R_T 11.96 N" in text.replace(" ", " ") or "11.96" in text
    assert "R_T and the coefficients are means over 1 whole period" in text and "(the last iteration 11.15 N)" in text


def test_a_sweep_takes_the_same_mean_once(tmp_path):
    r = _results()
    before = sw.row_from_results(1, 1.1, copy.deepcopy(r), tmp_path, 792)      # a result from before (the mean kept beside)
    post.headline_from_period_mean(r)
    after = sw.row_from_results(1, 1.1, r, tmp_path, 792)                      # a result since: the mean is the headline
    for k in ("C_T", "C_F", "C_P", "C_W_estimate", "R_T_N", "P_E_W", "R_T_last_N", "R_T_min_N", "R_T_max_N"):
        assert after[k] == pytest.approx(before[k]), k
    assert after["R_T_N"] == pytest.approx(11.96) and after["R_T_last_N"] == pytest.approx(11.15)


def test_the_post_stage_applies_it_where_it_finds_the_swing():
    import inspect

    src = inspect.getsource(post._post_process)
    i, j = src.index("period_mean_coefficients(hist"), src.index("headline_from_period_mean(results)")
    assert i < j < src.index("attitude_hist = None")                        # after the mean, before anything reads the results
    from hullres import repoint

    rs = inspect.getsource(repoint)
    assert 'res.get("full_ship_last") or res.get("full_ship")' in rs and "headline_from_period_mean(res)" in rs
    assert json.dumps(_results())                                            # the results stay plain JSON
