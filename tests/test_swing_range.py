"""17 November, asked: report the drag over the whole swing as its minimum, maximum and mean.  The post stage keeps
them beside the mean (R_T and C_T over the window the mean was taken on, and its iterations); the single run's PDF,
HTML and deck, the GUI, the sweep's table, notes, CSV and curve, and the self-propelled R_T0 show them."""
import json
import math

import numpy as np
import pytest

from hullres import post_pyfluent as post
from hullres import powering as pw
from hullres import report_pdf, report_pptx
from hullres import sweep as sw


def _swinging(n=900, period=300.0, mean=0.006, amp=0.0005, start=1):
    it = np.arange(start, start + n, dtype=float)
    return it, mean + amp * np.sin(2 * np.pi * it / period)


def test_the_post_stage_keeps_the_min_and_max_of_the_whole_swing():
    it, cd = _swinging()
    full = {"C_T": float(cd[-1]) * 1.02, "C_F": 0.0036, "R_total": 12.0 * float(cd[-1]) / 0.006}
    pm = post.period_mean_coefficients({"iteration": it, "cd_drag": cd}, full)
    assert pm["period"] == pytest.approx(300.0, rel=0.03)
    k = 1.02                                                       # the monitor scaled to the force integration
    assert pm["C_T_min"] == pytest.approx(k * 0.0055, rel=2e-3) and pm["C_T_max"] == pytest.approx(k * 0.0065, rel=2e-3)
    assert pm["C_T_min"] < pm["C_T"] < pm["C_T_max"] and pm["C_T"] == pytest.approx(k * 0.006, rel=2e-3)
    assert pm["R_total_min"] == pytest.approx(12.0 * 0.0055 / 0.006, rel=2e-3) and pm["R_total_max"] == pytest.approx(13.0, rel=2e-3)
    a, b = pm["iterations"]
    assert it[0] <= a < b <= it[-1] and (b - a + 1) == pytest.approx(pm["window"], abs=1)
    s = post.swing_range(pm)
    assert s["whole"] and s["R_T"][0] < s["R_T"][1] < s["R_T"][2] and "periods of" in s["over"] and f"(iterations {a} to {b})" in s["over"]
    said = post.swing_sentence(pm)
    assert said.startswith("Over ") and "R_T runs from 11" in said and "to 13 N" in said and "mean 12" in said
    # no swing in the history: the spread over the last iterations, said as such
    it2 = np.arange(1, 401, dtype=float)
    cd2 = 0.006 + 1e-6 * np.cos(it2)                                  # flat with a little noise
    pm2 = post.period_mean_coefficients({"iteration": it2, "cd_drag": cd2}, {"C_T": 0.006, "R_total": 12.0})
    s2 = post.swing_range(pm2)
    if not s2["whole"]:
        assert s2["over"].startswith(f"the last {pm2['window']} iterations") and "no whole swing" in s2["over"]
    # a result written before the min and max were kept: nothing is made up
    assert post.swing_range({"C_T": 0.006, "R_total": 12.0, "period": 300.0}) is None and post.swing_sentence({}) == ""


def _pm(period=361.0):
    return {"period": period, "window": 361 if period else 200, "basis": "1 whole period of 361 iterations, between the drag's mean crossings"
            if period else "no oscillation found: the last iterations", "C_T": 0.00581, "C_T_min": 0.00545, "C_T_max": 0.00620,
            "C_F": 0.003657, "C_P": 0.00581 - 0.003657, "R_total": 11.96, "R_total_min": 11.22, "R_total_max": 12.76, "iterations": [431, 791],
            "u_i_pct": 6.4, "last_vs_mean_pct": -6.8}


def _res(period=361.0):
    fs = {"fn": 0.1756, "re": 4.94e6, "C_T": 0.00541, "C_F": 0.00362, "C_P": 0.00179, "C_R": 0.00179, "C_F_ittc57": 0.0036,
          "C_W_estimate": 0.0012, "R_total": 11.15, "P_E": 12.26, "one_plus_k": 1.1}
    return {"full_ship": fs, "coefficients_period_mean": _pm(period), "holtrop_mennen": {"C_T": 0.00571, "R_T": 11.75, "P_E": 12.93}, "fluent": {}}


def test_the_single_run_reports_give_min_mean_and_max(tmp_path):
    r = _res()
    rows = report_pdf.swing_rows(r)
    assert rows[0][1] == "11.22 / 11.96 / 12.76" and rows[0][3].startswith("over 1 whole period of 361 iterations (iterations 431 to 791)")
    assert rows[1][1] == "0.00545 / 0.00581 / 0.0062" and "ITTC-78" in rows[1][3]
    assert report_pdf.swing_rows({"coefficients_period_mean": {"C_T": 0.0058, "period": 361.0}}) == []      # an older result: no rows
    deck = report_pptx.result_rows(r)
    assert deck[0][0] == "Total resistance R_T (the last iteration)" and deck[1][0] == "R_T over the whole swing: min / mean / max"
    assert deck[1][1] == "11.22 / 11.96 / 12.76 N"
    lines = [ln for ln in post.period_mean_markdown(r["coefficients_period_mean"]) if "R_T min" in ln]
    assert lines and lines[0].startswith("- over 1 whole period of 361 iterations (iterations 431 to 791): R_T min 11.22 N, mean 11.96 N, max 12.76 N")
    assert not any("R_T min" in ln for ln in post.period_mean_markdown({k: v for k, v in r["coefficients_period_mean"].items() if "min" not in k}))


def test_the_html_report_shows_the_swing(tmp_path):
    from test_report_html import _run_folder

    from hullres.report_html import build_html_report

    work = _run_folder(tmp_path)
    p = work / "post" / "resistance_results.json"
    res = json.loads(p.read_text(encoding="utf-8"))
    res["coefficients_period_mean"] = dict(_pm(), R_total=7.10, R_total_min=6.80, R_total_max=7.40)
    p.write_text(json.dumps(res), encoding="utf-8")
    cfg = {"project_name": "t", "report": {"client": "WDB", "author": "x"}, "solver": {"iterations": 300, "processor_count": 4, "advanced": {}},
           "mesh": {"processor_count": 4}, "post": {}}
    html = build_html_report(cfg, work, plotlyjs="cdn").read_text(encoding="utf-8")
    assert "over the swing [N]: min / mean / max" in html and "6.8 / 7.1 / 7.4" in html
    assert "the coefficients are the last iteration" in html                    # a result from before: its headline said as such
    assert "R<sub>T</sub> runs from 6.8 N to 7.4 N, mean 7.1 N" in html


def test_the_sweep_gives_each_speed_its_swing(tmp_path):
    from test_disk_modes import _stage_params
    from test_powering import _cfg

    r = sw.row_from_results(1, 1.1, _res(), tmp_path, 792)
    assert (r["R_T_min_N"], r["R_T_mean_N"], r["R_T_max_N"]) == (11.22, 11.96, 12.76) and r["R_T_N"] == pytest.approx(11.96)
    assert (r["C_T_min"], r["C_T_max"]) == (0.00545, 0.0062) and r["swing_over"].startswith("1 whole period")
    q = sw.row_from_results(2, 1.3, _res(None), tmp_path, 671)        # no whole swing: the last iteration, the spread beside it
    assert q["R_T_N"] == pytest.approx(11.15) and q["R_T_mean_N"] == pytest.approx(11.96)
    notes = sw.drag_notes([r, q])
    assert notes[0] == ("1.1 m/s: the mean over 1 whole period of 361 iterations, between the drag's mean crossings (iterations 431 to 791): "
                        "R_T min 11.22 N, mean 11.96 N, max 12.76 N (the last iteration 11.15 N)")
    assert notes[1] == ("1.3 m/s: the last iteration (no whole swing of the drag found); over the last 200 iterations (iterations 431 to 791): "
                        "R_T min 11.22 N, mean 11.96 N, max 12.76 N")
    cfg = _cfg(tmp_path)
    cfg["sweep"].update(enabled=True, speeds=[1.1, 1.3], include_design_speed=False)
    state, params = _stage_params(tmp_path, cfg)
    s = sw.aggregate([r, q], tmp_path / "sweep", cfg, params)
    head = (tmp_path / "sweep" / "sweep_results.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"R_T_min_N", "R_T_mean_N", "R_T_max_N", "C_T_min", "C_T_mean", "C_T_max", "swing_over"} <= set(head)
    assert s["figures"] and (tmp_path / "sweep" / "resistance_curve.png").stat().st_size > 10000      # with the min-to-max bars
    assert "R_T min 11.22 N" in (tmp_path / "sweep" / "sweep_report.md").read_text(encoding="utf-8")


def test_the_self_propelled_r_t0_says_its_swing():
    it, rt = _swinging(n=700, period=320.0, mean=14.8, amp=0.6)
    mean, per, basis = pw.drag_period_mean(it, rt, 200)
    assert per == pytest.approx(320.0, rel=0.05) and mean == pytest.approx(14.8, abs=0.05)
    lo, hi = (float(x) for x in basis.split("min ")[1].replace(" N", "").split(", max "))
    assert lo == pytest.approx(14.2, abs=0.02) and hi == pytest.approx(15.4, abs=0.02) and lo < mean < hi


def test_the_gui_shows_the_swing():
    pytest.importorskip("qtpy.QtWidgets")
    from hullres_gui import panels_run

    r = _res()
    rows = dict(panels_run._swing_table_rows(r))
    assert rows["R_T over the whole swing: min / mean / max [N]"] == "11.22 / 11.96 / 12.76"
    assert rows["C_T over the whole swing: min / mean / max"] == "0.00545 / 0.00581 / 0.00620"
    assert panels_run._swing_table_rows({"coefficients_period_mean": {"C_T": 0.0058}}) == []
    r.update(speed={"V": 1.1, "Fn": 0.1756}, hydrostatics={"LWL": 3.0})
    text = panels_run.bottom_line(r)
    assert "R_T runs from" in text and "(C_T 0.00545 to 0.0062, mean 0.00581)" in text
    assert not math.isnan(0.0)
