"""0.18.0: the propulsion chapter of the reports (hullres.propulsion_report): every part of the propulsion, the decision
matrix behind the recommended propeller and the reasons for it, the same in the PDF, the HTML report and the deck; the
tie rule named when it decided; the F_D of a run checked against its ITTC-78 parts."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("trimesh")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from hullres import naval_arch as na  # noqa: E402
from hullres import propdesign  # noqa: E402
from hullres import propeller as pr  # noqa: E402
from hullres import propulsion_report as P  # noqa: E402


def _sec(ch, sid):
    return next((s for s in ch if s["id"] == sid), None)


def _tables(sec):
    return {b["title"]: b for b in sec["blocks"] if b["kind"] == "table"}


def _why(ch):
    rec = _sec(ch, "prop-recommendation")
    return next(b for b in rec["blocks"] if b["kind"] == "bullets" and not b.get("numbered"))["items"]


def test_a_twin_run_gets_every_part_of_the_propulsion_and_the_decision_matrix(tmp_path):
    from test_design_matrix import _twin_run_folder

    w, pw, d = _twin_run_folder(tmp_path)
    ch = P.chapter(w)
    ids = [s["id"] for s in ch]
    for sid in ("prop-summary", "prop-model", "prop-procedure", "prop-point", "prop-ship", "prop-context", "prop-recommendation", "prop-symbols"):
        assert sid in ids, sid
    point = _tables(_sec(ch, "prop-point"))["The self-propulsion point at model scale"]
    assert point["header"][1:3] == ["Each propeller", "All propellers"]
    rows = {r[0]: r for r in point["rows"]}
    assert rows["Thrust T"][2] == P._fo(2 * pw["T"])                              # all propellers: N T
    t = _tables(_sec(ch, "prop-recommendation"))
    m = t["The decision matrix: every candidate against every criterion"]
    assert m["header"][0] == "Criterion" and len(m["header"]) == 1 + len(d["candidates"])
    mr = {r[0]: r for r in m["rows"]}
    for crit in ("Keller's minimum A_E/A_0", "Burrill margin (+: below the line)", "Quasi-propulsive efficiency η_D", "Blade-rate frequency Z n [Hz]",
                 "Passes", "Rank by η_D (of those that pass)", "Outcome"):
        assert crit in mr, crit
    assert mr["Outcome"][1:].count("RECOMMENDED") == 1
    rec = d["recommended"]
    col = 1 + [c["Z"] for c in d["candidates"]].index(rec["Z"])
    assert mr["Outcome"][col] == "RECOMMENDED" and mr["η_D against the best"][col] == "best"
    steps = next(b for k, b in t.items() if k.startswith("How each blade area was reached"))
    assert sum(1 for r in steps["rows"] if r[-1] == "kept") == sum(1 for c in d["candidates"] if c.get("passes"))
    why = _why(ch)
    assert why[0].startswith("Feasible:") and any(x.startswith("Ranked by η_D") for x in why) and any(x.startswith("What would change") for x in why)
    assert any("the highest η_D" in x or "tie rule decided" in x for x in why)
    sens = t["The recommendation on two bases"]                                     # the CFD point was used: Holtrop's basis beside it
    assert sens["header"][2] == "Holtrop's factors" and any(r[0] == "Recommended" for r in sens["rows"])


def test_when_the_tie_rule_decided_the_reasons_say_so(tmp_path):
    """Design data whose recommendation is not the best eta_D (five blades preferred within the tolerance), without the
    0.18.0 decision record: the reasons must name the tie rule, not the efficiency."""
    from test_propdesign_chain import _params_results

    params, res, cfg = _params_results()
    d = propdesign._clean(propdesign.design(res, params, cfg, hull=None))
    rec = d["recommended"]
    other = next(c for c in d["candidates"] if c["Z"] != rec["Z"] and c.get("passes"))
    other["eta_D"] = rec["eta_D"] * 1.003                                           # 0.3 % better: inside the 0.5 % tolerance
    d.pop("decision", None)
    d["settings"]["prefer_blades"] = rec["Z"]
    w = tmp_path / "run"
    (w / "post").mkdir(parents=True)
    (w / "hydro").mkdir()
    (w / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    (w / "post" / "propeller_design.json").write_text(json.dumps(d), encoding="utf-8")
    (w / "post" / "resistance_results.json").write_text(json.dumps(res | {"propeller_design": {"file": str(w / "post" / "propeller_design.json")}}), encoding="utf-8")
    why = _why(P.chapter(w, cfg={}))
    tie = [x for x in why if x.startswith("The tie rule decided")]
    assert tie and f"B{rec['Z']}" in tie[0] and f"B{other['Z']}" in tie[0] and "0.3 % below" in tie[0]


def test_the_f_d_of_a_run_is_checked_against_its_ittc78_parts(tmp_path):
    e = na.ittc78_extrapolate(c_t_model=0.00623, re_model=6.5e6, one_plus_k=1.238, scale=25.0, speed_ship=7.26, length_ship=100.0,
                              wetted_area_ship=2130.0)
    fs = {"C_T": 0.00552, "speed": 1.452, "wetted_area": 3.409}
    params = {"fluids": {"water": {"rho": 998.2}}}
    q = 0.5 * 998.2 * 1.452 ** 2
    right = pr.friction_correction(e, 0.00552, q, 3.409)
    for F_D, flagged in ((right, False), (q * 3.409 * (0.00552 - e["C_TS"]), True)):     # the second: two bases of C_T mixed
        run = P.Run(tmp_path, results={"ittc78": e, "full_ship": fs, "powering": {"rpm": 1000.0, "F_D": F_D, "R_T0": 22.35}}, params=params, cfg={})
        chk = P._fd_check(run)
        assert chk["inconsistent"] is flagged and chk["consistent"] == pytest.approx(right)
        if flagged:
            assert "two different bases" in chk["text"] and f"{right:.4g} N" in chk["text"]


def test_the_pdf_the_html_report_and_the_deck_carry_the_chapter(tmp_path):
    from test_report_html import _run_folder

    from hullres import report_html, report_pdf, report_pptx

    w = _run_folder(tmp_path)
    rp = w / "post" / "resistance_results.json"
    res = json.loads(rp.read_text(encoding="utf-8"))
    res["full_ship"].update(speed=1.452, wetted_area=1.351, length=3.014)           # as the post stage writes them
    rp.write_text(json.dumps(res), encoding="utf-8")
    cfg = {"project_name": "t", "post": {"ittc78_extrapolation": {"enabled": True, "scale": 25.0}}}
    import yaml

    (w / "config_run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    propdesign.run(w, cfg, log=lambda m: None)                                       # the design data of a resistance-only run
    html = Path(report_html.build_html_report(cfg, w)).read_text(encoding="utf-8")
    assert 'id="prop-recommendation"' in html and "The decision matrix: every candidate against every criterion" in html
    assert "Why this propeller" in html and 'id="prop-symbols"' in html
    from pptx import Presentation

    deck = Presentation(str(report_pptx.build_deck(cfg, w)))
    text = " ".join(sh.text_frame.text for s in deck.slides for sh in s.shapes if sh.has_text_frame)
    cells = " ".join(c.text for s in deck.slides for sh in s.shapes if sh.has_table for r in sh.table.rows for c in r.cells)
    assert "The propeller recommendation" in text and "Why this propeller" in text and "RECOMMENDED" in cells and "Burrill margin" in cells
    b = report_pdf.ReportBuilder(cfg, w, tmp_path / "x.pdf")
    items = b.propulsion_section()
    assert len(items) > 20                                                          # the headings, tables, lists and figures
    assert Path(report_pdf.build_report(cfg, w)).stat().st_size > 10000
