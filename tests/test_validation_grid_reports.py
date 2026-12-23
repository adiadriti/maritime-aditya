"""Synthetic three-grid evidence only. Never load a case file or launch a solver."""

import copy
import xml.etree.ElementTree as ET

import pytest

from hullres import validation_suite as validation
from hullres.blade import benchmark_evidence
from hullres.blade.grid_convergence import triplet


def _study():
    h = [0.016, 0.0125, 0.01]
    levels = [
        dict(label=label, cells=cells, copies=3, h_m=spacing, source=f"verification/p4119/{label} & test.json")
        for label, cells, spacing in zip(("Coarse", "Medium", "Fine"), (125000, 262144, 512000), h)
    ]
    rows = []
    for j in (0.500, 0.833, 1.100):
        for metric, values, reference in (
            ("KT", [0.32, 0.3075, 0.30], 0.25),
            ("10KQ", [0.403, 0.406, 0.405], 0.45),
            ("eta_0", [0.605, 0.6001, 0.60], 0.6),
        ):
            span = [0.00051, 0.00042, 0.00031]
            rows.append(dict(
                **triplet(h, values, span), j=j, metric=metric, sampled_span=span,
                iteration_screen=j != 0.833, reference=reference,
                fine_error_pct=validation._error(values[-1], reference),
            ))
    return dict(levels=levels, rows=rows, notes=[
        "Effective spacing uses sector volume divided by the number of cells, raised to the power 1/3.",
        "Use the last four samples. Treat changes < noise as unresolved.",
        "The grid convergence index (GCI) excludes experimental and model uncertainty.",
        "At least one solution missed the load or residual screen. Treat fitted indices as provisional.",
    ])


@pytest.fixture
def with_study(monkeypatch):
    study = _study()

    def add_comparisons(assessment, raw, directory):
        entry = next(c for c in assessment["benchmarks"] if c["code"] == "DTMB_P4119")
        # Reruns have their own pages. The common study is printed once.
        entry["comparisons"] = [dict(entry, label="Rerun 1", evidence_status="Diagnostic mesh")]
        entry["refinement"] = study
        return assessment

    monkeypatch.setattr(benchmark_evidence, "add_comparisons", add_comparisons)
    return study


def test_grid_html_reports_separate_numerical_and_physical_evidence(with_study, tmp_path):
    before = copy.deepcopy(with_study)
    path = validation.build_validation_html_report({"benchmarks": {}}, tmp_path / "synthetic.html")
    document = path.read_text(encoding="utf-8")
    assert document.count('<article class="grid-study">') == 1
    fragment = document.split('<article class="grid-study">')[1].split("</article>")[0]
    report = ET.fromstring("<section>" + fragment.replace("&nbsp;", "&#160;") + "</section>")
    tables = {
        table.attrib["aria-label"]: [
            ["".join(cell.itertext()) for cell in tr] for tr in table.findall("./tbody/tr")
        ] for table in report.findall(".//table")
    }
    levels = tables["Grid definitions"]
    physical = tables["Physical comparison"]
    numerical = tables["Numerical convergence"]
    assert len(levels) == 3 and len(physical) == len(numerical) == 9
    assert levels[1] == ["Medium", "262,144", "3", "0.0125", "verification/p4119/Medium & test.json"]
    assert physical[0] == ["0.500", "KT", "0.32", "0.3075", "0.3", "0.25", "+20.00%", "FAIL"]
    assert physical[1][-2:] == ["-10.00%", "REVIEW"]
    assert physical[2][-1] == "PASS"
    assert numerical[0][2:5] == ["0.00051", "0.00042", "0.00031"]
    assert float(numerical[0][6]) == pytest.approx(with_study["rows"][0]["order"], rel=0.001)
    assert float(numerical[0][7].rstrip("%")) == pytest.approx(with_study["rows"][0]["gci_pct"], rel=0.001)
    assert numerical[1][5:] == ["Oscillatory", "—", "—", "Met"]
    assert numerical[2][5:] == ["Within load variation", "—", "—", "Met"]
    assert numerical[3][-1] == "Missed" and physical[5][-1] == "PASS"
    assert "changes &lt; noise" in fragment and "provisional" in fragment
    assert "3 of 9" in fragment and "6 of 9" in fragment
    assert with_study == before


def test_grid_pdf_draws_all_rows_and_limits_on_one_dedicated_page(with_study, monkeypatch, tmp_path):
    from reportlab.platypus import Paragraph

    pages = {}
    draw = Paragraph.draw

    def capture(self):
        pages.setdefault(self.canv.getPageNumber(), []).append(self.getPlainText())
        return draw(self)

    monkeypatch.setattr(Paragraph, "draw", capture)
    path = validation.build_validation_pdf_report({"benchmarks": {}}, tmp_path / "synthetic.pdf")
    assert path.read_bytes().startswith(b"%PDF")
    (page,) = [lines for lines in pages.values() if "Grid convergence" in lines]
    assert "Grid definitions" in page and "Numerical convergence" in page and "Physical comparison" in page
    assert page.count("0.833") == 6 and page.count("KT") == 6
    assert page.count("0.00051") == 9 and page.count("Missed") == 3
    assert page.count("FAIL") == page.count("REVIEW") == page.count("PASS") == 3
    assert "0.0125" in page and "262,144" in page
    assert "Within load variation" in page and "Oscillatory" in page
    assert f"{with_study['rows'][0]['gci_pct']:.4g}%" in page
    assert any("provisional" in line for line in page)


def test_report_omits_missing_study_and_hides_nonfinite_numbers(tmp_path):
    path = validation.build_validation_html_report({"benchmarks": {}}, tmp_path / "no_study.html")
    assert '<article class="grid-study">' not in path.read_text(encoding="utf-8")
    study = _study()
    study["rows"][0].update(gci_pct=float("nan"), order=float("inf"), iteration_screen=None,
                            fine_error_pct=None, sampled_span=[])
    _, physical, numerical = validation._grid_tables(study)
    assert physical[-1][0][-2:] == ["—", "MISSING"]
    assert numerical[-1][0][2:5] == ["—"] * 3
    assert numerical[-1][0][-3:] == ["—", "—", "Unknown"]


@pytest.fixture
def mixed_history(monkeypatch):
    """Two independent grid studies followed by controls with different coverage."""
    open_water = _study()
    bollard = _study()
    for level in bollard["levels"]:
        level.update(copies=4, source=level["source"].replace("/p4119/", "/ka470/"))
    for metric, row in zip(("KT_rotor", "KT_nozzle", "KT_total", "10KQ", "eta_BP"), bollard["rows"]):
        row.update(j=0, metric=metric)
    del bollard["rows"][5:]
    studies = {"DTMB_P4119": open_water, "MARIN_KA470_19A": bollard}

    def add_comparisons(assessment, raw, directory):
        for entry in assessment["benchmarks"]:
            if entry["code"] not in studies:
                continue
            study = studies[entry["code"]]
            full = ["0.000", "0.400"] if study is bollard else ["0.500", "0.833", "1.100"]
            single = ["0.000"] if study is bollard else ["1.100"]
            levels = study["levels"]
            history = [dict(entry, label="Reference audit", evidence_status="Geometry differs")]
            for i in range(1, 11):
                grid = levels[i - 1] if i <= len(levels) else None
                recorded = single if i == 9 or (grid and study is bollard) else full
                history.append(dict(
                    entry, label=f"Rerun {i}", evidence_status="Diagnostic mesh",
                    source=grid["source"] if grid else f"verification/control-{i}.json",
                    monitor_summary={j: {} for j in recorded},
                    checkpoint={"sector_multiplier": 1 if i == 10 else levels[0]["copies"]},
                ))
            entry.update(comparisons=history, refinement=study)
        return assessment

    monkeypatch.setattr(benchmark_evidence, "add_comparisons", add_comparisons)
    return open_water, bollard


def test_grid_reports_distinguish_bollard_and_controls(mixed_history, tmp_path):
    summary = {"benchmarks": {}}
    path = validation.build_validation_html_report(summary, tmp_path / "two-studies.html")
    report = path.read_text(encoding="utf-8")
    _, first, second = report.split('<article class="grid-study">')
    assert "J = 0.500, 0.833, 1.100" in first
    assert "Bollard" not in first
    fragment = second.split("</article>")[0]
    assert "Bollard only · J = 0.000" in fragment and "eta_BP is the bollard figure of merit" in fragment
    assert "0.400" not in fragment
    parsed = ET.fromstring("<section>" + fragment.replace("&nbsp;", "&#160;") + "</section>")
    grids, physical, numerical = parsed.findall(".//tbody")
    assert [row[2].text for row in grids] == ["4", "4", "4"]
    for table in (physical, numerical):
        assert [row[0].text for row in table] == ["0.000"] * 5
        assert [row[1].text for row in table] == ["KT_rotor", "KT_nozzle", "KT_total", "10KQ", "eta_BP"]
    assert "Fine grid · Sector multiplier ×4 · Recorded J = 0.000" in report
    assert "Full annulus · Recorded J = 0.000, 0.400" in report
    assert "Full annulus · Recorded J = 0.500, 0.833, 1.100" in report
    history = report.split('<article class="history">')[1].split("</article>")[0]
    for value in ("J = 0.000", "J = 1.100"):
        assert f"<td>Rerun 9</td><td>{value}</td>" in history
    assert history.count("<td>Rerun 10</td>") == 2


def test_pdf_keeps_both_studies_and_long_history_on_separate_pages(mixed_history, monkeypatch, tmp_path):
    from reportlab.platypus import Paragraph

    pages = {}
    draw = Paragraph.draw

    def capture(self):
        pages.setdefault(self.canv.getPageNumber(), []).append(self.getPlainText())
        return draw(self)

    monkeypatch.setattr(Paragraph, "draw", capture)
    validation.build_validation_pdf_report({"benchmarks": {}}, tmp_path / "two-studies.pdf")
    assert "Benchmark history" in pages[1] and "Scope" in pages[1]
    assert [i for i, page in pages.items() if "Grid convergence" in page] == [2, 3]
    assert "Interpretation and limits" in pages[2] and "Interpretation and limits" in pages[3]
    assert pages[3].count("0.000") == 10 and pages[3].count("4") == 3
    assert pages[3].count("KT_nozzle") == 2 and pages[3].count("eta_BP") == 2
    assert any(line.startswith("Bollard only · J = 0.000") for line in pages[3])
    assert any("Full annulus · Recorded J = 0.000, 0.400" in line for line in pages[max(pages)])


@pytest.mark.parametrize(("include_duct", "dataset_count"), [(False, 28), (True, 26)])
def test_structured_studies_keep_distinct_grids_and_coverage(
    mixed_history, monkeypatch, tmp_path, include_duct, dataset_count,
):
    from reportlab.platypus import Paragraph, Table

    base = benchmark_evidence.add_comparisons
    structured = _study()
    structured["rows"] = [row for row in structured["rows"] if row["j"] == 1.1]
    studies = {"DTMB_P4119": structured}
    if include_duct:
        studies["MARIN_KA470_19A"] = copy.deepcopy(mixed_history[1])
    for study in studies.values():
        for level in study["levels"]:
            level.update(source=level["source"].replace("verification/", "verification/structured/"))

    def with_structured(assessment, raw, directory):
        result = base(assessment, raw, directory)
        for entry in result["benchmarks"]:
            if entry["code"] not in studies:
                continue
            history = entry["comparisons"]
            study = studies[entry["code"]]
            if include_duct:
                del history[8 if study is structured else 9:]
            for level in study["levels"]:
                j = study["rows"][0]["j"]
                history.append(dict(history[1], label=f"Rerun {len(history)}", source=level["source"],
                                    monitor_summary={f"{j:.3f}": {}}))
            entry["structured_refinement"] = study
        return result

    monkeypatch.setattr(benchmark_evidence, "add_comparisons", with_structured)
    summary = {"benchmarks": {}}
    path = validation.build_validation_html_report(summary, tmp_path / "studies.html")
    report = path.read_text(encoding="utf-8")
    header, *sections = report.split('<article class="grid-study">')
    assert header.split("<tbody>")[1].split("</tbody>")[0].count("<tr>") == dataset_count
    expected = [9, 3, 5, 5] if include_duct else [9, 3, 5]
    for i, (section, count) in enumerate(zip(sections, expected, strict=True)):
        text = section.split("</article>")[0].replace("&nbsp;", "&#160;")
        fragment = ET.fromstring("<section>" + text + "</section>")
        grids, physical, numerical = fragment.findall(".//tbody")
        assert len(physical) == len(numerical) == count
        assert all(("/structured/" in row[-1].text) == (i in (1, 3)) for row in grids)
        if i == 1:
            assert fragment.findtext("h2") == "Grid convergence · Structured blade"
            assert [row[0].text for row in physical] == ["1.100"] * 3
            assert [row[1].text for row in numerical] == ["KT", "10KQ", "eta_0"]
        if i == 3:
            assert fragment.findtext("h2") == "Grid convergence · Structured duct"
            assert [row[2].text for row in grids] == ["4"] * 3
            assert [row[0].text for row in physical] == ["0.000"] * 5
            assert [row[1].text for row in numerical] == ["KT_rotor", "KT_nozzle", "KT_total", "10KQ", "eta_BP"]
    for level in structured["levels"]:
        assert report.count(f"Structured blade · {level['label']} grid · Sector multiplier ×3 · Recorded J = 1.100") == 1
        assert report.count(f"Structured duct · {level['label']} grid · Sector multiplier ×4 · Recorded J = 0.000") == int(include_duct)

    pages = {}
    overviews = []
    draw = Paragraph.draw
    draw_table = Table.draw

    def capture(self):
        pages.setdefault(self.canv.getPageNumber(), []).append(self.getPlainText())
        return draw(self)

    def capture_table(self):
        if self._cellvalues[0][0] == "Case":
            overviews.append((self.canv.getPageNumber(), len(self._cellvalues) - 1))
        return draw_table(self)

    monkeypatch.setattr(Paragraph, "draw", capture)
    monkeypatch.setattr(Table, "draw", capture_table)
    validation.build_validation_pdf_report(summary, tmp_path / "studies.pdf")
    assert overviews == [(1, dataset_count)]
    assert "Scope" in pages[1]
    assert "Grid convergence" in pages[2] and "Grid convergence" in pages[4]
    assert "Grid convergence · Structured blade" in pages[3]
    assert pages[3].count("1.100") == 6 and "0.833" not in pages[3]
    assert "Interpretation and limits" in pages[3]
    assert sum("Structured blade · Fine grid" in line for page in pages.values() for line in page) == 1
    if include_duct:
        assert "Grid convergence · Structured duct" in pages[5]
        assert pages[5].count("0.000") == 10 and pages[5].count("4") == 3
        assert "Interpretation and limits" in pages[5]
        assert sum("Structured duct · Fine grid" in line for page in pages.values() for line in page) == 1


@pytest.fixture
def extended_snapshot(mixed_history):
    """31 datasets. Preserve initial and continued solutions on the same three grids."""
    assessment = validation._assess({})
    benchmark_evidence.add_comparisons(assessment, {}, None)  # Synthetic mixed_history fixture.
    _, prop, duct = assessment["benchmarks"]
    del prop["comparisons"][6:]
    for label in ("Fine grid · 0.43", "Rerun 11"):
        duct["comparisons"].append(dict(duct["comparisons"][1], label=label, source=label + ".json"))

    def add_series(entry, key, iterations, j):
        study = copy.deepcopy(entry["refinement"])
        study["rows"] = [row for row in study["rows"] if row["j"] == j]
        if iterations == 720:
            for row in study["rows"]:
                row.update(iteration_screen=False, gci_pct=None)
        history = entry["comparisons"]
        for level in study["levels"]:
            source = f"benchmarks/verification/{entry['code']}/run-{len(history):02}.json"
            level.update(source=source)
            run = dict(history[1], source=source, label=f"Rerun {len(history)}",
                       checkpoint={"solver_iteration": iterations, "sector_multiplier": level["copies"]},
                       monitor_summary={f"{j:.3f}": {}}, scoped_condition=f"J = {j:.3f}")
            history.append(run)
        entry[key] = study

    add_series(prop, "structured_refinement", 720, 1.1)
    add_series(prop, "extended_refinement", 1800, 1.1)
    add_series(duct, "structured_refinement", 1920, 0.0)
    for entry in (prop, duct):
        for _, _, study in validation._grid_studies(entry):
            study["notes"] = [
                f"Note {n}. The comparison covers only the recorded operating points and grid family. "
                "Inspect the load monitors, iteration screen and boundary conditions before interpreting the results."
                for n in range(1, 7)
            ]
    return {"assessment": assessment}


def test_extended_blade_keeps_both_iterations_and_all_five_studies(extended_snapshot, monkeypatch, tmp_path):
    from reportlab.platypus import Paragraph, Table

    # Reporting a portable snapshot must not recompute history from its destination.
    monkeypatch.setattr(benchmark_evidence, "add_comparisons", lambda *_: pytest.fail("Unexpected evidence reload"))
    before = copy.deepcopy(extended_snapshot)
    path = validation.build_validation_html_report(extended_snapshot, tmp_path / "snapshot.html")
    report = path.read_text(encoding="utf-8")
    introduction, *sections = report.split('<article class="grid-study">')
    assert introduction.split("<tbody>")[1].split("</tbody>")[0].count("<tr>") == 31
    assert len(sections) == 5
    for section, count in zip(sections, [9, 3, 3, 5, 5], strict=True):
        fragment = section.split("</article>")[0].replace("&nbsp;", "&#160;")
        grids, physical, numerical = ET.fromstring("<section>" + fragment + "</section>").findall(".//tbody")
        assert len(grids) == 3 and len(physical) == len(numerical) == count
        assert "Note 6." in fragment
    assert "Grid convergence · Structured blade" in sections[1] and "720 iterations per grid." in sections[1]
    assert "Grid convergence · Extended blade" in sections[2] and "1,800 iterations per grid." in sections[2]
    assert "0 of 3 met the iteration screen" in sections[1] and "3 of 3 met the iteration screen" in sections[2]
    assert "run-09.json" in sections[2] and "run-09.json" not in sections[1]
    for name in ("Structured blade", "Extended blade"):
        for level in ("Coarse", "Medium", "Fine"):
            assert report.count(f"{name} · {level} grid · Sector multiplier ×3 · Recorded J = 1.100") == 1

    pages = {}
    overviews = []
    draw, draw_table = Paragraph.draw, Table.draw

    def capture(self):
        pages.setdefault(self.canv.getPageNumber(), []).append(self.getPlainText())
        return draw(self)

    def capture_table(self):
        if self._cellvalues[0][0] == "Case":
            overviews.append((self.canv.getPageNumber(), len(self._cellvalues) - 1))
        return draw_table(self)

    monkeypatch.setattr(Paragraph, "draw", capture)
    monkeypatch.setattr(Table, "draw", capture_table)
    validation.build_validation_pdf_report(extended_snapshot, tmp_path / "snapshot.pdf")
    assert overviews == [(1, 31)] and any("headline applies" in line for line in pages[1])
    assert "Grid convergence · Structured blade" in pages[3]
    assert "Grid convergence · Extended blade" in pages[4]
    assert pages[3].count("1.100") == pages[4].count("1.100") == 6
    assert any("1,800 iterations per grid." in line for line in pages[4])
    assert "Grid convergence · Structured duct" in pages[6]
    for page in range(2, 7):
        assert "Interpretation and limits" in pages[page]
        assert any("Note 6." in line for line in pages[page])
    assert extended_snapshot == before


def test_no_common_iteration_label_when_one_checkpoint_differs(extended_snapshot, tmp_path):
    prop = extended_snapshot["assessment"]["benchmarks"][1]
    prop["comparisons"][-1]["checkpoint"]["solver_iteration"] = 1760
    report = validation.build_validation_html_report(extended_snapshot, tmp_path / "unequal.html")
    page = report.read_text(encoding="utf-8").split("Grid convergence · Extended blade")[1].split("</article>")[0]
    assert "iterations per grid" not in page
