"""Release checks must use actual loads and independent evidence."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from hullres import qualification as q

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def current():
    from hullres.validation_suite import validation_results

    return validation_results(ROOT)


def rows(current):
    return {r["id"]: r["status"] for r in q.simulation_checks(current)}


def test_metric_errors_do_not_imply_convergence(current):
    result = rows(current)
    assert result["DTMB_P4119"] == "FAIL"
    assert result["MARIN_KA470_19A"] == "PASS"
    assert result["MARIN_KA470_19A-gci"] == "REVIEW"
    assert result["DTMB_P4119-gci"] == "REVIEW"
    assert result["controls"] == result["wigley"] == "PASS"


def test_stale_pass_label_and_error_are_ignored(current):
    data = deepcopy(current)
    point = next(x for x in data["benchmarks"] if x["code"] == "WIGLEY_FN0267")["points"][0]
    point.update(verdict="PASS", error_pct=0, cfd=1.4 * point["reference"])
    assert rows(data)["wigley"] == "FAIL"


@pytest.mark.parametrize("damage", ["grid", "metric", "load", "repeat", "field"])
def test_grid_evidence_must_match(current, damage):
    data = deepcopy(current)
    case = next(x for x in data["benchmarks"] if x["code"] == "MARIN_KA470_19A")
    study = case["structured_refinement"]
    level = study["levels"][0]
    if damage == "grid":
        level["cells"] += 1
    if damage == "metric":
        study["rows"].pop()
    if damage == "load":
        study["rows"][0]["values"][0] *= 0.7
    if damage == "repeat":
        study["levels"][2] = level
    if damage == "field":
        next(r for r in case["comparisons"] if r["source"] == level["source"]).pop("checkpoint")
    assert rows(data)[case["code"]] == "MISSING"


def test_clean_receipt_is_build_specific(tmp_path):
    path = tmp_path / "docs/clean-machine.json"
    path.parent.mkdir()
    receipt = dict(
        exe_sha256="f" * 64,
        version=q.__version__,
        operator="Test",
        fresh_machine=True,
        empty_cache=True,
        offline=True,
        demo_open=True,
        csv_export=True,
        restart=True,
    )
    path.write_text(json.dumps(receipt))
    assert q._trial(tmp_path, receipt["exe_sha256"])
    with pytest.raises(ValueError):
        q._trial(tmp_path, "a" * 64)
    receipt["offline"] = False
    path.write_text(json.dumps(receipt))
    assert not q._trial(tmp_path, receipt["exe_sha256"])


def test_schema_alone_cannot_pass(tmp_path, monkeypatch, current):
    from types import SimpleNamespace as NS

    from hullres import ansys_compat, validation_suite

    monkeypatch.setattr(validation_suite, "validation_results", lambda root: current)
    monkeypatch.setattr(
        ansys_compat, "discover_ansys_installations", lambda: [NS(spec=NS(code=261), fluent_ok=True)]
    )
    monkeypatch.setattr(ansys_compat, "pyfluent_supported_codes", lambda: [261, 271])
    (tmp_path / "docs").mkdir()
    for code in (261, 271):
        (tmp_path / f"docs/device-{code}.json").write_bytes((ROOT / "docs/device-261.json").read_bytes())
    review = q.assess(tmp_path)
    assert review["status"] == "HOLD"
    status = {v["id"]: v["status"] for v in review["checks"]}
    assert status["fluent-261"] == "PASS"
    assert status["fluent-271"] == status["clean"] == status["publisher"] == "MISSING"
    assert q.file_digest(ROOT / "docs/device-261.json") in review["report"]
