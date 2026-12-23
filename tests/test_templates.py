"""Tow-tank templates (hullres/templates.py): an expert's set-up saved without anything hull-specific, read back,
applied over the program's defaults, and the inputs shown only when they apply."""
from pathlib import Path

import pytest
import yaml

from hullres import tank
from hullres import templates as tpl

ROOT = Path(__file__).resolve().parents[1]


def _cfg():
    return yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))


def test_the_built_in_template_gives_a_complete_project_with_ittc_water():
    t = tpl.default_template()
    cfg = tpl.apply(t, _cfg())
    assert cfg["fluids"]["water"]["type"] == "fresh" and cfg["fluids"]["water"]["temperature_c"] == 15.0
    assert tank.water(cfg)["density"] == pytest.approx(999.1026)
    assert cfg["domain"]["symmetry"] == "auto" and cfg["hull"]["scale_ratio"] == 1.0
    assert cfg["template"]["name"] == t["name"] and cfg["template"]["inputs"] == tpl.INPUT_KEYS
    assert cfg["mesh"] == _cfg()["mesh"]                           # the program's rules stay as they are


def test_a_saved_template_carries_the_way_of_working_and_nothing_of_the_hull(tmp_path):
    cfg = _cfg()
    cfg["mesh"]["size_factor"] = 0.8
    cfg["solver"]["iterations"] = 2500
    cfg["domain"]["bois"] = [{"name": "mine", "shape": "box"}]
    cfg["propeller"].update(x=1.2, diameter=0.1)
    cfg["stability"]["kg"] = 0.12
    cfg["fluids"]["water"].update(type="sea", temperature_c=18.0)
    t = tpl.make(cfg, "Our model basin", "fresh from the basin", author="WDB")
    path = tpl.save(t, tmp_path / "our basin")
    assert path.name.endswith(tpl.SUFFIX)
    back = tpl.load(path)
    s = back["settings"]
    assert s["mesh"]["size_factor"] == 0.8 and s["solver"]["iterations"] == 2500
    assert "bois" not in s["domain"] and "x" not in s["propeller"] and "diameter" not in s["propeller"]
    assert "kg" not in s["stability"] and "hull" not in s and "waterline" not in s and "speed" not in s
    assert s["fluids"]["water"] == {"type": "sea", "temperature_c": 18.0}    # the table gives density and viscosity
    new = tpl.apply(back, _cfg())
    assert new["mesh"]["size_factor"] == 0.8 and tank.water(new)["density"] == pytest.approx(tank.properties("sea", 18.0)["density"])
    assert new["hull"]["file"] == _cfg()["hull"]["file"]               # the hull is the user's choice, not the template's


def test_files_that_are_not_templates_say_why(tmp_path):
    (tmp_path / "a.template.yaml").write_text("project_name: x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a template"):
        tpl.load(tmp_path / "a.template.yaml")
    (tmp_path / "b.template.yaml").write_text("template: 1\nname: b\ninputs: [3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs"):
        tpl.load(tmp_path / "b.template.yaml")
    tpl.save(tpl.make(_cfg(), "good"), tmp_path / "good")
    listed = tpl.available(tmp_path)
    assert listed[0].get("builtin") and [x["name"] for x in listed[1:]] == ["a.template.yaml", "b.template.yaml", "good"]
    assert "error" in listed[1] and "error" not in listed[3]


def test_inputs_are_shown_only_where_they_apply():
    cfg = tpl.apply(tpl.default_template(), _cfg())
    temp, rho = tpl.input_spec("fluids.water.temperature_c"), tpl.input_spec("fluids.water.density")
    assert tpl.visible(temp, cfg) and not tpl.visible(rho, cfg)
    cfg["fluids"]["water"]["type"] = "own"
    assert not tpl.visible(temp, cfg) and tpl.visible(rho, cfg)
    assert tpl.current_value(cfg, "waterline.mode") == "draft"
    cfg["waterline"].update(draft_ap=0.2, draft_fp=0.18)
    assert tpl.current_value(cfg, "waterline.mode") == "ap_fp"
    assert tpl.visible(tpl.input_spec("waterline.draft_ap"), cfg) and not tpl.visible(tpl.input_spec("waterline.draft"), cfg)


def test_dotted_keys_and_the_merge():
    d = {"a": {"b": 1}}
    tpl.set_key(d, "a.c.d", 2)
    assert tpl.get_key(d, "a.c.d") == 2 and tpl.get_key(d, "a.x", "none") == "none"
    m = tpl.deep_merge({"a": {"b": 1, "c": {"d": 1}}, "e": [1]}, {"a": {"c": {"d": 2}}, "e": [2]})
    assert m == {"a": {"b": 1, "c": {"d": 2}}, "e": [2]}
