"""The GUI follows any hull: a different hull starts from its own condition (Froude-scaled speed, its own
waterline, no foreign propeller position), the Geometry page shows what was found on
it, the Results page opens with the bottom line, the Stop dialog says what the checks say, the help
sidebar finds and follows topics, and the steady-drag check adapts to the drag's own oscillation."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

qtw = pytest.importorskip("qtpy.QtWidgets")
pytest.importorskip("trimesh")

ROOT = Path(__file__).resolve().parents[1]
_APP = []


def _app():
    if not _APP:
        _APP.append(qtw.QApplication.instance() or qtw.QApplication([]))
    return _APP[0]


def _project():
    _app()
    import yaml

    from hullres_gui.state import Project

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    prj = Project(cfg, ROOT, ROOT / "config.yaml")
    msgs = []
    prj.message.connect(msgs.append)
    return prj, msgs


def test_a_different_hull_starts_from_its_own_condition():
    prj, msgs = _project()
    prj.load_hull(str(ROOT / "examples" / "wigley" / "wigley_half.stl"))
    fn0, L0 = prj.froude, prj.L
    d0 = prj.propeller_disk()
    # 0.18.0: the GUI places the disk as the hydro stage does on any stern (before, a pointed stern got the ratios here
    # while the run got the class-clearance placement): behind the pointed stern, at most half a diameter
    from hullres import features as feat

    f0 = prj.features()
    ref = feat.default_propeller(f0["_mesh"], f0, prj.propeller_cfg())
    assert (d0.x, d0.z, d0.diameter) == pytest.approx((ref["x"], ref["z"], ref["diameter"]), rel=1e-9)
    assert 0.5 * L0 - 1e-6 <= d0.x <= 0.5 * L0 + 0.5 * d0.diameter + 1e-6
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    assert prj.froude == pytest.approx(fn0, rel=1e-6)                 # Froude-scaled speed
    assert prj.speed_ms == pytest.approx(1.452 * math.sqrt(prj.L / L0), rel=1e-3)
    assert 0.4 < prj.draft / (prj.top_z - prj.keel_z) < 0.6           # its own waterline, not the Wigley's draught
    f = prj.features()
    assert f["stern"] == "transom" and f["transom"]["immersed"]
    d = prj.propeller_disk()
    assert d.x < f["transom"]["x"] - 0.4 * d.diameter                 # ahead of the transom
    assert not prj.features()["_mesh"].contains([[d.x, 0.0, d.z]])[0]  # in the water, not inside the hull
    assert any("new hull" in m for m in msgs)


def test_geometry_page_shows_what_was_found():
    prj, _msgs = _project()
    from hullres_gui.panels_setup import GeometryPanel

    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    gp = GeometryPanel(prj)
    gp.refresh("hull")
    rows = {gp.found.item(r, 0).text(): gp.found.item(r, 1).text() for r in range(gp.found.rowCount())}
    assert rows["Stern"] == "transom stern" and "immersed" in rows["Transom"] and "Fn_T" in rows["Transom"]
    assert rows["Bulbous bow"] == "no" and "mm" in rows["Beam B / draught T (midship, deepest)"]
    assert "placed from the stern (auto)" in rows["Propeller disk"]


def test_results_bottom_line():
    _app()
    from hullres_gui.panels_run import bottom_line

    r = {"full_ship": {"C_T": 0.004746, "C_F": 0.003561, "R_total": 6.75, "P_E": 9.8, "fn": 0.267}, "speed": {"Fn": 0.267},
         "holtrop_mennen": {"C_T": 0.004678}, "hydrostatics": {"LWL": 3.014},
         "convergence": {"numerical": {"converged": True, "iteration": 2252, "target": 1e-3},
                         "engineering": {"converged": False, "quantity": "cd_drag", "window": 200, "tolerance_pct": 0.5, "band_pct": 0.16,
                                         "drift_pct": 0.11, "trend_pct": 0.19, "mean": 0.00475}, "stop_on": "none"},
         "yplus": {"stats": {"area_weighted_mean": 48.0, "fraction_in_band": 0.99}, "verdict": "good"},
         "attitude_estimate": {"sinkage_m": 0.00562, "trim_deg": 0.0057}, "nominal_wake": {"w_nominal": 0.268}}
    s = bottom_line(r)
    assert "C_T = 0.004746" in s and "6.75 N" in s and "Holtrop-Mennen gives 0.004678 (CFD +1.5 %)" in s
    assert "below 0.001 since iteration 2252" in s and "drifting very slightly (0.19 %" in s
    assert "5.62 mm" in s and "w_n = 0.268" in s
    big = dict(r, full_ship=dict(r["full_ship"], R_total=1.5e6, P_E=9.0e6), hydrostatics={"LWL": 200.0},
               attitude_estimate={"sinkage_m": 0.45, "trim_deg": 0.1})
    s2 = bottom_line(big)
    assert "1.5 MN" in s2 and "9 MW" in s2 and "450 mm" in s2                       # units follow the size


def test_stop_dialog_says_what_the_checks_say():
    _app()
    from qtpy import QtWidgets

    from hullres_gui.dialogs import StopDialog

    snap = {"stage": "solve", "summary": "solve · iteration 2480/3000",
            "convergence": {"narrative": ["All residuals have been below 0.001 since iteration 2252.", "The drag coefficient is still drifting very slightly."]}}
    dlg = StopDialog(None, "stop", snap)
    texts = [w.text() for w in dlg.findChildren(QtWidgets.QLabel)]
    assert any("since iteration 2252" in t and "drifting very slightly" in t for t in texts)
    assert any(t == "WHAT THE CHECKS SAY NOW" for t in texts)


def test_help_panel_finds_and_follows_topics():
    _app()
    from hullres_gui import help_content
    from hullres_gui.help import HelpPanel

    hp = HelpPanel()
    ids = {t["id"] for t in help_content.TOPICS}
    assert len(ids) == len(help_content.TOPICS)                       # unique ids
    for t in help_content.TOPICS:
        assert t["group"] in help_content.GROUPS and t.get("what")
        for r in t.get("related") or []:
            assert r in ids, (t["id"], r)                              # every link resolves
    first = hp.matches("waterline")
    assert first and hp.topics[first[0]]
    hp.show_page("Waterline")
    assert hp.topics[hp.current]["group"] == "Waterline"
    assert "<h2" in hp.html_for(hp.current)


def test_steady_drag_check_follows_the_oscillation():
    """A drag that oscillates with a 250-iteration period around a fixed mean: with a 200-iteration window
    the check would pass and fail in turn; it looks at two periods instead and holds."""
    from hullres.convergence import ConvergenceMonitor, ConvergenceSettings

    m = ConvergenceMonitor(ConvergenceSettings(window=200, tolerance_pct=0.5, min_iterations=200))
    states = []
    for it in range(1, 3001):
        cd = 0.00475 * (1.0 + 0.0021 * math.sin(2 * math.pi * it / 250.0))
        st = m.feed({"iteration": it, "residuals": {"continuity": 5e-4}, "monitors": {"cd_drag": cd}})
        if it > 2000:
            states.append(st["engineering"]["converged"])
    eng = m.state["engineering"]
    assert eng["period"] == pytest.approx(250, rel=0.05) and eng["window_used"] >= 490
    assert all(states)                                                  # held throughout the last 1000 iterations
    assert eng["u_i_pct"] == pytest.approx(0.21, abs=0.02)
    said = " ".join(m.state["narrative"])
    assert "oscillates with a period of about 250 iterations" in said and "Iterative uncertainty" in said
