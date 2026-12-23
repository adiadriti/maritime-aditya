"""The Quick start page, the run queue, the alert at the end of a run, the mesh picture and the report cover
(all without Ansys; the pages are built without a main window, as in test_gui_feedback)."""
import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from hullres import meshview as mv
from hullres import runqueue as rq
from hullres.report_cover import cover_details, logo_path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------- run queue
def _cfg(tmp_path):
    return {"project_name": "ferry", "work_dir": str(tmp_path / "runs" / "ferry"), "sweep": {"enabled": False}, "solver": {"iterations": 100}}


def test_queue_entries_are_copies_with_their_own_folder(tmp_path):
    q = rq.RunQueue(tmp_path / "q" / "queue.json")
    assert q.describe() == "the queue is empty" and q.next_pending() is None
    cfg = _cfg(tmp_path)
    a = q.add(cfg, "single", "design draught 12 kn")
    cfg["solver"]["iterations"] = 999                                 # a later change of the project does not reach the entry
    b = q.add(cfg, "sweep")
    assert a["cfg"]["solver"]["iterations"] == 100 and b["cfg"]["solver"]["iterations"] == 999
    assert Path(a["work_dir"]) == tmp_path / "runs" / "ferry_queue" / "01_design_draught_12_kn" and a["cfg"]["work_dir"] == a["work_dir"]
    assert Path(b["work_dir"]).name == "02_ferry_2" and b["cfg"]["sweep"]["enabled"] is True and "sweep" in b["stages"] and "solve" not in b["stages"]
    assert a["stages"] == ["hydro", "check", "geometry", "mesh", "solve", "post", "report"]
    with pytest.raises(ValueError):
        q.add(cfg, "nonsense")
    # order, running, ending
    assert q.next_pending()["id"] == a["id"] and q.move(b["id"], -1) and q.next_pending()["id"] == b["id"] and q.move(b["id"], +1)
    q.start(a["id"])
    assert q.running()["id"] == a["id"] and not q.remove(a["id"]) and q.next_pending()["id"] == b["id"]
    q.finish(a["id"], rq.DONE, "C_T 0.0049")
    q.start(b["id"])
    q.finish(b["id"], rq.FAILED, error="Traceback ...\nRuntimeError: licence not available")
    assert q.counts() == {rq.PENDING: 0, rq.RUNNING: 0, rq.DONE: 1, rq.STOPPED: 0, rq.FAILED: 1}
    assert q.describe() == "1 of 2 finished, 1 failed" and rq.job_duration(q.get(a["id"])) >= 0.0
    assert q.requeue(b["id"]) and q.get(b["id"])["state"] == rq.PENDING and not q.requeue(b["id"])
    # the list survives a restart; an entry that was running when the program closed is shown as stopped
    q.start(b["id"])
    q2 = rq.RunQueue(tmp_path / "q" / "queue.json")
    assert [j["label"] for j in q2.jobs] == ["design draught 12 kn", "ferry 2"]
    assert q2.get(b["id"])["state"] == rq.STOPPED and "interrupted" in q2.get(b["id"])["summary"] and q2.running() is None
    c = q2.add(cfg, "refine", "study")
    assert c["id"] == 3 and q2.clear(finished_only=True) == 2 and [j["id"] for j in q2.jobs] == [3]
    assert q2.remove(3) and not q2.jobs and json.loads((tmp_path / "q" / "queue.json").read_text(encoding="utf-8"))["jobs"] == []
    # a damaged file is an empty queue, never an error at start-up
    (tmp_path / "q" / "queue.json").write_text("{not json", encoding="utf-8")
    assert rq.RunQueue(tmp_path / "q" / "queue.json").jobs == []


def test_queue_result_line_is_read_from_the_folder(tmp_path):
    w = tmp_path / "job"
    assert rq.summary_from_folder(w) == ""
    (w / "post").mkdir(parents=True)
    (w / "post" / "resistance_results.json").write_text(json.dumps({"full_ship": {"C_T": 0.004881, "R_total": 13.02}, "iterations": 3000,
                                                                    "convergence": {"engineering": {"converged": True}}}), encoding="utf-8")
    assert rq.summary_from_folder(w) == "C_T 0.004881 · R_T 13.02 N · 3000 iterations · engineering check reached"
    (w / "sweep").mkdir()
    (w / "sweep" / "sweep_results.json").write_text(json.dumps({"rows": [{"V_ms": 1.0, "R_T_N": 3.1}, {"V_ms": 1.6, "R_T_N": 9.4}]}), encoding="utf-8")
    assert rq.summary_from_folder(w, "sweep") == "2 speeds, 1 to 1.6 m/s · R_T 3.1 to 9.4 N"
    (w / "refine").mkdir()
    (w / "refine" / "refinement_results.json").write_text(json.dumps({"levels": [1, 2, 3], "gci": {"C_T": {"f_ext": 0.00476, "gci_fine": 0.012}}}), encoding="utf-8")
    assert rq.summary_from_folder(w, "refine") == "3 levels · C_T 0.00476 extrapolated, GCI 1.20 %"


# ---------------------------------------------------------------------------------------------------- mesh picture
def test_mesh_surfaces_are_read_from_the_fluent_mesh_file(tmp_path):
    pytest.importorskip("h5py")
    from mesh_fixture import write_mesh_folder

    info = write_mesh_folder(tmp_path, unit="cm")
    mf = mv.mesh_file_of(tmp_path)
    assert mf["file"] == info["file"] and mf["unit"] == "cm" and mf["cells"] == 1234
    zones = {z["name"]: z for z in mv.list_zones(mf["file"])}
    assert list(zones) == ["ship", "ship.1", "midplane", "interface", "inflow"]            # the interior faces of the cells are left out
    assert zones["ship.1"]["group"] == "hull" and zones["midplane"]["group"] == "centre" and zones["interface"]["group"] == "water"
    assert zones["inflow"]["group"] == "outer" and zones["midplane"]["faces"] == info["centre_faces"]
    d = mv.read_surfaces(mf["file"], ("hull", "centre", "water"), mf["unit"])
    g = d["groups"]
    assert list(g) == ["hull", "centre", "water"] and d["cell_count"] == 1234 and d["node_count"] == 45
    # the two pieces of the hull zone are one surface, in metres, with nodes from both node zones
    assert g["hull"]["zones"] == ["ship", "ship.1"] and g["hull"]["n_faces"] == 8 and len(g["hull"]["points"]) == 15
    assert np.allclose(g["hull"]["points"].min(0), [-1.0, 0.1, -0.2], atol=1e-6) and np.allclose(g["hull"]["points"].max(0), [1.0, 0.1, 0.0], atol=1e-6)
    assert g["hull"]["mean_size"] == pytest.approx(np.sqrt(0.5 * 0.1), rel=1e-5)             # 0.5 m x 0.1 m faces
    # polygons as (count, nodes...): quads on the hull, quads and triangles on the centre plane
    f = g["hull"]["faces"]
    assert len(f) == 8 * 5 and set(f[::5]) == {4} and f.max() == 14
    c = g["centre"]["faces"]
    counts, i = [], 0
    while i < len(c):
        counts.append(int(c[i]))
        i += int(c[i]) + 1
    assert sorted(counts) == [3] * 8 + [4] * 4 and g["centre"]["n_faces"] == 12
    assert np.allclose(g["centre"]["points"][:, 1], 0.0) and np.allclose(g["water"]["points"][:, 2], 0.0)
    assert d["bounds"][0] == pytest.approx(-1.0) and d["bounds"][3] == pytest.approx(1.2)
    text = mv.describe(d)
    assert text.startswith("1,234 cells · hull surface 8 faces (typical size 224 mm)") and "centre plane 12 faces" in text
    # only what is asked for is read; a group the mesh does not have is simply absent
    assert list(mv.read_surfaces(mf["file"], ("outer",), "cm")["groups"]) == ["outer"]
    assert mv.read_surfaces(mf["file"], (), "cm")["groups"] == {}
    pv = pytest.importorskip("pyvista")
    poly = pv.PolyData(g["hull"]["points"], g["hull"]["faces"])
    assert poly.n_cells == 8 and poly.area == pytest.approx(2.0 * 0.2, rel=1e-5)


def test_mesh_file_problems_are_said_plainly(tmp_path):
    pytest.importorskip("h5py")
    assert mv.mesh_file_of(tmp_path) is None                          # no mesh stage yet
    with pytest.raises(mv.MeshFileError, match="not there"):
        mv.list_zones(tmp_path / "missing.msh.h5")
    bad = tmp_path / "bad.msh.h5"
    bad.write_bytes(b"this is not an HDF5 file")
    with pytest.raises(mv.MeshFileError, match="not a Fluent HDF5 mesh"):
        mv.read_surfaces(bad)
    assert mv.base_name("midplane_finer.1") == "midplane_finer" and mv.group_of("midplane_finer.1") == "centre"
    assert mv.group_of("ship_transom") == "hull" and mv.group_of("boi_wake") is None


# ---------------------------------------------------------------------------------------------------- report cover
def _png(path: Path) -> Path:
    from PIL import Image

    Image.new("RGB", (120, 40), (10, 40, 120)).save(path)
    return path


def test_cover_details_and_the_logo(tmp_path):
    d = cover_details({"project_name": "ferry"})
    assert d["title"] == "Still-water resistance — ferry" and d["author"] == "Adriti Techno Engineering" and d["logo"] is None
    assert d["date"] == time.strftime("%d %B %Y") and d["subline"] == d["date"]
    assert d["rows"] == [["Date", d["date"]], ["Prepared by", "Adriti Techno Engineering"]]       # empty entries have no line
    logo = _png(tmp_path / "client.png")
    cfg = {"project_name": "ferry", "report": {"title": "Resistance of hull 412", "client": "WDB", "project_number": "P-2026-041", "revision": "B",
                                               "author": "A. Engineer", "checked_by": "C. Checker", "approved_by": " ", "date": "10 November 2026",
                                               "client_logo": "client.png"}}
    d = cover_details(cfg, tmp_path)
    assert d["subline"] == "WDB · P-2026-041 · Revision B · 10 November 2026" and d["logo"] == logo
    assert d["rows"] == [["Client", "WDB"], ["Project number", "P-2026-041"], ["Revision", "B"], ["Date", "10 November 2026"],
                         ["Prepared by", "A. Engineer"], ["Checked by", "C. Checker"]]
    assert logo_path(cfg) is None                                     # relative, and no folder to look in
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert logo_path({"report": {"client_logo": str(tmp_path / "notes.txt")}}) is None      # not a picture
    assert logo_path({"report": {"client_logo": str(tmp_path / "gone.png")}}) is None
    # the path is made absolute when a project file is read, like the hull file
    import run_hull_resistance as pipe

    assert Path(pipe.resolve_config_paths({"report": {"client_logo": "client.png"}}, tmp_path)["report"]["client_logo"]) == logo


def test_both_reports_carry_the_cover_details(tmp_path):
    pytest.importorskip("reportlab")
    from test_report_html import _run_folder

    from hullres.report_html import build_html_report
    from hullres.report_pdf import build_report

    work = _run_folder(tmp_path)
    logo = _png(tmp_path / "client.png")
    cfg = {"project_name": "t", "solver": {"iterations": 300, "processor_count": 4, "advanced": {}}, "mesh": {"processor_count": 4}, "post": {},
           "report": {"client": "WDB", "project_number": "P-2026-041", "revision": "B", "author": "A. Engineer", "checked_by": "C. Checker",
                      "date": "10 November 2026", "client_logo": str(logo)}}
    html = build_html_report(cfg, work, plotlyjs="cdn").read_text(encoding="utf-8")
    cover = html.split('<section class="cover"')[1].split("</section>")[0]
    assert "WDB · P-2026-041 · Revision B · 10 November 2026" in cover and 'class="client-logo"' in cover and "data:image/png;base64," in cover
    for text in ("Project number", "P-2026-041", "Revision", "Checked by", "C. Checker", "A. Engineer"):
        assert text in cover, text
    assert "Approved by" not in cover
    pdf = build_report(cfg, work)
    assert pdf.exists() and pdf.stat().st_size > 20000
    # the cover the PDF is built from: the line under the title, the logo as a picture, the document rows in the table
    from reportlab.platypus import Image, Table

    from hullres.report_pdf import ReportBuilder

    cover = ReportBuilder(cfg, work, tmp_path / "x.pdf").cover()
    assert sum(isinstance(f, Image) for f in cover) == 1
    cells = [str(getattr(c, "text", c)) for t in cover if isinstance(t, Table) for row in t._cellvalues for c in row]
    assert "WDB · P-2026-041 · Revision B · 10 November 2026" in cells
    for text in ("Project number", "P-2026-041", "Revision", "B", "Prepared by", "A. Engineer", "Checked by", "C. Checker"):
        assert text in cells, text
    assert "Approved by" not in cells and cells.index("Client") < cells.index("Hull") < cells.index("Prepared by")
    # a logo that has gone missing never stops the report
    cfg["report"]["client_logo"] = str(tmp_path / "gone.png")
    assert 'class="client-logo"' not in build_html_report(cfg, work, plotlyjs="cdn").read_text(encoding="utf-8") and build_report(cfg, work).exists()
    assert not any(isinstance(f, Image) for f in ReportBuilder(cfg, work, tmp_path / "x.pdf").cover())


# ---------------------------------------------------------------------------------------------------- pages
qtw = pytest.importorskip("qtpy.QtWidgets")


def _project(tmp_path):
    from test_gui_feedback import _project as base

    prj, msgs = base(tmp_path)
    return prj, msgs


def test_tow_tank_page_drives_the_same_values_as_the_detailed_pages(tmp_path):
    prj, _msgs = _project(tmp_path)
    from hullres_gui.panels_quick import CURVE, SINGLE, TowTankPanel
    from hullres_gui.widgets import Card

    page = TowTankPanel(prj)
    assert [c.help_key for c in page.findChildren(Card)] == ["1 · HULL", "2 · CONDITIONS", "WHAT THE INPUTS GIVE", "3 · RUN", "4 · RESULTS"]
    assert page.problems() == ["load a hull (step 1)"] and not page.run_btn.isEnabled() and "Not yet" in page.ready_lab.text()
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    assert page.problems() == [] and page.run_btn.isEnabled() and page.ready_lab.text().startswith("Yes.")
    assert "transom_half.stl" in page.hull_lab.text() and "length 4 m" in page.hull_lab.text()

    def vis(k):
        return not page.items[k].isHidden()

    def rows():
        t = page.values
        return {t.item(i, 0).text(): t.item(i, 1).text() for i in range(t.rowCount())}
    # only what applies is shown: own water values, draught and trim, one speed
    assert vis("fluids.water.density") and not vis("fluids.water.temperature_c") and vis("waterline.draft") and not vis("waterline.draft_ap")
    assert not vis("speed.at_scale") and not vis("sweep.speed_min") and "Waterline length LWL" in rows()
    page.draft.setValue(0.22)
    assert prj.draft == pytest.approx(0.22, abs=1e-6) and rows()["Draught T"].startswith("0.22 m")
    # the water: sea water at 20 C from the ITTC table, shown beside the inputs
    page.water.setCurrentIndex(page.water.findData("sea"))
    assert prj.cfg["fluids"]["water"]["type"] == "sea" and prj.rho == pytest.approx(1026.021, abs=1e-3)
    page.temperature.setValue(20.0)
    assert prj.rho == pytest.approx(1024.8103, abs=1e-3) and "sea water at 20 °C" in rows()["Water"] and rows()["Density"].startswith("1024.810")
    assert vis("fluids.water.temperature_c") and not vis("fluids.water.density")
    # the speed: another unit writes the same speed
    page.speed.setValue(2.0)
    assert prj.speed_ms == pytest.approx(2.0)
    page.unit.setCurrentText("kn")
    assert prj.speed_ms == pytest.approx(2.0, rel=1e-6) and page.speed.value() == pytest.approx(2.0 / 0.514444, rel=1e-3)
    assert "Fn" in page.speed_lab.text() and "2 m/s" in page.speed_lab.text()
    page.unit.setCurrentText("m/s")
    # above Fn 0.4 the page says why the result is only indicative
    assert page.fn_lab.text() == ""
    page.speed.setValue(3.0)
    assert "displacement speeds" in page.fn_lab.text() and "above the limit" in rows()["Froude number Fn"]
    page.speed.setValue(2.0)
    # draughts at the perpendiculars set the trim and stay with the project
    page.wl_mode.setCurrentIndex(page.wl_mode.findData("ap_fp"))
    assert vis("waterline.draft_ap") and not vis("waterline.draft")
    page.draft_ap.setValue(0.23)
    page.draft_fp.setValue(0.21)
    assert prj.ap_fp[:2] == pytest.approx((0.23, 0.21)) and prj.trim_deg < 0 and "Draughts at AP / FP" in rows()
    assert prj.to_cfg()["waterline"]["draft_ap"] == pytest.approx(0.23)
    page.wl_mode.setCurrentIndex(page.wl_mode.findData("draft"))
    assert prj.ap_fp is None and vis("waterline.draft")
    page.trim.setValue(0.0)
    # the scale: the same ship as a model of a quarter of its size, at the same Froude number
    L1, T1, fn1, V1 = prj.hyd.LWL, prj.draft, prj.froude, prj.speed_ms
    page.scale.setValue(4.0)
    assert prj.scale_ratio == 4.0 and prj.hyd.LWL == pytest.approx(L1 / 4, rel=1e-3) and prj.draft == pytest.approx(T1 / 4, rel=1e-6)
    assert prj.froude == pytest.approx(fn1, rel=1e-3) and prj.speed_ms == pytest.approx(V1 / 2, rel=1e-6)
    assert vis("speed.at_scale") and "1 : 4" in rows()["Scale used"] and "Speed of the ship" in rows()
    page.scale.setValue(1.0)
    assert prj.hyd.LWL == pytest.approx(L1, rel=1e-3) and prj.speed_ms == pytest.approx(V1, rel=1e-6)
    # the guide's links bring the user to the input
    assert page.focus_input("fluids.water.temperature_c") and page.tree.currentItem() is page.items["fluids.water.temperature_c"]
    # a template can show fewer inputs
    prj.cfg["template"] = {"name": "t", "inputs": ["speed", "waterline.draft"]}
    prj.touch("config")
    assert page.items["hull.scale_ratio"].isHidden() and vis("waterline.draft") and page.group_items["Scale and model"].isHidden()
    prj.cfg.pop("template")
    prj.touch("config")
    # one speed or a curve
    seen = []
    page.requestRun.connect(seen.append)
    queued = []
    page.requestQueue.connect(queued.append)
    page.run_btn.click()
    page.queue_btn.click()
    assert seen[-1] == SINGLE and queued[-1] == "single"
    page.curve.setChecked(True)
    sw = prj.sweep_cfg()
    assert sw["enabled"] and sw["unit"] == "m/s" and sw["speed_min"] == pytest.approx(1.2) and sw["speed_max"] == pytest.approx(2.2) and vis("sweep.speed_min")
    page.c_max.setValue(2.6)
    page.c_n.setValue(4)
    speeds = prj.sweep_speeds()
    assert max(speeds) == pytest.approx(2.6) and min(speeds) == pytest.approx(1.2)
    page.iters.setValue(800)
    assert prj.sweep_cfg()["iterations_per_speed"] == 800 and f"{800 * len(speeds):,} iterations in all" in page.ready_lab.text()
    page.run_btn.click()
    page.queue_btn.click()
    assert seen[-1] == CURVE and queued[-1] == "sweep"
    page.c_max.setValue(1.2)
    page.c_n.setValue(2)
    page.curve.setChecked(False)
    assert not prj.sweep_cfg()["enabled"] and not vis("sweep.speed_min")
    # mesh quality and the run settings are the values of the Mesh and Solve pages
    page.q_buttons["fine"].click()
    assert prj.cfg["mesh"]["size_factor"] == 0.71 and prj.cfg["mesh"]["quality"] == "fine" and "<b>Fine</b>" in page.mesh_lab.text()
    page.q_buttons["medium"].click()
    page.cores.setValue(6)
    page.iters.setValue(1500)
    assert prj.cfg["solver"]["processor_count"] == 6 and prj.cfg["solver"]["iterations"] == 1500
    prj.cfg["solver"]["iterations"] = 2500
    prj.touch("config")
    assert page.iters.value() == 2500                                 # a change made elsewhere shows here
    # the hull check's result is shown on step 1
    page.show_check({"ok": True, "summary": "Closed and manifold: 1 faces."})
    assert page.check_lab.text().startswith("Closed and manifold")
    page.set_locked(True, "A run is going.")
    assert not page.run_btn.isEnabled() or not page.run_btn.parentWidget().isEnabled()


def test_a_template_sets_up_the_project_and_the_page(tmp_path):
    prj, _msgs = _project(tmp_path)
    from hullres import templates as tpl
    from hullres_gui.panels_quick import TowTankPanel

    page = TowTankPanel(prj)
    t = tpl.default_template()
    t["inputs"] = [i for i in t["inputs"] if i["key"] in ("fluids.water.type", "fluids.water.temperature_c", "speed")]
    prj.apply_template(t)
    assert prj.cfg["fluids"]["water"]["type"] == "fresh" and prj.rho == pytest.approx(999.1026, abs=1e-3)
    assert prj.cfg["template"]["inputs"] == ["fluids.water.type", "fluids.water.temperature_c", "speed"]
    assert not page.items["fluids.water.temperature_c"].isHidden() and page.items["hull.scale_ratio"].isHidden()
    assert page.items["waterline.draft"].isHidden() and page.group_items["Floating position"].isHidden()


def test_solve_page_shows_what_can_be_continued_and_the_queue(tmp_path):
    prj, _msgs = _project(tmp_path)
    from hullres_gui.panels_run import SolvePanel

    sp = SolvePanel(prj)
    assert not sp.cont_btn.isEnabled() and "Nothing to continue" in sp.cont_lab.text()
    sp.set_continue({"label": "the state the last solve ended with, iteration 300", "blocked": None})
    assert sp.cont_btn.isEnabled() and "iteration 300" in sp.cont_lab.text()
    sp.set_continue({"label": "x", "blocked": "the mesh was generated again after that solve"})
    assert not sp.cont_btn.isEnabled() and sp.cont_lab.text().startswith("Not possible: the mesh was generated again")
    asked = []
    sp.requestRun.connect(asked.append)
    sp.set_continue({"label": "the last autosave of the solve that did not finish, iteration 500", "blocked": None})
    sp.cont_iters.setValue(750)
    sp.cont_btn.click()
    assert asked == [["continue", "post", "report"]] and prj.cfg["solver"]["continue_iterations"] == 750
    # the alert switches
    got = []
    sp.alertsChanged.connect(lambda a, b: got.append((a, b)))
    sp.set_alerts(True, True)
    assert not got and sp.alert_sound.isEnabled()                     # showing the stored choice is not a change
    sp.alert_sound.setChecked(False)
    assert got[-1] == (True, False)
    sp.set_alerts(False, False)
    assert not sp.alert_sound.isEnabled()
    # no tick box of the page is wider than a narrow page: it would make the whole page scroll sideways
    widest = max(cb.sizeHint().width() for cb in sp.findChildren(qtw.QCheckBox))
    assert widest < 620, [cb.text() for cb in sp.findChildren(qtw.QCheckBox) if cb.sizeHint().width() >= 620]
    # the queue list
    q = rq.RunQueue(tmp_path / "queue.json")
    a = q.add(_cfg(tmp_path), "single", "light draught")
    b = q.add(_cfg(tmp_path), "sweep", "design draught")
    q.start(a["id"])
    q.finish(a["id"], rq.DONE, "C_T 0.0049 · R_T 13 N")
    sp.show_queue(q)
    t = sp.q_table
    assert t.rowCount() == 2 and [t.item(0, c).text() for c in (0, 1, 2)] == ["1", "light draught", "Mesh, solve and report at one speed"]
    assert t.item(0, 3).text().startswith("finished") and t.item(0, 4).text() == "C_T 0.0049 · R_T 13 N" and t.item(1, 3).text() == "waiting"
    assert sp.selected_job() is None
    t.selectRow(1)
    assert sp.selected_job() == b["id"] and "1 of 2 finished, 1 waiting" in sp.q_lab.text()
    acts = []
    sp.requestQueue.connect(acts.append)
    for btn in sp.findChildren(qtw.QPushButton):
        if btn.text() in ("ADD THIS SET-UP TO THE QUEUE", "START THE QUEUE", "REMOVE", "RUN AGAIN", "CLEAR FINISHED", "OPEN FOLDER", "LOAD INTO THE PAGES"):
            btn.click()
    assert sorted(acts) == ["add", "clear", "load", "open", "remove", "requeue", "start"]
    assert sp.q_kind.itemData(1) == "sweep" and sp.q_kind.count() == 4 and sp.q_kind.itemData(3) == "sequence"   # 0.11.0: the mesh sequence


def test_alert_is_recorded_and_can_be_switched_off(tmp_path):
    from qtpy import QtCore

    from hullres_gui.alerts import Notifier

    from test_gui_feedback import _app

    _app()
    win = qtw.QWidget()
    win.interactive = False                                           # a scripted window: recorded, nothing shown
    n = Notifier(win, QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat))
    assert n.enabled and n.sound
    assert n.notify("Run finished", "ferry: C_T 0.0049") is True
    assert n.history[-1]["title"] == "Run finished" and n.history[-1]["shown"] is True and n._tray is None
    n.enabled, n.sound = False, False
    assert n.notify("Run failed", "licence", "error") is False and n.history[-1]["shown"] is False and len(n.history) == 2
    assert not Notifier(win, QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat)).enabled      # remembered


def test_report_cover_fields_are_stored_as_text(tmp_path):
    prj, _msgs = _project(tmp_path)
    from hullres_gui.panels_run import ResultsPanel

    rp = ResultsPanel(prj)
    assert set(rp.cover_fields) == {"title", "client", "project_number", "revision", "author", "checked_by", "approved_by", "date"}
    assert rp.cover_fields["client"].text() == "WDB" and rp.cover_logo.text() == "none"       # what the project file holds
    e = rp.cover_fields["project_number"]
    e.setText("  P-2026-041 ")
    e.editingFinished.emit()
    assert prj.cfg["report"]["project_number"] == "P-2026-041" and prj.dirty
    e.setText("")
    e.editingFinished.emit()
    assert prj.cfg["report"]["project_number"] is None                # an empty field is no line on the cover
    rp.rep_html.setChecked(True)
    rp.rep_html.setChecked(False)
    assert prj.cfg["report"]["html"] is False and prj.cfg["report"]["pdf"] is True      # the format switches stay true / false
    logo = _png(tmp_path / "client.png")
    rp._set_report("client_logo", str(logo))
    rp._refresh_cover()
    assert "client.png" in rp.cover_logo.text() and "not found" not in rp.cover_logo.text()
    rp._set_report("client_logo", str(tmp_path / "gone.png"))
    rp._refresh_cover()
    assert "not found" in rp.cover_logo.text()


def test_mesh_page_look_at_the_mesh_card_stays_usable_during_a_run(tmp_path):
    prj, _msgs = _project(tmp_path)
    from hullres_gui.panels_run import MeshPanel
    from hullres_gui.widgets import Card

    mp = MeshPanel(prj)
    look = next(c for c in mp.findChildren(Card) if c.help_key == "LOOK AT THE MESH")
    asked = []
    mp.requestShowMesh.connect(asked.append)
    mp.mv_show.click()
    assert asked == [["hull", "centre", "water"]]
    mp.mv_boxes["outer"].setChecked(True)
    assert len(asked) == 1                                            # nothing is shown yet: ticking only prepares
    mp.set_mesh_view("Shown: 8 faces.", True)
    mp.mv_boxes["centre"].setChecked(False)
    assert asked[-1] == ["hull", "water", "outer"] and mp.mv_lab.text() == "Shown: 8 faces."
    mp.set_locked(True, "A run is going.")
    assert look.body.isEnabled() and all(not c.body.isEnabled() for c in mp.findChildren(Card) if c is not look)


def test_the_tow_tank_results_card_reads_a_stored_run_and_offers_its_deck(tmp_path):
    """The post stage stores the project's name as text: the card must read it (0.10.1 fix), and show the deck."""
    prj, _msgs = _project(tmp_path)
    from hullres import report_pptx
    from hullres_gui.panels_quick import TowTankPanel
    from test_report_html import _run_folder

    work = _run_folder(tmp_path)
    res = json.loads((work / "post" / "resistance_results.json").read_text(encoding="utf-8"))
    res["monitor_tail_mean"] = {"v_max": 2.9}
    (work / "post" / "resistance_results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    page = TowTankPanel(prj)
    page.work_provider = lambda: work
    page.refresh_results()
    assert page.results_lab.text().startswith("t at 1.452 m/s") and not page.deck_btn.isEnabled()
    t = page.kpis
    rows = {t.item(i, 0).text(): t.item(i, 1).text() for i in range(t.rowCount())}
    assert rows["Fastest flow in the domain"] == "2.9 m/s, 2 times the ship speed" and rows["Mean wall y+ on the hull"] == "50"
    deck = report_pptx.build_deck({"project_name": "t"}, work)
    page.refresh_results()
    assert page.deck_btn.isEnabled() and page._deck == deck


def test_the_tow_tank_page_runs_a_mesh_sequence(tmp_path):
    prj, _msgs = _project(tmp_path)
    from hullres_gui.panels_quick import CURVE, SEQUENCE, SINGLE, TowTankPanel

    page = TowTankPanel(prj)
    prj.load_hull(str(ROOT / "examples" / "transom" / "transom_half.stl"))
    runs, queued = [], []
    page.requestRun.connect(lambda st: runs.append(st))
    page.requestQueue.connect(lambda k: queued.append(k))
    assert not page.seq.isChecked() and page.seq_lab.text().startswith("One mesh")
    page.seq.setChecked(True)
    assert prj.cfg["sequence"]["enabled"] is True and page.seq_free.isEnabled() and page.seq_lab.text().startswith("5 meshes with 2.5, 2, 1.6, 1.3, 1")
    page._run()
    page._queue()
    assert runs[-1] == SEQUENCE and queued[-1] == "sequence"
    page.seq_free.setChecked(False)
    assert prj.cfg["sequence"]["free_motion"] is False
    page.curve.setChecked(True)                       # a resistance curve is solved on one mesh
    assert not page.seq.isEnabled() and page.seq_lab.text().startswith("Not with a resistance curve")
    page._run()
    assert runs[-1] == CURVE
    page.curve.setChecked(False)
    page.seq.setChecked(False)
    page._run()
    assert runs[-1] == SINGLE
    from hullres import runqueue as rq

    q = rq.RunQueue(tmp_path / "q.json")
    job = q.add({"project_name": "t", "work_dir": str(tmp_path / "w")}, "sequence", "seq", root=tmp_path / "jobs")
    assert job["stages"] == ["hydro", "check", "sequence", "report"] and job["cfg"]["sequence"]["enabled"] is True
