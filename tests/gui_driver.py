"""
gui_driver.py — scripted smoke test of the GUI (no mouse needed).

    python tests/gui_driver.py                 # on a desktop (Windows / Linux with display)
    xvfb-run -a python tests/gui_driver.py     # headless Linux

Loads the Wigley STEP, exercises every interaction (numeric waterline entry,
simulated plane drag, trim, half/full symmetry with heel, BOI add/edit, face
picking + cycling, boundary type, hull face group, propeller disk, prism-layer
calculator, speed sweep definition, advanced settings expander, set-up checks,
run database, PDF report, project save / open), runs the whole
pipeline in dry-run mode and saves the project.  Prints ``CHECK <name> <value>``
lines that tests/test_gui_headless.py asserts on, and screenshots into
tests/_gui_shots/.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):          # the CHECK lines carry the pill texts (✓): never a cp1252 pipe error
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import yaml  # noqa: E402
from qtpy import QtCore, QtWidgets  # noqa: E402

from hullres_gui import app as gui  # noqa: E402

SHOTS = Path(os.environ.get("HULLRES_GUI_SHOTS", ROOT / "tests" / "_gui_shots"))


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out", default=None, help="Output directory for smoke-test artifacts")
    ap.add_argument("--config", default=None, help="Explicit project YAML file to bind")
    args, _ = ap.parse_known_args()
    cleanup_out = args.out is None
    OUT = Path(args.out).resolve() if args.out else Path(tempfile.mkdtemp(prefix="hullres_gui_smoke_")).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    work_dir = OUT / "gui_smoke"
    queue_dir = OUT / "gui_smoke_queue"

    os.chdir(ROOT)
    with open(ROOT / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["work_dir"] = str(work_dir)
    cfg["database"]["path"] = str(work_dir / "index.sqlite")
    db = work_dir / "index.sqlite"
    if db.exists():                      # a fresh database makes the run-count checks deterministic
        db.unlink()
    # the run queue of this scripted window is its own file, never the user's
    os.environ["HULLRES_QUEUE_FILE"] = str(work_dir / "queue_scripted.json")
    Path(os.environ["HULLRES_QUEUE_FILE"]).unlink(missing_ok=True)
    cfg_file = Path(args.config).resolve() if args.config else (OUT / "smoke_project.yaml")
    if not cfg_file.exists():
        cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    gui.theme.apply(app)
    prj = gui.Project(cfg, ROOT, cfg_file if cfg_file.resolve() != (ROOT / "config.yaml").resolve() else None)
    win = gui.MainWindow(prj)
    win.interactive = False
    win.resize(1600, 1000)
    win.show()
    SHOTS.mkdir(parents=True, exist_ok=True)
    failures = []

    def check(name, value):
        print(f"CHECK {name} {value}", flush=True)      # flushed: a process that dies later still leaves its checks

    def grab(name):
        app.processEvents()
        time.sleep(0.2)
        app.processEvents()
        win.grab().save(str(SHOTS / f"{name}.png"))

    def pump(sec=0.3):
        t0 = time.time()
        while time.time() - t0 < sec:
            app.processEvents()
            time.sleep(0.02)

    def run():
        try:
            # 1 geometry -------------------------------------------------------------
            win.load_hull(str(ROOT / "examples/wigley/wigley_half.step"))
            pump()
            # the panels resize: the window fits a laptop screen, the splitter handles can be grabbed
            check("min_width", win.minimumSizeHint().width())
            check("handle_width", win._hsplit.handleWidth())
            # the help sidebar: '?' opens it, it follows the page, it searches
            win.help_btn.setChecked(True)
            pump(0.3)
            check("help_visible", win.help.isVisible())
            # the header follows its own column: the company block is shown only where the title keeps its room
            check("header_fits", win._header_right.isVisible() == (win._header.width() >= win.HEADER_LOGO_MIN))
            # the '?' of a card opens the help on that card, with its items first
            from hullres_gui.widgets import Card
            cg = next(c for c in win.p_wl.findChildren(Card) if c.help_key == "CENTRE OF GRAVITY AND STABILITY")
            cg.help_btn.click()
            pump(0.2)
            txt = win.help.browser.toPlainText()
            check("card_help", win.help.isVisible() and win.help.current == "wl_cg" and "KM_T" in txt and "Every item on the card" in txt)
            check("cards_with_help", sum(1 for c in win.findChildren(Card) if c.help_btn.text() == "?"))
            # tables: tuned once each
            check("tables_tuned", all(bool(t.property("tuned")) for t in win.findChildren(QtWidgets.QTableWidget)))
            # the propeller plane: not in the picture of every page; drawn where it is set, named only on request
            vp = win.viewport
            # 0.18.0: placed only for a page that shows it, so on another page it is hidden or not drawn yet
            hidden_first = (vp._disk_actor is None or not vp._disk_actor.GetVisibility()) and not vp.propeller_tag_shown
            win.nav.setCurrentRow(gui.PAGES.index("Domain & BOI"))
            pump(0.3)
            on_domain = bool(vp._disk_actor.GetVisibility()) and not vp.propeller_tag_shown
            win._focus_propeller()
            pump(0.3)
            named_on_request = bool(vp._disk_actor.GetVisibility()) and (vp._disk_label_actor is None or vp.propeller_tag_shown)
            win.nav.setCurrentRow(gui.PAGES.index("Geometry"))
            pump(0.3)
            gone_again = not vp._disk_actor.GetVisibility() and not vp.propeller_tag_shown
            check("propeller_where_needed", hidden_first and on_domain and named_on_request and gone_again)
            # the set-up locks while a run is going and opens again
            win._lock_setup(True)
            pump(0.1)
            z_before = prj.z_wl
            win._wl_released(z_before + 0.01)
            check("locked", all(not c.body.isEnabled() for c in win.p_wl.findChildren(Card)) and prj.z_wl == z_before
                  and all(c.body.isEnabled() for c in win.p_solve.findChildren(Card)))
            win._lock_setup(False)
            pump(0.1)
            check("unlocked", all(c.body.isEnabled() for c in win.p_wl.findChildren(Card)))
            # mesh quality: coarse and back
            win.p_mesh.q_buttons["coarse"].click()
            pump(0.1)
            check("quality_coarse", prj.cfg["mesh"]["size_factor"])
            win.p_mesh.q_buttons["medium"].click()
            pump(0.1)
            check("quality_medium", prj.cfg["mesh"]["size_factor"])
            win.nav.setCurrentRow(2)
            pump(0.2)
            check("help_follows", win.help.topics[win.help.current]["group"])
            check("help_search", bool(win.help.matches("y+")) and bool(win.help.matches("draft")))
            win.help_btn.setChecked(False)
            win.nav.setCurrentRow(1)
            pump(0.2)
            check("help_hidden", not win.help.isVisible())
            check("faces", prj.hull.n_faces)
            check("watertight", prj.full.is_watertight)
            grab("01_geometry")
            # 2 waterline ------------------------------------------------------------
            win.nav.setCurrentRow(2)
            pump()
            win.p_wl.draft_spin.setValue(0.20)
            pump(0.1)
            check("draft_set", round(prj.hyd.T, 4))
            win.p_wl.disp_spin.setValue(0.080)
            pump(0.1)
            check("disp_set", round(prj.hyd.DISP / 1000.0, 4))
            w = win.viewport._plane_widget
            o = list(w.GetOrigin())
            w.SetOrigin(o[0], o[1], prj.keel_z + 0.17)
            w.InvokeEvent("InteractionEvent")
            pump(0.1)
            w.InvokeEvent("EndInteractionEvent")
            pump(0.1)
            check("drag_draft", round(prj.draft, 4))
            v_level = prj.hyd.VOLM
            win.p_wl.trim_spin.setValue(1.0)
            pump(0.1)
            check("trim_lcb", round(prj.hyd.LCB, 4))
            check("trim_keeps_volume", abs(prj.hyd.VOLM / v_level - 1.0) < 2e-3)      # a new trim re-floats at the same displacement
            win.p_wl.trim_spin.setValue(0.0)
            win.p_wl.draft_spin.setValue(0.188375)
            pump(0.1)
            check("wsa", round(prj.hyd.WSA, 4))
            grab("02_waterline")
            # centre of gravity and stability card: KG drives GM_T live, "not known" clears it, an LCG off the LCB warns
            cgp = win.p_wl
            cgp.kg_spin.setValue(0.12)
            pump(0.1)
            check("gm_t_kg012", round(float(dict(prj.stability_rows()[0])["GM_T [m]"]), 4))      # KM_T 0.1591 - KG 0.12
            cgp.kg_unknown.setChecked(True)
            pump(0.1)
            check("gm_t_unknown", dict(prj.stability_rows()[0])["GM_T [m]"])
            cgp.kg_unknown.setChecked(False)
            cgp.kg_spin.setValue(0.10)
            pump(0.1)
            check("cg_kg_cfg", prj.cfg["stability"]["kg"])
            cgp.lcg_auto.setChecked(False)
            cgp.lcg_spin.setValue(0.05)
            pump(0.1)
            check("cg_trim_warning", any("trims a further" in w for w in prj.stability_rows()[1]))
            check("cg_warn_label", "trims a further" in cgp.stab_warn.text())
            cgp.ensureWidgetVisible(cgp.stab_table)
            grab("02b_centre_of_gravity")
            cgp.lcg_auto.setChecked(True)
            pump(0.1)
            check("cg_lcg_auto", prj.cfg["stability"]["lcg"])
            # 3 domain & BOIs, symmetry, propeller ---------------------------------------
            win.nav.setCurrentRow(3)
            pump()
            win.p_dom.sym_full.setChecked(True)
            pump(0.1)
            check("symmetry_full", prj.symmetry_mode)
            check("domain_ymin_full", round(prj.domain_cfd()["y_min"], 3))
            win.p_dom.heel.setValue(5.0)
            pump(0.1)
            b = prj.full.bounds
            check("heel_asymmetric", abs(abs(b[0, 1]) - abs(b[1, 1])) > 1e-4)
            check("boi_full_width", round(prj.bois[0].size[1], 3))
            grab("03_full_domain")
            win.p_dom.sym_half.setChecked(True)
            pump(0.1)
            check("symmetry_half", prj.symmetry_mode)
            check("heel_reset", prj.heel_deg)
            prj.add_boi("wedge")
            prj.add_boi("cylinder")
            prj.boi_selected = "boi_wake"
            prj.changed.emit("bois")
            pump(0.1)
            win.p_dom.lz.setValue(0.5)
            win.p_dom.yaw.setValue(10.0)
            pump(0.1)
            check("boi_count", len(prj.bois))
            check("boi_yaw", prj.bois[0].yaw_deg)
            bw = win.viewport._box_widget
            bw.InvokeEvent("InteractionEvent")  # simulates a handle drag: the callback re-reads the box
            pump(0.1)
            check("boi_lz_after_widget", round(prj.bois[0].size[2], 3))
            win.p_dom.prop_on.setChecked(True)
            win.p_dom.prop_z.setValue(-0.12)
            pump(0.1)
            disk = prj.propeller_disk()
            check("prop_disk", disk is not None and round(disk.z, 3) == -0.12)
            check("prop_actor", win.viewport._disk_actor is not None)
            grab("04_bois_propeller")
            prj.boi_selected = "boi_wedge_1"
            prj.changed.emit("bois")
            pump(0.1)
            check("affine_widget", win.viewport._affine_widget is not None)
            # 4 boundaries ---------------------------------------------------------------
            win.nav.setCurrentRow(4)
            pump()
            win.viewport.view("iso")
            win.viewport.fit()
            pump(0.1)
            f = prj.hull.faces[1]
            ent = win.viewport.pick_world_point(f.centroid)
            check("pick_hull", ent.kind if ent else None)
            win.p_bnd.group_combo.setEditText("transom")
            win.p_bnd._apply_group()
            pump(0.1)
            check("groups", sorted(prj.hull_groups))
            dm = prj.domain_model()
            e2 = win.viewport.pick_world_point([0.5 * (dm["x_min"] + dm["x_max"]), dm["y_max"], 0.5 * (dm["z_min"] + dm["z_max"])])
            n = 0
            while e2 is not None and e2.kind == "domain" and e2.key != "y_max" and n < 6:
                e2 = win.viewport.pick_at(*win.viewport._last_pick[:2])
                n += 1
            check("pick_side", e2.key if e2 else None)
            win.p_bnd.type_combo.setCurrentText("wall")
            pump(0.1)
            check("side_type", prj.boundary_types()["side"])
            grab("05_boundaries")
            # 5 mesh: prism calculator, adaption, refinement ------------------------------------
            win.nav.setCurrentRow(5)
            pump()
            win.p_mesh.hp_target.setValue(30.0)
            pump(0.1)
            d = prj.prism_design()
            check("prism_target", d.target_yplus)
            check("prism_first_mm", round(d.first_height * 1e3, 3))
            win.p_mesh.ad_on.setChecked(True)
            pump(0.1)
            check("adaption_on", prj.cfg["solver"]["interface_adaption"]["enabled"])
            check("refine_levels", [n for n, _ in __import__("hullres.refine", fromlist=["levels_from_config"]).levels_from_config(prj.cfg)])
            grab("06_mesh")
            # 6 solve: sweep + advanced -------------------------------------------------------
            win.nav.setCurrentRow(6)
            pump()
            win.p_solve.sw_on.setChecked(True)
            win.p_solve.sw_mode.setCurrentText("list")
            win.p_solve.sw_list.setText("1.0, 1.3, 1.6")
            win.p_solve.sw_list.editingFinished.emit()
            pump(0.1)
            check("sweep_speeds", [round(v, 3) for v in prj.sweep_speeds()])
            check("sizing_speed", round(prj.sizing_speed(), 3))
            check("sweep_rows", win.p_solve.sw_table.rowCount())
            win.p_solve.expander.set_open(True)
            pump(0.1)
            win.p_solve.adv["turbulence_model"].setCurrentText("k-omega-bsl")
            pump(0.1)
            check("adv_turb", prj.cfg["solver"]["advanced"]["turbulence_model"])
            check("adv_visible", win.p_solve.expander.card.isVisible())
            win.p_solve.adv["turbulence_model"].setCurrentText("sst")
            win.p_solve.show_win.setChecked(True)
            pump(0.1)
            check("ui_mode_gui", prj.cfg["solver"]["ui_mode"])
            win.p_solve.show_win.setChecked(False)
            grab("07_solve")
            win.p_solve.expander.set_open(False)
            # 8 checks page -------------------------------------------------------------------------
            win.nav.setCurrentRow(gui.PAGES.index("Checks"))
            pump(0.5)
            rep = win.p_chk.run_setup()
            pump(0.2)
            check("checks_n", len(rep.checks) if rep else 0)
            check("checks_fail", rep.count("fail") if rep else -1)
            for c in (rep.checks if rep else []):
                if c.status == "fail":
                    print(f"FAILED-CHECK {c.group} / {c.name}: {c.detail}")
            grab("09_checks")
            # pipeline dry run (hydro, check, geometry, mesh, solve, post, sweep, refine, report) ----------
            win.act_dry.setChecked(True)
            win.run_stages(["hydro", "check", "geometry", "mesh", "solve", "post", "sweep", "refine", "report"])
            t0 = time.time()
            while win.worker.isRunning() and time.time() - t0 < 240:
                pump(0.1)
            check("pipeline_done", not win.worker.isRunning())
            check("hull_params", (work_dir / "hydro/hull_params.json").exists())
            check("checks_json", (work_dir / "checks/setup_checks.json").exists())
            # 9 results + PDF: synthetic post files exercise the y+ / wake displays -----------
            import json
            import numpy as np
            from hullres import wake as wk
            from hullres.post_pyfluent import _write_vtp

            post_dir = work_dir / "post"
            post_dir.mkdir(parents=True, exist_ok=True)
            params = json.loads((work_dir / "hydro/hull_params.json").read_text(encoding="utf-8"))
            hull_poly = win.viewport._hull_whole.copy()
            hull_poly.points = hull_poly.points - prj.offset          # CFD frame, as the post stage writes it
            yvals = np.random.default_rng(2).uniform(20.0, 90.0, hull_poly.n_cells)
            conn = np.asarray(hull_poly.faces)
            yplus_path = _write_vtp(post_dir / "hull_yplus.vtp", np.asarray(hull_poly.points), conn, {"y+": yvals})
            disk = prj.propeller_disk()
            y, z = np.meshgrid(np.linspace(0, 0.2, 25), np.linspace(-0.25, 0.0, 25))
            pts = np.column_stack([np.full(y.size, disk.x), y.ravel(), z.ravel()])
            u = 1.452 * (1.0 - 0.3 * np.exp(-((np.hypot(pts[:, 1], pts[:, 2] - disk.z)) / 0.05) ** 2))
            wres = wk.nominal_wake(pts, u, disk, 1.452, half_model=True)
            fig = wk.wake_figure(wres, post_dir / "nominal_wake.png")
            wk.disk_polydata(disk, values=np.asarray(wres["grid"]["u_over_V"])).save(str(post_dir / "propeller_disk_wake.vtp"))
            from hullres import yplus as yp

            st = yp.yplus_statistics(yvals, np.ones_like(yvals), target=30.0)
            res = {"project": "gui_smoke", "symmetry": {"domain": "half", "force_factor": 2.0},
                   "fluent": {"cd_drag": 0.00488, "cf_friction": 0.00371, "wetted_area_model": 0.6757, "force_source": "reduction"},
                   "full_ship": {"C_T": 0.00488, "C_F": 0.0036, "C_P": 0.00128, "C_R": 0.00128, "C_F_ittc57": 0.00348, "C_W_estimate": 0.0011, "one_plus_k": 1.08,
                                 "R_total": 6.95, "P_E": 10.1, "F_vertical": -5.2, "M_pitch": 0.4, "fn": 0.267, "re": 4.9e6},
                   "attitude_estimate": {"sinkage_m": -0.0008, "trim_deg": 0.01}, "holtrop_mennen": params["holtrop_mennen"],
                   "hydrostatics": params["hydrostatics"], "speed": params["speed"], "fluids": params["fluids"], "mesh_sizes": params["mesh_sizes"],
                   "yplus": {"stats": st, "verdict": yp.verdict(st), "hull_surface": yplus_path, "figure": yp.yplus_figure(st, post_dir / "yplus_histogram.png")},
                   "nominal_wake": {k: v for k, v in wres.items() if k != "grid"} | {"figure": fig, "disk_surface": str(post_dir / "propeller_disk_wake.vtp")},
                   "mesh": {"cell_count": 926168}, "figures": []}
            (post_dir / "resistance_results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
            win.nav.setCurrentRow(7)
            pump()
            win.p_res.refresh_cfd()
            pump(0.2)
            check("results_rows", win.p_res.table.rowCount())
            check("yplus_pill", win.p_res.yplus_pill.text())
            check("wake_rows", win.p_res.wake_table.rowCount())
            # results on the geometry: the post stage's views.json fills the picker; the stability card reads the hydro stage's block
            vdir = post_dir / "views"
            vdir.mkdir(exist_ok=True)
            import shutil as _shutil

            _shutil.copy(post_dir / "yplus_histogram.png", vdir / "hull_cp.png")
            (vdir / "views.json").write_text(json.dumps({"hull_cp": {"png": str(vdir / "hull_cp.png"), "title": "Pressure coefficient on the hull",
                                                                     "caption": "test caption"}, "flow_mid": {"skipped": "no plane"}}), encoding="utf-8")
            res["cfd_views"] = {"hull_cp": {"png": str(vdir / "hull_cp.png")}}           # the post stage records the views it drew
            (post_dir / "resistance_results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
            win.p_res.refresh_cfd()
            pump(0.2)
            check("views_combo", win.p_res.view_combo.count())
            check("views_caption", win.p_res.view_cap.text())
            check("views_pixmap", win.p_res.view_img.pixmap() is not None and not win.p_res.view_img.pixmap().isNull())
            check("stab_rows", win.p_res.stab_res_table.rowCount())
            # without a KG the curve is the KN cross curve, and the card says so
            res_kn = json.loads(json.dumps(res, default=float))
            res_kn["stability"] = {"cg": {"kg": None, "lcg": 0.0}, "static": {"GM_T": None, "GM_L": None, "static_trim_deg": 0.0, "warnings": []},
                                   "gz": {"uses": "KN", "max": {"value": 0.15, "angle_deg": 50.0, "at_end": False}}}
            win.p_res._refresh_stability_moments(res_kn)
            labs = [win.p_res.stab_res_table.item(r, 0).text() for r in range(win.p_res.stab_res_table.rowCount())]
            check("stab_kn_label", any("KN (cross curve" in t for t in labs) and not any("Maximum GZ" in t for t in labs))
            win.p_res._refresh_stability_moments(res)
            win.p_res._show_yplus()
            pump(0.2)
            check("yplus_actor", getattr(win.viewport, "_scalar_actor", None) is not None)
            grab("10_results_yplus")
            win.p_res._show_wake()
            pump(0.2)
            check("wake_disk_scalars", win.viewport._disk_actor is not None)
            prj.cfg.setdefault("report", {})["html_plotlyjs"] = "cdn"      # keep the smoke-test file small
            pdf = win.build_report()
            pump(0.2)
            check("pdf", bool(pdf and Path(pdf).exists() and Path(pdf).stat().st_size > 10000))
            html = win.p_res._latest("*.html")
            check("html", bool(html and html.exists() and html.stat().st_size > 20000 and "hrPlot(" in html.read_text(encoding="utf-8")))
            check("html_data", (work_dir / "report/data/fig_yplus_hist.csv").exists())
            check("report_label", "HTML" in win.p_res.pdf_lab.text() and "PDF" in win.p_res.pdf_lab.text())
            deck = win.p_res._latest("*.pptx")              # 0.10.1: the PowerPoint deck with the other reports
            check("report_pptx", bool(deck and deck.stat().st_size > 20000 and "PowerPoint" in win.p_res.pdf_lab.text()))
            win.p_quick.refresh_results()
            check("tank_deck_button", win.p_quick.deck_btn.isEnabled() and getattr(win.p_quick, "_deck", None) == deck)
            # interactively the reports are built in a background thread while the window keeps responding
            win.interactive = True
            try:
                import threading as _th

                main_ident = _th.get_ident()
                seen = []
                real_written = win._reports_written

                def _spy(*a, **k):                   # the thread that delivers the result: it must be the GUI thread
                    seen.append(_th.get_ident() == main_ident)
                    return real_written(*a, **k)

                win._reports_written = _spy
                n_log = len(win.console.toPlainText())
                t_call = time.perf_counter()
                r_bg = win.build_report()
                t_ret = time.perf_counter() - t_call
                rw = getattr(win, "_report_worker", None)
                # the build takes many seconds: returning at once with the thread running means it is not built on the GUI thread
                check("report_thread_started", r_bg is None and rw is not None and rw.isRunning() and t_ret < 1.0)
                t_bg, pumps = time.time(), 0
                while rw is not None and rw.isRunning() and time.time() - t_bg < 300:
                    pump(0.2)
                    pumps += 1
                pump(0.3)
                tail = win.console.toPlainText()[n_log:]
                print(f"INFO report thread: build_report returned after {t_ret:.3f} s; the event loop ran {pumps} times during the build")
                check("report_thread_done", rw is not None and not rw.isRunning() and "PDF report written" in tail
                      and "interactive HTML report written" in tail and seen == [True])
            finally:
                win.interactive = False
                try:
                    del win._reports_written
                except AttributeError:
                    pass
            grab("10_results")
            # 9b progress card, convergence pills, stop / terminate dialogs (no Fluent: synthetic progress) ----
            win.nav.setCurrentRow(6)
            pump(0.2)
            from hullres import progress as prog
            from hullres.convergence import ConvergenceMonitor, ConvergenceSettings
            from hullres_gui.dialogs import RunDialog, StartDialog, StopDialog

            prog.reset(["solve", "post", "report"], work_dir=None)
            mon = ConvergenceMonitor(ConvergenceSettings(window=20, tolerance_pct=1.0, min_iterations=10, stop_on="either"))
            win.p_solve.set_running(True, work_dir)
            for it in range(1, 41):
                rec = {"iteration": it, "iterations": 100, "residuals": {"continuity": 0.1 * 0.8 ** it, "x-velocity": 1e-6, "vf-water": 1e-5},
                       "monitors": {"cd_drag": 0.005, "rt_drag_force": 3.4}, "fluent_time_remaining": "0:05:00", "iterations_remaining": 100 - it}
                st = prog.report(stage="solve", stage_index=0, task="solving", convergence=mon.feed(rec), **rec)
            win._on_progress(st)
            pump(0.2)
            check("progress_value", win.p_solve.prog_bar.value())
            check("progress_bottom", win.progress.value())
            check("progress_rows", win.p_solve.prog_table.rowCount())
            check("conv_num", win.conv_lab.text())
            check("conv_pill_num", win.p_solve.conv_num.text())
            check("conv_pill_eng", win.p_solve.conv_eng.text())
            check("residual_curves", len(win.p_solve.plot_res.getPlotItem().listDataItems()) if hasattr(win.p_solve.plot_res, "getPlotItem") else -1)
            win.p_solve.verticalScrollBar().setValue(max(0, win.p_solve.prog_bar.mapTo(win.p_solve.body, QtCore.QPoint(0, 0)).y() - 60))   # scroll to the progress card
            pump(0.2)
            grab("12_progress")
            win.p_solve.set_running(False)
            dlg = StopDialog(win, "stop", prog.snapshot())
            dlg.radios["discard"].setChecked(True)
            check("stop_dialog_mode", dlg.mode())
            dlg.deleteLater()
            dlg = StopDialog(win, "terminate", prog.snapshot())
            check("terminate_dialog_mode", dlg.mode())
            dlg.deleteLater()
            rd = RunDialog(win, prj, ["solve", "post", "report"], work_dir)
            rd.solver_cores.setValue(6)
            rd.iters.setValue(1234)
            rd.cv_policy_check = True
            wd = rd.apply()
            check("run_dialog_cores", prj.cfg["solver"]["processor_count"])
            check("run_dialog_iters", prj.cfg["solver"]["iterations"])
            check("run_dialog_work", wd == work_dir)
            rd.deleteLater()
            win.p_solve.cv_policy.setCurrentIndex(win.p_solve.cv_policy.findData("either"))
            pump(0.1)
            check("stop_policy", prj.cfg["solver"]["convergence"]["stop_on"])
            sd = StartDialog(win, prj, flavour="new")
            sd.folder_edit.setText(str(work_dir / "projects"))
            sd.name_edit.setText("demo_project")
            check("start_dialog_preview", "demo_project.yaml" in sd.preview.text())
            sd.deleteLater()
            check("stop_buttons_idle", (not win.act_stop.isEnabled()) and (not win.act_term.isEnabled()))
            # the series export of a chart
            from hullres_gui.panels_run import plot_series, write_series

            series = plot_series(win.p_solve.plot_res)
            check("series_n", len(series))
            if series:
                csvp = write_series(work_dir / "residuals.csv", series, "residuals")
                jsp = write_series(work_dir / "residuals.json", series, "residuals")
                check("series_csv", csvp.exists() and csvp.read_text(encoding="utf-8").startswith("continuity: x,continuity: y"))
                check("series_json", jsp.exists() and "continuity" in jsp.read_text(encoding="utf-8"))
            # 10 runs page ------------------------------------------------------------------------------
            win.nav.setCurrentRow(gui.PAGES.index("Runs"))
            pump(0.3)
            from hullres import rundb

            rundb.record(work_dir / "index.sqlite", project="gui_smoke", kind="single", V_ms=1.452, Fn=0.267, C_T=0.00488, C_F=0.0036, status="finished")
            win.p_runs.refresh()
            pump(0.2)
            check("runs_rows", win.p_runs.table.rowCount())
            grab("11_runs")
            # 11 quick start, the mesh picture, continuing a solve, the run queue ------------------------
            win.nav.setCurrentRow(0)
            pump(0.3)
            check("quick_first_page", gui.PAGES[0] == "Tow tank" and win.pages.currentWidget() is win.p_quick)
            check("quick_ready", win.p_quick.run_btn.isEnabled() and win.p_quick.ready_lab.text().startswith("Yes."))
            check("quick_values", abs(win.p_quick.draft.value() - prj.draft) < 1e-4 and win.p_quick.cores.value() == prj.cfg["solver"]["processor_count"])
            grab("12_quick_start")
            # 0.10.0: the tow tank page — the hull check, a guide link to an input, a template saved
            win.check_hull()
            pump(0.3)
            check("tank_hull_check", win.p_quick.check_result is not None and win.p_quick.check_result.get("ok") is True)
            win._focus_input("fluids.water.type")
            pump(0.3)
            check("tank_guide_link", win.p_quick.tree.currentItem() is win.p_quick.items["fluids.water.type"])
            tpath = win.save_as_template("Smoke basin", "scripted", folder=str(work_dir / "templates"))
            check("tank_template_saved", tpath is not None and tpath.exists())
            # a look at the mesh: a small mesh file in Fluent's layout stands in for the one the mesh stage writes
            from mesh_fixture import write_mesh_folder

            write_mesh_folder(work_dir, unit="cm")
            win.nav.setCurrentRow(5)
            pump(0.3)
            shown = win._show_mesh(win.p_mesh.mesh_groups())
            pump(0.3)
            check("mesh_shown", bool(shown) and win.viewport.mesh_shown and sorted(win.viewport._mesh_actors) == ["centre", "hull", "water"]
                  and not any(e.actor.GetVisibility() for e in win.viewport.hull_entities))
            check("mesh_label", win.p_mesh.mv_lab.text().startswith("Shown: 1,234 cells") and win.p_mesh.mesh_view_on)
            grab("13_mesh_view")
            win.nav.setCurrentRow(6)
            pump(0.3)
            check("mesh_hidden_on_leaving", not win.viewport.mesh_shown and all(e.actor.GetVisibility() for e in win.viewport.hull_entities))
            # continue: nothing saved yet; then the files a finished solve leaves
            sdir = work_dir / "solver"
            sdir.mkdir(parents=True, exist_ok=True)
            for old in list(sdir.glob("scripted_*.h5")) + [sdir / "solver_manifest.json"]:
                old.unlink(missing_ok=True)
            win._refresh_continue()
            check("continue_none", not win.p_solve.cont_btn.isEnabled() and "Nothing to continue" in win.p_solve.cont_lab.text())
            for name in ("scripted_setup.cas.h5", "scripted_final.cas.h5", "scripted_final.dat.h5"):
                (sdir / name).write_bytes(b"state")
            (sdir / "solver_manifest.json").write_text(json.dumps({"iterations_total": 300}), encoding="utf-8")
            win._refresh_continue()
            check("continue_ready", win.p_solve.cont_btn.isEnabled() and "iteration 300" in win.p_solve.cont_lab.text())
            for old in list(sdir.glob("scripted_*.h5")) + [sdir / "solver_manifest.json"]:
                old.unlink(missing_ok=True)
            # the run queue: two entries (the second at another draught), run one after the other as dry runs
            shutil.rmtree(queue_dir, ignore_errors=True)
            win.act_dry.setChecked(True)
            j1 = win.queue_add("single", "scripted one")
            d0 = prj.draft
            prj.set_draft(d0 + 0.01)
            pump(0.3)
            j2 = win.queue_add("single", "")
            prj.set_draft(d0)
            pump(0.3)
            check("queue_added", len(win.queue.jobs) == 2 and j1["cfg"]["waterline"]["draft"] != j2["cfg"]["waterline"]["draft"]
                  and Path(j1["work_dir"]).parent.name == "gui_smoke_queue" and win.p_solve.q_table.rowCount() == 2)
            n_alerts = len(win.notifier.history)
            started = win.start_queue()
            t0, locked_seen = time.time(), False
            while win._queue_active and time.time() - t0 < 300:
                pump(0.1)
                locked_seen = locked_seen or win._locked
            pump(0.5)
            c = win.queue.counts()
            check("queue_ran", bool(started) and not win._queue_active and c["done"] == 2 and c["pending"] == 0 and c["failed"] == 0)
            check("queue_locked_then_open", locked_seen and not win._locked and not win.act_stop.isEnabled())
            check("queue_folders", all((Path(j["work_dir"]) / "hydro" / "hull_params.json").exists() for j in win.queue.jobs))
            check("queue_alert", len(win.notifier.history) == n_alerts + 1 and win.notifier.history[-1]["title"] == "Run queue finished")
            check("queue_table", win.p_solve.q_table.item(1, 3).text().startswith("finished") and "dry run" in win.p_solve.q_table.item(0, 4).text())
            check("queue_file", Path(os.environ["HULLRES_QUEUE_FILE"]).exists())
            grab("14_queue")
            # the report cover: a field of the Results page is the value of the project
            e = win.p_res.cover_fields["project_number"]
            e.setText("P-2026-041")
            e.editingFinished.emit()
            check("cover_field", prj.cfg["report"].get("project_number"))
            e.setText("")
            e.editingFinished.emit()
            check("cover_field_cleared", prj.cfg["report"].get("project_number"))
            # project save / open --------------------------------------------------------------------
            p = prj.save(work_dir / "project_gui.yaml")
            with open(p, encoding="utf-8") as fh:
                saved = yaml.safe_load(fh)
            check("saved_bois", [b["shape"] for b in saved["domain"]["bois"]])
            check("saved_types", saved["boundaries"]["types"])
            check("saved_groups", sorted(saved["boundaries"]["hull_face_groups"]))
            check("saved_draft", round(saved["waterline"]["draft"], 4))
            check("saved_sweep", saved["sweep"]["speeds"])
            check("saved_propeller", saved["propeller"]["enabled"])
            check("dirty_after_save", prj.dirty)
            win.new_project()
            pump(0.2)
            check("new_hull_none", prj.hull is None)
            win.open_project_file(str(p))
            pump(0.5)
            check("reopened_hull", prj.hull is not None and round(prj.draft, 4))
            check("reopened_sweep", [round(v, 3) for v in prj.sweep_speeds()])
            check("recent", str(p) in prj.recent())
        except Exception:
            import traceback

            traceback.print_exc()
            failures.append("exception")
        finally:
            win.close()
            app.quit()

    QtCore.QTimer.singleShot(500, run)
    try:
        app.exec()
    finally:
        prj.cleanup()
        if cleanup_out:
            shutil.rmtree(OUT, ignore_errors=True)
    print("CHECK failures", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
