"""Pipeline execution, stop/terminate handling, study parallel pool, run queue, and report dispatch."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import List, Optional

import yaml

os.environ.setdefault("QT_API", "pyside6")
from qtpy import QtCore, QtGui, QtWidgets  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402

from hullres import progress  # noqa: E402
from hullres import runqueue as rq  # noqa: E402

from .nav import PAGES  # noqa: E402


class RunControllerMixin:
    """Pipeline worker orchestration, setup locking, parallel studies, run queue, and report building."""

    def _lock_setup(self, on: bool) -> None:
        """Lock geometry, waterline, domain, BOIs, boundaries, and mesh while a run is active."""
        was = getattr(self, "_locked", False)
        self._locked = bool(on)
        text = (
            "A run is going: the geometry, the waterline, the domain, the refinement boxes, the boundaries and the mesh are locked "
            "until it ends. Use Stop… or Terminate… to change the set-up."
        )
        for p in (self.p_quick, self.p_geo, self.p_wl, self.p_dom, self.p_bnd, self.p_mesh):
            p.set_locked(on, text)
        self.viewport.set_locked(on, self.prj.z_wl if self.prj.full is not None else None)
        self.p_res.flow_card.set_run_active(on)
        if on and not was:
            self.log("set-up locked while the run is going (geometry, waterline, domain, boxes, boundaries, mesh)")

    def _ask_sweep_mesh(self, stages: List[str]) -> Optional[List[str]]:
        """Before a sweep: remesh for the highest speed, or go on with the mesh that is there?"""
        from ..dialogs import sweep_mesh_choice

        full = ["hydro", "check", "geometry", "mesh", "sweep", "report"]
        tail = [s for s in stages if s not in ("hydro", "check", "geometry", "mesh")]
        ch = sweep_mesh_choice(self.prj.sweep_speeds(), self.prj.speed_ms, self._work_dir())
        self._sweep_choice = ch
        if not ch["n"]:
            return stages
        if not ch["has_mesh"]:
            self.log(f"speed sweep: no mesh yet, meshing for the highest speed ({ch['v_top']:.4g} m/s)")
            return full
        if not self.interactive or self.act_dry.isChecked():
            return stages
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Question)
        box.setWindowTitle("Speed sweep: which mesh?")
        box.setText(ch["text"])
        box.setInformativeText(ch["detail"])
        remesh = box.addButton(f"Remesh for {ch['v_top']:.4g} m/s", QtWidgets.QMessageBox.AcceptRole)
        keep = box.addButton("Use the current mesh", QtWidgets.QMessageBox.ActionRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(keep if ch["recommend"] == "keep" else remesh)
        box.exec()
        if box.clickedButton() is remesh:
            self.log(f"speed sweep: remeshing for the highest speed ({ch['v_top']:.4g} m/s)")
            return full
        if box.clickedButton() is keep:
            self.log("speed sweep: on the current mesh" + (f" (sized for {float(ch['sized_for']):.4g} m/s)" if ch["sized_for"] else ""))
            return tail
        return None

    def _study_base_cfg(self) -> dict:
        import run_hull_resistance as pipe

        return pipe.resolve_config_paths(self.prj.to_cfg(), self.prj.base_dir)

    def _study_run(self) -> None:
        self.p_solve.show_queue(self.queue)
        if self.worker is not None and self.worker.isRunning():
            self.log("the study's designs wait in the run queue" + ("" if getattr(self, "_queue_active", False) else ": start the queue (Solve page) when the current run has ended"))
            return
        self.start_queue()

    def _set_run_buttons(self, running: bool) -> None:
        for name in ("act_run", "act_hydro", "act_dry", "act_open"):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setEnabled(not running)
        for name in ("act_stop", "act_term"):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setEnabled(bool(running))

    def _study_parallel(self, ids: list, n: int) -> None:
        """Run a study's designs ``n`` at a time via CLI subprocess pool."""
        if getattr(self, "_pool", None) is not None or (self.worker is not None and self.worker.isRunning()) or getattr(self, "_queue_active", False):
            self.log("designs at once: a run is going; the study's designs wait in the run queue")
            return
        from hullres import parallel

        self._pool = parallel.Pool(self.queue, n, log=self.log)
        self._pool.add(ids)
        self._pool_terminating, self._pool_discard = False, []
        self._lock_setup(True)
        RunControllerMixin._set_run_buttons(self, True)
        p_solve = getattr(self, "p_solve", None)
        if p_solve is not None and hasattr(p_solve, "set_running"):
            p_solve.set_running(True)
        self.log(f"designs at once: {len(ids)} designs, {n} at a time, {parallel.split_cores(self._study_base_cfg(), n)['solver']} solver cores each (each takes a Fluent licence)")
        self._pool_timer = QtCore.QTimer(self)
        self._pool_timer.timeout.connect(self._pool_tick)
        self._pool_timer.start(2000)
        QtCore.QTimer.singleShot(0, self._pool_tick)

    def _pool_tick(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is None:
            return
        alive = pool.poll()
        self.p_solve.show_queue(self.queue)
        if self.p_study.isVisible():
            QtCore.QTimer.singleShot(0, self.p_study.refresh)
        if alive:
            self.stage_lab.setText(("AT ONCE · " + pool.describe()).upper()[:120])
            return
        self._pool_timer.stop()
        self._pool = None
        for d in getattr(self, "_pool_discard", None) or []:
            from hullres import parallel

            line = parallel.discard_partial(d["work"], d["solver_dir"], d["started"])
            self.log(f"designs at once: {d['label']}: " + (line or "no solver folder yet: nothing to remove"))
        terminated = getattr(self, "_pool_terminating", False)
        self._pool_terminating, self._pool_discard = False, []
        self._lock_setup(False)
        RunControllerMixin._set_run_buttons(self, False)
        p_solve = getattr(self, "p_solve", None)
        if p_solve is not None and hasattr(p_solve, "set_running"):
            p_solve.set_running(False)
        self.log("designs at once: every design has ended · " + self.queue.describe())
        self.stage_lab.setText("DESIGNS AT ONCE TERMINATED" if terminated else "DESIGNS AT ONCE ENDED")
        self.p_runs.refresh()

    def _study_load(self, text: str) -> None:
        if self._refuse_while_running("loading a design into the pages"):
            return
        self._open_config_text(text)

    def _refuse_while_running(self, what: str) -> bool:
        if not getattr(self, "_locked", False):
            return False
        self.log(f"a run is going: {what} is not possible until it ends (Stop… or Terminate… first)")
        if self.interactive:
            QtWidgets.QMessageBox.information(
                self, "A run is going",
                f"A run is going, so {what} is not possible now.\n\nThe set-up is locked until the run ends. Use Stop… or Terminate… first.",
            )
        return True

    def run_all(self) -> None:
        import run_hull_resistance as pipe

        self.run_stages(pipe.default_stages(self.prj.to_cfg()))

    def run_stages(self, stages: List[str]) -> None:
        from .. import app as _app_mod

        if self.worker is not None and self.worker.isRunning():
            self.log("a run is already in progress")
            return
        rw = getattr(self, "_report_worker", None)
        if rw is not None and rw.isRunning():
            self.log("the reports are being built: start the run when they are written")
            return
        if self.prj.hull is None:
            self.log("load a hull first")
            return
        stages = list(stages)
        if "sweep" in stages:
            stages = self._ask_sweep_mesh(stages)
            if stages is None:
                self.log("speed sweep cancelled")
                return
        cont = "continue" in stages
        if cont:
            rs = self._restart()
            if rs is None or rs.get("blocked"):
                why = "there is no saved solve in the output folder yet (run the solver first)" if rs is None else rs["blocked"]
                self.log(f"the solve cannot be continued: {why}")
                if self.interactive:
                    QtWidgets.QMessageBox.information(self, "Continue the solve", f"The solve cannot be continued: {why}.")
                self.p_solve.set_continue(rs)
                return
        if "check" in stages or "hydro" in stages:
            rep = self.p_chk.run_setup()
            if rep is not None and rep.worst == "fail":
                fails = "\n".join(f"• {c.name}: {c.detail}" + (f"\n   → {c.fix}" if c.fix else "") for c in rep.checks if c.status == "fail")
                self.log("set-up checks FAILED:\n" + fails)
                if self.interactive:
                    r = QtWidgets.QMessageBox.warning(self, "Set-up checks failed", f"The set-up checks found problems:\n\n{fails}\n\nRun anyway?", QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
                    if r != QtWidgets.QMessageBox.Yes:
                        self.nav.setCurrentRow(PAGES.index("Checks"))
                        return
        dry = self.act_dry.isChecked()
        work = self._work_dir()
        if not dry and self.interactive and not cont and any(st in _app_mod.FLUENT_STAGES for st in stages) and _app_mod.RunDialog.should_ask():
            dlg = _app_mod.RunDialog(self, self.prj, stages, work)
            if not dlg.exec():
                self.log("run cancelled")
                return
            dlg.apply()
            iterations = dlg.iterations
            work = self._work_dir()
            self.p_res.set_work_dir(work)
            self.p_solve.refresh("config")
        else:
            iterations = None
        try:
            work.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.log(f"the output folder cannot be used: {work} ({exc})")
            if self.interactive:
                QtWidgets.QMessageBox.critical(self, "Output folder", f"The output folder cannot be used:\n{work}\n{exc}\n\nChoose another one (Project → Output folder…).")
            return
        if cont:
            iterations = int(self.p_solve.cont_iters.value())
            self.log(f"continuing the solve from {rs['label']} for {iterations} more iterations")
        self._start_worker(self.prj.to_cfg(), stages, work, iterations, dry)

    def _start_worker(self, cfg: dict, stages: List[str], work: Path, iterations: Optional[int], dry: bool, what: str = "") -> None:
        from .. import app as _app_mod

        sc = cfg.get("solver", {}) or {}
        self._active_work = Path(work)
        self.log(
            f"{what}running {', '.join(stages)} ({'dry run' if dry else 'Ansys'}) · work {work}"
            + ("" if dry else f" · solver {sc.get('processor_count')} cores, meshing {(cfg.get('mesh') or {}).get('processor_count')} cores, "
               f"{sc.get('iterations')} iterations, stop policy {((sc.get('convergence') or {}).get('stop_on') or 'none')}")
        )
        self.worker = _app_mod.PipelineWorker(cfg, self.prj.root, stages, dry_run=dry, iterations=iterations, base=self.prj.base_dir)
        self.worker.line.connect(self.console.appendPlainText)
        self.worker.terminated.connect(lambda n: self.log(f"terminate: {n} Fluent session(s) killed" if n else "terminate: no Fluent session was running yet; one that starts now is killed at once"))
        self.worker.stage_started.connect(lambda st: self.stage_lab.setText(f"STAGE {st.upper()} RUNNING"))
        self.worker.stage_done.connect(self._stage_done)
        self.worker.progress.connect(self._on_progress)
        self.worker.stopped.connect(self._run_stopped)
        self.worker.finished_ok.connect(self._run_finished)
        self.worker.failed.connect(self._run_failed)
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.conv_lab.setText("")
        self._narr_last = None
        self._done = 0
        self._discard_after_terminate = False
        self._pending_stop = ""
        self._close_pending = False
        self._run_started_at = time.time()
        self.p_solve.set_running(True, work)
        self._lock_setup(True)
        RunControllerMixin._set_run_buttons(self, True)
        self.worker.start()

    def _on_progress(self, d: dict) -> None:
        try:
            self.progress.setValue(int(round(1000 * float(d.get("fraction") or 0.0))))
            self.progress.setFormat(f"{float(d.get('percent') or 0.0):.0f} %")
            summary = str(d.get("summary") or "")
            if summary:
                self.stage_lab.setText((getattr(self, "_pending_stop", "") + summary).upper()[:120])
            conv = d.get("convergence") or {}
            if conv:
                num, eng = conv.get("numerical") or {}, conv.get("engineering") or {}
                self.conv_lab.setText(f"NUM {'✓' if num.get('converged') else '…'}  ENG {'✓' if eng.get('converged') else '…'}")
                self._narrate(conv, d)
            self.p_solve.update_progress(d)
        except Exception as exc:
            self.console.appendPlainText(f"[gui] progress display: {exc}")

    def _narrate(self, conv: dict, d: dict) -> None:
        num, eng = conv.get("numerical") or {}, conv.get("engineering") or {}
        marks = (bool(num.get("converged")), bool(eng.get("converged")))
        it, n = d.get("iteration"), d.get("iterations")
        tenth = int(10 * int(it) / int(n)) if it and n else None
        last = getattr(self, "_narr_last", None)
        if last is not None and last == (marks, tenth):
            return
        first = last is None
        self._narr_last = (marks, tenth)
        if conv.get("narrative") and not (first and not any(marks)):
            self.console.appendPlainText(f"{time.strftime('%H:%M:%S')}  [checks] iteration {it}: " + " ".join(conv["narrative"]))

    def stop_run(self) -> None:
        from .. import app as _app_mod

        pool = getattr(self, "_pool", None)
        if pool is not None:
            mode = "stage"
            if self.interactive:
                dlg = _app_mod.StopDialog(self, "stop", {"summary": pool.describe()})
                if not dlg.exec():
                    return
                mode = dlg.mode()
            n = pool.request_stop(mode)
            self.log(f"designs at once: {n} running design(s) asked to stop ({mode}); the waiting ones stay in the queue")
            self.stage_lab.setText(f"STOPPING ({str(mode).upper()}) …")
            return
        if self.worker is None or not self.worker.isRunning():
            self.log("nothing is running")
            return
        if not self.interactive:
            self.worker.request_stop("stage")
            self.log("stop requested; the current stage finishes first")
            return
        snap = progress.snapshot() or {}
        dlg = _app_mod.StopDialog(self, "stop", snap)
        if not dlg.exec():
            return
        mode = dlg.mode()
        self.worker.request_stop(mode)
        stage = str(snap.get("stage") or "")
        if stage and stage not in ("solve", "sweep", "refine", "sequence", "post", "report"):
            self.log(f"stop requested: the {stage} stage finishes, then the run ends; nothing has been solved yet, so there is nothing to save or discard")
        else:
            self.log({
                "save": "stop requested: the solve ends at the next iteration block, the current state is written, post-processed and reported "
                        "(a stop before the first iteration keeps nothing: nothing has been computed)",
                "discard": "stop requested: the solve ends at the next iteration block and the state is discarded",
                "stage": "stop requested; the current stage finishes first",
            }.get(mode, f"stop requested ({mode})"))
        self._pending_stop = f"STOPPING ({mode.upper()}) · "
        self.stage_lab.setText(f"STOPPING ({mode.upper()}) …")

    def terminate_run(self) -> None:
        from .. import app as _app_mod

        pool = getattr(self, "_pool", None)
        if pool is not None:
            if getattr(self, "_pool_terminating", False):
                self.log("terminate already requested; waiting for the designs to end")
                return
            keep = True
            if self.interactive:
                dlg = _app_mod.StopDialog(self, "terminate", {"summary": pool.describe()})
                if not dlg.exec():
                    return
                keep = dlg.mode() != "terminate_discard"
            from hullres import parallel

            designs = pool.terminate()
            self._pool_terminating = True
            self._pool_discard = [] if keep else designs
            threading.Thread(target=parallel.kill_trees, args=(designs,), name="designs-terminate", daemon=True).start()
            self.log(
                f"designs at once: terminate requested: {len(designs)} running design(s) and their Fluent sessions are being ended; "
                f"the waiting ones stay in the queue; files on disk are {'kept' if keep else 'deleted when the designs have ended'}"
            )
            self.stage_lab.setText("TERMINATING …")
            return
        if self.worker is None or not self.worker.isRunning():
            self.log("nothing is running")
            return
        if self.worker.terminating:
            self.log("terminate already requested; waiting for the run to end")
            return
        keep = True
        if self.interactive:
            dlg = _app_mod.StopDialog(self, "terminate", progress.snapshot())
            if not dlg.exec():
                return
            keep = dlg.mode() != "terminate_discard"
        self._discard_after_terminate = not keep
        snap = progress.snapshot()
        in_solve = snap.get("stage") in ("solve", "sweep", "refine", "sequence") and bool(snap.get("solver_dir"))
        self._solver_dir_at_terminate = snap.get("solver_dir") if in_solve else None
        self.worker.terminate(keep_files=keep)
        self.log(f"terminate requested: the Fluent sessions are being killed; files on disk are {'kept' if keep else 'deleted when the worker has ended'}")
        self._pending_stop = "TERMINATING · "
        self.stage_lab.setText("TERMINATING …")

    def _run_stopped(self, mode: str) -> None:
        self.log(f"run ended by the user ({mode})")
        if mode == "terminate_discard" or self._discard_after_terminate:
            from hullres import parallel

            line = parallel.discard_partial(self._active_work or self._work_dir(), getattr(self, "_solver_dir_at_terminate", None), getattr(self, "_run_started_at", None))
            if line:
                self.log(line)
            self._discard_after_terminate = False

    def _stage_done(self, st: str) -> None:
        self._done += 1
        self.progress.setValue(self._done)
        if self._job is not None:
            if st in ("post", "sweep", "refine", "sequence"):
                self.p_runs.refresh()
            return
        work = self._work_dir()
        if st == "hydro":
            p = work / "hydro" / "hull_params.json"
            if p.exists():
                self.prj.params = json.loads(p.read_text(encoding="utf-8"))
                self.log(f"hull_params.json written ({p})")
                self.p_mesh.refresh("mesh")
        elif st == "check":
            p = work / "checks" / "setup_checks.json"
            if p.exists():
                from hullres import checks as chk

                rep = chk.Report([chk.Check(**c) for c in json.loads(p.read_text(encoding="utf-8"))])
                self.p_chk.report = rep
                self.p_chk._fill(rep)
        elif st == "mesh":
            self.p_mesh.show_mesh_manifest(work / "mesh" / "mesh_manifest.json")
            w = self.worker
            if w is not None and not w.dry_run:
                self.p_mesh.set_mesh_view("The mesh is ready: 'Show the mesh' draws it in the 3-D view.", False)
                if not any(s in w.stages for s in ("solve", "sweep", "refine", "sequence")) and PAGES[self.nav.currentRow()] == "Mesh":
                    QtCore.QTimer.singleShot(0, lambda: self._show_mesh(self.p_mesh.mesh_groups()))
        elif st in ("post", "sweep", "refine", "sequence"):
            self.p_res.set_work_dir(work)
            self.p_runs.refresh()
            if self.p_quick.isVisible():
                fn = getattr(self.p_quick, "refresh_results_if_new", None) or getattr(self.p_quick, "_refresh_results_if_new")
                QtCore.QTimer.singleShot(0, fn)
        elif st == "report":
            fn = getattr(self.p_res, "refresh_reports", None) or getattr(self.p_res, "_refresh_pdf")
            fn()

    def _run_done(self, *, more: bool = False) -> None:
        p_solve = getattr(self, "p_solve", None)
        if p_solve is not None and hasattr(p_solve, "set_running"):
            p_solve.set_running(False)
        if not more:
            self._lock_setup(False)
            RunControllerMixin._set_run_buttons(self, False)
            prog = getattr(self, "progress", None)
            if prog is not None:
                prog.setValue(0)
                prog.setVisible(False)

    def _run_finished(self, state: dict) -> None:
        job, self._job = self._job, None
        more = False
        if job is not None:
            more = self._job_ended(job, rq.STOPPED if state.get("stopped_by_user") else rq.DONE)
        RunControllerMixin._run_done(self, more=more)
        self._pending_stop = ""
        self.log("pipeline finished · " + ", ".join(f"{k}={v}" for k, v in state.items() if not str(k).startswith("_")))
        mode = str(state.get("stopped_by_user") or "")
        ss = state.get("study_stopped") or {}
        if state.get("stopped_before_first_iteration"):
            self.stage_lab.setText("STOPPED BEFORE THE FIRST ITERATION · NOTHING KEPT")
        elif ss:
            what, one, many = {"sweep": ("SWEEP", "SPEED", "SPEEDS"), "sequence": ("MESH SEQUENCE", "MESH", "MESHES")}.get(
                str(ss.get("stage")), ("REFINEMENT STUDY", "LEVEL", "LEVELS")
            )
            self.stage_lab.setText(
                f"STOPPED · {what} ENDED AFTER {ss.get('kept', 0)} OF {ss.get('of', '?')} {many}"
                + (f" · {one} {ss.get('point') or ss.get('level')} DISCARDED" if ss.get("discarded") else "")
            )
        elif state.get("stopped_before_stage"):
            st = str(state["stopped_before_stage"])
            self.stage_lab.setText(
                f"STOPPED BEFORE THE {st.upper()} STAGE · "
                + ("NOTHING SOLVED, " if st in ("solve", "sweep", "refine", "sequence") else "")
                + "THE FINISHED STAGES ARE KEPT"
            )
        elif mode.startswith("terminate"):
            self.stage_lab.setText("TERMINATED (" + ("FILES KEPT" if mode == "terminate_keep" else "PARTIAL OUTPUTS DELETED") + ")")
        elif mode:
            self.stage_lab.setText(f"STOPPED ({mode.upper()})")
        elif state.get("report_errors"):
            self.stage_lab.setText("FINISHED · REPORT NOT WRITTEN (A FILE IS OPEN; SEE THE LOG)")
        elif state.get("converged_early"):
            self.stage_lab.setText("FINISHED · CONVERGENCE POLICY ENDED THE SOLVE EARLY")
        else:
            self.stage_lab.setText("PIPELINE FINISHED")
        self.p_res.set_work_dir(self._work_dir())
        self.p_runs.refresh()
        self._refresh_continue()
        if job is None:
            self._alert_run_end(state)
        elif more:
            QtCore.QTimer.singleShot(0, self._queue_next)
            return
        else:
            self._queue_finished()
        if getattr(self, "_close_pending", False):
            if self.interactive and (state.get("stopped_before_first_iteration") or state.get("stopped_before_stage")):
                st = state.get("stopped_before_stage")
                QtWidgets.QMessageBox.information(
                    self, "Run stopped",
                    (f"The run stopped before the {st} stage: nothing was solved." if st else
                     "The run stopped before the first iteration: nothing of the solve was computed, so nothing of it is kept.")
                    + " The stages that finished before it are kept.",
                )
            self.close()

    def _run_failed(self, msg: str) -> None:
        job, self._job = self._job, None
        more = False
        if job is not None:
            more = self._job_ended(job, rq.FAILED, error=msg)
        RunControllerMixin._run_done(self, more=more)
        self._pending_stop = ""
        self.console.appendPlainText(msg)
        self.log("pipeline failed; see the console")
        self.stage_lab.setText("PIPELINE FAILED")
        self._refresh_continue()
        last = next((ln.strip() for ln in reversed(str(msg).splitlines()) if ln.strip()), "see the console")
        if job is None:
            self.notifier.notify("Run failed", f"{self.prj.project_name}: {last}"[:240], "error")
        elif more:
            QtCore.QTimer.singleShot(0, self._queue_next)
            return
        else:
            self._queue_finished()
        if getattr(self, "_close_pending", False):
            self.close()

    def _restart(self) -> Optional[dict]:
        from hullres.solver_pyfluent import find_restart

        work = self._work_dir()
        mesh = None
        try:
            mesh = json.loads((work / "pipeline_state.json").read_text(encoding="utf-8")).get("mesh_file")
        except Exception:
            pass
        try:
            return find_restart(work / "solver", mesh)
        except Exception as exc:
            self.console.appendPlainText(f"[gui] saved state of the solve not read: {exc}")
            return None

    def _refresh_continue(self) -> None:
        self.p_solve.set_continue(self._restart())

    def _alerts_changed(self, on: bool, sound: bool) -> None:
        self.notifier.enabled, self.notifier.sound = bool(on), bool(sound)
        self.p_solve.set_alerts(on, sound)

    def _alert_run_end(self, state: dict) -> None:
        from .. import app as _app_mod

        w = self.worker
        took = time.time() - float(getattr(self, "_run_started_at", time.time()))
        heavy = w is not None and not w.dry_run and any(s in _app_mod.FLUENT_STAGES + ("continue",) for s in w.stages)
        if not heavy and took < 60.0:
            return
        kind = "sweep" if (w is not None and "sweep" in w.stages) else ("refine" if (w is not None and "refine" in w.stages) else "single")
        what = rq.summary_from_folder(self._active_work or self._work_dir(), kind)
        stopped = bool(state.get("stopped_by_user"))
        title = "Run stopped" if stopped else ("Run finished, the report was not written" if state.get("report_errors") else "Run finished")
        self.notifier.notify(
            title, f"{self.prj.project_name}: " + (what or self.stage_lab.text().capitalize() or "see the Results page"),
            "warning" if stopped or state.get("report_errors") else "info",
        )

    def _queue_action(self, what: str) -> None:
        q = self.queue
        jid = self.p_solve.selected_job()
        if what == "add":
            self.queue_add(str(self.p_solve.q_kind.currentData()), self.p_solve.q_name.text())
        elif what == "start":
            self.start_queue()
        elif what in ("remove", "requeue") and jid is not None:
            j = q.get(jid)
            if j is not None and j["state"] == rq.RUNNING:
                self.log("the running entry cannot be changed: use Stop… first")
            elif what == "remove":
                q.remove(jid)
                self.log(f"queue: entry {j['label']!r} removed (its files stay in {j['work_dir']})")
            else:
                q.requeue(jid)
        elif what == "clear":
            n = q.clear(finished_only=True)
            self.log(f"queue: {n} ended entr{'y' if n == 1 else 'ies'} taken out of the list")
        elif what == "open" and jid is not None:
            w = Path(q.get(jid)["work_dir"])
            w.mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(w)))
        elif what == "load" and jid is not None:
            if self._refuse_while_running("loading a queue entry into the pages"):
                return
            self._open_config_text(yaml.safe_dump(q.get(jid)["cfg"], sort_keys=False))
        elif jid is None and what in ("remove", "requeue", "open", "load"):
            self.log("select an entry of the queue first")
        self.p_solve.show_queue(q)

    def queue_add(self, kind: str = "single", label: str = "") -> Optional[dict]:
        if self.prj.hull is None:
            self.log("load a hull first")
            return None
        import run_hull_resistance as pipe

        cfg = pipe.resolve_config_paths(self.prj.to_cfg(), self.prj.base_dir)
        work = self._work_dir()
        cfg["work_dir"] = str(work)
        if not str(label).strip():
            speeds = self.prj.sweep_speeds() if kind == "sweep" else []
            label = (
                f"{self.prj.project_name} T {self.prj.draft:.3g} m "
                + (f"{min(speeds):.3g}-{max(speeds):.3g} m/s sweep" if speeds else ("refinement study" if kind == "refine" else f"{self.prj.speed_ms:.3g} m/s" + (" mesh sequence" if kind == "sequence" else "")))
            )
        job = self.queue.add(cfg, kind, label, root=rq.queue_root(work))
        self.p_solve.q_name.clear()
        self.p_solve.show_queue(self.queue)
        self.log(f"queue: added {job['label']!r} ({rq.KINDS[kind][1].lower()}) · outputs go to {job['work_dir']}")
        return job

    def start_queue(self) -> bool:
        if self.worker is not None and self.worker.isRunning():
            self.log("a run is already in progress: the queue can start when it has ended")
            return False
        rw = getattr(self, "_report_worker", None)
        if rw is not None and rw.isRunning():
            self.log("the reports are being built: start the queue when they are written")
            return False
        if self.queue.next_pending() is None:
            self.log("the queue has no waiting entry: add the set-up first")
            return False
        self._queue_active, self._queue_halt = True, False
        self.log(f"queue started: {self.queue.describe()}")
        self._queue_next()
        return True

    def _queue_next(self) -> None:
        if not self._queue_active:
            return
        if self.worker is not None and self.worker.isRunning():
            QtCore.QTimer.singleShot(200, self._queue_next)
            return
        job = self.queue.next_pending()
        if job is None or self._queue_halt or getattr(self, "_close_pending", False):
            self._queue_finished()
            return
        self.queue.start(job["id"])
        self._job = job
        self.p_solve.show_queue(self.queue)
        n_left = self.queue.counts()[rq.PENDING]
        self._start_worker(job["cfg"], list(job["stages"]), Path(job["work_dir"]), None, self.act_dry.isChecked(), what=f"queue entry {job['label']!r} ({n_left} more waiting): ")

    def _job_ended(self, job: dict, how: str, error: str = "") -> bool:
        summary = rq.summary_from_folder(job["work_dir"], job["kind"])
        w = self.worker
        if how == rq.DONE and not summary and w is not None and w.dry_run:
            summary = "dry run: the plan was printed, nothing was solved"
        if how == rq.STOPPED:
            summary = "stopped by the user" + (f"; kept: {summary}" if summary else "")
            self._queue_halt = True
        self.queue.finish(job["id"], how, summary, error)
        self.p_solve.show_queue(self.queue)
        self.p_runs.refresh()
        if self.p_study.isVisible():
            QtCore.QTimer.singleShot(0, self.p_study.refresh)
        self.log(f"queue: entry {job['label']!r} {rq.STATE_WORDS[how]}" + (f" · {summary}" if summary else ""))
        return self._queue_active and not self._queue_halt and not getattr(self, "_close_pending", False) and self.queue.next_pending() is not None

    def _queue_finished(self) -> None:
        if not self._queue_active:
            return
        self._queue_active = False
        text = self.queue.describe()
        c = self.queue.counts()
        self.log("queue ended: " + text)
        self.stage_lab.setText(("QUEUE ENDED · " + text).upper()[:120])
        RunControllerMixin._run_done(self, more=False)
        self.p_solve.show_queue(self.queue)
        self.p_res.set_work_dir(self._work_dir())
        self.p_runs.refresh()
        self.notifier.notify("Run queue stopped" if self._queue_halt else "Run queue finished", text[:1].upper() + text[1:] + ".", "warning" if (c[rq.FAILED] or self._queue_halt) else "info")

    def build_report(self) -> Optional[Path]:
        from .. import app as _app_mod

        work = self._work_dir()
        if not work.exists():
            self.log("nothing to report yet: run the pipeline first")
            return None
        if self.worker is not None and self.worker.isRunning():
            self.log("a run is writing to this folder: build the reports when it has finished (its report stage writes them too)")
            return None
        cfg = self.prj.to_cfg()
        rcfg = cfg.get("report", {}) or {}
        want_pdf, want_html = bool(rcfg.get("pdf", True)), bool(rcfg.get("html", True))
        if not want_pdf and not want_html and not bool(rcfg.get("pptx", True)):
            self.log("every report format is switched off on the Results page")
            return None
        checks = None
        p = work / "checks" / "setup_checks.json"
        if p.exists():
            checks = json.loads(p.read_text(encoding="utf-8"))
        if self.interactive:
            rw = getattr(self, "_report_worker", None)
            if rw is not None and rw.isRunning():
                self.log("the reports are being built")
                return None
            self._report_worker = _app_mod.ReportWorker(cfg, work, checks, want_pdf, want_html, self)
            self._report_worker.done.connect(self._report_worker_done)
            self._report_worker.finished.connect(self._report_thread_finished)
            self.log("building the reports …")
            self._report_worker.start()
            return None
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pdf, html_, msgs = _app_mod.build_reports(cfg, work, checks, want_pdf, want_html)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._reports_written(cfg, work, pdf, html_, msgs)
        return pdf or html_

    def _report_thread_finished(self) -> None:
        if getattr(self, "_close_after_reports", False):
            self._close_after_reports = False
            QtCore.QTimer.singleShot(0, self.close)

    def _report_worker_done(self, pdf, html_, msgs) -> None:
        cfg, work = self._report_worker._args[0], self._report_worker._args[1]
        self._reports_written(cfg, work, pdf, html_, msgs)

    def _reports_written(self, cfg: dict, work: Path, pdf, html_, msgs) -> None:
        for m in msgs:
            self.log(m)
        try:
            import run_hull_resistance as pipe
            from hullres.report_pptx import deck_path

            deck = deck_path(cfg, work) if bool((cfg.get("report") or {}).get("pptx", True)) else None
            written = {k: str(v) for k, v in (("report_pdf", pdf), ("report_html", html_), ("report_pptx", deck)) if v}
            pipe.record_reports(cfg, pipe.load_state(work), written)
        except Exception as exc:
            self.log(f"run database not updated with the report paths: {exc}")
        fn = getattr(self.p_res, "refresh_reports", None) or getattr(self.p_res, "_refresh_pdf")
        fn()
