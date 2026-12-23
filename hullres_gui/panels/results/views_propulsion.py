"""Theory comparison, 2-D/layout views, stability/moments, and propeller design mixin for ResultsPanel."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from hullres import naval_arch as na
from hullres import sanity as sanity_mod

from ... import theme
from ..mesh import _load_json
from ...widgets import ColumnFitter, set_pill, set_silent
from .summary import _breakable

class ResultsViewsPropulsionMixin:
    """Mixin providing theory tables, geometry views/layouts, stability moments, and propeller design actions."""

    # -- theory and CFD side by side (hullres.theory) ------------------------------------------
    def _refresh_theory(self) -> None:
        groups = []
        if self.work and (self.work / "post" / "resistance_results.json").is_file():
            from hullres import theory

            tj = self.work / "post" / "theory.json"
            # the results it is made from: a recompute or a new design data after the run changes them
            src = [self.work / "post" / n for n in ("resistance_results.json", "powering.json", "propeller_design.json")]
            src.append(self.work / "sweep" / "sweep_results.json")
            newest = max((f.stat().st_mtime for f in src if f.is_file()), default=0.0)
            try:
                if tj.is_file() and tj.stat().st_mtime >= newest:
                    groups = json.loads(tj.read_text(encoding="utf-8")).get("groups") or []
                else:
                    groups = theory.collect(self.work)
                    try:
                        tj.write_text(json.dumps({"groups": groups}, indent=1, ensure_ascii=False), encoding="utf-8")
                    except OSError:
                        pass
            except Exception as exc:
                self.th_lab.setText(f"not made: {type(exc).__name__}: {exc}")
        self._th_groups = groups
        keep = self.th_group.currentText()
        self.th_group.blockSignals(True)
        try:
            self.th_group.clear()
            self.th_group.addItems(["All groups"] + [g["title"] for g in groups])
            self.th_group.setCurrentIndex(max(0, self.th_group.findText(keep)))
        finally:
            self.th_group.blockSignals(False)
        self._show_theory()

    def _show_theory(self) -> None:
        groups = self._th_groups
        if not groups:
            self.th_table.setRowCount(0)
            self.th_lab.setText("no results yet: the comparison is made from a post-processed run")
            return
        k = self.th_group.currentIndex()
        show = groups if k <= 0 else [groups[k - 1]]
        rows = []
        for g in show:
            if len(show) > 1:
                rows.append(("group", g))
            rows += [("row", r) for r in g.get("rows") or []]
        self.th_table.clearSpans()
        self.th_table.setRowCount(len(rows))
        bold = theme.body_font(13, bold=True)
        for i, (kind, x) in enumerate(rows):
            if kind == "group":
                it = QtWidgets.QTableWidgetItem(x["title"].upper())
                it.setFont(bold)
                it.setToolTip(x.get("intro") or "")
                it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                self.th_table.setItem(i, 0, it)
                for j in range(1, 5):
                    self.th_table.setItem(i, j, QtWidgets.QTableWidgetItem(""))
                self.th_table.setSpan(i, 0, 1, 5)
                continue
            for j, key in enumerate(("quantity", "theory", "cfd", "compare", "source")):
                it = QtWidgets.QTableWidgetItem(str(x.get(key) or ""))
                it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                if j == 0:
                    it.setFont(bold)
                self.th_table.setItem(i, j, it)
        intro = show[0].get("intro") if len(show) == 1 else "Each group's title row shows its introduction as a tooltip."
        self.th_lab.setText(_breakable(f"{intro}  ·  {self.work / 'post' / 'theory.json'}"))

    # -- results on the geometry; centre of gravity, stability and moments ----------------
    def _views(self) -> dict:
        if not self.work:
            return {}
        res = self._results() or {}
        if res and not res.get("cfd_views"):
            return {}                               # the views on disk are not from the latest post-processing
        try:
            from hullres import cfd_views

            return cfd_views.available(self.work)
        except Exception:
            return {}

    def _refresh_views(self) -> None:
        from hullres import cfd_views

        views = self._views()
        cur = self.view_combo.currentData()
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        for key in cfd_views.ORDER:
            if key in views:
                self.view_combo.addItem(views[key].get("title", key), key)
        i = self.view_combo.findData(cur)
        self.view_combo.setCurrentIndex(i if i >= 0 else 0)
        self.view_combo.blockSignals(False)
        self._show_view()
        self._refresh_layouts(views)

    def _refresh_layouts(self, views: Optional[dict] = None) -> None:
        from hullres import layouts

        have = layouts.available(self.work, views if views is not None else self._views()) if self.work else []
        cur = self.layout_combo.currentData()
        self.layout_combo.blockSignals(True)
        self.layout_combo.clear()
        for key, ttl in have:
            self.layout_combo.addItem(ttl, key)
        i = self.layout_combo.findData(cur)
        self.layout_combo.setCurrentIndex(i if i >= 0 else 0)
        self.layout_combo.blockSignals(False)
        self._show_layout()

    def _layout_parts(self) -> list:
        from hullres import layouts

        key = self.layout_combo.currentData()
        return layouts.resolve(self.work, key, self._views()) if (key and self.work) else []

    def _show_layout(self) -> None:
        parts = self._layout_parts()
        for k, (img, cap) in enumerate(zip(self.layout_imgs, self.layout_caps)):
            p = parts[k] if k < len(parts) else None
            pm = QtGui.QPixmap(p["png"]) if p and p.get("png") else None
            if pm is None or pm.isNull():
                img._full_pm = None
                img.clear()
                if p:
                    cap.setText(f"{p['title']}: not in this run")
                else:
                    cap.setText("no layouts yet: they pair the pictures of the post stage with their charts" if k == 0 else "")
                continue
            self._fit_pixmap(img, pm)
            cap.setText(f"{p['title']}. {p.get('caption') or ''}".strip())

    def _open_layout(self) -> None:
        for p in self._layout_parts():
            if p.get("png"):
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(p["png"]))

    def _show_view(self) -> None:
        key = self.view_combo.currentData()
        v = self._views().get(key) if key else None
        if not v:
            self.view_img._full_pm = None
            self.view_img.clear()
            self.view_cap.setText("no views yet: the post stage draws them (post.cfd_views)")
            return
        pm = QtGui.QPixmap(v["png"])
        if pm.isNull():
            self.view_img._full_pm = None
            self.view_img.clear()
            self.view_cap.setText(_breakable(f"cannot read {v['png']}"))
            return
        self._fit_pixmap(self.view_img, pm)
        self.view_cap.setText(str(v.get("caption", "")))

    def _open_view(self) -> None:
        v = self._views().get(self.view_combo.currentData())
        if v:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(v["png"]))

    def _open_views_folder(self) -> None:
        if self.work and (self.work / "post" / "views").exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.work / "post" / "views")))

    def _refresh_stability_moments(self, res: Optional[dict]) -> None:
        res = res or {}
        stab = res.get("stability") or (self.prj.params or {}).get("stability")
        m, at = res.get("moments_cg"), res.get("attitude_estimate") or {}
        nan = float("nan")
        rows = []
        if stab:
            st, cg, gz = stab.get("static") or {}, stab.get("cg") or {}, stab.get("gz") or {}
            rows += [
                ("KG [m]", cg.get("kg") if cg.get("kg") is not None else "not given"),
                ("LCG [m, + fwd]", cg.get("lcg")),
                ("GM_T [m]", st.get("GM_T") if st.get("GM_T") is not None else "needs KG"),
                ("GM_L [m]", st.get("GM_L") if st.get("GM_L") is not None else "needs KG"),
                ("Trim at rest [deg, bow down +]", st.get("static_trim_deg")),
            ]
            mx = gz.get("max") or {}
            lab = "GZ" if gz.get("uses") == "GZ" else "KN (cross curve, KG not given)"
            if mx:
                rows.append(
                    (
                        f"Largest {lab}, still rising [m] at [deg]" if mx.get("at_end") else f"Maximum {lab} [m] at [deg]",
                        f"{mx['value']:.4g} at {mx['angle_deg']:.3g}",
                    )
                )
            if gz.get("deck_edge_immersion_deg") is not None:
                rows.append(("Deck edge immersed at [deg]", gz["deck_edge_immersion_deg"]))
            for w in st.get("warnings") or []:
                rows.append(("Check", w))
        if m:
            ref = m.get("reference") or "the CG"
            rows += [
                (f"Pitch moment about {ref} [N·m, bow up +]", m["M_hydrodynamic_about_cg"][1]),
                (f"Trimming moment about {ref} with the tow [N·m, bow up +]", m["M_trim_about_cg"]),
            ]
        if at and not sanity_mod.attitude_credible(res):
            rows.append(("Sinkage and trim of the free hull", "not shown: outside the physical sanity limits"))
        elif at:
            rows += [
                (
                    "Sinkage midship / FP / AP [mm, down +]",
                    f"{1e3 * at.get('sinkage_m', nan):.3g} / {1e3 * at.get('sinkage_fp_m', nan):.3g} / {1e3 * at.get('sinkage_ap_m', nan):.3g}",
                ),
                ("Trim of the free hull [deg, bow down +]", at.get("trim_deg")),
            ]
            if at.get("heel_deg") is not None:
                rows.append(("Heel of the free hull [deg, stbd down +]", at["heel_deg"]))
        self.stab_res_table.set_rows(
            [(k, float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in rows]
            if rows
            else [("Stability", "no data yet: run the hydro stage or the post stage")]
        )
        fig = ((stab or {}).get("figures") or {}).get("gz")
        cands = [Path(fig)] if fig else []
        if self.work:
            cands += [self.work / "post" / "stability_gz.png", self.work / "hydro" / "stability_gz.png"]
        path = next((c for c in cands if c.is_file()), None)
        pm = QtGui.QPixmap(str(path)) if path else QtGui.QPixmap()
        if pm.isNull():
            self.gz_img._full_pm = None
            self.gz_img.clear()
        else:
            self._fit_pixmap(self.gz_img, pm)

    # -- the propeller: the self-propulsion point and the design data -------------------------------------
    def _design_data(self) -> Optional[dict]:
        return _load_json(self.work / "post" / "propeller_design.json") if self.work else None

    def _refresh_propeller(self, res: Optional[dict]) -> None:
        def force(x):
            return f"{x / 1e3:.4g} kN" if abs(x) >= 1e4 else f"{x:.4g} N"

        def power(x):
            return f"{x / 1e3:.4g} kW" if abs(x) >= 1e4 else f"{x:.4g} W"

        rows = []
        pw = (res or {}).get("powering") or {}
        if pw.get("rpm") is not None:
            npw = int(pw.get("n_propellers") or 1)
            each = " each" if npw >= 2 else ""
            rows.append(
                (
                    "Self-propulsion point (CFD)",
                    (f"{npw} propellers · " if npw >= 2 else "")
                    + f"{pw['rpm']:.4g} rpm · T {force(pw['T'])}{each} · P_D {power(pw['P_D'])}"
                    + (" in total" if npw >= 2 else "")
                    + ("" if pw.get("settled") else " (not settled)"),
                )
            )
            rows.append(("Thrust deduction t · wake w_T", f"{pw['t']:.3f} · {pw['w_T']:.3f}"))
            sh = pw.get("ship") or {}
            if sh.get("P_DS"):
                rows.append(
                    (
                        "Ship's powering (ITTC-78)",
                        f"{sh['rpm']:.4g} rpm · P_D {power(sh['P_DS'])}"
                        + (" in total" if npw >= 2 else "")
                        + f" · w_TS {sh['w_TS']:.3f} · eta_D {sh['eta_D']:.3f}",
                    )
                )
        elif pw.get("not_computed"):
            rows.append(("Self-propulsion point (CFD)", "not computed: " + str(pw["not_computed"])[:160]))
        d = self._design_data()
        self.pd_cands.setRowCount(0)
        if d:
            b, f, rm, rq = d.get("basis") or {}, d.get("factors") or {}, d.get("room") or {}, d.get("required") or {}
            rows.append(
                (
                    "Designed for",
                    f"{b.get('at')}: V {b.get('V', float('nan')):.4g} m/s ({b.get('knots', float('nan')):.3g} kn), "
                    f"R_T {force(b.get('R_T', float('nan')))} ({b.get('R_T_source')})",
                )
            )
            rows.append(("Wake w · thrust deduction t", f"{f.get('w', float('nan')):.3f} · {f.get('t', float('nan')):.3f}: {f.get('source')}"))
            hp = f.get("holtrop") or {}
            if hp:
                rows.append(
                    (
                        "Holtrop 1982 (twin)" if int(hp.get("screws") or 1) >= 2 else "Holtrop 1984",
                        f"w {hp.get('w', float('nan')):.3f} · t {hp.get('t', float('nan')):.3f} · eta_R {hp.get('eta_R', float('nan')):.3f}"
                        + (f" (outside MAN's typical range: {', '.join(hp['outside_typical'])})" if hp.get("outside_typical") else ""),
                    )
                )
            nm = f.get("nominal") or {}
            if nm.get("w_n_model") is not None:
                rows.append(
                    (
                        "CFD nominal wake w_n",
                        f"{nm['w_n_model']:.3f} at the model" + (f", {nm['w_n_ship']:.3f} at the ship" if nm.get("w_n_ship") is not None else ""),
                    )
                )
            rows.append(("Room at the stern", f"D up to {rm.get('D', float('nan')):.4g} m (D/T {rm.get('D_over_T', float('nan')):.3f}): {rm.get('rule', '')}"))
            nd = int(d.get("n_propellers") or 1)
            if nd >= 2:
                rows.insert(0, ("Propellers", f"{nd}, twin screws: each carries 1/{nd} of the thrust; the powers are the total, then per shaft"))
            rows.append(
                (
                    "Thrust asked" + (" (each propeller)" if nd >= 2 else ""),
                    f"T {force(rq.get('T', float('nan')))} at V_A {rq.get('V_A', float('nan')):.4g} m/s, shaft {rq.get('h_shaft', float('nan')):.3g} m under the water",
                )
            )
            r = d.get("recommended")
            if r:
                rows.append(
                    (
                        "Brake power (MCR)",
                        f"P_B {power(r['P_B_W'])}; with the sea and engine margins {power(r['P_MCR_W'])}"
                        + (f" (per shaft {power(r['P_B_shaft_W'])}; {power(r['P_MCR_shaft_W'])})" if nd >= 2 and r.get("P_MCR_shaft_W") else ""),
                    )
                )
                self.pd_lab.setText(
                    (f"{nd} × " if nd >= 2 else "")
                    + f"B{r['Z']}-{100 * r['AE_A0']:.0f}: D {r['D']:.4g} m, P/D {r['P_D']:.3f}, {r['rpm']:.4g} rpm, "
                    f"eta_0 {r['eta_0']:.3f}, eta_D {r['eta_D']:.3f}, P_D {power(r['P_D_W'])}"
                    + (" in total" if nd >= 2 else "")
                    + ". "
                    + (r.get("why") or "")[:1].upper()
                    + (r.get("why") or "")[1:]
                    + "."
                    + (" The diameter: " + str((d.get("diameter_choice") or {}).get("why")) + "." if (d.get("diameter_choice") or {}).get("why") else "")
                    + (" " + str(d.get("rpm_note")) if d.get("rpm_note") else "")
                )
            else:
                self.pd_lab.setText(d.get("no_recommendation") or "No recommendation.")
            pool = (d.get("candidates_at_shaft_speed") or []) or (d.get("candidates") or [])
            self.pd_cands.setRowCount(len(pool))
            for i, c in enumerate(pool):
                bur = c.get("burrill") or {}
                cells = [
                    str(c.get("Z")),
                    f"{c.get('AE_A0', float('nan')):.2f}",
                    f"{c.get('P_D', float('nan')):.3f}" if c.get("P_D") else "—",
                    f"{c.get('rpm', float('nan')):.4g}" if c.get("rpm") else "—",
                    f"{c.get('eta_0', float('nan')):.3f}" if c.get("eta_0") else "—",
                    f"{c.get('eta_D', float('nan')):.3f}" if c.get("eta_D") else "—",
                    power(c["P_D_W"]) if c.get("P_D_W") else "—",
                    f"{100 * bur['margin']:+.0f} %" if bur.get("margin") is not None else "—",
                ]
                is_rec = bool(r) and c.get("Z") == r.get("Z") and c.get("passes") and abs((c.get("eta_D") or 0) - r["eta_D"]) < 1e-12
                why = "; ".join(c.get("reasons") or [])
                cells.append("recommended" if is_rec else ("passes" if c.get("passes") else "fails"))
                for j, t in enumerate(cells):
                    it = QtWidgets.QTableWidgetItem(t)
                    it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                    if j == len(cells) - 1:
                        it.setToolTip((r.get("why") if is_rec else why) or t)
                    self.pd_cands.setItem(i, j, it)
            self.pd_cands.resizeColumnsToContents()
            fig = d.get("figure")
            pm = QtGui.QPixmap(fig) if fig and Path(fig).is_file() else QtGui.QPixmap()
            if pm.isNull():
                self.pd_img._full_pm = None
                self.pd_img.clear()
            else:
                self._fit_pixmap(self.pd_img, pm)
        else:
            self.pd_lab.setText("No design data yet: they are made after the post stage (or press 'Make the design data').")
            self.pd_img._full_pm = None
            self.pd_img.clear()
        self.pd_table.set_rows(rows or [("Propeller", "no self-propulsion point or design data in this run yet")])

    def _make_design(self) -> None:
        if not self.work or not (self.work / "hydro" / "hull_params.json").is_file():
            self.pd_msg.setText("No run folder with a set-up here.")
            return
        import yaml

        from hullres import propdesign

        cp = self.work / "config_run.yaml"
        try:
            cfg = yaml.safe_load(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
        except Exception:
            cfg = {}
        cfg = dict(cfg or {})
        if self.prj.cfg.get("propeller_design"):                    # the design inputs as the Tow tank page has them now
            cfg["propeller_design"] = dict(self.prj.cfg["propeller_design"])
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            d = propdesign.run(self.work, cfg, log=lambda _m: None)
            self.pd_msg.setText("The design data were made again." if d else "The design data are switched off (propeller_design.enabled).")
        except Exception as exc:
            self.pd_msg.setText(f"The design data could not be made: {type(exc).__name__}: {exc}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        QtCore.QTimer.singleShot(0, self.refresh_cfd)

    def _repoint(self) -> None:
        if not self.work or not (self.work / "post" / "powering.json").is_file():
            self.pd_msg.setText("This run has no self-propulsion point to recompute.")
            return
        from hullres import repoint

        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        lines = []
        try:
            p = repoint.repoint(self.work, log=lines.append)
            self.pd_msg.setText(
                f"Recomputed: {p.get('point_basis')}; {p['rpm']:.4g} rpm, t {p['t']:.3f}, w_T {p['w_T']:.3f}. The run's own point is "
                "kept in post/powering_as_run.json; the design data and the reports were made again."
            )
        except Exception as exc:
            self.pd_msg.setText(f"Not recomputed: {exc}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        QtCore.QTimer.singleShot(0, self.refresh_cfd)

    def _use_design(self) -> None:
        from hullres import propdesign

        d = self._design_data()
        try:
            propdesign.use_recommended(self.prj.cfg, d or {})
        except ValueError as exc:
            self.pd_msg.setText(str(exc))
            return
        self.prj.touch("propeller")
        r = d["recommended"]
        self.pd_msg.setText(
            f"Set in the project: the B{r['Z']}-{100 * r['AE_A0']:.0f} curve with P/D {r['P_D']:.3f}, D/T "
            f"{r['diameter_over_T']:.3f}, placed automatically. Choose 'Resistance and self-propulsion' on the "
            "Tow tank page to test it."
        )

