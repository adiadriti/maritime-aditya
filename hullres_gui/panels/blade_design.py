"""
blade_design.py — First-Principles Marine Propeller Design,
Multi-Objective F-Spline Optimization, Class Scantling, CAD, PFF & 3D CFD Verification Page.

Integrates ``hullres.blade`` + ``hullres.blade.fspline`` + ``hullres.blade.optimizer`` into the Adriti workflow rail:
1. Reads full-scale resistance, self-propulsion factors, stern aperture clearances, and 3-component CFD wake
   from the active run folder (or synthesizes from current hull hydrostatics before a CFD run).
2. Supports fast Direct Synthesis, Parametric F-Spline Multi-Stage Optimization
   (``BladeAnalysis -> Quasi-Random Sobol DoE -> Pareto Front -> Hilleary Constrained Tangent Search (TSearch)``
   on 3D Internal-Dirichlet Morino Surface-Panel BEM, with embedded DNV+ABS scantlings & Kappel tip-rake),
   and Multi-Fidelity Co-Kriging (3D BEM + Sparse Viscous RANS).
3. Exports watertight OpenCascade STEP solids, ``GenericBlade`` ``.pff``, CMM CSV, PDF & HTML dossier,
   and streams live 3D rotor geometry + scalar fields + CPP spindle pitch-angle preview to the main 3D Viewport.
"""

from __future__ import annotations

import csv
import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from ..state import Project
from ..widgets import (
    Card,
    ColumnFitter,
    KeyValueTable,
    LeftDelegate,
    ScrollPanel,
    breakable,
    button,
    caption,
    flow,
    hbox,
    hint,
    ispin,
    pill,
    set_pill,
    set_silent,
    spin,
    title,
)
from .blade_plots import (
    CampbellDiagramWidget,
    CavityPolarWidget,
    ClickableParetoWidget,
    LiveRansMonitorWidget,
    URNSpectrumWidget,
)


def _probe_nvidia_gpu_ui() -> Tuple[bool, str]:
    """Detect NVIDIA RTX / CUDA GPU via ``hullres.gpu.detect_nvidia_gpu()`` for 1-click Fluent 2026 R1 native GPU."""
    try:
        from hullres.gpu import detect_nvidia_gpu

        info = detect_nvidia_gpu()
        if isinstance(info, dict):
            avail = bool(
                info.get("available")
                or info.get("found")
                or info.get("detected")
                or info.get("nvidia_present")
                or int(info.get("count") or info.get("gpu_count") or 0) > 0
            )
            label_str = info.get("label")
            name = str(
                info.get("name")
                or info.get("gpu_name")
                or info.get("device_name")
                or info.get("model")
                or label_str
                or ("NVIDIA GPU" if avail else "No NVIDIA GPU detected")
            )
            vram_gb = info.get("vram_gb") or info.get("memory_gb")
            vram_mib = info.get("vram_mib") or info.get("vram_mb")
            vram_tag = (
                f" ({float(vram_gb):.1f} GB VRAM)"
                if vram_gb
                else (f" ({int(vram_mib) / 1024.0:.1f} GB VRAM)" if vram_mib and str(name) != str(label_str) else "")
            )
            if avail:
                is_rtx = "rtx" in name.lower() or "nvidia" in name.lower() or bool(avail)
                return is_rtx, f"Fluent 2026 R1 Native GPU Solver enabled on {label_str or (name + vram_tag)}"
            return False, f"No supported NVIDIA CUDA/RTX GPU detected ({label_str or name}); uncheck for CPU MPI"
        if info is not None and not isinstance(info, bool):
            avail = bool(getattr(info, "available", getattr(info, "found", True)))
            name = str(getattr(info, "name", getattr(info, "gpu_name", info)))
            if avail:
                return True, f"Fluent 2026 R1 Native GPU Solver enabled on {name}"
        if isinstance(info, bool) and info:
            return True, "Fluent 2026 R1 Native GPU Solver (NVIDIA GPU detected)"
    except Exception:
        pass
    return False, "Enable Ansys Fluent 2026 R1 Native GPU solver (no NVIDIA RTX GPU auto-detected; CPU MPI default)"


class _BladeSynthWorker(QtCore.QThread):
    progressText = Signal(str)
    finishedDesign = Signal(object, str)  # (BladeDesignResult | None, error_text)

    def __init__(self, spec_dict: dict, work_dir: Optional[Path], out_dir: Path, export_cad: bool = True, parent=None):
        super().__init__(parent)
        self.spec_dict = spec_dict
        self.work_dir = work_dir
        self.out_dir = out_dir
        self.export_cad = export_cad

    def run(self) -> None:
        try:
            from hullres.blade import design_propeller

            res = design_propeller(
                self.spec_dict,
                work_dir=self.work_dir,
                out_dir=self.out_dir,
                export_cad=self.export_cad,
                write_dossier=True,
                progress_cb=lambda msg: self.progressText.emit(str(msg)),
            )
            self.finishedDesign.emit(res, "")
        except Exception as exc:
            self.finishedDesign.emit(None, f"{type(exc).__name__}: {exc}")


class _RansSignoffWorker(QtCore.QThread):
    progressText = Signal(str)
    liveMonitor = Signal(dict)
    finishedRans = Signal(object, str)

    def __init__(self, res, out_dir: Path, *, use_gpu: bool = False, parent=None):
        super().__init__(parent)
        self.res = res
        self.out_dir = out_dir
        self.use_gpu = bool(use_gpu)

    def run(self) -> None:
        try:
            from hullres.blade import dossier
            from hullres.blade.cfd_openwater import OpenWaterCFDConfig, run_openwater_rans_signoff

            cfg_fields = getattr(OpenWaterCFDConfig, "__dataclass_fields__", {})
            if "gpu" in cfg_fields:
                ow_cfg = OpenWaterCFDConfig(gpu=self.use_gpu)
            else:
                ow_cfg = OpenWaterCFDConfig()
                setattr(ow_cfg, "gpu", self.use_gpu)

            call_kwargs: Dict[str, Any] = {
                "rotor_step_path": self.res.cad_files.get("running_step"),
                "geom_unloaded": self.res.geometry_unloaded,
                "bem_steady": self.res.bem3d_steady,
                "iso_class": str(self.res.spec.iso_class or "S"),
                "export_twin_pair": bool(int(self.res.spec.n_propellers or 1) >= 2),
                "cfg": ow_cfg,
                "progress_cb": lambda msg: self.progressText.emit(str(msg)),
            }
            sig = inspect.signature(run_openwater_rans_signoff)
            if "live_monitor_cb" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                call_kwargs["live_monitor_cb"] = lambda sample: self.liveMonitor.emit(dict(sample))

            rep = run_openwater_rans_signoff(
                self.res.geometry_running,
                self.res.spec.primary_condition,
                self.out_dir,
                **call_kwargs,
            )
            self.res.cfd_openwater = rep
            for k_f in (
                "open_water_csv",
                "report_json",
                "viscous_trimmed_running_step",
                "viscous_trimmed_unloaded_step",
                "viscous_trimmed_cmm_csv",
                "port_viscous_trimmed_running_step",
                "port_viscous_trimmed_unloaded_step",
                "port_viscous_trimmed_cmm_csv",
            ):
                if isinstance(rep.get(k_f), str):
                    self.res.cad_files[k_f] = rep[k_f]
            dos_files = dossier.generate_dossier(self.res, self.out_dir)
            self.res.cad_files.update(dos_files)
            self.finishedRans.emit(rep, "")
        except Exception as exc:
            self.finishedRans.emit(None, f"{type(exc).__name__}: {exc}")


class BladeDesignPanel(ScrollPanel):
    """First-principles & parametric F-Spline wake-adapted propeller synthesis, CAD/PFF export & 3D viewport driver."""

    requestShowRotor3D = Signal(object, str, float, bool)  # (BladeDesignResult, scalar_mode, pitch_deg, use_unloaded)
    requestFocusRotor3D = Signal()
    requestClearRotor3D = Signal()

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        self.prj = prj
        self.work_provider: Optional[Callable[[], Path]] = None
        self.last_result = None
        self.last_rans_report = None
        self._worker: Optional[_BladeSynthWorker] = None
        self._rans_worker: Optional[_RansSignoffWorker] = None
        self._design_scale: float = 1.0
        self._model_disk_cfd: Optional[list[float]] = None
        self._preview_pareto_geom = None

        self.add(title(
            "Blade design & parametric optimization",
            "Wake-adapted F-Spline parameterization, Sobol DoE, Pareto + TSearch 3D BEM optimization, Tet10 FEM, STEP & PFF.",
        ))
        self.add(hint(
            "Synthesizes and optimizes a production-ready propeller directly from your hull's 3D CFD wake using "
            "first-principles F-Spline radial curves, embedded DNV+ABS scantlings, "
            "Sobol exploration, Hilleary TSearch 3D BEM refinement, unloaded CNC pre-deformation, and CPP spindle kinematics."
        ))

        # ---- Card 1: Hydrodynamic & Prime-Mover Inputs ------------------------------------------------
        c_in = Card("Hydrodynamic & wake inputs")
        self.load_run_btn = button(
            "Load from latest run / hull",
            self.populate_from_run_or_hull,
            tip="Pull R_TS, V_S, w_eff, t, stern room D_max and 3D wake from the active run folder (or Holtrop estimate)",
        )
        self.source_lab = caption("Ready: click 'Load from latest run / hull' or enter design operating point directly.")
        c_in.widget_row(flow(self.load_run_btn))
        c_in.widget_row(self.source_lab)

        self.kind_combo = QtWidgets.QComboBox()
        self.kind_combo.addItem("Fixed-Pitch Monobloc (FPP — active)", "fpp")
        self.kind_combo.addItem("Controllable-Pitch Propeller (CPP — Combinator + Servo)", "cpp")
        self.kind_combo.currentIndexChanged.connect(self._kind_changed)
        c_in.row("Propulsor architecture", self.kind_combo)

        self.arr_combo = QtWidgets.QComboBox()
        self.arr_combo.addItem("Single-screw (centerline)", "single")
        self.arr_combo.addItem("Twin-screw — Outward-turning (Stbd RH / Port LH)", "twin_outward")
        self.arr_combo.addItem("Twin-screw — Inward-turning (Stbd LH / Port RH)", "twin_inward")
        self.arr_combo.addItem("Twin-screw — Auto-select Outward vs Inward", "twin_auto")
        self.arr_combo.currentIndexChanged.connect(self._arrangement_changed)
        c_in.row("Shaft arrangement", self.arr_combo)

        self.y_shaft_spin = spin(0.0, 30.0, 0.05, 3, "m")
        self.y_shaft_spin.setSpecialValueText("Auto (fit stern)")
        self.y_shaft_spin.setEnabled(False)
        self.shaft_inc_spin = spin(0.0, 15.0, 0.5, 1, "°")
        self.shaft_inc_spin.setValue(0.0)
        c_in.row("Twin shaft y (0 = auto) / rake α_s", hbox(self.y_shaft_spin, self.shaft_inc_spin, stretch_last=True))

        self.z_combo = QtWidgets.QComboBox()
        self.z_combo.addItem("Auto explore (Z = 3..7 wake-adapted)", 0)
        for z in (3, 4, 5, 6, 7):
            self.z_combo.addItem(f"{z} blades", z)
        self.hand_combo = QtWidgets.QComboBox()
        self.hand_combo.addItem("Right-handed", "right")
        self.hand_combo.addItem("Left-handed", "left")
        c_in.row("Blade count Z / hand", hbox(self.z_combo, self.hand_combo, stretch_last=True))

        self.d_spin = spin(0.0, 20.0, 0.05, 3, "m")
        self.d_spin.setSpecialValueText("Auto (fit stern)")
        self.hub_spin = spin(0.12, 0.40, 0.01, 3, "×D")
        self.hub_spin.setValue(0.18)
        c_in.row("Diameter D (0 = auto) / hub d_h/D", hbox(self.d_spin, self.hub_spin, stretch_last=True))

        self.vs_spin = spin(0.1, 40.0, 0.2, 3, "m/s")
        self.vs_spin.setValue(8.0)
        self.thrust_spin = spin(0.01, 10000.0, 5.0, 2, "kN")
        self.thrust_spin.setValue(150.0)
        c_in.row("Design speed V_S / thrust per shaft", hbox(self.vs_spin, self.thrust_spin, stretch_last=True))

        self.engine_mode = QtWidgets.QComboBox()
        self.engine_mode.addItem("Free RPM — optimize shaft speed for max η_D", "free_rpm")
        self.engine_mode.addItem("Fixed Engine MCR + Light-Running Margin", "fixed_mcr")
        c_in.row("Prime-mover matching", self.engine_mode)

        self.rpm_spin = spin(10.0, 3000.0, 2.0, 1, "RPM")
        self.rpm_spin.setValue(115.0)
        self.lrm_spin = spin(0.0, 15.0, 0.5, 1, "%")
        self.lrm_spin.setValue(4.0)
        c_in.row("Shaft speed / light-running margin", hbox(self.rpm_spin, self.lrm_spin, stretch_last=True))

        self.wake_spin = spin(-0.10, 0.75, 0.01, 3, "")
        self.wake_spin.setValue(0.25)
        self.tded_spin = spin(0.0, 0.50, 0.01, 3, "")
        self.tded_spin.setValue(0.18)
        self.hshaft_spin = spin(0.1, 40.0, 0.1, 2, "m")
        self.hshaft_spin.setValue(4.5)
        c_in.row("w_eff / thrust ded. t / shaft depth h", hbox(self.wake_spin, self.tded_spin, self.hshaft_spin, stretch_last=True))

        self.rans_bem_cb = QtWidgets.QCheckBox("Two-way iterative RANS–BEM effective-wake & η_R body-force coupling")
        self.rans_bem_cb.setChecked(False)
        c_in.widget_row(self.rans_bem_cb)
        self.add(c_in)

        # ---- Card 2: Foil Synthesis, F-Spline Skew/Tip-Rake, Nozzles/ESDs, Class & URN ----------------
        c_std = Card("Foil, skew, nozzles/ESDs, class scantlings & URN")
        self.sec_combo = QtWidgets.QComboBox()
        self.sec_combo.addItem("Inverse Eppler / Prescribed-Cp (Industrial default)", "inverse_eppler")
        self.sec_combo.addItem("NACA 66 (DTMB mod) + NACA a=0.8 mod", "naca66_a08")
        self.sec_combo.addItem("Wageningen B-Series Exact (Benchmark only)", "bseries_exact")
        c_std.row("2D hydrofoil synthesis", self.sec_combo)

        self.nozzle_combo = QtWidgets.QComboBox()
        self.nozzle_combo.addItem("Open propeller (no duct/nozzle)", "none")
        self.nozzle_combo.addItem("Kort Nozzle 19A (High-thrust accelerating)", "19A")
        self.nozzle_combo.addItem("Kort Nozzle 37 (Symmetric pushboat / astern)", "37")
        self.nozzle_combo.addItem("Pumpjet Nozzle 33 (Decelerating / cavitation delay)", "33_decel")
        c_std.row("Duct / Kort nozzle", self.nozzle_combo)

        self.pbcf_cb = QtWidgets.QCheckBox("Boss-Cap Fins (PBCF)")
        self.pss_cb = QtWidgets.QCheckBox("Upstream Pre-Swirl Stator (PSS)")
        c_std.row("Energy-saving devices", flow(self.pbcf_cb, self.pss_cb))

        self.skew_spin = spin(0.0, 50.0, 2.0, 1, "°")
        self.skew_spin.setValue(30.0)
        self.opt_skew_cb = QtWidgets.QCheckBox("Optimize balanced skew against wake harmonics")
        self.opt_skew_cb.setChecked(True)
        self.tip_rake_cb = QtWidgets.QCheckBox("Allow Kappel / endplate tip-rake F-Spline")
        self.tip_rake_cb.setChecked(True)
        self.rake_spin = spin(-15.0, 20.0, 1.0, 1, "°")
        self.rake_spin.setValue(0.0)
        c_std.row("Max tip skew / generator rake", hbox(self.skew_spin, self.rake_spin, stretch_last=True))
        c_std.widget_row(flow(self.opt_skew_cb, self.tip_rake_cb))

        self.tip_unload_spin = spin(0.0, 35.0, 2.0, 1, "%")
        self.tip_unload_spin.setValue(12.0)
        self.pulse_lim_spin = spin(0.5, 10.0, 0.25, 2, "kPa")
        self.pulse_lim_spin.setValue(2.50)
        c_std.row("Tip unloading / ISO 20283-5 pulse limit", hbox(self.tip_unload_spin, self.pulse_lim_spin, stretch_last=True))

        self.urn_combo = QtWidgets.QComboBox()
        self.urn_combo.addItem("DNV SILENT-E (Environmental transit URN)", "DNV_SILENT_E")
        self.urn_combo.addItem("DNV SILENT-R (Strict acoustic research URN)", "DNV_SILENT_R")
        self.urn_combo.addItem("ABS URN (Commercial underwater noise)", "ABS_URN")
        self.urn_combo.addItem("IMO MEPC.1/Circ.833 (63 & 125 Hz shipping)", "IMO_MEPC833")
        c_std.row("Underwater noise (URN)", self.urn_combo)

        self.mat_combo = QtWidgets.QComboBox()
        self.mat_combo.addItem("Cu3 Nickel-Aluminum Bronze (NAB — ISO/IACS W24)", "Cu3_NAB")
        self.mat_combo.addItem("Cu4 Manganese-Aluminum Bronze (MAB)", "Cu4_MAB")
        self.mat_combo.addItem("Cu1 High-Tensile Manganese Bronze", "Cu1_MnBronze")
        self.mat_combo.addItem("12Cr-4Ni Martensitic Stainless Steel", "SS_12Cr4Ni")
        self.mat_combo.addItem("CF-3M (316L) Austenitic Stainless Steel", "SS_CF3M")
        c_std.row("Certified alloy", self.mat_combo)

        self.class_combo = QtWidgets.QComboBox()
        self.class_combo.addItem("DNV + ABS Simultaneous Envelope", "DNV+ABS")
        self.class_combo.addItem("DNV-RU-SHIP Pt.4 Ch.5 Sec.1", "DNV")
        self.class_combo.addItem("ABS Marine Vessel Rules Pt.4 Ch.3", "ABS")
        self.ice_combo = QtWidgets.QComboBox()
        for ic, lbl in (("none", "No ice class"), ("IC", "Ice IC"), ("IB", "Ice IB"), ("IA", "Ice IA"), ("IA_Super", "Ice IA Super")):
            self.ice_combo.addItem(lbl, ic)
        self.iso_combo = QtWidgets.QComboBox()
        for cl, lbl in (("S", "ISO 484 Class S (Very high accuracy)"), ("I", "ISO 484 Class I (High)"), ("II", "ISO 484 Class II"), ("III", "ISO 484 Class III")):
            self.iso_combo.addItem(lbl, cl)
        c_std.row("Class society / Ice class", hbox(self.class_combo, self.ice_combo, stretch_last=True))
        c_std.row("Manufacturing tolerance", self.iso_combo)
        self.add(c_std)

        # ---- Card 3: Parametric / Multi-Fidelity Optimization, 3D Preview & PyFluent Verification -----
        c_act = Card("Synthesize, 3D preview & CFD verification", tone="accent")
        self.opt_mode_combo = QtWidgets.QComboBox()
        self.opt_mode_combo.addItem("Parametric Optimization: F-Spline + Sobol DoE + TSearch (3D BEM)", "parametric_opt")
        self.opt_mode_combo.addItem("Multi-Fidelity Co-Kriging: 3D BEM + Sparse Viscous RANS (ECI Bayesian)", "multifidelity_cokriging")
        self.opt_mode_combo.addItem("Direct single-pass synthesis (Fast baseline)", "direct")
        self.opt_mode_combo.currentIndexChanged.connect(self._opt_mode_changed)
        c_act.row("Design engine", self.opt_mode_combo)

        self.sobol_spin = ispin(6, 128, 4)
        self.sobol_spin.setValue(24)
        self.sobol_spin.setSuffix(" Sobol DoE")
        self.tsearch_spin = ispin(0, 24, 1)
        self.tsearch_spin.setValue(6)
        self.tsearch_spin.setSuffix(" TSearch BEM")
        c_act.row("Optimization budget", hbox(self.sobol_spin, self.tsearch_spin, stretch_last=True))

        self.status_pill = pill("IDLE", "info")
        self.status_lab = QtWidgets.QLabel("Configure operating point and click Synthesize & Optimize 3D Propeller.")
        self.status_lab.setWordWrap(True)
        c_act.row("Pipeline status", hbox(self.status_pill, self.status_lab, stretch_last=True))

        self.run_btn = button(
            "Synthesize && optimize 3D propeller (F-Spline / Co-Kriging → BEM → FEM → CAD)",
            self.start_design_async,
            primary=True,
            tip="Run Parametric F-Spline or Co-Kriging 3D BEM+RANS optimization, CPP combinator/servo, coupled cavitation/URN, Tet10 FEM & CAD",
        )
        self.cfd_dom_btn = button(
            "Build PyFluent 3D open-water STEP",
            self._build_cfd_domain,
            tip="Export ITTC 7.5-03-03-01 1/Z periodic or full-MRF fluid domain around the designed STEP rotor",
        )
        self.rans_btn = button(
            "Run PyFluent 3D RANS sign-off",
            self._start_rans_signoff,
            tip="Launch Ansys Fluent 2026 R1 Watertight Meshing + MRF k-ω SST + Schnerr-Sauer Cavitation + Viscous Pitch Trim",
        )
        gpu_avail, gpu_tip = _probe_nvidia_gpu_ui()
        self.rans_gpu_cb = QtWidgets.QCheckBox("GPU (RTX)")
        self.rans_gpu_cb.setChecked(gpu_avail)
        self.rans_gpu_cb.setToolTip(gpu_tip)
        self.inject_vof_btn = button(
            "Inject blade into Hull VOF",
            self._inject_into_hull_vof,
            tip="Push this 3D blade's open-water K_T/K_Q curve & radial loading G(r) into the Hull VOF self-propulsion solver",
        )
        self.open_html_btn = button(
            "Open HTML dossier",
            self._open_html_dossier,
            ghost=True,
            tip="Open the self-contained certification & multi-objective Pareto HTML report in your browser",
        )
        self.cfd_dom_btn.setEnabled(False)
        self.rans_btn.setEnabled(False)
        self.inject_vof_btn.setEnabled(False)
        self.open_html_btn.setEnabled(False)
        c_act.widget_row(flow(self.run_btn, self.cfd_dom_btn, self.rans_btn, self.rans_gpu_cb, self.inject_vof_btn, self.open_html_btn))

        self.auto_inject_vof_cb = QtWidgets.QCheckBox("Auto-inject synthesized blade into Hull VOF self-propulsion")
        self.auto_inject_vof_cb.setChecked(False)
        c_act.widget_row(self.auto_inject_vof_cb)

        self.scalar_combo = QtWidgets.QComboBox()
        for sc in ("Solid bronze", "Thickness [mm]", "Surface Cp", "von Mises [MPa]", "Elastic disp [mm]"):
            self.scalar_combo.addItem(sc, sc)
        self.scalar_combo.currentIndexChanged.connect(self._emit_3d_update)
        self.unloaded_cb = QtWidgets.QCheckBox("Show unloaded CNC workshop shape")
        self.unloaded_cb.toggled.connect(self._emit_3d_update)
        self.focus_3d_btn = button("Focus 3D rotor", lambda: self.requestFocusRotor3D.emit(), ghost=True)
        c_act.row("3D viewport field", flow(self.scalar_combo, self.unloaded_cb, self.focus_3d_btn))

        self.ov_cavity_cb = QtWidgets.QCheckBox("3D sheet-cavity vapor")
        self.ov_cavity_cb.setChecked(True)
        self.ov_cavity_cb.toggled.connect(self._emit_3d_update)
        self.ov_vortex_cb = QtWidgets.QCheckBox("Helical tip and hub vortices")
        self.ov_vortex_cb.setChecked(True)
        self.ov_vortex_cb.toggled.connect(self._emit_3d_update)
        self.ov_nozzle_cb = QtWidgets.QCheckBox("Kort nozzle and ESDs")
        self.ov_nozzle_cb.setChecked(True)
        self.ov_nozzle_cb.toggled.connect(self._emit_3d_update)
        c_act.row("3D physics overlays", flow(self.ov_cavity_cb, self.ov_vortex_cb, self.ov_nozzle_cb))

        self.spindle_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.spindle_slider.setRange(-250, 150)  # -25.0 deg .. +15.0 deg in 0.1 deg steps
        self.spindle_slider.setValue(0)
        self.spindle_lab = QtWidgets.QLabel("0.0°")
        self.spindle_lab.setMinimumWidth(48)
        self.spindle_slider.valueChanged.connect(self._spindle_slider_changed)
        c_act.row("Spindle pitch preview (CPP seam)", hbox(self.spindle_slider, self.spindle_lab))
        self.add(c_act)

        # ---- Card 4: Interactive Engineering Plots, Pareto 3D Preview & Certification Tables ------------
        c_res = Card("3D blade results, interactive plots & CMM dossier")
        c_res.view_only = True
        self.tabs = QtWidgets.QTabWidget()
        self.kpi_table = KeyValueTable(headers=("Design Metric", "Value & Standard Check"))
        self.kpi_table.setMinimumHeight(560)

        self.pareto_plot = ClickableParetoWidget(self)
        self.pareto_plot.candidateClicked.connect(self._on_pareto_candidate_clicked)
        self.pareto_plot.restoreWinnerRequested.connect(self._on_restore_winner_3d)

        self.cavity_polar = CavityPolarWidget(self)
        self.urn_plot = URNSpectrumWidget(self)
        self.campbell_plot = CampbellDiagramWidget(self)
        self.rans_monitor = LiveRansMonitorWidget(self)

        self.rad_table = QtWidgets.QTableWidget(0, 9)
        self.rad_table.setHorizontalHeaderLabels([
            "r/R", "c/D", "P/D", "φ°", "Skew°", "t [mm]", "f/c", "C_L", "100G",
        ])
        self.rad_table.verticalHeader().setVisible(False)
        self.rad_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.rad_table.setAlternatingRowColors(True)
        self.rad_table.setItemDelegate(LeftDelegate(self.rad_table))
        self.rad_table.setMinimumHeight(250)
        self._rad_fitter = ColumnFitter(self.rad_table, max_share=0.22, wrap_rows=False)

        self.drawing_lab = QtWidgets.QLabel("2D technical propeller drawing appears here after synthesis.")
        self.drawing_lab.setAlignment(Qt.AlignCenter)
        self.drawing_lab.setWordWrap(True)
        self.drawing_lab.setMinimumHeight(260)

        self.opt_lab = QtWidgets.QLabel("Parametric Pareto or Multi-Fidelity Co-Kriging diagnostics appear here after optimization.")
        self.opt_lab.setAlignment(Qt.AlignCenter)
        self.opt_lab.setWordWrap(True)
        self.opt_lab.setMinimumHeight(260)

        self.tabs.addTab(self.kpi_table, "Certification KPIs")
        self.tabs.addTab(self.pareto_plot, "Clickable Pareto")
        self.tabs.addTab(self.cavity_polar, "360° Cavity Polar")
        self.tabs.addTab(self.urn_plot, "URN Spectrum")
        self.tabs.addTab(self.campbell_plot, "Campbell Diagram")
        self.tabs.addTab(self.rans_monitor, "Live RANS Monitor")
        self.tabs.addTab(self.rad_table, "Radial Stations")
        self.tabs.addTab(self.drawing_lab, "2D Drawing")
        c_res.widget_row(self.tabs)
        self.files_lab = caption("Output folder: —")
        c_res.widget_row(self.files_lab)
        self.add(c_res)

    # -------------------------------------------------------------------------------------------------- helpers
    def _work_dir(self) -> Optional[Path]:
        if self.work_provider is not None:
            try:
                return Path(self.work_provider())
            except Exception:
                return None
        return None

    def _out_dir(self) -> Path:
        wd = self._work_dir()
        return (wd / "blade_design") if wd is not None else (Path.cwd() / "blade_design")

    def _kind_changed(self) -> None:
        if self.kind_combo.currentData() == "cpp" and self.hub_spin.value() < 0.24:
            set_silent(self.hub_spin, 0.27)
        elif self.kind_combo.currentData() == "fpp" and abs(self.hub_spin.value() - 0.27) < 1e-4:
            set_silent(self.hub_spin, 0.18)

    def _arrangement_changed(self) -> None:
        arr_mode = str(self.arr_combo.currentData() or "single")
        is_twin = arr_mode.startswith("twin")
        self.y_shaft_spin.setEnabled(is_twin)
        self.hand_combo.setEnabled(not is_twin)
        if is_twin and self.shaft_inc_spin.value() < 0.1:
            set_silent(self.shaft_inc_spin, 3.5)
        elif not is_twin and abs(self.shaft_inc_spin.value() - 3.5) < 1e-4:
            set_silent(self.shaft_inc_spin, 0.0)
        if not is_twin:
            set_silent(self.y_shaft_spin, 0.0)
        self._model_disk_cfd = None
        if hasattr(self.prj, "set_propeller"):
            tw_h = "inward" if arr_mode == "twin_inward" else "outward"
            try:
                p_cfg = self.prj.propeller_cfg() if hasattr(self.prj, "propeller_cfg") else {}
                p_cfg["placement"] = "auto"
                p_cfg.pop("y", None)
                self.prj.set_propeller(arrangement="twin" if is_twin else "single", twin_hand=tw_h)
            except Exception:
                pass
        self.populate_from_run_or_hull(_from_arr_change=True)

    def _opt_mode_changed(self) -> None:
        mode = str(self.opt_mode_combo.currentData() or "parametric_opt")
        on = mode in ("parametric_opt", "multifidelity_cokriging")
        self.sobol_spin.setEnabled(on)
        self.tsearch_spin.setEnabled(on)
        self.tip_rake_cb.setEnabled(on)
        self.tsearch_spin.setSuffix(" ECI RANS" if mode == "multifidelity_cokriging" else " TSearch BEM")

    def _spindle_slider_changed(self, val: int) -> None:
        deg = 0.1 * float(val)
        self.spindle_lab.setText(f"{deg:+.1f}°")
        self._emit_3d_update()

    def build_spec_dict(self) -> Dict[str, Any]:
        z_sel = int(self.z_combo.currentData() or 0)
        d_val = float(self.d_spin.value())
        arr_mode = str(self.arr_combo.currentData() or "single")
        is_twin_ui = arr_mode.startswith("twin")
        disk_cfg = (self.prj.cfg.get("propeller") or {}) if hasattr(self.prj, "cfg") else {}
        is_twin_cfg = str((disk_cfg.get("arrangement") or "single")).lower().startswith("twin")
        is_twin = is_twin_ui or is_twin_cfg
        n_prop = 2 if is_twin else 1
        twin_hand = "auto" if arr_mode == "twin_auto" else ("inward" if arr_mode == "twin_inward" else str(disk_cfg.get("twin_hand") or "outward"))

        lam = max(float(getattr(self, "_design_scale", 1.0) or 1.0), 1.0)
        if lam <= 1.0 + 1e-6 and getattr(self.prj, "full", None) is not None and d_val > 1.5 * float(self.prj.T):
            try:
                from hullres import tank

                x_ext = tank.extrapolation(self.prj.cfg)
                if x_ext.get("enabled") and float(x_ext.get("scale") or 1.0) > 1.0:
                    lam = float(x_ext["scale"])
            except Exception:
                pass
        mc = getattr(self, "_model_disk_cfd", None)
        if mc is None and hasattr(self.prj, "propeller_disk"):
            try:
                d_auto = self.prj.propeller_disk()
                if d_auto is not None:
                    mc = [float(d_auto.x), float(d_auto.y), float(d_auto.z)]
            except Exception:
                mc = None
        if mc is not None:
            dc = [lam * float(mc[0]), lam * float(mc[1]), lam * float(mc[2])]
        else:
            dc = [
                lam * float(disk_cfg.get("x") or 0.0),
                lam * float(disk_cfg.get("y") or 0.0),
                float(disk_cfg.get("z")) * lam if disk_cfg.get("z") is not None else -float(self.hshaft_spin.value()),
            ]
        if is_twin:
            y_usr = float(self.y_shaft_spin.value())
            if y_usr > 1e-4:
                dc[1] = abs(y_usr)
                if mc is not None:
                    self._model_disk_cfd = [float(mc[0]), abs(y_usr) / max(lam, 1.0), float(mc[2])]
            elif abs(float(dc[1])) < 1e-4:
                dc[1] = 0.85 * float(d_val if d_val > 1e-4 else 3.0)
        else:
            dc[1] = 0.0

        is_free_rpm = str(self.engine_mode.currentData() or "free_rpm") == "free_rpm"
        opt_mode = str(self.opt_mode_combo.currentData() or "parametric_opt")
        use_parametric = opt_mode == "parametric_opt"
        use_mf = opt_mode == "multifidelity_cokriging"
        noz_prof = str(self.nozzle_combo.currentData() or "none")
        h_dims = getattr(self, "_hull_dims_ship", None) or {}
        lwl_s = h_dims.get("LWL") or (lam * float(self.prj.L) if getattr(self.prj, "full", None) is not None else None)
        bwl_s = h_dims.get("BWL") or (
            lam * float(getattr(self.prj.hyd, "BWL", 0.0))
            if getattr(self.prj, "hyd", None) is not None and getattr(self.prj.hyd, "BWL", 0.0) > 0
            else None
        )
        t_s = h_dims.get("T") or (lam * float(self.prj.T) if getattr(self.prj, "full", None) is not None else None)
        return {
            "kind": str(self.kind_combo.currentData() or "fpp"),
            "Z": z_sel if z_sel > 0 else None,
            "Z_candidates": [z_sel] if z_sel > 0 else [3, 4, 5, 6, 7],
            "D_m": d_val if d_val > 1e-4 else None,
            "hull_LWL_m": float(lwl_s) if lwl_s else None,
            "hull_BWL_m": float(bwl_s) if bwl_s else None,
            "hull_T_m": float(t_s) if t_s else None,
            "hub_ratio": float(self.hub_spin.value()),
            "hand": str(self.hand_combo.currentData() or "right"),
            "n_propellers": n_prop,
            "twin_hand": twin_hand,
            "shaft_inclination_deg": float(self.shaft_inc_spin.value()),
            "disk_center_cfd_m": dc,
            "material": str(self.mat_combo.currentData() or "Cu3_NAB"),
            "class_society": str(self.class_combo.currentData() or "DNV+ABS"),
            "ice_class": str(self.ice_combo.currentData() or "none"),
            "iso_class": str(self.iso_combo.currentData() or "S"),
            "section_mode": str(self.sec_combo.currentData() or "inverse_eppler"),
            "max_skew_deg": float(self.skew_spin.value()),
            "optimize_skew": bool(self.opt_skew_cb.isChecked()),
            "rake_deg": float(self.rake_spin.value()),
            "tip_unloading": 0.01 * float(self.tip_unload_spin.value()),
            "optimize_parametric": use_parametric,
            "sobol_samples": int(self.sobol_spin.value()),
            "tsearch_iters": int(self.tsearch_spin.value()),
            "allow_tip_rake": bool(self.tip_rake_cb.isChecked()),
            "max_pressure_pulse_kPa": float(self.pulse_lim_spin.value()),
            "enable_rans_bem_coupling": bool(self.rans_bem_cb.isChecked()),
            "enable_nonlinear_cavity_urn": True,
            "urn_notation": str(self.urn_combo.currentData() or "DNV_SILENT_E"),
            "nozzle": {
                "enabled": noz_prof != "none",
                "profile": "19A" if noz_prof == "none" else noz_prof,
            },
            "esd": {
                "pbcf_enabled": bool(self.pbcf_cb.isChecked()),
                "pss_enabled": bool(self.pss_cb.isChecked()),
            },
            "multifidelity": {
                "enabled": use_mf,
                "n_lf_samples": int(self.sobol_spin.value()),
                "n_hf_init": 4,
                "n_hf_infill": max(1, min(int(self.tsearch_spin.value()), 8)),
                "hf_mode": "rans_calibrated_viscous",
            },
            "engine": {
                "mode": "free_rpm" if is_free_rpm else "fixed_mcr",
                "rpm_mcr": None if is_free_rpm else float(self.rpm_spin.value()),
                "light_running_margin": 0.01 * float(self.lrm_spin.value()),
            },
            "conditions": [{
                "name": "design",
                "weight": 1.0,
                "ship_speed_ms": float(self.vs_spin.value()),
                "thrust_req_N": 1000.0 * float(self.thrust_spin.value()),
                "shaft_rpm": None if is_free_rpm else float(self.rpm_spin.value()),
                "wake_fraction_eff": float(self.wake_spin.value()),
                "thrust_deduction": float(self.tded_spin.value()),
                "shaft_immersion_m": float(self.hshaft_spin.value()),
            }],
        }

    def populate_from_run_or_hull(self, _from_arr_change: bool = False) -> Dict[str, Any]:
        """Populate speed, thrust, wake, t, stern room D_max, and shaft depth from the latest run or current hull."""
        from hullres import propdesign as pd_mod

        wd = self._work_dir()
        results = {}
        params = {}
        if wd is not None:
            rf = wd / "post" / "resistance_results.json"
            pf = wd / "hydro" / "hull_params.json"
            if rf.is_file():
                try:
                    results = json.loads(rf.read_text(encoding="utf-8"))
                except Exception:
                    results = {}
            if pf.is_file():
                try:
                    params = json.loads(pf.read_text(encoding="utf-8"))
                except Exception:
                    params = {}
        feats_live = None
        if hasattr(self.prj, "features"):
            try:
                feats_live = self.prj.features()
            except Exception:
                feats_live = None
        if not params and getattr(self.prj, "hyd", None) is not None:
            h_obj = self.prj.hyd
            h_dict = h_obj.to_dict() if hasattr(h_obj, "to_dict") else vars(h_obj)
            f_clean = {k: v for k, v in (feats_live or {}).items() if not str(k).startswith("_")}
            params = {"hydrostatics": dict(h_dict), "features": f_clean}
        if params:
            sp_d = params.setdefault("speed", {})
            if not sp_d.get("V"):
                v_live = float(getattr(self.prj, "speed_ms", 0.0) or 0.0)
                if v_live <= 1e-6:
                    v_live = 0.25 * math.sqrt(9.81 * max(float(getattr(self.prj, "L", 1.0)), 0.1))
                sp_d["V"] = v_live
            fl_w = params.setdefault("fluids", {}).setdefault("water", {})
            fl_w.setdefault("rho", float(getattr(self.prj, "rho", 998.2)))
            fl_w.setdefault("mu", float(getattr(self.prj, "mu", 1.0016e-3)))

        cfg = dict(getattr(self.prj, "cfg", {}) or {})
        pc_cfg = dict(cfg.get("propeller") or {})
        if not _from_arr_change and str(pc_cfg.get("arrangement") or "single").lower().startswith("twin"):
            if not str(self.arr_combo.currentData() or "single").startswith("twin"):
                want_key = "twin_inward" if str(pc_cfg.get("twin_hand") or "outward").lower() == "inward" else "twin_outward"
                self.arr_combo.blockSignals(True)
                self.arr_combo.setCurrentIndex(max(0, self.arr_combo.findData(want_key)))
                self.arr_combo.blockSignals(False)
                self.y_shaft_spin.setEnabled(True)
                self.hand_combo.setEnabled(False)

        arr_mode = str(self.arr_combo.currentData() or "single")
        n_prop_req = 2 if arr_mode.startswith("twin") else (2 if str(pc_cfg.get("arrangement") or "single").lower().startswith("twin") else 1)
        try:
            b = pd_mod.basis(results or None, params, cfg)
            s = pd_mod.settings(cfg, n_propellers=n_prop_req)
            cfd_hull = (feats_live or {}).get("_mesh")
            rm = pd_mod.room(params, cfg, cfd_hull, s, b["scale"]) if params else {"D": 3.0, "h_shaft": 4.0}
            fac = pd_mod.factors(results or None, b, rm["D"], s)
            n_prop = int(s.get("n_propellers") or 1)
            sm = float(s.get("sea_margin") or 0.15)
            t_req_N = float(b["R_T"]) * (1.0 + sm) / (n_prop * max(1.0 - float(fac["t"]), 0.1))

            self._design_scale = float(b.get("scale") or 1.0)
            self._hull_dims_ship = {
                "LWL": float(b.get("L") or 0.0),
                "BWL": float(b.get("B") or 0.0),
                "T": float(b.get("T") or 0.0),
            }
            d_auto = self.prj.propeller_disk() if hasattr(self.prj, "propeller_disk") else None
            d_ship_m = float(rm["D"])
            h_shaft_ship_m = max(0.2, float(rm.get("h_shaft") or 4.0))
            if n_prop >= 2 and d_auto is not None and abs(float(d_auto.y)) > 1e-6:
                d_mod = float(d_auto.diameter)
                y_mod = abs(float(d_auto.y))
                z_mod = float(d_auto.z)
                b_mod = float(b.get("B") or 0.0) / max(self._design_scale, 1e-9)
                t_mod = float(b.get("T") or 0.0) / max(self._design_scale, 1e-9)
                sk_info = (feats_live or {}).get("skegs") or {}
                if b_mod > 1e-4 and not sk_info.get("present"):
                    # Practical naval-architecture inner-buttock twin corridor (~0.70..1.02 D from centerline)
                    # so twin propellers sit cleanly beneath the submerged hull buttocks rather than upper chine flare
                    y_buttock_max = max(0.68 * d_mod, min(0.16 * b_mod, 1.02 * d_mod))
                    if y_mod > y_buttock_max:
                        y_mod = y_buttock_max
                if t_mod > 1e-4:
                    keel_clear_mod = max(0.06 * t_mod, 0.08 * d_mod)
                    z_min_mod = -t_mod + 0.5 * d_mod + keel_clear_mod
                    if z_mod < z_min_mod:
                        z_mod = min(-0.70 * d_mod, z_min_mod)
                self._model_disk_cfd = [float(d_auto.x), float(y_mod), float(z_mod)]
                d_ship_m = self._design_scale * d_mod
                h_shaft_ship_m = max(0.2, self._design_scale * (0.0 - z_mod))
            elif rm.get("x_model") is not None and rm.get("z_model") is not None:
                self._model_disk_cfd = [float(rm["x_model"]), float(rm.get("y_model") or 0.0), float(rm["z_model"])]
            elif d_auto is not None:
                self._model_disk_cfd = [float(d_auto.x), float(d_auto.y), float(d_auto.z)]
            else:
                nw_d = ((results or {}).get("nominal_wake") or {}).get("disk") or {}
                if nw_d.get("x") is not None and nw_d.get("z") is not None:
                    self._model_disk_cfd = [float(nw_d["x"]), float(nw_d.get("y") or 0.0), float(nw_d["z"])]

            set_silent(self.vs_spin, float(b["V"]))
            set_silent(self.thrust_spin, t_req_N / 1000.0)
            set_silent(self.wake_spin, float(fac["w"]))
            set_silent(self.tded_spin, float(fac["t"]))
            set_silent(self.hshaft_spin, h_shaft_ship_m)
            set_silent(self.d_spin, d_ship_m)
            if n_prop >= 2 and self._model_disk_cfd is not None and abs(float(self._model_disk_cfd[1])) > 1e-6:
                y_ship_m = self._design_scale * abs(float(self._model_disk_cfd[1]))
                set_silent(self.y_shaft_spin, y_ship_m)
                twin_tag = f" [Twin y = ±{y_ship_m:.2f} m]"
            else:
                twin_tag = " [Twin]" if n_prop >= 2 else ""
            msg = f"Loaded ({b['at']}){twin_tag}: V = {b['V']:.2f} m/s, T_req = {t_req_N/1000:.2f} kN/shaft, D_max = {d_ship_m:.3f} m ({b['R_T_source']})."
            self.source_lab.setText(breakable(msg))
            return {"V": b["V"], "T_req_N": t_req_N, "D_max": d_ship_m, "w": fac["w"], "t": fac["t"], "scale": self._design_scale, "n_propellers": n_prop}
        except Exception as exc:
            self.source_lab.setText(f"Could not auto-populate from hull/run ({exc}); using manual inputs.")
            return {}

    def start_design_async(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        spec_d = self.build_spec_dict()
        out_d = self._out_dir()
        set_pill(self.status_pill, "RUNNING", "warn")
        if spec_d.get("optimize_parametric"):
            self.status_lab.setText("Running Parametric F-Spline Sobol DoE → Pareto → Hilleary TSearch 3D BEM → Tet10 FEM → CAD/PFF...")
        else:
            self.status_lab.setText("Running variational lifting-line → inverse foils → 3D Morino BEM → Tet10 FEM → NURBS CAD...")
        self.run_btn.setEnabled(False)
        self._worker = _BladeSynthWorker(spec_d, self._work_dir(), out_d, export_cad=True, parent=self)
        self._worker.progressText.connect(self.status_lab.setText)
        self._worker.finishedDesign.connect(self._on_design_finished)
        self._worker.start()

    def run_design_sync(self, export_cad: bool = False):
        """Synchronous entry point for automated tests and scripts."""
        from hullres.blade import design_propeller

        spec_d = self.build_spec_dict()
        res = design_propeller(spec_d, work_dir=self._work_dir(), out_dir=self._out_dir(), export_cad=export_cad, write_dossier=True)
        self._on_design_finished(res, "")
        return res

    def _on_design_finished(self, res, err_text: str) -> None:
        self.run_btn.setEnabled(True)
        if err_text or res is None:
            set_pill(self.status_pill, "FAILED", "bad")
            self.status_lab.setText(f"Synthesis failed: {err_text}")
            return
        self.last_result = res
        self.last_rans_report = None
        self._preview_pareto_geom = None
        pill_txt = "CERTIFIED"
        if not res.converged:
            w_join = " ".join(res.warnings or [])
            if "Erosion Risk" in w_join or "HIGH_EROSION_DANGER" in w_join:
                pill_txt = "CHECK · EROSION"
            elif "Regime mismatch" in w_join:
                pill_txt = "CHECK · REGIME"
            elif "collision" in w_join.lower():
                pill_txt = "CHECK · COLLISION"
            else:
                pill_txt = "CHECK"
        set_pill(self.status_pill, pill_txt, "good" if res.converged else "warn")
        g = res.geometry_running
        bem = res.bem3d_steady or {}
        ll = res.lifting_line or {}
        st = res.strength or {}
        ac = res.acoustics or {}
        c_opt = getattr(res, "parametric_optimization", None) or {}
        tw = getattr(res, "twin_summary", None) or {}
        eta0 = float(bem.get("eta_0") or ll.get("eta_viscous") or 0.0)
        pd_kw = float(bem.get("P_D_W") or ll.get("P_D_W") or 0.0) / 1000.0
        opt_tag = f" · Opt saved {float(c_opt.get('power_saved_kW', 0.0)):+.1f} kW" if c_opt.get("enabled") else ""
        tw_tag = f" (2×shaft = {float(tw.get('P_D_total_ship_kW', 2*pd_kw)):.1f} kW, {tw.get('selected_twin_hand', 'twin')})" if tw.get("enabled") else ""
        warn_tag = f"  ⚠ {res.warnings[0]}" if (not res.converged and res.warnings) else ""
        self.status_lab.setText(
            f"Z = {g.Z}, D = {g.D_m:.3f} m, P/D(0.7R) = {g.pitch_07_over_D:.3f}, AE/A0 = {g.expanded_area_ratio:.3f} · "
            f"η_0 = {eta0:.3f}, P_D = {pd_kw:.1f} kW/shaft{tw_tag}{opt_tag}, σ_vM = {float(st.get('max_von_mises_MPa') or 0.0):.1f} MPa, "
            f"Δp_1BPF = {float(ac.get('dp_1BPF_kPa') or 0.0):.2f} kPa{warn_tag}"
        )
        if res.spec.primary_condition.shaft_rpm:
            set_silent(self.rpm_spin, float(res.spec.primary_condition.shaft_rpm))
        has_step = bool(res.cad_files.get("running_step"))
        self.cfd_dom_btn.setEnabled(has_step)
        self.rans_btn.setEnabled(has_step)
        self.inject_vof_btn.setEnabled(True)
        self.open_html_btn.setEnabled(bool(res.cad_files.get("html")))
        self._populate_tables(res)
        self._emit_3d_update()
        if self.auto_inject_vof_cb.isChecked():
            self._inject_into_hull_vof()
        QtCore.QTimer.singleShot(0, lambda: self.ensureWidgetVisible(self.tabs))

    def _start_rans_signoff(self) -> None:
        if self.last_result is None:
            return
        rw = getattr(self, "_rans_worker", None)
        if rw is not None and rw.isRunning():
            return
        cond = self.last_result.spec.primary_condition
        n_rps = max(float(cond.shaft_rpm or 120.0) / 60.0, 1e-4)
        D = float(self.last_result.geometry_running.D_m)
        kt_target = float((self.last_result.bem3d_steady or {}).get("KT") or (float(cond.thrust_req_N) / max(float(cond.rho) * (n_rps ** 2) * (D ** 4), 1e-12)))
        self.rans_monitor.reset_for_live_run(kt_target)
        use_gpu = bool(self.rans_gpu_cb.isChecked())
        gpu_tag = " [Native GPU]" if use_gpu else " [CPU MPI]"
        set_pill(self.status_pill, "RANS RUNNING", "warn")
        self.status_lab.setText(f"Launching Ansys Fluent 2026 R1{gpu_tag} Watertight Meshing + 3D MRF k-ω SST + Schnerr-Sauer Cavitation...")
        self.rans_btn.setEnabled(False)
        self._rans_worker = _RansSignoffWorker(self.last_result, self._out_dir(), use_gpu=use_gpu, parent=self)
        self._rans_worker.progressText.connect(self.status_lab.setText)
        self._rans_worker.liveMonitor.connect(self.rans_monitor.append_live_sample)
        self._rans_worker.finishedRans.connect(self._on_rans_finished)
        self._rans_worker.start()

    def _on_rans_finished(self, rep, err_text: str) -> None:
        self.rans_btn.setEnabled(True)
        if err_text or rep is None:
            set_pill(self.status_pill, "RANS WARN", "warn")
            self.status_lab.setText(f"PyFluent 3D RANS sign-off error: {err_text}")
            return
        self.last_rans_report = rep
        set_pill(self.status_pill, "RANS SIGNED OFF", "good")
        tr = rep.get("viscous_pitch_trim") or {}
        self.status_lab.setText(
            f"PyFluent 3D RANS ({int(rep.get('mesh_cells') or 0):,} cells): K_T = {rep['KT_rans']:.4f}, "
            f"10K_Q = {rep['10KQ_rans']:.4f}, η_0 = {rep['eta_0_rans']:.4f}, P_D = {rep['P_D_rans_kW']:.1f} kW · "
            f"Viscous pitch trim Δφ = {float(tr.get('delta_phi_deg') or 0.0):+.3f}°"
        )
        if self.last_result is not None:
            self._populate_tables(self.last_result)

    def _populate_tables(self, res) -> None:
        g = res.geometry_running
        ll = res.lifting_line or {}
        bem = res.bem3d_steady or {}
        st = res.strength or {}
        ac = res.acoustics or {}
        iso = res.iso484 or {}
        b_ref = res.bseries_benchmark or {}
        c_opt = getattr(res, "parametric_optimization", None) or {}
        mf_rep = getattr(res, "multifidelity", None) or {}
        rb_coup = getattr(res, "rans_bem_coupling", None) or {}
        cpp_rep = getattr(res, "cpp_combinator", None) or {}
        cav_urn = getattr(res, "cavitation_urn", None) or {}
        noz_esd = getattr(res, "nozzle_esd", None) or {}
        tw = getattr(res, "twin_summary", None) or {}
        mod = st.get("modal_analysis") or {}
        rans_rep = getattr(self, "last_rans_report", None)

        pd_kw = float(bem.get("P_D_W") or ll.get("P_D_W") or 0.0) / 1000.0
        bs_txt = "—"
        p_bs_raw = b_ref.get("P_D_W") or b_ref.get("P_D_total_W")
        if p_bs_raw:
            p_bs = float(p_bs_raw) / 1000.0
            pd_cmp = float(tw.get("P_D_total_ship_kW") or pd_kw) if b_ref.get("P_D_total_W") and not b_ref.get("P_D_W") else pd_kw
            gain = 100.0 * (p_bs - pd_cmp) / max(p_bs, 1e-6)
            if gain >= 0.0:
                bs_txt = f"{p_bs:.1f} kW (custom 3D saves {gain:.2f}% power)"
            else:
                bs_txt = f"{p_bs:.1f} kW (1975 OW poly; 3D behind-wake + scantling Δ {-gain:+.2f}%)"

        tip_rk_d = float(((g.metadata or {}).get("fspline_params") or {}).get("tip_rake_over_D") or 0.0)
        hand_desc = (
            f"TWIN ({str(tw.get('selected_twin_hand', 'outward')).upper()}: Stbd {str(tw.get('starboard_hand', g.hand)).upper()} / Port {str(tw.get('port_hand', 'left')).upper()})"
            if tw.get("enabled")
            else f"SINGLE · {g.hand}-handed"
        )
        z_note_tag = "odd wake-staggered" if (g.Z % 2 == 1) else ("CPP palm-matched" if g.kind == "cpp" else "even")
        rows = [
            ("Architecture & Hand", f"{g.kind.upper()} · Z = {g.Z} blades ({z_note_tag}) · {hand_desc}"),
            ("Diameter D & Hub d_h/D", f"{g.D_m:.4f} m · d_h/D = {g.hub_ratio:.3f} (DNV Compound Fillet r1={1000*g.root_fillet_r1_m:.0f} mm)"),
            ("Pitch P/D (0.7R) & AE/A0", f"P/D = {g.pitch_07_over_D:.4f} · AE/A0 = {g.expanded_area_ratio:.4f}"),
            ("Balanced Skew & Tip-Rake", f"Skew = {g.skew_tip_deg:.1f}° · Kappel i_tip/D = {tip_rk_d:+.4f}"),
            ("3D BEM / LL K_T, 10·K_Q, η_0", f"K_T = {bem.get('KT', ll.get('KT', 0.0)):.4f} · 10K_Q = {10*float(bem.get('KQ', ll.get('KQ', 0.0))):.4f} · η_0 = {bem.get('eta_0', ll.get('eta_viscous', 0.0)):.4f}"),
            ("Delivered Shaft Power P_D", f"{pd_kw:.2f} kW/shaft  (RPM = {res.spec.primary_condition.shaft_rpm or 0:.1f})"),
        ]
        if res.warnings:
            rows.append(("Naval-Arch Advisories", " | ".join(res.warnings[:2])))
        if rb_coup.get("enabled"):
            rows.append((
                "Two-Way RANS–BEM Coupling",
                f"w_T = {float(rb_coup.get('w_T', 0)):.3f} · t = {float(rb_coup.get('t', 0)):.3f} · η_R = {float(rb_coup.get('eta_R', 1)):.4f} · η_D = {float(rb_coup.get('eta_D', 0)):.4f}",
            ))
        if tw.get("enabled"):
            rows.append((
                "Twin-Screw Total & Swirl Check",
                f"2×Shaft = {float(tw.get('P_D_total_ship_kW', 2*pd_kw)):.1f} kW · Outward {float(tw.get('P_D_outward_total_kW', 0)):.1f} vs Inward {float(tw.get('P_D_inward_total_kW', 0)):.1f} kW · y = ±{float(tw.get('lateral_offset_y_m', 0)):.2f} m",
            ))
            tw_ac = ac.get("twin_acoustics") or {}
            if tw_ac:
                rows.append((
                    "Twin Synchro-Phasing (1×BPF)",
                    f"Δψ = {tw_ac.get('optimal_synchro_phase_deg', 0):.1f}° → {tw_ac.get('twin_synchro_optimal_1BPF_kPa', 0):.2f} kPa (vs {tw_ac.get('twin_inphase_0deg_1BPF_kPa', 0):.2f} kPa in-phase, -{tw_ac.get('synchro_pulse_reduction_pct', 0):.1f}%)",
                ))
        if mf_rep.get("enabled"):
            rows.append((
                "Co-Kriging (BEM + Viscous RANS)",
                f"LF={int(mf_rep.get('n_lf_evaluated', 0))} + HF={int(mf_rep.get('n_hf_evaluated', 0))} · ρ={float(mf_rep.get('rho', 1)):.2f} · R²={float(mf_rep.get('loocv_r2', 0)):.2f} · Saved {float(mf_rep.get('power_saved_hf_kW', 0)):+.1f} kW ({float(mf_rep.get('power_saved_hf_pct', 0)):+.2f}%)",
            ))
        elif c_opt.get("enabled"):
            p0_kw = float((c_opt.get("baseline_bem") or {}).get("P_D_kW") or pd_kw)
            sav_kw = float(c_opt.get("power_saved_kW") or 0.0)
            sav_pct = float(c_opt.get("power_saved_pct") or 0.0)
            d_pls = float(c_opt.get("pulse_reduction_kPa") or 0.0)
            rows.append((
                "Parametric Optimization vs 000",
                f"Baseline {p0_kw:.1f} kW → Saved {sav_kw:+.1f} kW ({sav_pct:+.2f}%) · ΔPulse {-d_pls:+.2f} kPa",
            ))
        if cpp_rep.get("enabled"):
            cb_d = cpp_rep.get("combinator") or {}
            cl_d = cpp_rep.get("collision_palm") or {}
            bl_d = cl_d.get("palm_bolts") or {}
            sv_d = cpp_rep.get("servo") or {}
            rows.append((
                "CPP Combinator, Bolts & Servo",
                f"Fuel -{float(cb_d.get('weighted_fuel_saving_pct', 0)):.1f}% vs PTO · Gap {float(cl_d.get('min_gap_over_sweep_mm', 0)):.1f} mm · {int(bl_d.get('n_bolts', 8))}×{bl_d.get('bolt_size', 'M36')} (SF={float(bl_d.get('SF_bolt', 0)):.2f}) · Servo {float(sv_d.get('peak_pressure_bar', 0)):.0f} bar ({float(sv_d.get('hpu_motor_power_kW', 0)):.1f} kW)",
            ))
        if noz_esd.get("nozzle") or noz_esd.get("esd"):
            nz_d = noz_esd.get("nozzle") or {}
            es_d = noz_esd.get("esd") or {}
            ne_txts = []
            if nz_d.get("enabled"):
                ne_txts.append(f"Nozzle {nz_d.get('profile', '19A')} K_Tn={float(nz_d.get('KT_nozzle', 0)):+.4f} (η_0d={float(nz_d.get('eta_0_ducted', 0)):.3f})")
            if es_d.get("enabled"):
                ne_txts.append(f"ESD saves {float(es_d.get('power_saving_pct', 0)):+.2f}% power")
            if ne_txts:
                rows.append(("Kort Nozzle & ESDs", " · ".join(ne_txts)))
        if cav_urn.get("urn"):
            urn_d = cav_urn["urn"]
            tvi_d = cav_urn.get("tip_vortex_cis") or {}
            eri_d = cav_urn.get("erosion") or {}
            rows.append((
                "Sheet-Cavity ERI, CIS & URN",
                f"CIS = {float(tvi_d.get('cis_overall_kn', 0)):.1f} kn · ERI = {float(eri_d.get('erosion_risk_index', 0)):.3f} ({str(eri_d.get('risk_classification', 'low')).upper()}) · URN = {float(urn_d.get('oaspl_dB_re_1uPa_1m', 0)):.1f} dB ({urn_d.get('notation', 'SILENT')} {float(urn_d.get('margin_to_limit_dB', 0)):+.1f} dB)",
            ))
            mit_d = cav_urn.get("mitigation") or {}
            if mit_d.get("improved"):
                rows.append((
                    "Closed-Loop ERI/URN Mitigation",
                    f"ERI {float(mit_d.get('initial_eri', 0)):.2f} → {float(mit_d.get('final_eri', 0)):.3f} (-{float(mit_d.get('eri_reduction_pct', 0)):.0f}%) · URN Δmargin {float(mit_d.get('urn_margin_gain_dB', 0)):+.1f} dB · AE/A0 {float(mit_d.get('initial_ae_a0', 0)):.3f} → {float(mit_d.get('final_ae_a0', 0)):.3f}",
                ))
        if rans_rep is not None:
            tr_deg = float((rans_rep.get("viscous_pitch_trim") or {}).get("delta_phi_deg") or 0.0)
            rows.append((
                "PyFluent 3D RANS Sign-Off",
                f"K_T={rans_rep['KT_rans']:.4f} · 10K_Q={rans_rep['10KQ_rans']:.4f} · η_0={rans_rep['eta_0_rans']:.4f} · Trim Δφ={tr_deg:+.2f}°",
            ))
        ft_fem = st.get("fillet_transient_fem") or {}
        rows.extend([
            ("3D Tet10 FEM & Fillet Fatigue", f"σ_vM = {float(st.get('max_von_mises_MPa') or 0.0):.1f} MPa · Fillet Kt = {float(ft_fem.get('Kt_fillet', 1.15)):.2f} · 10⁸-cyc SF = {float(ft_fem.get('transient_fatigue_sf', st.get('fatigue_safety_factor', 0.0))):.2f}"),
            ("Wageningen B-Series Baseline", bs_txt),
            (f"Class Scantlings ({res.spec.class_society})", f"{'PASS' if st.get('class_compliant', True) else 'FAIL'} · {res.spec.material} · Ice: {res.spec.ice_class}"),
            ("Hydro-Elastic Pre-Deformation", f"Tip δ = {float(st.get('tip_deflection_mm') or 0.0):.2f} mm · Twist Δφ = {float(st.get('tip_pitch_twist_deg') or 0.0):+.3f}°"),
        ])
        if mod.get("f_wet_hz"):
            fw1 = float(mod["f_wet_hz"][0])
            fd1 = float((mod.get("f_dry_hz") or [0.0])[0])
            m_sep = float(mod.get("min_separation_margin_pct") or 0.0)
            r_pass = "PASS" if mod.get("resonance_free_15pct_dnv", True) else "CHECK"
            rows.append((
                "Wet/Dry Modal & Campbell",
                f"{r_pass} · f1_wet = {fw1:.1f} Hz (dry {fd1:.1f} Hz) · BPF margin {m_sep:.1f}% (≥15%)",
            ))
        rows.extend([
            ("Spindle Torque (CPP Seam)", f"Q_s,hydro = {float(bem.get('Q_spindle_hydro_Nm') or 0.0):.1f} N·m · Q_s,cent = {float(st.get('Q_spindle_centrifugal_Nm') or 0.0):.1f} N·m"),
            ("Dry & Entrained-Water Inertia", f"m_blade = {float(st.get('blade_mass_kg') or 0.0):.1f} kg · J_dry = {float(st.get('J_dry_kgm2') or 0.0):.2f} · J_water = {float(st.get('J_water_kgm2') or 0.0):.2f} kg·m²"),
            ("1×BPF Hull Pressure Pulse", f"{float(ac.get('dp_1BPF_kPa') or 0.0):.2f} kPa  ({ac.get('hull_scattering_model', 'ISO 20283-5')} · limit {res.spec.max_pressure_pulse_kPa:.2f} kPa)"),
            (f"ISO 484 Class {res.spec.iso_class} & Balance", f"Pitch tol ±{float(iso.get('local_pitch_tol_pct') or 0.5):.2f}% · Ra ≤ {float(iso.get('max_roughness_Ra_um') or 3.0):.1f} µm"),
        ])
        self.kpi_table.set_rows(rows)

        g_arr = ll.get("G_nondim")
        self.rad_table.setRowCount(len(g.stations))
        for i, s in enumerate(g.stations):
            g_val = 100.0 * float(g_arr[i]) if g_arr is not None and i < len(g_arr) else 0.0
            vals = [
                f"{s.r_over_R:.3f}",
                f"{s.chord_m / g.D_m:.4f}",
                f"{s.pitch_over_D:.4f}",
                f"{math.degrees(s.phi_rad):.2f}",
                f"{s.skew_deg:.1f}",
                f"{1000.0 * s.t_max_m:.2f}",
                f"{s.f_over_c:.4f}",
                f"{s.cl_design:.3f}",
                f"{g_val:.3f}",
            ]
            for j, txt in enumerate(vals):
                self.rad_table.setItem(i, j, QtWidgets.QTableWidgetItem(txt))
        self.rad_table.resizeColumnsToContents()

        png = res.cad_files.get("drawing_png")
        if png and Path(png).is_file():
            pix = QtGui.QPixmap(str(png))
            if not pix.isNull():
                self.drawing_lab.setPixmap(pix.scaledToWidth(520, Qt.SmoothTransformation))

        opt_png = res.cad_files.get("multifidelity_png") or res.cad_files.get("parametric_optimization_png")
        if opt_png and Path(opt_png).is_file():
            opix = QtGui.QPixmap(str(opt_png))
            if not opix.isNull():
                self.opt_lab.setPixmap(opix.scaledToWidth(520, Qt.SmoothTransformation))
        else:
            self.opt_lab.setText("Run with 'Parametric Optimization' or 'Multi-Fidelity Co-Kriging' selected to generate diagnostic charts.")

        self.pareto_plot.populate_from_result(res)
        self.cavity_polar.populate_from_result(res)
        self.urn_plot.populate_from_result(res)
        self.campbell_plot.populate_from_result(res)
        self.rans_monitor.populate_from_result(res, rans_rep)

        self.files_lab.setText(breakable(f"Outputs written to: {self._out_dir()}"))

    def overlay_state(self) -> Dict[str, Any]:
        """Return active 3D viewport physics overlay toggles & Pareto preview geometry override."""
        return {
            "preview_geom": self._preview_pareto_geom,
            "show_cavity_3d": bool(self.ov_cavity_cb.isChecked()),
            "show_vortices_3d": bool(self.ov_vortex_cb.isChecked()),
            "show_nozzle_esd_3d": bool(self.ov_nozzle_cb.isChecked()),
        }

    def _on_pareto_candidate_clicked(self, cand: Dict[str, Any]) -> None:
        if self.last_result is None or not isinstance(cand, dict):
            return
        params_d = cand.get("params")
        if not isinstance(params_d, dict) or not params_d:
            return
        try:
            from hullres.blade import fspline

            p = fspline.FSplineBladeParameters.from_dict(params_d)
            geom_cand = fspline.build_fspline_geometry(
                p,
                self.last_result.spec,
                self.last_result.spec.primary_condition,
                wake=None,
            )
            geom_cand.disk_center_cfd_m = list(self.last_result.geometry_running.disk_center_cfd_m)
            self._preview_pareto_geom = geom_cand
            self._emit_3d_update()
        except Exception as exc:
            self.status_lab.setText(f"Could not reconstruct Pareto candidate preview: {exc}")

    def _on_restore_winner_3d(self) -> None:
        self._preview_pareto_geom = None
        self._emit_3d_update()

    def _inject_into_hull_vof(self) -> Dict[str, Any]:
        """Push the synthesized 3D propeller's open-water curve & radial loading G(r) into the Hull VOF solver config."""
        if self.last_result is None:
            return {}
        try:
            from hullres import propeller as pr_mod

            res = self.last_result
            out_d = self._out_dir()
            lam = max(float(getattr(self, "_design_scale", 1.0) or 1.0), 1.0)
            if hasattr(pr_mod, "inject_synthesized_blade_into_cfg"):
                info = pr_mod.inject_synthesized_blade_into_cfg(
                    self.prj.cfg,
                    res,
                    out_dir=out_d,
                    scale_ratio=lam,
                    enable_self_propulsion=True,
                )
            else:
                # Self-contained fallback if hullres.propeller.inject_synthesized_blade_into_cfg is not yet present
                out_d.mkdir(parents=True, exist_ok=True)
                g = res.geometry_running
                bem = res.bem3d_steady or {}
                ll = res.lifting_line or {}
                ow_d = bem.get("open_water_curve") or ll.get("open_water_curve") or {}
                csv_p = out_d / "synthesized_blade_open_water.csv"
                j_arr = list(ow_d.get("J") or [0.2, 0.6, 1.0])
                kt_arr = list(ow_d.get("KT") or [0.35, 0.20, 0.04])
                kq_arr = (
                    [0.1 * float(v) for v in ow_d["10KQ"]]
                    if ow_d.get("10KQ") is not None
                    else list(ow_d.get("KQ") or [0.045, 0.028, 0.008])
                )
                with open(csv_p, "w", newline="", encoding="utf-8") as fh:
                    fh.write(f"# Synthesized 3D Blade Z={g.Z} D={g.D_m:.4f}m P/D={g.pitch_07_over_D:.4f}\n")
                    w_csv = csv.writer(fh)
                    w_csv.writerow(["J", "KT", "KQ"])
                    for jv, ktv, kqv in zip(j_arr, kt_arr, kq_arr):
                        w_csv.writerow([f"{float(jv):.6f}", f"{float(ktv):.6f}", f"{float(kqv):.7f}"])

                pcfg = self.prj.cfg.setdefault("propeller", {})
                pcfg["enabled"] = True
                pcfg["self_propulsion"] = True
                pcfg["diameter"] = float(g.D_m) / lam
                if getattr(self.prj, "T", 0.0) and float(self.prj.T) > 1e-6:
                    pcfg["diameter_over_T"] = (float(g.D_m) / lam) / float(self.prj.T)
                pcfg["hub_ratio"] = float(g.hub_ratio)
                pcfg["hand"] = str(g.hand)
                pcfg["arrangement"] = "twin" if int(res.spec.n_propellers or 1) >= 2 else "single"
                xr_st = np.asarray(bem.get("r_over_R") if bem.get("r_over_R") is not None else [s.r_over_R for s in g.stations], dtype=float)
                dt_st = np.asarray(bem.get("dT_dr_Nm") if bem.get("dT_dr_Nm") is not None else np.ones_like(xr_st), dtype=float)
                dq_st = np.asarray(bem.get("dQ_dr_N") if bem.get("dQ_dr_N") is not None else np.ones_like(xr_st), dtype=float)
                xr_07 = np.array([s.r_over_R for s in g.stations], dtype=float)
                c07 = float(np.interp(0.70, xr_07, [s.chord_m / g.D_m for s in g.stations]))
                t07 = float(np.interp(0.70, xr_07, [s.t_over_c for s in g.stations]))
                pcfg["open_water"] = {
                    "source": "file",
                    "file": str(csv_p),
                    "Z": int(g.Z),
                    "AE_A0": float(g.expanded_area_ratio),
                    "P_D": float(g.pitch_07_over_D),
                    "chord_07_over_D": c07,
                    "thickness_07_over_c": t07,
                }
                pcfg["radial_loading"] = {
                    "r_over_R": xr_st.tolist(),
                    "dT_dr_weights": np.maximum(dt_st, 0.0).tolist(),
                    "dQ_dr_weights": np.maximum(dq_st, 0.0).tolist(),
                }
                info = {"open_water_file": str(csv_p), "diameter_model_m": float(g.D_m) / lam, "Z": int(g.Z)}

            self.prj.touch("propeller")
            g = res.geometry_running
            msg = (
                f"Injected synthesized 3D blade (Z={g.Z}, D={g.D_m:.3f} m, P/D={g.pitch_07_over_D:.3f}, "
                f"AE/A0={g.expanded_area_ratio:.3f}) into Hull VOF self-propulsion config."
            )
            self.status_lab.setText(msg)
            self.prj.message.emit(msg)
            return info if isinstance(info, dict) else {"injected": True}
        except Exception as exc:
            self.status_lab.setText(f"Hull VOF self-propulsion injection failed: {exc}")
            return {}

    def stop_workers(self) -> None:
        for w_attr in ("_worker", "_rans_worker"):
            w = getattr(self, w_attr, None)
            if w is not None and w.isRunning():
                w.quit()
                w.wait(1500)

    def _emit_3d_update(self) -> None:
        if self.last_result is None:
            return
        sc = str(self.scalar_combo.currentData() or "Solid bronze")
        pitch_deg = 0.1 * float(self.spindle_slider.value())
        unloaded = bool(self.unloaded_cb.isChecked())
        self.requestShowRotor3D.emit(self.last_result, sc, pitch_deg, unloaded)

    def _build_cfd_domain(self) -> None:
        if self.last_result is None:
            return
        step_in = self.last_result.cad_files.get("running_step")
        if not step_in or not Path(step_in).is_file():
            return
        try:
            from hullres.blade.cfd_openwater import OpenWaterCFDConfig, build_openwater_domain_cad

            out_step = self._out_dir() / "openwater_periodic_domain.step"
            info = build_openwater_domain_cad(step_in, self.last_result.geometry_running, out_step, OpenWaterCFDConfig(mode="periodic"))
            self.status_lab.setText(breakable(f"Built PyFluent 1/Z periodic domain STEP (BRep valid={info['brep_valid']}): {out_step}"))
        except Exception as exc:
            self.status_lab.setText(f"Could not build CFD domain STEP: {exc}")

    def _open_html_dossier(self) -> None:
        if self.last_result is None:
            return
        hp = self.last_result.cad_files.get("html")
        if hp and Path(hp).is_file():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(hp)))
