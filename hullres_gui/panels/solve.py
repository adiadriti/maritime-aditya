"""Solve page: solver settings, speed sweep, convergence auto-stop, run queue and live monitors."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from hullres import naval_arch as na
from hullres import yplus as yp_mod

try:
    from hullres import gpu as gpu_mod
except ImportError:  # pragma: no cover - defensive fallback while backend builds concurrently
    gpu_mod = None  # type: ignore[assignment]

try:
    from hullres import waves as waves_mod
except ImportError:  # pragma: no cover - defensive fallback while backend builds concurrently
    waves_mod = None  # type: ignore[assignment]

from .. import theme
from ..state import Project
from ..widgets import Card, Expander, KeyValueTable, ScrollPanel, button, caption, flow, hbox, ispin, pill, set_pill, set_silent, spin, title
from .solve_monitors import STOP_POLICIES, SolveMonitorsMixin, _hms, _plot_widget, pg

WAVE_SPECTRUM_CHOICES = [
    ("Regular 5th-Order Stokes head/oblique wave", "regular_stokes5"),
    ("Irregular JONSWAP sea state (coastal / fetch-limited)", "irregular_jonswap"),
    ("Irregular Pierson–Moskowitz sea state (fully developed)", "irregular_pm"),
]

WAVE_SCALE_CHOICES = [
    ("Model / domain scale", "model"),
    ("Full ship scale (Froude-scaled)", "ship"),
]

WAVE_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "spectrum": "regular_stokes5",
    "wave_height_m": 0.06,
    "wave_period_s": 1.25,
    "heading_deg": 180.0,
    "gamma": 3.3,
    "n_components": 24,
    "at_scale": "model",
}

_FALLBACK_GPU_CACHE: Optional[Dict[str, Any]] = None


def _detect_gpu_info() -> Dict[str, Any]:
    """Query ``hullres.gpu.detect_nvidia_gpu`` when available, with a fast cached fallback."""
    global _FALLBACK_GPU_CACHE
    if gpu_mod is not None and hasattr(gpu_mod, "detect_nvidia_gpu"):
        try:
            res = gpu_mod.detect_nvidia_gpu()
            if isinstance(res, dict):
                return res
        except Exception:
            pass
    if _FALLBACK_GPU_CACHE is not None:
        return dict(_FALLBACK_GPU_CACHE)
    info: Dict[str, Any] = {
        "available": False,
        "count": 0,
        "name": "",
        "vram_mib": 0,
        "driver": "",
        "label": "No NVIDIA GPU detected (CPU MPI)",
    }
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        lines = [ln.strip() for ln in (cp.stdout or "").splitlines() if ln.strip()]
        if cp.returncode == 0 and lines:
            parts = [p.strip() for p in lines[0].split(",")]
            name = parts[0] if parts else "NVIDIA GPU"
            vram = int(float(parts[1])) if len(parts) > 1 else 0
            drv = parts[2] if len(parts) > 2 else ""
            vram_gb = vram / 1024.0
            label = f"{len(lines)}× {name}" if len(lines) > 1 else name
            if vram_gb >= 1.0:
                label = f"{label} · {vram_gb:.0f} GB"
            info = {
                "available": True,
                "count": len(lines),
                "name": name,
                "vram_mib": vram,
                "driver": drv,
                "label": label,
            }
    except Exception:
        pass
    _FALLBACK_GPU_CACHE = info
    return dict(info)


def _solve_dispersion_k(omega: float, depth: float, g: float = 9.81) -> float:
    """Solve finite-depth linear dispersion ``omega^2 = g * k * tanh(k * h)`` for wave number ``k`` [1/m]."""
    if omega <= 0.0 or g <= 0.0:
        return 1e-6
    k = (omega * omega) / g
    h = max(float(depth), 1e-3)
    if k * h > 12.0:
        return k
    k = max(k, omega / math.sqrt(g * h))
    for _ in range(25):
        kh = min(k * h, 50.0)
        th = math.tanh(kh)
        f = g * k * th - omega * omega
        df = g * (th + kh * (1.0 - th * th))
        if abs(df) < 1e-15:
            break
        dk = f / df
        k = max(1e-9, k - dk)
        if abs(dk) <= 1e-12 * k:
            break
    return k


def _stawave2_rao_per_amp2(omega: float, V_ms: float, L: float, B: float, T: float, CB: float, rho: float, g: float,
                           heading_deg: float, depth: float) -> float:
    """ITTC 7.5-02-07-02.2 STAWAVE-2 transfer function ``R_AW(omega) / zeta_a^2`` [N / m^2] in bow/head waves."""
    cos_head = -math.cos(math.radians(float(heading_deg)))  # +1.0 for 180 deg head waves, 0 at beam
    if cos_head <= 0.02 or L <= 1e-6 or B <= 1e-6 or T <= 1e-6:
        return 0.0
    k = _solve_dispersion_k(omega, depth, g)
    lam = 2.0 * math.pi / max(k, 1e-9)
    fn = max(float(V_ms) / math.sqrt(g * L), 0.01)
    cb = min(max(float(CB), 0.42), 0.90)
    kyy = 0.25
    w_bar = (math.sqrt(L / g) * (kyy ** (1.0 / 3.0)) / max(1.17 * (fn ** 0.143), 0.15)) * omega
    w_bar = max(w_bar, 1e-4)
    if w_bar < 1.0:
        b1, d1 = 11.0, 14.0
    else:
        b1 = -8.5
        d1 = max(-566.0 * ((L / max(B, 1e-6)) ** -2.66) * 6.0, -80.0)
    r1_bar = (w_bar ** b1) * math.exp((b1 / d1) * (1.0 - (w_bar ** d1)))
    a1 = 60.3 * (cb ** 1.34) * ((4.0 * kyy) ** 2) * ((0.87 / cb) ** (1.0 + fn))
    raw_motion = 4.0 * rho * g * (B * B / L) * a1 * r1_bar * (fn ** 1.5 + 0.12) * (cos_head ** 1.5)
    # Short-wave bow diffraction / reflection component R_AWR
    if lam <= 2.5 * L:
        arg = -4.0 * math.pi * ((T / max(lam, 1e-6)) - (T / (2.5 * L)))
        alpha_t = 1.0 - math.exp(max(arg, -60.0))
    else:
        alpha_t = 0.0
    f1 = 0.692 * ((max(V_ms, 0.0) / math.sqrt(g * T)) ** 0.769) + 1.81 * (cb ** 6.95)
    raw_refl = 0.5 * rho * g * B * max(alpha_t, 0.0) * (1.0 + f1) * cos_head
    return max(0.0, raw_motion + raw_refl)


def _fallback_wave_summary(cfg: dict, hyd_info: Dict[str, float], V_ms: float, scale: float) -> Dict[str, Any]:
    """Local wave dispersion + encounter frequency + ITTC STAWAVE-2 fallback when ``hullres.waves`` is unavailable."""
    wcfg = cfg.get("waves") or {}
    spec = str(wcfg.get("spectrum") or "regular_stokes5").strip().lower()
    at_scale = str(wcfg.get("at_scale") or "model").strip().lower()
    lam_scale = max(float(scale or 1.0), 1.0)
    h_in = max(float(wcfg.get("wave_height_m", 0.06) or 0.06), 1e-4)
    t_in = max(float(wcfg.get("wave_period_s", 1.25) or 1.25), 0.05)
    beta_deg = float(wcfg.get("heading_deg", 180.0) if wcfg.get("heading_deg") is not None else 180.0)
    gamma = max(float(wcfg.get("gamma", 3.3) or 3.3), 1.0)
    n_comp = max(int(wcfg.get("n_components", 24) or 24), 8)

    if at_scale == "ship" and lam_scale > 1.0 + 1e-9:
        h_mod = h_in / lam_scale
        t_mod = t_in / math.sqrt(lam_scale)
    else:
        h_mod = h_in
        t_mod = t_in

    g = float(hyd_info.get("g", 9.81))
    rho = float(hyd_info.get("rho", 998.2))
    L = float(hyd_info.get("LWL", 3.0))
    B = float(hyd_info.get("BWL", 0.15 * L))
    T = float(hyd_info.get("T", 0.06 * L))
    CB = float(hyd_info.get("CB", 0.60))
    depth = float(hyd_info.get("depth", max(6.0 * T, L)))

    omega = 2.0 * math.pi / t_mod
    k = _solve_dispersion_k(omega, depth, g)
    wavelength = 2.0 * math.pi / max(k, 1e-9)
    steepness = h_mod / max(wavelength, 1e-9)
    omega_e = abs(omega - k * float(V_ms) * math.cos(math.radians(beta_deg)))
    f_e = omega_e / (2.0 * math.pi)

    if spec.startswith("regular"):
        zeta_a = 0.5 * h_mod
        r_aw = _stawave2_rao_per_amp2(omega, V_ms, L, B, T, CB, rho, g, beta_deg, depth) * (zeta_a ** 2)
    else:
        w_p = omega
        ws = np.linspace(0.45 * w_p, 2.8 * w_p, max(n_comp, 48))
        s_pm = (5.0 / 16.0) * (h_mod ** 2) * (w_p ** 4) * (ws ** -5) * np.exp(-1.25 * ((ws / w_p) ** -4))
        if "jonswap" in spec and gamma > 1.0 + 1e-6:
            sig = np.where(ws <= w_p, 0.07, 0.09)
            r_exp = np.exp(-0.5 * (((ws - w_p) / (sig * w_p)) ** 2))
            c_norm = max(1.0 - 0.287 * math.log(gamma), 0.2)
            s_eta = c_norm * s_pm * (gamma ** r_exp)
        else:
            s_eta = s_pm
        rao = np.array([
            _stawave2_rao_per_amp2(float(wi), V_ms, L, B, T, CB, rho, g, beta_deg, depth)
            for wi in ws
        ], dtype=float)
        r_aw = float(2.0 * np.trapezoid(s_eta * rao, ws))

    return {
        "spectrum": spec,
        "wave_height_model_m": h_mod,
        "wave_period_model_s": t_mod,
        "wavelength_m": wavelength,
        "steepness": steepness,
        "encounter_freq_hz": f_e,
        "encounter_period_s": (1.0 / f_e) if f_e > 1e-9 else float("inf"),
        "R_AW_mean_N": r_aw,
    }


def _set_combo_data_silent(cb: QtWidgets.QComboBox, data_val: str) -> None:
    cb.blockSignals(True)
    try:
        idx = cb.findData(data_val)
        if idx >= 0:
            cb.setCurrentIndex(idx)
    finally:
        cb.blockSignals(False)


def _register_solve_card_help() -> None:
    """Register '?' card help metadata for GPU acceleration and Open-Channel Waves cards."""
    waves_key = "OPEN-CHANNEL WAVES — STOKES-5 & JONSWAP SEA STATE"
    run_settings_extra = [
        (
            "Enable Ansys Fluent 2026 R1 GPU acceleration (NVIDIA RTX)",
            "GPGPU = native Ansys Fluent CUDA / NVIDIA RTX multi-GPU solver",
            "Switches Fluent 2026 R1 onto its native NVIDIA RTX GPU pressure-based VOF solver when supported hardware is present, "
            "falling back cleanly to CPU MPI otherwise.",
        ),
        (
            "GPU status",
            "",
            "Live hardware readiness badge and detected NVIDIA GPU model, VRAM capacity, and driver version.",
        ),
    ]
    waves_items = [
        (
            "Enable Open-Channel wave generation and added resistance in waves (transient VOF)",
            "VOF = volume of fluid open-channel wave boundary condition",
            "Enables transient open-channel incident wave generation at the pressure-inlet boundary and tracks time-averaged total "
            "and wave-added resistance R_AW.",
        ),
        (
            "Wave spectrum",
            "",
            "Selects deterministic 5th-order Stokes regular waves or irregular Pierson–Moskowitz / JONSWAP coastal sea states.",
        ),
        (
            "Wave inputs at",
            "",
            "Specifies whether wave height and period are entered directly at model/domain scale or at full ship scale (Froude-scaled "
            "automatically by λ and √λ).",
        ),
        (
            "Wave height H / H_s · period T / T_p",
            "H = regular crest-to-trough height, H_s = significant wave height, T / T_p = wave or spectral peak period",
            "Sets incident wave height [m] and wave period [s] for dispersion, free-surface cell sizing, and Fluent open-channel wave BC.",
        ),
        (
            "Heading β (180° = head waves)",
            "",
            "Wave propagation encounter angle relative to ship course: 180° represents pure head seas into the bow, 150°–165° bow-quartering seas.",
        ),
        (
            "JONSWAP γ · spectral components",
            "JONSWAP = Joint North Sea Wave Project peak-enhancement factor γ",
            "Controls spectral peak sharpness γ (3.3 standard North Sea) and number of superposed wave components N for irregular sea states.",
        ),
    ]
    try:
        from .. import help as _help_mod
        from .. import help_data as _help_data

        for mapping in (_help_data.RUN_CARD_TOPIC, _help_data.CARD_TOPIC, _help_mod.CARD_TOPIC):
            mapping[waves_key] = "solve_settings"
        for items_map in (_help_data.RUN_ITEMS, _help_data.ITEMS, _help_mod.ITEMS):
            rs_list = list(items_map.get("RUN SETTINGS") or [])
            rs_have = {r[0] for r in rs_list}
            items_map["RUN SETTINGS"] = rs_list + [r for r in run_settings_extra if r[0] not in rs_have]
            wv_list = list(items_map.get(waves_key) or [])
            wv_have = {r[0] for r in wv_list}
            items_map[waves_key] = wv_list + [r for r in waves_items if r[0] not in wv_have]
        tcards = _help_mod.TOPIC_CARDS.setdefault("solve_settings", [])
        if waves_key not in tcards:
            tcards.append(waves_key)
    except Exception:
        pass


_register_solve_card_help()

MOTION_CHOICES = [
    ("captive", "Captive (fixed attitude)"),
    ("quasi_static", "Quasi-static sinkage & trim (mesh sequence)"),
    ("dfbi", "Transient 2-DOF DFBI (free heave & pitch)"),
]

TURB_CHOICES = ["sst", "k-omega-bsl", "k-omega-geko", "k-epsilon-realizable", "spalart-allmaras"]
WALL_CHOICES = ["default", "enhanced-wall-treatment", "scalable-wall-functions", "menter-lechner"]
VOF_SCHEMES = ["compressive", "modified-hric", "hric", "first-order-upwind", "second-order-upwind"]
IFACE_CHOICES = ["sharp", "sharp/dispersed", "dispersed"]
PRESSURE_CHOICES = ["modified-body-force-weighted", "body-force-weighted", "presto!", "second-order"]
MOM_CHOICES = ["second-order-upwind", "first-order-upwind", "bounded-central-differencing", "quick"]
GRAD_CHOICES = ["green-gauss-node-based", "least-square-cell-based", "green-gauss-cell-based"]


class SolvePanel(ScrollPanel, SolveMonitorsMixin):
    requestRun = Signal(list)
    requestStop = Signal()
    requestTerminate = Signal()
    requestQueue = Signal(str)           # add | start | remove | requeue | clear | open | load
    alertsChanged = Signal(bool, bool)   # tell me when a run ends, with a sound

    def __init__(self, prj: Project, parent=None):
        super().__init__(parent)
        _register_solve_card_help()
        self.prj = prj
        self._report_file: Optional[Path] = None
        self._progress_dirty = False
        self._monitors_dirty = False
        self.add(title("Solve", "Fluent VOF open channel, SST, coupled pseudo-transient; the monitors refresh while it runs."))
        c = Card("Run settings")
        self.motion = QtWidgets.QComboBox()
        for key, label in MOTION_CHOICES:
            self.motion.addItem(label, key)
        self.iters = ispin(1, 200000, 100)
        self.tsf = spin(0.001, 10, 0.05, 3)
        self.procs = ispin(1, 4096)
        self.prec = QtWidgets.QComboBox()
        self.prec.addItems(["double", "single"])
        self.gpu_cb = QtWidgets.QCheckBox("Use Fluent GPU acceleration")
        self.gpu_cb.setToolTip("Enable Ansys Fluent 2026 R1 GPU acceleration (NVIDIA RTX)")
        self.gpu_pill = pill("CPU MPI", "neutral")
        self.gpu_status_lab = caption("")
        self.show_win = QtWidgets.QCheckBox("Show the Fluent window")
        self.show_win.setToolTip("show the Fluent window while it runs (ui_mode gui)")
        self.autosave = ispin(0, 100000, 100)
        self.retry = QtWidgets.QCheckBox("Retry with half the time-scale factor")
        self.retry.setToolTip("after a blow-up, go back to a healthy state and retry with half the time-scale factor")
        c.row("Hull motion", self.motion)
        c.row("Iterations", self.iters)
        c.row("Pseudo time-scale factor", self.tsf)
        c.widget_row(self.retry)
        c.row("Solver processes", self.procs)
        c.row("Precision", self.prec)
        c.widget_row(self.gpu_cb)
        c.row("GPU status", hbox(self.gpu_pill, self.gpu_status_lab, stretch_last=True))
        c.row("Autosave every", self.autosave)
        c.widget_row(self.show_win)
        self.add(c)

        wc = Card("Open-channel waves — Stokes-5 & JONSWAP sea state")
        self.waves_on = QtWidgets.QCheckBox("Open-channel waves and added resistance")
        self.waves_on.setToolTip("Enable Open-Channel wave generation and added resistance in waves (transient VOF)")
        self.wave_spec = QtWidgets.QComboBox()
        for label, key in WAVE_SPECTRUM_CHOICES:
            self.wave_spec.addItem(label, key)
        self.wave_spec.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.wave_spec.setMinimumContentsLength(22)
        self.wave_scale = QtWidgets.QComboBox()
        for label, key in WAVE_SCALE_CHOICES:
            self.wave_scale.addItem(label, key)
        self.wave_scale.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.wave_scale.setMinimumContentsLength(22)
        self.wave_h = spin(0.001, 30.0, 0.01, 4, "m")
        self.wave_t = spin(0.10, 30.0, 0.05, 3, "s")
        self.wave_dir = spin(0.0, 180.0, 15.0, 1, "°")
        self.wave_gamma = spin(1.0, 7.0, 0.1, 2, "")
        self.wave_ncomp = ispin(8, 64, 4)
        self.wave_summary_lab = caption("Calm water (waves disabled).")
        wc.widget_row(self.waves_on)
        wc.row("Wave spectrum", self.wave_spec)
        wc.row("Wave inputs at", self.wave_scale)
        wc.row("Wave height H / H_s · period T / T_p", hbox(self.wave_h, self.wave_t, stretch_last=True))
        wc.row("Heading β (180° = head waves)", self.wave_dir)
        wc.row("JONSWAP γ · spectral components", hbox(self.wave_gamma, self.wave_ncomp, stretch_last=True))
        wc.widget_row(self.wave_summary_lab)
        self.add(wc)

        sw = Card("Speed sweep — resistance curve")
        self.sw_on = QtWidgets.QCheckBox("Speed sweep on a shared mesh")
        self.sw_on.setToolTip("run a speed sweep on one mesh (sized for the top speed) → resistance curve")
        sw.widget_row(self.sw_on)
        self.sw_unit = QtWidgets.QComboBox()
        self.sw_unit.addItems(["m/s", "kn", "Fn"])
        self.sw_mode = QtWidgets.QComboBox()
        self.sw_mode.addItems(["range", "list"])
        sw.row("Unit / definition", hbox(self.sw_unit, self.sw_mode))
        self.sw_min = spin(0.001, 1e4, 0.05, 4)
        self.sw_max = spin(0.001, 1e4, 0.05, 4)
        self.sw_n = ispin(2, 50)
        sw.row("Range min / max / points", hbox(self.sw_min, self.sw_max, self.sw_n))
        self.sw_list = QtWidgets.QLineEdit()
        self.sw_list.setPlaceholderText("comma separated, e.g. 1.0, 1.2, 1.452, 1.6")
        sw.row("List", self.sw_list)
        self.sw_design = QtWidgets.QCheckBox("include the design speed")
        self.sw_iters = ispin(0, 200000, 100)
        self.sw_iters.setSpecialValueText("same as above")
        sw.row("Iterations per speed", hbox(self.sw_iters, self.sw_design))
        self.sw_table = QtWidgets.QTableWidget(0, 5)
        self.sw_table.setHorizontalHeaderLabels(["#", "V [m/s]", "V [kn]", "Fn", "hull y+ (est.)"])
        self.sw_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.sw_table.verticalHeader().setVisible(False)
        self.sw_table.setMinimumHeight(170)
        self.sw_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.sw_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        sw.widget_row(self.sw_table)
        self.sw_lab = QtWidgets.QLabel("—")
        self.sw_lab.setWordWrap(True)
        sw.widget_row(self.sw_lab)
        sw.widget_row(caption("One mesh serves the whole sweep and is sized for its highest speed. Before the sweep starts you are asked whether to "
                              "remesh for that speed or to go on with the mesh that is there."))
        sw.widget_row(hbox(
            button("Run speed sweep", lambda: self.requestRun.emit(["hydro", "check", "geometry", "mesh", "sweep", "report"]),
                   primary=True, tip="hydro → check → geometry → mesh → sweep → report"),
            button("Sweep on the existing mesh", lambda: self.requestRun.emit(["sweep", "report"]),
                   tip="Re-uses <work_dir>/mesh; the hydro stage must have been run with the sweep enabled"),
            stretch_last=True,
        ))
        self.add(sw)

        adv = Card("Advanced Fluent settings")
        self.adv = {}
        for key, label, choices in (
            ("turbulence_model", "Turbulence model", TURB_CHOICES),
            ("wall_treatment", "Near-wall treatment", WALL_CHOICES),
            ("vof_scheme", "VOF scheme", VOF_SCHEMES),
            ("interface_type", "Interface type", IFACE_CHOICES),
            ("pressure_scheme", "Pressure scheme", PRESSURE_CHOICES),
            ("momentum_scheme", "Momentum scheme", MOM_CHOICES),
            ("turbulence_scheme", "Turbulence scheme", MOM_CHOICES[:2]),
            ("gradient_scheme", "Gradient scheme", GRAD_CHOICES),
        ):
            cb = QtWidgets.QComboBox()
            cb.addItems(choices)
            cb.currentTextChanged.connect(lambda v, k=key: self._set_adv(k, v))
            adv.row(label, cb)
            self.adv[key] = cb
        for key, label in (
            ("anti_diffusion", "interfacial anti-diffusion"),
            ("curvature_correction", "curvature correction"),
            ("production_limiter", "production limiter"),
            ("warped_face_gradient_correction", "warped-face gradient correction"),
            ("turbulence_damping", "free-surface turbulence damping"),
        ):
            ck = QtWidgets.QCheckBox(label)
            ck.toggled.connect(lambda v, k=key: self._set_adv(k, bool(v)))
            adv.widget_row(ck)
            self.adv[key] = ck
        for key, label, lo, hi, dec in (
            ("turbulence_damping_factor", "Turbulence damping factor", 0.0, 1000.0, 1),
            ("anti_diffusion_factor", "Anti-diffusion factor", 0.0, 2.0, 2),
            ("urf_pressure", "URF pressure", 0.05, 1.0, 2),
            ("urf_momentum", "URF momentum", 0.05, 1.0, 2),
            ("urf_volume_fraction", "URF volume fraction", 0.05, 1.0, 2),
        ):
            s = spin(lo, hi, 1.0 if key == "turbulence_damping_factor" else 0.05, dec)
            s.valueChanged.connect(lambda v, k=key: self._set_adv(k, float(v)))
            adv.row(label, s)
            self.adv[key] = s
        self.vof_cut = QtWidgets.QLineEdit()
        self.vof_cut.editingFinished.connect(lambda: self._set_adv("vof_cutoff", float(self.vof_cut.text() or 1e-8)))
        adv.row("VOF cutoff", self.vof_cut)
        self.turb_i = spin(0.001, 0.5, 0.01, 3)
        self.turb_l = spin(0.001, 1.0, 0.005, 3)
        adv.row("Inlet turbulence: intensity / length [× L]", hbox(self.turb_i, self.turb_l))
        self.turb_i.valueChanged.connect(lambda v: self._set_turb("intensity", float(v)))
        self.turb_l.valueChanged.connect(lambda v: self._set_turb("length_scale_L", float(v)))
        adv.widget_row(hbox(button("Reset to workshop defaults", self._reset_adv), stretch_last=True))
        adv.widget_row(caption("Defaults are the Ansys workshop settings (k-ω SST, implicit VOF, compressive scheme, sharp interface with anti-diffusion, "
                               "modified body-force-weighted pressure). The formulation stays steady unless DFBI motion is selected."))
        self.expander = Expander(
            "Advanced Fluent settings (turbulence, VOF, numerics)", adv,
            "Folded by default: the run uses the Fluent/workshop defaults unless you open this and change something.",
        )
        self.add(self.expander)

        cv = Card("Convergence marks and auto-stop")
        self.cv_policy = QtWidgets.QComboBox()
        for key, label in STOP_POLICIES:
            self.cv_policy.addItem(label, key)
        self.cv_policy.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cv_policy.setMinimumContentsLength(22)
        cv.row("When to stop", self.cv_policy)
        self.cv_res = QtWidgets.QLineEdit()
        self.cv_res.setMaximumWidth(110)
        cv.row("Numerical: all residuals below", self.cv_res)
        self.cv_qty = QtWidgets.QComboBox()
        self.cv_qty.setEditable(True)
        self.cv_qty.addItems(["cd_drag", "rt_drag_force", "cf_friction", "cz_vertical", "cm_pitch"])
        cv.row("Engineering: quantity", self.cv_qty)
        self.cv_window = ispin(10, 5000, 50)
        self.cv_tol = spin(0.01, 20.0, 0.1, 2, "%")
        self.cv_min = ispin(1, 100000, 50)
        cv.row("Window [iterations] / band tolerance", hbox(self.cv_window, self.cv_tol))
        cv.row("Not before iteration", self.cv_min)
        cv.widget_row(caption("Numerical convergence: every scaled residual (continuity, momentum, k, ω, volume fraction) is below the target "
                              "(Fluent's default is 1e-3). Engineering convergence: the quantity stays inside the band over the window, its two "
                              "half-window means differ by less than half the band and the linear trend across the window is below a quarter of it "
                              "(no drift, no steady ramp). The marks are shown live below; the policy decides whether the solve stops early or runs "
                              "the full iteration count."))
        self.add(cv)

        r = Card("Run")
        self.run_solver_btn = button("Run solver + post", lambda: self.requestRun.emit(["solve", "post", "report"]),
                                     primary=True, tip="solve → post → reports on the existing mesh")
        self.run_all_btn = button("Run everything", self._run_everything)
        r.widget_row(hbox(self.run_solver_btn, self.run_all_btn, stretch_last=True))
        self.run_lab = pill("idle", "neutral")
        self.stop_btn = button("Stop…", self.requestStop.emit, danger=True, tip="Stop now and keep or discard the current state, or stop after the stage")
        self.term_btn = button("Terminate…", self.requestTerminate.emit, danger=True, tip="Kill the Fluent session at once; keep or delete the files on disk")
        self.stop_btn.setEnabled(False)
        self.term_btn.setEnabled(False)
        r.widget_row(hbox(self.run_lab, self.stop_btn, self.term_btn, stretch_last=True))
        self.cont_iters = ispin(1, 200000, 100)
        self.cont_iters.setValue(int((prj.cfg.get("solver") or {}).get("continue_iterations") or 500))
        self.cont_iters.valueChanged.connect(lambda v: self._set("continue_iterations", int(v)))
        self.cont_btn = button("Continue the solve", lambda: self.requestRun.emit(["continue", "post", "report"]),
                               tip="Start Fluent, read the saved state of the last solve and run the iterations given here; then post-process and report")
        r.row("Continue for", hbox(self.cont_iters, QtWidgets.QLabel("more iterations"), self.cont_btn, stretch_last=True))
        self.cont_lab = QtWidgets.QLabel("Nothing to continue yet: no solve has been saved in the output folder.")
        self.cont_lab.setObjectName("hint")
        self.cont_lab.setWordWrap(True)
        r.widget_row(self.cont_lab)
        self.cont_btn.setEnabled(False)
        self.alert_on = QtWidgets.QCheckBox("tell me when a run or the queue ends")
        self.alert_on.setToolTip("A Windows notification appears and the button of this program in the taskbar flashes until you look at the window")
        self.alert_sound = QtWidgets.QCheckBox("with a sound")
        for cb in (self.alert_on, self.alert_sound):
            cb.toggled.connect(lambda _v: self.alertsChanged.emit(self.alert_on.isChecked(), self.alert_sound.isChecked()))
        r.widget_row(flow(self.alert_on, self.alert_sound))
        self.add(r)

        from hullres import runqueue as rq

        qc = Card("Run queue")
        qc.widget_row(caption("Line up several runs and let them go one after the other, overnight for example. Each entry is a copy of the whole "
                              "set-up as it is now, with its own output folder: change the draught, the speed or the hull and add it again. A run "
                              "that fails does not stop the queue; Stop… ends the running entry and leaves the rest waiting."))
        self.q_kind = QtWidgets.QComboBox()
        for key, (_stages, words) in rq.KINDS.items():
            self.q_kind.addItem(words, key)
        self.q_name = QtWidgets.QLineEdit()
        self.q_name.setPlaceholderText("a name for this entry (optional): for example 'design draught, 12 kn'")
        qc.row("What to run", self.q_kind)
        qc.row("Name", self.q_name)
        qc.widget_row(flow(
            button("Add this set-up to the queue", lambda: self.requestQueue.emit("add"), tip="A copy of the whole set-up, with its own output folder"),
            button("Start the queue", lambda: self.requestQueue.emit("start"), primary=True, tip="Run every waiting entry, one after the other"),
        ))
        self.q_table = QtWidgets.QTableWidget(0, 5)
        self.q_table.setHorizontalHeaderLabels(["#", "Entry", "What", "State", "Result"])
        self.q_table.verticalHeader().setVisible(False)
        self.q_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.q_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.q_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.q_table.setMinimumHeight(170)
        qc.widget_row(self.q_table)
        qc.widget_row(flow(
            button("Remove", lambda: self.requestQueue.emit("remove"), tip="Take the selected entry out of the queue (its files stay on disk)"),
            button("Run again", lambda: self.requestQueue.emit("requeue"), tip="Let the selected entry wait again"),
            button("Clear finished", lambda: self.requestQueue.emit("clear"), tip="Take every entry that has ended out of the list"),
            button("Open folder", lambda: self.requestQueue.emit("open"), tip="The output folder of the selected entry: mesh, case, results, reports"),
            button("Load into the pages", lambda: self.requestQueue.emit("load"),
                   tip="Open the selected entry's set-up and results as the project (unsaved): every page then shows that run"),
        ))
        self.q_lab = QtWidgets.QLabel("The queue is empty.")
        self.q_lab.setWordWrap(True)
        qc.widget_row(self.q_lab)
        self.add(qc)

        pcard = Card("Simulation progress")
        self.prog_bar = QtWidgets.QProgressBar()
        self.prog_bar.setObjectName("bigProgress")
        self.prog_bar.setRange(0, 1000)
        self.prog_bar.setValue(0)
        self.prog_bar.setTextVisible(True)
        self.prog_bar.setFormat("idle")
        self.prog_bar.setFixedHeight(24)
        self.prog_bar.setStyleSheet(
            f"QProgressBar#bigProgress {{ max-height: 24px; min-height: 24px; background: #ECEAE4; border: 1px solid {theme.C['ink_300']}; "
            f"text-align: center; color: #111827; font-weight: 700; }} QProgressBar#bigProgress::chunk {{ background: #F59E0B; }}"
        )
        pcard.widget_row(self.prog_bar)
        self.prog_stage = pill("idle", "neutral")
        self.conv_num = pill("numerical: —", "neutral")
        self.conv_eng = pill("engineering: —", "neutral")
        pcard.widget_row(hbox(self.prog_stage, self.conv_num, self.conv_eng, stretch_last=True))
        self.conv_box = QtWidgets.QFrame()
        self.conv_box.setObjectName("callout")
        cl = QtWidgets.QVBoxLayout(self.conv_box)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(4)
        cl_lab = QtWidgets.QLabel("WHAT THE CHECKS SAY")
        cl_lab.setObjectName("calloutLabel")
        self.conv_text = QtWidgets.QLabel("The checks start with the first iteration of the solve.")
        self.conv_text.setObjectName("calloutText")
        self.conv_text.setWordWrap(True)
        self.conv_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cl.addWidget(cl_lab)
        cl.addWidget(self.conv_text)
        pcard.widget_row(self.conv_box)
        self.prog_table = KeyValueTable()
        self.prog_table.setMinimumHeight(300)
        self.prog_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.prog_table.setWordWrap(True)
        self.prog_table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        pcard.widget_row(self.prog_table)
        self.plot_res = _plot_widget("Scaled residuals (from the Fluent transcript)", "iteration", "residual", 220)
        if pg is not None:
            self.plot_res.setLogMode(x=False, y=True)
        pcard.widget_row(self.plot_res)
        pcard.widget_row(caption("The bar is the whole run (finished stages plus the fraction of the current one). The ETA follows the measured "
                                 "seconds per iteration; Fluent's own remaining-time estimate is listed too. The two pills are the convergence marks."))
        self.add(pcard)
        self._last_progress: dict = {}
        self._res_hist = {"it": [], "res": {}}
        self._res_drawn = 0.0

        m = Card("Monitors (report file, refreshed while running)")
        self.plot_cd = _plot_widget("Drag / friction coefficient", "iteration", "coefficient")
        self.plot_f = _plot_widget("Force reports", "iteration", "N")
        self.plot_y = _plot_widget("Wall y+ on the hull", "iteration", "y+")
        m.widget_row(self.plot_cd)
        m.widget_row(self.plot_f)
        m.widget_row(self.plot_y)
        m.widget_row(hbox(button("Export monitors (CSV)", lambda: self.export_monitors("csv")),
                          button("Export monitors (JSON)", lambda: self.export_monitors("json")), stretch_last=True))
        m.widget_row(caption("Right-click any chart for the export of its curves; the buttons export every column of the report file."))
        self.add(m)
        self.finish()

        self.motion.currentIndexChanged.connect(self._set_motion)
        self.cv_policy.currentIndexChanged.connect(lambda _i: self._set_cv("stop_on", self.cv_policy.currentData()))
        self.cv_res.editingFinished.connect(self._cv_res_edited)
        self.cv_qty.currentTextChanged.connect(lambda v: self._set_cv("quantity", str(v).strip() or "cd_drag"))
        self.cv_window.valueChanged.connect(lambda v: self._set_cv("window", int(v)))
        self.cv_tol.valueChanged.connect(lambda v: self._set_cv("tolerance_pct", float(v)))
        self.cv_min.valueChanged.connect(lambda v: self._set_cv("min_iterations", int(v)))
        self._tick = QtCore.QTimer(self)
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self._on_tick)
        self.iters.valueChanged.connect(lambda v: self._set("iterations", int(v)))
        self.tsf.valueChanged.connect(lambda v: self._set("time_scale_factor", float(v)))
        self.retry.toggled.connect(self._set_retry)
        self.procs.valueChanged.connect(lambda v: self._set("processor_count", int(v)))
        self.prec.currentTextChanged.connect(lambda v: self._set("precision", v))
        self.gpu_cb.toggled.connect(lambda v: self._set("gpu", bool(v)))
        self.show_win.toggled.connect(self._show_window)
        self.autosave.valueChanged.connect(lambda v: self._set("autosave_every", int(v)))
        self.waves_on.toggled.connect(lambda v: self._set_wave("enabled", bool(v)))
        self.wave_spec.currentIndexChanged.connect(lambda _i: self._set_wave("spectrum", str(self.wave_spec.currentData() or "regular_stokes5")))
        self.wave_scale.currentIndexChanged.connect(lambda _i: self._set_wave("at_scale", str(self.wave_scale.currentData() or "model")))
        self.wave_h.valueChanged.connect(lambda v: self._set_wave("wave_height_m", float(v)))
        self.wave_t.valueChanged.connect(lambda v: self._set_wave("wave_period_s", float(v)))
        self.wave_dir.valueChanged.connect(lambda v: self._set_wave("heading_deg", float(v)))
        self.wave_gamma.valueChanged.connect(lambda v: self._set_wave("gamma", float(v)))
        self.wave_ncomp.valueChanged.connect(lambda v: self._set_wave("n_components", int(v)))
        self.sw_on.toggled.connect(lambda v: self.prj.set_sweep(enabled=bool(v)))
        self.sw_unit.currentTextChanged.connect(lambda v: self.prj.set_sweep(unit=v))
        self.sw_mode.currentTextChanged.connect(lambda _v: self._sweep_mode())
        self.sw_min.valueChanged.connect(lambda v: self.prj.set_sweep(speed_min=float(v)))
        self.sw_max.valueChanged.connect(lambda v: self.prj.set_sweep(speed_max=float(v)))
        self.sw_n.valueChanged.connect(lambda v: self.prj.set_sweep(n_speeds=int(v)))
        self.sw_list.editingFinished.connect(self._sweep_list)
        self.sw_design.toggled.connect(lambda v: self.prj.set_sweep(include_design_speed=bool(v)))
        self.sw_iters.valueChanged.connect(lambda v: self.prj.set_sweep(iterations_per_speed=int(v) or None))
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(3000)
        self.timer.timeout.connect(self._on_monitor_timer)
        prj.changed.connect(self.refresh)
        self.refresh("")

    def _run_everything(self) -> None:
        import run_hull_resistance as pipe

        self.requestRun.emit(pipe.default_stages(self.prj.to_cfg()))

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        if self._progress_dirty:
            self._progress_dirty = False
            self._refresh_progress_table()
            self._draw_residuals()
        if self._monitors_dirty:
            self._monitors_dirty = False
            self.refresh_monitors()

    def _set_motion(self, _i: int = 0):
        self.prj.cfg["solver"]["motion"] = str(self.motion.currentData() or "captive")
        self.prj.touch("config")

    def _set(self, key, value):
        self.prj.cfg["solver"][key] = value
        self.prj.touch("config")

    def _set_wave(self, key: str, value: Any) -> None:
        wcfg = self.prj.cfg.setdefault("waves", {})
        for dk, dv in WAVE_DEFAULTS.items():
            wcfg.setdefault(dk, dv)
        wcfg[key] = value
        self.prj.touch("config")

    def _refresh_gpu_status(self) -> None:
        info = _detect_gpu_info()
        gpu_on = bool((self.prj.cfg.get("solver") or {}).get("gpu", False))
        avail = bool(info.get("available"))
        if avail:
            name = str(info.get("name") or info.get("label") or "NVIDIA RTX GPU").strip()
            vram_mib = int(info.get("vram_mib") or 0)
            vram_gb = vram_mib / 1024.0
            cnt = int(info.get("count") or 1)
            hw_txt = str(info.get("label") or "").strip()
            if not hw_txt:
                hw_txt = (f"{cnt}× {name}" if cnt > 1 else name) + (f" · {vram_gb:.0f} GB" if vram_gb >= 1.0 else "")
            drv = str(info.get("driver") or "").strip()
            tip = hw_txt + (f" (NVIDIA driver {drv})" if drv and drv not in hw_txt else "")
        else:
            hw_txt = str(info.get("label") or "No NVIDIA GPU detected (CPU MPI fallback)").strip()
            tip = hw_txt

        if gpu_on and avail:
            set_pill(self.gpu_pill, "GPU ON", "good")
        elif gpu_on and not avail:
            set_pill(self.gpu_pill, "GPU ON (NO RTX)", "warn")
        elif avail:
            set_pill(self.gpu_pill, "RTX GPU READY", "info")
        else:
            set_pill(self.gpu_pill, "CPU MPI", "neutral")

        self.gpu_pill.setToolTip(tip)
        self.gpu_cb.setToolTip(tip)
        self.gpu_status_lab.setText(hw_txt)

    def _refresh_wave_summary(self) -> None:
        wcfg = self.prj.cfg.get("waves") or {}
        if not bool(wcfg.get("enabled", False)):
            self.wave_summary_lab.setText("Calm water (waves disabled).")
            return

        L = float(self.prj.L)
        T = float(self.prj.T)
        B = float(self.prj.hyd.BWL) if self.prj.hyd is not None else 0.15 * L
        CB = float(self.prj.hyd.CB) if self.prj.hyd is not None else 0.60
        VOLM = float(self.prj.hyd.VOLM) if self.prj.hyd is not None else (L * B * T * CB)
        WSA = float(self.prj.hyd.WSA) if self.prj.hyd is not None else (2.2 * L * T)
        rho = float(self.prj.rho)
        g = float(self.prj.g)
        V_ms = max(float(self.prj.speed_ms), 0.01)
        lam_scale = max(float(getattr(self.prj, "scale_ratio", 1.0) or 1.0), 1.0)
        dom_depth = max(float((self.prj.cfg.get("domain") or {}).get("depth_T", 6.0) or 6.0) * T, L)

        hyd_payload: Dict[str, Any] = {
            "LWL": L,
            "L": L,
            "BWL": B,
            "B": B,
            "T": T,
            "CB": CB,
            "VOLM": VOLM,
            "WSA": WSA,
            "rho": rho,
            "g": g,
            "depth": dom_depth,
            "hydrostatics": {"LWL": L, "BWL": B, "T": T, "CB": CB, "VOLM": VOLM, "WSA": WSA},
            "fluids": {"water": {"density": rho, "viscosity": float(self.prj.mu)}},
        }
        fb = _fallback_wave_summary(self.prj.cfg, hyd_payload, V_ms, lam_scale)
        res: Dict[str, Any] = {}
        if waves_mod is not None and hasattr(waves_mod, "wave_kinematics_and_added_resistance"):
            try:
                out = waves_mod.wave_kinematics_and_added_resistance(
                    self.prj.cfg, hyd_payload, V_ms=V_ms, scale=lam_scale
                )
                if isinstance(out, dict):
                    res = out
            except Exception:
                res = {}

        def _pick(*keys: str, nested: str = "", default: float = 0.0) -> float:
            src = (res.get(nested) if nested and isinstance(res.get(nested), dict) else None) or {}
            for d in (res, src):
                for k in keys:
                    if d.get(k) is not None:
                        try:
                            return float(d[k])
                        except (TypeError, ValueError):
                            pass
            return float(default)

        lam_w = _pick("wavelength_m", "lambda_m", "wavelength", "peak_wavelength_m", default=fb["wavelength_m"])
        steep = _pick("steepness", "H_over_lambda", "wave_steepness", default=fb["steepness"])
        if "omega_e_rad_s" in res and "encounter_freq_hz" not in res and "f_e_hz" not in res and "f_e" not in res:
            fe_default = float(res["omega_e_rad_s"]) / (2.0 * math.pi)
        else:
            fe_default = fb["encounter_freq_hz"]
        f_e = _pick("encounter_freq_hz", "f_e_hz", "f_e", default=fe_default)
        r_aw = _pick(
            "R_AW_mean_N", "R_AW_N", "added_resistance_N", "mean_added_resistance_N", "r_aw_mean_N",
            nested="stawave2",
            default=fb["R_AW_mean_N"],
        )
        t_e_txt = f" (T_e = {1.0 / f_e:.2f} s)" if f_e > 1e-6 else ""
        warn_txt = " · breaking limit exceeded (H/λ > 0.142)" if steep > 0.142 else ""
        self.wave_summary_lab.setText(
            f"λ = {lam_w:.3g} m · H/λ = {steep:.4f} ({100.0 * steep:.2f} %) · "
            f"f_e = {f_e:.3g} Hz{t_e_txt} · ITTC STAWAVE-2 R_AW = {r_aw:.3g} N{warn_txt}"
        )

    def _set_retry(self, on: bool):
        self.prj.cfg["solver"].setdefault("divergence_retry", {})["enabled"] = bool(on)
        self.prj.touch("config")

    def _show_window(self, on: bool):
        self.prj.cfg["solver"]["show_fluent_window"] = bool(on)
        self.prj.cfg["solver"]["ui_mode"] = "gui" if on else "hidden_gui"
        self.prj.touch("config")

    def _set_adv(self, key, value):
        adv_cfg = self.prj.cfg["solver"].setdefault("advanced", {})
        if key == "turbulence_damping":
            if isinstance(adv_cfg.get("turbulence_damping"), dict):
                adv_cfg["turbulence_damping"]["enabled"] = bool(value)
            else:
                adv_cfg["turbulence_damping"] = bool(value)
            self.adv["turbulence_damping_factor"].setEnabled(bool(value))
        elif key == "turbulence_damping_factor":
            if isinstance(adv_cfg.get("turbulence_damping"), dict):
                adv_cfg["turbulence_damping"]["factor"] = float(value)
            adv_cfg["turbulence_damping_factor"] = float(value)
        else:
            adv_cfg[key] = value
        self.prj.touch("config")

    def _set_turb(self, key, value):
        self.prj.cfg["solver"].setdefault("turbulence", {})[key] = value
        self.prj.touch("config")

    def _set_cv(self, key, value):
        self.prj.cfg["solver"].setdefault("convergence", {})[key] = value
        self.prj.touch("config")

    def _cv_res_edited(self):
        try:
            v = float(self.cv_res.text())
        except ValueError:
            v = 1e-3
        self.cv_res.setText(f"{v:g}")
        self._set_cv("residual_target", v)

    def _reset_adv(self):
        from hullres.solver_pyfluent import advanced_settings

        self.prj.cfg["solver"]["advanced"] = {}
        self.prj.cfg["solver"]["advanced"] = {k: v for k, v in advanced_settings(self.prj.cfg).items() if not k.startswith("_")}
        self.prj.cfg["solver"]["turbulence"] = {"intensity": 0.04, "length_scale_L": 0.03}
        self.prj.touch("config")

    def _sweep_mode(self):
        if self.sw_mode.currentText() == "range":
            self.prj.set_sweep(speeds=[])
        else:
            self._sweep_list()

    def _sweep_list(self):
        txt = self.sw_list.text().replace(";", ",")
        vals = []
        for tok in txt.split(","):
            tok = tok.strip()
            if tok:
                try:
                    vals.append(max(0.001, float(tok)))
                except ValueError:
                    pass
        self.prj.set_sweep(speeds=vals)

    def refresh(self, what: str = ""):
        if what not in ("config", "sweep", "speed", "hull", "waterline", "mesh", "project", ""):
            return
        s = self.prj.cfg["solver"]
        mot = str(s.get("motion") or "captive").strip().lower().replace("-", "_")
        self.motion.blockSignals(True)
        self.motion.setCurrentIndex(max(0, self.motion.findData(mot)))
        self.motion.blockSignals(False)
        set_silent(self.iters, int(s["iterations"]))
        set_silent(self.tsf, float(s["time_scale_factor"]))
        set_silent(self.retry, bool((s.get("divergence_retry") or {}).get("enabled", True)))
        set_silent(self.procs, int(s["processor_count"]))
        set_silent(self.prec, s.get("precision", "double"))
        set_silent(self.gpu_cb, bool(s.get("gpu", False)))
        self._refresh_gpu_status()
        set_silent(self.show_win, bool(s.get("show_fluent_window")) or s.get("ui_mode") == "gui")
        set_silent(self.autosave, int(s.get("autosave_every", 500)))
        set_silent(self.cont_iters, int(s.get("continue_iterations") or 500))

        wcfg = self.prj.cfg.get("waves") or {}
        w_on = bool(wcfg.get("enabled", WAVE_DEFAULTS["enabled"]))
        w_spec = str(wcfg.get("spectrum") or WAVE_DEFAULTS["spectrum"]).strip().lower()
        w_scale = str(wcfg.get("at_scale") or WAVE_DEFAULTS["at_scale"]).strip().lower()
        set_silent(self.waves_on, w_on)
        _set_combo_data_silent(self.wave_spec, w_spec)
        _set_combo_data_silent(self.wave_scale, w_scale)
        set_silent(self.wave_h, float(wcfg.get("wave_height_m", WAVE_DEFAULTS["wave_height_m"])))
        set_silent(self.wave_t, float(wcfg.get("wave_period_s", WAVE_DEFAULTS["wave_period_s"])))
        set_silent(self.wave_dir, float(wcfg.get("heading_deg", WAVE_DEFAULTS["heading_deg"])))
        set_silent(self.wave_gamma, float(wcfg.get("gamma", WAVE_DEFAULTS["gamma"])))
        set_silent(self.wave_ncomp, int(wcfg.get("n_components", WAVE_DEFAULTS["n_components"])))
        for w in (self.wave_spec, self.wave_scale, self.wave_h, self.wave_t, self.wave_dir):
            w.setEnabled(w_on)
        self.wave_gamma.setEnabled(w_on and w_spec == "irregular_jonswap")
        self.wave_ncomp.setEnabled(w_on and w_spec in ("irregular_jonswap", "irregular_pm"))
        self._refresh_wave_summary()
        from hullres.solver_pyfluent import advanced_settings

        adv = advanced_settings(self.prj.cfg)
        raw_td = adv.get("turbulence_damping")
        if isinstance(raw_td, dict):
            td_on = bool(raw_td.get("enabled", False))
            td_fac = float(raw_td.get("factor", adv.get("turbulence_damping_factor", 10.0)) or 10.0)
        else:
            td_on = bool(raw_td)
            td_fac = float(adv.get("turbulence_damping_factor", 10.0) if adv.get("turbulence_damping_factor") is not None else 10.0)
        for k, w in self.adv.items():
            if k == "turbulence_damping":
                set_silent(w, td_on)
                continue
            if k == "turbulence_damping_factor":
                set_silent(w, td_fac)
                w.setEnabled(td_on)
                continue
            v = adv.get(k)
            if isinstance(w, QtWidgets.QComboBox):
                if v is not None and w.findText(str(v)) < 0:
                    w.addItem(str(v))
                set_silent(w, str(v))
            elif isinstance(w, QtWidgets.QCheckBox):
                set_silent(w, bool(v))
            else:
                set_silent(w, float(v) if v is not None else 0.0)
        if not self.vof_cut.hasFocus():
            self.vof_cut.setText(f"{float(adv.get('vof_cutoff', 1e-8)):g}")
        t = s.get("turbulence", {}) or {}
        set_silent(self.turb_i, float(t.get("intensity", 0.04)))
        set_silent(self.turb_l, float(t.get("length_scale_L", 0.03)))
        cvs = s.get("convergence", {}) or {}
        idx = max(0, self.cv_policy.findData(str(cvs.get("stop_on", "none"))))
        self.cv_policy.blockSignals(True)
        self.cv_policy.setCurrentIndex(idx)
        self.cv_policy.blockSignals(False)
        if not self.cv_res.hasFocus():
            self.cv_res.setText(f"{float(cvs.get('residual_target', 1e-3)):g}")
        set_silent(self.cv_qty, str(cvs.get("quantity", "cd_drag")))
        set_silent(self.cv_window, int(cvs.get("window", 200)))
        set_silent(self.cv_tol, float(cvs.get("tolerance_pct", 0.5)))
        set_silent(self.cv_min, int(cvs.get("min_iterations", 200)))
        sw = self.prj.sweep_cfg()
        set_silent(self.sw_on, bool(sw.get("enabled", False)))
        set_silent(self.sw_unit, sw.get("unit", "m/s"))
        set_silent(self.sw_mode, "list" if sw.get("speeds") else "range")
        set_silent(self.sw_min, max(0.001, float(sw.get("speed_min", 0.5))))
        set_silent(self.sw_max, max(0.001, float(sw.get("speed_max", 2.0))))
        set_silent(self.sw_n, int(sw.get("n_speeds", 5)))
        if sw.get("speeds") and not self.sw_list.hasFocus():
            self.sw_list.setText(", ".join(f"{v:g}" for v in sw["speeds"]))
        set_silent(self.sw_design, bool(sw.get("include_design_speed", True)))
        set_silent(self.sw_iters, int(sw.get("iterations_per_speed") or 0))
        on = self.sw_on.isChecked()
        for w in (self.sw_unit, self.sw_mode, self.sw_min, self.sw_max, self.sw_n, self.sw_list, self.sw_design, self.sw_iters):
            w.setEnabled(on)
        self._refresh_sweep_table()

    def _refresh_sweep_table(self):
        speeds = self.prj.sweep_speeds() if self.sw_on.isChecked() else []
        self.sw_table.setRowCount(len(speeds))
        if not speeds:
            self.sw_lab.setText("sweep off — a single run at the design speed" if not self.sw_on.isChecked() else "no speeds defined")
            return
        d = self.prj.prism_design()
        L, rho, mu = self.prj.L, self.prj.rho, self.prj.mu
        for i, v in enumerate(speeds):
            vals = [str(i + 1), f"{v:.4g}", f"{na.ms_to_knots(v):.3g}", f"{na.froude_number(v, L, self.prj.g):.4f}",
                    f"{yp_mod.yplus_for_first_height(d.first_height, v, L, rho, mu):.0f}" if d else "—"]
            for j, t in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(t)
                it.setTextAlignment(Qt.AlignCenter)
                self.sw_table.setItem(i, j, it)
        n_it = int(self.prj.sweep_cfg().get("iterations_per_speed") or self.prj.cfg["solver"].get("iterations", 3000))
        base = f"{len(speeds)} speeds, mesh sized for {max(speeds):.4g} m/s (hull y+ {d.target_yplus:g} there)" if d else f"{len(speeds)} speeds"
        self.sw_lab.setText(base + f" · {len(speeds) * n_it} iterations in total")

    def set_continue(self, restart: Optional[dict]) -> None:
        if not restart:
            self.cont_lab.setText("Nothing to continue yet: no solve has been saved in the output folder.")
            self.cont_btn.setEnabled(False)
        elif restart.get("blocked"):
            self.cont_lab.setText(f"Not possible: {restart['blocked']}.")
            self.cont_btn.setEnabled(False)
        else:
            self.cont_lab.setText(f"Starts from {restart['label']}. The monitors and the two convergence checks carry on from there; "
                                  "the pseudo time-scale factor above is applied, so a restless solve can be continued more gently.")
            self.cont_btn.setEnabled(True)

    def set_alerts(self, on: bool, sound: bool) -> None:
        set_silent(self.alert_on, bool(on))
        set_silent(self.alert_sound, bool(sound))
        self.alert_sound.setEnabled(bool(on))

    def selected_job(self) -> Optional[int]:
        row = self.q_table.currentRow()
        it = self.q_table.item(row, 0) if row >= 0 else None
        return int(it.data(Qt.UserRole)) if it is not None and it.data(Qt.UserRole) is not None else None

    def show_queue(self, queue) -> None:
        from hullres import runqueue as rq

        keep = self.selected_job()
        jobs = list(queue.jobs)
        self.q_table.setRowCount(len(jobs))
        tones = {rq.DONE: theme.C["green_800"], rq.FAILED: theme.C["red_700"], rq.RUNNING: theme.AMBER}
        for i, j in enumerate(jobs):
            took = rq.job_duration(j)
            state = rq.STATE_WORDS.get(j["state"], j["state"]) + (f" ({_hms(took)})" if took else "")
            result = j.get("summary") or (j.get("error") or "").strip().splitlines()[-1:] or ""
            if isinstance(result, list):
                result = result[0] if result else ""
            cells = [str(i + 1), j["label"], rq.KINDS[j["kind"]][1], state, str(result)]
            for c, text in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(text)
                it.setToolTip(f"{text}\n{j['work_dir']}" if c in (1, 4) else text)
                if c == 0:
                    it.setData(Qt.UserRole, int(j["id"]))
                if c == 3 and j["state"] in tones:
                    it.setForeground(QtGui.QBrush(QtGui.QColor(tones[j["state"]])))
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.q_table.setItem(i, c, it)
            if keep is not None and int(j["id"]) == keep:
                self.q_table.selectRow(i)
        self.q_lab.setText(queue.describe()[:1].upper() + queue.describe()[1:] + "."
                           + (f" The entries write below {Path(jobs[0]['work_dir']).parent}." if jobs else ""))

    def set_running(self, running: bool, work: Optional[Path] = None) -> None:
        set_pill(self.run_lab, "running" if running else "idle", "warn" if running else "neutral")
        for b in (getattr(self, "run_solver_btn", None), getattr(self, "run_all_btn", None)):
            if b is not None:
                b.setEnabled(not running)
        for b in (getattr(self, "stop_btn", None), getattr(self, "term_btn", None)):
            if b is not None:
                b.setEnabled(bool(running))
        if running and work is not None:
            self._work = Path(work)
            self._report_file = Path(work) / "solver" / "coefficients.out"
            self.reset_progress()
            self.timer.start()
            self._tick.start()
        else:
            self.timer.stop()
            self._tick.stop()
            win = self.window()
            if win is not self and win.isVisible() and not self.isVisible():
                self._progress_dirty = True
                self._monitors_dirty = True
            else:
                self._refresh_progress_table()
                self._draw_residuals()
                self.refresh_monitors()
