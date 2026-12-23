"""BD-10: Turnkey Twin-Screw Propeller Synthesis, Outward/Inward Wake-Swirl Selection,
Inclined-Shaft Crossflow, Coherent Dual-Rotor Synchro-Phasing, Dual Port/Starboard STEP/PFF/CMM,
and Live GUI Arrangement Switching Tests.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hullres.blade import cad, design_propeller
from hullres.blade.wake_scaling import WakeField3D


def test_twin_screw_vstrut_wake_and_inclined_shaft_kinematics():
    """Verify Carlton Eq. 5.14 inclined-shaft tangential crossflow sign & V-strut twin wake."""
    w_flat = WakeField3D.twin_screw_parametric(
        w_mean=0.14, hub_ratio=0.18, n_radial=12, n_circ=72, hand="right", shaft_inclination_deg=0.0,
    )
    w_inc = w_flat.with_shaft_inclination(shaft_inclination_deg=5.0)
    assert abs(w_flat.volumetric_mean_wa() - 0.14) < 0.015

    # At 3 o'clock (theta = pi/2), a right-handed descending blade meets upward inclined-shaft crossflow head-on:
    # relative tangential inflow is Omega*r - V_S*w_t -> w_t must DECREASE (become more negative) at theta = pi/2!
    _, wt_flat_3, _ = w_flat.sample(0.70, 0.5 * math.pi)
    _, wt_inc_3, _ = w_inc.sample(0.70, 0.5 * math.pi)
    _, wt_flat_9, _ = w_flat.sample(0.70, 1.5 * math.pi)
    _, wt_inc_9, _ = w_inc.sample(0.70, 1.5 * math.pi)
    assert float(wt_inc_3) < float(wt_flat_3) - 0.05
    assert float(wt_inc_9) > float(wt_flat_9) + 0.05

    # Reversing handedness flips w_t sign identically while preserving w_a and w_r
    w_left = w_inc.with_hand("left")
    assert np.allclose(w_left.w_a, w_inc.w_a)
    assert np.allclose(w_left.w_t, -w_inc.w_t)
    assert np.allclose(w_left.w_r, w_inc.w_r)


def test_twin_screw_auto_outward_inward_synchrophasing_and_dual_cad(tmp_path: Path):
    """Verify automatic twin-screw design exports valid Starboard RH + Port LH STEP/PFF/CMM & synchro-phasing."""
    spec = {
        "kind": "fpp",
        "Z": 4,
        "D_m": 3.20,
        "hub_ratio": 0.18,
        "n_propellers": 2,
        "twin_hand": "auto",
        "shaft_inclination_deg": 4.0,
        "disk_center_cfd_m": [42.0, 2.75, -2.90],
        "material": "Cu3_NAB",
        "class_society": "DNV+ABS",
        "max_skew_deg": 24.0,
        "optimize_skew": True,
        "conditions": [
            {
                "name": "twin_cruise",
                "ship_speed_ms": 10.288,
                "thrust_req_N": 210000.0,   # 210 kN per shaft (420 kN total ship thrust)
                "shaft_rpm": 165.0,
                "wake_fraction_eff": 0.13,
                "thrust_deduction": 0.12,
                "shaft_immersion_m": 3.20,
            }
        ],
    }

    res = design_propeller(spec, out_dir=tmp_path, export_cad=True, write_dossier=True, max_coupled_iters=2)
    assert res.converged is True
    tw = res.twin_summary
    assert tw.get("enabled") is True
    assert tw["selected_twin_hand"] in ("outward", "inward")
    assert {tw["starboard_hand"], tw["port_hand"]} == {"right", "left"}
    assert abs(tw["P_D_total_ship_kW"] - 2.0 * tw["P_D_per_shaft_kW"]) < 0.05
    assert tw["P_D_outward_total_kW"] > 100.0 and tw["P_D_inward_total_kW"] > 100.0

    # Coherent twin-screw acoustics: 180/Z deg synchro-phasing cancels centerline constructive interference
    tw_ac = res.acoustics.get("twin_acoustics")
    assert tw_ac is not None
    assert abs(tw_ac["optimal_synchro_phase_deg"] - 45.0) < 1e-6  # 180 / Z for Z = 4
    assert tw_ac["twin_synchro_optimal_1BPF_kPa"] < tw_ac["twin_inphase_0deg_1BPF_kPa"]

    # Both Starboard and contra-rotating Port foundry CAD/PFF/CMM packages must exist and pass BRepCheck_Analyzer
    for key in (
        "running_step",
        "manufacturing_unloaded_step",
        "port_running_step",
        "port_manufacturing_unloaded_step",
        "twin_pair_running_step",
        "pff",
        "port_pff",
        "cmm_csv",
        "port_cmm_csv",
        "html",
    ):
        assert key in res.cad_files, f"Missing {key} in twin-screw cad_files"
        assert Path(res.cad_files[key]).is_file()

    _, valid_stbd = cad.read_and_validate_step(res.cad_files["manufacturing_unloaded_step"])
    _, valid_port = cad.read_and_validate_step(res.cad_files["port_manufacturing_unloaded_step"])
    _, valid_pair = cad.read_and_validate_step(res.cad_files["twin_pair_running_step"])
    assert valid_stbd is True
    assert valid_port is True
    assert valid_pair is True


def test_gui_blade_panel_twin_arrangement_auto_stern_fit():
    """Verify switching BladeDesignPanel to Twin-Screw auto-fits twin shafts under fast_transom.step and halves per-shaft thrust."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    from hullres_gui import app as gui
    from hullres_gui.panels.blade_design import BladeDesignPanel
    from hullres_gui.state import _load_default_config

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    root = Path(__file__).resolve().parents[2]
    hull_p = root.parent / "trial_hulls" / "fast_transom.step"
    cfg = _load_default_config(root)
    prj = gui.Project(cfg, root)
    if hull_p.is_file():
        prj.load_hull(hull_p)
        prj.set_speed(0.30, "Fn")
        if prj.L < 15.0:
            prj.cfg.setdefault("post", {}).setdefault("ittc78_extrapolation", {})["enabled"] = True
            prj.cfg["post"]["ittc78_extrapolation"]["scale"] = 20.0

    panel = BladeDesignPanel(prj)
    info_single = panel.populate_from_run_or_hull()
    t_single = float(panel.thrust_spin.value())

    idx_twin = panel.arr_combo.findData("twin_auto")
    assert idx_twin >= 0
    panel.arr_combo.setCurrentIndex(idx_twin)
    app.processEvents()

    spec_d = panel.build_spec_dict()
    assert spec_d["n_propellers"] == 2
    assert spec_d["twin_hand"] == "auto"
    assert float(panel.thrust_spin.value()) < 0.72 * t_single
    if hull_p.is_file():
        assert abs(float(spec_d["disk_center_cfd_m"][1])) > 0.05 * float(panel.d_spin.value() or 0.5)
    assert info_single is not None
    prj.cleanup()
