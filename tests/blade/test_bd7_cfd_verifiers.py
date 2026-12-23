"""Verification tests for BD-7 PyFluent 2026 R1 3D Open-Water & Behind-Hull Sliding-Mesh/Cavitation verifiers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hullres.blade import cfd_behind, cfd_openwater, spec


def _walk_settings_261_path(path_tuple):
    import ansys.fluent.core.generated.solver.settings_261 as s261

    cur = s261.root
    for step in path_tuple:
        if step == "*":
            cur = cur.child_object_type
        else:
            kids = getattr(cur, "_child_classes", None) or {}
            cmds = getattr(cur, "_command_classes", None) or {}
            assert step in kids or step in cmds, f"Missing '{step}' under {cur} while checking {path_tuple}"
            cur = kids[step] if step in kids else cmds[step]
    return cur


def test_all_cfd_openwater_and_behind_paths_exist_in_pyfluent_2026_r1():
    for path in cfd_openwater.VERIFIED_SETTINGS_261_PATHS:
        _walk_settings_261_path(path)
    for path in cfd_behind.VERIFIED_BEHIND_SETTINGS_261_PATHS:
        _walk_settings_261_path(path)


def test_rotation_axis_right_hand_rule_in_cfd_frame():
    # Right-handed propeller at 12 o'clock (0, 0, +R) must sweep clockwise looking forward -> +Y starboard!
    omega = 12.0
    axis_rh = np.array(cfd_openwater.rotation_axis_cfd("right"))
    vel_12_rh = np.cross(omega * axis_rh, np.array([0.0, 0.0, 2.0]))
    assert np.allclose(vel_12_rh, [0.0, +24.0, 0.0])

    axis_lh = np.array(cfd_openwater.rotation_axis_cfd("left"))
    vel_12_lh = np.cross(omega * axis_lh, np.array([0.0, 0.0, 2.0]))
    assert np.allclose(vel_12_lh, [0.0, -24.0, 0.0])


def test_prism_sizing_viscous_pitch_trim_and_csv_roundtrip(tmp_path: Path):
    xi = np.linspace(0.0, 1.0, 17)
    z = np.zeros_like(xi)
    stations = [
        spec.RadialStation(
            r_over_R=r_R, r_m=r_R * 2.5, chord_m=1.1, pitch_m=5.2, pitch_over_D=1.04,
            phi_rad=math.atan(1.04 / (math.pi * r_R)), rake_gen_m=0.0, skew_rad=0.0, skew_deg=0.0,
            t_max_m=0.08, t_over_c=0.073, camber_max_m=0.02, f_over_c=0.018,
            xi=xi, y_camber=z, y_thick=z, s_upper=xi - 0.5, y_upper=z, s_lower=xi - 0.5, y_lower=z,
        )
        for r_R in (0.2, 0.5, 0.7, 1.0)
    ]
    geom = spec.BladeGeometry(Z=5, D_m=5.0, hub_ratio=0.18, hand="right", kind="fpp", stations=stations)
    cond_ship = spec.OperatingCondition(ship_speed_ms=10.0, shaft_rpm=110.0)
    p_ship = cfd_openwater.propeller_prism_sizing(geom, cond_ship)
    assert p_ship["Re_07R"] > 1.0e7
    assert p_ship["first_height_m"] > 0.0
    assert not p_ship["use_transition_sst"]

    trim = cfd_openwater.compute_viscous_pitch_trim_deg(KT_cfd=0.192, KT_target=0.200, J_design=0.68, P_D_07=1.04)
    assert trim["delta_phi_deg"] > 0.0

    csv_p, ow = cfd_openwater.write_openwater_cfd_table(
        [0.2, 0.4, 0.6, 0.8, 1.0],
        [0.38, 0.30, 0.21, 0.12, 0.02],
        [0.052, 0.043, 0.033, 0.022, 0.010],
        tmp_path / "open_water_cfd.csv",
    )
    assert Path(csv_p).is_file()
    assert math.isclose(ow.kt(0.6), 0.21, abs_tol=1e-6)


def test_behind_hull_pressure_pulse_harmonic_extractor():
    n_rps = 2.0   # 120 RPM
    Z = 5         # BPF = 10 Hz
    t = np.linspace(0.0, 2.5, 2501)
    # 1.80 kPa at 1xBPF (10 Hz) + 0.45 kPa at 2xBPF (20 Hz)
    p = 101325.0 + 1800.0 * np.cos(2.0 * np.pi * 10.0 * t + 0.3) + 450.0 * np.sin(2.0 * np.pi * 20.0 * t)
    pulses = cfd_behind.analyze_cfd_pressure_pulse_history(t, p, n_rps=n_rps, Z=Z, last_n_revolutions=2)
    assert math.isclose(pulses["BPF_Hz"], 10.0)
    assert math.isclose(pulses["dp_1BPF_kPa"], 1.80, abs_tol=0.02)
    assert math.isclose(pulses["dp_2BPF_kPa"], 0.45, abs_tol=0.02)
    assert pulses["dp_3BPF_kPa"] < 0.02
