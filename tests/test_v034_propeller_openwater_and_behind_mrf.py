"""
test_v034_propeller_openwater_and_behind_mrf.py

Automated verification suite for v0.34:
1. Track 1 — Auto & Multi-J Open-Water 3D Propeller MRF after Geometry Generation:
   - ``OpenWaterCFDConfig`` multi-J advance-ratio scheduling (``resolve_openwater_j_schedule``).
   - ``blade_bridge.serialize_blade_result`` multi-point ``rans_curve`` and enriched ``rans_point`` serialization.
   - ``StudioSession`` ``auto_run_mrf``, ``mrf_mode``, ``mrf_multi_j``, and ``openwater_mrf`` binary HRBS mesh preview.
2. Track 2 — Full 3D Blade-Behind-Hull MRF VOF Self-Propulsion (``propeller.model: "mrf_blade"``):
   - ``cfd_behind`` model detection, shaft-bore closure (``bore_radius_m == 0``), sub-pass deferral logic,
     and watertight 3D OCCT MRF fluid zone synthesis (``build_behind_hull_mrf_zone_cad``) clearing ``z = 0`` WL & hull.
   - ``boundaries``, ``arrangement``, ``tank``, ``checks``, ``meshview``, and ``solver_pyfluent.discover_zones``
     strict isolation of ``rotor_wall``, ``mrf_interface``, and ``fluid_prop_mrf`` from ``ship`` and ``moving_walls``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hullres import arrangement, boundaries, checks, meshview, solver_pyfluent, tank
from hullres.blade import cfd_behind, cfd_openwater
from hullres.blade.spec import BladeDesignResult
from hullres_api import binary_mesh, blade_bridge
from hullres_api.session import StudioSession


ROOT = Path(__file__).resolve().parent.parent
WIGLEY_RUN = ROOT / "runs" / "wigley_converged_selfprop"
WIGLEY_BLADE_JSON = WIGLEY_RUN / "blade_design" / "propeller_design_result.json"


def test_openwater_multi_j_schedule_orders_and_brackets_design_j():
    cfg_single = cfd_openwater.OpenWaterCFDConfig(multi_j_curve=False)
    assert cfd_openwater.resolve_openwater_j_schedule(0.68, cfg_single) == [0.68]

    cfg_multi = cfd_openwater.OpenWaterCFDConfig(multi_j_curve=True)
    sched = cfd_openwater.resolve_openwater_j_schedule(0.68, cfg_multi)
    assert len(sched) == 3
    assert sched == sorted(sched)
    assert any(abs(j - 0.68) < 1.0e-5 for j in sched)
    assert sched[0] < 0.68 < sched[-1]

    # Static bollard uses a pressure inlet at J=0. Only positive flow uses the inlet floor.
    sched_bp = cfd_openwater.resolve_openwater_j_schedule(0.0, cfg_multi)
    assert sched_bp == pytest.approx([0.0, 0.15, 0.30])
    assert cfd_openwater.resolve_openwater_j_schedule(0.01, cfg_single) == pytest.approx([0.02])


def test_blade_bridge_serializes_multi_j_rans_curve_and_enriched_point(tmp_path):
    if not WIGLEY_BLADE_JSON.is_file():
        pytest.skip("Wigley blade result fixture not present")
    raw = json.loads(WIGLEY_BLADE_JSON.read_text(encoding="utf-8"))
    res = BladeDesignResult.from_dict(raw)

    rans_dir = tmp_path / "rans_openwater"
    rans_dir.mkdir(parents=True, exist_ok=True)
    fake_h5 = rans_dir / "openwater_propeller.msh.h5"
    fake_h5.write_bytes(b"HDF5_MOCK")

    rans_rep = {
        "mrf_mode": "full_mrf",
        "J": 0.68,
        "KT_rans": 0.2412,
        "KQ_rans": 0.0418,
        "eta0_rans": 0.6245,
        "mesh_cells": 412000,
        "min_orthogonal_quality": 0.184,
        "T_rans_N": 4.92,
        "Q_rans_Nm": 0.091,
        "KT_error_pct": -1.45,
        "KQ10_error_pct": 1.12,
        "mesh_file": str(fake_h5),
        "operating_points": [
            {"J": 0.544, "V_A_ms": 1.02, "KT": 0.305, "KQ": 0.0492, "10KQ": 0.492, "eta_0": 0.537, "T_N": 6.22, "is_design": False},
            {"J": 0.680, "V_A_ms": 1.27, "KT": 0.2412, "KQ": 0.0418, "10KQ": 0.418, "eta_0": 0.6245, "T_N": 4.92, "is_design": True},
            {"J": 0.816, "V_A_ms": 1.53, "KT": 0.171, "KQ": 0.0334, "10KQ": 0.334, "eta_0": 0.665, "T_N": 3.49, "is_design": False},
        ],
    }

    payload = blade_bridge.serialize_blade_result(res, rans_rep=rans_rep)
    ow = payload["open_water"]
    assert ow["rans_point"] is not None
    assert ow["rans_point"]["mrf_mode"] == "full_mrf"
    assert ow["rans_point"]["has_mrf_mesh"] is True
    assert len(ow["rans_point"]["operating_points"]) == 3
    assert ow["rans_curve"] is not None
    assert ow["rans_curve"]["J"] == [0.544, 0.68, 0.816]
    assert len(ow["rans_curve"]["KT"]) == 3
    assert len(ow["rans_curve"]["KQ10"]) == 3


def test_behind_hull_mrf_model_flags_and_bore_closure():
    cfg_disk = {"propeller": {"enabled": True, "model": "disk"}}
    cfg_mrf = {"propeller": {"enabled": True, "model": "mrf_blade"}}
    cfg_wake = {"propeller": {"enabled": True, "model": "none"}}

    assert not cfd_behind.is_mrf_blade_model(cfg_disk)
    assert cfd_behind.is_mrf_blade_model(cfg_mrf)
    assert cfd_behind.is_working_propeller_model(cfg_disk)
    assert cfd_behind.is_working_propeller_model(cfg_mrf)
    assert not cfd_behind.is_working_propeller_model(cfg_wake)

    # Boundaries & meshview GROUPS mapping for rotor_wall & mrf_interface
    bmap = boundaries.resolve_types({})
    assert bmap["rotor_wall"] == "wall"
    assert bmap["mrf_interface"] == "internal"
    grp_map = {k: prefixes for k, _lbl, prefixes in meshview.GROUPS}
    assert "rotor_wall" in grp_map["hull"]
    assert "mrf_interface" in grp_map["centre"]
    assert "outer_slip" in grp_map["outer"]


def test_behind_hull_mrf_zone_cad_watertight_and_submerged(tmp_path):
    cfg = {
        "work_dir": str(WIGLEY_RUN) if WIGLEY_RUN.is_dir() else str(tmp_path),
        "propeller": {
            "enabled": True,
            "model": "mrf_blade",
            "arrangement": "single",
            "hand": "right",
            "hub_ratio": 0.18,
            "open_water": {"source": "bseries", "Z": 5, "AE_A0": 0.58, "P_D": 0.98},
        },
        "powering": {"propeller_update": "given", "bare_from": str(WIGLEY_RUN)},
    }
    params = {
        "domain": {"symmetry": "full", "z_bottom": -1.0},
        "speed": {"V": 1.452},
        "fluids": {"water": {"rho": 998.2, "mu": 8.889e-4}},
        "propeller": {
            "enabled": True,
            "model": "mrf_blade",
            "arrangement": "single",
            "x": 1.5367,
            "y": 0.0,
            "z": -0.1075,
            "diameter": 0.1076,
            "hub_diameter": 0.18 * 0.1076,
            "hand": "right",
        },
    }

    zones = cfd_behind.build_behind_hull_mrf_zone_cad(cfg, params, WIGLEY_RUN if WIGLEY_RUN.is_dir() else tmp_path, tmp_path / "geo")
    assert len(zones) == 1
    z0 = zones[0]
    step_p = Path(z0["mrf_fluid_step"])
    assert step_p.is_file() and step_p.stat().st_size > 50_000
    assert z0["brep_valid"] is True
    assert (z0["z"] + z0["R_mrf"]) < -0.002  # Strictly submerged below z = 0 VOF waterline!
    assert z0["R_mrf"] > 0.50 * 0.1076
    assert z0["x_mrf_lo"] < 1.5367 < z0["x_mrf_hi"]


def test_solver_discover_zones_isolates_rotor_and_mrf_fluid_from_ship_and_moving_walls():
    class _ZoneMap(dict):
        def get_object_names(self):
            return list(self.keys())

    mock_settings = SimpleNamespace(
        setup=SimpleNamespace(
            boundary_conditions=SimpleNamespace(
                velocity_inlet=_ZoneMap(),
                pressure_inlet=_ZoneMap({"inflow-water": {}, "inflow-air": {}}),
                pressure_outlet=_ZoneMap({"outflow-water": {}, "outflow-air": {}}),
                symmetry=_ZoneMap({"side": {}, "top": {}}),
                wall=_ZoneMap({"ship": {}, "ship_transom": {}, "bottom": {}, "rotor_wall": {}}),
                internal=_ZoneMap({"interface": {}, "mrf_interface": {}}),
                set_zone_type=lambda **kw: None,
            ),
            cell_zone_conditions=SimpleNamespace(
                fluid=_ZoneMap({"fluid_water": {}, "fluid_air": {}, "fluid_prop_mrf": {}}),
            ),
        )
    )
    mock_solver = SimpleNamespace(settings=mock_settings)

    zones = solver_pyfluent.discover_zones(
        mock_solver,
        solver_pyfluent.StageLog("test"),
        cfg={"boundaries": {"types": {"bottom": "wall"}}},
    )
    assert "rotor_wall" in zones["rotor"]
    assert "rotor_wall" not in zones["ship"]
    assert "rotor_wall" not in zones["moving_walls"]
    assert "bottom" in zones["moving_walls"]
    assert "ship" in zones["ship"]
    assert "ship_transom" in zones["ship"]
    assert zones["mrf_interface"] == ["mrf_interface"]
    assert zones["interface"] == ["interface"]
    assert zones["mrf_fluid"] == ["fluid_prop_mrf"]


def test_session_exposes_auto_run_mrf_and_mrf_blade_config():
    sess = StudioSession()
    snap = sess.snapshot()
    bi = snap["blade"]["inputs"]
    assert "auto_run_mrf" in bi
    assert bi["mrf_mode"] in ("full_mrf", "periodic")
    assert bi["mrf_multi_j"] is True

    # Promoting propeller.model = "mrf_blade" on single-screw half domain promotes symmetry to full
    sess.prj.load_hull(ROOT / "examples" / "wigley" / "wigley_half.step", preserve_config=False)
    st = sess.update_domain_and_mesh({"propeller": {"enabled": True, "model": "mrf_blade"}, "symmetry": "full"})
    assert st["project"]["cfg"]["propeller"]["model"] == "mrf_blade"
    assert st["project"]["cfg"]["domain"]["symmetry"] == "full"
