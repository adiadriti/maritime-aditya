"""Offline Fluent open-water integrity tests. No solver session or reference data needed."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

from hullres import propeller
from hullres.blade import cfd_openwater as ow


class _FluentProperty:
    """Emulate Fluent's group assignment and separate remote readback."""

    def __init__(self, options, *, mode_override=None, value_override=None):
        self.options = options
        self.mode_override = mode_override
        self.value_override = value_override
        self.law = None
        self.si_value = None

    @property
    def option(self):
        return NS(allowed_values=lambda: self.options, get_state=lambda: self.mode_override or self.law)

    @option.setter
    def option(self, mode):
        if mode not in self.options:
            raise ValueError("unsupported law")
        self.law = mode

    @property
    def value(self):
        return NS(get_state=lambda: self.si_value if self.value_override is None else self.value_override)

    @value.setter
    def value(self, number):
        self.si_value = number


@pytest.mark.parametrize("options, requested, readback", [
    (["value", "polynomial"], "value", "value"),
    (["constant", "value"], "value", "value"),
    (["constant"], "constant", "value"),
    (["Constant"], "Constant", "Constant"),
])
def test_constant_material_uses_supported_law_and_accepts_alias(options, requested, readback):
    prop = _FluentProperty(options, mode_override=readback)
    ow._set_constant_property(prop, 1.26e-5, "water-vapor viscosity")
    assert prop.law == requested
    assert prop.si_value == 1.26e-5


@pytest.mark.parametrize("options, overrides", [
    (["piecewise-polynomial", "constant-density-ratio"], {}),
    (["value"], {"mode_override": "polynomial"}),
    (["value"], {"value_override": 1.2}),
    (["value"], {"value_override": math.nan}),
])
def test_material_readback_fails_closed(options, overrides):
    prop = _FluentProperty(options, **overrides)
    with pytest.raises(RuntimeError, match="water-liquid density"):
        ow._set_constant_property(prop, 998.2, "water-liquid density")


@pytest.mark.parametrize("case", [False, True])
def test_connectivity_excludes_only_enclosed_fluid_pocket(tmp_path, case):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "mesh.h5"
    with h5py.File(path, "w") as h:
        m = h.create_group("meshes/1")
        cells = m.create_group("cells/zoneTopology")
        cells["id"] = [10, 20, 30]
        cells["name"] = [b"fluid_stationary;fluid_rotating:1;fluid_rotating"]
        cells["minId"] = [1, 5, 6]
        cells["maxId"] = [4, 5, 14]
        faces = m.create_group("faces/zoneTopology")
        faces["name"] = [b"inflow;outflow;rotor_wall;rotor_wall:2;mrf_interface;nozzle"]
        faces["zoneType"] = [10, 5, 3, 3, 2 if case else 15, 3]
        if case:
            faces["c0"] = [10, 10, 30, 20, 10, 10]
            faces["c1"] = [0, 0, 0, 0, 30, 0]
        else:
            faces["minId"] = [1, 2, 3, 5, 6, 8]
            faces["maxId"] = [1, 2, 4, 5, 7, 8]
            # The c0 and c1 data blocks need not align with face-zone ranges.
            for side, values in (("c0", [1, 4, 7, 6, 5, 2, 3, 4]), ("c1", [0, 0, 0, 0, 0, 12, 14, 0])):
                for i, (a, b) in enumerate(((0, 3), (3, 8))):
                    ds = m.create_dataset(f"faces/{side}/{i}", data=values[a:b])
                    ds.attrs["minId"] = [a + 1]
                    ds.attrs["maxId"] = [b]

    mesh = ow._mesh_connectivity(path)
    assert mesh["through_flow"]
    assert mesh["cells"]["fluid_rotating"] == 9
    assert mesh["disconnected_zones"] == ["fluid_rotating:1"]
    assert mesh["excluded_boundaries"] == ["rotor_wall:2"]
    assert ow._rotor_selection(list(mesh["cells"]), list(mesh["boundaries"]), [], "full_mrf", mesh) == (
        ["fluid_rotating"], ["rotor_wall"], ["nozzle"],
    )


@pytest.mark.parametrize("fluid, walls, mode", [
    (["water", "other"], ["rotor_wall"], "full_mrf"),
    (["fluid_rotating"], ["outer_slip", "nozzle", "dummy_shaft"], "single_mrf"),
    (["fluid_rotating"], ["blade"], "full_mrf"),
    (["rotor", "rotor:1"], ["blade"], "single_mrf"),
])
def test_no_speculative_zone_fallback(fluid, walls, mode):
    with pytest.raises(ValueError):
        ow._rotor_selection(fluid, walls, [], mode, {})


def test_force_tail_signed_current_point_and_residual_required(tmp_path):
    p = tmp_path / "monitor.out"
    p.write_text('"Iteration" "thrust_prop" "torque_prop"\n'
                 '1 9999 333\n2 20 -3\n3 20 -3\n4 20.02 -3.001\n5 22 3\n')
    cfg = ow.OpenWaterCFDConfig(force_window=3)
    residuals = dict(iteration=4, continuity=1e-6, momentum=5e-5)
    t, q, ev = ow._load_summary(p, 2, 4, (777, 999), 4, residuals, cfg)
    assert t == pytest.approx(4 * (60.02 / 3))
    assert q == pytest.approx(-4 * (9.001 / 3))
    assert ev["samples"] == 3 and ev["load_converged"] and ev["converged"]
    assert not ow._load_summary(p, 2, 4, (0, 0), 1, {}, cfg)[2]["converged"]
    assert not ow._load_summary(p, 3, 4, (0, 0), 1, residuals, cfg)[2]["load_converged"]
    assert not ow._load_summary(p, 3, 5, (0, 0), 1, residuals, cfg)[2]["load_converged"]
    assert not ow._load_summary(p, 6, 8, (21, -3), 1, {}, cfg)[2]["converged"]
    with pytest.raises(RuntimeError, match="finite thrust"):
        ow._load_summary(p, 6, 8, (math.nan, math.nan), 1, {}, cfg)


def test_dimensional_force_and_named_report_only():
    assert ow._report_scalar([{"time": 300, "torque_prop": [-1.3]}], "torque_prop") == -1.3
    for bad in ([{"time": 300}], [True], [math.inf], [], [1, 2]):
        assert ow._report_scalar(bad, "torque_prop") is None

    forces = MagicMock()
    forces["thrust_prop"].report_output_type.allowed_values.return_value = ["Drag Coefficient"]
    with pytest.raises(RuntimeError, match="Dimensional"):
        ow._dimensional_report(forces, "thrust_prop", "Drag Force")
    forces["thrust_prop"].report_output_type.is_active.return_value = False
    with pytest.raises(RuntimeError, match="inactive"):
        ow._dimensional_report(forces, "thrust_prop", "Drag Force")


def test_inlet_reset_after_static_bollard():
    solver = MagicMock()
    bc = solver.settings.setup.boundary_conditions
    vel = bc.velocity_inlet
    pressure = bc.pressure_inlet
    vel.get_object_names.return_value = ["inflow"]
    pressure.get_object_names.return_value = []
    vel["inflow"].momentum.velocity_components = [NS(value=1) for _ in range(3)]

    def switch(zone_list, new_type):
        vel.get_object_names.return_value = zone_list if new_type == "velocity-inlet" else []
        pressure.get_object_names.return_value = zone_list if new_type == "pressure-inlet" else []

    bc.set_zone_type.side_effect = switch
    assert ow.retarget_openwater_inlet_velocity(solver, 0, 10, 0.3, ["inflow"]) == 0
    assert pressure["inflow"].momentum.gauge_total_pressure.value == 0
    assert ow.retarget_openwater_inlet_velocity(solver, 0.7, 10, 0.3, ["inflow"]) == pytest.approx(2.1)
    assert vel["inflow"].momentum.reference_frame == "Absolute"
    assert vel["inflow"].momentum.velocity_specification_method == "Components"
    assert [v.value for v in vel["inflow"].momentum.velocity_components] == pytest.approx([2.1, 0, 0])
    bc.set_zone_type.side_effect = None
    with pytest.raises(RuntimeError, match="did not retype"):
        ow.retarget_openwater_inlet_velocity(solver, 0, 10, 0.3, ["inflow"])


@pytest.mark.parametrize("count", [1, 2])
def test_sparse_tables_export_only_solved_rows(tmp_path, count):
    p, samples = ow.write_openwater_cfd_table([0, 0.3][:count], [.3, .2][:count], [.02, -.01][:count], tmp_path / "raw.csv")
    assert len(samples.J) == count
    assert len(Path(p).read_text().splitlines()) == count + 2
    with pytest.raises(ValueError, match="three open-water rows"):
        propeller.read_table(p)


@pytest.mark.parametrize("flag", ["converged", "calibration_eligible"])
def test_unsettled_rans_never_calibrates_body_force(flag, tmp_path):
    p, _ = ow.write_openwater_cfd_table(np.arange(5) / 4, [.25] * 5, [.035] * 5, tmp_path / "raw.csv")
    payload = {
        "bem3d_steady": {"J": .5, "KT": .13, "KQ": .023,
                         "open_water_curve": {"J": [0, .5, 1.0], "KT": [.3, .13, 0], "KQ": [.04, .023, .01]}},
        "cfd_openwater": {flag: False, "J_design": .5, "KT_rans": .25, "KQ_rans": .035, "open_water_csv": p},
    }
    result = propeller.inject_synthesized_blade_into_cfg({}, payload, enable_self_propulsion=False)
    assert result["KT_design"] == pytest.approx(.13)
    assert result["KQ_design"] == pytest.approx(.023)


@pytest.mark.parametrize("rpm", [None, 0, -20, math.nan])
def test_no_invented_rpm(rpm):
    with pytest.raises(ValueError, match="shaft RPM"):
        ow._rps(NS(D_m=.2), NS(shaft_rpm=rpm, rho=998, mu=.001))


@pytest.mark.parametrize("scale", [1, 1000, 0.001])
def test_preflight_measures_all_hdf5_node_blocks_and_fails_before_sizing(tmp_path, scale):
    h5py = pytest.importorskip("h5py")
    domain = dict(x_inlet_m=-1.2192, x_outlet_m=2.4384)
    meshing = MagicMock()

    def probe(path):
        with h5py.File(path, "w") as h:
            nodes = h.create_group("meshes/1/nodes/coords")
            nodes["1"] = [[0.0, 0.0, 0.0], [-1.2192 * scale, 0, 0]]
            nodes["2"] = [[2.4384 * scale, 0.1, 0.1]]

    meshing.tui.file.write_mesh.side_effect = probe
    if scale == 1:
        result = ow._verify_import_scale(meshing, tmp_path, domain)
        assert result["verified"]
        assert result["x_bounds_m"] == pytest.approx([-1.2192, 2.4384])
    else:
        with pytest.raises(ow._DomainScaleError, match="MeshUnit and LengthUnit"):
            ow._verify_import_scale(meshing, tmp_path, domain)
    assert not list(tmp_path.iterdir())


def test_unit_probe_does_not_reuse_prior_files(tmp_path):
    previous = tmp_path / "imported.msh.h5"
    previous.write_text("prior result")
    with pytest.raises(ow._DomainScaleError, match="Cannot verify"):
        ow._verify_import_scale(MagicMock(), tmp_path, dict(x_inlet_m=0, x_outlet_m=3))
    assert previous.read_text() == "prior result"


def test_wall_follows_adjacent_rotor_and_signed_axis(monkeypatch):
    solver = MagicMock()
    bc = solver.settings.setup.boundary_conditions
    bc.wall.get_object_names.return_value = ["rotor_wall"]
    bc.velocity_inlet.get_object_names.return_value = ["inlet"]
    bc.pressure_inlet.get_object_names.return_value = []
    bc.pressure_outlet.get_object_names.return_value = ["outlet"]
    solver.settings.setup.materials.fluid.get_object_names.return_value = ["water-liquid"]
    fluids = solver.settings.setup.cell_zone_conditions.fluid
    fluids.get_object_names.return_value = ["fluid_rotating"]
    frame = fluids["fluid_rotating"].reference_frame
    frame.reference_frame_axis_direction = [NS(value=None) for _ in range(3)]
    frame.reference_frame_axis_origin = [NS(value=None) for _ in range(3)]
    geom = NS(hand="right", D_m=.25, disk_center_cfd_m=[1.2, -.4, .1], Z=4)
    cond = NS(shaft_rpm=600, rho=998.0, mu=.001, p_atm=101325, p_vapour=2500, shaft_immersion_m=.25)
    monkeypatch.setattr(ow, "_separate_and_retype_openwater_zones", lambda *_: [])
    monkeypatch.setattr(ow, "propeller_prism_sizing", lambda *_, **kw: {"use_transition_sst": False})
    cfg = ow.OpenWaterCFDConfig(mode="single_mrf")
    setup = ow.configure_openwater_solver(solver, geom, cond, 0.5, cfg)
    assert setup["rotation_axis"] == [-1, 0, 0]
    assert [a.value for a in frame.reference_frame_axis_direction] == [-1, 0, 0]
    assert [a.value for a in frame.reference_frame_axis_origin] == geom.disk_center_cfd_m
    assert frame.mrf_omega.value == pytest.approx(20 * math.pi)
    wall = bc.wall["rotor_wall"].momentum
    assert wall.relative == "Relative to Adjacent Cell Zone"
    assert wall.velocity_spec == "Rotational"
    assert wall.rotation_speed.value == 0.0
    rd = solver.settings.solution.report_definitions
    assert rd.drag["thrust_prop"].force_vector == [-1, 0, 0]
    assert rd.drag["thrust_prop"].report_output_type == "Drag Force"
    assert rd.moment["torque_prop"].report_output_type == "Moment"
    assert rd.moment["torque_prop"].mom_axis == [1, 0, 0]
    bc.periodic.get_object_names.return_value = []
    with pytest.raises(RuntimeError, match="periodic boundary"):
        ow.configure_openwater_solver(solver, geom, cond, 0.5, ow.OpenWaterCFDConfig(mode="periodic"))


@pytest.mark.parametrize("version", ["261", "271"])
def test_generated_settings_support_operating_enums(version):
    settings = pytest.importorskip(f"ansys.fluent.core.generated.solver.settings_{version}")

    def resolve(path):
        obj = settings.root
        for key in path:
            if key == "*":
                obj = obj.child_object_type
            else:
                if key not in obj._child_classes:
                    key = obj._child_aliases[key][0]
                obj = obj._child_classes[key]
        return obj

    for path in ow.VERIFIED_SETTINGS_261_PATHS:
        resolve(path)
    for key, value in {
        "setup.boundary_conditions.wall.*.momentum.wall_motion": "Moving Wall",
        "setup.boundary_conditions.wall.*.momentum.relative": "Relative to Adjacent Cell Zone",
        "setup.boundary_conditions.wall.*.momentum.velocity_spec": "Rotational",
        "setup.boundary_conditions.velocity_inlet.*.momentum.velocity_specification_method": "Components",
        "setup.models.viscous.model": "transition-sst",
        "solution.report_definitions.drag.*.report_output_type": "Drag Force",
        "solution.report_definitions.moment.*.report_output_type": "Moment",
    }.items():
        assert value in resolve(key.split("."))._allowed_values
