"""Smoke tests that drive the PyFluent/PyAnsys-Geometry stages with mock sessions.

They do not need Ansys: every settings object is a MagicMock, so the tests only
prove that the scripts run end-to-end without Python errors, use the expected
call sequence, and write their manifests.  API *names* are validated separately
against the generated PyFluent classes (see tools/validate_api_paths.py).
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg_params(tmp_path_factory):
    stl = ROOT / "examples" / "wigley" / "wigley_half.stl"
    if not stl.exists():
        pytest.skip("run tools/make_wigley_hull.py first")
    from hullres.hydrostatics import compute_parametric_setup

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    params = compute_parametric_setup(cfg, stl, tmp_path_factory.mktemp("hydro"))
    return cfg, params


class NamedObjectMock(MagicMock):
    """MagicMock whose get_object_names() returns a configured list."""


def make_solver(zone_names):
    solver = MagicMock(name="solver")
    solver.get_fluent_version.return_value = "26.1.0"
    bc = solver.settings.setup.boundary_conditions
    for typ, names in zone_names.items():
        getattr(bc, typ).get_object_names.return_value = names
    solver.settings.setup.cell_zone_conditions.fluid.get_object_names.return_value = ["fluid"]
    solver.settings.setup.materials.fluid.get_object_names.return_value = ["air"]
    solver.settings.setup.models.multiphase.phases.get_object_names.return_value = ["phase-1", "phase-2"]
    ds = solver.settings.solution.methods.spatial_discretization.discretization_scheme
    ds.get_object_names.return_value = ["pressure", "mom", "k", "omega", "mp"]
    ds.__getitem__.return_value.allowed_values.return_value = ["standard", "presto!", "body-force-weighted", "modified-body-force-weighted", "second-order-upwind", "compressive"]
    relax = solver.settings.solution.controls.pseudo_time_explicit_relaxation_factor.global_dt_pseudo_relax
    relax.get_object_names.return_value = ["pressure", "mom", "mp", "k", "omega"]
    solver.settings.solution.controls.equations.get_object_names.return_value = ["flow", "mp", "kw", "energy"]
    solver.settings.setup.reference_values.area.return_value = 0.6757
    solver.settings.setup.named_expressions.__getitem__.return_value.get_value.return_value = 0.6758
    solver.settings.solution.report_definitions.compute.side_effect = lambda report_defs: [{report_defs[0]: [0.00488]}]
    solver.settings.solution.report_definitions.lift.get_object_names.return_value = []
    solver.settings.solution.report_definitions.moment.get_object_names.return_value = []
    solver.settings.results.surfaces.iso_surface.get_object_names.return_value = []
    solver.settings.setup.general.solver.time.return_value = "steady"      # read back after the VOF set-up
    solver.settings.results.surfaces.iso_surface.__getitem__.return_value.field.allowed_values.return_value = ["water-vof", "z-coordinate"]
    solver.settings.results.graphics.contour.get_object_names.return_value = []
    # reduction forces (half model)
    solver.fields.reduction.pressure_force.return_value = [1.2, 0.0, -3.0]
    solver.fields.reduction.viscous_force.return_value = [2.6, 0.0, 0.1]
    # field data: inflow vertices spanning the expected z extent; iso-surfaces; hull faces with
    # y+; propeller plane with an axial velocity deficit behind the hull
    hull_x = np.linspace(-1.5, 1.5, 31)
    hull_z = np.linspace(-0.188, 0.0, 7)
    HX, HZ = np.meshgrid(hull_x, hull_z)
    hull_verts = np.column_stack([HX.ravel(), 0.15 * (1 - (HX.ravel() / 1.507) ** 2) * (1 - (HZ.ravel() / 0.188) ** 2), HZ.ravel()])
    tris = []
    nx, nz = len(hull_x), len(hull_z)
    for j in range(nz - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            tris += [3, a, b, c, 3, b, d, c]
    hull_conn = np.array(tris)
    n_hull_faces = len(tris) // 4
    py, pz = np.meshgrid(np.linspace(0.0, 0.25, 26), np.linspace(-0.25, 0.02, 28))
    plane_verts = np.column_stack([np.full(py.size, 1.507), py.ravel(), pz.ravel()])

    def get_field_data(req):
        name = req.surfaces[0]
        if hasattr(req, "field_name"):                       # scalar request
            if name.startswith("ship"):
                return {name: 40.0 + 30.0 * np.random.default_rng(1).random(n_hull_faces)}
            if name == "prop-plane":
                r = np.hypot(plane_verts[:, 1], plane_verts[:, 2] + 0.113)
                if req.field_name.startswith("x-vel"):
                    return {name: 1.452 * (1.0 - 0.35 * np.exp(-(r / 0.06) ** 2))}
                return {name: (plane_verts[:, 2] < 0.0).astype(float)}
            return {name: np.zeros(0)}
        v = MagicMock()
        if name.startswith("inflow"):
            v.vertices = np.array([[-3.0, 0.0, -0.94], [-3.0, 4.5, 0.188]])
        elif name == "interface-line":
            x = np.linspace(-1.5, 1.5, 300)
            v.vertices = np.column_stack([x, np.zeros_like(x), 0.02 * np.cos(4 * x)])
        elif name.startswith("ship"):
            v.vertices = hull_verts
            v.connectivity = hull_conn
        elif name == "prop-plane":
            v.vertices = plane_verts
        else:
            x, y = np.meshgrid(np.linspace(-3, 4.5, 40), np.linspace(0, 4.5, 20))
            v.vertices = np.column_stack([x.ravel(), y.ravel(), 0.01 * np.sin(x.ravel())])
        return {name: v}
    solver.fields.field_data.get_field_data.side_effect = get_field_data
    solver.settings.results.surfaces.plane_surface.get_object_names.return_value = []
    return solver


def test_solver_setup_run_post_with_mock(cfg_params, tmp_path):
    cfg, params = cfg_params
    from hullres import post_pyfluent as post
    from hullres import solver_pyfluent as sol

    zones = {"pressure_inlet": ["inflow_1"], "pressure_outlet": ["outflow_1"], "wall": ["ship_1"],
             "symmetry": ["side_1", "midplane", "midplane_finer_1", "top", "bottom"], "interior": ["interface", "interior-fluid"],
             "velocity_inlet": [], "outflow": []}
    solver = make_solver(zones)
    m = sol.setup_case(cfg, params, "dummy.msh.h5", tmp_path / "solver", solver=solver)
    assert m["zones"]["ship"] == ["ship_1"]
    assert m["zones"]["inflow"] == ["inflow_1"]
    solver.settings.file.read_mesh.assert_called_once()
    solver.settings.solution.initialization.standard_initialize.assert_called_once()
    assert (tmp_path / "solver" / "solver_manifest.json").exists()
    # the workshop expressions were created with the discovered zone name
    ne = solver.settings.setup.named_expressions
    defs = [c.args[1]["definition"] for c in ne.__setitem__.call_args_list]
    # no VolumeFraction expression any more (Fluent 2026 R1 accepts no phase volume fraction in a named
    # expression, verified live): the friction coefficient is referenced to the static wetted surface
    assert any(d.endswith("[m^2]") for d in defs)
    assert any("WallShearStressVector.x*FaceAreaMagnitude" in d and d.endswith("*ref_area)") for d in defs)
    m = sol.run_case(cfg, m, tmp_path / "solver", iterations=10)
    solver.settings.solution.run_calculation.iterate.assert_called_with(iter_count=10)
    # post-processing in the same mock session
    (tmp_path / "solver" / "coefficients.out").write_text('"Iteration" "cd_drag" "cf_friction"\n1 0.01 0.005\n2 0.0049 0.0037\n', encoding="utf-8")
    r = post.post_process(cfg, params, None, tmp_path / "post", solver=solver, report_file=tmp_path / "solver" / "coefficients.out")
    fs = r["full_ship"]
    assert fs["R_total"] == pytest.approx(2 * (1.2 + 2.6))
    assert fs["C_F"] > 0 and fs["C_T"] > fs["C_F"]
    assert (tmp_path / "post" / "resistance_report.md").exists()
    assert (tmp_path / "post" / "wave_profile_hull.csv").exists()
    assert any(p.endswith("wave_profile_hull.png") for p in r["figures"])
    # y+ report from the face values, area weighted, with the target band of the prism design
    yp = r["yplus"]["stats"]
    assert yp["n"] > 0 and 40 <= yp["area_weighted_mean"] <= 70 and yp["target"] == 50
    assert yp["fraction_in_band"] > 0.9 and r["yplus"]["verdict"] == "good"
    assert Path(r["yplus"]["hull_surface"]).exists() and (tmp_path / "post" / "yplus_histogram.png").exists()
    # the y+ report definitions were created with the hull zone
    rd = solver.settings.solution.report_definitions
    assert any(c.args[0] == "yplus_avg" and c.args[1]["surface_names"] == ["ship_1"] for c in rd.surface.__setitem__.call_args_list)
    # nominal wake on the propeller disk (plane surface created at x_p; velocity deficit -> 0 < w < 1)
    wk = r["nominal_wake"]
    assert 0.02 < wk["w_nominal"] < 0.4 and len(wk["radial"]) == 12
    assert (tmp_path / "post" / "nominal_wake.png").exists() and (tmp_path / "post" / "nominal_wake_radial.csv").exists()
    ps = solver.settings.results.surfaces.plane_surface
    ps.create.assert_any_call("prop-plane")
    ps.create.assert_any_call("flow-plane-mid")          # the horizontal plane at half draught for the flow view
    assert ps.__getitem__.return_value.x == pytest.approx(params["propeller"]["x"])
    # advanced settings reached the models: SST + sharp interface + compressive VOF
    assert solver.settings.setup.models.viscous.k_omega_model == "sst"
    assert solver.settings.setup.models.multiphase.vof_parameters.interface_modeling_options.interface_type == "sharp"


def test_meshing_with_mock(cfg_params, tmp_path):
    cfg, params = cfg_params
    from hullres import meshing_pyfluent as msh

    meshing = MagicMock(name="meshing")
    meshing.get_fluent_version.return_value = "26.1.0"
    mu = meshing.meshing_utilities
    mu.get_all_objects.return_value = ["wigley_demo_domain"]
    mu.get_labels.return_value = ["inflow", "outflow", "side", "midplane", "midplane_finer", "top", "bottom", "interface", "ship", "boi"]
    mu.get_cell_zone_count.return_value = 926168
    tasks = {}

    def task(name):
        t = tasks.setdefault(name, MagicMock(name=name))
        if name == "Update Boundaries":
            t.Arguments.return_value = {"BoundaryLabelList": mu.get_labels.return_value[:-1], "BoundaryLabelTypeList": ["wall"] * 9}
        if name == "Update Regions":
            t.Arguments.return_value = {"RegionNameList": ["fluid_air", "fluid_water"], "RegionTypeList": ["fluid", "fluid"]}
        return t
    meshing.workflow.TaskObject.__getitem__.side_effect = task
    meshing.tui.file.write_mesh.side_effect = lambda p: Path(p).write_bytes(b"mesh")
    man = msh.mesh_hull_domain(cfg, params, "wigley_demo_domain.scdocx", tmp_path / "mesh", named_selections={"midplane_finer": 2, "ship": 4}, meshing=meshing)
    assert man["boundaries"]["inflow"] == "pressure-inlet"
    assert man["boundaries"]["interface"] == "internal"
    assert man["boundaries"]["midplane_finer"] == "symmetry"
    # boundary-layer task got the workshop values in mm (free surface) and the y+-sized hull prisms
    calls = [c.args[0] for c in tasks["Add Boundary Layers"].Arguments.set_state.call_args_list]
    abl_args = calls[0]
    assert abl_args["OffsetMethodType"] == "uniform" and abl_args["NumberOfLayers"] == 25
    assert abl_args["FirstHeight"] == pytest.approx(1.0, rel=1e-3)
    assert abl_args["BlLabelList"] == ["interface"] and abl_args["FaceScope"]["GrowOn"] == "selected-labels"
    hull_args = calls[1]
    assert hull_args["BLControlName"] == "prism_hull" and hull_args["BlLabelList"] == ["ship"] and hull_args["NumberOfLayers"] == 8
    assert hull_args["FirstHeight"] == pytest.approx(params["mesh_sizes"]["hull_prism_first_height"] * 1000.0, rel=1e-3)
    assert man["hull_prisms"]["target_yplus"] == 50
    sm_args = tasks["Generate the Surface Mesh"].Arguments.set_state.call_args.args[0]["CFDSurfaceMeshControls"]
    assert sm_args["MinSize"] == pytest.approx(10.0, rel=1e-3) and sm_args["MaxSize"] == pytest.approx(80.0, rel=1e-3)
    meshing.tui.file.write_mesh.assert_called_once()
    assert (tmp_path / "mesh" / "mesh_manifest.json").exists()


def test_geometry_builder_with_mock(cfg_params, tmp_path):
    pytest.importorskip("ansys.geometry.core")
    cfg, params = cfg_params
    from hullres import geometry_pygeometry as geo
    from ansys.geometry.core.math import Point3D

    dom = params["domain"]

    def bbox(lo, hi):
        bb = MagicMock()
        bb.min_corner, bb.max_corner = Point3D(lo), Point3D(hi)
        return bb

    def face(lo, hi):
        f = MagicMock()
        f.bounding_box = bbox(lo, hi)
        return f

    x_in, x_out, y_max, z_bot, z_top = dom["x_in"], dom["x_out"], dom["y_max"], dom["z_bottom"], dom["z_top"]
    water_faces = [face([x_in, 0, z_bot], [x_in, y_max, 0]), face([x_out, 0, z_bot], [x_out, y_max, 0]), face([x_in, 0, z_bot], [x_out, 0, 0]),
                   face([x_in, y_max, z_bot], [x_out, y_max, 0]), face([x_in, 0, z_bot], [x_out, y_max, z_bot]), face([x_in, 0, 0], [x_out, y_max, 0]),
                   face([-1.5, 0, -0.19], [1.5, 0.15, 0])]  # hull face
    air_faces = [face([x_in, 0, 0], [x_in, y_max, z_top]), face([x_out, 0, 0], [x_out, y_max, z_top]), face([x_in, 0, 0], [x_out, 0, z_top]),
                 face([x_in, y_max, 0], [x_out, y_max, z_top]), face([x_in, 0, z_top], [x_out, y_max, z_top]), face([x_in, 0, 0], [x_out, y_max, 0]),
                 face([-1.5, 0, 0], [1.5, 0.15, 0.19])]
    hull = MagicMock(name="hull"); hull.name = "wigley_half"; hull.bounding_box = bbox([-1.507, 0.0, -0.188], [1.507, 0.1507, 0.188])
    water = MagicMock(name="water"); water.name = "fluid_water"; water.faces = water_faces
    air = MagicMock(name="air"); air.name = "fluid_air"; air.faces = air_faces
    boi = MagicMock(name="boi"); boi.name = "boi_wake"; boi.faces = [MagicMock() for _ in range(6)]
    fluid_comp = MagicMock(); fluid_comp.extrude_sketch.side_effect = [water, air]
    boi_comp = MagicMock(); boi_comp.extrude_sketch.return_value = boi
    design = MagicMock(); design.get_all_bodies.return_value = [hull]
    design.add_component.side_effect = [fluid_comp, boi_comp]
    def export(fmt):
        # PyAnsys Geometry writes <design name>.<fmt> into the folder it is given and returns that path
        def _export(location, **_kw):
            f = Path(location) / f"wigley_half.{fmt}"
            f.write_text("x", encoding="utf-8")
            return f
        return _export
    design.export_to_scdocx.side_effect = export("scdocx")
    design.export_to_pmdb.side_effect = export("pmdb")
    design.export_to_fmd.side_effect = RuntimeError("fmd not supported")
    modeler = MagicMock(); modeler.open_file.return_value = design

    man = geo.build_domain(cfg, params, "wigley_half.step", tmp_path / "geom", modeler=modeler)
    ns = man["named_selections"]
    assert ns["ship"] == 2 and ns["interface"] == 2 and ns["inflow"] == 2 and ns["boi_wake"] == 6
    water.subtract.assert_called_once(); air.subtract.assert_called_once()
    design.delete_body.assert_called_with(hull)
    fluid_comp.set_shared_topology.assert_called_once()
    assert "scdocx" in man["files"] and "pmdb" in man["files"]
    # the exported files are renamed to <project>_domain.<fmt> (one predictable file per format)
    assert Path(man["files"]["scdocx"]).name == "wigley_demo_domain.scdocx" and Path(man["files"]["scdocx"]).is_file()
    assert Path(man["preferred_file"]).name == "wigley_demo_domain.scdocx"
    assert any("export fmd failed" in line for line in man["log"])
    assert json.load(open(tmp_path / "geom" / "geometry_manifest.json", encoding="utf-8"))["bodies"]["water"] == "fluid_water"


def test_a_half_hull_in_a_full_domain_is_united_with_its_mirror_before_the_subtraction(cfg_params, tmp_path):
    """0.17.0, after the first live full-domain run: the half hull and its mirror are made one closed solid, so their
    centre-plane faces leave no sheet inside the hull (Fluent Meshing had filled that hull with cells)."""
    pytest.importorskip("ansys.geometry.core")
    import copy

    cfg, params = cfg_params
    params = copy.deepcopy(params)
    from hullres import geometry_pygeometry as geo
    from ansys.geometry.core.math import Point3D

    params["symmetry"] = dict(params.get("symmetry") or {}, input_kind="half", input_side="+y", domain="full", force_factor=1.0)
    dom = params["domain"]
    dom["symmetry"] = "full"
    dom["y_min"] = -float(dom["y_max"])

    def bbox(lo, hi):
        bb = MagicMock()
        bb.min_corner, bb.max_corner = Point3D(lo), Point3D(hi)
        return bb
    hull = MagicMock(name="hull"); hull.name = "wigley_half"; hull.bounding_box = bbox([-1.507, 0.0, -0.188], [1.507, 0.1507, 0.188])
    mirror = MagicMock(name="mirror"); mirror.name = "wigley_half_mirror"
    hull.copy.return_value = mirror
    water = MagicMock(name="water"); water.name = "fluid_water"; water.faces = []
    air = MagicMock(name="air"); air.name = "fluid_air"; air.faces = []
    fluid_comp = MagicMock(); fluid_comp.extrude_sketch.side_effect = [water, air]
    boi_comp = MagicMock(); boi_comp.extrude_sketch.return_value = MagicMock(faces=[])
    design = MagicMock(); design.get_all_bodies.return_value = [hull]
    design.add_component.side_effect = [fluid_comp, boi_comp, MagicMock(), MagicMock()]
    design.export_to_scdocx.side_effect = lambda location, **_kw: (Path(location) / "x.scdocx").write_text("x") or Path(location) / "x.scdocx"
    design.export_to_pmdb.side_effect = RuntimeError("no")
    design.export_to_fmd.side_effect = RuntimeError("no")
    modeler = MagicMock(); modeler.open_file.return_value = design
    try:
        man = geo.build_domain(cfg, params, "wigley_half.step", tmp_path / "geom", modeler=modeler)
        log = man["log"]
    except Exception:                       # the labelling of the mocked faces may refuse: the order of the calls is what counts
        log = []
    mirror.mirror.assert_called_once()
    hull.unite.assert_called_once_with(mirror)
    # the united hull is subtracted once from each block; the mirror, consumed by the union, is never subtracted
    assert [c.args[0] for c in water.subtract.call_args_list] == [hull] and [c.args[0] for c in air.subtract.call_args_list] == [hull]
    if log:
        assert any("united with it (1 of 1" in line for line in log)


def test_a_full_domain_describes_the_hull_inside_as_a_void_and_never_meshes_it(cfg_params, tmp_path):
    """0.17.0, after the first live full-domain runs: described as 'only fluid regions with no voids', Fluent Meshing
    filled the hull's closed inside with cells.  A full domain is described with voids, and a dead region stays dead;
    a half domain keeps the validated description."""
    import copy

    cfg, params = cfg_params
    from hullres import meshing_pyfluent as msh

    def run(p, labels, regions, out):
        meshing = MagicMock(name="meshing")
        meshing.get_fluent_version.return_value = "26.1.0"
        mu = meshing.meshing_utilities
        mu.get_all_objects.return_value = ["d"]
        mu.get_labels.return_value = labels
        mu.get_cell_zone_count.return_value = 1000
        tasks = {}

        def task(name):
            t = tasks.setdefault(name, MagicMock(name=name))
            if name == "Update Regions":
                t.Arguments.return_value = regions
            return t
        meshing.workflow.TaskObject.__getitem__.side_effect = task
        meshing.tui.file.write_mesh.side_effect = lambda f: Path(f).write_bytes(b"mesh")
        msh.mesh_hull_domain(cfg, p, "d.scdocx", tmp_path / out, named_selections={"ship": 4}, meshing=meshing)
        return tasks

    full = copy.deepcopy(params)
    full["domain"]["symmetry"] = "full"
    t = run(full, ["inflow", "outflow", "side", "top", "bottom", "interface", "ship", "boi"],
            {"RegionNameList": ["fluid_air", "fluid_water", "dead0-ship"], "RegionTypeList": ["fluid", "fluid", "dead"]}, "full")
    dg = t["Describe Geometry"].Arguments.set_state.call_args.args[0]
    assert dg["SetupType"] == "The geometry consists of both fluid and solid regions and/or voids"
    ur = t["Update Regions"].Arguments.set_state.call_args.args[0]
    assert dict(zip(ur["RegionNameList"], ur["RegionTypeList"])) == {"fluid_air": "fluid", "fluid_water": "fluid", "dead0-ship": "dead"}
    half = run(params, ["inflow", "outflow", "side", "midplane", "top", "bottom", "interface", "ship", "boi"],
               {"RegionNameList": ["fluid_air", "fluid_water"], "RegionTypeList": ["fluid", "fluid"]}, "half")
    assert half["Describe Geometry"].Arguments.set_state.call_args.args[0]["SetupType"] == "The geometry consists of only fluid regions with no voids"


def _mock_meshing(write):
    meshing = MagicMock(name="meshing")
    meshing.get_fluent_version.return_value = "26.1.0"
    mu = meshing.meshing_utilities
    mu.get_all_objects.return_value = ["d"]
    mu.get_labels.return_value = ["inflow", "outflow", "side", "midplane", "top", "bottom", "interface", "ship", "boi"]
    mu.get_cell_zone_count.return_value = 1000
    tasks = {}

    def task(name):
        t = tasks.setdefault(name, MagicMock(name=name))
        if name == "Update Regions":
            t.Arguments.return_value = {"RegionNameList": ["fluid_air", "fluid_water"], "RegionTypeList": ["fluid", "fluid"]}
        return t
    meshing.workflow.TaskObject.__getitem__.side_effect = task
    meshing.tui.file.write_mesh.side_effect = write
    return meshing


def test_a_rerun_replaces_the_earlier_mesh_and_a_mesh_not_written_stops_the_stage(cfg_params, tmp_path):
    """15 Nov: Fluent Meshing's write leaves an existing file in place when driven from a script, so a re-run in the same
    folder solved on the earlier mesh (11.1 M cells instead of the 5.93 M just made).  The old file is removed first,
    and a write that leaves no file stops the stage."""
    cfg, params = cfg_params
    from hullres import meshing_pyfluent as msh

    out = tmp_path / "mesh"
    out.mkdir()
    old = out / f"{cfg.get('project_name', 'hull')}_hull.msh.h5"
    old.write_bytes(b"earlier run")

    def refuse_to_replace(f):            # what Fluent Meshing does with an existing file
        if not Path(f).exists():
            Path(f).write_bytes(b"this run")
    man = msh.mesh_hull_domain(cfg, params, "d.scdocx", out, named_selections={"ship": 4}, meshing=_mock_meshing(refuse_to_replace))
    assert Path(man["mesh_file"]).read_bytes() == b"this run"

    with pytest.raises(RuntimeError, match="did not write the mesh file"):
        msh.mesh_hull_domain(cfg, params, "d.scdocx", out, named_selections={"ship": 4}, meshing=_mock_meshing(lambda f: None))
    assert not old.exists()                          # no earlier mesh left for a later stage to pick up


def test_the_solver_refuses_a_mesh_file_that_is_not_the_one_the_mesh_stage_made(tmp_path):
    from hullres.solver_pyfluent import stale_mesh

    mesh = tmp_path / "hull.msh.h5"
    mesh.write_bytes(b"x")
    (tmp_path / "mesh_manifest.json").write_text(json.dumps({"mesh_file": str(mesh), "cell_count": 5930692}), encoding="utf-8")
    assert "holds 11,121,662 cells but the mesh stage made 5,930,692" in stale_mesh(mesh, 11121662)
    assert stale_mesh(mesh, 5930692) is None and stale_mesh(mesh, 5950000) is None     # the same mesh, within 1 %
    assert stale_mesh(mesh, None) is None                                               # count unknown: nothing to compare
    assert stale_mesh(tmp_path / "other.msh.h5", 11121662) is None                      # the manifest names another file


def test_a_fresh_solve_removes_an_earlier_runs_report_files(tmp_path):
    """16 November: Fluent wrote the new drag history to coefficients_1_1.out because a stopped run had left
    coefficients.out, and the self-propelled run read the old file (140 N instead of 18.7 N)."""
    from hullres.solver_pyfluent import clear_report_files

    for name in ("coefficients.out", "coefficients_1_1.out", "coefficients_from_400.out", "other.out"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    lines = []
    clear_report_files(tmp_path, lines.append)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.out"]
    assert len(lines) == 3
    clear_report_files(tmp_path, lines.append)          # nothing left to remove: no error, no line
    assert len(lines) == 3
