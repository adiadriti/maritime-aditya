"""
validate_api_paths.py — check that every PyFluent settings path and every Fluent
Meshing workflow argument used by hullres exists in the generated API classes of
the installed ansys-fluent-core, for a given Fluent release.

No Fluent licence or session is needed; it only inspects the generated classes.

    python tools/validate_api_paths.py            # all releases known to the installed PyFluent
    python tools/validate_api_paths.py 261 252    # specific releases
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys

SOLVER_PATHS = """
file.read_mesh file.read_case_data file.read_data file.write
file.interpolate file.interpolate.write_data file.interpolate.write_data.file_name file.interpolate.write_data.cell_zones
file.interpolate.write_data.fields file.interpolate.write_data.binary_format
file.interpolate.read_data file.interpolate.read_data.file_name file.interpolate.read_data.cell_zones
mesh.check mesh.scale mesh.size_info
setup.general.solver.type setup.general.solver.time
setup.general.operating_conditions.gravity.enable setup.general.operating_conditions.gravity.components
setup.models.energy.enabled setup.models.viscous.model setup.models.viscous.k_omega_model
setup.models.viscous.near_wall_treatment.wall_treatment setup.models.viscous.options.curvature_correction
setup.models.viscous.options.production_limiter.enabled setup.models.viscous.k_epsilon_model
setup.models.viscous.turbulence_expert.turbulence_damping
setup.models.viscous.turbulence_expert.turbulence_damping.enable_turb_damping
setup.models.viscous.turbulence_expert.turbulence_damping.turb_damping_factor
setup.models.multiphase.number_of_phases.number_of_eulerian_phases
setup.models.multiphase.vof_parameters.vof_formulation setup.models.multiphase.vof_parameters.vof_cutoff
setup.models.multiphase.vof_parameters.interface_modeling_options.interface_type
setup.models.multiphase.vof_parameters.interface_modeling_options.anti_diffusion
setup.models.multiphase.vof_parameters.interface_modeling_options.anti_diffusion_factor
setup.models.multiphase.advanced_formulation.implicit_body_force setup.models.multiphase.vof_sub_models.open_channel_flow
setup.models.multiphase.phases.rename setup.models.multiphase.phases[x].material
setup.materials.fluid[x].density.option setup.materials.fluid[x].density.value
setup.materials.fluid[x].viscosity.option setup.materials.fluid[x].viscosity.value setup.materials.database.copy_by_name
setup.cell_zone_conditions.fluid[x].phase[m].sources setup.cell_zone_conditions.fluid[x].phase[m].sources.enable
setup.cell_zone_conditions.fluid[x].phase[m].sources.terms
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.numerical_beach
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_id
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_multi_dir
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_damp_type
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_inlet_bndr
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_dir_ni
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_dir_nj
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_dir_nk
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_damp_len_spec
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_end_point
setup.cell_zone_conditions.fluid[x].phase[m].multiphase.beach_wave_len
setup.boundary_conditions.set_zone_type
setup.boundary_conditions.pressure_inlet[x].phase[m].momentum.direction_specification_method
setup.boundary_conditions.pressure_inlet[x].phase[m].turbulence.turbulence_specification
setup.boundary_conditions.pressure_inlet[x].phase[m].turbulence.turbulent_intensity
setup.boundary_conditions.pressure_inlet[x].phase[m].turbulence.turbulent_length_scale
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.open_channel
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.inlet_number
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.phase_spec
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.flow_spec
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.free_surface_level.value
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.vmag.value
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.ht_bottom.value
setup.boundary_conditions.pressure_inlet[x].phase[m].multiphase.den_spec
setup.boundary_conditions.pressure_outlet[x].phase[m].momentum.backflow_dir_spec_method
setup.boundary_conditions.pressure_outlet[x].phase[m].momentum.backflow_pressure_spec
setup.boundary_conditions.pressure_outlet[x].phase[m].multiphase.open_channel
setup.boundary_conditions.pressure_outlet[x].phase[m].multiphase.outlet_group_id
setup.boundary_conditions.pressure_outlet[x].phase[m].multiphase.phase_spec
setup.boundary_conditions.pressure_outlet[x].phase[m].multiphase.free_surface_level.value
setup.boundary_conditions.pressure_outlet[x].phase[m].multiphase.bottom_level.value
setup.boundary_conditions.pressure_outlet[x].phase[m].multiphase.density_interpolation_method
setup.named_expressions[x].definition setup.named_expressions.compute
setup.reference_values.area setup.reference_values.density setup.reference_values.velocity setup.reference_values.length setup.reference_values.zone
solution.report_definitions.drag[x].zones solution.report_definitions.drag[x].force_vector solution.report_definitions.drag[x].report_output_type
solution.report_definitions.lift[x].force_vector solution.report_definitions.moment[x].mom_center solution.report_definitions.moment[x].mom_axis
solution.report_definitions.expression[x].define solution.report_definitions.single_valued_expression[x].definition
solution.report_definitions.surface[x].report_type solution.report_definitions.surface[x].field solution.report_definitions.surface[x].surface_names
solution.report_definitions.volume[x].report_type solution.report_definitions.volume[x].field solution.report_definitions.volume[x].cell_zones
solution.report_definitions.compute
solution.monitor.report_files[x].report_defs solution.monitor.report_files[x].file_name solution.monitor.report_files[x].frequency
solution.monitor.report_plots[x].report_defs solution.monitor.residual.options.criterion_type solution.monitor.residual.options.plot
solution.methods.p_v_coupling.flow_scheme
solution.methods.spatial_discretization.gradient_scheme solution.methods.spatial_discretization.discretization_scheme[x]
solution.methods.warped_face_gradient_correction.enable
solution.controls.pseudo_time_explicit_relaxation_factor.global_dt_pseudo_relax[x] solution.controls.equations[x]
solution.controls.p_v_controls solution.controls.p_v_controls.explicit_pressure_under_relaxation
solution.controls.p_v_controls.explicit_momentum_under_relaxation
solution.controls.p_v_controls.explicit_volume_fraction_under_relaxation
solution.initialization.initialization_type solution.initialization.compute_defaults
solution.initialization.open_channel_auto_init.boundary_zone solution.initialization.standard_initialize
solution.run_calculation.pseudo_time_settings.time_step_method.time_step_method
solution.run_calculation.pseudo_time_settings.time_step_method.time_step_size_scale_factor
solution.run_calculation.pseudo_time_settings.time_step_method.length_scale_methods
solution.run_calculation.iter_count solution.run_calculation.iterate
solution.run_calculation.interrupt solution.run_calculation.interrupt.interrupt_at
results.surfaces.iso_surface[x].field results.surfaces.iso_surface[x].iso_values results.surfaces.iso_surface[x].zones results.surfaces.iso_surface[x].surfaces
results.surfaces.plane_surface[x].method results.surfaces.plane_surface[x].x
results.surfaces.line_surface[x].p0 results.surfaces.line_surface[x].p1
results.graphics.picture.use_window_resolution results.graphics.picture.save_picture
results.graphics.contour[x].field results.graphics.contour[x].surfaces_list
results.graphics.mesh[x].surfaces_list results.graphics.mesh[x].options.edges results.graphics.mesh[x].options.faces
results.graphics.mesh[x].options.nodes results.graphics.mesh[x].edge_type_options.edge_type
results.graphics.mesh[x].coloring.option results.graphics.mesh[x].coloring.manual.edges results.graphics.mesh[x].coloring.manual.faces
results.graphics.mesh[x].display
results.graphics.pathline[x].field results.graphics.pathline[x].release_from_surfaces results.graphics.pathline[x].option.step
results.graphics.pathline[x].display
results.graphics.views.mirror_zones results.graphics.views.restore_view
mesh.adapt.predefined_criteria.multiphase.vof mesh.adapt.set.dynamic_adaption mesh.adapt.set.dynamic_adaption.enable
mesh.adapt.set.dynamic_adaption_frequency mesh.adapt.set.maximum_refinement_level
mesh.adapt.set.minimum_edge_length mesh.adapt.set.maximum_cell_count mesh.adapt.set.adaption_method
""".split()

# paths that exist only in some releases: the scripts fall back automatically
OPTIONAL_PATHS = """
setup.models.multiphase.model
setup.models.multiphase.models
setup.boundary_conditions.pressure_outlet[x].phase[m].multiphase.pressure_spec_method
solution.initialization.open_channel_auto_init.open_channel_initialization_method
solution.initialization.open_channel_auto_init.flat_init
solution.calculation_activity.auto_save.data_frequency
file.auto_save.data_frequency
solution.report_definitions.single_valued_expression[x].definition
solution.report_definitions.expression[x].define
setup.boundary_conditions.pressure_outlet[x].phase[m].turbulence.backflow_turbulent_intensity
setup.boundary_conditions.pressure_outlet[x].phase[m].turbulence.backflow_turbulent_length_scale
solution.methods.pseudo_time_method.formulation.coupled_solver
""".split()

MESHING_ARGS = {
    "ImportGeometry": (["FileFormat", "ImportType", "LengthUnit", "UseBodyLabels", "FileName"], {}),
    "AddLocalSizingWTM": (["AddChild", "BOIControlName", "BOIExecution", "BOIZoneorLabel", "BOIFaceLabelList", "BOISize", "BOIGrowthRate"], {}),
    "GenerateTheSurfaceMeshWTM": (["CFDSurfaceMeshControls"], {"CFDSurfaceMeshControls": ["MinSize", "MaxSize", "GrowthRate", "SizeFunctions", "CurvatureNormalAngle", "CellsPerGap", "ScopeProximityTo"]}),
    "ImproveSurfaceMesh": (["FaceQualityLimit"], {}),
    "GeometrySetup": (["SetupType", "CappingRequired", "WallToInternal", "InvokeShareTopology", "Multizone"], {}),
    "UpdateBoundaries": (["SelectionType", "BoundaryLabelList", "BoundaryLabelTypeList", "OldBoundaryLabelList", "OldBoundaryLabelTypeList"], {}),
    "UpdateRegions": (["RegionNameList", "RegionTypeList", "OldRegionNameList", "OldRegionTypeList"], {}),
    "AddBoundaryLayers": (["AddChild", "BLControlName", "OffsetMethodType", "NumberOfLayers", "Rate", "FirstHeight", "FaceScope", "BlLabelList"], {"FaceScope": ["GrowOn", "RegionsType"]}),
    "GenerateTheVolumeMeshWTM": (["Solver", "VolumeFill", "SizingMethod", "VolumeFillControls", "ParallelMeshing"], {"VolumeFillControls": ["HexMinCellLength", "HexMaxCellLength", "PeelLayers"]}),
}


def _resolve(root, path):
    """Resolve a dotted settings or Command/argument path on a generated PyFluent root class."""
    cls = root
    parents = []
    for part in path.split("."):
        m = re.match(r"(\w+)(\[.*\])?$", part)
        if not m:
            raise KeyError(part)
        name, idx = m.group(1), m.group(2)
        cc = getattr(cls, "_child_classes", None) or {}
        ac = getattr(cls, "_argument_classes", None) or {}
        aliases = getattr(cls, "_child_aliases", None) or {}
        arg_names = getattr(cls, "argument_names", None) or ()
        parents.append(cls)
        if name in cc:
            cls = cc[name]
        elif name in ac:
            cls = ac[name]
        elif name in aliases:
            sub = cls
            stack = list(parents[:-1])
            for p2 in aliases[name][0].split("/"):
                if p2 == "..":
                    if not stack:
                        raise KeyError(name)
                    sub = stack.pop()
                else:
                    stack.append(sub)
                    sub_cc = getattr(sub, "_child_classes", None) or {}
                    sub_ac = getattr(sub, "_argument_classes", None) or {}
                    if p2 in sub_cc:
                        sub = sub_cc[p2]
                    elif p2 in sub_ac:
                        sub = sub_ac[p2]
                    else:
                        raise KeyError(name)
            cls = sub
        elif name in arg_names:
            cls = getattr(cls, name, object)
        else:
            raise KeyError(name)
        if idx:
            cls = getattr(cls, "child_object_type", cls)
    return cls


def check_solver(ver: str):
    try:
        settings = importlib.import_module(f"ansys.fluent.core.generated.solver.settings_{ver}")
    except ImportError:
        settings = importlib.import_module(f"ansys.fluent.core.generated.v{ver}.solver.settings")
    root = settings.root
    missing = [p for p in SOLVER_PATHS if _missing(root, p)]
    optional = [p for p in OPTIONAL_PATHS if not _missing(root, p)]
    return missing, optional


def _missing(root, path) -> bool:
    try:
        _resolve(root, path)
        return False
    except Exception:
        return True


def _extract_attr_names(cls) -> set[str]:
    names: set[str] = set()
    try:
        src = inspect.getsource(cls)
        names |= set(re.findall(r"^\s+self\.([A-Za-z]\w*)\s*=", src, re.M))
    except Exception:
        pass
    for k in dir(cls):
        if not k.startswith("_"):
            names.add(k)
    return names


def check_meshing(ver: str):
    try:
        mod = importlib.import_module(f"ansys.fluent.core.generated.datamodel_{ver}.meshing")
    except ImportError:
        mod = importlib.import_module(f"ansys.fluent.core.generated.v{ver}.meshing.meshing")
    Root = mod.Root
    missing = []
    for cmd, (top, nested) in MESHING_ARGS.items():
        try:
            cls = getattr(Root, cmd)
        except Exception as exc:
            missing.append(f"{cmd}: {exc}")
            continue
        if not top and not nested:
            continue
        arg_cands = [v for k, v in vars(cls).items() if k.endswith("Arguments") and inspect.isclass(v)]
        argcls = arg_cands[0] if arg_cands else cls
        top_names = _extract_attr_names(argcls)
        missing += [f"{cmd}.{a}" for a in top if a not in top_names]
        for grp, keys in nested.items():
            sub_cls = getattr(argcls, "_" + grp, None) or getattr(argcls, grp, None)
            if sub_cls is None:
                missing += [f"{cmd}.{grp}.{k}" for k in keys]
                continue
            names = _extract_attr_names(sub_cls)
            missing += [f"{cmd}.{grp}.{k}" for k in keys if k not in names]
    return missing


def main(argv=None) -> int:
    import ansys.fluent.core as pyfluent
    from hullres.ansys_compat import pyfluent_supported_codes

    print(f"ansys-fluent-core {pyfluent.__version__}")
    known = [f"{c:03d}" for c in sorted(pyfluent_supported_codes(pyfluent), reverse=True) if c >= 242]
    vers = (argv if argv is not None else sys.argv[1:]) or known or ["261", "252", "251", "242"]
    rc = 0
    for ver in vers:
        try:
            miss, opt = check_solver(ver)
            print(f"\nFluent 20{ver[:2]} R{ver[2]} solver settings: {len(SOLVER_PATHS) - len(miss)}/{len(SOLVER_PATHS)} paths present")
            for m in miss:
                print("   MISSING", m)
            print("   release-specific paths available:", ", ".join(opt) or "none")
            mm = check_meshing(ver)
            print(f"Fluent 20{ver[:2]} R{ver[2]} meshing workflow arguments: {'all present' if not mm else mm}")
            if ver == "261" and (miss or mm):
                rc = 1
        except Exception as exc:
            print(f"\nFluent {ver}: not available in this PyFluent build ({exc})")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
