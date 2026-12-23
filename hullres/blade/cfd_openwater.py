"""Blade-resolved open-water RANS in PyFluent.

The domain may use one rotating passage, an entire rotating wheel, or a
rotating inner region with stationary far field. Dimensions and all load
reports are SI. Force stability and residual checks qualify each advance
ratio separately. A pitch correction is a proposed geometry change and
requires a fresh solve before a thrust match can be established.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import propeller as pr
from .. import solver_pyfluent as sol
from ..progress import atomic_write_text
from ..solver_pyfluent import StageLog, _set_active, _try, ensure_water
from .frames import hand_sign
from .spec import BladeGeometry, OperatingCondition

# Critical settings checked offline against the generated PyFluent settings trees.
VERIFIED_SETTINGS_261_PATHS: Tuple[Tuple[str, ...], ...] = (
    ("setup", "general", "solver", "time"),
    ("setup", "general", "solver", "type"),
    ("setup", "general", "operating_conditions", "operating_pressure"),
    ("setup", "models", "viscous", "model"),
    ("setup", "models", "viscous", "k_omega_model"),
    ("setup", "models", "viscous", "transition_module"),
    ("setup", "models", "multiphase", "model"),
    ("setup", "models", "multiphase", "phase_interaction", "mass_transfer_list", "*", "mt_method"),
    ("setup", "models", "multiphase", "phase_interaction", "mass_transfer_list", "*", "mt_cav_group", "mt_cav_mod_opt"),
    ("setup", "models", "multiphase", "phase_interaction", "mass_transfer_list", "*", "mt_cav_group", "mt_cav_prop", "mt_cav_p_vap_constant"),
    ("setup", "models", "multiphase", "phase_interaction", "mass_transfer_list", "*", "mt_cav_group", "mt_cav_model_constants", "mt_cav_schnerr_bub_num_den"),
    ("setup", "models", "multiphase", "phases", "*", "material"),
    ("setup", "models", "multiphase", "phase_interaction", "mass_transfer_list"),
    ("setup", "materials", "fluid"),
    ("setup", "cell_zone_conditions", "fluid", "*", "reference_frame", "frame_motion"),
    ("setup", "cell_zone_conditions", "fluid", "*", "reference_frame", "reference_frame_axis_origin", "*", "value"),
    ("setup", "cell_zone_conditions", "fluid", "*", "reference_frame", "reference_frame_axis_direction", "*", "value"),
    ("setup", "cell_zone_conditions", "fluid", "*", "reference_frame", "mrf_omega", "value"),
    ("setup", "boundary_conditions", "velocity_inlet", "*", "momentum", "velocity_components", "*", "value"),
    ("setup", "boundary_conditions", "velocity_inlet", "*", "momentum", "reference_frame"),
    ("setup", "boundary_conditions", "pressure_inlet", "*", "momentum", "gauge_total_pressure", "value"),
    ("setup", "boundary_conditions", "pressure_outlet", "*", "momentum", "gauge_pressure", "value"),
    ("setup", "boundary_conditions", "symmetry"),
    ("setup", "boundary_conditions", "periodic"),
    ("setup", "boundary_conditions", "wall", "*", "momentum", "wall_motion"),
    ("setup", "boundary_conditions", "wall", "*", "momentum", "relative"),
    ("setup", "boundary_conditions", "wall", "*", "momentum", "velocity_spec"),
    ("setup", "boundary_conditions", "wall", "*", "momentum", "rotation_speed", "value"),
    ("solution", "report_definitions", "drag", "*", "report_output_type"),
    ("solution", "report_definitions", "moment", "*", "report_output_type"),
    ("setup", "boundary_conditions", "wall", "*", "turbulence", "roughness_height"),
    ("setup", "mesh_interfaces", "auto_create"),
    ("solution", "report_definitions", "drag", "*", "force_vector"),
    ("solution", "report_definitions", "drag", "*", "zones"),
    ("solution", "report_definitions", "moment", "*", "mom_axis"),
    ("solution", "report_definitions", "moment", "*", "mom_center"),
    ("solution", "report_definitions", "moment", "*", "zones"),
    ("solution", "run_calculation", "iterate"),
)


@dataclass
class OpenWaterCFDConfig:
    """ITTC 7.5-03-03-01 open-water 3D RANS + Schnerr-Sauer Cavitation configuration."""

    mode: str = "periodic"              # "periodic" (1/Z single passage) | "full_mrf" (360-deg rotor + outer domain)
    upstream_over_D: float = 4.0
    downstream_over_D: float = 8.0
    outer_radius_over_D: float = 5.0
    mrf_radius_over_D: float = 0.58     # 1.16 * R (ITTC: 1.10-1.25 R around blade tips)
    mrf_length_over_D: float = 0.48
    target_yplus: Optional[float] = None  # None -> auto: 1.0 for model scale, 45.0 for full scale
    prism_layers: int = 12
    prism_growth: float = 1.20
    blade_min_size_over_D: float = 0.0035
    blade_max_size_over_D: float = 0.020
    surface_roughness_kp_m: float = 30.0e-6
    enable_cavitation: bool = False     # Set True for 2-phase Mixture + Schnerr-Sauer mass-transfer cavitation
    bubble_number_density: float = 1.0e11
    iterations_per_J: int = 400
    cavitation_iterations: int = 150
    processor_count: int = 4
    gpu: bool = False                   # True: launch Fluent 26.1 Native GPU solver (-gpu) with CPU MPI fallback
    auto_pitch_trim: bool = True
    pitch_trim_tol_rel: float = 0.003   # 0.3 % target thrust match!
    multi_j_curve: bool = False         # True: solve 3-point open-water MRF curve around J_design on one mesh
    j_points: Optional[List[float]] = None  # Explicit J values; J_design is always included
    nozzle_spec: Optional[Any] = None   # Optional NozzleSpec (19A / 37 / 33_decel) cut into stationary_fluid
    esd_spec: Optional[Any] = None      # Optional ESDSpec (PBCF / PSS) integrated into open-water / periodic CFD domain
    skip_spaceclaim: bool = False       # True: skip external SpaceClaim/Discovery PMDB step (pure OpenCascade XCAF)
    force_window: int = 30             # consecutive iterations per point, including the final one
    force_tolerance: float = 0.01      # max relative peak-to-peak variation over the tail
    residual_tolerance: float = 1e-4   # continuity and Cartesian momentum residuals
    product_version: Optional[str] = None


def rotation_axis_cfd(hand: str = "right") -> List[float]:
    """Right-hand-rule rotation unit vector in ``hullres`` CFD coordinates (+x aft, +y stbd, +z up)
    for positive angular speed ``omega = +2 * pi * n > 0``.
    """
    eps = hand_sign(hand)
    return [-float(eps), 0.0, 0.0]


def propeller_prism_sizing(
    geom: BladeGeometry,
    cond: OperatingCondition,
    target_yplus: Optional[float] = None,
    n_layers: int = 12,
    growth: float = 1.20,
) -> Dict[str, float]:
    """First-principles turbulent flat-plate skin-friction sizing for blade prism boundary layers at 0.7R."""
    n_rps = float(cond.shaft_rpm or 120.0) / 60.0
    V_A = cond.V_A_mean
    r07 = 0.70 * geom.R_m
    V_R07 = math.hypot(V_A, 2.0 * math.pi * n_rps * r07)
    xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
    ch = np.array([s.chord_m for s in geom.stations], dtype=float)
    c07 = float(np.interp(0.70, xr, ch))
    Re_07 = max(V_R07 * c07 / max(cond.nu, 1e-12), 1e4)
    if target_yplus is not None:
        yp = float(target_yplus)
    elif Re_07 < 5.0e6:
        yp = 1.0
    else:
        yp = min(max(45.0 * ((Re_07 / 5.0e6) ** 0.65), 45.0), 180.0)
    cf = 0.026 / (Re_07 ** (1.0 / 7.0))
    u_tau = V_R07 * math.sqrt(0.5 * cf)
    y1 = max(yp * cond.nu / max(u_tau, 1e-9), 1.0e-6)
    total_bl = y1 * (growth ** n_layers - 1.0) / max(growth - 1.0, 1e-9)
    return {
        "Re_07R": Re_07,
        "V_R_07R_ms": V_R07,
        "chord_07R_m": c07,
        "target_yplus": yp,
        "first_height_m": y1,
        "n_layers": int(n_layers),
        "growth_rate": float(growth),
        "total_thickness_m": total_bl,
        "use_transition_sst": bool(Re_07 < 5.0e6 and yp <= 2.5),
    }


def _write_xcaf_named_domain_step(
    solids_with_classifiers: Sequence[Tuple[str, Any, Callable[[np.ndarray, np.ndarray], str]]],
    out_p: Path,
) -> Tuple[bool, Dict[str, int]]:
    """Export an OpenCascade STEP AP214 file with XCAF body & face ``TDataStd_Name`` labels so Ansys Fluent
    Watertight Meshing imports exact boundary labels (``inflow``, ``outflow``, ``outer_slip``, ``mrf_interface``,
    ``rotor_wall``, ``periodic_side``).
    """
    label_counts: Dict[str, int] = {}
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.Interface import Interface_Static
        from OCP.STEPCAFControl import STEPCAFControl_Writer
        from OCP.TCollection import TCollection_ExtendedString
        from OCP.TDataStd import TDataStd_Name
        from OCP.TDocStd import TDocStd_Document
        from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        from OCP.XCAFDoc import XCAFDoc_DocumentTool

        writer = STEPCAFControl_Writer()
        Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
        Interface_Static.SetCVal_s("write.step.unit", "M")
        writer.SetNameMode(True)

        doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
        shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

        for body_name, cq_obj, face_cls in solids_with_classifiers:
            raw_shape = cq_obj.val().wrapped if hasattr(cq_obj, "val") else cq_obj.wrapped
            exp_sol = TopExp_Explorer(raw_shape, TopAbs_SOLID)
            ocp_shape = TopoDS.Solid_s(exp_sol.Current()) if exp_sol.More() else raw_shape
            body_lbl = shape_tool.AddShape(ocp_shape, False)
            TDataStd_Name.Set_s(body_lbl, TCollection_ExtendedString(body_name))

            exp = TopExp_Explorer(ocp_shape, TopAbs_FACE)
            while exp.More():
                face = TopoDS.Face_s(exp.Current())
                box = Bnd_Box()
                BRepBndLib.Add_s(face, box)
                xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
                lo = np.array([xmin, ymin, zmin], dtype=float)
                hi = np.array([xmax, ymax, zmax], dtype=float)
                fname = face_cls(lo, hi)
                f_lbl = shape_tool.AddSubShape(body_lbl, face)
                if not f_lbl.IsNull():
                    TDataStd_Name.Set_s(f_lbl, TCollection_ExtendedString(fname))
                    label_counts[fname] = label_counts.get(fname, 0) + 1
                exp.Next()

        if not writer.Transfer(doc):
            return False, {}
        status = writer.Write(str(out_p))
        return (status == IFSelect_RetDone and out_p.is_file()), label_counts
    except Exception:
        return False, {}


def _write_named_multisolid_stl(
    solids_with_classifiers: Sequence[Tuple[str, Any, Callable[[np.ndarray, np.ndarray], str]]],
    out_stl: Path,
    linear_deflection: float,
) -> Dict[str, int]:
    """Tessellate OpenCascade fluid solid(s) via ``BRepMesh_IncrementalMesh`` (preserving exact shared edge vertices
    across adjacent B-Rep faces) into a multi-solid ASCII ``.stl`` carrying ``solid <boundary_label>`` blocks
    (``inflow``, ``outflow``, ``outer_slip``, ``rotor_wall``) that Ansys Fluent Watertight Meshing imports natively.
    """
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    grouped_tris: Dict[str, List[np.ndarray]] = {}
    for _body_name, cq_obj, face_cls in solids_with_classifiers:
        raw_shape = cq_obj.val().wrapped if hasattr(cq_obj, "val") else cq_obj.wrapped
        exp_sol = TopExp_Explorer(raw_shape, TopAbs_SOLID)
        ocp_shape = TopoDS.Solid_s(exp_sol.Current()) if exp_sol.More() else raw_shape
        BRepMesh_IncrementalMesh(ocp_shape, float(linear_deflection), False, 0.20, True)

        exp = TopExp_Explorer(ocp_shape, TopAbs_FACE)
        while exp.More():
            face = TopoDS.Face_s(exp.Current())
            box = Bnd_Box()
            BRepBndLib.Add_s(face, box)
            xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
            fname = face_cls(np.array([xmin, ymin, zmin], dtype=float), np.array([xmax, ymax, zmax], dtype=float))

            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is not None:
                trsf = loc.Transformation()
                n_v = tri.NbNodes()
                n_t = tri.NbTriangles()
                f_verts = np.empty((n_v, 3), dtype=float)
                for i in range(1, n_v + 1):
                    pt = tri.Node(i).Transformed(trsf)
                    f_verts[i - 1] = (pt.X(), pt.Y(), pt.Z())
                rev = face.Orientation() == TopAbs_REVERSED
                f_tris = np.empty((n_t, 3, 3), dtype=float)
                for i in range(1, n_t + 1):
                    n1, n2, n3 = tri.Triangle(i).Get()
                    if rev:
                        f_tris[i - 1, 0] = f_verts[n1 - 1]
                        f_tris[i - 1, 1] = f_verts[n3 - 1]
                        f_tris[i - 1, 2] = f_verts[n2 - 1]
                    else:
                        f_tris[i - 1, 0] = f_verts[n1 - 1]
                        f_tris[i - 1, 1] = f_verts[n2 - 1]
                        f_tris[i - 1, 2] = f_verts[n3 - 1]
                grouped_tris.setdefault(fname, []).append(f_tris)
            exp.Next()

    out_stl.parent.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    with out_stl.open("w", encoding="ascii", newline="\n") as fh:
        for label, chunks in grouped_tris.items():
            tris = np.vstack(chunks)
            counts[label] = int(len(tris))
            e1 = tris[:, 1] - tris[:, 0]
            e2 = tris[:, 2] - tris[:, 0]
            nrm = np.cross(e1, e2)
            nlen = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
            nrm = nrm / nlen
            fh.write(f"solid {label}\n")
            for k in range(len(tris)):
                nx, ny, nz = nrm[k]
                v0, v1, v2 = tris[k, 0], tris[k, 1], tris[k, 2]
                fh.write(
                    f"  facet normal {nx:.7e} {ny:.7e} {nz:.7e}\n"
                    f"    outer loop\n"
                    f"      vertex {v0[0]:.8e} {v0[1]:.8e} {v0[2]:.8e}\n"
                    f"      vertex {v1[0]:.8e} {v1[1]:.8e} {v1[2]:.8e}\n"
                    f"      vertex {v2[0]:.8e} {v2[1]:.8e} {v2[2]:.8e}\n"
                    f"    endloop\n"
                    f"  endfacet\n"
                )
            fh.write(f"endsolid {label}\n")
    return counts


def _blade_geometry_to_propforge_spec(
    geom: BladeGeometry,
    cond: Optional[OperatingCondition] = None,
    nozzle_spec: Optional[Any] = None,
) -> Any:
    """Convert `BladeGeometry` (+ optional `OperatingCondition` & `NozzleSpec`) into a `PropellerSpec`."""
    from propforge.schema.maritime_studio import from_hullres_dict

    g_dict = geom.as_dict()
    if nozzle_spec is not None and getattr(nozzle_spec, "enabled", False):
        g_dict.setdefault("metadata", {})["nozzle"] = (
            nozzle_spec.as_dict() if hasattr(nozzle_spec, "as_dict") else dict(nozzle_spec)
        )
    pf_spec = from_hullres_dict(g_dict)
    pf_spec.kind = "cpp" if str(getattr(geom, "kind", "fpp")).strip().lower() == "cpp" else "fpp"
    pf_spec.disk_center_cfd_m = tuple(float(x) for x in geom.disk_center_cfd_m)
    if cond is not None:
        pf_spec.operating_point.V_s_ms = max(float(cond.ship_speed_ms), 0.1)
        pf_spec.operating_point.wake_fraction_w = float(np.clip(getattr(cond, "wake_fraction", 0.0) or 0.0, -0.2, 0.85))
        pf_spec.operating_point.shaft_rpm = max(float(cond.shaft_rpm or 120.0), 5.0)
        pf_spec.operating_point.thrust_req_N = max(float(getattr(cond, "thrust_req_N", 1000.0) or 1000.0), 1.0)
        pf_spec.operating_point.rho_kgm3 = float(cond.rho)
        pf_spec.operating_point.nu_m2s = max(float(cond.nu), 1.0e-9)
        pf_spec.operating_point.immersion_depth_m = max(float(getattr(cond, "shaft_immersion_m", 4.0) or 4.0), 0.2)
    return pf_spec


def _build_periodic_config_for_geometry(
    geom: BladeGeometry,
    cond: Optional[OperatingCondition],
    c: OpenWaterCFDConfig,
    esd_spec: Optional[Any] = None,
) -> Any:
    """Build `PeriodicCFDConfig` forwarding CPP spindle slew (`delta_phi_deg`, `x_spindle_m`, `tilt_deg`) and PBCF settings."""
    from propforge.cfd.periodic_domain import PeriodicCFDConfig
    from .spec import ESDSpec

    esd_eff = esd_spec if esd_spec is not None else getattr(c, "esd_spec", None)
    meta = getattr(geom, "metadata", None) or {}
    if esd_eff is None and isinstance(meta, dict) and isinstance(meta.get("esd"), dict):
        esd_eff = ESDSpec.from_dict(meta["esd"])

    boss_shape = str(getattr(geom, "boss_cap_shape", "") or (meta.get("boss_cap_shape", "") if isinstance(meta, dict) else "")).strip().lower()
    pbcf_on = bool((esd_eff is not None and getattr(esd_eff, "pbcf_enabled", False)) or boss_shape == "pbcf_finned")
    pbcf_rad = float(getattr(esd_eff, "pbcf_fin_radius_over_R", 0.31) or 0.31) if esd_eff is not None else 0.31

    sp = getattr(geom, "spindle", None)
    dphi = float(getattr(sp, "pitch_offset_deg", 0.0) or 0.0) if sp is not None else 0.0
    if abs(dphi) <= 1.0e-9 and cond is not None:
        dphi = float(getattr(cond, "pitch_offset_deg", 0.0) or 0.0)
    xs = float(getattr(sp, "x_spindle_m", 0.0) or 0.0) if sp is not None else 0.0
    tilt = float(getattr(sp, "tilt_deg", 0.0) or 0.0) if sp is not None else 0.0
    palm_raw = float(getattr(sp, "palm_diameter_over_D", 0.0) or 0.0) if sp is not None else 0.0

    return PeriodicCFDConfig(
        upstream_over_D=float(c.upstream_over_D),
        downstream_over_D=float(c.downstream_over_D),
        outer_radius_over_D=float(c.outer_radius_over_D),
        target_yplus=c.target_yplus,
        prism_layers=int(c.prism_layers),
        prism_growth=float(c.prism_growth),
        pbcf_enabled=pbcf_on,
        pbcf_fin_radius_over_R=pbcf_rad,
        cpp_delta_phi_deg=dphi,
        cpp_x_spindle_m=xs,
        cpp_tilt_deg=tilt,
        cpp_palm_diameter_over_D=palm_raw if palm_raw > 0.0 else None,
    )


def export_fluent_periodic_deck_for_geometry(
    geom: BladeGeometry,
    cond: Optional[OperatingCondition],
    out_dir: str | Path,
    cfg: Optional[OpenWaterCFDConfig] = None,
    *,
    nozzle_spec: Optional[Any] = None,
    esd_spec: Optional[Any] = None,
) -> Dict[str, Any]:
    """Export a zero-OpenCASCADE turnkey Ansys Fluent / PyFluent 2026 R1 `1/Z` rotational-periodic MRF deck."""
    from propforge.cfd.periodic_domain import export_fluent_periodic_mrf_deck

    c = cfg or OpenWaterCFDConfig(mode="periodic")
    pf_spec = _blade_geometry_to_propforge_spec(geom, cond=cond, nozzle_spec=nozzle_spec)
    p_cfg = _build_periodic_config_for_geometry(geom, cond, c, esd_spec=esd_spec)
    return export_fluent_periodic_mrf_deck(pf_spec, out_dir, p_cfg)


def _build_openwater_domain_zero_ocp(
    geom: BladeGeometry,
    out_p: Path,
    c: OpenWaterCFDConfig,
    nz_eff: Optional[Any],
    has_nozzle: bool,
    mode_eff: str,
    cond: Optional[OperatingCondition] = None,
) -> Dict[str, Any]:
    """Build open-water CFD domain (`periodic` helical `1/Z` or `full_mrf` / `single_mrf`) without OpenCASCADE."""
    import shutil

    from propforge.cad_exchange.step_ap242 import export_blade_geometry_step_ap242
    from propforge.cfd.periodic_domain import PeriodicCFDConfig, export_fluent_periodic_mrf_deck
    from propforge.gates_and_physics.mesh_io import export_named_multisolid_stl
    from propforge.topology.track_fast_cfd import build_fast_cfd_TrackA_assembly

    D = float(geom.D_m)
    cx, cy, cz = (float(x) for x in geom.disk_center_cfd_m)
    x_in = cx - c.upstream_over_D * D
    x_out = cx + c.downstream_over_D * D
    R_dom = c.outer_radius_over_D * D
    R_mrf = c.mrf_radius_over_D * D
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_stl = out_p.with_suffix(".stl")

    pf_spec = _blade_geometry_to_propforge_spec(geom, cond=cond, nozzle_spec=nz_eff)

    if mode_eff == "periodic":
        deck_dir = out_p.parent / "fluent_periodic_1_over_Z"
        p_cfg = _build_periodic_config_for_geometry(geom, cond, c)
        manifest = export_fluent_periodic_mrf_deck(pf_spec, deck_dir, p_cfg, export_step=True)
        src_step = Path(manifest["step_path"])
        src_stl = Path(manifest["stl_path"])
        if src_step.resolve() != out_p.resolve():
            shutil.copy2(src_step, out_p)
        if src_stl.resolve() != out_stl.resolve():
            shutil.copy2(src_stl, out_stl)
        stl_counts = {k: int(v) for k, v in (manifest.get("patch_triangle_counts") or {}).items() if int(v) > 0}
        return {
            "domain_step": str(out_p),
            "domain_pmdb": None,
            "domain_stl": str(out_stl),
            "pyfluent_script": manifest["pyfluent_script"],
            "fluent_journal": manifest["fluent_journal"],
            "fluent_deck_dir": str(deck_dir),
            "mode": "periodic",
            "has_nozzle": bool(has_nozzle),
            "nozzle_profile": str(getattr(nz_eff, "profile", "none")) if has_nozzle else "none",
            "x_inlet_m": x_in,
            "x_outlet_m": x_out,
            "R_outer_m": R_dom,
            "R_mrf_m": R_mrf,
            "brep_valid": bool(manifest["watertight_report"]["is_watertight_2manifold"]),
            "periodic_sector_angle_deg": float(manifest["periodic_sector_angle_deg"]),
            "min_blade_periodic_angular_clearance_deg": float(manifest["min_blade_periodic_angular_clearance_deg"]),
            "periodic_rotational_correspondence_max_err_m": float(manifest["periodic_rotational_correspondence_max_err_m"]),
            "blade_crosses_periodic_boundary": bool(manifest["blade_crosses_periodic_boundary"]),
            "xcaf_named_selections": stl_counts,
            "stl_zone_facets": stl_counts,
        }

    # Zero-OCP 360-deg MRF fluid domain (`single_mrf` / `full_mrf`)
    pf_mrf = pf_spec.model_copy(deep=True)
    pf_mrf.include_mrf_domain = True
    pf_mrf.mrf_radius_over_D = min(max(float(c.mrf_radius_over_D), 0.52), 1.18)
    pf_mrf.mrf_length_over_D = min(max(float(c.mrf_length_over_D), 0.28), 1.45)
    cfd_res = build_fast_cfd_TrackA_assembly(pf_mrf, include_mrf_fluid=True, compute_scalars=False)
    export_named_multisolid_stl(cfd_res, out_stl)
    export_blade_geometry_step_ap242(geom, out_p, nozzle_spec=nz_eff)
    stl_counts = {k: int(v) for k, v in cfd_res.patch_triangle_counts.items() if int(v) > 0}
    return {
        "domain_step": str(out_p),
        "domain_pmdb": None,
        "domain_stl": str(out_stl),
        "mode": mode_eff,
        "has_nozzle": bool(has_nozzle),
        "nozzle_profile": str(getattr(nz_eff, "profile", "none")) if has_nozzle else "none",
        "x_inlet_m": x_in,
        "x_outlet_m": x_out,
        "R_outer_m": R_dom,
        "R_mrf_m": R_mrf,
        "brep_valid": bool(cfd_res.watertight_report["is_watertight_2manifold"]),
        "xcaf_named_selections": stl_counts,
        "stl_zone_facets": stl_counts,
    }


def build_openwater_domain_cad(
    rotor_step_path: str | Path,
    geom: BladeGeometry,
    out_step_path: str | Path,
    cfg: Optional[OpenWaterCFDConfig] = None,
    *,
    nozzle_spec: Optional[Any] = None,
    cond: Optional[OperatingCondition] = None,
) -> Dict[str, Any]:
    """Construct the ITTC 7.5-03-03-01 open-water outer fluid cylinder + inner rotating MRF zone (or helically
    clocked `1/Z` rotational-periodic passage) for Ansys Fluent / PyFluent 2026 R1 in true SI metres.
    """
    from .spec import NozzleSpec

    c = cfg or OpenWaterCFDConfig()
    out_p = Path(out_step_path)
    nz_eff = nozzle_spec if nozzle_spec is not None else getattr(c, "nozzle_spec", None)
    if nz_eff is None and isinstance(getattr(geom, "metadata", None), dict):
        if geom.metadata.get("is_kaplan_ducted") and geom.metadata.get("nozzle_profile"):
            nz_eff = NozzleSpec(enabled=True, profile=str(geom.metadata["nozzle_profile"]))
    has_nozzle = bool(
        nz_eff is not None
        and getattr(nz_eff, "enabled", False)
        and str(getattr(nz_eff, "profile", "none") or "none").strip().lower() != "none"
    )
    mode_eff = "full_mrf" if (has_nozzle and c.mode == "single_mrf") else c.mode

    # Use PropForge's helically clocked 1/Z periodic domain directly for `periodic` mode (preventing high-skew blade
    # periodic-plane intersections!), and as the zero-OpenCASCADE primary backend whenever `cadquery`/`OCP` is absent.
    if mode_eff == "periodic":
        return _build_openwater_domain_zero_ocp(geom, out_p, c, nz_eff, has_nozzle, mode_eff, cond=cond)

    try:
        import cadquery as cq
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.Interface import Interface_Static
    except ImportError:
        return _build_openwater_domain_zero_ocp(geom, out_p, c, nz_eff, has_nozzle, mode_eff, cond=cond)

    prev_xc = str(Interface_Static.CVal_s("xstep.cascade.unit") or "MM")
    prev_ws = str(Interface_Static.CVal_s("write.step.unit") or "MM")
    Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
    Interface_Static.SetCVal_s("write.step.unit", "M")

    D = float(geom.D_m)
    cx, cy, cz = (float(x) for x in geom.disk_center_cfd_m)
    x_in = cx - c.upstream_over_D * D
    x_out = cx + c.downstream_over_D * D
    L_dom = x_out - x_in
    R_dom = c.outer_radius_over_D * D
    R_mrf = c.mrf_radius_over_D * D
    L_mrf = c.mrf_length_over_D * D
    x_mrf_lo = cx - 0.5 * L_mrf
    x_mrf_hi = cx + 0.5 * L_mrf
    tol = max(2.0e-3 * D, 1.0e-3)

    from . import cad as _cad_mod

    try:
        ocp_rotor, _ = _cad_mod.read_and_validate_step(rotor_step_path)
        rotor_shape = cq.Workplane(obj=cq.Shape.cast(ocp_rotor))
    except Exception:
        rotor_shape = cq.importers.importStep(str(rotor_step_path))
    try:
        rbb = rotor_shape.val().BoundingBox()
        # Guard if a legacy STEP file written in mm was imported into an M-unit cascade session or vice versa
        span_yz = max(float(rbb.ymax - rbb.ymin), float(rbb.zmax - rbb.zmin))
        if span_yz > 100.0 * D:
            rotor_shape = cq.Workplane(obj=rotor_shape.val().scale(0.001))
            rbb = rotor_shape.val().BoundingBox()
        half_ax_rotor = max(abs(float(rbb.xmin) - cx), abs(float(rbb.xmax) - cx))
        rad_rotor = max(
            math.hypot(float(rbb.ymin) - cy, float(rbb.zmin) - cz),
            math.hypot(float(rbb.ymax) - cy, float(rbb.zmax) - cz),
        )
        L_mrf = max(L_mrf, 2.35 * half_ax_rotor + 0.08 * D)
        R_mrf = max(R_mrf, 1.12 * rad_rotor)
        if has_nozzle and nz_eff is not None:
            # Place cylindrical MRF interface cleanly inside the rotor-to-throat tip gap so stationary nozzle stays outside MRF!
            tip_gap_m = max(float(getattr(nz_eff, "tip_gap_over_D", 0.008) or 0.008), 0.003) * D
            r_throat_m = 0.5 * D + tip_gap_m
            r_rot_eff = min(max(rad_rotor, 0.495 * D), r_throat_m - 0.35 * tip_gap_m)
            R_mrf = 0.5 * (r_rot_eff + r_throat_m)
            l_noz_m = max(float(getattr(nz_eff, "length_over_D", 0.50) or 0.50), 0.25) * D
            L_mrf = min(max(2.15 * half_ax_rotor + 0.02 * D, 0.16 * D), 0.34 * l_noz_m)
        x_mrf_lo = cx - 0.5 * L_mrf
        x_mrf_hi = cx + 0.5 * L_mrf
    except Exception:
        pass

    # Detect any blunt upstream tailshaft flange face at x_hub_fore so ITTC 7.5-03-03-01 open-water testing
    # carries a coaxial frictionless upstream dynamometer shaft instead of a blunt stagnation wall.
    x_fore_shaft: Optional[float] = None
    r_fore_shaft: float = 0.0
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        rbb_chk = rotor_shape.val().BoundingBox()
        x_min_rot = float(rbb_chk.xmin)
        exp_f = TopExp_Explorer(rotor_shape.val().wrapped, TopAbs_FACE)
        while exp_f.More():
            fc_s = TopoDS.Face_s(exp_f.Current())
            bx = Bnd_Box()
            BRepBndLib.Add_s(fc_s, bx)
            fx0, fy0, fz0, fx1, fy1, fz1 = bx.Get()
            if abs(fx1 - x_min_rot) <= 0.006 * D and abs(fx1 - fx0) <= 0.003 * D:
                r_cand = 0.5 * max(float(fy1 - fy0), float(fz1 - fz0))
                if 0.04 * D <= r_cand <= 0.28 * D and r_cand > r_fore_shaft:
                    r_fore_shaft = r_cand
                    x_fore_shaft = x_min_rot
            exp_f.Next()
    except Exception:
        x_fore_shaft = None
        r_fore_shaft = 0.0
    outer_cyl = (
        cq.Workplane("YZ", origin=(x_in, cy, cz))
        .circle(R_dom)
        .extrude(L_dom)
    )

    def _fuzzy_cut(base_wp: Any, tool_wp: Any, fuzzy_tol: float = 1.0e-4) -> Any:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.TopAbs import TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        from OCP.TopTools import TopTools_ListOfShape

        b_ocp = base_wp.val().wrapped if hasattr(base_wp, "val") else base_wp.wrapped
        t_ocp = tool_wp.val().wrapped if hasattr(tool_wp, "val") else tool_wp.wrapped

        b_sols = []
        eb = TopExp_Explorer(b_ocp, TopAbs_SOLID)
        while eb.More():
            b_sols.append(TopoDS.Solid_s(eb.Current()))
            eb.Next()
        cur = b_sols[0] if len(b_sols) == 1 else b_ocp

        t_sols = []
        et = TopExp_Explorer(t_ocp, TopAbs_SOLID)
        while et.More():
            t_sols.append(TopoDS.Solid_s(et.Current()))
            et.Next()
        if not t_sols:
            t_sols = [t_ocp]

        for ts in t_sols:
            cut_ok = False
            for ft in (float(fuzzy_tol), 5.0e-4, 1.5e-3):
                op = BRepAlgoAPI_Cut()
                a_lst = TopTools_ListOfShape()
                a_lst.Append(cur)
                t_lst = TopTools_ListOfShape()
                t_lst.Append(ts)
                op.SetArguments(a_lst)
                op.SetTools(t_lst)
                op.SetFuzzyValue(ft)
                op.Build()
                if op.IsDone() and not op.Shape().IsNull():
                    cur = op.Shape()
                    cut_ok = True
                    break
            if not cut_ok:
                return base_wp.cut(tool_wp)
        return cq.Workplane(obj=cq.Shape.cast(cur))

    out_p = Path(out_step_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    xcaf_ok = False
    label_counts: Dict[str, int] = {}
    solids_cls: List[Tuple[str, Any, Callable[[np.ndarray, np.ndarray], str]]] = []

    if mode_eff == "periodic":
        sector_deg = 360.0 / float(geom.Z)
        half_ang = math.radians(0.5 * sector_deg)
        R_cut = 1.25 * R_dom
        pts_pie = [
            (0.0, 0.0),
            (-R_cut * math.sin(half_ang), R_cut * math.cos(half_ang)),
            (0.0, R_cut),
            (+R_cut * math.sin(half_ang), R_cut * math.cos(half_ang)),
        ]
        pie_prism = (
            cq.Workplane("YZ", origin=(x_in, cy, cz))
            .polyline(pts_pie)
            .close()
            .extrude(L_dom)
        )
        outer_sector = outer_cyl.intersect(pie_prism)
        fluid_domain = _fuzzy_cut(outer_sector, rotor_shape)
        assy = cq.Assembly(name="openwater_periodic")
        assy.add(fluid_domain, name="fluid_periodic")

        def _cls_per(lo: np.ndarray, hi: np.ndarray) -> str:
            if abs(hi[0] - x_in) <= tol and abs(lo[0] - x_in) <= tol:
                return "inflow"
            if abs(lo[0] - x_out) <= tol and abs(hi[0] - x_out) <= tol:
                return "outflow"
            r_ext = max(math.hypot(lo[1] - cy, lo[2] - cz), math.hypot(hi[1] - cy, hi[2] - cz))
            if (hi[0] - lo[0]) > 0.85 * L_dom and r_ext > 0.85 * R_dom:
                if abs((hi[2] - cz) - R_dom) <= 0.08 * R_dom and abs(lo[1] + hi[1] - 2.0 * cy) <= 0.1 * R_dom:
                    return "outer_slip"
                return "periodic_side"
            return "rotor_wall"

        solids_cls = [("fluid_periodic", fluid_domain, _cls_per)]
        xcaf_ok, label_counts = _write_xcaf_named_domain_step(solids_cls, out_p)
    elif mode_eff == "single_mrf":
        # Exact coaxial MRF cylinder for uniform open-water RANS: single fluid region, zero MRF interface artifacts!
        fluid_domain = _fuzzy_cut(outer_cyl, rotor_shape)
        assy = cq.Assembly(name="openwater_single_mrf")
        assy.add(fluid_domain, name="fluid_rotating")

        def _cls_single(lo: np.ndarray, hi: np.ndarray) -> str:
            if abs(hi[0] - x_in) <= tol and abs(lo[0] - x_in) <= tol:
                return "inflow"
            if abs(lo[0] - x_out) <= tol and abs(hi[0] - x_out) <= tol:
                return "outflow"
            r_box = max(abs(lo[1] - cy), abs(hi[1] - cy), abs(lo[2] - cz), abs(hi[2] - cz))
            if r_box > 0.80 * R_dom:
                return "outer_slip"
            return "rotor_wall"

        solids_cls = [("fluid_rotating", fluid_domain, _cls_single)]
        xcaf_ok, label_counts = _write_xcaf_named_domain_step(solids_cls, out_p)
    else:
        mrf_cyl = (
            cq.Workplane("YZ", origin=(x_mrf_lo, cy, cz))
            .circle(R_mrf)
            .extrude(L_mrf)
        )
        stationary_fluid = _fuzzy_cut(outer_cyl, mrf_cyl)
        rotating_fluid = _fuzzy_cut(mrf_cyl, rotor_shape)
        if has_nozzle and nz_eff is not None:
            from . import nozzle_esd as _ne_mod

            noz_ocp = _ne_mod._build_nozzle_solid_ocp(geom, nz_eff)
            noz_wp = cq.Workplane(obj=cq.Shape.cast(noz_ocp))
            stationary_fluid = _fuzzy_cut(stationary_fluid, noz_wp)
        r_shaft_use = 0.996 * r_fore_shaft if (x_fore_shaft is not None and r_fore_shaft > 0.0) else 0.0
        if x_fore_shaft is not None and r_shaft_use > 0.0 and x_fore_shaft > x_in + 0.05 * D:
            shaft_cyl = (
                cq.Workplane("YZ", origin=(x_in, cy, cz))
                .circle(r_shaft_use)
                .extrude((x_fore_shaft - x_in) + 0.004 * D)
            )
            stationary_fluid = _fuzzy_cut(stationary_fluid, shaft_cyl)
            rotating_fluid = _fuzzy_cut(rotating_fluid, shaft_cyl)
        assy = cq.Assembly(name="openwater_mrf")
        assy.add(stationary_fluid, name="fluid_stationary")
        assy.add(rotating_fluid, name="fluid_rotating")

        def _cls_stat(lo: np.ndarray, hi: np.ndarray) -> str:
            if abs(hi[0] - x_in) <= tol and abs(lo[0] - x_in) <= tol:
                return "inflow"
            if abs(lo[0] - x_out) <= tol and abs(hi[0] - x_out) <= tol:
                return "outflow"
            r_box = max(abs(lo[1] - cy), abs(hi[1] - cy), abs(lo[2] - cz), abs(hi[2] - cz))
            if r_box > 0.80 * R_dom:
                return "outer_slip"
            if x_fore_shaft is not None and r_shaft_use > 0.0 and hi[0] <= x_fore_shaft + tol and r_box <= 1.05 * r_fore_shaft:
                return "dummy_shaft"
            if has_nozzle and r_box > R_mrf + 0.25 * tol:
                return "nozzle_wall"
            return "mrf_interface"

        def _cls_rot(lo: np.ndarray, hi: np.ndarray) -> str:
            if abs(hi[0] - x_mrf_lo) <= tol and abs(lo[0] - x_mrf_lo) <= tol:
                return "mrf_interface"
            if abs(lo[0] - x_mrf_hi) <= tol and abs(hi[0] - x_mrf_hi) <= tol:
                return "mrf_interface"
            r_box = max(abs(lo[1] - cy), abs(hi[1] - cy), abs(lo[2] - cz), abs(hi[2] - cz))
            if r_box > 0.94 * R_mrf:
                return "mrf_interface"
            if x_fore_shaft is not None and r_shaft_use > 0.0 and hi[0] <= x_fore_shaft + tol and r_box <= 1.05 * r_fore_shaft:
                return "dummy_shaft"
            return "rotor_wall"

        solids_cls = [("fluid_stationary", stationary_fluid, _cls_stat), ("fluid_rotating", rotating_fluid, _cls_rot)]
        xcaf_ok, label_counts = _write_xcaf_named_domain_step(solids_cls, out_p)

    if not xcaf_ok:
        if hasattr(assy, "export"):
            assy.export(str(out_p))
        else:
            assy.save(str(out_p))

    out_stl = out_p.with_suffix(".stl")
    stl_counts: Dict[str, int] = {}
    if mode_eff in ("single_mrf", "periodic") and solids_cls:
        try:
            stl_counts = _write_named_multisolid_stl(solids_cls, out_stl, linear_deflection=max(0.0025 * D, 5.0e-4))
        except Exception:
            stl_counts = {}

    pmdb_path_str = None
    pmdb_ns_counts = {}
    if solids_cls and out_p.is_file() and not bool(c.skip_spaceclaim):
        try:
            from .. import geometry_pygeometry as _geo

            modeler, G_api = _geo.launch({"geometry": {"launcher": "auto", "hidden": True}})
            STT = G_api["SharedTopologyType"]
            try:
                design = _geo.open_cad(modeler, out_p)
                bodies = list(design.get_all_bodies())
                mrf_comp = None
                if len(bodies) >= 2 and hasattr(design, "add_component"):
                    try:
                        mrf_comp = design.add_component("mrf_fluid")
                        try:
                            mrf_comp.move_bodies_to_component(bodies)
                            bodies = list(mrf_comp.get_all_bodies())
                        except Exception:
                            copied_b = [b.copy(mrf_comp, f"mrf_body_{i}") for i, b in enumerate(bodies)]
                            for ob in list(bodies):
                                try:
                                    design.delete_body(ob)
                                except Exception:
                                    pass
                            bodies = copied_b
                    except Exception:
                        mrf_comp = None
                ns_faces = {}
                for b_idx, body in enumerate(bodies):
                    blo, bhi = _geo._bbox(body)
                    if len(solids_cls) == 1:
                        b_role, _, cls_fn = solids_cls[0]
                    else:
                        is_stat = (bhi[0] - blo[0]) > 1.8 * D
                        b_role, _, cls_fn = solids_cls[0] if is_stat else solids_cls[-1]
                    try:
                        body.name = b_role
                    except Exception:
                        pass
                    for fc in body.faces:
                        flo, fhi = _geo._bbox(fc)
                        lab = cls_fn(flo, fhi)
                        ns_faces.setdefault(lab, []).append(fc)
                for lab, flist in sorted(ns_faces.items()):
                    if flist:
                        design.create_named_selection(lab, faces=flist)
                        pmdb_ns_counts[lab] = len(flist)
                share_targets = ([mrf_comp] if mrf_comp is not None else []) + [design] + list(getattr(design, "components", []) or [])
                for t_obj in share_targets:
                    try:
                        t_obj.set_shared_topology(STT.SHARETYPE_SHARE)
                    except Exception:
                        pass
                for fmt_ext, exp_fn in (("pmdb", design.export_to_pmdb), ("scdocx", design.export_to_scdocx)):
                    try:
                        w_path = Path(exp_fn(out_p.parent))
                        tgt = out_p.with_suffix(f".{fmt_ext}")
                        if w_path.resolve() != tgt.resolve():
                            if tgt.exists():
                                tgt.unlink()
                            w_path.replace(tgt)
                        if pmdb_path_str is None:
                            pmdb_path_str = str(tgt)
                    except Exception:
                        pass
            finally:
                _geo._close(modeler)
        except Exception:
            pmdb_path_str = None

    compound = assy.toCompound()
    valid = bool(BRepCheck_Analyzer(compound.wrapped).IsValid())
    Interface_Static.SetCVal_s("xstep.cascade.unit", prev_xc)
    Interface_Static.SetCVal_s("write.step.unit", prev_ws)
    return {
        "domain_step": str(out_p),
        "domain_pmdb": pmdb_path_str,
        "domain_stl": str(out_stl) if stl_counts else None,
        "mode": mode_eff,
        "has_nozzle": bool(has_nozzle),
        "nozzle_profile": str(getattr(nz_eff, "profile", "none")) if has_nozzle else "none",
        "x_inlet_m": x_in,
        "x_outlet_m": x_out,
        "R_outer_m": R_dom,
        "R_mrf_m": R_mrf,
        "brep_valid": valid,
        "xcaf_named_selections": label_counts,
        "stl_zone_facets": stl_counts,
    }


def _set_constant_property(prop, expected: float, label: str) -> None:
    """Select a constant material law and verify Fluent accepted the SI value."""
    expected = float(expected)
    if not math.isfinite(expected) or expected <= 0:
        raise ValueError(f"{label} must be finite and positive.")

    def read(setting):
        return setting.get_state() if hasattr(setting, "get_state") else setting

    # Current Fluent returns 'value' even when a legacy 'constant' alias
    # was accepted. Never select another law by substring.
    options = {str(v).casefold(): v for v in sol._allowed(prop.option)}
    aliases = ("value", "constant")
    choices = [options[k] for k in aliases if k in options] if options else aliases
    if not choices:
        raise RuntimeError(f"{label} has no constant option. Fluent offers {list(options)}.")
    for choice in choices:
        try:
            prop.option = choice
            break
        except (ValueError, RuntimeError):
            if choice == choices[-1]:
                raise
    mode = read(prop.option)
    if str(mode).casefold() not in aliases:
        raise RuntimeError(f"Fluent rejected constant {label}. Read back {mode!r}.")
    prop.value = expected
    actual = read(prop.value)
    if (isinstance(actual, bool) or not isinstance(actual, (float, int))
            or not math.isclose(actual, expected, rel_tol=1e-7)):
        raise RuntimeError(f"Fluent rejected {label} = {expected}. Read back {actual!r}.")


def configure_schnerr_sauer_cavitation(
    solver,
    cond: OperatingCondition,
    cfg: Optional[OpenWaterCFDConfig] = None,
    log: Optional[StageLog] = None,
) -> Dict[str, Any]:
    """Configure Ansys Fluent 2026 R1 2-Phase Homogeneous Mixture + Schnerr-Sauer Mass-Transfer Cavitation
    at exact hydrostatic shaft immersion operating pressure ``p_op = p_atm + rho * g * h_shaft``.
    """
    c = cfg or OpenWaterCFDConfig(enable_cavitation=True)
    lg = log or StageLog("cfd_cavitation")
    S = solver.settings
    p_op = float(cond.p_atm) + float(cond.rho) * 9.80665 * float(cond.shaft_immersion_m)
    p_vap = float(cond.p_vapour)

    _set_operating_pressure(S, p_op, lg)

    # Ensure water-vapor material exists with physical properties
    mats = S.setup.materials
    if "water-vapor" not in list(mats.fluid.get_object_names()):
        mats.fluid.create(name="water-vapor")
    vapor = mats.fluid["water-vapor"]
    _set_constant_property(vapor.density, 0.02558, "water-vapor density")
    _set_constant_property(vapor.viscosity, 1.26e-5, "water-vapor viscosity")

    # Enable homogeneous mixture multiphase and Schnerr-Sauer mass transfer.
    mp = S.setup.models.multiphase
    mp.model = "mixture"
    phases = mp.phases
    pnames = list(phases.get_object_names())
    if len(pnames) != 2:
        raise RuntimeError("Mixture cavitation requires exactly two solver phases.")
    prim, sec = pnames
    phases[prim].material = "water-liquid"
    phases[sec].material = "water-vapor"

    # Configure the phase interaction directly. A TUI call may return
    # successfully even when Fluent merely prints a command error.
    transfers = mp.phase_interaction.mass_transfer_list
    transfers.resize(size=1)
    transfer = transfers[0]
    transfer.mt_from_phase = prim
    transfer.mt_to_phase = sec
    transfer.mt_method = sol._pick(transfer.mt_method, ["cavitation", "Cavitation"])
    cav = transfer.mt_cav_group
    cav.mt_cav_mod_opt = "Schnerr-Sauer"
    cav.mt_cav_prop.mt_cav_p_vap_constant = p_vap
    cav.mt_cav_model_constants.mt_cav_schnerr_bub_num_den = float(c.bubble_number_density)
    S.setup.general.solver.time.set_state("steady")
    if ("cavitation" not in str(transfer.mt_method.get_state()).lower()
            or "schnerr" not in str(cav.mt_cav_mod_opt.get_state()).lower()):
        raise RuntimeError("Fluent did not confirm Schnerr-Sauer cavitation.")

    return {
        "cavitation_model": "mixture_schnerr_sauer",
        "operating_pressure_Pa": p_op,
        "vapour_pressure_Pa": p_vap,
        "bubble_number_density_m3": float(c.bubble_number_density),
    }


def _set_operating_pressure(S, p_op: float, lg: StageLog) -> None:
    def _do():
        op_obj = S.setup.general.operating_conditions.operating_pressure
        if hasattr(op_obj, "set_state"):
            op_obj.set_state(float(p_op))
        elif hasattr(op_obj, "value"):
            op_obj.value = float(p_op)
        else:
            S.setup.general.operating_conditions.operating_pressure = float(p_op)

    _try(lg, f"operating pressure {p_op:.1f} Pa", _do, critical=True)


def _rotor_surface_label(name: str) -> bool:
    """Fluent can append the adjacent fluid body's label to a rotor wall."""
    return name.lower().startswith(("blade_wall","rotor_wall","hub_wall","nozzle_wall","duct_wall","root_fillet"))


def _separate_and_retype_openwater_zones(
    solver,
    geom: BladeGeometry,
    c: OpenWaterCFDConfig,
    lg: StageLog,
) -> List[str]:
    """Ensure ``inflow`` (velocity-inlet), ``outflow`` (pressure-outlet), ``outer_slip`` (symmetry), and
    ``rotor_wall`` (wall) are topologically separated and typed in Solver mode — splitting the outer cylinder
    at its 90-deg endcap edges via ``S.mesh.modify_zones.sep_face_zone_angle`` when imported from single-body STEP.
    """
    S = solver.settings
    bc = S.setup.boundary_conditions
    D = float(geom.D_m)
    cx, cy, cz = (float(x) for x in geom.disk_center_cfd_m)
    x_in = cx - c.upstream_over_D * D
    x_out = cx + c.downstream_over_D * D
    L_dom = x_out - x_in
    R_dom = c.outer_radius_over_D * D

    has_nonconformal_mrf = False
    try:
        wall_names_now = list(bc.wall.get_object_names())
        p_minus = next((zw for zw in wall_names_now if "periodic_theta_minus" in zw.lower()), None)
        p_plus = next((zw for zw in wall_names_now if "periodic_theta_plus" in zw.lower()), None)
        for zw in wall_names_now:
            zl = zw.lower()
            if _rotor_surface_label(zl):
                continue
            if "inflow" in zl or zl == "inlet" or zl.startswith("inlet_"):
                _try(lg, f"retype {zw} -> velocity-inlet", bc.set_zone_type, zone_list=[zw], new_type="velocity-inlet")
            elif "outflow" in zl or zl == "outlet" or zl.startswith("outlet_"):
                _try(lg, f"retype {zw} -> pressure-outlet", bc.set_zone_type, zone_list=[zw], new_type="pressure-outlet")
            elif "outer_slip" in zl or "outer_farfield" in zl:
                _try(lg, f"retype {zw} -> symmetry", bc.set_zone_type, zone_list=[zw], new_type="symmetry")
            elif "mrf_interface" in zl:
                _try(lg, f"retype {zw} -> interface", bc.set_zone_type, zone_list=[zw], new_type="interface")
                has_nonconformal_mrf = True
        if p_minus and p_plus and hasattr(solver, "execute_tui"):
            ang_deg = 360.0 / max(float(geom.Z), 1.0)
            _try(
                lg,
                f"pair rotational periodic boundaries {p_minus} <-> {p_plus} ({ang_deg:.4f} deg)",
                lambda: solver.execute_tui(
                    f"/mesh/modify-zones/rotational-periodic-angle {ang_deg:.8f} {cx:.6f} {cy:.6f} {cz:.6f} 1 0 0\n"
                    f"/mesh/modify-zones/make-periodic {p_minus} {p_plus} yes yes\n"
                ),
            )
        if has_nonconformal_mrf:
            _try(lg, "auto-create MRF mesh interfaces", S.setup.mesh_interfaces.auto_create)
    except Exception:
        pass

    # Geometric vertex-bbox inspection & 45-deg TUI sharp-edge zone split when CAD importer merged outer cylinder faces
    rotor_walls_geom: List[str] = []
    try:
        from ansys.fluent.core import SurfaceDataType, SurfaceFieldDataRequest

        def _cand_bboxes() -> Dict[str, Tuple[np.ndarray, np.ndarray, float, str]]:
            wall_n = [(w, "wall") for w in list(bc.wall.get_object_names())]
            sym_n = [(s, "symmetry") for s in list(bc.symmetry.get_object_names())]
            cands = wall_n + sym_n
            if not cands:
                return {}
            req = SurfaceFieldDataRequest(surfaces=[c[0] for c in cands], data_types=[SurfaceDataType.Vertices])
            fdata = solver.fields.field_data.get_field_data(req)
            out_b: Dict[str, Tuple[np.ndarray, np.ndarray, float, str]] = {}
            for wn, btype in cands:
                if wn in fdata:
                    pts = np.asarray(fdata[wn].vertices, dtype=float).reshape(-1, 3)
                    if len(pts) > 0:
                        rmax = float(np.max(np.hypot(pts[:, 1] - cy, pts[:, 2] - cz)))
                        out_b[wn] = (np.min(pts, axis=0), np.max(pts, axis=0), rmax, btype)
            return out_b

        if not list(bc.velocity_inlet.get_object_names()):
            wboxes = _cand_bboxes()
            for wn, (lo, hi, rmax, _bt) in wboxes.items():
                if (hi[0] - lo[0]) > 0.50 * L_dom and rmax > 0.75 * R_dom:
                    if hasattr(solver, "execute_tui"):
                        _try(
                            lg,
                            f"TUI sep-face-zone-angle 45 deg on outer boundary {wn}",
                            lambda _wn=wn: solver.execute_tui(f"/mesh/modify-zones/sep-face-zone-angle {_wn} 45 yes\n"),
                        )
                    else:
                        _try(
                            lg,
                            f"sep_face_zone_angle 45 deg on outer boundary {wn}",
                            lambda _wn=wn: S.mesh.modify_zones.sep_face_zone_angle(
                                face_zone_name=_wn, angle=45.0, move_faces=False,
                            ),
                        )

        wboxes = _cand_bboxes()
        for wn, (lo, hi, rmax, cur_bt) in wboxes.items():
            if "mrf_interface" in wn.lower() or "interface" in wn.lower():
                continue
            if "dummy_shaft" in wn.lower():
                if cur_bt != "symmetry":
                    _try(lg, f"geometric retype {wn} -> symmetry", bc.set_zone_type, zone_list=[wn], new_type="symmetry")
                continue
            x_span = float(hi[0] - lo[0])
            x_mid = 0.5 * float(lo[0] + hi[0])
            if x_span < 0.08 * D and abs(x_mid - x_in) < 0.18 * D and rmax > 0.70 * R_dom:
                _try(lg, f"geometric retype {wn} -> velocity-inlet", bc.set_zone_type, zone_list=[wn], new_type="velocity-inlet")
            elif x_span < 0.08 * D and abs(x_mid - x_out) < 0.18 * D and rmax > 0.70 * R_dom:
                _try(lg, f"geometric retype {wn} -> pressure-outlet", bc.set_zone_type, zone_list=[wn], new_type="pressure-outlet")
            elif rmax > 0.75 * R_dom and cur_bt != "symmetry":
                _try(lg, f"geometric retype {wn} -> symmetry", bc.set_zone_type, zone_list=[wn], new_type="symmetry")
            elif rmax < 0.75 * D:
                if cur_bt != "wall":
                    _try(lg, f"geometric retype {wn} -> wall", bc.set_zone_type, zone_list=[wn], new_type="wall")
                if "nozzle" not in wn.lower() and rmax <= 0.515 * D:
                    rotor_walls_geom.append(wn)
    except Exception:
        pass

    return rotor_walls_geom


class _DomainScaleError(RuntimeError):
    """A unit mismatch must stop before local sizing, even if another import mode is available."""


def _verify_x_bounds(x_min, x_max, domain, source):
    """All open-water domains have known inlet and outlet planes in absolute SI coordinates."""
    expected = np.array([domain["x_inlet_m"], domain["x_outlet_m"]], dtype=float)
    actual = np.array([x_min, x_max], dtype=float)
    span = expected[1] - expected[0]
    if not np.isfinite(expected).all() or not span > 0:
        raise _DomainScaleError("Invalid reference inlet and outlet coordinates.")
    if not np.allclose(actual, expected, rtol=0.0, atol=0.005 * span):
        ratio = (x_max - x_min) / span
        raise _DomainScaleError(
            f"Fluent {source} x bounds {actual.tolist()} differ from expected {expected.tolist()} m "
            f"(length ratio {ratio:.6g}). Check both MeshUnit and LengthUnit before meshing."
        )
    return {"verified": True, "source": source, "x_bounds_m": actual.tolist(), "expected_x_bounds_m": expected.tolist()}


def _mesh_x_bounds(path, domain):
    import h5py
    with h5py.File(path, "r") as h:
        lo, hi = math.inf, -math.inf
        for points in h["meshes/1/nodes/coords"].values():
            for i in range(0, len(points), 65536):
                x = points[i:i + 65536, 0]
                if not np.isfinite(x).all():
                    raise _DomainScaleError(f"Nonfinite x coordinates in {path.name}.")
                lo, hi = min(lo, float(x.min())), max(hi, float(x.max()))
    return _verify_x_bounds(lo, hi, domain, path.name)


def _verify_import_scale(meshing, directory, domain):
    """Run immediately after Import Geometry, before Fluent creates a sizing field."""
    if "x_inlet_m" not in domain or "x_outlet_m" not in domain:
        return {"verified": False, "reason": "No reference end planes available"}
    try:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix="ow-scale-", dir=directory) as tmp:
            probe = Path(tmp) / "imported.msh.h5"
            meshing.tui.file.write_mesh(probe.as_posix())
            return _mesh_x_bounds(probe, domain)
    except _DomainScaleError:
        raise
    except Exception as exc:
        raise _DomainScaleError(f"Cannot verify Fluent import dimensions before meshing: {exc}") from exc


def _mesh_connectivity(path: Path) -> Dict[str, Any]:
    """Inspect Fluent HDF5 without opening a solver or loading the volume mesh.

    Cases store adjacent zone IDs. Raw meshes store per-face cell IDs, which
    must be mapped through the inclusive cell-zone ranges. Only conformal
    interiors with actual cells on both sides establish through-flow.
    """
    try:
        import h5py
        with h5py.File(path, "r") as h:
            mesh = h["meshes/1"]
            cells = mesh["cells/zoneTopology"]
            faces = mesh["faces/zoneTopology"]
            names = dict(zip(map(int, cells["id"][:]), cells["name"][0].decode().split(";")))
            counts = {names[int(i)]: int(hi) - int(lo) + 1 for i, lo, hi in
                      zip(cells["id"][:], cells["minId"][:], cells["maxId"][:])}
            fn = faces["name"][0].decode().split(";")
            if "c0" in faces and "c1" in faces:
                pairs = list(zip(map(int, faces["c0"][:]), map(int, faces["c1"][:])))
            else:
                bounds = [(int(i), int(lo), int(hi)) for i, lo, hi in
                          zip(cells["id"][:], cells["minId"][:], cells["maxId"][:])]

                def neighbors(side):
                    blocks = sorted((int(d.attrs["minId"].item()), int(d.attrs["maxId"].item()), d)
                                    for d in mesh["faces/" + side].values())
                    zones = []
                    for start, end in zip(faces["minId"][:], faces["maxId"][:]):
                        start, end = int(start), int(end)
                        low, high, count = math.inf, 0, 0
                        for first, last, data in blocks:
                            a, b = max(first, start), min(last, end)
                            for k in range(a, b + 1, 65536):
                                ids = data[k - first:min(k + 65536, b + 1) - first]
                                low = min(low, int(ids.min()))
                                high = max(high, int(ids.max()))
                                count += ids.size
                        if count != end - start + 1:
                            raise ValueError("incomplete face-to-cell mapping")
                        if low == high == 0:
                            zones.append(0)
                        else:
                            matched = [i for i, a, b in bounds if a <= low <= high <= b]
                            if len(matched) != 1:
                                raise ValueError("ambiguous face-to-cell mapping")
                            zones.append(matched[0])
                    return zones

                pairs = list(zip(neighbors("c0"), neighbors("c1")))
            kinds = list(map(int, faces["zoneType"][:]))
            if len(fn) != len(pairs) or len(pairs) != len(kinds):
                raise ValueError("incomplete face-zone topology")
    except (ImportError, OSError, KeyError, ValueError, TypeError, IndexError) as exc:
        return {"available": False, "reason": str(exc)}

    links = {z: set() for z in names}
    boundaries = {}
    inlets, outlets = set(), set()
    for face, (left, right), kind in zip(fn, pairs, kinds):
        if left in names and right in names and kind in (2, 15):
            links[left].add(right)
            links[right].add(left)
        elif (left or right) in names and not (left and right):
            z = left or right
            boundaries[face] = names[z]
            if kind in (4, 10) or face.lower().startswith(("inflow", "inlet")):
                inlets.add(z)
            if kind == 5 or face.lower().startswith(("outflow", "outlet")):
                outlets.add(z)
    reached = set(inlets)
    pending = list(inlets)
    while pending:
        for z in links[pending.pop()] - reached:
            reached.add(z)
            pending.append(z)
    resolved = bool(inlets and outlets and outlets <= reached)
    disconnected = sorted(names[z] for z in names if z not in reached) if resolved else []
    return {
        "available": True, "cells": counts, "boundaries": boundaries,
        "through_flow": resolved, "disconnected_zones": disconnected,
        "excluded_boundaries": sorted(f for f, z in boundaries.items() if z in disconnected),
    }


def _rotor_selection(fluid_zones, wall_zones, geometric_walls, mode, mesh_info):
    """Never infer a rotor from the smallest volume or include arbitrary walls."""
    excluded = set(mesh_info.get("excluded_boundaries", []))
    dry = set(mesh_info.get("disconnected_zones", []))
    adjacent = mesh_info.get("boundaries", {})
    active = [z for z in fluid_zones if z not in dry]
    named = [z for z in active if "rot" in z.lower() or "period" in z.lower()]
    valid = [w for w in wall_zones if w not in excluded and not any(t in w.lower() for t in
             ("interface", "dummy_shaft", "periodic", "outer", "slip", "inflow", "outflow", "stator"))]
    nozzle = [w for w in valid if any(t in w.lower() for t in ("nozzle", "shroud", "duct"))]
    rotor = [w for w in valid if w not in nozzle and (w in geometric_walls or any(
             t in w.lower() for t in ("blade", "hub", "prop", "rotor")))]
    if not rotor:
        raise ValueError("No wetted rotor wall could be identified. Check the named selections.")
    wetted = {adjacent[w] for w in rotor if w in adjacent}
    if not named:
        named = [z for z in active if z in wetted]
    if not named and len(active) == 1 and mode != "full_mrf":
        named = active
    if len(named) != 1 or not wetted.issubset(named):
        raise ValueError(f"Cannot identify one connected MRF zone adjacent to the rotor: {named}, {sorted(wetted)}")
    if mode == "full_mrf" and (len(active) < 2 or len(active) == len(named)):
        raise ValueError("Full MRF requires connected rotating and stationary water zones.")
    if any(adjacent.get(w) in named for w in nozzle):
        raise ValueError("A stationary nozzle wall is adjacent to the rotating MRF zone.")
    return named, rotor, nozzle


def _rps(geom, cond):
    n = float(cond.shaft_rpm or 0) / 60.0
    if not all(math.isfinite(v) and v > 0 for v in (n, float(geom.D_m), float(cond.rho), float(cond.mu))):
        raise ValueError("Open-water RANS requires a positive shaft RPM, diameter, density and viscosity.")
    return n


def _dimensional_report(group, name, kind):
    if name not in list(group.get_object_names()):
        group.create(name)
    report = group[name]
    # Explicit dimensional output. Coefficients depend on arbitrary reference values.
    setting = report.report_output_type
    if hasattr(setting, "is_active") and not setting.is_active():
        raise RuntimeError(f"Dimensional output selector inactive on {name}.")
    allowed = sol._allowed(setting)
    choice = next((v for v in allowed if str(v).casefold() == kind.casefold()), None)
    if allowed and not choice:
        raise RuntimeError(f"Dimensional {kind} output unavailable for {name}: {allowed}")
    report.report_output_type = choice or kind
    if hasattr(setting, "get_state"):
        actual = setting.get_state()
        if isinstance(actual, str) and actual.casefold() != kind.casefold():
            raise RuntimeError(f"Fluent returned {actual!r} instead of {kind!r} for {name}.")
    return report


def configure_openwater_solver(
    solver,
    geom: BladeGeometry,
    cond: OperatingCondition,
    J: float,
    cfg: Optional[OpenWaterCFDConfig] = None,
    log: Optional[StageLog] = None,
    mesh_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Configure an active PyFluent solver session for blade-resolved open-water RANS at advance ratio J."""
    c = cfg or OpenWaterCFDConfig()
    lg = log or StageLog("cfd_openwater")
    S = solver.settings
    prism = propeller_prism_sizing(geom, cond, target_yplus=c.target_yplus, n_layers=c.prism_layers, growth=c.prism_growth)

    n_rps = _rps(geom, cond)
    V_inlet = float(J) * n_rps * geom.D_m
    omega = 2.0 * math.pi * n_rps
    axis = rotation_axis_cfd(geom.hand)
    origin = [float(x) for x in geom.disk_center_cfd_m]
    p_op = float(cond.p_atm) + float(cond.rho) * 9.80665 * float(cond.shaft_immersion_m)

    S.setup.general.solver.type = "pressure-based"
    S.setup.general.solver.time.set_state("steady")
    _try(lg, "gravity off", lambda: setattr(S.setup.general.operating_conditions.gravity, "enable", False))
    _set_operating_pressure(S, p_op, lg)

    # Gamma-Re-theta is the transition-sst model. It is not a valid
    # transition_module choice in PyFluent 26.1 or 27.1.
    viscous = S.setup.models.viscous
    turbulence_model = "k-omega SST"
    if prism["use_transition_sst"] and "transition-sst" in sol._allowed(viscous.model):
        viscous.model = "transition-sst"
        turbulence_model = "Transition SST"
    else:
        viscous.model = "k-omega"
        viscous.k_omega_model = "sst"

    # Water properties
    mats = S.setup.materials
    ensure_water(mats, lg)
    w_mat = mats.fluid["water-liquid"]
    _set_constant_property(w_mat.density, cond.rho, "water-liquid density")
    _set_constant_property(w_mat.viscosity, cond.mu, "water-liquid viscosity")

    # Separate & retype inflow, outflow, outer_slip, and isolate true rotor_walls
    bc = S.setup.boundary_conditions
    rotor_walls_geom = _separate_and_retype_openwater_zones(solver, geom, c, lg)

    # Cell zones: set water-liquid + MRF rotation on inner rotating zone (or single coaxial MRF / periodic zone)
    rd = S.solution.report_definitions
    fluid_zones = list(S.setup.cell_zone_conditions.fluid.get_object_names())
    mesh_info = mesh_info or {}
    if c.mode == "periodic" and not list(bc.periodic.get_object_names()):
        raise RuntimeError("No periodic boundary pair. Refusing to multiply sector loads by blade count.")
    rot_zones, rotor_walls, nozzle_walls = _rotor_selection(
        fluid_zones, list(bc.wall.get_object_names()), rotor_walls_geom, c.mode, mesh_info,
    )
    for z in fluid_zones:
        fz = S.setup.cell_zone_conditions.fluid[z]
        fz.general.material = "water-liquid"
        frame = fz.reference_frame
        frame.frame_motion = z in rot_zones
        if z in rot_zones:
            for i in range(3):
                frame.reference_frame_axis_origin[i].value = origin[i]
                frame.reference_frame_axis_direction[i].value = axis[i]
            frame.mrf_omega.value = float(omega)

    inlet_zones = list(bc.velocity_inlet.get_object_names()) + list(bc.pressure_inlet.get_object_names())
    inlet_bc_type = "pressure-inlet" if J == 0 else "velocity-inlet"
    retarget_openwater_inlet_velocity(solver, J, n_rps, geom.D_m, inlet_zones, log=lg)
    if J > 0:
        for inl in inlet_zones:
            vi = bc.velocity_inlet[inl]
            _try(
                lg,
                f"inlet turbulence on {inl}",
                lambda _vi=vi: (
                    setattr(_vi.turbulence, "turbulence_specification", "Intensity and Viscosity Ratio"),
                    setattr(_vi.turbulence, "turbulent_intensity", 0.01),
                    setattr(_vi.turbulence, "turbulent_viscosity_ratio", 1.0),
                ),
            )
    # Critical: initialize in Absolute inertial frame so MRF cell zone starts at uniform u_x = V_inlet (zero solid-body swirl!)
    S.solution.initialization.initialization_type = "standard"
    S.solution.initialization.reference_frame = "absolute"
    outlets = list(bc.pressure_outlet.get_object_names())
    if not outlets:
        raise RuntimeError("No open-water pressure outlet was identified.")
    for outl in outlets:
        bc.pressure_outlet[outl].momentum.gauge_pressure.value = 0.0

    # A zero rotation speed relative to the adjacent MRF gives the rotor its absolute angular speed.
    ks_sand = 2.5 * float(c.surface_roughness_kp_m)
    for w in rotor_walls:
        wc = bc.wall[w]
        momentum = wc.momentum
        momentum.wall_motion = "Moving Wall"
        momentum.relative = "Relative to Adjacent Cell Zone"
        momentum.velocity_spec = "Rotational"
        # Zero relative speed has no axis dependence. Some releases hide the
        # redundant wall-axis controls when the adjacent cell frame is used.
        _set_active(lg, f"wall axis origin on {w}", momentum, "rotation_axis_origin", origin)
        _set_active(lg, f"wall axis direction on {w}", momentum, "rotation_axis_direction", axis)
        momentum.rotation_speed.value = 0.0
        if not prism["use_transition_sst"] and ks_sand > 0:
            _try(lg, f"sand-grain roughness on {w}", lambda _wc=wc: setattr(_wc.turbulence.roughness_height, "value", float(ks_sand)))

    # Coupled pressure-velocity scheme + LSQ cell gradient + HOTR + pseudo-transient relaxation
    _try(lg, "Coupled P-V scheme", lambda: setattr(S.solution.methods.p_v_coupling, "flow_scheme", "Coupled"))
    _try(
        lg,
        "least-squares-cell-based gradient scheme",
        lambda: setattr(
            S.solution.methods.spatial_discretization,
            "gradient_scheme",
            sol._pick(
                S.solution.methods.spatial_discretization.gradient_scheme,
                ["least-squares-cell-based"],
                "least-squares-cell-based",
            ),
        ),
    )
    _try(
        lg,
        "warped-face gradient correction off",
        lambda: setattr(S.solution.methods.warped_face_gradient_correction, "enable", False),
    )
    _try(
        lg,
        "high-order term relaxation on",
        lambda: setattr(S.solution.methods.high_order_term_relaxation, "enable", True),
    )
    _try(lg, "pseudo-transient solver controls", lambda: sol._set_pseudo_transient(solver, lg))
    _try(
        lg,
        "disable early residual cutoff",
        lambda: setattr(S.solution.monitor.residual.options, "criterion_type", sol._pick(S.solution.monitor.residual.options.criterion_type, ["none"], "none")),
    )
    thrust_total_zones = list(dict.fromkeys(list(rotor_walls) + list(nozzle_walls)))
    forces = {"thrust_prop": thrust_total_zones}
    if nozzle_walls:
        forces.update(thrust_rotor=rotor_walls, thrust_nozzle=nozzle_walls)
    for name, zones in forces.items():
        report = _dimensional_report(rd.drag, name, "Drag Force")
        report.zones = zones
        report.force_vector = [-1.0, 0.0, 0.0]

    moment = _dimensional_report(rd.moment, "torque_prop", "Moment")
    moment.zones = rotor_walls
    moment.mom_center = origin
    moment.mom_axis = [-a for a in axis]

    cav_info = configure_schnerr_sauer_cavitation(solver, cond, cfg=c, log=lg) if c.enable_cavitation else None
    sigma_n = (p_op - float(cond.p_vapour)) / max(0.5 * float(cond.rho) * ((n_rps * geom.D_m) ** 2), 1.0)

    return {
        "turbulence_model": turbulence_model,
        "J": float(J),
        "V_inlet_ms": V_inlet,
        "n_rps": n_rps,
        "omega_rad_s": omega,
        "sigma_n": float(sigma_n),
        "operating_pressure_Pa": p_op,
        "rotation_axis": axis,
        "rotation_origin_m": origin,
        "torque_axis": [-a for a in axis],
        "inlet_frame": "absolute",
        "wall_omega_relative_rad_s": 0.0,
        "inlet_zones": inlet_zones,
        "inlet_bc_type": inlet_bc_type,
        "rotating_zones": rot_zones,
        "rotor_walls": rotor_walls,
        "nozzle_walls": nozzle_walls,
        "thrust_total_zones": thrust_total_zones,
        "prism": prism,
        "cavitation": cav_info,
        "scale_factor_periodic": float(geom.Z) if c.mode == "periodic" else 1.0,
    }


def compute_viscous_pitch_trim_deg(
    KT_cfd: float,
    KT_target: float,
    J_design: float,
    P_D_07: float,
    *,
    dKT_dPD_approx: float = 0.44,
    max_step_deg: float = 2.5,
) -> Dict[str, float]:
    """Estimate one bounded pitch correction using a local sensitivity. Re-solving the geometry is required."""
    err_rel = (float(KT_target) - float(KT_cfd)) / max(abs(float(KT_target)), 1e-9)
    delta_PD = (float(KT_target) - float(KT_cfd)) / max(float(dKT_dPD_approx), 0.15)
    phi_old = math.atan(float(P_D_07) / (0.7 * math.pi))
    phi_new = math.atan(max(0.2, float(P_D_07) + delta_PD) / (0.7 * math.pi))
    dphi_deg = float(np.clip(math.degrees(phi_new - phi_old), -max_step_deg, +max_step_deg))
    return {
        "KT_cfd": float(KT_cfd),
        "KT_target": float(KT_target),
        "relative_error": err_rel,
        "delta_P_D_07": delta_PD,
        "delta_phi_deg": dphi_deg,
    }


def apply_viscous_pitch_trim_to_geometry(geom: BladeGeometry, delta_phi_deg: float) -> BladeGeometry:
    """Apply closed-loop viscous RANS pitch trim ``delta_phi_deg`` across all blade stations while keeping
    total mid-chord axial rake locus ``x_mid(r)`` invariant.
    """
    g_out = copy.deepcopy(geom)
    dphi_r = math.radians(float(delta_phi_deg))
    if abs(dphi_r) <= 1e-12:
        return g_out
    for st in g_out.stations:
        x_mid = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
        phi_new = float(np.clip(st.phi_rad + dphi_r, math.radians(4.0), math.radians(78.0)))
        st.phi_rad = phi_new
        st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_new)
        st.pitch_over_D = st.pitch_m / max(g_out.D_m, 1e-12)
        st.rake_gen_m = x_mid - st.r_m * st.skew_rad * math.tan(phi_new)
    g_out.metadata["viscous_pitch_trim_deg"] = float(g_out.metadata.get("viscous_pitch_trim_deg", 0.0)) + float(delta_phi_deg)
    return g_out


@dataclass
class OpenWaterSamples:
    """Observations that cannot define an interpolated forward propulsion curve."""

    J: np.ndarray
    KT: np.ndarray
    KQ: np.ndarray
    source: str


def write_openwater_cfd_table(
    J_vals: Sequence[float],
    KT_vals: Sequence[float],
    KQ_vals: Sequence[float],
    out_csv_path: str | Path,
    source_tag: str = "PyFluent 3D RANS Blade-Resolved",
) -> Tuple[str, pr.OpenWater | OpenWaterSamples]:
    """Export only solved points. Retain sparse and windmilling results as observations."""
    j, kt, kq = (np.asarray(v, dtype=float) for v in (J_vals, KT_vals, KQ_vals))
    if j.ndim != 1 or len(j) == 0 or not (j.shape == kt.shape == kq.shape):
        raise ValueError("Open-water data requires matching nonempty arrays of J, KT and KQ.")
    if not np.isfinite([j, kt, kq]).all() or len(np.unique(j)) != len(j):
        raise ValueError("Open-water data requires finite values and distinct advance ratios.")
    order = np.argsort(j)
    result_type = pr.OpenWater if len(j) >= 3 and min(kt[order[0]], kq[order[0]]) > 0 else OpenWaterSamples
    result = result_type(j[order], kt[order], kq[order], source=source_tag)
    buf = io.StringIO(newline="")
    buf.write(f"# {source_tag}\n")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["J", "KT", "KQ"])
    writer.writerows(zip(result.J, result.KT, result.KQ))
    atomic_write_text(out_csv_path, buf.getvalue())
    return str(out_csv_path), result


def resolve_openwater_j_schedule(J_design: float, cfg: Optional[OpenWaterCFDConfig] = None) -> List[float]:
    """Return the ordered advance-ratio schedule ``[J_1, ..., J_k]`` always containing ``J_design`` (including ``J = 0`` static bollard)."""
    j_raw = float(J_design)
    if not math.isfinite(j_raw) or j_raw < 0:
        raise ValueError("Open-water J must be finite and nonnegative.")
    j_des = 0.0 if j_raw <= 1.0e-4 else round(max(j_raw, 0.02), 5)
    is_bollard_j = j_des == 0.0
    c = cfg or OpenWaterCFDConfig()
    if c.j_points:
        if any(not math.isfinite(float(x)) or float(x) < 0 for x in c.j_points):
            raise ValueError("All requested advance ratios must be finite and nonnegative.")
        return sorted({j_des, *(round(float(x), 5) for x in c.j_points)})
    if bool(c.multi_j_curve):
        if is_bollard_j:
            return [0.0, 0.15, 0.30]
        j_lo = round(max(0.12, 0.72 * j_des), 5)
        j_hi = round(min(1.85, max(j_des + 0.10, 1.22 * j_des)), 5)
        return sorted({j_lo, j_des, j_hi})
    return [j_des]


def retarget_openwater_inlet_velocity(
    solver,
    J: float,
    n_rps: float,
    D_m: float,
    inlet_zones: Sequence[str],
    log: Optional[StageLog] = None,
) -> float:
    """Update inertial inlet BC (``pressure-inlet`` at ``J == 0`` static bollard, ``velocity-inlet`` ``V_A = J * n * D`` for ``J > 0``)."""
    lg = log or StageLog("cfd_openwater")
    bc = solver.settings.setup.boundary_conditions
    v_in = float(J) * float(n_rps) * float(D_m)
    if not inlet_zones or not math.isfinite(v_in) or min(n_rps, D_m) <= 0 or J < 0:
        raise ValueError("A valid open-water inlet, nonnegative J, positive shaft RPM and diameter are required.")
    for inl in inlet_zones:
        static = J == 0
        target = bc.pressure_inlet if static else bc.velocity_inlet
        btype = "pressure-inlet" if static else "velocity-inlet"
        if inl not in list(target.get_object_names()):
            _try(lg, f"retype {inl} to {btype}", bc.set_zone_type, zone_list=[inl],
                 new_type=btype, critical=True)
            if inl not in list(target.get_object_names()):
                raise RuntimeError(f"Fluent did not retype {inl} to {btype} at J={J}.")
        momentum = target[inl].momentum
        momentum.reference_frame = "Absolute"
        if static:
            momentum.gauge_total_pressure.value = 0.0
        else:
            momentum.velocity_specification_method = "Components"
            for i, component in enumerate((v_in, 0.0, 0.0)):
                momentum.velocity_components[i].value = component
    return v_in


def extract_openwater_mrf_scene(
    solver,
    geom: BladeGeometry,
    cond: OperatingCondition,
    setup_info: Dict[str, Any],
    msh_file: Optional[Path],
    out_npz_path: Path,
) -> Optional[str]:
    """Extract 3D MRF mesh cuts (outer stationary + conformal MRF cylinder + blade prisms) and viscous
    rotor surface Cp / y+ + longitudinal & slipstream velocity fields into ``openwater_mrf_scene.npz``.
    """
    try:
        from ansys.fluent.core import SurfaceDataType, SurfaceFieldDataRequest
    except Exception:
        return None

    D = float(geom.D_m)
    cx, cy, cz = (float(x) for x in geom.disk_center_cfd_m)
    n_rps = max(float(cond.shaft_rpm or 120.0) / 60.0, 1.0e-4)
    q_rot = max(0.5 * float(cond.rho) * ((n_rps * D) ** 2), 1.0e-6)
    rotor_walls = list(setup_info.get("rotor_walls") or [])

    payload: Dict[str, Any] = {
        "meta_json": np.array(
            json.dumps({
                "Z": int(geom.Z),
                "D_m": D,
                "center_cfd_m": [cx, cy, cz],
                "n_rps": n_rps,
                "J_design": float(setup_info.get("J", 0.6)),
                "V_inlet_ms": float(setup_info.get("V_inlet_ms", 1.0)),
            })
        )
    }

    # 1. Extract 3D rotor blade surface triangulation + viscous Cp & y+
    if rotor_walls:
        try:
            sreq = SurfaceFieldDataRequest(
                surfaces=rotor_walls,
                data_types=[SurfaceDataType.Vertices, SurfaceDataType.FacesConnectivity],
            )
            g_data = solver.fields.field_data.get_field_data(sreq)
            p_data = {}
            try:
                p_data = solver.fields.field_data.get_scalar_field_data(field_name="pressure", surfaces=rotor_walls, node_value=True)
            except Exception:
                p_data = {}
            yp_data = {}
            for _yp_fld in ("wall-y-plus", "y-plus", "facet-y-plus"):
                try:
                    yp_data = solver.fields.field_data.get_scalar_field_data(field_name=_yp_fld, surfaces=rotor_walls, node_value=True)
                    if yp_data:
                        break
                except Exception:
                    continue

            v_chunks, f_chunks, cp_chunks, yp_chunks = [], [], [], []
            v_off = 0
            for wn in rotor_walls:
                if wn not in g_data:
                    continue
                vw = np.asarray(g_data[wn].vertices, dtype=np.float32).reshape(-1, 3)
                if len(vw) == 0:
                    continue
                pw = np.asarray(p_data[wn].scalar_data, dtype=np.float32).ravel() if wn in p_data else np.zeros(len(vw), dtype=np.float32)
                ypw = np.asarray(yp_data[wn].scalar_data, dtype=np.float32).ravel() if wn in yp_data else np.zeros(len(vw), dtype=np.float32)
                if len(pw) != len(vw):
                    pw = np.resize(pw, len(vw))
                if len(ypw) != len(vw):
                    ypw = np.resize(ypw, len(vw))
                conn = g_data[wn].connectivity
                tris_w: List[Tuple[int, int, int]] = []
                if isinstance(conn, np.ndarray) and conn.ndim == 1:
                    k_i = 0
                    n_c = len(conn)
                    while k_i < n_c:
                        nv = int(conn[k_i])
                        if nv >= 3 and k_i + nv < n_c:
                            n0 = int(conn[k_i + 1]) + v_off
                            for m_i in range(1, nv - 1):
                                tris_w.append((n0, int(conn[k_i + 1 + m_i]) + v_off, int(conn[k_i + 2 + m_i]) + v_off))
                            k_i += 1 + nv
                        else:
                            break
                else:
                    for poly in conn:
                        if len(poly) >= 3:
                            n0 = int(poly[0]) + v_off
                            for m_i in range(1, len(poly) - 1):
                                tris_w.append((n0, int(poly[m_i]) + v_off, int(poly[m_i + 1]) + v_off))
                if tris_w:
                    v_chunks.append(vw)
                    f_chunks.append(np.asarray(tris_w, dtype=np.uint32))
                    cp_chunks.append((pw / float(q_rot)).astype(np.float32))
                    yp_chunks.append(ypw.astype(np.float32))
                    v_off += len(vw)
            if v_chunks and f_chunks:
                payload["rotor_verts"] = np.vstack(v_chunks)
                payload["rotor_tris"] = np.vstack(f_chunks)
                payload["rotor_cp_nD"] = np.concatenate(cp_chunks)
                payload["rotor_yplus"] = np.concatenate(yp_chunks)
        except Exception:
            pass

    # 2. Sample longitudinal plane y = cy and slipstream plane x = cx + 0.22 * D in Fluent
    try:
        ps = solver.settings.results.surfaces.plane_surface
        for pname, pdef in (
            ("_mrf_long_y", {"creation_method": "zx-plane", "y": float(cy)}),
            ("_mrf_slip_x", {"creation_method": "yz-plane", "x": float(cx + 0.22 * D)}),
        ):
            try:
                if pname in list(ps.get_object_names()):
                    del ps[pname]
                ps[pname] = pdef
                g_pl = solver.fields.field_data.get_field_data(
                    SurfaceFieldDataRequest(surfaces=[pname], data_types=[SurfaceDataType.Vertices])
                )
                pts_pl = np.asarray(g_pl[pname].vertices, dtype=np.float32).reshape(-1, 3)
                ux_pl = np.asarray(
                    solver.fields.field_data.get_scalar_field_data(field_name="x-velocity", surfaces=[pname], node_value=True)[pname].scalar_data,
                    dtype=np.float32,
                ).ravel()
                uy_pl = np.asarray(
                    solver.fields.field_data.get_scalar_field_data(field_name="y-velocity", surfaces=[pname], node_value=True)[pname].scalar_data,
                    dtype=np.float32,
                ).ravel()
                uz_pl = np.asarray(
                    solver.fields.field_data.get_scalar_field_data(field_name="z-velocity", surfaces=[pname], node_value=True)[pname].scalar_data,
                    dtype=np.float32,
                ).ravel()
                pr_pl = np.asarray(
                    solver.fields.field_data.get_scalar_field_data(field_name="pressure", surfaces=[pname], node_value=True)[pname].scalar_data,
                    dtype=np.float32,
                ).ravel()
                n_min = min(len(pts_pl), len(ux_pl), len(uy_pl), len(uz_pl), len(pr_pl))
                if n_min >= 16:
                    tag = "long_y" if "long" in pname else "slip_x"
                    payload[f"{tag}_pts"] = pts_pl[:n_min]
                    payload[f"{tag}_vel"] = np.column_stack([ux_pl[:n_min], uy_pl[:n_min], uz_pl[:n_min]]).astype(np.float32)
                    payload[f"{tag}_cp"] = (pr_pl[:n_min] / float(q_rot)).astype(np.float32)
            except Exception:
                pass
            finally:
                try:
                    if pname in list(ps.get_object_names()):
                        del ps[pname]
                except Exception:
                    pass
    except Exception:
        pass

    # 3. Extract 3D MRF poly-hexcore + prism wireframe cuts directly from openwater_propeller.msh.h5
    if msh_file is not None and msh_file.is_file():
        try:
            from .. import meshview as mv

            for axis_k, coord_k, key_k in (("y", cy, "cut_y_edges"), ("x", cx, "cut_x_edges")):
                sl = mv.slice_volume_plane(msh_file, axis_k, float(coord_k))
                segs = sl.get("segments")
                if segs is not None and len(segs) > 0:
                    payload[key_k] = np.asarray(segs, dtype=np.float32)
        except Exception:
            pass

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_npz_path), **payload)
    return str(out_npz_path) if out_npz_path.is_file() else None


def _report_scalar(value: Any, name: str) -> Optional[float]:
    """Decode PyFluent's [{name: [value]}] without consuming unrelated metadata."""
    if isinstance(value, dict):
        return _report_scalar(value[name], name) if name in value else None
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return _report_scalar(value[0], name)
        for entry in value:
            if isinstance(entry, dict) and name in entry:
                return _report_scalar(entry[name], name)
    if not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value):
        return float(value)
    return None


def _load_history(path: Path, first: int, last: int) -> Dict[int, Tuple[float, float]]:
    """Read dimensional thrust and torque only from iterations in this solve stage."""
    rows = {}
    try:
        with path.open(encoding="utf-8", errors="replace") as monitor:
            for line in monitor:
                fields = line.split()
                if len(fields) != 3 or not fields[0].isdigit():
                    continue
                iteration = int(fields[0])
                if first <= iteration <= last:
                    try:
                        t, q = float(fields[1]), float(fields[2])
                    except ValueError:
                        continue
                    if math.isfinite(t) and math.isfinite(q):
                        rows[iteration] = (t, q)
    except OSError:
        pass
    return rows


def _load_summary(path, first, last, final, scale, residuals, cfg):
    """Use a contiguous tail. One final report can support diagnostics only."""
    window = int(cfg.force_window)
    rows = _load_history(path, max(first, last - window + 1), last)
    samples = []
    for i in range(last, max(first - 1, last - window), -1):
        if i not in rows:
            break
        samples.append(rows[i])
    if samples:
        loads = np.asarray(samples) * scale
    elif all(math.isfinite(x) for x in final):
        loads = np.asarray([final])
    else:
        raise RuntimeError(f"No finite thrust and torque reports for iteration {last}.")
    mean = loads.mean(axis=0)
    spread = np.ptp(loads, axis=0) / np.maximum(np.abs(mean), 1e-12)
    steady = len(samples) == window and max(spread) <= cfg.force_tolerance
    residual_values = [residuals.get(k) for k in ("continuity", "momentum")]
    valid_res = residuals.get("iteration") == last and all(
        x is not None and math.isfinite(x) and x >= 0 for x in residual_values
    )
    res_ok = valid_res and max(residual_values) <= cfg.residual_tolerance
    evidence = {
        "converged": bool(steady and res_ok),
        "load_converged": bool(steady),
        "load_source": "monitor" if samples else "final_report",
        "first_iteration": last - len(loads) + 1, "last_iteration": last,
        "samples": len(loads), "window": window, "load_tolerance": cfg.force_tolerance,
        "thrust_relative_range": float(spread[0]) if len(loads) > 1 else None,
        "torque_relative_range": float(spread[1]) if len(loads) > 1 else None,
        "residual_tolerance": cfg.residual_tolerance,
        "residuals_converged": bool(res_ok) if valid_res else None,
        "continuity": residual_values[0] if valid_res else None,
        "momentum": residual_values[1] if valid_res else None,
    }
    return float(mean[0]), float(mean[1]), evidence


def _bem_difference(value, reference):
    if reference is None or not math.isfinite(float(reference)) or float(reference) == 0.0:
        return None
    return round(100.0 * (value - float(reference)) / abs(float(reference)), 2)


def run_openwater_rans_signoff(
    geom: BladeGeometry,
    cond: OperatingCondition,
    out_dir: str | Path,
    *,
    rotor_step_path: Optional[str | Path] = None,
    geom_unloaded: Optional[BladeGeometry] = None,
    bem_steady: Optional[Dict[str, Any]] = None,
    iso_class: str = "S",
    export_twin_pair: bool = False,
    cfg: Optional[OpenWaterCFDConfig] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    live_monitor_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run Fluent watertight meshing and open-water RANS with optional Schnerr-Sauer cavitation
    3D Open-Water Sign-Off, export ``open_water_cfd.csv`` & ``rans_signoff_report.json``, and generate
    closed-loop viscous-trimmed ``.step`` + ISO 484 CMM CSV files when ``cfg.auto_pitch_trim`` is active.
    """
    import ansys.fluent.core as pyfluent
    from . import cad, iso484

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except Exception:
                pass

    od = Path(out_dir).resolve()
    rans_dir = od / "rans_openwater"
    rans_dir.mkdir(parents=True, exist_ok=True)

    c = copy.deepcopy(cfg) if cfg is not None else OpenWaterCFDConfig(
        mode="single_mrf",
        upstream_over_D=3.0,
        downstream_over_D=6.0,
        outer_radius_over_D=3.5,
        prism_layers=8,
        blade_min_size_over_D=0.005,
        blade_max_size_over_D=0.022,
        enable_cavitation=True,
        iterations_per_J=180,
        cavitation_iterations=60,
        processor_count=4,
    )
    n_rps = _rps(geom, cond)
    D = float(geom.D_m)
    J_requested = float(cond.V_A_mean) / (n_rps * D)
    J_des = resolve_openwater_j_schedule(J_requested)[0]
    if c.enable_cavitation and int(c.cavitation_iterations) < 1:
        raise ValueError("Cavitation requires a positive iteration budget.")
    j_sched = resolve_openwater_j_schedule(J_requested, c)
    if c.enable_cavitation:
        # Activate the multiphase model only after every single-phase point.
        j_sched = [j for j in j_sched if j != J_des] + [J_des]
    if int(c.iterations_per_J) < 1 or c.force_window < 2:
        raise ValueError("A positive iteration budget and a load window of at least two samples are required.")
    if not all(0 < v < 1 for v in (c.force_tolerance, c.residual_tolerance)):
        raise ValueError("Open-water convergence tolerances must lie between zero and one.")
    if c.mode not in {"single_mrf", "full_mrf", "periodic"}:
        raise ValueError(f"Unknown open-water MRF mode: {c.mode}")

    if rotor_step_path is None or not Path(rotor_step_path).is_file():
        _emit("PyFluent RANS [1/5]: Exporting watertight 3D rotor STEP solid...")
        rotor_ocp, _ = cad.build_propeller_rotor_ocp(geom)
        rotor_step_path = cad.write_step_file(rotor_ocp, rans_dir / "rotor_input.step")

    _emit("PyFluent RANS [1/5]: Building XCAF-labeled MRF open-water fluid domain STEP...")
    dom_step = rans_dir / f"openwater_{c.mode}_domain.step"
    dom_info = build_openwater_domain_cad(rotor_step_path, geom, dom_step, c)
    c.mode = str(dom_info.get("mode") or c.mode)
    if dom_info.get("brep_valid") is False or dom_info.get("blade_crosses_periodic_boundary"):
        raise ValueError("Open-water domain geometry is invalid or intersects a periodic boundary.")
    dom_stl_str = dom_info.get("domain_stl")
    dom_stl = Path(dom_stl_str) if dom_stl_str else None
    dom_pmdb_str = dom_info.get("domain_pmdb")
    cad_import_path = Path(dom_pmdb_str) if (dom_pmdb_str and Path(dom_pmdb_str).is_file()) else dom_step

    prism = propeller_prism_sizing(geom, cond, target_yplus=c.target_yplus, n_layers=c.prism_layers, growth=c.prism_growth)
    KT_target = float(cond.thrust_req_N) / max(float(cond.rho) * (n_rps ** 2) * (D ** 4), 1e-12)

    meshing = None
    solver = None
    cell_count = 0
    min_oq = None
    _rx_cells = re.compile(r"(\d[\d,]*)\s+cells were created")
    _rx_oq = re.compile(r"minimum\s+orthogonal\s+quality(?:\s+of)?\s*[:=]\s*([0-9.eE+-]+)", re.I)

    try:
        from .. import ansys_compat

        fl_label = ansys_compat.active_fluent_label({"solver": {"product_version": c.product_version}})
        _emit(f"PyFluent RANS [2/5]: Launching {fl_label} Watertight Geometry Meshing...")
        meshing = ansys_compat.launch_fluent_compatible(
            pyfluent,
            requested_version=getattr(c, "product_version", None),
            log=_emit,
            mode="meshing",
            precision="double",
            processor_count=int(c.processor_count),
            ui_mode="no_gui",
            cleanup_on_exit=True,
            cwd=str(rans_dir),
        )

        def _on_tr(text: str, *_a, **_k) -> None:
            nonlocal cell_count, min_oq
            for line in str(text).splitlines():
                mc = _rx_cells.search(line)
                if mc:
                    cell_count = int(mc.group(1).replace(",", ""))
                mo = _rx_oq.search(line)
                if mo:
                    try:
                        min_oq = float(mo.group(1))
                    except ValueError:
                        pass

        try:
            meshing.transcript.register_callback(_on_tr)
        except Exception:
            pass

        import_scale = {}
        def _import_and_surface_mesh(
            *,
            use_stl_mesh: bool = False,
            min_size_fac: float = 0.60,
            curv_deg: int = 12,
            cells_per_gap: int = 2,
        ) -> List[str]:
            wf.InitializeWorkflow(WorkflowType="Watertight Geometry")
            t_obj = wf.TaskObject
            imp_t = t_obj["Import Geometry"]
            if use_stl_mesh and dom_stl is not None and dom_stl.is_file():
                imp_t.Arguments.set_state({
                    "FileFormat": "Mesh",
                    "MeshUnit": "m",
                    "LengthUnit": "m",  # WTM working units are independent of the STL source units.
                    "FileName": str(dom_stl.resolve()),
                    "MeshFileName": str(dom_stl.resolve()),
                })
            else:
                imp_t.Arguments.set_state({
                    "FileFormat": "CAD",
                    "ImportType": "Single File",
                    "LengthUnit": "m",
                    "UseBodyLabels": "No",
                    "FileName": str(cad_import_path.resolve()),
                })
            imp_t.Execute()
            import_scale.clear()
            import_scale.update(_verify_import_scale(meshing, rans_dir, dom_info))
            if import_scale["verified"]:
                _emit(f"Verified Fluent import length in metres: x = {import_scale['x_bounds_m']}")

            labs_found: List[str] = []
            try:
                mu = meshing.meshing_utilities
                for o in mu.get_all_objects():
                    labs_found += list(mu.get_labels(object_name=o, label_name_pattern="*") or [])
                labs_found = sorted(set(labs_found))
            except Exception:
                labs_found = []

            r_labs = [l for l in labs_found if "rotor" in l.lower() or "blade" in l.lower()]
            m_labs = [l for l in labs_found if "mrf" in l.lower() or "interface" in l.lower()]

            if r_labs:
                als = t_obj["Add Local Sizing"]
                als.Arguments.set_state({
                    "AddChild": "yes",
                    "BOIControlName": "facesize_rotor",
                    "BOIExecution": "Face Size",
                    "BOIZoneorLabel": "label",
                    "BOIFaceLabelList": r_labs,
                    "BOISize": float(c.blade_max_size_over_D * D),
                    "BOIGrowthRate": 1.20,
                })
                als.AddChildAndUpdate()
            if m_labs:
                als = t_obj["Add Local Sizing"]
                als.Arguments.set_state({
                    "AddChild": "yes",
                    "BOIControlName": "facesize_mrf",
                    "BOIExecution": "Face Size",
                    "BOIZoneorLabel": "label",
                    "BOIFaceLabelList": m_labs,
                    "BOISize": float(0.045 * D),
                    "BOIGrowthRate": 1.22,
                })
                als.AddChildAndUpdate()

            gsm = t_obj["Generate the Surface Mesh"]
            gsm.Arguments.set_state({
                "CFDSurfaceMeshControls": {
                    "MinSize": float(min_size_fac * c.blade_min_size_over_D * D),
                    "MaxSize": float(0.32 * D),
                    "GrowthRate": 1.22,
                    "SizeFunctions": "Curvature & Proximity",
                    "CurvatureNormalAngle": int(curv_deg),
                    "CellsPerGap": int(cells_per_gap),
                    "ScopeProximityTo": "edges" if cells_per_gap == 1 else "faces-and-edges",
                }
            })
            gsm.Execute()
            return labs_found

        wf = meshing.workflow
        tasks = wf.TaskObject
        _emit("PyFluent RANS [2/5]: Generating curvature & proximity surface mesh...")
        prefer_stl = bool(cad_import_path == dom_step and c.mode in ("single_mrf", "periodic") and dom_stl is not None and dom_stl.is_file())
        if prefer_stl:
            labels = _import_and_surface_mesh(use_stl_mesh=True, min_size_fac=0.65, curv_deg=15, cells_per_gap=1)
        else:
            try:
                labels = _import_and_surface_mesh(use_stl_mesh=False, min_size_fac=1.0, curv_deg=18, cells_per_gap=1)
                if not (any("inflow" in l.lower() for l in labels) and any("rotor" in l.lower() or "blade" in l.lower() for l in labels)):
                    if dom_stl is not None and dom_stl.is_file():
                        labels = _import_and_surface_mesh(use_stl_mesh=True, min_size_fac=0.65, curv_deg=15, cells_per_gap=1)
            except _DomainScaleError:
                raise
            except Exception as exc_sm1:
                _emit(f"PyFluent RANS [2/5]: Refining high-skew trailing-edge surface mesh ({type(exc_sm1).__name__})...")
                try:
                    labels = _import_and_surface_mesh(use_stl_mesh=False, min_size_fac=0.55, curv_deg=14, cells_per_gap=2)
                except _DomainScaleError:
                    raise
                except Exception:
                    if dom_stl is not None and dom_stl.is_file():
                        _emit("PyFluent RANS [2/5]: Meshing from watertight OpenCascade STL boundary zones...")
                        labels = _import_and_surface_mesh(use_stl_mesh=True, min_size_fac=0.35, curv_deg=12, cells_per_gap=2)
                    else:
                        raise
        tasks = wf.TaskObject
        rotor_labs = [l for l in labels if any(k in l.lower() for k in ("rotor", "blade", "nozzle"))]
        mrf_labs = [l for l in labels if "mrf" in l.lower() or "interface" in l.lower()]

        dg = tasks["Describe Geometry"]
        dg.UpdateChildTasks(SetupTypeChanged=False)
        use_share = bool(dom_info.get("mode", c.mode) == "full_mrf")
        dg.Arguments.set_state({
            "SetupType": "The geometry consists of both fluid and solid regions and/or voids",
            "CappingRequired": "No",
            "WallToInternal": "Yes",
            "InvokeShareTopology": "Yes" if use_share else "No",
            "Multizone": "No",
        })
        dg.UpdateChildTasks(SetupTypeChanged=True)
        dg.Execute()
        if use_share and "Apply Share Topology" in list(tasks.get_object_names() if hasattr(tasks, "get_object_names") else ["Apply Share Topology"]):
            try:
                tasks["Apply Share Topology"].Execute()
            except Exception:
                pass

        # Re-type inflow/inlet, outflow/outlet, outer_slip/outer_farfield, mrf_interface, rotor_wall/blade_*
        ub = tasks["Update Boundaries"]
        b_labs, b_types, old_types = [], [], []
        per_pair_labs: List[str] = []
        for lab in labels:
            ll = lab.lower()
            if ll.startswith("fluid"):
                continue
            if "periodic_theta_minus" in ll or "periodic_theta_plus" in ll:
                per_pair_labs.append(lab)
                continue
            if _rotor_surface_label(ll):
                want = "wall"
            elif "inflow" in ll or ll == "inlet" or ll.startswith("inlet_"):
                want = "pressure-inlet" if J_des <= 1.0e-4 else "velocity-inlet"
            elif "outflow" in ll or ll == "outlet" or ll.startswith("outlet_"):
                want = "pressure-outlet"
            elif "outer_slip" in ll or "outer_farfield" in ll or "dummy_shaft" in ll:
                want = "symmetry"
            elif "mrf_interface" in ll:
                want = "internal"
            elif any(t in ll for t in ("rotor", "blade", "root_fillet", "hub", "nozzle", "duct")):
                want = "wall"
            else:
                continue
            b_labs.append(lab)
            b_types.append(want)
            old_types.append("wall")
        if b_labs:
            ub.Arguments.set_state({
                "SelectionType": "label",
                "BoundaryLabelList": b_labs,
                "BoundaryLabelTypeList": b_types,
                "OldBoundaryLabelList": b_labs,
                "OldBoundaryLabelTypeList": old_types,
            })
        ub.Execute()

        if len(per_pair_labs) == 2 and "Set Up Periodic Boundaries" in list(
            tasks.get_object_names() if hasattr(tasks, "get_object_names") else []
        ):
            try:
                cx_p, cy_p, cz_p = (float(x) for x in geom.disk_center_cfd_m)
                spb = tasks["Set Up Periodic Boundaries"]
                spb.Arguments.set_state({
                    "PeriodicityType": "Rotational",
                    "Method": "Manually specify",
                    "BoundaryLabelList": sorted(per_pair_labs),
                    "Angle": 360.0 / max(float(geom.Z), 1.0),
                    "OriginX": cx_p,
                    "OriginY": cy_p,
                    "OriginZ": cz_p,
                    "AxisX": 1.0,
                    "AxisY": 0.0,
                    "AxisZ": 0.0,
                })
                spb.Execute()
            except Exception:
                pass

        # Ensure internal propeller void stays dead while fluid zones are fluid
        ur = tasks["Update Regions"]
        try:
            r_state = ur.Arguments() or {}
            r_names = list(r_state.get("RegionNameList", []) or r_state.get("RegionList", []) or [])
            if r_names:
                r_old = list(r_state.get("RegionTypeList", ["fluid"] * len(r_names)))
                r_new = [
                    t if (str(t).lower() in ("dead", "void", "solid") or str(n).lower().startswith("dead")) else "fluid"
                    for n, t in zip(r_names, r_old)
                ]
                ur.Arguments.set_state({
                    "RegionNameList": r_names,
                    "RegionTypeList": r_new,
                    "OldRegionNameList": r_names,
                    "OldRegionTypeList": r_old,
                })
        except Exception:
            pass
        ur.Execute()

        if rotor_labs:
            abl = tasks["Add Boundary Layers"]
            abl.Arguments.set_state({
                "AddChild": "yes",
                "BLControlName": "prism_rotor",
                "OffsetMethodType": "uniform",
                "NumberOfLayers": int(c.prism_layers),
                "Rate": float(c.prism_growth),
                "FirstHeight": float(prism["first_height_m"]),
                "FaceScope": {"GrowOn": "selected-labels", "RegionsType": "fluid-regions"},
                "BlLabelList": rotor_labs,
            })
            try:
                abl.AddChildAndUpdate()
            except Exception:
                abl.Execute()

        _emit("PyFluent RANS [3/5]: Generating poly-hexcore volume mesh with ITTC y+ prisms...")
        gvm = tasks["Generate the Volume Mesh"]
        gvm.Arguments.set_state({
            "Solver": "Fluent",
            "VolumeFill": "poly-hexcore",
            "SizingMethod": "Global",
            "VolumeFillControls": {
                "HexMinCellLength": float(c.blade_min_size_over_D * D),
                "HexMaxCellLength": float(0.32 * D),
                "PeelLayers": 1,
            },
            "ParallelMeshing": True,
        })
        gvm.Execute()

        msh_file = rans_dir / "openwater_propeller.msh.h5"
        msh_file.unlink(missing_ok=True)
        try:
            meshing.tui.file.write_mesh(msh_file.as_posix())
        except Exception:
            pass
        if msh_file.is_file() and import_scale["verified"]:
            _mesh_x_bounds(msh_file, dom_info)

        from .. import gpu as gpu_mod

        gpu_assess = gpu_mod.assess_fluent_gpu_mode(stage="openwater_mrf", gpu_requested=bool(c.gpu))
        gpu_active = False
        if bool(c.gpu) and gpu_assess["gpu_available"] and msh_file.is_file():
            _emit(
                f"PyFluent RANS [4/5]: Launching {fl_label} Native GPU Solver on "
                f"{gpu_assess['hardware'].get('label', 'NVIDIA GPU')} ({cell_count:,} poly-hexcore cells)..."
            )
            try:
                solver = ansys_compat.launch_fluent_compatible(
                    pyfluent,
                    requested_version=getattr(c, "product_version", None),
                    log=_emit,
                    mode="solver",
                    precision="double",
                    processor_count=min(int(c.processor_count), max(int(gpu_assess["hardware"].get("gpu_count", 1)), 1)),
                    gpu=True,
                    ui_mode="no_gui",
                    cleanup_on_exit=True,
                    cwd=str(rans_dir),
                )
                solver.settings.file.read_mesh(file_name=str(msh_file))
                gpu_active = True
                try:
                    meshing.exit()
                except Exception:
                    try:
                        getattr(meshing, "force_exit", lambda: None)()
                    except Exception:
                        pass
                meshing = None
            except Exception as exc_gpu:
                _emit(
                    f"PyFluent RANS [4/5]: Native GPU solver unavailable ({exc_gpu}); "
                    f"falling back cleanly to CPU MPI ({c.processor_count} ranks)..."
                )
                if solver is not None:
                    try:
                        solver.exit()
                    except Exception:
                        pass
                    solver = None
                solver = meshing.switch_to_solver()
                meshing = None
        else:
            if bool(c.gpu) and not gpu_assess["gpu_available"]:
                _emit("PyFluent RANS [4/5]: GPU requested, no NVIDIA GPU detected — running 3D RANS Solver on CPU MPI...")
            else:
                _emit(f"PyFluent RANS [4/5]: Switching to 3D RANS Solver ({cell_count:,} poly-hexcore cells)...")
            solver = meshing.switch_to_solver()
            meshing = None
        if not msh_file.is_file():
            try:
                solver.settings.file.write(file_type="mesh", file_name=str(msh_file))
            except Exception:
                pass

        try:
            actual_version = ansys_compat.parse_version_spec(str(solver.get_fluent_version()))
            if actual_version:
                fl_label = actual_version.fluent_label
        except Exception:
            pass

        mesh_info = _mesh_connectivity(msh_file)
        if mesh_info["available"]:
            cell_count = sum(mesh_info["cells"].values())
            if mesh_info["disconnected_zones"]:
                _emit(f"Open-water mesh: excluded enclosed fluid pockets from rotor loads: {mesh_info['disconnected_zones']}")
        if min_oq is not None and min_oq <= 0:
            raise ValueError("Open-water mesh contains cells with zero or negative orthogonal quality.")

        # Configure single-phase steady MRF k-omega SST first for robust convergence.
        c_sp = copy.deepcopy(c)
        c_sp.enable_cavitation = False
        setup_info = configure_openwater_solver(solver, geom, cond, J=j_sched[0], cfg=c_sp, mesh_info=mesh_info)
        turbulence_model = setup_info["turbulence_model"]
        design_setup = dict(setup_info, J=J_des, V_inlet_ms=J_des * n_rps * D,
                            inlet_bc_type="pressure-inlet" if J_des == 0 else "velocity-inlet")

        # Attach report-file monitor openwater_monitor.out & residual transcript listener for live GUI updates
        mon_file = rans_dir / "openwater_monitor.out"
        mon_file.unlink(missing_ok=True)
        try:
            mon_rf = solver.settings.solution.monitor.report_files
            mon_rf["openwater-rfile"] = {
                "report_defs": ["thrust_prop", "torque_prop"],
                "file_name": str(mon_file),
                "frequency": 1,
                "print": True,
            }
        except Exception:
            pass

        _rx_res_row = re.compile(r"^\s*(\d+)(?:\s+([0-9.eE+-]+))" + r"\s+([0-9.eE+-]+)" * 3 + r"(?:\s|$)")
        res_live: Dict[str, float] = {"continuity": float("nan"), "momentum": float("nan")}

        def _on_solver_tr(text: str, *_a, **_k) -> None:
            for line in str(text).splitlines():
                mr = _rx_res_row.match(line)
                if mr:
                    try:
                        c_val = float(mr.group(2))
                        mx_val = float(mr.group(3))
                        my_val, mz_val = float(mr.group(4)), float(mr.group(5))
                        if all(math.isfinite(x) and x >= 0 for x in (c_val, mx_val, my_val, mz_val)):
                            res_live.update(iteration=int(mr.group(1)), continuity=c_val,
                                            momentum=max(mx_val, my_val, mz_val))
                    except ValueError:
                        pass

        try:
            solver.transcript.register_callback(_on_solver_tr)
        except Exception:
            pass

        init_obj = solver.settings.solution.initialization
        inlet_zs = setup_info.get("inlet_zones") or []
        if inlet_zs:
            inl_btype = str(setup_info.get("inlet_bc_type") or "velocity-inlet")
            _try(
                StageLog("init"),
                f"compute defaults from {inlet_zs[0]} ({inl_btype})",
                lambda: init_obj.compute_defaults(from_zone_type=inl_btype, from_zone_name=inlet_zs[0]),
                critical=True,
            )
            _try(StageLog("init"), "standard initialize", init_obj.standard_initialize, critical=True)
        else:
            raise RuntimeError("Cannot initialize without a verified open-water inlet.")

        def _read_report_scalar(rname: str, iteration: int) -> float:
            try:
                rv = solver.settings.solution.report_definitions.compute(report_defs=[rname])
                value = _report_scalar(rv, rname)
                if value is not None:
                    return value
            except Exception:
                pass
            sample = _load_history(mon_file, iteration, iteration).get(iteration)
            return sample[0 if rname == "thrust_prop" else 1] if sample else float("nan")

        scale_per = float(setup_info["scale_factor_periodic"])
        denom_T = max(float(cond.rho) * (n_rps ** 2) * (D ** 4), 1e-12)
        denom_Q = max(float(cond.rho) * (n_rps ** 2) * (D ** 5), 1e-12)
        it_total_sp = max(int(c.iterations_per_J), 1)
        if live_monitor_cb is not None and it_total_sp >= 4:
            chunk_sz = min(45, max(1, it_total_sp // min(4, it_total_sp)))
        else:
            chunk_sz = min(50, it_total_sp)

        def _emit_live_point(it_cur: int, j_cur: float) -> Tuple[float, float]:
            t_cur = _read_report_scalar("thrust_prop", it_cur) * scale_per
            q_cur = _read_report_scalar("torque_prop", it_cur) * scale_per
            kt_cur = float(t_cur) / denom_T if np.isfinite(t_cur) else float("nan")
            kq10_cur = 10.0 * float(q_cur) / denom_Q if np.isfinite(q_cur) else float("nan")
            if live_monitor_cb is not None:
                try:
                    live_monitor_cb({
                        "iteration": int(it_cur),
                        "J": round(float(j_cur), 5),
                        "KT": kt_cur,
                        "10KQ": kq10_cur,
                        "KT_target": float(KT_target),
                        "continuity": float(res_live["continuity"]),
                        "momentum": float(res_live["momentum"]),
                        "gpu_active": bool(gpu_active),
                    })
                except Exception:
                    pass
            return t_cur, q_cur

        bem_ow = (bem_steady or {}).get("open_water_curve") if isinstance(bem_steady, dict) else None
        single_phase_curve = []
        operating_points: List[Dict[str, Any]] = []
        cum_iters = 0
        T_rans_sp, Q_rans_sp = float("nan"), float("nan")
        T_rans, Q_rans = float("nan"), float("nan")
        cav_summary: Dict[str, Any] = {"enabled": False}
        cas_file = rans_dir / "openwater_final.cas.h5"
        dat_file = rans_dir / "openwater_final.dat.h5"
        scene_npz_str: Optional[str] = None

        for j_idx, j_pt in enumerate(j_sched):
            if j_idx > 0:
                retarget_openwater_inlet_velocity(solver, j_pt, n_rps, D, inlet_zs)
            is_des_pt = j_pt == J_des
            res_live.clear()
            res_live.update(continuity=float("nan"), momentum=float("nan"))
            first_iteration = cum_iters + 1
            it_target_j = it_total_sp if (j_idx == 0 or is_des_pt) else max(int(round(0.75 * it_total_sp)), min(it_total_sp, 80))
            _emit(
                f"PyFluent RANS [4/5]: Solving steady MRF {turbulence_model} [{j_idx + 1}/{len(j_sched)}] at J = {j_pt:.4f} "
                f"({it_target_j} iters, {'Native GPU' if gpu_active else f'{c.processor_count} CPU ranks'})..."
            )
            it_j = 0
            t_pt, q_pt = float("nan"), float("nan")
            while it_j < it_target_j:
                step_it = min(chunk_sz, it_target_j - it_j)
                solver.settings.solution.run_calculation.iterate(iter_count=int(step_it))
                it_j += step_it
                cum_iters += step_it
                t_pt, q_pt = _emit_live_point(cum_iters, j_pt)
            t_pt, q_pt, convergence = _load_summary(
                mon_file, first_iteration, cum_iters, (t_pt, q_pt), scale_per, res_live, c,
            )
            single_phase = convergence
            single_phase_curve.append((j_pt, t_pt / denom_T, q_pt / denom_Q))

            if is_des_pt:
                T_rans_sp, Q_rans_sp = t_pt, q_pt
                T_rans, Q_rans = t_pt, q_pt
                if c.enable_cavitation and int(c.cavitation_iterations) > 0:
                    _emit(f"PyFluent RANS [5/5]: Running 2-phase Schnerr-Sauer cavitation at J = {j_pt:.4f} ({c.cavitation_iterations} iters)...")
                    try:
                        cav_cfg = configure_schnerr_sauer_cavitation(solver, cond, cfg=c)
                        cav_tot = int(c.cavitation_iterations)
                        cav_done = 0
                        first_cavitation_iter = cum_iters + 1
                        res_live.clear()
                        res_live.update(continuity=float("nan"), momentum=float("nan"))
                        cav_chunk = min(45, max(1, cav_tot // 2)) if live_monitor_cb is not None and cav_tot >= 4 else cav_tot
                        t_c, q_c = T_rans_sp, Q_rans_sp
                        while cav_done < cav_tot:
                            st_c = min(cav_chunk, cav_tot - cav_done)
                            solver.settings.solution.run_calculation.iterate(iter_count=int(st_c))
                            cav_done += st_c
                            cum_iters += st_c
                            t_c, q_c = _emit_live_point(cum_iters, j_pt)
                        t_pt, q_pt, convergence = _load_summary(
                            mon_file, first_cavitation_iter, cum_iters, (t_c, q_c), scale_per, res_live, c,
                        )
                        T_rans, Q_rans = t_pt, q_pt
                        cav_summary = {
                            "enabled": True,
                            **cav_cfg,
                            "single_phase": {"T_N": T_rans_sp, "Q_Nm": Q_rans_sp, "convergence": single_phase},
                            "iterations": cav_done,
                            "thrust_breakdown_pct": round(100.0 * (T_rans_sp - T_rans) / T_rans_sp, 3)
                            if T_rans_sp > 0 else None,
                        }
                    except Exception as exc_cav:
                        _emit(f"PyFluent RANS [5/5]: Cavitation unavailable, retaining single-phase loads ({exc_cav})")
                        cav_summary = {"enabled": False, "note": str(exc_cav)}

                for _old_cd in (cas_file, dat_file):
                    _old_cd.unlink(missing_ok=True)
                if not c.enable_cavitation or cav_summary["enabled"]:
                    try:
                        solver.settings.file.write(file_type="case-data", file_name=str(cas_file))
                    except Exception as exc_cd:
                        try:
                            solver.tui.file.write_case_data(cas_file.as_posix())
                        except Exception:
                            _emit(f"PyFluent RANS [5/5]: Case-data write warning ({exc_cd})")
                    try:
                        scene_npz_str = extract_openwater_mrf_scene(
                            solver, geom, cond, design_setup, msh_file if msh_file.is_file() else None,
                            rans_dir / "openwater_mrf_scene.npz",
                        )
                    except Exception as exc_scene:
                        _emit(f"Open-water scene unavailable ({exc_scene})")

            kt_pt = float(t_pt) / denom_T if np.isfinite(t_pt) else float("nan")
            kq_pt = float(q_pt) / denom_Q if np.isfinite(q_pt) else float("nan")
            eta_pt = float(j_pt) * kt_pt / (2.0 * math.pi * kq_pt) if kq_pt > 0 else None
            kt_bem_pt = None
            kq10_bem_pt = None
            if (
                isinstance(bem_ow, dict)
                and bem_ow.get("J") is not None
                and bem_ow.get("KT") is not None
                and bem_ow.get("KQ") is not None
            ):
                try:
                    jb_arr = np.asarray(bem_ow["J"], dtype=float)
                    if jb_arr[0] <= j_pt <= jb_arr[-1]:
                        kt_bem_pt = round(float(np.interp(j_pt, jb_arr, np.asarray(bem_ow["KT"], dtype=float))), 5)
                        kq10_bem_pt = round(10.0 * float(np.interp(j_pt, jb_arr, np.asarray(bem_ow["KQ"], dtype=float))), 5)
                except Exception:
                    pass
            operating_points.append({
                "J": round(float(j_pt), 5),
                "V_A_ms": round(float(j_pt * n_rps * D), 5),
                "iterations": int(it_j),
                "phase": "cavitation" if is_des_pt and cav_summary["enabled"] else "single",
                "convergence": convergence,
                "converged": convergence["converged"],
                "T_N": round(float(t_pt), 4) if np.isfinite(t_pt) else None,
                "Q_Nm": round(float(q_pt), 5) if np.isfinite(q_pt) else None,
                "KT": round(float(kt_pt), 5) if np.isfinite(kt_pt) else None,
                "KQ": round(float(kq_pt), 6) if np.isfinite(kq_pt) else None,
                "10KQ": round(10.0 * float(kq_pt), 5) if np.isfinite(kq_pt) else None,
                "eta_0": round(float(eta_pt), 4) if eta_pt is not None else None,
                "KT_bem": kt_bem_pt,
                "10KQ_bem": kq10_bem_pt,
                "is_design": bool(is_des_pt),
            })

        operating_points.sort(key=lambda op: op["J"])
        design = next(op for op in operating_points if op["is_design"])
        converged = all(op["converged"] for op in operating_points)
        if c.enable_cavitation:
            converged = converged and cav_summary["enabled"] and single_phase["converged"]
        if not converged:
            _emit("RANS convergence unconfirmed. Loads are diagnostic and pitch trim is disabled.")
        KT_rans = float(T_rans) / max(float(cond.rho) * (n_rps ** 2) * (D ** 4), 1e-12)
        KQ_rans = float(Q_rans) / max(float(cond.rho) * (n_rps ** 2) * (D ** 5), 1e-12)
        eta0_rans = J_des * KT_rans / (2.0 * math.pi * KQ_rans) if KQ_rans > 0 else None
        P_D_rans_W = 2.0 * math.pi * n_rps * float(Q_rans)
        P_D_rans_kW = P_D_rans_W / 1000.0

        trim_info = compute_viscous_pitch_trim_deg(
            KT_cfd=KT_rans, KT_target=KT_target, J_design=J_des, P_D_07=geom.pitch_07_over_D,
        )

        trimmed_files: Dict[str, str] = {}
        calibration_eligible = bool(converged and min(KT_rans, KQ_rans) > 0
                                    and import_scale["verified"] and mesh_info.get("through_flow")
                                    and abs(J_requested - J_des) < 1e-5)
        trim_info["eligible"] = bool(calibration_eligible and KT_target > 0 and not geom.metadata.get("import_source"))
        if c.auto_pitch_trim and trim_info["eligible"] and abs(trim_info["relative_error"]) > c.pitch_trim_tol_rel:
            _emit(f"PyFluent RANS [5/5]: Exporting viscous-trimmed Analytical STEP AP242, IGES 5.3 & ISO 484 CMM ({trim_info['delta_phi_deg']:+.3f}°)...")
            from . import analytical_exchange as aex

            g_trim = apply_viscous_pitch_trim_to_geometry(geom, trim_info["delta_phi_deg"])
            r_ocp, _ = cad.build_propeller_rotor_ocp(g_trim)
            p_run_tr = aex.write_analytical_step(r_ocp, od / "propeller_viscous_trimmed_running.step")
            p_run_igs = aex.write_analytical_iges(r_ocp, od / "propeller_viscous_trimmed_running.igs")
            trimmed_files["viscous_trimmed_running_step"] = str(p_run_tr)
            trimmed_files["viscous_trimmed_running_igs"] = str(p_run_igs)
            try:
                from .usd_smlib_cad import export_openusd_brep
                from .usd_stern_assembly import export_openusd_stern_assembly

                usd_tr = export_openusd_brep(g_trim, od, stem="propeller_viscous_trimmed_brep")
                if "running_brep_usdc" in usd_tr:
                    trimmed_files["viscous_trimmed_brep_usdc"] = str(usd_tr["running_brep_usdc"])
                if "running_brep_usda" in usd_tr:
                    trimmed_files["viscous_trimmed_brep_usda"] = str(usd_tr["running_brep_usda"])
                usd_st_tr = export_openusd_stern_assembly(
                    g_trim,
                    od,
                    stem="propeller_viscous_trimmed_stern_assembly",
                    rpm=float(cond.shaft_rpm or 115.0),
                )
                if "stern_assembly_usdc" in usd_st_tr:
                    trimmed_files["viscous_trimmed_stern_assembly_usdc"] = str(usd_st_tr["stern_assembly_usdc"])
                if "stern_assembly_usda" in usd_st_tr:
                    trimmed_files["viscous_trimmed_stern_assembly_usda"] = str(usd_st_tr["stern_assembly_usda"])
            except Exception:
                pass
            gu_trim = None
            if geom_unloaded is not None:
                gu_trim = apply_viscous_pitch_trim_to_geometry(geom_unloaded, trim_info["delta_phi_deg"])
                ru_ocp, _ = cad.build_propeller_rotor_ocp(gu_trim)
                p_unl_tr = aex.write_analytical_step(ru_ocp, od / "propeller_viscous_trimmed_unloaded.step")
                p_unl_igs = aex.write_analytical_iges(ru_ocp, od / "propeller_viscous_trimmed_unloaded.igs")
                trimmed_files["viscous_trimmed_unloaded_step"] = str(p_unl_tr)
                trimmed_files["viscous_trimmed_unloaded_igs"] = str(p_unl_igs)
                cmm_tr = od / "propeller_viscous_trimmed_cmm_inspection.csv"
                iso484.generate_cmm_inspection_table(gu_trim, iso_class, csv_path=cmm_tr)
                trimmed_files["viscous_trimmed_cmm_csv"] = str(cmm_tr)
            if export_twin_pair:
                g_port_tr = cad.build_mirrored_twin_geometry(g_trim)
                rp_ocp, _ = cad.build_propeller_rotor_ocp(g_port_tr)
                p_port_run = cad.write_step_file(rp_ocp, od / "propeller_port_viscous_trimmed_running.step")
                trimmed_files["port_viscous_trimmed_running_step"] = str(p_port_run)
                if gu_trim is not None:
                    gu_port_tr = cad.build_mirrored_twin_geometry(gu_trim)
                    rup_ocp, _ = cad.build_propeller_rotor_ocp(gu_port_tr)
                    p_port_unl = cad.write_step_file(rup_ocp, od / "propeller_port_viscous_trimmed_unloaded.step")
                    trimmed_files["port_viscous_trimmed_unloaded_step"] = str(p_port_unl)
                    cmm_port_tr = od / "propeller_port_viscous_trimmed_cmm_inspection.csv"
                    iso484.generate_cmm_inspection_table(gu_port_tr, iso_class, csv_path=cmm_port_tr)
                    trimmed_files["port_viscous_trimmed_cmm_csv"] = str(cmm_port_tr)

        # Never combine a cavitating design solution with noncavitating off-design points.
        j_csv, kt_csv, kq_csv = zip(*single_phase_curve)
        csv_path, _ = write_openwater_cfd_table(
            j_csv, kt_csv, kq_csv, od / "open_water_cfd.csv",
            source_tag=f"{fl_label} 3D MRF ({c.mode}) single-phase {turbulence_model}, converged={converged}",
        )
        bem_kt = (bem_steady or {}).get("KT")
        bem_kq10 = (bem_steady or {}).get("KQ10")
        if bem_kq10 is None and (bem_steady or {}).get("KQ") is not None:
            bem_kq10 = 10.0 * float(bem_steady["KQ"])
        report = {
            "solver": f"{fl_label} (3D Poly-Hexcore MRF [{c.mode}] {turbulence_model}" + (", Native GPU)" if gpu_active else ")"),
            "converged": bool(converged),
            "calibration_eligible": calibration_eligible,
            "convergence": design["convergence"],
            "mesh_connectivity": mesh_info,
            "import_scale": import_scale,
            "setup": design_setup,
            "J_requested": J_requested,
            "mrf_mode": c.mode,
            "gpu_active": bool(gpu_active),
            "gpu_hardware": gpu_assess["hardware"],
            "domain": dom_info,
            "mesh_file": str(msh_file) if msh_file.is_file() else None,
            "case_file": str(cas_file) if cas_file.is_file() else None,
            "data_file": str(dat_file) if dat_file.is_file() else None,
            "scene_npz": scene_npz_str,
            "mesh_cells": cell_count or None,
            "min_orthogonal_quality": min_oq,
            "J_design": round(J_des, 5),
            "sigma_n": round(float(setup_info["sigma_n"]), 4),
            "T_rans_N": round(float(T_rans), 4),
            "Q_rans_Nm": round(float(Q_rans), 5),
            "P_D_rans_W": round(float(P_D_rans_W), 3),
            "P_D_rans_kW": round(float(P_D_rans_kW), 5),
            "KT_rans": round(float(KT_rans), 5),
            "KQ_rans": round(float(KQ_rans), 6),
            "10KQ_rans": round(10.0 * float(KQ_rans), 5),
            "eta_0_rans": round(float(eta0_rans), 4) if eta0_rans is not None else None,
            "KT_bem_vs_rans_pct": _bem_difference(KT_rans, bem_kt),
            "10KQ_bem_vs_rans_pct": _bem_difference(10.0 * KQ_rans, bem_kq10),
            "operating_points": operating_points,
            "cavitation": cav_summary,
            "viscous_pitch_trim": trim_info,
            "open_water_csv": csv_path,
            "open_water_csv_phase": "single",
            **trimmed_files,
        }
        rep_json = od / "rans_signoff_report.json"
        atomic_write_text(rep_json, json.dumps(report, indent=2, allow_nan=False))
        report["report_json"] = str(rep_json)
        return report
    finally:
        for sess in (solver, meshing):
            if sess is not None:
                try:
                    sess.exit()
                except Exception:
                    try:
                        getattr(sess, "force_exit", lambda: None)()
                    except Exception:
                        pass
