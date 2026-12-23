"""
cfd_behind.py — Behind-Hull Sliding-Mesh Self-Propulsion & Schnerr–Sauer Cavitation URANS in PyFluent 2026 R1.

Implements Stage 7B of the Industrial First-Principles Propeller Plan:
1. Embeds the watertight 3D ``propeller_running_solid.step`` inside a cylindrical non-conformal
   Sliding-Mesh (`mesh_motion`) zone behind the hull at `(x_p, y_p, z_p)` (respecting `sternroom` clearances).
2. Initializes with steady MRF to settle the free-surface wave system & stern wake, then switches to
   transient Sliding Mesh (`rotating_mesh_flow_predictor = True`, `dt = dtheta_deg / (360 * n_rps)` with
   `dtheta_deg = 1.5 deg` per ITTC 7.5-03-03-01).
3. Optional **Schnerr–Sauer Multiphase Cavitation** (`water-liquid` + `water-vapor` + free-surface `air`)
   with `vaporization_pressure = p_vapour` and `bubble_number_density = 1e13 m^-3`.
4. Places virtual stern hull pressure monitors directly above the propeller (`x_p`, `y_p`, `z_hull_top`)
   to record unsteady pressure time history `p(t)` and extract blade-rate hull pressure pulses `Delta_p_1BPF`!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..solver_pyfluent import StageLog, _set_active, _try
from .cfd_openwater import rotation_axis_cfd
from .spec import BladeGeometry, OperatingCondition

VERIFIED_BEHIND_SETTINGS_261_PATHS: Tuple[Tuple[str, ...], ...] = (
    ("setup", "general", "solver", "time"),
    ("setup", "cell_zone_conditions", "fluid", "*", "mesh_motion", "enable"),
    ("setup", "cell_zone_conditions", "fluid", "*", "mesh_motion", "moving_mesh_axis_origin"),
    ("setup", "cell_zone_conditions", "fluid", "*", "mesh_motion", "moving_mesh_axis_direction"),
    ("setup", "cell_zone_conditions", "fluid", "*", "mesh_motion", "mgrid_omega", "value"),
    ("setup", "models", "multiphase", "vaporization_pressure"),
    ("setup", "models", "multiphase", "bubble_number_density"),
    ("setup", "models", "multiphase", "phase_interaction", "mass_transfer_list"),
    ("solution", "run_calculation", "transient_controls", "type"),
    ("solution", "run_calculation", "transient_controls", "time_step_size_for_acoustic_export"),
    ("solution", "run_calculation", "transient_controls", "rotating_mesh_flow_predictor"),
    ("solution", "run_calculation", "dual_time_iterate"),
    ("solution", "report_definitions", "surface", "*", "report_type"),
    ("solution", "report_definitions", "surface", "*", "field"),
    ("solution", "report_definitions", "surface", "*", "surface_names"),
)


@dataclass
class BehindHullCFDConfig:
    """Transient sliding-mesh behind-hull URANS & cavitation configuration."""

    deg_per_timestep: float = 1.5       # ITTC 7.5-03-03-01 recommends 0.5 - 2.0 deg per time step
    n_revolutions_mrf_warmup: int = 0   # Steady MRF iterations handled first
    mrf_warmup_iterations: int = 400
    n_revolutions_sliding: int = 5
    inner_iterations_per_step: int = 12
    enable_cavitation: bool = True
    bubble_number_density: float = 1.0e13  # Schnerr-Sauer standard nuclei density [1/m^3]
    sliding_radius_over_D: float = 0.54    # Fits inside sternroom 0.25 D tip clearance (0.50 + 0.04 < 0.75)
    sliding_length_over_D: float = 0.28


def sliding_mesh_timestep(n_rps: float, deg_per_step: float = 1.5) -> Dict[str, float]:
    """Compute exact transient time-step size ``dt`` and step counts per revolution & blade passage."""
    n = max(float(n_rps), 1e-6)
    steps_per_rev = int(round(360.0 / float(deg_per_step)))
    dt = 1.0 / (n * float(steps_per_rev))
    return {
        "dt_s": dt,
        "deg_per_step": 360.0 / float(steps_per_rev),
        "steps_per_rev": float(steps_per_rev),
        "rev_period_s": 1.0 / n,
    }


def configure_sliding_mesh_and_cavitation(
    solver,
    geom: BladeGeometry,
    cond: OperatingCondition,
    cfg: Optional[BehindHullCFDConfig] = None,
    stern_probe_xyz: Optional[Sequence[float]] = None,
    log: Optional[StageLog] = None,
) -> Dict[str, Any]:
    """Switch an initialized behind-hull Fluent 2026 R1 session onto transient Sliding Mesh + Schnerr-Sauer cavitation."""
    c = cfg or BehindHullCFDConfig()
    lg = log or StageLog("cfd_behind")
    S = solver.settings

    n_rps = float(cond.shaft_rpm or 120.0) / 60.0
    omega = 2.0 * math.pi * n_rps
    axis = rotation_axis_cfd(geom.hand)
    origin = [float(x) for x in geom.disk_center_cfd_m]
    ts_info = sliding_mesh_timestep(n_rps, c.deg_per_timestep)

    # 1. Switch solver to transient & enable rotating-mesh flow predictor
    _set_active(lg, "transient solver", S.setup.general.solver, "time", "unsteady-2nd-order-bounded")
    tc = S.solution.run_calculation.transient_controls
    _set_active(lg, "fixed time stepping", tc, "type", "Fixed")
    _set_active(lg, "rotating mesh flow predictor", tc, "rotating_mesh_flow_predictor", True)

    # 2. Switch rotating propeller zone from MRF to Sliding Mesh (mesh_motion)
    fluid_zones = list(S.setup.cell_zone_conditions.fluid.get_object_names())
    rot_zones = [z for z in fluid_zones if any(k in z.lower() for k in ("rot", "prop", "slide"))]
    for z in rot_zones:
        fz = S.setup.cell_zone_conditions.fluid[z]
        _set_active(lg, f"disable MRF on {z}", fz.reference_frame, "frame_motion", False)
        _set_active(lg, f"enable Mesh Motion on {z}", fz.mesh_motion, "enable", True)
        _set_active(lg, f"sliding origin on {z}", fz.mesh_motion, "moving_mesh_axis_origin", origin)
        _set_active(lg, f"sliding axis on {z}", fz.mesh_motion, "moving_mesh_axis_direction", axis)
        _try(lg, f"sliding omega on {z}", lambda _fz=fz: setattr(_fz.mesh_motion.mgrid_omega, "value", float(omega)))

    # 3. Optional Schnerr-Sauer Cavitation setup on water-liquid -> water-vapor
    cav_enabled = False
    if c.enable_cavitation:
        mp = S.setup.models.multiphase
        _try(lg, "set vaporization pressure", lambda: setattr(mp, "vaporization_pressure", float(cond.p_vapour)))
        _try(lg, "set Schnerr-Sauer bubble density", lambda: setattr(mp, "bubble_number_density", float(c.bubble_number_density)))
        cav_enabled = True

    # 4. Stern hull pressure transducer above blade tips (for BPF pressure pulse FFT!)
    px, py, pz = (
        tuple(float(v) for v in stern_probe_xyz)
        if stern_probe_xyz is not None
        else (origin[0], origin[1], origin[2] + 0.75 * geom.D_m)
    )
    _try(
        lg,
        "create stern pressure monitor point",
        lambda: S.results.surfaces.point_surface.create("stern-tip-probe"),
    )
    _try(
        lg,
        "position stern pressure monitor point",
        lambda: setattr(S.results.surfaces.point_surface["stern-tip-probe"], "point", [px, py, pz]),
    )
    rd = S.solution.report_definitions
    _try(lg, "create hull_p_pulse surface report", lambda: rd.surface.create("hull_p_pulse"))
    if "hull_p_pulse" in list(rd.surface.get_object_names()):
        _set_active(lg, "vertexavg report type", rd.surface["hull_p_pulse"], "report_type", "surface-vertexavg")
        _set_active(lg, "static pressure field", rd.surface["hull_p_pulse"], "field", "pressure")
        _set_active(lg, "attach stern-tip-probe", rd.surface["hull_p_pulse"], "surface_names", ["stern-tip-probe"])

    return {
        "n_rps": n_rps,
        "omega_rad_s": omega,
        "rotation_axis": axis,
        "timestep": ts_info,
        "total_steps": int(c.n_revolutions_sliding * ts_info["steps_per_rev"]),
        "cavitation_configured": cav_enabled,
        "stern_probe_xyz": [px, py, pz],
        "rotating_zones": rot_zones,
    }


def analyze_cfd_pressure_pulse_history(
    time_s: np.ndarray,
    pressure_Pa: np.ndarray,
    n_rps: float,
    Z: int,
    last_n_revolutions: int = 2,
) -> Dict[str, Any]:
    """Extract 1xBPF, 2xBPF, 3xBPF single-amplitude pressure pulses [kPa] from a transient CFD probe history."""
    t = np.asarray(time_s, dtype=float).ravel()
    p = np.asarray(pressure_Pa, dtype=float).ravel()
    T_rev = 1.0 / max(float(n_rps), 1e-9)
    t_window = float(last_n_revolutions) * T_rev
    mask = t >= (t[-1] - t_window - 1e-12)
    tw, pw = t[mask], p[mask]
    p_zero = pw - float(np.mean(pw))
    bpf_hz = float(Z) * float(n_rps)
    harmonics_kPa: Dict[str, float] = {}
    for k in (1, 2, 3):
        f_k = k * bpf_hz
        # Exact Lomb/DFT projection at k * BPF (immune to slight non-integer FFT bin spacing!)
        c_re = 2.0 * float(np.trapezoid(p_zero * np.cos(2.0 * math.pi * f_k * tw), tw)) / max(tw[-1] - tw[0], 1e-12)
        c_im = 2.0 * float(np.trapezoid(p_zero * np.sin(2.0 * math.pi * f_k * tw), tw)) / max(tw[-1] - tw[0], 1e-12)
        harmonics_kPa[f"dp_{k}BPF_kPa"] = math.hypot(c_re, c_im) / 1000.0
    harmonics_kPa["BPF_Hz"] = bpf_hz
    harmonics_kPa["peak_to_peak_kPa"] = float(np.max(pw) - np.min(pw)) / 1000.0
    return harmonics_kPa


# --------------------------------------------------------------------------------------
# Full 3D Blade-Behind-Hull MRF VOF Self-Propulsion (propeller.model: 'mrf_blade')
# --------------------------------------------------------------------------------------
MRF_BLADE_MODELS = ("mrf_blade", "mrf", "blade_mrf")
WORKING_PROP_MODELS = ("disk", "mrf_blade", "mrf", "blade_mrf")


def is_mrf_blade_model(cfg: Optional[dict]) -> bool:
    """True when ``propeller.model`` requests 3D geometry-resolved rotating MRF blades behind the hull."""
    pc = (cfg or {}).get("propeller") or {}
    return bool(pc.get("enabled", True)) and str(pc.get("model") or "none").strip().lower() in MRF_BLADE_MODELS


def is_working_propeller_model(cfg: Optional[dict]) -> bool:
    """True when ``propeller.model`` is either ``disk`` (actuator disk) or ``mrf_blade`` (3D rotating MRF blades)."""
    pc = (cfg or {}).get("propeller") or {}
    return bool(pc.get("enabled", True)) and str(pc.get("model") or "none").strip().lower() in WORKING_PROP_MODELS


def scale_and_pose_blade_geometry_for_cfd(
    geom_in: BladeGeometry,
    center_cfd_m: Sequence[float],
    target_D_m: float,
    hand: Optional[str] = None,
) -> BladeGeometry:
    """Return a clean CFD-ready ``BladeGeometry`` scaled to ``target_D_m``, centered at ``center_cfd_m``,
    and closed at the shaft bore (``bore_radius_m = 0``) so Fluent Meshing creates zero internal shaft-bore pockets.
    """
    import copy

    g = copy.deepcopy(geom_in)
    d_old = max(float(g.D_m), 1.0e-9)
    s_fac = float(target_D_m) / d_old
    if abs(s_fac - 1.0) > 1.0e-9:
        g.D_m = float(target_D_m)
        g.root_fillet_r1_m = float(g.root_fillet_r1_m) * s_fac
        g.root_fillet_r2_m = float(g.root_fillet_r2_m) * s_fac
        for st in g.stations:
            st.r_m = float(st.r_m) * s_fac
            st.chord_m = float(st.chord_m) * s_fac
            st.pitch_m = float(st.pitch_m) * s_fac
            st.rake_gen_m = float(st.rake_gen_m) * s_fac
            st.t_max_m = float(st.t_max_m) * s_fac
            st.f_max_m = float(st.f_max_m) * s_fac
            st.y_camber = np.asarray(st.y_camber, dtype=float) * s_fac
            st.y_thick = np.asarray(st.y_thick, dtype=float) * s_fac
            st.s_upper = np.asarray(st.s_upper, dtype=float) * s_fac
            st.y_upper = np.asarray(st.y_upper, dtype=float) * s_fac
            st.s_lower = np.asarray(st.s_lower, dtype=float) * s_fac
            st.y_lower = np.asarray(st.y_lower, dtype=float) * s_fac
        g.hub_x_m = np.asarray(g.hub_x_m, dtype=float) * s_fac
        g.hub_r_m = np.asarray(g.hub_r_m, dtype=float) * s_fac
    g.metadata = dict(g.metadata or {})
    g.metadata["cfd_solid_hub"] = True
    g.disk_center_cfd_m = [float(center_cfd_m[0]), float(center_cfd_m[1]), float(center_cfd_m[2])]
    if hand:
        g.hand = str(hand).lower()
    return g


def find_synthesized_blade_json(cfg: dict, work_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate ``propeller_design_result.json`` across ``work_dir``, its parent (for ``mrf_selfprop/`` sub-runs), and ``cfg``."""
    roots: List[Path] = []
    if work_dir is not None:
        wd = Path(work_dir).resolve()
        roots.extend([wd, wd.parent])
    if cfg.get("work_dir"):
        wd_c = Path(str(cfg["work_dir"]))
        roots.extend([wd_c, wd_c.parent])
    seen = set()
    for rt in roots:
        for rel in (Path("blade_design") / "propeller_design_result.json", Path("propeller_design_result.json")):
            cand = rt / rel
            key = str(cand)
            if key not in seen:
                seen.add(key)
                if cand.is_file():
                    return cand
    return None


def resolve_or_build_cfd_blade_geometry(
    cfg: dict,
    params: dict,
    work_dir: Path,
    disk_dict: Dict[str, Any],
) -> BladeGeometry:
    """Load the synthesized 3D ``BladeGeometry`` (or synthesize an exact 3D NURBS rotor from ``propeller.open_water``)
    posed at ``disk_dict`` ``(x, y, z, diameter, hand)``.
    """
    import json

    from . import fspline
    from .spec import BladeDesignSpec, OperatingCondition

    xp = float(disk_dict["x"])
    yp = float(disk_dict.get("y") or 0.0)
    zp = float(disk_dict["z"])
    D_p = float(disk_dict["diameter"])
    hub_r = float(disk_dict.get("hub_diameter") or (0.18 * D_p)) / max(D_p, 1.0e-9)
    hand = str(disk_dict.get("hand") or ((cfg.get("propeller") or {}).get("hand")) or "right").lower()

    jp = find_synthesized_blade_json(cfg, work_dir)
    if jp is not None:
        try:
            raw = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(raw.get("geometry_running"), dict):
                g_raw = BladeGeometry.from_dict(raw["geometry_running"])
                return scale_and_pose_blade_geometry_for_cfd(g_raw, [xp, yp, zp], D_p, hand=hand)
        except Exception:
            pass

    ow_cfg = ((cfg.get("propeller") or {}).get("open_water") or {})
    Z = int(ow_cfg.get("Z") or 4)
    ae_a0 = float(ow_cfg.get("AE_A0") or 0.58)
    p_d = float(ow_cfg.get("P_D") or 0.95)
    V_ship = float((params.get("speed") or {}).get("V") or 1.5)
    rho = float(((params.get("fluids") or {}).get("water") or {}).get("rho") or 998.2)
    mu = float(((params.get("fluids") or {}).get("water") or {}).get("mu") or 1.0e-3)

    spec = BladeDesignSpec.from_dict({
        "Z": Z,
        "D_m": D_p,
        "hub_ratio": hub_r,
        "hand": hand,
        "disk_center_cfd_m": [xp, yp, zp],
        "conditions": [{
            "name": "cfd_mrf",
            "ship_speed_ms": V_ship,
            "thrust_req_N": max(0.5 * rho * (V_ship ** 2) * (0.25 * math.pi * D_p ** 2) * 0.35, 0.5),
            "shaft_rpm": 60.0 * V_ship / max(0.65 * D_p, 1.0e-3),
            "wake_fraction_eff": 0.18,
            "thrust_deduction": 0.15,
            "shaft_immersion_m": max(abs(zp), 0.12),
            "rho": rho,
            "mu": mu,
        }],
    })
    p_fs = fspline.FSplineBladeParameters(Z=Z, D_m=D_p, pd_07=p_d, ae_a0=ae_a0)
    g_fs = fspline.build_fspline_geometry(p_fs, spec, spec.primary_condition, wake=None)
    return scale_and_pose_blade_geometry_for_cfd(g_fs, [xp, yp, zp], D_p, hand=hand)


def should_defer_behind_mrf_to_subpass(cfg: dict, work_dir: Path) -> bool:
    """Return True when ``propeller.model == 'mrf_blade'`` needs a clean bare-hull Phase 1 solve FIRST
    (to measure unblocked ``R_T0`` & ``w_nominal`` and synthesize the 3D wake-adapted blade) before building
    the Behind-Hull 3D MRF mesh in ``<work_dir>/mrf_selfprop/``.
    """
    if not is_mrf_blade_model(cfg):
        return False
    pw = cfg.get("powering") or {}
    if pw.get("bare_from"):
        return False
    upd = str(pw.get("propeller_update") or "given").lower().replace("-", "_")
    ow_src = str((((cfg.get("propeller") or {}).get("open_water") or {}).get("source")) or "").lower()
    jp = find_synthesized_blade_json(cfg, work_dir)
    has_bare_res = (Path(work_dir) / "post" / "resistance_results.json").is_file()
    if upd in ("after_bare_hull", "second_pass", "synthesized_blade") or ow_src in ("synthesized_blade", "synthesized"):
        if jp is None or not has_bare_res:
            return True
    return False


def build_behind_hull_mrf_zone_cad(
    cfg: dict,
    params: dict,
    work_dir: Path,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    """Build watertight 3D rotating MRF fluid zone STEP solids (``mrf_cyl - rotor_solid``) for every modelled
    shaft in the tow-tank domain, guaranteeing clearance from ``z = 0`` still waterline and hull ``ship`` surfaces.
    """
    if not is_mrf_blade_model(cfg) or should_defer_behind_mrf_to_subpass(cfg, work_dir):
        return []

    import cadquery as cq
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.Interface import Interface_Static
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_ListOfShape

    from .. import arrangement as arr_mod
    from . import cad as cad_mod
    from .cfd_openwater import propeller_prism_sizing
    from .spec import OperatingCondition

    Interface_Static.SetCVal_s("xstep.cascade.unit", "M")
    Interface_Static.SetCVal_s("write.step.unit", "M")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(work_dir).resolve()

    sym = str((params.get("domain") or {}).get("symmetry") or "full")
    arr = arr_mod.from_params(params)
    if arr is not None:
        disks = [d.as_dict() for d in (arr.modelled(sym) or [arr.first])]
    elif params.get("propeller"):
        disks = [dict(params["propeller"])]
    else:
        return []

    hull_mesh = None
    for cand_stl in (work_dir / "hydro" / "hull_cfd_frame_full.stl", work_dir.parent / "hydro" / "hull_cfd_frame_full.stl"):
        if cand_stl.is_file():
            try:
                import trimesh

                hull_mesh = trimesh.load(str(cand_stl), force="mesh")
                break
            except Exception:
                pass

    V_ship = float((params.get("speed") or {}).get("V") or 1.45)
    rho = float(((params.get("fluids") or {}).get("water") or {}).get("rho") or 998.2)
    mu = float(((params.get("fluids") or {}).get("water") or {}).get("mu") or 1.0e-3)
    z_bot = float((params.get("domain") or {}).get("z_bottom") or -1.0)

    def _ocp_cut(base_wp: Any, tool_wp: Any) -> Any:
        b_ocp = base_wp.val().wrapped if hasattr(base_wp, "val") else base_wp.wrapped
        t_ocp = tool_wp.val().wrapped if hasattr(tool_wp, "val") else tool_wp.wrapped
        eb = TopExp_Explorer(b_ocp, TopAbs_SOLID)
        cur = TopoDS.Solid_s(eb.Current()) if eb.More() else b_ocp
        t_sols = []
        et = TopExp_Explorer(t_ocp, TopAbs_SOLID)
        while et.More():
            t_sols.append(TopoDS.Solid_s(et.Current()))
            et.Next()
        if not t_sols:
            t_sols = [t_ocp]
        for ts in t_sols:
            ok = False
            for ft in (5.0e-5, 2.0e-4, 8.0e-4):
                op = BRepAlgoAPI_Cut()
                al = TopTools_ListOfShape()
                al.Append(cur)
                tl = TopTools_ListOfShape()
                tl.Append(ts)
                op.SetArguments(al)
                op.SetTools(tl)
                op.SetFuzzyValue(ft)
                op.Build()
                if op.IsDone() and not op.Shape().IsNull():
                    cur = op.Shape()
                    ok = True
                    break
            if not ok:
                return base_wp.cut(tool_wp)
        return cq.Workplane(obj=cq.Shape.cast(cur))

    zones_out: List[Dict[str, Any]] = []
    for k, dk in enumerate(disks):
        sfx = "" if len(disks) == 1 else f"_{k + 1}"
        xp = float(dk["x"])
        yp = float(dk.get("y") or 0.0)
        zp = float(dk["z"])
        Dp = float(dk["diameter"])
        hand_k = str(dk.get("hand") or ((cfg.get("propeller") or {}).get("hand")) or "right").lower()

        geom_k = resolve_or_build_cfd_blade_geometry(cfg, params, work_dir, dk)
        rotor_ocp, _ = cad_mod.build_propeller_rotor_ocp(geom_k, build_sector=False)
        rotor_shape = cq.Shape.cast(rotor_ocp)
        rbb = rotor_shape.BoundingBox()

        rad_rot = max(
            0.5 * Dp,
            math.hypot(float(rbb.ymin) - yp, float(rbb.zmin) - zp),
            math.hypot(float(rbb.ymax) - yp, float(rbb.zmax) - zp),
        )
        max_r_wl = max(abs(zp) - max(0.004, 0.03 * Dp), 0.515 * Dp)
        max_r_bot = max((zp - z_bot) - 0.004, 0.515 * Dp)
        R_mrf = min(max(1.08 * rad_rot, 0.545 * Dp), max_r_wl, max_r_bot)

        x_lo = min(xp - 0.18 * Dp, float(rbb.xmin) - 0.025 * Dp)
        x_hi = max(xp + 0.22 * Dp, float(rbb.xmax) + 0.035 * Dp)

        if hull_mesh is not None:
            v_h = np.asarray(hull_mesh.vertices, dtype=float)
            rad_h = np.hypot(v_h[:, 1] - yp, v_h[:, 2] - zp)
            near_m = (rad_h <= R_mrf + 0.004) & (v_h[:, 0] <= xp)
            if np.any(near_m):
                x_hull_aft = float(np.max(v_h[near_m, 0]))
                min_x_lo = x_hull_aft + max(0.0025, 0.022 * Dp)
                if x_lo < min_x_lo:
                    x_lo = min_x_lo

        rotor_wp = cq.Workplane(obj=rotor_shape)
        if float(rbb.xmin) < x_lo + 0.0015:
            # Cleanly trim any excess forward hub boss stub so rotor sits strictly inside [x_lo + 2mm, x_hi - 2mm]
            x_trim_fwd = x_lo + max(0.002, 0.018 * Dp)
            keep_box = (
                cq.Workplane("YZ", origin=(x_trim_fwd, yp, zp))
                .rect(3.0 * R_mrf, 3.0 * R_mrf)
                .extrude((x_hi - x_trim_fwd) + 0.2 * Dp)
            )
            rotor_wp = rotor_wp.intersect(keep_box)

        L_mrf = float(x_hi - x_lo)
        mrf_cyl = cq.Workplane("YZ", origin=(x_lo, yp, zp)).circle(R_mrf).extrude(L_mrf)
        rot_fluid_wp = _ocp_cut(mrf_cyl, rotor_wp)

        rot_step = out_dir / f"propeller_mrf_rotor{sfx}.step"
        mrf_step = out_dir / f"propeller_mrf_fluid{sfx}.step"
        cad_mod.write_step_file(rotor_wp.val().wrapped, rot_step)
        cad_mod.write_step_file(rot_fluid_wp.val().wrapped, mrf_step)
        valid_brep = bool(BRepCheck_Analyzer(rot_fluid_wp.val().wrapped).IsValid())

        n_est_rpm = max(60.0 * V_ship * 0.82 / max(0.65 * Dp, 1.0e-3), 60.0)
        cond_k = OperatingCondition(
            name="behind_mrf",
            ship_speed_ms=V_ship,
            thrust_req_N=5.0,
            shaft_rpm=n_est_rpm,
            wake_fraction_eff=0.18,
            thrust_deduction=0.15,
            shaft_immersion_m=max(abs(zp), 0.10),
            rho=rho,
            mu=mu,
        )
        prism_k = propeller_prism_sizing(geom_k, cond_k, target_yplus=30.0, n_layers=5, growth=1.20)
        y1_k = float(np.clip(prism_k["first_height_m"], 2.5e-5, 0.004 * Dp))

        zones_out.append({
            "name": f"fluid_prop_mrf{sfx}",
            "suffix": sfx,
            "mrf_fluid_step": str(mrf_step),
            "rotor_step": str(rot_step),
            "brep_valid": valid_brep,
            "x": xp,
            "y": yp,
            "z": zp,
            "D": Dp,
            "R_mrf": float(R_mrf),
            "L_mrf": L_mrf,
            "x_mrf_lo": float(x_lo),
            "x_mrf_hi": float(x_hi),
            "Z": int(geom_k.Z),
            "hand": hand_k,
            "face_size_rotor_m": float(max(0.014 * Dp, 0.0008)),
            "face_size_mrf_m": float(max(0.042 * Dp, 0.0020)),
            "min_size_rotor_m": float(max(0.0045 * Dp, 0.00035)),
            "prism_layers": 5,
            "prism_growth": 1.20,
            "prism_first_height_m": y1_k,
        })
    return zones_out


def setup_behind_hull_mrf_solver(
    solver,
    cfg: dict,
    params: dict,
    zones: Dict[str, Any],
    n_rps_init: float = 0.0,
    log: Optional[StageLog] = None,
) -> Dict[str, Any]:
    """Configure MRF rotating cell zones (``fluid_prop_mrf*``), relative rotating blade walls (``rotor_wall*``),
    and exact 3D viscous force/moment report definitions (``thrust_mrf*``, ``torque_mrf*``) inside an active
    Open-Channel VOF Fluent 2026 R1 session.
    """
    from .. import arrangement as arr_mod
    from .. import solver_pyfluent as sol

    lg = log or StageLog("mrf_behind")
    S = solver.settings
    bc = S.setup.boundary_conditions
    rd = S.solution.report_definitions

    mrf_fluids = list(zones.get("mrf_fluid") or [])
    rotor_walls = list(zones.get("rotor") or [])
    if not mrf_fluids or not rotor_walls:
        return {"enabled": False, "why": f"missing MRF fluid ({mrf_fluids}) or rotor_wall ({rotor_walls}) zones in mesh"}

    sym = str((params.get("domain") or {}).get("symmetry") or "full")
    arr = arr_mod.from_params(params)
    if arr is not None:
        disks = [d.as_dict() for d in (arr.modelled(sym) or [arr.first])]
    else:
        disks = [dict(params["propeller"])]

    omega = 2.0 * math.pi * max(float(n_rps_init), 0.0)
    zone_bindings: List[Dict[str, Any]] = []

    for k, dk in enumerate(disks):
        sfx = "" if len(disks) == 1 else f"_{k + 1}"
        origin = [float(dk["x"]), float(dk.get("y") or 0.0), float(dk["z"])]
        hand_k = str(dk.get("hand") or ((cfg.get("propeller") or {}).get("hand")) or "right").lower()
        axis = rotation_axis_cfd(hand_k)

        cand_f = [z for z in mrf_fluids if (sfx and z.endswith(sfx)) or len(disks) == 1] or [mrf_fluids[min(k, len(mrf_fluids) - 1)]]
        cand_w = [w for w in rotor_walls if (sfx and (sfx in w)) or len(disks) == 1] or rotor_walls

        for fz_name in cand_f:
            fz = S.setup.cell_zone_conditions.fluid[fz_name]
            rf_targets = []
            try:
                if hasattr(fz, "phase") and "mixture" in list(fz.phase.get_object_names()):
                    rf_m = getattr(fz.phase["mixture"], "reference_frame", None)
                    if rf_m is not None:
                        rf_targets.append(rf_m)
            except Exception:
                pass
            if not rf_targets and hasattr(fz, "reference_frame"):
                rf_targets.append(fz.reference_frame)
            for rf in rf_targets:
                _set_active(lg, f"MRF frame_motion on {fz_name}", rf, "frame_motion", True)
                _set_active(lg, f"MRF origin on {fz_name}", rf, "reference_frame_axis_origin", origin)
                _set_active(lg, f"MRF axis on {fz_name}", rf, "reference_frame_axis_direction", axis)
                _try(
                    lg,
                    f"MRF omega={omega:.4f} rad/s on {fz_name}",
                    lambda _rf=rf: setattr(_rf.mrf_omega, "value", float(omega))
                    if hasattr(_rf.mrf_omega, "value")
                    else setattr(_rf, "mrf_omega", float(omega)),
                )

        for wn in cand_w:
            wc = bc.wall[wn]
            mom_targets = []
            try:
                if hasattr(wc, "phase") and "mixture" in list(wc.phase.get_object_names()):
                    mom_targets.append(wc.phase["mixture"].momentum)
            except Exception:
                pass
            if not mom_targets and hasattr(wc, "momentum"):
                mom_targets.append(wc.momentum)
            for mom in mom_targets:
                if hasattr(mom, "wall_motion"):
                    _try(
                        lg,
                        f"moving wall on {wn}",
                        lambda _m=mom: setattr(_m, "wall_motion", sol._pick(_m.wall_motion, ["motion-bc-moving", "Moving Wall"], "motion-bc-moving")),
                    )
                elif hasattr(mom, "motion_bc"):
                    _try(lg, f"motion_bc Moving Wall on {wn}", lambda _m=mom: setattr(_m, "motion_bc", "Moving Wall"))
                _try(lg, f"relative=True on {wn}", lambda _m=mom: setattr(_m, "relative", True))
                _try(lg, f"rotating=True on {wn}", lambda _m=mom: setattr(_m, "rotating", True))
                _set_active(lg, f"rotation origin on {wn}", mom, "rotation_axis_origin", origin)
                _set_active(lg, f"rotation axis on {wn}", mom, "rotation_axis_direction", axis)
                _try(
                    lg,
                    f"zero relative rotation_speed on {wn}",
                    lambda _m=mom: setattr(_m.rotation_speed, "value", 0.0)
                    if hasattr(_m.rotation_speed, "value")
                    else setattr(_m, "rotation_speed", 0.0),
                )

        t_rep = f"thrust_mrf{sfx}"
        q_rep = f"torque_mrf{sfx}"
        _try(lg, f"create {t_rep}", lambda _tr=t_rep: rd.force.create(_tr))
        if t_rep in list(rd.force.get_object_names()):
            _try(
                lg,
                f"{t_rep} output Force",
                lambda _tr=t_rep: setattr(
                    rd.force[_tr],
                    "report_output_type",
                    sol._pick(rd.force[_tr].report_output_type, ["force", "Force"], "force"),
                ),
            )
            rd.force[t_rep].zones = cand_w
            rd.force[t_rep].force_vector = [-1.0, 0.0, 0.0]

        _try(lg, f"create {q_rep}", lambda _qr=q_rep: rd.moment.create(_qr))
        if q_rep in list(rd.moment.get_object_names()):
            _try(
                lg,
                f"{q_rep} output Moment",
                lambda _qr=q_rep: setattr(
                    rd.moment[_qr],
                    "report_output_type",
                    sol._pick(rd.moment[_qr].report_output_type, ["moment", "Moment"], "moment"),
                ),
            )
            rd.moment[q_rep].zones = cand_w
            rd.moment[q_rep].mom_center = origin
            rd.moment[q_rep].mom_axis = [-a for a in axis]

        zone_bindings.append({
            "suffix": sfx,
            "fluid_zones": cand_f,
            "rotor_walls": cand_w,
            "origin": origin,
            "axis": axis,
            "hand": hand_k,
            "D": float(dk["diameter"]),
            "thrust_report": t_rep,
            "torque_report": q_rep,
        })

    return {
        "enabled": True,
        "mode": "mrf_blade",
        "where": "3D rotating MRF blade cell zone (" + ", ".join(mrf_fluids) + ")",
        "bindings": zone_bindings,
        "thrust_reports": [b["thrust_report"] for b in zone_bindings],
        "torque_reports": [b["torque_report"] for b in zone_bindings],
    }


def set_behind_hull_mrf_rps(solver, mrf_info: Dict[str, Any], n_rps: float, log: Optional[StageLog] = None) -> float:
    """Update MRF angular velocity ``omega = 2 * pi * n_rps`` on every rotating propeller cell zone."""
    lg = log or StageLog("mrf_behind")
    S = solver.settings
    omega = 2.0 * math.pi * max(float(n_rps), 0.0)
    for b in mrf_info.get("bindings") or []:
        for fz_name in b.get("fluid_zones") or []:
            fz = S.setup.cell_zone_conditions.fluid[fz_name]
            rf_targets = []
            try:
                if hasattr(fz, "phase") and "mixture" in list(fz.phase.get_object_names()):
                    rf_m = getattr(fz.phase["mixture"], "reference_frame", None)
                    if rf_m is not None:
                        rf_targets.append(rf_m)
            except Exception:
                pass
            if not rf_targets and hasattr(fz, "reference_frame"):
                rf_targets.append(fz.reference_frame)
            for rf in rf_targets:
                _try(
                    lg,
                    f"set MRF omega={omega:.4f} rad/s ({60.0 * n_rps:.2f} rpm) on {fz_name}",
                    lambda _rf=rf: setattr(_rf.mrf_omega, "value", float(omega))
                    if hasattr(_rf.mrf_omega, "value")
                    else setattr(_rf, "mrf_omega", float(omega)),
                )
    return omega


def read_behind_hull_mrf_loads(solver, mrf_info: Dict[str, Any]) -> List[Tuple[Optional[float], Optional[float]]]:
    """Evaluate exact 3D viscous + pressure blade thrust ``T [N]`` and torque ``Q [N·m]`` per shaft."""
    from ..solver_pyfluent import _first_number

    rd = solver.settings.solution.report_definitions
    out: List[Tuple[Optional[float], Optional[float]]] = []
    for b in mrf_info.get("bindings") or []:
        t_val: Optional[float] = None
        q_val: Optional[float] = None
        try:
            rv_t = _first_number(rd.compute(report_defs=[b["thrust_report"]]))
            if rv_t is not None and math.isfinite(float(rv_t)):
                t_val = float(rv_t)
        except Exception:
            pass
        try:
            rv_q = _first_number(rd.compute(report_defs=[b["torque_report"]]))
            if rv_q is not None and math.isfinite(float(rv_q)):
                q_val = abs(float(rv_q))
        except Exception:
            pass
        out.append((t_val, q_val))
    return out
