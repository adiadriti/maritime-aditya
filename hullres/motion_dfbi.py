"""
motion_dfbi.py — hull motion modes for calm-water resistance:
  * ``captive``      : fixed attitude (steady coupled pseudo-transient VOF, default)
  * ``quasi_static`` : hydrostatic sinkage/trim equilibrium updates across mesh sequence / re-pose
  * ``dfbi_2dof``    : transient URANS VOF + Fluent Six-DOF dynamic mesh (free heave z + pitch theta_y)
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

MOTION_MODES = ("captive", "quasi_static", "quasi_static_fs", "dfbi_2dof", "overset_6dof_urans")


@dataclass
class OversetAppendageSpec:
    """Option-3 architectural provision seam for 6-DOF Overset URANS with explicit 3D appendages."""

    attitude_mode: str = "overset_6dof_urans"
    appendage_mesh_mode: str = "explicit_3d_overset"
    dofs: Tuple[str, ...] = ("surge_x", "sway_y", "heave_z", "roll_x", "pitch_y", "yaw_z")
    critical_damping_ramp_s: float = 2.5
    overset_component_zones: Tuple[str, ...] = ("overset_hull", "overset_port_rudder", "overset_stbd_rudder")

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dofs"] = list(self.dofs)
        d["overset_component_zones"] = list(self.overset_component_zones)
        return d

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "OversetAppendageSpec":
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            return cls()
        return cls(
            attitude_mode=str(data.get("attitude_mode") or "overset_6dof_urans"),
            appendage_mesh_mode=str(data.get("appendage_mesh_mode") or "explicit_3d_overset"),
            dofs=tuple(data.get("dofs") or cls.dofs),
            critical_damping_ramp_s=float(data.get("critical_damping_ramp_s") or 2.5),
            overset_component_zones=tuple(data.get("overset_component_zones") or cls.overset_component_zones),
        )


def motion_mode(cfg: Optional[dict]) -> str:
    """Return normalized ``solver.motion`` ('captive' | 'quasi_static' | 'quasi_static_fs' | 'dfbi_2dof' | 'overset_6dof_urans')."""
    scfg = (cfg or {}).get("solver") or {}
    raw = str(scfg.get("motion") or scfg.get("attitude_mode") or "captive").strip().lower().replace("-", "_")
    if raw not in MOTION_MODES:
        raise ValueError(f"solver.motion must be one of {MOTION_MODES}, got {raw!r}")
    return raw


def resolve_effective_motion_mode(cfg: Optional[dict], fn_hint: Optional[float] = None) -> Tuple[str, Optional[str]]:
    """Resolve effective hull motion mode, auto-upgrading ``captive -> dfbi_2dof`` when ``waves.enabled == True``
    (unless ``solver.allow_captive_waves == True``) per ITTC 7.5-03-03-01, or when ``solver.motion == 'auto'``."""
    scfg = (cfg or {}).get("solver") or {}
    raw_str = str(scfg.get("motion") or scfg.get("attitude_mode") or "captive").strip().lower().replace("-", "_")
    wcfg = (cfg or {}).get("waves") or {}
    if raw_str == "auto":
        if bool(scfg.get("single_phase_submerged", False)):
            return "captive", "auto_selected_captive_for_single_phase_submerged"
        if bool(wcfg.get("enabled", False)) or (fn_hint is not None and float(fn_hint) >= 0.45):
            return "dfbi_2dof", "auto_selected_dfbi_2dof_for_high_fn_or_waves"
        if fn_hint is not None and float(fn_hint) >= 0.25:
            return "quasi_static_fs", "auto_selected_quasi_static_fs_for_squat"
        return "captive", None
    raw = motion_mode(cfg)
    if bool(wcfg.get("enabled", False)) and raw == "captive" and not bool(scfg.get("allow_captive_waves", False)):
        return "dfbi_2dof", "auto_upgraded_captive_to_dfbi_2dof_for_waves (ITTC 7.5-03-03-01)"
    return raw, None


def is_transient(cfg: Optional[dict]) -> bool:
    """True when the solver runs unsteady in physical time (``dfbi_2dof``, ``overset_6dof_urans``, ``waves.enabled``, or ``solver.transient``)."""
    scfg = (cfg or {}).get("solver") or {}
    wcfg = (cfg or {}).get("waves") or {}
    eff_mode, _ = resolve_effective_motion_mode(cfg)
    return bool(scfg.get("transient", False)) or bool(wcfg.get("enabled", False)) or eff_mode in ("dfbi_2dof", "overset_6dof_urans")


def quasi_static_config(cfg: dict) -> dict:
    """Return a config copy that enables a quasi-static free-sinkage/trim sequence when not already enabled."""
    c = copy.deepcopy(cfg)
    seq = c.setdefault("sequence", {})
    if not seq.get("enabled", False):
        seq["enabled"] = True
        seq["levels"] = max(2, int(seq.get("quasi_static_levels") or 2))
    seq["free_motion"] = True
    return c


def dfbi_parameters(cfg: dict, params: dict) -> Dict[str, Any]:
    """Physical time-step and 2-DOF rigid-body inertia properties for ``dfbi_2dof``."""
    from . import stability as stab_mod

    scfg = (cfg or {}).get("solver") or {}
    dcfg = scfg.get("dfbi") or {}
    hyd = params["hydrostatics"]
    L = float(hyd["LWL"])
    V = max(float(params["speed"]["V"]), 1e-6)
    rho_w = float(params["fluids"]["water"]["rho"])
    volm = float(hyd["VOLM"])
    force_factor = max(float((params.get("symmetry") or {}).get("force_factor", 2.0) or 2.0), 1.0)
    mass_kg = max(float(dcfg.get("mass_kg") or (rho_w * max(volm, 0.0) / force_factor)), 1e-6)
    B = max(float(hyd.get("BWL") or (0.15 * L)), 1e-6)
    kxx_B = float(dcfg.get("roll_gyradius_B", 0.35) or 0.35)
    kyy_L = float(dcfg.get("pitch_gyradius_L", 0.25) or 0.25)
    kzz_L = float(dcfg.get("yaw_gyradius_L", 0.25) or 0.25)
    ixx_kg_m2 = max(float(dcfg.get("ixx_kg_m2") or (mass_kg * (kxx_B * B) ** 2)), 1e-9)
    iyy_kg_m2 = max(float(dcfg.get("iyy_kg_m2") or (mass_kg * (kyy_L * L) ** 2)), 1e-9)
    izz_kg_m2 = max(float(dcfg.get("izz_kg_m2") or (mass_kg * (kzz_L * L) ** 2)), 1e-9)
    cg = stab_mod.centre_of_gravity(stab_mod.inputs(cfg), hyd, params.get("baseline_adjustment"))
    cg_cfd = [float(x) for x in stab_mod.moment_centre(cg)]
    dt_default = min(0.005 * L / V, 0.01)
    waves_on = bool(((cfg or {}).get("waves") or {}).get("enabled", False))
    if waves_on:
        from . import waves as waves_mod

        wkin = waves_mod.wave_kinematics_and_added_resistance(cfg, params, V_ms=V)
        t_enc = float(wkin.get("T_encounter_s") or 1.0)
        dt_default = min(dt_default, max(t_enc / 60.0, 1.0e-5))
    dt = float(dcfg.get("time_step") or scfg.get("time_step_size") or dt_default)
    if waves_on:
        dt = min(dt, dt_default)
    max_iter = int(dcfg.get("max_iter_per_step") or scfg.get("max_iter_per_step") or 10)
    formulation = str(dcfg.get("time_formulation") or scfg.get("time_formulation") or "unsteady-1st-order").strip().lower()
    if formulation not in ("unsteady-1st-order", "unsteady-2nd-order"):
        formulation = "unsteady-1st-order"
    return {
        "body_name": str(dcfg.get("body_name") or "hull_2dof"),
        "dofs": ["heave_z", "pitch_y"],
        "mass_kg": mass_kg,
        "ixx_kg_m2": ixx_kg_m2,
        "iyy_kg_m2": iyy_kg_m2,
        "izz_kg_m2": izz_kg_m2,
        "pitch_gyradius_L": kyy_L,
        "force_factor": force_factor,
        "cg_cfd": cg_cfd,
        "time_step_s": dt,
        "max_iter_per_step": max_iter,
        "time_formulation": formulation,
    }


def _safe(log: Callable[[str], None], desc: str, fn, *args, **kwargs):
    try:
        res = fn(*args, **kwargs)
        log(f"ok   : {desc}")
        return True if res is None else res
    except Exception as exc:
        log(f"skip : {desc} -> {exc!r}")
        return None


def configure_transient_solver(solver, cfg: dict, params: dict, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Switch Fluent to an unsteady pressure-based solver with physical time step and inner iteration cap."""
    S = solver.settings
    p = dfbi_parameters(cfg, params)
    formulation = p["time_formulation"]
    applied_time = None
    for cand in (formulation, "unsteady-1st-order", "unsteady-2nd-order"):
        if _safe(log, f"solver time {cand}", S.setup.general.solver.time.set_state, cand) is not None:
            applied_time = cand
            break
    if applied_time is None:
        if _safe(log, f"solver time attribute {formulation}", lambda: setattr(S.setup.general.solver, "time", formulation)) is not None:
            applied_time = formulation
    rc = S.solution.run_calculation
    dt = float(p["time_step_s"])
    max_it = int(p["max_iter_per_step"])
    n_steps = int(((cfg or {}).get("solver") or {}).get("iterations", 3000))
    rc_params = getattr(rc, "parameters", None)
    if rc_params is not None and hasattr(rc_params, "time_step_size"):
        _safe(log, f"transient parameters.time_step_size = {dt:g} s", lambda: setattr(rc_params, "time_step_size", dt))
        if hasattr(rc_params, "max_iter_per_time_step"):
            _safe(log, f"transient parameters.max_iter_per_time_step = {max_it}", lambda: setattr(rc_params, "max_iter_per_time_step", max_it))
        if hasattr(rc_params, "time_step_count"):
            _safe(log, f"transient parameters.time_step_count = {n_steps}", lambda: setattr(rc_params, "time_step_count", n_steps))
    else:
        tc = getattr(rc, "transient_controls", None)
        if tc is not None:
            _safe(log, f"transient time_step_size = {dt:g} s", lambda: setattr(tc, "time_step_size", dt))
            _safe(log, f"transient max_iter_per_time_step = {max_it}", lambda: setattr(tc, "max_iter_per_time_step", max_it))
            _safe(log, f"transient time_step_count = {n_steps}", lambda: setattr(tc, "time_step_count", n_steps))
        else:
            _safe(log, f"run_calculation.time_step_size = {dt:g} s", lambda: setattr(rc, "time_step_size", dt))
            _safe(log, f"run_calculation.max_iter_per_step = {max_it}", lambda: setattr(rc, "max_iter_per_step", max_it))
    return {
        "time_formulation": applied_time or formulation,
        "time_step_s": dt,
        "max_iter_per_step": max_it,
        "time_step_count": n_steps,
    }


def configure_dfbi_2dof(solver, zones: dict, params: dict, cfg: dict, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Configure transient URANS + Fluent Six-DOF 2-DOF (heave z + pitch theta_y) dynamic mesh on the hull."""
    S = solver.settings
    p = dfbi_parameters(cfg, params)
    tr = configure_transient_solver(solver, cfg, params, log=log)
    body = p["body_name"]
    ship_zones: List[str] = list(zones.get("ship") or [])

    dm = getattr(S.setup, "dynamic_mesh", None)
    dm_applied = False
    if dm is not None:
        for attr in ("is_enabled", "enabled"):
            if hasattr(dm, attr) and _safe(log, f"dynamic_mesh.{attr} = True", lambda a=attr: setattr(dm, a, True)) is not None:
                dm_applied = True
                break
        opts = getattr(dm, "options", None)
        if opts is not None:
            _safe(log, "dynamic_mesh smoothing on", lambda: setattr(opts, "smoothing", True))
            _safe(log, "dynamic_mesh remeshing on", lambda: setattr(opts, "remeshing", True))
            sdof = getattr(opts, "six_dof", None)
            if sdof is not None:
                _safe(log, "six_dof option enabled", lambda: setattr(sdof, "enabled", True) if hasattr(sdof, "enabled") else setattr(opts, "six_dof", True))

        props = getattr(dm, "six_dof_properties", None)
        if props is not None:
            def _make_prop():
                if hasattr(props, "create"):
                    try:
                        names = list(props.get_object_names() or [])
                    except Exception:
                        names = []
                    if body not in names:
                        props.create(body)
                obj = props[body]
                obj.mass = float(p["mass_kg"])
                for attr, val in (
                    ("ixx", float(p["ixx_kg_m2"])),
                    ("iyy", float(p["iyy_kg_m2"])),
                    ("izz", float(p["izz_kg_m2"])),
                    ("one_dof_translation", False),
                    ("one_dof_rotation", False),
                    ("translate_x", False),
                    ("translate_y", False),
                    ("translate_z", True),
                    ("rotate_x", False),
                    ("rotate_y", True),
                    ("rotate_z", False),
                ):
                    if hasattr(obj, attr):
                        try:
                            setattr(obj, attr, val)
                        except Exception:
                            pass
                return True

            if _safe(log, f"six_dof_properties[{body}] (m={p['mass_kg']:.4g} kg, Iyy={p['iyy_kg_m2']:.4g} kg m^2, heave z + pitch y)", _make_prop) is not None:
                dm_applied = True

        dm_zones = getattr(dm, "zones", None)
        if dm_zones is not None:
            for z in ship_zones:
                def _attach(zname=z):
                    if hasattr(dm_zones, "create"):
                        try:
                            znames = list(dm_zones.get_object_names() or [])
                        except Exception:
                            znames = []
                        if zname not in znames:
                            dm_zones.create(zname)
                    dz = dm_zones[zname]
                    dz.type = "rigid-body"
                    if hasattr(dz, "six_dof_object"):
                        dz.six_dof_object = body
                    if hasattr(dz, "six_dof_enabled"):
                        dz.six_dof_enabled = True
                    if hasattr(dz, "cg_location"):
                        dz.cg_location = list(p["cg_cfd"])
                    return True

                _safe(log, f"dynamic_mesh zone {z} -> rigid-body ({body}, CG {p['cg_cfd']})", _attach)

    if not dm_applied and hasattr(solver, "tui"):
        _safe(log, "dynamic-mesh six-dof via TUI fallback",
              lambda: solver.tui.define.dynamic_mesh.dynamic_mesh("yes", "yes", "no", "yes", "no"))

    out = {
        "enabled": True,
        "mode": "dfbi_2dof",
        **p,
        **tr,
        "ship_zones": ship_zones,
        "dynamic_mesh_configured": dm_applied,
    }
    log(f"dfbi_2dof: dt={p['time_step_s']:.4g} s, max_iter={p['max_iter_per_step']}, m={p['mass_kg']:.4g} kg, "
        f"Iyy={p['iyy_kg_m2']:.4g} kg m^2, CG={p['cg_cfd']}, DOFs={p['dofs']}")
    return out


def compute_quasi_static_fs_step(
    F_z_net_N: float,
    M_y_net_Nm: float,
    hyd: Dict[str, Any],
    *,
    current_dz_m: float = 0.0,
    current_trim_deg: float = 0.0,
    rho: float = 1026.021,
    g: float = 9.81,
    relax: float = 0.65,
    max_dz_T: float = 0.18,
    max_dtrim_deg: float = 1.5,
) -> Dict[str, float]:
    """Compute single-mesh ``quasi_static_fs`` hydrostatic-hydrodynamic sinkage ``dz`` (down +) and trim ``dtheta``
    (bow-down +) update from net vertical force ``F_z_net_N`` (up +) and pitching moment ``M_y_net_Nm`` (bow-up +)
    without CAD remeshing."""
    raw_awp = float(hyd.get("AWP") or 0.0)
    is_sub = bool(hyd.get("submerged")) or raw_awp <= 1e-9
    volm = max(float(hyd.get("VOLM") or 1.0), 1e-6)
    T_d = max(float(hyd.get("T") or 1.0), 1e-4)
    gm_l = max(float(hyd.get("GML") or hyd.get("GM_L") or hyd.get("BML") or hyd.get("KML") or (0.05 * T_d)), 1e-3)
    c_pitch = max(float(rho) * float(g) * volm * gm_l, 1e-6)

    if is_sub:
        raw_dz = 0.0
    else:
        c_heave = max(float(rho) * float(g) * raw_awp, 1e-6)
        raw_dz = -float(F_z_net_N) / c_heave
    raw_dtrim_deg = -math.degrees(float(M_y_net_Nm) / c_pitch)

    rlx = float(min(max(relax, 0.05), 1.0))
    step_dz = max(-max_dz_T * T_d, min(max_dz_T * T_d, rlx * raw_dz))
    step_trim = max(-float(max_dtrim_deg), min(float(max_dtrim_deg), rlx * raw_dtrim_deg))

    new_dz = float(current_dz_m) + step_dz
    new_trim = float(current_trim_deg) + step_trim
    th_rad = math.radians(new_trim)
    return {
        "mode": "quasi_static_fs",
        "sinkage_m": new_dz,
        "trim_deg": new_trim,
        "step_dz_m": step_dz,
        "step_trim_deg": step_trim,
        "free_surface_level_m": new_dz,
        "inflow_ux_factor": math.cos(th_rad),
        "inflow_uz_factor": -math.sin(th_rad),
        "inflow_direction": [math.cos(th_rad), 0.0, -math.sin(th_rad)],
    }


def apply_quasi_static_fs_to_open_channel(
    solver: Any,
    zones: Dict[str, Any],
    V: float,
    bottom_level: float,
    dz_m: float,
    trim_deg: float,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Shift open-channel ``free_surface_level`` and tilt inflow velocity vector on a single mesh for ``quasi_static_fs``."""
    S = solver.settings
    th_rad = math.radians(float(trim_deg))
    fs_lvl = float(dz_m)
    ux = float(V) * math.cos(th_rad)
    uz = -float(V) * math.sin(th_rad)
    updated_inlets: List[str] = []
    for z in list(zones.get("inflow") or []):
        def _upd_inlet(zname=z):
            bc = S.setup.boundary_conditions
            ztype = str((zones.get("types") or {}).get(zname) or "")
            if ztype == "velocity-inlet" or (hasattr(bc, "velocity_inlet") and zname in list(bc.velocity_inlet.get_object_names() or [])):
                inlet = bc.velocity_inlet[zname]
            else:
                inlet = bc.pressure_inlet[zname]
            mix = inlet.phase["mixture"] if hasattr(inlet, "phase") else inlet
            if hasattr(mix, "multiphase"):
                mp = mix.multiphase
                if hasattr(mp, "free_surface_level"):
                    mp.free_surface_level.value = fs_lvl
                if hasattr(mp, "ht_bottom"):
                    mp.ht_bottom.value = float(bottom_level)
                elif hasattr(mp, "bottom_level"):
                    mp.bottom_level.value = float(bottom_level)
            if abs(th_rad) > 1e-9 and hasattr(mix, "momentum"):
                if hasattr(mix.momentum, "direction_specification_method"):
                    mix.momentum.direction_specification_method = "Direction Vector"
                if hasattr(mix.momentum, "flow_direction"):
                    mix.momentum.flow_direction = [math.cos(th_rad), 0.0, -math.sin(th_rad)]
            return True

        if _safe(log, f"quasi_static_fs inlet {z} (fs_level={fs_lvl:+.4g} m, trim={trim_deg:+.4g} deg)", _upd_inlet) is not None:
            updated_inlets.append(z)
    for z in list(zones.get("outflow") or []):
        def _upd_outlet(zname=z):
            outlet = S.setup.boundary_conditions.pressure_outlet[zname]
            mix = outlet.phase["mixture"] if hasattr(outlet, "phase") else outlet
            mix.multiphase.free_surface_level.value = fs_lvl
            return True

        _safe(log, f"quasi_static_fs outlet {z} (fs_level={fs_lvl:+.4g} m)", _upd_outlet)
    return {
        "mode": "quasi_static_fs",
        "free_surface_level_m": fs_lvl,
        "trim_deg": float(trim_deg),
        "inflow_velocity_cfd": [ux, 0.0, uz],
        "updated_inlets": updated_inlets,
    }
