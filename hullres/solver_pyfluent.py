"""
solver_pyfluent.py — PyFluent solver stage (settings API, Fluent 2024 R2 … 2026 R1).

Reproduces the "Solver Setup" chapter of the Ansys Wigley workshop:

    General      pressure-based, steady, gravity (0, 0, -9.81)
    Models       energy on but frozen (needed by ideal-gas air), k-omega SST,
                 VOF implicit, sharp interface + interfacial anti-diffusion,
                 implicit body force, open channel flow, VF cutoff 1e-8,
                 primary phase air, secondary phase water
    Materials    air: ideal-gas density, mu 1.7894e-5; water-liquid: rho 998.2, mu 8.889e-4
    Inlet        pressure-inlet, open channel, group 1, secondary phase water,
                 'Free Surface Level and Velocity': level 0, V = 1.452, bottom level,
                 turbulence: intensity 4 % and length scale 3 % L
    Outlet       pressure-outlet, open channel, group 1, 'Free Surface Level' 0, bottom level,
                 backflow normal to boundary, total pressure, same turbulence
    Expressions  rho_water, u_ship, wetted_area, friction_coefficient
    Reference    area = wetted area (half hull), density, velocity, length, zone
    Reports      cd_drag (drag coefficient), cf_friction (expression), plus
                 drag force, vertical (lift) coefficient, pitch-moment coefficient,
                 wall y+ on the hull (area average, max, min)
    Methods      Coupled, pseudo-transient global time step, Green-Gauss node based,
                 modified body force weighted pressure, 2nd order upwind momentum/turb.,
                 compressive VOF, warped-face gradient correction
    Controls     pseudo-time explicit relaxation: pressure 0.7, momentum 0.3 (others default)
    Init         standard, computed from the inlet, open channel 'Flat'
    Run          automatic time scale, factor 0.1, conservative length scale,
                 convergence criterion none, 3000 iterations, autosave every 500

Everything under ``solver.advanced`` in the config (turbulence model, wall
treatment, VOF scheme, interface type, anti-diffusion, discretisation, URFs)
defaults to the workshop values above; ``solver.interface_adaption`` switches
Fluent's predefined steady VOF adaption on (refine at the interface every N
iterations).  ``retarget_speed`` changes only the speed-dependent settings of a
set-up case for the speed sweep.

Every zone name is discovered from the mesh (ship_1 / inflow_1 ... or whatever
Fluent Meshing produced), so the script is independent of the label suffixes.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import boundaries as bnd
from . import motion_dfbi
from . import progress
from .convergence import ConvergenceMonitor, ConvergenceSettings

# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
class StageLog:
    def __init__(self, tag: str):
        self.tag = tag
        self.lines: List[str] = []

    def __call__(self, msg: str):
        self.lines.append(msg)
        print(f"[{self.tag}] {msg}")


def _try(log: StageLog, desc: str, fn, *args, critical: bool = False, **kw):
    """Run fn; log failures.  Critical failures re-raise.  Returns fn's result, ``True`` when
    fn returned None (so callers can test for success) and ``None`` on failure - a numeric
    consumer must therefore reject ``bool`` results (``True`` is the integer 1)."""
    try:
        out = fn(*args, **kw)
        log(f"ok   : {desc}")
        return out if out is not None else True
    except Exception as exc:
        log(f"FAIL : {desc} -> {exc!r}")
        if critical:
            raise
        return None


def ensure_water(mats, log: StageLog) -> None:
    """The case's water material 'water-liquid', created in the case (the caller gives it its density and viscosity),
    not copied from Fluent's material database: with Fluent's window shown, 2026 R1 stops on a database copy with an
    information box ('Available material properties or methods have changed ... copied from database') and waits until
    someone clicks OK.  The database copy stays the fallback for a case that will not create a material."""
    try:
        if "water-liquid" in list(mats.fluid.get_object_names()):
            return
    except Exception:
        pass
    if _try(log, "water-liquid created in the case (no database copy: no dialog in Fluent's window)",
            lambda: mats.fluid.create(name="water-liquid")) is not None:
        try:
            if "water-liquid" in list(mats.fluid.get_object_names()):
                return
        except Exception:
            pass
    _try(log, "copy water-liquid from database", mats.database.copy_by_name, type="fluid", name="water-liquid", critical=True)


def _set_active(log: StageLog, desc: str, obj, attr: str, value, critical: bool = False):
    """Assign obj.attr = value only when Fluent reports the setting as active.  An inactive
    setting (for example the secondary phase of an open-channel pressure outlet in 2026 R1)
    is skipped and logged; Fluent would otherwise print 'api-set-var: the object is not
    active' and silently ignore the assignment."""
    try:
        child = getattr(obj, attr)
        if hasattr(child, "is_active") and not child.is_active():
            log(f"skip : {desc} (setting not active in this release / set-up)")
            return None
        setattr(obj, attr, value)
        log(f"ok   : {desc}")
        return True
    except Exception as exc:
        log(f"FAIL : {desc} -> {exc!r}")
        if critical:
            raise
        return None


def _create_named_expression(ne, log: StageLog, name: str, candidates: List[str]) -> Optional[str]:
    """Create named expression ``name`` from the first definition Fluent accepts and verify that
    it exists afterwards (Fluent silently drops an expression whose definition it rejects, which
    then surfaces much later as 'name ... is not defined' in every report that uses it)."""
    for definition in candidates:
        try:
            ne[name] = {"definition": definition}
            if name in list(ne.get_object_names()):
                # Fluent keeps an expression whose definition it cannot parse, but marks it
                # invalid: its get_value command is inactive and every report using it says
                # "name ... is not defined" (and the initialisation is refused).
                valid = True
                try:
                    gv = ne[name].get_value
                    valid = (not hasattr(gv, "is_active")) or bool(gv.is_active())
                except Exception:
                    valid = True
                if valid:
                    log(f"ok   : named expression {name} = {definition if len(definition) <= 80 else definition[:80] + '...'}")
                    return definition
            log(f"retry: named expression {name}: definition rejected: {definition[:70]}")
        except Exception as exc:
            log(f"retry: named expression {name}: {str(exc)[:120]}")
        try:
            if name in list(ne.get_object_names()):
                del ne[name]
        except Exception:
            pass
    log(f"FAIL : named expression {name} could not be created")
    return None


def _add_expression_report(rd, log: StageLog, name: str, expr_text: str, expr_name: Optional[str] = None) -> Optional[str]:
    """Create a single-valued expression report definition.

    Fluent 2026 R1 rejects a bare named-expression reference as the definition
    ("Unknown calculator button friction-coefficient"), so the full expression text is
    tried first; the object type differs between releases ('expression' /
    'single_valued_expression'), so both are tried.  Returns the object type used."""
    # 2026 R1: 'single_valued_expression' with a 'definition' child (a named-expression
    # reference or expression text); older releases: 'expression' with a 'define' child.
    kinds = [(k, key) for k, key in (("single_valued_expression", "definition"), ("expression", "define")) if hasattr(rd, k)]
    defines = ([expr_name] if expr_name else []) + ([expr_text] if expr_text != expr_name else [])
    for kind, key in kinds:
        coll = getattr(rd, kind)
        for define in defines:
            try:
                coll[name] = {key: define}
                short = define if len(define) <= 70 else define[:70] + "..."
                log(f"ok   : report {name} ({kind}.{key}) = {short}")
                return kind
            except Exception as exc:
                log(f"retry: report {name} as {kind}.{key} with {define[:40]!r}: {str(exc)[:120]}")
                try:                                   # remove a half-created object before retrying
                    if name in coll.get_object_names():
                        del coll[name]
                except Exception:
                    pass
    log(f"FAIL : report {name} could not be created")
    return None


def _allowed(obj) -> List[str]:
    try:
        return list(obj.allowed_values() or [])
    except Exception:
        return []


def _pick(obj, preferences: List[str], default: Optional[str] = None) -> Optional[str]:
    """Pick the first preference present in obj.allowed_values() (substring match allowed)."""
    allowed = _allowed(obj)
    if not allowed:
        return preferences[0] if preferences else default
    for p in preferences:
        if p in allowed:
            return p
    for p in preferences:
        for a in allowed:
            if p.lower() in a.lower():
                return a
    return default


def _by_prefix(names: List[str], prefix: str) -> List[str]:
    return [n for n in names if n.lower().startswith(prefix)]


def _first_number(x) -> Optional[float]:
    """Dig the first float out of whatever compute() returns."""
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        for v in x.values():
            r = _first_number(v)
            if r is not None:
                return r
    if isinstance(x, (list, tuple)):
        for v in x:
            r = _first_number(v)
            if r is not None:
                return r
    return None


TURBULENCE_MODELS = {
    # advanced.turbulence_model -> (viscous.model, k_omega_model | k_epsilon_model)
    "sst": ("k-omega", "sst"), "k-omega-sst": ("k-omega", "sst"), "k-omega-bsl": ("k-omega", "bsl"), "bsl": ("k-omega", "bsl"),
    "k-omega-geko": ("k-omega", "geko"), "geko": ("k-omega", "geko"), "k-omega-standard": ("k-omega", "standard"),
    "k-epsilon-realizable": ("k-epsilon", "realizable"), "realizable": ("k-epsilon", "realizable"), "k-epsilon-rng": ("k-epsilon", "rng"),
    "k-epsilon-standard": ("k-epsilon", "standard"), "spalart-allmaras": ("spalart-allmaras", None), "laminar": ("laminar", None),
}


def advanced_settings(cfg: dict) -> Dict[str, Any]:
    """The 'advanced' solver block with the Fluent/workshop defaults filled in (and the
    legacy top-level keys of older configs honoured)."""
    scfg = cfg.get("solver", {}) or {}
    adv = dict(scfg.get("advanced", {}) or {})
    legacy_turb = (scfg.get("turbulence", {}) or {}).get("model")
    defaults = {
        "turbulence_model": legacy_turb or "sst", "wall_treatment": "default", "curvature_correction": False, "production_limiter": True,
        "turbulence_damping": True, "turbulence_damping_factor": 10.0,
        "vof_formulation": "implicit", "vof_scheme": "compressive", "interface_type": "sharp", "anti_diffusion": True, "anti_diffusion_factor": 1.0,
        "vof_cutoff": scfg.get("vof_cutoff", 1e-8), "pressure_scheme": "modified-body-force-weighted", "momentum_scheme": "second-order-upwind",
        "turbulence_scheme": "second-order-upwind", "gradient_scheme": "least-squares-cell-based", "warped_face_gradient_correction": False,
        "urf_pressure": scfg.get("urf_pressure", 0.7), "urf_momentum": scfg.get("urf_momentum", 0.3),
        "urf_volume_fraction": scfg.get("urf_volume_fraction", 0.5), "urf_turbulence": None,
    }
    for k, v in defaults.items():
        if adv.get(k) is None:
            adv[k] = v
    transient = motion_dfbi.is_transient(cfg)
    if str(adv["vof_formulation"]).lower() == "explicit" and not transient:
        adv["vof_formulation"] = "implicit"          # explicit VOF needs a transient run; steady pseudo-transient keeps implicit
        adv["_note"] = "explicit VOF requested on a steady run: implicit kept"
    if str(adv["vof_scheme"]).lower() == "geo-reconstruct" and not transient:
        adv["vof_scheme"] = "compressive"
        adv["_note"] = (adv.get("_note") + "; " if adv.get("_note") else "") + "geo-reconstruct needs transient explicit VOF: compressive kept"
    return adv


def _close_session(session, tag: str = "solve") -> None:
    """Exit a Fluent session, falling back to force_exit() and unregistering from progress."""
    if session is None:
        return
    try:
        session.exit()
    except Exception as exc:
        print(f"[{tag}] Fluent session not closed cleanly: {exc}")
        try:
            getattr(session, "force_exit", lambda: None)()
        except Exception:
            pass
    finally:
        try:
            getattr(progress, "unregister_session", lambda _s: None)(session)
        except Exception:
            pass


def launch_solver(cfg: dict, cwd: Optional[Path] = None, mesh_file: Optional[str | Path] = None):
    import ansys.fluent.core as pyfluent
    from . import gpu as gpu_mod

    scfg = cfg.get("solver", {}) or {}
    ui = scfg.get("ui_mode") or ("hidden_gui" if platform.system() == "Windows" else "no_gui")
    if scfg.get("show_fluent_window"):
        ui = "gui"
    kw = dict(mode="solver", precision=str(scfg.get("precision", "double")), processor_count=int(scfg.get("processor_count", 4)),
              ui_mode=str(ui), cleanup_on_exit=True)
    if scfg.get("product_version"):
        kw["product_version"] = str(scfg["product_version"])
    if cwd is not None:
        Path(cwd).mkdir(parents=True, exist_ok=True)      # Fluent refuses to start in a folder that does not exist
        kw["cwd"] = str(cwd)
    gpu_assess = gpu_mod.assess_fluent_gpu_mode(cfg, stage="vof", mesh_file=mesh_file)
    session = gpu_mod.launch_solver_with_gpu_fallback(pyfluent, kw, gpu_assess, log=print)
    progress.register_session(session)
    return session


# --------------------------------------------------------------------------------------
# zone discovery
# --------------------------------------------------------------------------------------
ZONE_TYPE_POOLS = ("pressure_inlet", "pressure_outlet", "wall", "symmetry", "internal", "interior", "velocity_inlet", "outflow", "pressure_far_field")


def discover_zones(solver, log: StageLog, cfg: Optional[dict] = None) -> Dict[str, Any]:
    """Zone names by role, found by the label prefixes the geometry stage created.  The Fluent
    type of every zone is reconciled with ``boundaries.types`` (defaults in hullres.boundaries):
    a side or top configured as pressure-outlet stays a pressure-outlet, a ship zone is a wall,
    and only zones whose type differs from the configured one are re-typed."""
    bc = solver.settings.setup.boundary_conditions
    names: Dict[str, List[str]] = {}
    for typ in ZONE_TYPE_POOLS:
        try:
            names[typ] = list(getattr(bc, typ).get_object_names())
        except Exception:
            names[typ] = []
    all_names = sorted({n for v in names.values() for n in v})
    types = bnd.resolve_types(cfg) if cfg is not None else dict(bnd.DEFAULT_TYPES)

    def wanted(z: str) -> Optional[str]:
        return bnd.type_for_label(z, types)

    dom_side_names = set(bnd.SIDE_TO_NAME.values())

    def _is_domain_side(z: str) -> bool:
        zl = z.lower()
        return any(zl == d or zl.startswith((d + "-", d + "_", d + ":")) for d in dom_side_names)

    rotor = sorted(set(_by_prefix(all_names, "rotor_wall") + _by_prefix(all_names, "blade_wall") + _by_prefix(all_names, "prop_wall")))
    rotor_set = set(rotor)
    hull_walls = [w for w in names["wall"] if w not in rotor_set and not _is_domain_side(w) and wanted(w) == "wall"]
    ship = sorted(set(_by_prefix(all_names, "ship") + _by_prefix(all_names, "hull") + hull_walls))
    ship_set = set(ship)
    zones = {
        "inflow": _by_prefix(all_names, "inflow"),
        "outflow": _by_prefix(all_names, "outflow"),
        "ship": ship,
        "rotor": rotor,
        "mrf_interface": _by_prefix(all_names, "mrf_interface"),
        "interface": [z for z in _by_prefix(all_names, "interface") if not z.lower().startswith("mrf_interface")],
        "symmetry": [z for z in all_names if wanted(z) == "symmetry"],
        "moving_walls": [z for z in all_names if z not in ship_set and z not in rotor_set and wanted(z) == "wall"],
        "all": names,
        "types": {z: wanted(z) for z in all_names},
    }
    for z in all_names:
        w = wanted(z)
        if not w or w in ("internal", "interior"):           # fluid-fluid interface: handled by the meshing stage
            continue
        pool = names.get(w.replace("-", "_"), [])
        if z not in pool:
            _try(log, f"set_zone_type {z} -> {w}", bc.set_zone_type, zone_list=[z], new_type=w)
    try:
        zones["fluid"] = list(solver.settings.setup.cell_zone_conditions.fluid.get_object_names())
    except Exception:
        zones["fluid"] = []
    zones["mrf_fluid"] = [z for z in zones["fluid"] if any(t in z.lower() for t in ("mrf", "prop_mrf", "rotating"))]
    log(
        f"zones: inflow={zones['inflow']} outflow={zones['outflow']} ship={zones['ship']} "
        f"interface={zones['interface']} fluid={zones['fluid']}"
        + (f" mrf_fluid={zones['mrf_fluid']} rotor={zones['rotor']}" if zones["mrf_fluid"] or zones["rotor"] else "")
    )
    if not zones["inflow"] or not zones["outflow"] or not zones["ship"]:
        raise RuntimeError(f"Could not identify inflow/outflow/ship zones: {names}")
    return zones


def _check_and_scale_mesh(solver, params: dict, zones: dict, log: StageLog):
    """A mesh written by Fluent Meshing in a mm working unit may come in 1000x too large."""
    try:
        from ansys.fluent.core import SurfaceDataType, SurfaceFieldDataRequest

        import numpy as np

        req = SurfaceFieldDataRequest(surfaces=list(zones["inflow"]), data_types=[SurfaceDataType.Vertices])
        data = solver.fields.field_data.get_field_data(req)
        zs = np.concatenate([np.asarray(data[z].vertices, dtype=float)[:, 2] for z in zones["inflow"]])
        z_span = float(zs.max() - zs.min())            # the inflow is usually split into a water and an air zone
    except Exception as exc:
        log(f"mesh scale check skipped: {exc}")
        return
    expected = params["domain"]["z_top"] - params["domain"]["z_bottom"]
    ratio = z_span / expected if expected else 1.0
    log(f"inflow z-extent {z_span:.5g} m vs expected {expected:.5g} m (ratio {ratio:.4g})")
    for factor in (1000.0, 100.0, 39.3700787, 0.001):
        if abs(ratio - factor) / factor < 0.02:
            s = 1.0 / factor
            solver.settings.mesh.scale(x_scale=s, y_scale=s, z_scale=s)
            log(f"mesh scaled by {s:g} to metres")
            return


def configure_moving_walls(solver, zones: dict, V: float, log: StageLog) -> List[str]:
    """Configure non-hull walls (towing-tank floor/sides/lid) as moving walls translating at ship speed V (+x)."""
    S = solver.settings
    done: List[str] = []
    for z in zones.get("moving_walls") or []:
        try:
            w = S.setup.boundary_conditions.wall[z]
            mom = w.phase["mixture"].momentum if hasattr(w, "phase") else w.momentum
        except Exception:
            try:
                mom = S.setup.boundary_conditions.wall[z].momentum
            except Exception as exc:
                log(f"FAIL : {z}: moving wall unavailable ({exc!r})")
                continue
        _try(log, f"{z}: motion_bc 'Moving Wall'", lambda mom=mom: setattr(mom, "motion_bc", "Moving Wall"))
        if hasattr(mom, "translational"):
            _try(log, f"{z}: translational wall motion", lambda mom=mom: setattr(mom, "translational", True))

        def _set_vmag(mom=mom):
            vm = getattr(mom, "vmag", None)
            if hasattr(vm, "value"):
                vm.value = float(V)
            else:
                mom.vmag = float(V)

        def _set_comp(mom=mom):
            comp = getattr(mom, "components", None)
            if hasattr(comp, "value"):
                comp.value = [1.0, 0.0, 0.0]
            else:
                mom.components = [1.0, 0.0, 0.0]

        _try(log, f"{z}: moving wall vmag = {V:g} m/s", _set_vmag)
        _try(log, f"{z}: moving wall direction [1, 0, 0]", _set_comp)
        done.append(z)
    if done:
        log(f"moving towing-tank walls (V = {V:g} m/s, +x): {done}")
    return done


def configure_double_body_rans(
    solver,
    zones: Dict[str, Any],
    params: Dict[str, Any],
    cfg: Dict[str, Any],
    log=print,
    *,
    set_turbulence_fn=None,
) -> Dict[str, Any]:
    """Configure a steady single-phase viscous double-body RANS setup with a ``z = z_wl`` symmetry lid
    (ITTC 7.5-03-02-04 §2.6) to evaluate viscous form factor ``(1 + k) = C_T_double_body / C_FM`` at ``Fn -> 0``."""
    S = solver.settings
    fl = params["fluids"]
    rho_w, mu_w = float(fl["water"]["rho"]), float(fl["water"]["mu"])
    V = float(params["speed"]["V"])
    z_wl = float(((cfg.get("solver") or {}).get("double_body_z_wl")) or 0.0)

    mp = S.setup.models.multiphase
    if hasattr(mp, "model"):
        _try(log, "double-body: multiphase off (model='none')", lambda: setattr(mp, "model", "none"))
    elif hasattr(mp, "models"):
        _try(log, "double-body: multiphase off (models='none')", lambda: setattr(mp, "models", "none"))
    _try(log, "double-body: gravity off (Fn -> 0 lid)", lambda: setattr(S.setup.general.operating_conditions.gravity, "enable", False))
    S.setup.general.solver.time.set_state("steady")

    mats = S.setup.materials
    ensure_water(mats, log)
    water = mats.fluid["water-liquid"]
    water.density.option = "constant"
    water.density.value = rho_w
    water.viscosity.option = "constant"
    water.viscosity.value = mu_w
    for fz in list(zones.get("fluid") or []):
        _try(log, f"double-body fluid zone {fz} -> water-liquid", lambda fz=fz: setattr(S.setup.cell_zone_conditions.fluid[fz], "material", "water-liquid"))

    sym_lid_zones: List[str] = []
    for cand in list(zones.get("top") or []) + list(zones.get("free_surface_lid") or []):
        if cand in (zones.get("symmetry") or []):
            sym_lid_zones.append(cand)
            continue
        _try(
            log,
            f"double-body z={z_wl:g} lid '{cand}' -> symmetry",
            lambda cand=cand: S.setup.boundary_conditions.set_zone_type(zone_list=[cand], new_type="symmetry"),
        )
        sym_lid_zones.append(cand)

    for z in zones.get("inflow") or []:
        _try(
            log,
            f"double-body {z} -> velocity-inlet",
            lambda z=z: S.setup.boundary_conditions.set_zone_type(zone_list=[z], new_type="velocity-inlet"),
        )
        vin = S.setup.boundary_conditions.velocity_inlet[z]
        mom = getattr(vin, "momentum", vin)
        _try(
            log,
            f"double-body {z}: V = {V:g} m/s",
            lambda mom=mom: setattr(mom.velocity, "value", V) if hasattr(getattr(mom, "velocity", None), "value") else setattr(mom, "vmag", V),
        )
        if set_turbulence_fn is not None and hasattr(vin, "turbulence"):
            _try(log, f"double-body {z}: turbulence", set_turbulence_fn, vin.turbulence)

    for z in zones.get("outflow") or []:
        out = S.setup.boundary_conditions.pressure_outlet[z]
        if set_turbulence_fn is not None and hasattr(out, "turbulence"):
            _try(log, f"double-body {z}: backflow turbulence", set_turbulence_fn, out.turbulence, True)

    log(f"double-body RANS configured: single-phase water-liquid (rho={rho_w}, mu={mu_w}), V={V:g} m/s, symmetry lid at z={z_wl:g} m ({sym_lid_zones})")
    return {
        "enabled": True,
        "method": "ITTC_7.5-03-02-04_DOUBLE_BODY_RANS",
        "single_phase_material": "water-liquid",
        "z_wl_lid_m": z_wl,
        "symmetry_lid_zones": sym_lid_zones,
        "speed_m_s": V,
    }
def setup_case(cfg: dict, params: dict, mesh_file: str | Path, out_dir: str | Path, solver=None) -> Dict[str, Any]:
    """Read the mesh and apply the full workshop set-up.  Returns a manifest dict."""
    mode_motion, motion_upgrade_why = motion_dfbi.resolve_effective_motion_mode(cfg)
    if mode_motion == "overset_6dof_urans":
        raise NotImplementedError(
            "Overset 6DOF is not implemented by this Fluent adapter. "
            "Choose DFBI 2DOF explicitly to simulate heave and pitch.")
    out_dir = Path(out_dir).resolve()               # Fluent resolves relative file names against its own cwd
    out_dir.mkdir(parents=True, exist_ok=True)
    log = StageLog("solver")
    scfg = cfg["solver"]
    fl = params["fluids"]
    rho_w, mu_w = float(fl["water"]["rho"]), float(fl["water"]["mu"])
    mu_air = float(cfg["fluids"]["air"].get("viscosity", 1.7894e-5))
    g = float(params["gravity"])
    V = float(params["speed"]["V"])
    L = float(params["hydrostatics"]["LWL"])
    dom = params["domain"]
    own = solver is None
    progress.report(task="launching Fluent" if own else "setting up the case", solver_dir=str(out_dir))
    if own:
        solver = launch_solver(cfg, cwd=out_dir, mesh_file=mesh_file)
        progress.report(task="setting up the case")
    log(f"Fluent {solver.get_fluent_version()}")
    S = solver.settings

    if mesh_file:
        S.file.read_mesh(file_name=str(Path(mesh_file).resolve()))
        log(f"mesh read: {mesh_file}")
    zones = discover_zones(solver, log, cfg)
    if mesh_file:
        why = stale_mesh(mesh_file, cell_count(solver, zones, log))
        if why:
            log(f"FAIL : {why}")
            raise RuntimeError(why)
    _check_and_scale_mesh(solver, params, zones, log)
    _try(log, "mesh repair/improve check", lambda: solver.tui.mesh.repair_improve.improve_quality())
    _try(log, "mesh check", S.mesh.check)

    # ---- General ---------------------------------------------------------------------------
    raw_motion = motion_dfbi.motion_mode(cfg)
    transient = motion_dfbi.is_transient(cfg)
    S.setup.general.solver.type = "pressure-based"
    if not transient:
        S.setup.general.solver.time.set_state("steady")
    S.setup.general.operating_conditions.gravity.enable = True
    S.setup.general.operating_conditions.gravity.components = [0.0, 0.0, -g]
    if motion_upgrade_why:
        log(f"motion guard: upgraded solver.motion '{raw_motion}' -> '{mode_motion}' ({motion_upgrade_why})")
    log(f"general: pressure-based {'transient' if transient else 'steady'} (motion={mode_motion}), gravity (0,0,{-g})")

    # ---- Models ----------------------------------------------------------------------------
    adv = advanced_settings(cfg)
    if adv.get("_note"):
        log(adv["_note"])
    air_cfg = (cfg.get("fluids") or {}).get("air") or {}
    air_density_option = str(air_cfg.get("density_option", "constant") or "constant").strip().lower()
    if air_density_option == "ideal-gas":
        S.setup.models.energy.enabled = True  # required by ideal-gas air; frozen below
    else:
        _try(log, "energy equation off (constant-density air)", lambda: setattr(S.setup.models.energy, "enabled", False))
    visc = S.setup.models.viscous
    tm_key = str(adv["turbulence_model"]).lower()
    model, sub = TURBULENCE_MODELS.get(tm_key, ("k-omega", "sst"))
    visc.model = model
    if model == "k-omega" and sub:
        visc.k_omega_model = sub
    elif model == "k-epsilon" and sub:
        _try(log, f"k-epsilon variant {sub}", lambda: setattr(visc, "k_epsilon_model", sub))
    wt = str(adv.get("wall_treatment", "default")).lower()
    if wt not in ("default", "automatic", ""):
        _try(log, f"wall treatment {wt}", lambda: setattr(visc.near_wall_treatment, "wall_treatment", _pick(visc.near_wall_treatment.wall_treatment, [wt], wt)))
    cc_on = bool(adv.get("curvature_correction"))            # both ways: a case read back keeps no stale switch
    cc = visc.options.curvature_correction                     # a Group with 'enabled' in 2025 R1+, a Boolean before
    _try(log, f"curvature correction {'on' if cc_on else 'off'}",
         lambda: setattr(cc, "enabled", cc_on) if hasattr(cc, "enabled") else setattr(visc.options, "curvature_correction", cc_on))
    pl_on = adv.get("production_limiter", True) is not False
    _try(log, f"production limiter {'on' if pl_on else 'off'}", lambda: setattr(visc.options.production_limiter, "enabled", pl_on))
    ff_mode = str((((cfg.get("post") or {}).get("ittc78_extrapolation") or {}).get("form_factor_mode")) or "auto").strip().lower()
    single_phase_sub = bool((params.get("domain") or {}).get("single_phase_submerged", False)) or bool(scfg.get("single_phase_submerged", False))
    double_body_active = single_phase_sub or bool(scfg.get("double_body", False)) or (
        ff_mode == "double_body_cfd" and bool(scfg.get("double_body_prepass", False))
    )
    double_body_info: Dict[str, Any] = {"enabled": False, "form_factor_mode": ff_mode}
    mp = S.setup.models.multiphase
    if not double_body_active:
        if not hasattr(mp, "vof_parameters"):
            raise RuntimeError("This Fluent release exposes no VOF settings in the PyFluent settings API; "
                               "use Fluent 2025 R1 or newer (2026 R1 is the target it is tested with).")
        if hasattr(mp, "model"):          # 2025 R2 and newer
            mp.model = "vof"
        else:                             # 2025 R1
            mp.models = "vof"
        _try(log, "number of phases = 2", lambda: setattr(mp.number_of_phases, "number_of_eulerian_phases", 2))
        mp.vof_parameters.vof_formulation = str(adv["vof_formulation"])
        _try(log, "vof cutoff", lambda: setattr(mp.vof_parameters, "vof_cutoff", float(adv["vof_cutoff"])))
        imo = mp.vof_parameters.interface_modeling_options
        _try(log, f"interface type {adv['interface_type']}", lambda: setattr(imo, "interface_type", str(adv["interface_type"])))
        _try(log, f"interfacial anti-diffusion {adv['anti_diffusion']}", lambda: setattr(imo, "anti_diffusion", bool(adv["anti_diffusion"])))
        if adv["anti_diffusion"] and abs(float(adv.get("anti_diffusion_factor", 1.0)) - 1.0) > 1e-9:
            _try(log, "anti-diffusion factor", lambda: setattr(imo, "anti_diffusion_factor", float(adv["anti_diffusion_factor"])))
        _try(log, "implicit body force", lambda: setattr(mp.advanced_formulation, "implicit_body_force", True), critical=True)
        _try(log, "open channel flow", lambda: setattr(mp.vof_sub_models, "open_channel_flow", True), critical=True)
        if bool(adv.get("turbulence_damping", True)):
            dfac = float(adv.get("turbulence_damping_factor", 10.0) or 10.0)
            ok_td = None
            # Fluent 2026 R1: Egorov multiphase VOF turbulence damping lives under viscous.turbulence_expert.turbulence_damping
            te = getattr(visc, "turbulence_expert", None)
            td_261 = getattr(te, "turbulence_damping", None) if te is not None else None
            if td_261 is not None and hasattr(td_261, "enable_turb_damping"):
                ok_td = _set_active(log, "Egorov VOF turbulence damping on", td_261, "enable_turb_damping", True)
                if ok_td is not None:
                    _set_active(log, f"Egorov VOF turbulence damping factor {dfac:g}", td_261, "turb_damping_factor", dfac)
            # Also configure viscous.turbulence_damping when present (Fluent <= 2025 R2 and mock solver sessions)
            td = getattr(visc, "turbulence_damping", None)
            if td is not None:
                if hasattr(td, "enabled"):
                    ok_legacy = _set_active(log, "Egorov VOF turbulence damping on", td, "enabled", True)
                else:
                    ok_legacy = _set_active(log, "Egorov VOF turbulence damping on", visc, "turbulence_damping", True)
                if hasattr(td, "damping_factor"):
                    _set_active(log, f"Egorov VOF turbulence damping factor {dfac:g}", td, "damping_factor", dfac)
                ok_td = ok_td or ok_legacy
            if ok_td is None and hasattr(solver, "tui") and hasattr(solver.tui.define.models.viscous, "turbulence_damping"):
                _try(log, f"Egorov VOF turbulence damping via TUI (factor {dfac:g})",
                     lambda: solver.tui.define.models.viscous.turbulence_damping("yes", dfac))
    dfbi_info: Optional[Dict[str, Any]] = None
    if transient:
        if mode_motion == "dfbi_2dof":
            dfbi_info = motion_dfbi.configure_dfbi_2dof(solver, zones, params, cfg, log=log)
            if motion_upgrade_why:
                dfbi_info["wave_motion_guard"] = True
                dfbi_info["upgraded_from"] = raw_motion
                dfbi_info["upgrade_reason"] = motion_upgrade_why
        else:
            dfbi_info = {"enabled": False, "mode": mode_motion, **motion_dfbi.configure_transient_solver(solver, cfg, params, log=log)}
        time_state = dfbi_info.get("time_formulation", "unsteady-1st-order")
    else:
        # Enabling the VOF model switches Fluent to a transient solver (the default explicit
        # formulation needs one) and setting the implicit formulation does not switch it back:
        # without this line the pseudo-time settings are inactive and the case would run as a
        # transient time step.  Found live on Fluent 2026 R1.
        S.setup.general.solver.time.set_state("steady")
        time_state = S.setup.general.solver.time()
        if str(time_state).lower() != "steady":
            raise RuntimeError(f"solver time is {time_state!r} after the VOF set-up; the steady pseudo-transient run cannot proceed")
    log(f"models: {model}{'/' + sub if sub else ''}, VOF {adv['vof_formulation']} / {adv['interface_type']} / anti-diffusion {adv['anti_diffusion']} / implicit body force / open channel; solver time {time_state}")

    # ---- Materials -------------------------------------------------------------------------
    mats = S.setup.materials
    ensure_water(mats, log)
    water = mats.fluid["water-liquid"]
    water.density.option = "constant"
    water.density.value = rho_w
    water.viscosity.option = "constant"
    water.viscosity.value = mu_w
    air = mats.fluid["air"]
    air.density.option = air_density_option
    if air_density_option == "constant":
        air_rho = float(air_cfg.get("density", 1.225) or 1.225)
        air.density.value = air_rho
    air.viscosity.option = "constant"
    air.viscosity.value = mu_air
    log(f"materials: water rho={rho_w} mu={mu_w}; air density '{air_density_option}'"
        + (f" ({float(air_cfg.get('density', 1.225) or 1.225)} kg/m^3)" if air_density_option == "constant" else "")
        + f", mu={mu_air}")

    # ---- Phases ----------------------------------------------------------------------------
    if not double_body_active:
        phases = mp.phases
        pnames = list(phases.get_object_names())
        primary, secondary = pnames[0], pnames[1]
        if primary != "air":
            _try(log, f"rename {primary} -> air", phases.rename, old=primary, new="air")
            primary = "air"
        if secondary != "water":
            _try(log, f"rename {secondary} -> water", phases.rename, old=secondary, new="water")
            secondary = "water"
        phases["air"].material = "air"
        phases["water"].material = "water-liquid"
        log("phases: air (primary), water (secondary)")

    # ---- Boundary conditions ---------------------------------------------------------------
    tcfg = (cfg.get("solver") or {}).get("turbulence") or {}
    tspec = str(tcfg.get("specification") or "length_scale").strip().lower()
    ti = float(tcfg.get("intensity", 0.005 if tspec == "viscosity_ratio" else 0.04))
    tvr = float(tcfg.get("viscosity_ratio", 2.0) or 2.0)
    tls = float((params.get("turbulence") or {}).get("length_scale") or float(tcfg.get("length_scale_L", 0.03)) * L)
    bottom_level = scfg.get("bottom_level")
    bottom_level = float(bottom_level) if bottom_level is not None else float(dom["z_bottom"])

    def set_turbulence(turb, backflow: bool = False):
        candidates = (["backflow_turbulence_specification"] if backflow else []) + ["turbulence_specification", "turbulent_specification"]
        spec_attr = next((a for a in candidates if hasattr(turb, a)), "turbulence_specification")
        ti_attr = "backflow_turbulent_intensity" if backflow and hasattr(turb, "backflow_turbulent_intensity") else "turbulent_intensity"
        if tspec == "viscosity_ratio":
            setattr(turb, spec_attr, "Intensity and Viscosity Ratio")
            setattr(turb, ti_attr, ti)
            vr_attr = "backflow_turbulent_viscosity_ratio" if backflow and hasattr(turb, "backflow_turbulent_viscosity_ratio") else "turbulent_viscosity_ratio"
            setattr(turb, vr_attr, tvr)
        else:
            setattr(turb, spec_attr, "Intensity and Length Scale")
            setattr(turb, ti_attr, ti)
            tl_attr = "backflow_turbulent_length_scale" if backflow and hasattr(turb, "backflow_turbulent_length_scale") else "turbulent_length_scale"
            setattr(turb, tl_attr, tls)

    from . import waves as waves_mod

    wave_info: Dict[str, Any] = {"enabled": False}
    if double_body_active:
        double_body_info = configure_double_body_rans(solver, zones, params, cfg, log=log, set_turbulence_fn=set_turbulence)
        double_body_info["form_factor_mode"] = ff_mode
    elif waves_mod.settings(cfg)["enabled"]:
        wave_info = waves_mod.configure_open_channel_waves(
            solver, zones, params, cfg, bottom_level, log, set_turbulence_fn=set_turbulence,
        )
    else:
        for z in zones["inflow"]:
            inlet = S.setup.boundary_conditions.pressure_inlet[z]
            mix = inlet.phase["mixture"] if hasattr(inlet, "phase") else inlet
            _try(log, f"{z}: direction normal to boundary", lambda: setattr(mix.momentum, "direction_specification_method", "Normal to Boundary"))
            _try(log, f"{z}: turbulence", set_turbulence, mix.turbulence, critical=True)
            m = mix.multiphase
            m.open_channel = True
            _set_active(log, f"{z}: inlet group id", m, "inlet_number", 1)
            _set_active(log, f"{z}: secondary phase water", m, "phase_spec", "water")
            m.flow_spec = "Free Surface Level and Velocity"
            m.free_surface_level.value = 0.0
            m.vmag.value = V
            m.ht_bottom.value = bottom_level
            _try(log, f"{z}: density interpolation", lambda: setattr(m, "den_spec", "From Neighboring Cell"))
            log(f"{z}: pressure-inlet open channel, free surface 0, V={V}, bottom {bottom_level}")

    if not double_body_active:
        for z in zones["outflow"]:
            outlet = S.setup.boundary_conditions.pressure_outlet[z]
            mix = outlet.phase["mixture"] if hasattr(outlet, "phase") else outlet
            _try(log, f"{z}: backflow normal", lambda: setattr(mix.momentum, "backflow_dir_spec_method", "Normal to Boundary"))
            _try(log, f"{z}: backflow total pressure", lambda: setattr(mix.momentum, "backflow_pressure_spec", "Total Pressure"))
            _try(log, f"{z}: turbulence", set_turbulence, mix.turbulence, True, critical=True)
            m = mix.multiphase
            m.open_channel = True
            _set_active(log, f"{z}: outlet group id", m, "outlet_group_id", 1)
            _set_active(log, f"{z}: pressure spec 'Free Surface Level'", m, "pressure_spec_method", "Free Surface Level")  # 2026 R1+; implied earlier
            _set_active(log, f"{z}: secondary phase water", m, "phase_spec", "water")   # not active for an open-channel outlet in 2026 R1
            m.free_surface_level.value = 0.0
            m.bottom_level.value = bottom_level
            _set_active(log, f"{z}: density interpolation", m, "density_interpolation_method", "From Neighboring Cell")
            log(f"{z}: pressure-outlet open channel, free surface 0, bottom {bottom_level}")
    moving_walls = configure_moving_walls(solver, zones, V, log)
    if mode_motion == "quasi_static_fs" and not transient:
        qs_fs_cfg = scfg.get("quasi_static_fs") or {}
        dz0 = float(qs_fs_cfg.get("sinkage_m", 0.0) or 0.0)
        tr0 = float(qs_fs_cfg.get("trim_deg", 0.0) or 0.0)
        dfbi_info = motion_dfbi.apply_quasi_static_fs_to_open_channel(solver, zones, V, bottom_level, dz0, tr0, log=log)
    log(f"ship walls (no-slip): {zones['ship']}; symmetry: {zones['symmetry']}"
        + (f"; moving walls: {moving_walls}" if moving_walls else ""))

    # ---- Optional 100% Steady-State Rotating-Arm MRF (Fossen Rotary Y_r, N_r Identification) ----
    man_cfg = (cfg.get("maneuvering") or {})
    r_prime_req = float(man_cfg.get("yaw_rate_r_prime") or 0.0)
    rotating_arm_info: Dict[str, Any] = {"enabled": False, "r_prime": 0.0}
    if abs(r_prime_req) > 1e-9 and not transient:
        r_rad_s = r_prime_req * V / max(L, 1e-6)
        r_turn_cfd_y = V / r_rad_s  # Starboard turn r > 0 -> center of turn at +y_cfd = +V/r, frame omega_z_cfd = -r
        omega_cfd_z = -r_rad_s
        applied_zones: List[str] = []
        cz_fluid = S.setup.cell_zone_conditions.fluid
        for fz in list(zones.get("fluid") or []):
            if zones.get("mrf_fluid") and fz in zones["mrf_fluid"]:
                continue
            try:
                cz = cz_fluid[fz]
                ref_f = getattr(cz, "reference_frame", cz)
                if hasattr(cz, "frame_motion"):
                    cz.frame_motion = True
                elif hasattr(ref_f, "frame_motion"):
                    ref_f.frame_motion = True
                for holder in (ref_f, cz):
                    if hasattr(holder, "reference_frame_axis_origin"):
                        holder.reference_frame_axis_origin = [0.0, float(r_turn_cfd_y), 0.0]
                    if hasattr(holder, "reference_frame_axis_direction"):
                        holder.reference_frame_axis_direction = [0.0, 0.0, 1.0]
                    if hasattr(holder, "mrf_omega"):
                        try:
                            holder.mrf_omega.value = float(omega_cfd_z)
                        except Exception:
                            holder.mrf_omega = float(omega_cfd_z)
                applied_zones.append(fz)
            except Exception as exc_ra:
                log(f"WARN : steady rotating-arm MRF on {fz}: {exc_ra!r}")
        rotating_arm_info = {
            "enabled": bool(applied_zones),
            "r_prime": r_prime_req,
            "yaw_rate_rad_s": r_rad_s,
            "omega_cfd_z_rad_s": omega_cfd_z,
            "turn_origin_cfd_m": [0.0, float(r_turn_cfd_y), 0.0],
            "zones": applied_zones,
            "centrifugal_buoyancy_removed": False,
        }
        log(f"steady rotating-arm MRF: r'={r_prime_req:+.4g}, r={r_rad_s:+.5g} rad/s, R_turn={r_turn_cfd_y:+.4g} m on {applied_zones}")

    # ---- Named expressions (workshop) -------------------------------------------------------
    ne = S.setup.named_expressions
    ship_list = "[" + ",".join(f"'{z}'" for z in zones["ship"]) + "]"
    # The workshop's wetted-area expression Sum(VolumeFraction(phase='water'), ship, Weight='Area')
    # is not accepted by the Fluent 2026 R1 expression language (no spelling of a phase volume
    # fraction is: tested live), so the friction coefficient monitor is referenced to the static
    # wetted surface of the hydrostatics and the dynamic wetted area is integrated from the face
    # data in the post stage (post_pyfluent.wetted_area_from_fields).
    ref_area = float(params["reference_values"]["area"])
    expr = {
        "rho_water": [f"{rho_w} [kg/m^3]"],
        "u_ship": [f"{V} [m/s]"],
        "ref_area": [f"{ref_area} [m^2]"],
        "friction_force_x": [f"Sum(WallShearStressVector.x*FaceAreaMagnitude,{ship_list})"],
        "friction_coefficient": [f"Sum(WallShearStressVector.x*FaceAreaMagnitude,{ship_list})/(0.5*rho_water*u_ship*u_ship*ref_area)"],
    }
    created_expr: Dict[str, str] = {}
    for name, candidates in expr.items():
        definition = _create_named_expression(ne, log, name, candidates)
        if definition:
            created_expr[name] = definition
    log(f"named expressions created: {sorted(created_expr)}")

    # ---- Reference values (the static wetted surface of the hydrostatics) ------------------
    rv = S.setup.reference_values
    rv.area = ref_area
    rv.density = rho_w
    rv.velocity = V
    rv.length = L
    if zones["fluid"]:
        _try(log, f"reference zone {zones['fluid'][0]}", lambda: setattr(rv, "zone", zones["fluid"][0]))
    log(f"reference values: area {params['reference_values']['area']:.6g} ({params['reference_values'].get('area_note', 'hydrostatic WSA')}), rho {rho_w}, V {V}, L {L}")

    # ---- Report definitions ---------------------------------------------------------------
    rd = S.solution.report_definitions
    rd.drag["cd_drag"] = {"zones": zones["ship"], "force_vector": [1, 0, 0], "report_output_type": "Drag Coefficient"}
    rd.drag["rt_drag_force"] = {"zones": zones["ship"], "force_vector": [1, 0, 0], "report_output_type": "Drag Force"}
    rd.lift["cz_vertical"] = {"zones": zones["ship"], "force_vector": [0, 0, 1], "report_output_type": "Lift Coefficient"}
    # moments about the centre of gravity (config stability: LCG, KG, TCG; without a KG the point sits on
    # the still waterline at the LCG)
    from . import stability as stab_mod

    mc = stab_mod.moment_centre(stab_mod.centre_of_gravity(stab_mod.inputs(cfg), params["hydrostatics"], params.get("baseline_adjustment")))
    rd.moment["cm_pitch"] = {"zones": zones["ship"], "mom_center": mc, "mom_axis": [0, 1, 0], "report_output_type": "Moment Coefficient"}
    report_names = ["cd_drag", "rt_drag_force", "cz_vertical", "cm_pitch"]
    log(f"pitch moment about the CG at {[round(c, 5) for c in mc]} (CFD frame)")
    if params.get("symmetry", {}).get("domain") == "full":
        # a full domain (heel, drift, asymmetric flow): side force, roll and yaw about the CG as well
        def _full_domain_reports():
            rd.lift["cy_side"] = {"zones": zones["ship"], "force_vector": [0, 1, 0], "report_output_type": "Lift Coefficient"}
            rd.moment["cmx_roll"] = {"zones": zones["ship"], "mom_center": mc, "mom_axis": [1, 0, 0], "report_output_type": "Moment Coefficient"}
            rd.moment["cmz_yaw"] = {"zones": zones["ship"], "mom_center": mc, "mom_axis": [0, 0, 1], "report_output_type": "Moment Coefficient"}
            report_names.extend(["cy_side", "cmx_roll", "cmz_yaw"])
        _try(log, "side force, roll and yaw report definitions", _full_domain_reports)
    # Fluent 2026 R1 does not accept a bare named-expression reference as the report
    # definition ("Unknown calculator button"): the expression text itself is used.
    if "friction_coefficient" in created_expr and _add_expression_report(rd, log, "cf_friction", created_expr["friction_coefficient"], "friction_coefficient"):
        report_names.append("cf_friction")
    visc_expr_txt = created_expr.get("friction_force_x") or f"Sum(WallShearStressVector.x*FaceAreaMagnitude,{ship_list})"
    if _add_expression_report(rd, log, "rv_viscous_drag", visc_expr_txt, "friction_force_x" if "friction_force_x" in created_expr else None):
        report_names.append("rv_viscous_drag")
    p_expr = _create_named_expression(ne, log, "pressure_force_x", [f"{{rt_drag_force}} - friction_force_x", f"Sum(StaticPressure*Area.x,{ship_list})"])
    pres_expr_txt = p_expr or f"{{rt_drag_force}} - friction_force_x"
    if _add_expression_report(rd, log, "rp_pressure_drag", pres_expr_txt, "pressure_force_x" if p_expr else None):
        report_names.append("rp_pressure_drag")
    # wall y+ on the hull: area average and extremes, monitored with the forces
    yplus_field = "y-plus"

    def _yplus_reports():
        rd.surface["yplus_avg"] = {"report_type": "surface-areaavg", "field": yplus_field, "surface_names": zones["ship"]}
        rd.surface["yplus_max"] = {"report_type": "surface-facetmax", "field": yplus_field, "surface_names": zones["ship"]}
        rd.surface["yplus_min"] = {"report_type": "surface-facetmin", "field": yplus_field, "surface_names": zones["ship"]}
        report_names.extend(["yplus_avg", "yplus_max", "yplus_min"])
    _try(log, "y+ report definitions", _yplus_reports)

    def _vmax_report():                             # the fastest flow anywhere: a robustness check (spurious air velocities, a blow-up)
        rd.volume["v_max"] = {"report_type": "volume-max", "field": "velocity-magnitude", "cell_zones": list(zones["fluid"])}
        report_names.append("v_max")
    if zones["fluid"]:
        _try(log, "maximum velocity in the domain (report definition)", _vmax_report)
    mon = S.solution.monitor
    freq = int(scfg.get("report_frequency", 1))
    clear_report_files(out_dir, log)
    rfile = str(out_dir / "coefficients.out")
    mon.report_files["coefficients-rfile"] = {"report_defs": report_names, "file_name": rfile, "frequency": freq, "print": True}
    _try(log, "report plots", lambda: mon.report_plots.__setitem__("cd_cf-rplot", {"report_defs": [n for n in ("cd_drag", "cf_friction") if n in report_names], "frequency": freq}))
    log(f"report definitions {report_names} -> {rfile}")

    # ---- Solution methods -------------------------------------------------------------------
    meth = S.solution.methods
    meth.p_v_coupling.flow_scheme = "Coupled"
    if not transient:
        _set_pseudo_transient(solver, log)
    sd = meth.spatial_discretization
    g_scheme = _pick(sd.gradient_scheme, [str(adv["gradient_scheme"])], "green-gauss-node-based")
    _try(log, f"gradient scheme {g_scheme}" + (f" (requested {adv['gradient_scheme']})" if g_scheme != adv["gradient_scheme"] else ""),
         lambda: setattr(sd, "gradient_scheme", g_scheme))
    ds = sd.discretization_scheme
    p_scheme = _pick(ds["pressure"], [str(adv["pressure_scheme"]), "modified-body-force-weighted", "modified body force weighted", "body-force-weighted", "presto!"])
    if p_scheme != adv["pressure_scheme"]:
        log(f"note : pressure scheme '{adv['pressure_scheme']}' not offered by this release; '{p_scheme}' applied")
    ds["pressure"] = p_scheme
    applied_schemes = {"gradient": g_scheme, "pressure": p_scheme}
    mom_s, turb_s, vof_s = str(adv["momentum_scheme"]), str(adv["turbulence_scheme"]), str(adv["vof_scheme"])
    for eq, pref in (("mom", [mom_s, "second-order-upwind"]), ("k", [turb_s, "second-order-upwind"]), ("omega", [turb_s, "second-order-upwind"]),
                     ("epsilon", [turb_s, "second-order-upwind"]), ("nut", [turb_s, "second-order-upwind"]),
                     ("mp", [vof_s, "compressive"]), ("density", ["second-order-upwind"])):
        if eq in ds.get_object_names():
            chosen = _pick(ds[eq], pref)
            applied_schemes[eq] = chosen
            _try(log, f"discretization {eq} = {chosen}" + (f" (requested {pref[0]})" if chosen != pref[0] else ""),
                 lambda eq=eq, chosen=chosen: ds.__setitem__(eq, chosen))
    wf_on = bool(adv.get("warped_face_gradient_correction", True))
    _try(log, f"warped-face gradient correction {'on' if wf_on else 'off'}", lambda: setattr(meth.warped_face_gradient_correction, "enable", wf_on))
    if not transient and bool(adv.get("high_order_term_relaxation", True)):
        _try(log, "high-order term relaxation on", lambda: setattr(meth.high_order_term_relaxation, "enable", True))
    time_mode_lbl = "transient" if transient else "pseudo-transient (global)"
    log(f"methods: Coupled + {time_mode_lbl}, {adv['gradient_scheme']}, pressure '{p_scheme}', momentum {mom_s}, VOF {vof_s}")

    # ---- Controls ---------------------------------------------------------------------------
    ctl = S.solution.controls
    hit_p, hit_m, hit_v = None, None, None
    relax = None
    keys: List[str] = []
    if not transient:
        try:
            pt_fac = getattr(ctl, "pseudo_time_explicit_relaxation_factor", None)
            if pt_fac is not None and (not hasattr(pt_fac, "is_active") or pt_fac.is_active()):
                relax = pt_fac.global_dt_pseudo_relax
                keys = list(relax.get_object_names())
        except Exception as exc_pt:
            log(f"skip : pseudo-time relaxation table inactive ({exc_pt!r})")
            relax = None
            keys = []

    def set_relax(name_hints: List[str], value: float):
        if relax is None or not keys:
            return None
        for h in name_hints:                      # exact names first ('mp' must not hit 'temperature')
            for k in keys:
                if k.lower() == h:
                    relax[k] = value
                    return k
        for h in name_hints:
            for k in keys:
                if k.lower().startswith(h):
                    relax[k] = value
                    return k
        return None

    if relax is not None and keys:
        log(f"pseudo-time relaxation keys: {keys}")
        hit_p = set_relax(["pressure"], float(adv["urf_pressure"]))
        hit_m = set_relax(["mom"], float(adv["urf_momentum"]))
        hit_v = set_relax(["mp", "volume"], float(adv["urf_volume_fraction"]))
        log(f"relaxation set (pseudo-time list): pressure->{hit_p}, momentum->{hit_m}, vof->{hit_v}")
    # 2026 R1 keeps the explicit pressure / momentum (and VOF) relaxation of the coupled
    # solver under solution.controls.p_v_controls (active in both steady and transient coupled VOF)
    try:
        pv = getattr(ctl, "p_v_controls", None)
    except Exception:
        pv = None
    if pv is not None:
        if hit_p is None and hasattr(pv, "explicit_pressure_under_relaxation"):
            _set_active(log, f"explicit pressure under-relaxation {adv['urf_pressure']} (p_v_controls)", pv, "explicit_pressure_under_relaxation", float(adv["urf_pressure"]))
        if hit_m is None and hasattr(pv, "explicit_momentum_under_relaxation"):
            _set_active(log, f"explicit momentum under-relaxation {adv['urf_momentum']} (p_v_controls)", pv, "explicit_momentum_under_relaxation", float(adv["urf_momentum"]))
        if hasattr(pv, "explicit_volume_fraction_under_relaxation"):
            _set_active(log, f"explicit volume-fraction under-relaxation {adv['urf_volume_fraction']} (p_v_controls)", pv, "explicit_volume_fraction_under_relaxation", float(adv["urf_volume_fraction"]))
    if adv.get("urf_turbulence") is not None and relax is not None:
        for key in ("k", "omega", "epsilon", "nut", "turb"):
            set_relax([key], float(adv["urf_turbulence"]))
        log(f"turbulence relaxation set to {adv['urf_turbulence']}")
    if air_density_option == "ideal-gas":
        try:
            eqs = ctl.equations
            keys_eq = list(eqs.get_object_names())
            frozen = [k for k in keys_eq if k.lower() in ("energy", "temperature") or "energy" in k.lower()]
            for k in frozen:
                eqs[k] = False                             # Fluent 2026 R1 names the energy equation 'temperature'
                log(f"equation '{k}' frozen (energy solver disabled; ideal-gas air keeps its reference state)")
            if not frozen:
                log(f"WARN : no energy equation found to freeze among {keys_eq}")
        except Exception as exc:
            log(f"could not freeze energy: {exc}")
    crit = str(scfg.get("convergence_criterion", "none"))
    _try(log, f"convergence criterion '{crit}'", lambda: setattr(mon.residual.options, "criterion_type", _pick(mon.residual.options.criterion_type, [crit], crit)))
    _try(log, "residual plot on", lambda: setattr(mon.residual.options, "plot", True))

    # ---- Initialization ---------------------------------------------------------------------
    init = S.solution.initialization
    init.initialization_type = "standard"
    if zones.get("mrf_fluid"):
        _try(log, "initialization reference_frame=absolute (MRF zone)", lambda: setattr(init, "reference_frame", "absolute"))
    inlet_ztype = "velocity-inlet" if (wave_info.get("enabled") or double_body_active) else "pressure-inlet"
    _try(log, "compute defaults from inflow", init.compute_defaults, from_zone_type=inlet_ztype, from_zone_name=zones["inflow"][0])
    init_wave_label = "double-body-single-phase" if double_body_active else "flat"
    if not double_body_active:
        oc = init.open_channel_auto_init
        _try(log, "open channel init boundary", lambda: setattr(oc, "boundary_zone", zones["inflow"][0]))
        if wave_info.get("enabled"):
            ok = None
            if hasattr(oc, "open_channel_initialization_method"):
                w_init_mode = _pick(oc.open_channel_initialization_method, ["Wavy", "wavy", "Flat"], "Wavy")
                ok = _try(log, f"open channel {w_init_mode.lower()} init (method)", lambda: setattr(oc, "open_channel_initialization_method", w_init_mode))
                if ok is not None:
                    init_wave_label = w_init_mode.lower()
            elif hasattr(oc, "wavy_init"):
                ok = _try(log, "open channel wavy init (flag)", lambda: setattr(oc, "wavy_init", True))
                if ok is not None:
                    init_wave_label = "wavy"
            if ok is None:
                ok = _try(log, "open channel wavy init (TUI)", lambda: solver.tui.solve.initialize.open_channel_auto_init(zones["inflow"][0], "wavy"))
                if ok is not None:
                    init_wave_label = "wavy"
            if ok is None:
                if hasattr(oc, "open_channel_initialization_method"):
                    _try(log, "open channel flat init fallback (method)", lambda: setattr(oc, "open_channel_initialization_method", "Flat"))
                else:
                    _try(log, "open channel flat init fallback (flag)", lambda: setattr(oc, "flat_init", True))
        else:
            if hasattr(oc, "open_channel_initialization_method"):   # 2026 R1+
                ok = _try(log, "open channel flat init (method)", lambda: setattr(oc, "open_channel_initialization_method", "Flat"))
            else:                                                     # 2025 R1/R2
                ok = _try(log, "open channel flat init (flag)", lambda: setattr(oc, "flat_init", True))
            if ok is None:
                _try(log, "open channel flat init (TUI)", lambda: solver.tui.solve.initialize.open_channel_auto_init(zones["inflow"][0], "flat"))
    init.standard_initialize()
    log(f"initialized (standard, from inlet, {init_wave_label})")

    # the initialised VOF field gives the wetted area of the hull at rest: a cross-check of the
    # hydrostatics against the mesh (the reference area itself stays the static wetted surface)
    from .post_pyfluent import wetted_area_from_fields

    wa = _try(log, "wetted area from the initialised water fraction", lambda: wetted_area_from_fields(solver, zones["ship"]))
    hydro_check: Dict[str, Any] = {"wetted_area_hydrostatics": ref_area}
    if isinstance(wa, (int, float)) and not isinstance(wa, bool) and wa > 0:
        hydro_check["wetted_area_initialised"] = float(wa)
        log(f"wetted area at rest {wa:.6g} m^2 vs hydrostatics {ref_area:.6g} m^2 ({100 * (wa / ref_area - 1):+.2f} %)")
    try:
        locs = [S.setup.boundary_conditions.wall[z] for z in zones["ship"]]
        fp0 = [float(x) for x in solver.fields.reduction.pressure_force(locations=locs)]
        buoy = rho_w * g * float(params["hydrostatics"]["VOLM"]) / float(params.get("symmetry", {}).get("force_factor", 2.0))
        hydro_check.update({"pressure_force_at_rest": fp0, "buoyancy_model": buoy})
        log(f"hydrostatic check: vertical pressure force at rest {fp0[2]:.4g} N vs buoyancy of the modelled hull {buoy:.4g} N "
            f"({100 * (fp0[2] / buoy - 1):+.2f} %) - Fluent's hull force includes the buoyancy")
    except Exception as exc:
        log(f"hydrostatic check skipped: {exc}")
    why = hull_inside_meshed(zones["ship"], hydro_check.get("wetted_area_initialised"), ref_area,
                             (hydro_check.get("pressure_force_at_rest") or [None, None, None])[2], hydro_check.get("buoyancy_model"))
    if why:
        raise RuntimeError(why)

    # ---- Numerical beach before the outlet: the waves leave without coming back -------------
    if double_body_active:
        beach = {"enabled": False, "why": "double-body single-phase RANS"}
        adaption = {"enabled": False, "why": "double-body single-phase RANS"}
    else:
        try:
            beach = setup_numerical_beach(
                solver, zones, params, cfg, bottom_level, log,
                wavelength_override=wave_info.get("wavelength_m") if wave_info.get("enabled") else None,
            )
        except Exception as exc:                                   # never stops the set-up
            beach = {"enabled": False, "why": f"failed: {exc!r}"}
            log(f"numerical beach failed: {exc!r}")

        # ---- Steady interface adaption (optional): Fluent's predefined VOF criterion ------------
        adaption = setup_interface_adaption(solver, cfg, params, log)

    # ---- Run settings -----------------------------------------------------------------------
    rc = S.solution.run_calculation
    n_iter = int(scfg.get("iterations", 3000))
    if not transient:
        tsm = rc.pseudo_time_settings.time_step_method
        tsm.time_step_method = "automatic"
        _try(log, "time scale factor", lambda: setattr(tsm, "time_step_size_scale_factor", float(scfg.get("time_scale_factor", 0.1))))
        _try(log, "length scale method", lambda: setattr(tsm, "length_scale_methods", _pick(tsm.length_scale_methods, [str(scfg.get("length_scale_method", "conservative"))], "conservative")))
        if hasattr(rc, "parameters") and hasattr(rc.parameters, "iter_count"):   # 2026 R1: run_calculation.iter_count is an alias
            rc.parameters.iter_count = n_iter
        else:
            rc.iter_count = n_iter
    def _autosave():
        auto = S.solution.calculation_activity.auto_save if hasattr(S.solution.calculation_activity, "auto_save") else S.file.auto_save
        auto.data_frequency = int(scfg.get("autosave_every", 500))
        auto.root_name = str(out_dir / f"{cfg.get('project_name', 'hull')}_autosave")
        auto.retain_most_recent_files = True
        auto.max_files = 2

    _try(log, f"autosave every {scfg.get('autosave_every', 500)} iterations", _autosave)

    case_file = out_dir / f"{cfg.get('project_name', 'hull')}_setup.cas.h5"
    S.file.write(file_type="case", file_name=str(case_file))
    log(f"case written: {case_file}")
    if isinstance(beach, dict) and beach.get("enabled"):
        stored = beach_from_case(case_file)              # what Fluent holds, not what was asked of it
        if stored and stored.get("x_start_effective") is not None:
            beach["stored"] = stored
            beach["x_start_effective"] = float(stored["x_start_effective"])
            short = float(stored["length"]) < 0.95 * float(beach["length"])
            log(f"numerical beach in the case file: x {stored['x_start_effective']:.4g} .. {stored['x_end']:.4g} m, {stored['length']:.3g} m long"
                + (f"; SHORTER than the {beach['length']:.3g} m asked (Fluent's length mode {stored.get('len_spec')}, its wave length "
                   f"{stored.get('wave_len')} m x {stored.get('len_factor')})" if short else " (as asked)"))

    from . import gpu as gpu_mod

    gpu_state = getattr(solver, "_hullres_gpu", None)
    if not isinstance(gpu_state, dict):
        gpu_state = gpu_mod.assess_fluent_gpu_mode(cfg, stage="vof")

    manifest = {
        "zones": {k: v for k, v in zones.items() if k != "all"},
        "zone_types": zones["all"],
        "case_setup": str(case_file),
        "report_file": rfile,
        "report_names": report_names,
        "moment_centre": mc,
        "reference_area": ref_area,
        "schemes_applied": applied_schemes,
        "hydrostatic_check": hydro_check,
        "iterations": n_iter,
        "transcript_dir": str(out_dir) if own else None,     # Fluent writes fluent-*.trn in the folder it was launched in
        "speed": V,
        "bottom_level": bottom_level,
        "motion": mode_motion,
        "transient": transient,
        "dfbi": dfbi_info,
        "double_body": double_body_info,
        "rotating_arm_mrf": rotating_arm_info,
        "waves": wave_info,
        "gpu": gpu_state,
        "moving_walls": moving_walls,
        "symmetry": params.get("symmetry", {}).get("domain", "half"),
        "advanced": {k: v for k, v in adv.items() if not k.startswith("_")},
        "adaption": adaption,
        "numerical_beach": beach,
        "log": log.lines,
    }
    (out_dir / "solver_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["_solver"] = solver
    manifest["_own_session"] = own
    return manifest


def _set_pseudo_transient(solver, log: StageLog) -> Optional[str]:
    """Switch the coupled solver to the pseudo-transient (global time step) formulation.
    The settings object differs between releases and may be inactive; every known route is
    tried and the one that worked is returned."""
    S = solver.settings
    meth = S.solution.methods
    try:
        ptm = meth.pseudo_time_method
        if (not hasattr(ptm, "is_active")) or ptm.is_active():
            ptm.formulation.coupled_solver = "global-time-step"
            log("ok   : pseudo-transient (methods.pseudo_time_method, global time step)")
            return "settings"
        try:
            time_state = S.setup.general.solver.time()
        except Exception:
            time_state = "?"
        log(f"skip : methods.pseudo_time_method is inactive (solver time {time_state!r}; pseudo time needs a steady coupled case)")
    except Exception as exc:
        log(f"retry: methods.pseudo_time_method -> {str(exc)[:120]}")
    for desc, fn in (
        ("TUI solve/set/pseudo-time-method/formulation coupled global", lambda: solver.tui.solve.set.pseudo_time_method.formulation("1")),
        ("TUI solve/set/pseudo-transient yes", lambda: solver.tui.solve.set.pseudo_transient("yes", "yes", 1, 0.1)),
    ):
        try:
            fn()
            log(f"ok   : pseudo-transient ({desc})")
            return desc
        except Exception as exc:
            log(f"retry: {desc} -> {str(exc)[:120]}")
    log("FAIL : pseudo-transient formulation could not be set; the run would use the plain coupled steady solver")
    return None


def cell_count(solver, zones: Dict[str, Any], log: StageLog) -> Optional[int]:
    """Number of cells in the fluid zones (reduction API; mesh.size_info() only prints)."""
    try:
        fluid = zones.get("fluid") or list(solver.settings.setup.cell_zone_conditions.fluid.get_object_names())
        locs = [solver.settings.setup.cell_zone_conditions.fluid[z] for z in fluid]
        n = int(round(float(_first_number(solver.fields.reduction.count(locations=locs)) or 0)))
        if n > 0:
            return n
    except Exception as exc:
        log(f"cell count via reduction unavailable: {exc}")
    try:
        import re

        txt = solver.settings.mesh.size_info()
        if isinstance(txt, str):
            found = re.search(r"\b(\d{3,})\b", txt)
            return int(found.group(1)) if found else None
        n = _first_number(txt)
        return int(n) if n else None
    except Exception:
        return None


def clear_report_files(out_dir: Path, log: StageLog) -> None:
    """Remove the drag report files of an earlier run in this folder before a fresh solve writes its own.  Fluent does
    not write over an existing report file: it writes to a new name (coefficients_1_1.out) while the tool reads
    coefficients.out, so a re-run read the earlier run's drag (16 November: 140 N, the mean of a stopped run's first
    nine iterations, instead of 18.7 N).  A file that cannot be removed stops the run with the reason."""
    for old in [Path(out_dir) / "coefficients.out", *sorted(Path(out_dir).glob("coefficients_*.out"))]:
        try:
            old.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(f"the earlier report file {old} cannot be removed ({exc}): close the program that has it "
                               f"open and run again") from exc
        log(f"an earlier run's report file removed: {old.name}")


def stale_mesh(mesh_file, n_read) -> Optional[str]:
    """Why the mesh file just read is not the mesh the mesh stage made: the manifest beside it (mesh_manifest.json,
    naming this file) counts a different number of cells, by more than 1 %.  None when they agree or there is nothing
    to compare (no manifest, another file, a count unknown)."""
    try:
        man = json.loads((Path(mesh_file).parent / "mesh_manifest.json").read_text(encoding="utf-8"))
        if Path(str(man.get("mesh_file", ""))).resolve() != Path(mesh_file).resolve():
            return None
        made, read = int(man.get("cell_count")), int(n_read)
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    if made < 1000 or read < 1000 or abs(read - made) <= 0.01 * made:
        return None
    return (f"the mesh file {mesh_file} holds {read:,} cells but the mesh stage made {made:,}: it is not this run's "
            f"mesh (an earlier run's file in the same folder?); run the mesh stage again")


def hull_inside_meshed(ship_zones, wetted_init, wetted_ref, fz_rest, buoyancy) -> Optional[str]:
    """Why the run must not iterate, when the mesh has cells inside the hull: its walls have fluid on both sides (shadow
    zones), and at rest the initialised wetted area is more than 1.5 times the hydrostatic one or the vertical pressure
    force less than half the buoyancy.  Each a ratio of the same hull's own quantities.  None when the hull is a hole in
    the fluid, as it must be."""
    shadows = [z for z in (ship_zones or []) if str(z).endswith("-shadow")]
    if not shadows:
        return None
    bad = []
    if wetted_init and wetted_ref and float(wetted_init) > 1.5 * float(wetted_ref):
        bad.append(f"the wetted area at rest is {float(wetted_init) / float(wetted_ref):.2f} times the hydrostatic one")
    if fz_rest is not None and buoyancy and float(fz_rest) < 0.5 * float(buoyancy):
        bad.append(f"the vertical pressure force at rest is {100 * float(fz_rest) / float(buoyancy):.0f} % of the buoyancy")
    if not bad:
        return None
    return ("the mesh has cells inside the hull: its walls have fluid on both sides (" + ", ".join(shadows[:4])
            + ("…" if len(shadows) > 4 else "") + "), and " + " and ".join(bad) + ". The hull's surface is not closed for "
            "Fluent Meshing (for example two sides of the hull touching in an edge or a point, as a mirrored half hull with a "
            "knife-edge keel and a pointed stern does at their corner). The run stops before it iterates: give the hull a "
            "closed solid with some thickness where its sides meet, or run a half domain.")


def beach_extent(params: dict, cfg: dict, speed: Optional[float] = None, wavelength_override: Optional[float] = None) -> Dict[str, Any]:
    """Where the numerical beach goes (solver.numerical_beach): from x_start to the outlet x_out, damping towards +x.
    Its length is ``wavelengths`` Kelvin transverse wavelengths (2 pi V^2 / g at ``speed`` when given, else the speed
    the mesh is sized for), or peak incident wave ``wavelength_override`` when active, but at most
    ``max_share_behind_stern`` of the water between the stern and the outlet, so the stern wave and the near wake stay
    undamped.  {"enabled": False, "why": ...} when it is off or the domain is too short behind the hull for half a
    wavelength of beach."""
    bcfg = ((cfg.get("solver") or {}).get("numerical_beach") or {})
    if not bcfg.get("enabled", True):
        return {"enabled": False, "why": "switched off (solver.numerical_beach.enabled)"}
    dom, hyd = params["domain"], params.get("hydrostatics") or {}
    gr = params.get("gravity")
    g = float(gr.get("g", 9.81) if isinstance(gr, dict) else (gr or 9.81))
    sp = params.get("speed") or {}
    V = float(speed) if speed is not None else float(sp.get("sizing_speed") or sp.get("V") or 0.0)
    if V <= 0 and not (wavelength_override and float(wavelength_override) > 0):
        return {"enabled": False, "why": "no speed"}
    lam_kelvin = 2.0 * math.pi * V * V / g if V > 0 else 0.0
    x_out = float(dom["x_out"])
    feat = params.get("features") or {}
    x_stern = float(feat.get("x_stern", hyd.get("x_stern", 0.5 * float(hyd.get("LWL", 0.0)))))
    behind = x_out - x_stern
    min_wl = float(bcfg.get("min_wavelengths", 0.5))
    max_share = float(bcfg.get("max_share_behind_stern", 0.5))
    wl_fac = float(bcfg.get("wavelengths", 2.0))
    lam = lam_kelvin
    if wavelength_override is not None and float(wavelength_override) > 0:
        lam_inc = float(wavelength_override)
        cand_lam = max(lam_kelvin, lam_inc) if lam_kelvin > 0 else lam_inc
        # Use larger incident wavelength if it fits in max_share_behind_stern, else incident/Kelvin that fits
        if min(wl_fac * cand_lam, max_share * behind) >= min_wl * cand_lam:
            lam = cand_lam
        elif min(wl_fac * lam_inc, max_share * behind) >= min_wl * lam_inc:
            lam = lam_inc
    length = min(wl_fac * lam, max_share * behind)
    if length < min_wl * lam:
        return {"enabled": False, "wavelength": lam, "why": f"the domain ends {behind:.3g} m behind the stern: too short for a beach of "
                f"{min_wl:g} wavelength ({lam:.3g} m) that leaves the near wake undamped"}
    return {"enabled": True, "x_start": x_out - length, "x_end": x_out, "length": length, "wavelength": lam,
            "wavelengths": length / lam, "behind_stern": behind, "speed": V,
            "damping_type": str(bcfg.get("damping_type", "One Dimensional")), "relative": bool(bcfg.get("relative", True)),
            "linear_resistance": bcfg.get("linear_resistance"), "quadratic_resistance": bcfg.get("quadratic_resistance")}


def beach_from_case(case_file) -> Optional[Dict[str, Any]]:
    """The numerical beach as Fluent stored it in a case file (settings/Thread Variables: beach-dir-list's end xe and
    length len, the length mode, the wave length and their number): where the damping really starts.  None when the
    file has no beach or cannot be read (h5py missing)."""
    try:
        import re

        import h5py

        with h5py.File(str(case_file), "r") as f:
            raw = f["settings/Thread Variables"][()]
        txt = raw.tobytes().decode("latin1") if hasattr(raw, "tobytes") else (raw.decode("latin1") if isinstance(raw, bytes) else str(raw))
    except Exception:
        return None
    if "(numerical-beach? . #t)" not in txt:
        return {"on": False}
    m = re.search(r"\(beach-dir-list \(\(ni \. [^)]*\) \(nj \. [^)]*\) \(nk \. [^)]*\) \(xe \. ([-0-9.eE+]+)\) \(len \. ([-0-9.eE+]+)\)", txt)

    def val(k):
        mm = re.search(r"\(" + re.escape(k) + r" \. ([-0-9.eE+]+)\)", txt)
        return float(mm.group(1)) if mm else None
    out = {"on": True, "len_spec": val("beach-damp-len-spec"), "wave_len": val("beach-wave-len"), "len_factor": val("beach-len-factor"),
           "start_point": val("beach-start-point"), "end_point": val("beach-end-point")}
    sp_v, ep_v = out.get("start_point"), out.get("end_point")
    inlet_bndr = val("beach-inlet-bndr")
    if m:
        xe, ln = float(m.group(1)), float(m.group(2))
        if (
            (abs(xe) < 1e-12 and (out.get("wave_len") or 0.0) == 0.0)
            or (inlet_bndr == 0.0 and sp_v is not None and ep_v is not None and ep_v > sp_v and (out.get("wave_len") or 0.0) == 0.0)
        ) and sp_v is not None and ep_v is not None and ep_v > sp_v:
            out.update(x_end=float(ep_v), length=float(ep_v - sp_v), x_start_effective=float(sp_v))
        else:
            out.update(x_end=xe, length=ln, x_start_effective=xe - ln)
    elif sp_v is not None and ep_v is not None and ep_v > sp_v:
        out.update(x_end=float(ep_v), length=float(ep_v - sp_v), x_start_effective=float(sp_v))
    return out


def setup_numerical_beach(solver, zones: dict, params: dict, cfg: dict, bottom_level: float, log: StageLog,
                          speed: Optional[float] = None, wavelength_override: Optional[float] = None) -> Dict[str, Any]:
    """Fluent's numerical beach on every fluid zone (cell_zone_conditions.fluid[z].multiphase, 2026 R1 names): the
    waves are damped over the last part of the domain before the outlet, so they leave without coming back.  The
    damping acts on the vertical velocity (``One Dimensional``) relative to the open-channel inflow, so the current
    through the domain is not slowed.  Failures are logged; the run goes on without a beach (the result says so)."""
    ext = beach_extent(params, cfg, speed=speed, wavelength_override=wavelength_override)
    if not ext.get("enabled"):
        log(f"numerical beach: none ({ext.get('why')})")
        return ext
    S = solver.settings
    done = []
    mrf_skip = set(zones.get("mrf_fluid") or [])
    for z in [zf for zf in (zones.get("fluid") or []) if zf not in mrf_skip]:
        mp, where = None, ""
        try:
            fz = S.setup.cell_zone_conditions.fluid[z]
        except Exception as exc:
            log(f"FAIL : numerical beach on {z}: no cell zone ({exc!r})")
            continue
        # where Fluent offers the beach: on the zone's mixture phase in a VOF case (live, 2026 R1: the zone-level group is
        # inactive there), else on the zone itself
        for label, get in (("mixture phase", lambda: fz.phase["mixture"].multiphase), ("zone", lambda: fz.multiphase)):
            try:
                cand = get()
                if not hasattr(cand, "numerical_beach"):
                    continue
                nb = getattr(cand, "numerical_beach")
                if not hasattr(nb, "is_active") or nb.is_active():
                    mp, where = cand, label
                    break
            except Exception:
                continue
        if mp is None:
            log(f"FAIL : numerical beach on {z}: Fluent offers it neither on the mixture phase nor on the zone (inactive)")
            continue
        log(f"ok   : {z}: the beach's settings on the {where}")

        # Fluent 2026 R1 validates beach_start_point < beach_end_point on every individual SetVar call:
        # setting numerical_beach=True while both start and end are 0.0 prints repeated errors.
        # When PyFluent's Group.set_state() is available, apply the complete beach state atomically!
        atomic_applied = False
        if callable(getattr(mp, "set_state", None)):
            atomic_state: Dict[str, Any] = {
                "numerical_beach": True,
                "beach_id": 1,
                "beach_multi_dir": False,
                "beach_damp_type": str(ext["damping_type"]),
                "beach_inlet_bndr": "none",
                "beach_dir_ni": 1.0,
                "beach_dir_nj": 0.0,
                "beach_dir_nk": 0.0,
                "beach_end_point": float(ext["x_end"]),
                "beach_start_point": float(ext["x_start"]),
                "beach_damp_relative": bool(ext["relative"]),
            }
            try:
                dls = getattr(mp, "beach_damp_len_spec", None)
                if dls is not None and (not hasattr(dls, "is_active") or dls.is_active()):
                    atomic_state["beach_damp_len_spec"] = "End and Start Points"
            except Exception:
                pass
            if ext.get("linear_resistance") is not None:
                atomic_state["beach_damp_resist_lin"] = float(ext["linear_resistance"])
            if ext.get("quadratic_resistance") is not None:
                atomic_state["beach_damp_resist"] = float(ext["quadratic_resistance"])
            try:
                mp.set_state(atomic_state)
                atomic_applied = True
                log(f"ok   : {z}: numerical beach atomic state applied (x {ext['x_start']:.4g} .. {ext['x_end']:.4g} m)")
                _set_active(log, f"{z}: beach free surface 0", mp, "beach_fs_level", 0.0)
                _set_active(log, f"{z}: beach bottom {bottom_level:g}", mp, "beach_bottom_level", float(bottom_level))
            except Exception as exc_atomic:
                log(f"retry: {z}: atomic beach set_state -> {exc_atomic!r}")

        if not atomic_applied:
            if _set_active(log, f"{z}: numerical beach on", mp, "numerical_beach", True) is None:
                continue
            _set_active(log, f"{z}: beach group 1", mp, "beach_id", 1)
            _set_active(log, f"{z}: beach in one direction", mp, "beach_multi_dir", False)
            _set_active(log, f"{z}: beach damping {ext['damping_type']}", mp, "beach_damp_type", ext["damping_type"])
            for a, val_d in (("beach_dir_ni", 1.0), ("beach_dir_nj", 0.0), ("beach_dir_nk", 0.0)):
                _set_active(log, f"{z}: beach direction {a[-2:]} {val_d:g}", mp, a, val_d)
            inlet = (zones.get("inflow") or [None])[0]
            fs_ok = _set_active(log, f"{z}: beach free surface 0", mp, "beach_fs_level", 0.0)
            _set_active(log, f"{z}: beach bottom {bottom_level:g}", mp, "beach_bottom_level", float(bottom_level))
            if fs_ok is None and inlet:
                _set_active(log, f"{z}: beach levels from {inlet} (fallback)", mp, "beach_inlet_bndr", inlet)
            _set_active(log, f"{z}: beach from start and end points", mp, "beach_damp_len_spec", "End and Start Points")
            # Set beach_end_point BEFORE beach_start_point so start <= end always holds
            _set_active(log, f"{z}: beach end x {ext['x_end']:.4g} m", mp, "beach_end_point", float(ext["x_end"]))

            def _start():
                sp = mp.beach_start_point
                if hasattr(sp, "value"):
                    sp.value = float(ext["x_start"])
                else:
                    mp.beach_start_point = float(ext["x_start"])
            _try(log, f"{z}: beach start x {ext['x_start']:.4g} m", _start)
            _set_active(log, f"{z}: beach wave length {ext['wavelength']:.4g} m", mp, "beach_wave_len", float(ext["wavelength"]))
            _set_active(log, f"{z}: beach length {ext['wavelengths']:.3g} wave lengths", mp, "beach_len_factor", float(ext["wavelengths"]))
            _set_active(log, f"{z}: beach damping relative to the inflow", mp, "beach_damp_relative", bool(ext["relative"]))
            if ext.get("linear_resistance") is not None:
                _set_active(log, f"{z}: beach linear resistance", mp, "beach_damp_resist_lin", float(ext["linear_resistance"]))
            if ext.get("quadratic_resistance") is not None:
                _set_active(log, f"{z}: beach quadratic resistance", mp, "beach_damp_resist", float(ext["quadratic_resistance"]))
        done.append(z)
    ext["zones"] = done
    if not done:
        ext["enabled"] = False
        ext["why"] = "Fluent did not take the beach settings (see the set-up log)"
    log(f"numerical beach: {'x ' + format(ext['x_start'], '.4g') + ' .. ' + format(ext['x_end'], '.4g') + ' m (' + format(ext['wavelengths'], '.2g') + ' wavelengths) on ' + ', '.join(done) if done else 'none: ' + ext['why']}")
    return ext


def setup_interface_adaption(solver, cfg: dict, params: dict, log: StageLog) -> Dict[str, Any]:
    """Steady dynamic adaption at the air/water interface (Fluent predefined VOF criterion:
    refine cells cut by the interface, coarsen the rest), every N iterations.  Returns the
    settings that were applied (``enabled`` False when the option is off)."""
    ia = (cfg.get("solver", {}) or {}).get("interface_adaption", {}) or {}
    out: Dict[str, Any] = {"enabled": bool(ia.get("enabled", False))}
    if not out["enabled"]:
        return out
    S = solver.settings
    h1 = float(params["mesh_sizes"]["prism_first_height"])
    min_len = float(ia.get("min_cell_length") or 0.5 * h1)
    freq = int(ia.get("frequency", 100))
    level = int(ia.get("max_level", 2))
    ad = S.mesh.adapt
    ok = _try(log, f"predefined VOF adaption criterion (min cell length {min_len:.4g} m)", lambda: ad.predefined_criteria.multiphase.vof(minimum_cell_length_scale=min_len))
    if ok is None:
        log("interface adaption not available in this release: continuing without it")
        out.update({"enabled": False, "error": "predefined VOF criterion unavailable"})
        return out
    _try(log, "adaption method puma", lambda: setattr(ad.set, "adaption_method", _pick(ad.set.adaption_method, ["puma", "hanging-node"], "puma")))
    _try(log, f"dynamic adaption on, every {freq} iterations", lambda: ad.set.dynamic_adaption(enable=True), critical=True)   # a Command, not a setting
    _try(log, "dynamic adaption frequency", lambda: setattr(ad.set, "dynamic_adaption_frequency", freq))
    _try(log, f"maximum refinement level {level}", lambda: setattr(ad.set, "maximum_refinement_level", level))
    _try(log, "minimum edge length", lambda: setattr(ad.set, "minimum_edge_length", min_len))
    if ia.get("max_cell_count"):
        _try(log, "maximum cell count", lambda: setattr(ad.set, "maximum_cell_count", int(ia["max_cell_count"])))
    out.update({"frequency": freq, "max_level": level, "min_cell_length": min_len, "stop_after_iteration": ia.get("stop_after_iteration")})
    log(f"interface adaption: predefined VOF criterion, every {freq} it, max level {level}, min edge {min_len:.4g} m")
    return out


def retarget_speed(cfg: dict, params: dict, manifest: Dict[str, Any], out_dir: str | Path, warm: bool = False) -> Dict[str, Any]:
    """Change only what depends on the ship speed in an already set-up case (speed sweep):
    inlet velocity, u_ship expression, reference velocity, report file, autosave root;
    then re-initialise (open channel, flat) so the next point starts clean, or with ``warm`` keep the field of the
    speed before as the start of this one (Fluent's iteration count then goes on)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    solver = manifest["_solver"]
    S = solver.settings
    log = StageLog("solver")
    V = float(params["speed"]["V"])
    zones = manifest["zones"]
    ad = manifest.get("adaption") or {}
    progress.report(task=f"re-targeting the case to {V:.4g} m/s", solver_dir=str(out_dir))
    for k in ("divergence_retries", "diverged", "retry_failed", "stopped", "stopped_before_first_block", "_report_parts"):
        manifest.pop(k, None)
    scfg = (cfg.get("solver") or {})
    if not manifest.get("transient"):
        tsf0 = float(scfg.get("time_scale_factor", 0.1))
        _try(log, f"reset time scale factor to {tsf0:g}",
             lambda: setattr(S.solution.run_calculation.pseudo_time_settings.time_step_method, "time_step_size_scale_factor", tsf0))
    else:
        tr_info = motion_dfbi.configure_transient_solver(solver, cfg, params, log=log)
        if isinstance(manifest.get("dfbi"), dict):
            manifest["dfbi"].update(tr_info)
    if ad.get("enabled") and ad.get("stop_after_iteration"):
        _try(log, "dynamic adaption re-enabled for the next speed", lambda: S.mesh.adapt.set.dynamic_adaption(enable=True))
    from . import waves as waves_mod

    bottom_level = scfg.get("bottom_level")
    bottom_level = float(bottom_level) if bottom_level is not None else float(manifest.get("bottom_level", params["domain"]["z_bottom"]))
    waves_retarget = waves_mod.settings(cfg)["enabled"] or bool((manifest.get("waves") or {}).get("enabled"))
    if waves_retarget:
        manifest["waves"] = waves_mod.configure_open_channel_waves(solver, zones, params, cfg, bottom_level, log)
    else:
        for z in zones["inflow"]:
            inlet = S.setup.boundary_conditions.pressure_inlet[z]
            mix = inlet.phase["mixture"] if hasattr(inlet, "phase") else inlet
            mix.multiphase.vmag.value = V
    configure_moving_walls(solver, zones, V, log)
    S.setup.named_expressions["u_ship"] = {"definition": f"{V} [m/s]"}
    S.setup.reference_values.velocity = V
    try:
        wl_ov = (manifest.get("waves") or {}).get("wavelength_m") if waves_retarget else None
        manifest["numerical_beach"] = setup_numerical_beach(solver, zones, params, cfg, bottom_level, log, speed=V, wavelength_override=wl_ov)
    except Exception as exc:
        log(f"numerical beach re-target failed: {exc!r}")
    clear_report_files(out_dir, log)
    rfile = str(out_dir / "coefficients.out")
    _try(log, "report file re-targeted", lambda: setattr(S.solution.monitor.report_files["coefficients-rfile"], "file_name", rfile), critical=True)
    if not warm:
        init = S.solution.initialization
        inlet_ztype_rt = "velocity-inlet" if waves_retarget else "pressure-inlet"
        _try(log, "compute defaults from inflow", init.compute_defaults, from_zone_type=inlet_ztype_rt, from_zone_name=zones["inflow"][0])
        init.standard_initialize()

    def _autosave():
        auto = S.solution.calculation_activity.auto_save if hasattr(S.solution.calculation_activity, "auto_save") else S.file.auto_save
        auto.root_name = str(out_dir / f"{cfg.get('project_name', 'hull')}_autosave")
    _try(log, "autosave root", _autosave)
    case_file = out_dir / f"{cfg.get('project_name', 'hull')}_setup.cas.h5"
    _try(log, "case written", lambda: S.file.write(file_type="case", file_name=str(case_file)))
    log(f"re-targeted to V = {V} m/s (Fn {params['speed']['Fn']:.4f}); " + ("starts from the solution of the speed before" if warm else "initialised again"))
    manifest.update({"speed": V, "report_file": rfile, "case_setup": str(case_file), "log": manifest.get("log", []) + log.lines})
    (out_dir / "solver_manifest.json").write_text(json.dumps({k: v for k, v in manifest.items() if not k.startswith("_")}, indent=2), encoding="utf-8")
    return manifest


def _children(obj) -> str:
    """What a settings object offers (for a log line when a call on it fails)."""
    names = []
    for attr in ("child_names", "command_names", "argument_names"):
        try:
            names += [str(n) for n in (getattr(obj, attr, None) or [])]
        except Exception:
            pass
    return ", ".join(names) or "nothing listed"


def write_interpolation(solver, path: str | Path, cell_zones: List[str], log: StageLog) -> Optional[str]:
    """Write the solution of the fluid zones for interpolation onto another mesh (``file.interpolate.write_data``,
    every field Fluent offers).  Returns the file written, or None (the reason is logged, with what the settings
    object offers, so that a release with another layout shows it)."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    ip = solver.settings.file.interpolate
    fields = None
    try:
        fields = [str(f) for f in ip.write_data.fields.allowed_values()]
    except Exception as exc:
        log(f"note : the fields Fluent can interpolate were not listed ({type(exc).__name__}: {exc}); it is asked for its default")
    kw: Dict[str, Any] = {"file_name": str(path), "cell_zones": list(cell_zones), "binary_format": True}
    if fields:
        kw["fields"] = fields
    try:
        ip.write_data(**kw)
    except Exception as exc:
        log(f"the solution could not be written for interpolation ({type(exc).__name__}: {exc}); file.interpolate offers: {_children(ip)}")
        return None
    found = path if path.exists() else next(iter(sorted(path.parent.glob(path.name + "*"))), None)
    if found is None:
        log(f"Fluent wrote no interpolation file at {path}")
        return None
    log(f"solution written for interpolation: {found.name}" + (f" ({len(fields)} fields)" if fields else ""))
    return str(found)


def read_interpolation(solver, path: str | Path, cell_zones: List[str], log: StageLog) -> bool:
    """Read and interpolate the solution of another mesh onto this case (after its initialisation); False when it
    could not be read (the case then starts from its own initialisation, which is said)."""
    ip = solver.settings.file.interpolate
    try:
        ip.read_data(file_name=str(Path(path).resolve()), cell_zones=list(cell_zones))
    except Exception as exc:
        log(f"the previous level's solution could not be interpolated ({type(exc).__name__}: {exc}); this level starts from the flat "
            f"initialisation; file.interpolate offers: {_children(ip)}")
        return False
    log(f"started from the previous level's solution ({Path(path).name}, interpolated onto this mesh)")
    return True


def run_case(cfg: dict, manifest: Dict[str, Any], out_dir: str | Path, iterations: Optional[int] = None, should_stop=None,
             seed: Optional[Dict[str, Any]] = None, interpolated_start: bool = False, between_blocks=None,
             final_name: Optional[str] = None) -> Dict[str, Any]:
    """Iterate and write case+data.

    ``seed`` is given by :func:`continue_case`: ``{"before": iterations already in the state that was read,
    "history": the parsed transcript of those iterations}``.  The convergence marks then look at the whole
    history, the progress counts from ``before``, and the state the continuation started from is kept until
    the new case+data are on disk.

    The iterations run in blocks of ``solver.stop_check_every`` (default 20); between blocks
    ``should_stop()`` is polled.  It returns nothing to carry on, ``"save"`` to stop now and
    keep the current state (case+data are written and the caller post-processes it), or
    ``"discard"`` to stop now and write nothing (``manifest["stopped"]`` tells the caller).
    Any other value ("stage": stop after the stage) lets the solve finish.  The GUI, and the
    command line when its ``stop.request`` asks it (a study's designs run at once), also ask
    Fluent to interrupt the running block (``progress.interrupt_sessions``), so a stop takes
    effect within an iteration where the release supports it, and within a block otherwise.
    With interface adaption and ``stop_after_iteration`` set, the mesh is frozen after that
    many iterations and the rest runs on the final mesh.  The transcript is parsed while the
    solver runs: iteration, residuals and monitors reach :mod:`hullres.progress`.

    A solve that blows up (:meth:`ConvergenceMonitor.diverged`) is not given up at once: at every block end whose
    state is healthy (:meth:`ConvergenceMonitor.healthy`) the data are saved, the last two such states are kept, and
    after a blow-up the solve goes back to the older of them and carries on with the pseudo time-scale factor halved
    (``solver.divergence_retry``: ``enabled``, ``max_retries`` 2, ``factor`` 0.5).  The iteration count of the solve
    stays as it was; the iterations the retry replaced leave every history.  Not with interface adaption (the mesh
    changes as it runs).  When the retries are used up, or none is possible, the solve stops as before."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    from . import recovery

    journal = recovery.writer_for(out_dir, cfg, manifest) if between_blocks is None else None
    solver = manifest["_solver"]
    log = StageLog("solver")
    n = int(iterations or manifest["iterations"])
    t0 = time.time()
    before = int((seed or {}).get("before") or 0)          # iterations of the state a continuation started from
    # the progress bar: a continuation counts the whole solve, a speed started from the one before only its own iterations
    shown = 0 if (seed or {}).get("warm") else before
    ad = manifest.get("adaption") or {}
    stop = ad.get("stop_after_iteration") if ad.get("enabled") else None
    freeze_at = int(stop) - before if stop and 0 < int(stop) - before < n else None
    block = max(1, int((cfg.get("solver") or {}).get("stop_check_every", 20) or 20))
    rc = solver.settings.solution.run_calculation
    scfg = cfg.get("solver") or {}
    rcfg = scfg.get("divergence_retry") or {}
    retry_on = (
        bool(rcfg.get("enabled", True))
        and bool(scfg.get("divergence_check", True))
        and not ad.get("enabled")
        and not bool(manifest.get("transient"))
    )
    max_retries = max(0, int(rcfg.get("max_retries", 2) or 0))
    shrink = float(rcfg.get("factor", 0.5) or 0.5)
    shrink = shrink if 0.0 < shrink < 1.0 else 0.5
    snap_dir = out_dir / "rollback"                        # the states kept for a retry; removed when the solve ends
    snaps: List[Dict[str, Any]] = []                       # oldest first, at most two
    snap_state = {"failed": False, "said": False}
    retries: List[Dict[str, Any]] = []                     # this call's retries (a continuation adds to the solve's)
    earlier_retries = list(manifest.get("divergence_retries") or [])
    # the two convergence marks (numerical: residuals; engineering: steady drag coefficient) and
    # the stop policy the engineer chose (none = the full iteration count)
    conv = ConvergenceMonitor(ConvergenceSettings.from_config(cfg))
    if interpolated_start:                                 # Fluent scales the residuals by those of an already good field
        conv.residual_divergence = False
        log("started from an interpolated solution: the blow-up check watches for not-a-number values and a runaway drag, "
            "not the size of the scaled residuals")
    hist = (seed or {}).get("history") or {}
    if hist.get("iteration"):                              # a continuation: the marks judge the whole history
        conv.feed_history(hist["iteration"], hist.get("residuals") or {}, hist.get("monitors") or {})
    seen = {"first": None, "last": None}                  # iteration numbers Fluent printed (absolute)
    from .histories import WallClock

    clock = WallClock(out_dir, before)                    # the wall time at every iteration (wall_time.csv, for the charts)

    def _on_record(rec):
        if seen["first"] is None:
            # a continuation: Fluent prints the last saved iteration again before the first new one
            seen["first"] = int(rec["iteration"]) - (0 if before and int(rec["iteration"]) <= before else 1)
        seen["last"] = int(rec["iteration"])
        clock.record(seen["last"])
        progress.report(convergence=conv.feed(rec))

    def _keep_state() -> None:
        """Save the data of this healthy block end into the older of two slots (a failed save leaves the solve alone)."""
        it_abs = seen["last"] if seen["last"] is not None else before + done
        slot = "a" if not snaps or snaps[-1]["slot"] == "b" else "b"
        snaps[:] = [s for s in snaps if s["slot"] != slot]
        path = snap_dir / f"rollback_{slot}.dat.h5"
        try:
            snap_dir.mkdir(parents=True, exist_ok=True)
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            solver.settings.file.write(file_type="data", file_name=str(path))
            found = path if path.exists() else next(iter(sorted(snap_dir.glob(f"rollback_{slot}*"))), None)
            if found is None:
                raise OSError("Fluent wrote no file")
        except Exception as exc:
            snap_state["failed"] = True
            log(f"note : the state at iteration {it_abs} could not be saved for a retry after a blow-up ({exc}); "
                "the solve goes on without retries")
            return
        snaps.append({"slot": slot, "done": done, "iteration": it_abs, "file": str(found)})
        if not snap_state["said"]:
            snap_state["said"] = True
            log(f"the last two healthy states are kept in {snap_dir.name}/ for a retry after a blow-up (time-scale factor x {shrink:g}, "
                f"at most {max_retries} times)")

    def _retry(said: str) -> bool:
        """Go back to the older kept state with the time-scale factor reduced; False when that is not possible."""
        nonlocal done
        if not retry_on or len(retries) >= max_retries or not snaps:
            return False
        target = snaps[0]
        tsm = rc.pseudo_time_settings.time_step_method
        try:
            old_f = float(tsm.time_step_size_scale_factor())
            new_f = old_f * shrink
            solver.settings.file.read_data(file_name=str(Path(target["file"]).resolve()))
            tsm.time_step_size_scale_factor = new_f
            got = float(tsm.time_step_size_scale_factor())
            if abs(got - new_f) > 1e-9 * max(1.0, abs(new_f)):
                raise RuntimeError(f"the time-scale factor reads {got:g} after it was set to {new_f:g}")
        except Exception as exc:
            manifest["retry_failed"] = f"{type(exc).__name__}: {exc}"
            log(f"the retry after the blow-up could not be made ({exc})")
            return False
        detected = seen["last"] if seen["last"] is not None else before + done
        retries.append({"detected_at": detected, "said": said, "restarted_from": target["iteration"],
                        "time_scale_factor": new_f, "previous_factor": old_f, "superseded": max(0, detected - target["iteration"])})
        manifest["divergence_retries"] = earlier_retries + retries
        conv.rolled_back(target["iteration"])
        if journal is not None:
            journal.rollback(target["iteration"])
        clock.rows = {i: s for i, s in clock.rows.items() if i <= target["iteration"]}   # the replaced stretch leaves the wall-time file too
        done = int(target["done"])
        seen["last"] = target["iteration"]
        snaps[:] = [target]                                # a newer kept state belongs to the abandoned stretch
        _report_part_after_retry(solver, manifest, out_dir, int(target["iteration"]), log)
        log(f"{said}. Retry {len(retries)} of {max_retries}: back to the state of iteration {target['iteration']} with the "
            f"time-scale factor {old_f:g} -> {new_f:g}; the {detected - target['iteration']} iterations after it are replaced")
        progress.report(task=f"blow-up at iteration {detected}: back to iteration {target['iteration']}, time-scale factor {new_f:g}",
                        iteration=target["iteration"] - (before - shown), convergence=conv.state)
        return True

    progress.report(task=("solving from the speed before" if (seed or {}).get("warm") else "continuing the solve") if before else "solving",
                    solver_dir=str(out_dir), iterations=shown + n, iteration=shown, convergence=conv.state)
    handle = progress.attach_transcript(solver, iterations=shown + n, report_names=manifest.get("report_names") or [], on_record=_on_record,
                                        offset=before - shown)
    if shown:
        progress.report(iteration=shown)                   # attach_transcript starts the count at 0
    done, mode = 0, None
    try:
        # a stop that arrived before the first block (during the set-up, while a sweep point was re-targeted
        # or a refinement level launched): nothing of this point has been computed, so nothing is kept
        first = should_stop() if should_stop is not None else None
        if first in ("save", "discard"):
            mode = "discard"
            manifest["stopped_before_first_block"] = first
            log(f"stop ({first}) requested before the first iteration: nothing of this solve is kept")
        while done < n and mode is None:
            k = min(block, n - done)
            if freeze_at is not None and done < freeze_at < done + k:
                k = freeze_at - done                      # end a block exactly where the mesh is frozen
            if manifest.get("transient"):
                max_it = int(((manifest.get("dfbi") or {}).get("max_iter_per_step")) or scfg.get("max_iter_per_step") or 10)
                step_done = False
                if hasattr(rc, "dual_time_iterate"):
                    for dti_kw in (
                        {"time_step_count": int(k), "max_iter_per_step": max_it},
                        {"number_of_time_steps": int(k), "max_iterations_per_step": max_it},
                    ):
                        try:
                            rc.dual_time_iterate(**dti_kw)
                            step_done = True
                            break
                        except TypeError:
                            continue
                if not step_done and hasattr(rc, "calculate"):
                    try:
                        if hasattr(rc, "parameters") and hasattr(rc.parameters, "time_step_count"):
                            rc.parameters.time_step_count = int(k)
                            if hasattr(rc.parameters, "max_iter_per_time_step"):
                                rc.parameters.max_iter_per_time_step = max_it
                        elif hasattr(rc, "transient_controls"):
                            rc.transient_controls.time_step_count = int(k)
                        rc.calculate()
                        step_done = True
                    except Exception:
                        step_done = False
                if not step_done:
                    if hasattr(solver, "tui"):
                        solver.tui.solve.dual_time_iterate(int(k), max_it)
                    else:
                        rc.iterate(iter_count=int(k))
            else:
                rc.iterate(iter_count=int(k))
            done += k
            clock.write()
            if freeze_at is not None and done >= freeze_at:
                _try(log, f"dynamic adaption switched off after {freeze_at} iterations", lambda: solver.settings.mesh.adapt.set.dynamic_adaption(enable=False))
                freeze_at = None
            mode = should_stop() if should_stop is not None else None
            if mode in ("save", "discard"):
                break
            mode = None
            if (cfg.get("solver") or {}).get("divergence_check", True):
                said = conv.diverged()
                if said:
                    if _retry(said):                       # back to a healthy state, more gently
                        continue
                    mode, manifest["diverged"] = "diverged", said   # iterating on would only burn the licence: stop and say why
                    break
            if between_blocks is not None and done < n:
                # a loop that steers the solve between the blocks (the rpm loop of a self-propelled run) decides its end
                try:
                    if between_blocks(before + done, conv) == "stop":
                        mode = "converged"
                        break
                except Exception as exc:
                    log(f"the update between the blocks failed at iteration {before + done} ({type(exc).__name__}: {exc}); the solve goes on")
            elif conv.should_stop():
                mode = "converged"
                break
            if retry_on and max_retries and not snap_state["failed"] and done < n and conv.healthy():
                _keep_state()
            if journal is not None and done < n:
                journal.publish(manifest, before + done, conv, log)
        if mode in ("save", "discard") and seen["last"] is not None:
            last = None                                   # let the transcript stream catch up before the callback goes
            for _ in range(20):
                time.sleep(0.1)
                if seen["last"] == last:
                    break
                last = seen["last"]
    finally:
        handle.detach()
        clock.write()
        if snap_dir.exists():
            shutil.rmtree(snap_dir, ignore_errors=True)
        merge_retry_parts(manifest, log)                   # the history after a retry back into the solve's report file
    if mode in ("save", "discard") and seen["last"] is not None:
        done = min(done, max(0, seen["last"] - seen["first"]))   # Fluent may have interrupted the block before its end
    manifest["iterations_run"] = done
    manifest["iterations_total"] = before + done            # what the saved state holds: a later continuation starts there
    manifest["stopped"] = mode
    manifest["convergence"] = conv.state
    more = f" more (iteration {before + done} in all)" if before else ""
    if mode == "converged":
        log(f"convergence reached after {done} of {n} iterations{more} (policy '{conv.s.stop_on}'): {conv.state['summary']}")
        progress.report(task=f"converged after {before + done} iterations", iteration=shown + done)
    elif mode == "diverged":
        pass                                       # said below, with what to do
    elif mode:
        log(f"stopped by the user after {done} of {n} iterations{more} ({'state kept' if mode == 'save' else 'state discarded'})")
        progress.report(task=f"stopped after {before + done} iterations ({mode})", iteration=shown + done)
    else:
        log(f"{n} iterations{more} in {time.time() - t0:.0f} s; {conv.state['summary']}")
    if retries and mode != "diverged":
        log(f"the solve recovered from {len(retries)} blow-up{'s' if len(retries) > 1 else ''}; it ended with the time-scale factor "
            f"{retries[-1]['time_scale_factor']:g}")
    if mode == "diverged":
        kept = ("The state the continuation started from is kept" if before else "Nothing of this solve is kept")
        again = (f" It blew up again after {len(retries)} retr{'y' if len(retries) == 1 else 'ies'} (time-scale factor down to "
                 f"{retries[-1]['time_scale_factor']:g})." if retries else "")
        advice = (manifest["diverged"] + f".{again} {kept}. Lower solver.time_scale_factor (halve it), check the mesh quality "
                  "(minimum orthogonal quality) and the free-surface band, then " + ("continue again." if before else "run the solve stage again."))
        log(advice)
        progress.report(task=f"diverged after {before + done} iterations", iteration=shown + done)
        manifest["log"] += log.lines
        (out_dir / "solver_manifest.json").write_text(json.dumps({k: v for k, v in manifest.items() if not k.startswith("_")}, indent=2, default=float), encoding="utf-8")
        progress.report(solver_dir=None)
        raise RuntimeError(advice)
    if mode == "discard":
        manifest["log"] += log.lines
        (out_dir / "solver_manifest.json").write_text(json.dumps({k: v for k, v in manifest.items() if not k.startswith("_")}, indent=2), encoding="utf-8")
        progress.report(solver_dir=None)
        return manifest
    manifest["cell_count"] = cell_count(solver, manifest.get("zones", {}), log) or manifest.get("cell_count")
    progress.report(task="writing case and data")
    final = out_dir / (final_name or f"{cfg.get('project_name', 'hull')}_final.cas.h5")
    set_aside = []
    for old in (final, final.with_name(final.name.replace(".cas.h5", ".dat.h5"))):
        try:
            if before and old.exists():
                # a continuation: the state it started from is an earlier state of the same solve, and it is
                # kept until the new one is on disk
                bak = old.with_name(old.name + ".previous")
                os.replace(old, bak)
                set_aside.append((bak, old))
            else:                                          # an older solve's pair must not survive a write that fails half-way
                old.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            log(f"note : {old.name} of an earlier solve could not be removed ({exc})")
    try:
        solver.settings.file.write(file_type="case-data", file_name=str(final))
    except Exception:
        for bak, old in set_aside:                         # the write failed: the earlier state is the one on disk again
            try:
                os.replace(bak, old)
            except OSError:
                pass
        raise
    for bak, _old in set_aside:
        try:
            bak.unlink()
        except OSError:
            pass
    log(f"case+data written: {final}")
    manifest["case_data_final"] = str(final)
    if journal is not None:
        journal.publish(manifest, before + done, conv, log, final=final)
    manifest["log"] += log.lines
    (out_dir / "solver_manifest.json").write_text(json.dumps({k: v for k, v in manifest.items() if not k.startswith("_")}, indent=2), encoding="utf-8")
    progress.report(solver_dir=None)                       # nothing partial is left in this folder
    return manifest


# --------------------------------------------------------------------------------------
# continue a solve: more iterations from the saved state, in a new Fluent session
# --------------------------------------------------------------------------------------
_RX_SAVED_ITERATION = re.compile(r"(\d+)\.(?:dat|cas)(?:\.h5|\.gz)?$", re.IGNORECASE)


def _saved_iteration(path: Path) -> Optional[int]:
    """The iteration number Fluent put at the end of an autosave file name (None when there is none)."""
    m = _RX_SAVED_ITERATION.search(path.name)
    return int(m.group(1)) if m else None


def _case_of(data: Path) -> Path:
    name = data.name
    for a, b in ((".dat.h5", ".cas.h5"), (".dat.gz", ".cas.gz"), (".dat", ".cas")):
        if name.lower().endswith(a):
            return data.with_name(name[: len(name) - len(a)] + b)
    return data


def find_restart(solver_dir: str | Path, mesh_file: Optional[str | Path] = None) -> Optional[Dict[str, Any]]:
    """What a solve in ``solver_dir`` can be continued from, or None.

    Two kinds of saved state exist: the case+data the solve wrote when it ended (finished, stopped with
    "save", or ended by the convergence policy) and the autosave files Fluent writes every
    ``solver.autosave_every`` iterations (what is left after a crash, a power cut or a terminate).  The
    newer of the two is returned.  Only files written after the case was last set up count: an earlier
    solve's files in the same folder belong to another case.

    Returns ``{"kind": "final" | "autosave", "case", "data", "iteration", "label", "blocked"}``;
    ``blocked`` is a sentence when continuing would be wrong (the mesh was generated again since)."""
    d = Path(solver_dir)
    if not d.is_dir():
        return None
    try:
        man = json.loads((d / "solver_manifest.json").read_text(encoding="utf-8"))
    except Exception:
        man = {}
    setups = sorted(d.glob("*_setup.cas.h5"), key=lambda q: q.stat().st_mtime)
    t_setup = setups[-1].stat().st_mtime - 2.0 if setups else 0.0

    def fresh(q: Path) -> bool:
        try:
            return q.is_file() and q.stat().st_size > 0 and q.stat().st_mtime >= t_setup
        except OSError:
            return False

    final = None
    for cas in sorted(d.glob("*_final.cas.h5"), key=lambda q: q.stat().st_mtime, reverse=True):
        dat = cas.with_name(cas.name.replace(".cas.h5", ".dat.h5"))
        if fresh(cas) and fresh(dat):
            it = man.get("iterations_total") or man.get("iterations_run")
            final = {"kind": "final", "case": str(cas), "data": str(dat), "iteration": int(it) if it else None, "mtime": dat.stat().st_mtime}
            break
    auto = None
    datas = [q for pat in ("*_autosave*.dat.h5", "*_autosave*.dat.gz", "*_autosave*.dat") for q in d.glob(pat) if fresh(q)]
    if datas:
        dat = max(datas, key=lambda q: (_saved_iteration(q) or 0, q.stat().st_mtime))
        it = _saved_iteration(dat)
        cas = _case_of(dat)
        if not fresh(cas):
            # Fluent writes the case with the autosave only when it changed (a mesh adaption): otherwise the
            # last autosaved case before this data file, or the case the solve was set up with
            cases = [q for q in d.glob("*_autosave*.cas*") if fresh(q) and (_saved_iteration(q) or 0) <= (it or 0)]
            cas = max(cases, key=lambda q: (_saved_iteration(q) or 0, q.stat().st_mtime)) if cases else (setups[-1] if setups else None)
        if cas is not None:
            auto = {"kind": "autosave", "case": str(cas), "data": str(dat), "iteration": it, "mtime": dat.stat().st_mtime}
    rs = final
    if auto is not None and (final is None or (auto["mtime"] > final["mtime"] + 1.0 and (auto["iteration"] or 0) > (final["iteration"] or 0))):
        rs = auto
    if rs is None:
        return None
    n = rs["iteration"]
    rs["label"] = (("the state the last solve ended with" if rs["kind"] == "final" else "the last autosave of the solve that did not finish")
                   + (f", iteration {n}" if n else ""))
    rs["blocked"] = None
    if mesh_file:
        try:
            if Path(mesh_file).stat().st_mtime > rs["mtime"] + 1.0:
                rs["blocked"] = "the mesh was generated again after that solve: run the solver on the new mesh instead"
        except OSError:
            pass
    return rs


def _report_part_after_retry(solver, manifest: Dict[str, Any], out_dir: Path, iteration: int, log) -> None:
    """After a retry has read a kept state back, the rest of the history goes to ``<report file>_from_<iteration>.out``,
    a part merged into the report file when the solve ends (:func:`merge_retry_parts`), as a continuation's is.  Live,
    18 November: Fluent does not write over an existing report file, so after the rollback to iteration 60 it started
    ``coefficients_61.out`` on its own, while the post stage read ``coefficients.out``, which ends in the blow-up.  The
    part's name is the one the live charts already merge (``post_pyfluent.report_history``)."""
    main = Path(manifest.get("report_file") or (Path(out_dir) / "coefficients.out"))
    part = main.with_name(f"{main.stem}_from_{int(iteration)}.out")
    try:
        part.unlink()                                      # an earlier solve's part of the same name
    except FileNotFoundError:
        pass
    except OSError as exc:
        log(f"note : {part.name} of an earlier solve could not be removed ({exc})")
    try:
        setattr(solver.settings.solution.monitor.report_files["coefficients-rfile"], "file_name", str(part))
    except Exception as exc:                               # Fluent then starts a file of its own: found at the end
        log(f"note : the report file could not be pointed at {part.name} after the retry ({exc}); the file Fluent starts is merged instead")
        part = None
    manifest.setdefault("_report_parts", []).append({"main": str(main), "part": str(part) if part else None,
                                                      "since": time.time(), "iteration": int(iteration)})


def merge_retry_parts(manifest: Dict[str, Any], log=None) -> int:
    """Merge the parts the retries of this session started (:func:`_report_part_after_retry`) into their report file, in
    the order they were started; rows at or after a part's first iteration are replaced (the abandoned stretch).  A part
    Fluent named itself (``<stem>_<n>.out`` or ``<stem>_<n>_<m>.out``, written since the retry) stands in for one that
    could not be set.  Merging again (a later phase in the same session writes on into the last part) gives the same
    file with the newer rows.  Returns the rows merged."""
    import re

    total = 0
    for p in manifest.get("_report_parts") or []:
        main = Path(p["main"])
        if str(main) != str(manifest.get("report_file") or main):
            continue                                       # a sweep moved on to the next speed's file
        part = Path(p["part"]) if p.get("part") else None
        if part is None or not part.exists():
            rx = re.compile(re.escape(main.stem) + r"_\d+(_\d+)?\.out$")
            own = [q for q in main.parent.glob(main.stem + "_*.out") if rx.match(q.name) and q.stat().st_mtime >= float(p["since"]) - 1.0]
            part = max(own, key=lambda q: q.stat().st_mtime) if own else None
        if part is None:
            continue
        n = merge_report_part(main, part)
        total += n
        if log is not None and n:
            log(f"report file: {n} rows written after the retry from iteration {p['iteration']} merged into {main.name} ({part.name})")
    return total


def merge_report_part(report_file: str | Path, part_file: str | Path) -> int:
    """Append the rows a continuation wrote (``part_file``) to the report file of the solve, which then
    holds the whole history again.  Rows of the old file at or after the first new iteration are dropped
    (a restart from an autosave repeats them).  Returns the number of rows added."""
    report_file, part_file = Path(report_file), Path(part_file)
    if not part_file.exists():
        return 0

    def rows(p: Path):
        head, data = [], []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                data.append((int(float(s.split()[0])), s))
            except ValueError:
                if not data:
                    head.append(s)
        return head, data

    new_head, new = rows(part_file)
    if not new:
        return 0
    old_head, old = rows(report_file) if report_file.exists() else ([], [])
    first = new[0][0]
    if old and first <= 1 < old[-1][0]:                     # the continuation counted from 1 again: carry on after the old rows
        shift = old[-1][0]
        new = [(it + shift, " ".join([str(it + shift)] + s.split()[1:])) for it, s in new]
        first = new[0][0]
    kept = [(it, s) for it, s in old if it < first]
    lines = (old_head or new_head) + [s for _it, s in kept] + [s for _it, s in new]
    report_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(new)


def read_restart_pair(solver, restart: dict) -> None:
    """Use Fluent's paired reader for a final state, explicit files for autosaves."""
    files = solver.settings.file
    case = Path(restart["case"]).resolve()
    data = Path(restart["data"]).resolve()
    paired = case.name.endswith(".cas.h5") and case.with_name(case.name[:-7] + ".dat.h5") == data
    if restart.get("kind") == "final" and paired and callable(getattr(files, "read_case_data", None)):
        files.read_case_data(file_name=str(case))
    else:
        files.read_case(file_name=str(case))
        files.read_data(file_name=str(data))


def continue_case(cfg: dict, solver_dir: str | Path, iterations: int, should_stop=None, restart: Optional[Dict[str, Any]] = None,
                  solver=None) -> Dict[str, Any]:
    """Run ``iterations`` more iterations from the saved state of the solve in ``solver_dir``.

    A new Fluent session reads the case and data (:func:`find_restart` says which), the report file goes on
    in a part file that is merged into the solve's report file afterwards, the convergence marks are judged
    on the whole history, and the new case+data replace the old ones only when they are written.  The
    pseudo time-scale factor of the configuration is applied, so a solve that was diverging can be continued
    more gently.  Returns the manifest as :func:`run_case` does (``_solver`` is the open session)."""
    out_dir = Path(solver_dir).resolve()
    rs = restart or find_restart(out_dir)
    if rs is None:
        raise RuntimeError(f"nothing to continue in {out_dir}: no case and data of a solve, and no autosave, were found. Run the solve stage first.")
    if rs.get("blocked"):
        raise RuntimeError(f"the solve cannot be continued: {rs['blocked']}")
    mpath = out_dir / "solver_manifest.json"
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"the solver manifest of the solve to continue cannot be read ({mpath}): {exc}")
    original = json.dumps(manifest, indent=2)
    log = StageLog("solver")
    scfg = cfg.get("solver", {}) or {}
    n = int(iterations)
    if n < 1:
        raise RuntimeError("the number of iterations to continue for must be at least 1")
    # the history so far, before the new session writes its own transcript
    trn = progress.latest_transcript(out_dir)
    hist = progress.parse_transcript_file(trn, manifest.get("report_names") or []) if trn else {"iteration": [], "residuals": {}, "monitors": {}}
    if rs.get("verified_history") is not None:
        hist = rs["verified_history"]
    before = rs.get("iteration") or (hist["iteration"][-1] if hist["iteration"] else 0)
    if hist["iteration"] and before:                       # an autosave is older than the end of the transcript
        keep = sum(1 for it in hist["iteration"] if it <= before)
        hist = {"iteration": hist["iteration"][:keep], "residuals": {k: v[:keep] for k, v in hist["residuals"].items()},
                "monitors": {k: v[:keep] for k, v in hist["monitors"].items()}}
    progress.report(task="starting Fluent to continue the solve", solver_dir=str(out_dir))
    own = solver is None
    if own:
        solver = launch_solver(cfg, cwd=out_dir)
    S = solver.settings
    manifest["_solver"] = solver
    manifest["_own_session"] = own
    try:
        progress.report(task=f"reading {rs['label']}")
        if rs.get("verified_version") is not None and str(solver.get_fluent_version()) != rs["verified_version"]:
            raise RuntimeError("This checkpoint requires the original Fluent version.")
        read_restart_pair(solver, rs)
        if rs.get("verified_version") is not None:
            # A recovered case can contain absolute paths back to the original run.
            activity = S.solution.calculation_activity
            auto = activity.auto_save if hasattr(activity, "auto_save") else S.file.auto_save
            auto.root_name = str(out_dir / "recovered_autosave")
        log(f"continuing from {rs['label']}: {Path(rs['data']).name}")
        report_file = Path(manifest.get("report_file") or (out_dir / "coefficients.out"))
        part = out_dir / f"coefficients_from_{before}.out"
        try:
            part.unlink()                                  # what a continuation from the same state left behind
        except FileNotFoundError:
            pass
        _try(log, "report file of the continuation", lambda: setattr(S.solution.monitor.report_files["coefficients-rfile"], "file_name", str(part)), critical=True)
        tsm = S.solution.run_calculation.pseudo_time_settings.time_step_method
        _try(log, "time scale factor", lambda: setattr(tsm, "time_step_size_scale_factor", float(scfg.get("time_scale_factor", 0.1))))
        manifest["continued_from"] = {"kind": rs["kind"], "data": rs["data"], "iteration": before, "iterations": n}
        manifest["log"] = (manifest.get("log") or []) + log.lines
        log.lines = []
        manifest = run_case(cfg, manifest, out_dir, n, should_stop=should_stop, seed={"before": before, "history": hist},
                            final_name="recovered_final.cas.h5" if rs.get("verified_version") is not None else None)
    except BaseException:
        mpath.write_text(original, encoding="utf-8")       # a failed or diverged continuation leaves the solve as it was
        if own:                                            # the caller never saw this session: close it here
            _close_session(solver, "solve")
        raise
    if manifest.get("stopped") == "discard":
        try:
            part.unlink()
        except OSError:
            pass
        mpath.write_text(original, encoding="utf-8")
        return manifest
    added = merge_report_part(report_file, part)
    log(f"report file: {added} rows of the continuation appended to {report_file.name}")
    merge_retry_parts(manifest, log)                       # a retry within the continuation: its rows after the continuation's
    manifest["report_file"] = str(report_file)
    manifest["log"] = (manifest.get("log") or []) + log.lines
    mpath.write_text(json.dumps({k: v for k, v in manifest.items() if not k.startswith("_")}, indent=2, default=float), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="Fluent VOF open-channel resistance set-up and run")
    ap.add_argument("config")
    ap.add_argument("hull_params_json")
    ap.add_argument("mesh_file")
    ap.add_argument("--out", default="results/solver")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--setup-only", action="store_true")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(a.hull_params_json, encoding="utf-8") as fh:
        params = json.load(fh)
    m = setup_case(cfg, params, a.mesh_file, a.out)
    try:
        if not a.setup_only:
            run_case(cfg, m, a.out, a.iterations)
    finally:
        _close_session(m.get("_solver"), "solve")
