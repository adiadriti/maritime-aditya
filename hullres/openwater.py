"""
openwater.py — the body-force disk alone in uniform flow: plan check L4, without a hull, a free surface or a meshing
licence.

A self-propelled run relies on two things only a disk without a hull can test:
- **the speed of advance**: the mean axial velocity the inflow plane reads ahead of the disk includes the velocity
  the disk itself induces there, and :func:`propeller.advance_speed` takes it off (actuator-disk momentum theory);
- **the thrust the discrete disk carries**: the cells whose centres fall in the thin disk hold its sources, and the
  applied thrust (a VolumeInt of the x-source) may differ from the target.

The case is a box of water around the disk at the origin, meshed here as a structured hexahedral grid and written in
Fluent's mesh-file format (:func:`write_mesh`): the disk thickness is spanned by ``cells_across`` cells, its radius by
``cells_radius``, and the cells grow towards the boundaries.  Water enters at the speed of advance V_A through a
velocity inlet and leaves through a pressure outlet; the sides slip (symmetry).  For each advance ratio J the disk
turns at n = V_A / (J D) and is loaded with the curve's thrust and torque (no rpm loop).  The solve runs until the
applied thrust and the inflow plane have settled (or its iterations).  The record holds, per J:
- the applied thrust against the target (the share the discrete disk carries);
- the inflow plane's mean axial velocity against V_A (the disk's own induction);
- the speed of advance the run's correction recovers from it, against V_A (the test of the correction).

    python -m hullres.openwater <run folder>                 # J = 0.3, 0.5, 0.7 of the run's open-water curve
    python -m hullres.openwater <run folder> --J 0.4,0.6     # other advance ratios
    python -m hullres.openwater <run folder> --probe         # set up and load the disk without iterating
    python -m hullres.openwater <run folder> --dry-run       # the mesh only (no Fluent)

Outputs in ``<run folder>/open_water/``: ``open_water.msh``, ``open_water.json``, ``open_water.png``.  Fluent runs
in that folder.

The face order of the mesh file follows Fluent's rule as Fluent 2026 R1 reads it (checked live on 12 November 2026
with the probe's mesh check): the right-hand normal of a face's nodes points into c0, from c1; a boundary face has
c1 = 0 and its normal points into the domain.  (The opposite order made Fluent report every face left-handed and every
cell volume negative.)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import progress
from . import propeller as pr

DEFAULTS = {"J": [0.3, 0.5, 0.7], "upstream_over_D": 4.0, "downstream_over_D": 8.0, "half_width_over_D": 7.0, "growth": 1.15,
            "cells_across": 3, "cells_radius": 12, "iterations": 800, "check_every": 20, "settle_updates": 3, "settle_tolerance": 0.002,
            "min_iterations": 200, "turbulence_intensity": 0.01, "viscosity_ratio": 1.0}
ZONES = {"fluid": "water", "interior": "interior-water", "inlet": "inlet", "outlet": "outlet", "sides": "sides"}


def settings(cfg: dict) -> Dict[str, Any]:
    s = dict(DEFAULTS)
    s.update({k: v for k, v in (((cfg or {}).get("open_water_check") or {}).items()) if v is not None})
    return s


# --------------------------------------------------------------------------------------
# the mesh
# --------------------------------------------------------------------------------------
def axis(lo: float, hi: float, core_lo: float, core_hi: float, n_core: int, growth: float, near: Tuple[float, float],
         h_near: float, h_far: float) -> np.ndarray:
    """Node coordinates from ``lo`` to ``hi``: ``n_core`` equal cells between ``core_lo`` and ``core_hi`` (both are
    nodes), then cells that grow by ``growth`` outward, at most ``h_near`` inside ``near`` and ``h_far`` beyond it."""
    core = np.linspace(core_lo, core_hi, int(n_core) + 1)
    h0 = (core_hi - core_lo) / int(n_core)

    def outward(start: float, end: float, sign: float) -> List[float]:
        pts, x, h = [], start, h0
        while sign * (end - x) > 1e-12:
            inside = near[0] <= x <= near[1]
            h = min(h * growth, h_near if inside else h_far)
            nxt = x + sign * h
            if sign * (end - nxt) < 0.5 * h:                    # the last cell would be a sliver: end on the boundary
                nxt = end
            pts.append(nxt)
            x = nxt
        return pts
    left = outward(core_lo, lo, -1.0)[::-1]
    right = outward(core_hi, hi, 1.0)
    return np.array(left + list(core) + right, dtype=float)


def disk_geometry(D: float, hub_ratio: float, thickness_over_D: float, inflow_offset_over_D: float) -> Dict[str, float]:
    """The disk at the origin, as powering.disk_geometry gives it for a hull."""
    return {"x": 0.0, "y": 0.0, "z": 0.0, "D": float(D), "R": 0.5 * float(D), "hub_ratio": float(hub_ratio),
            "thickness": float(thickness_over_D) * float(D), "inflow_x": -float(inflow_offset_over_D) * float(D),
            "inflow_offset": -float(inflow_offset_over_D) * float(D), "inflow_offset_over_D": float(inflow_offset_over_D)}


def grid(g: Dict[str, float], s: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three axes of the box around the disk (every size relative to its diameter)."""
    D, R, t = g["D"], g["R"], g["thickness"]
    off = abs(g["inflow_offset"])
    xs = axis(-float(s["upstream_over_D"]) * D, float(s["downstream_over_D"]) * D, -0.5 * t, 0.5 * t, int(s["cells_across"]),
              float(s["growth"]), (-(off + 0.3 * D), 0.6 * D), R / 6.0, 0.5 * D)
    n_r = int(math.ceil(2.2 * int(s["cells_radius"]) / 2.0)) * 2       # an even count: a node on the axis
    W = float(s["half_width_over_D"]) * D
    ys = axis(-W, W, -1.1 * R, 1.1 * R, n_r, float(s["growth"]), (-1.6 * R, 1.6 * R), R / 6.0, 0.5 * D)
    return xs, ys, ys.copy()


def cell_count(xs, ys, zs) -> int:
    return (len(xs) - 1) * (len(ys) - 1) * (len(zs) - 1)


def mesh_arrays(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> Dict[str, Any]:
    """Nodes (1-based order: x fastest), and the faces of each zone as rows (n0 n1 n2 n3 c0 c1), 1-based, ordered so
    that the right-hand normal points into c0 (from c1), and into the domain at a boundary (c1 = 0): Fluent's order."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([X.transpose(2, 1, 0).ravel(), Y.transpose(2, 1, 0).ravel(), Z.transpose(2, 1, 0).ravel()])

    def nid(i, j, k):
        return 1 + i + nx * (j + ny * k)

    def cid(i, j, k):
        return 1 + i + (nx - 1) * (j + (ny - 1) * k)

    def faces(axis_i: int, plane_idx, ranges, normal_sign: int, c0, c1):
        """Quad faces at node planes ``plane_idx`` of axis ``axis_i``."""
        grids = np.meshgrid(*[np.asarray(r) for r in ranges], indexing="ij")
        a, b, c = (g_.ravel() for g_ in grids)                  # plane index, then the two in-plane indices
        if axis_i == 0:                                         # normal +x: (i,j,k) (i,j+1,k) (i,j+1,k+1) (i,j,k+1)
            q = [nid(a, b, c), nid(a, b + 1, c), nid(a, b + 1, c + 1), nid(a, b, c + 1)]
        elif axis_i == 1:                                       # normal +y: (i,j,k) (i,j,k+1) (i+1,j,k+1) (i+1,j,k)
            q = [nid(b, a, c), nid(b, a, c + 1), nid(b + 1, a, c + 1), nid(b + 1, a, c)]
        else:                                                   # normal +z: (i,j,k) (i+1,j,k) (i+1,j+1,k) (i,j+1,k)
            q = [nid(b, c, a), nid(b + 1, c, a), nid(b + 1, c + 1, a), nid(b, c + 1, a)]
        if normal_sign > 0:                                 # Fluent: the right-hand normal points into c0
            q = q[::-1]
        return np.column_stack(q + [c0(a, b, c), c1(a, b, c)])

    zero = lambda a, b, c: np.zeros_like(a)  # noqa: E731
    interior = np.vstack([
        faces(0, None, (range(1, nx - 1), range(ny - 1), range(nz - 1)), +1, lambda a, b, c: cid(a - 1, b, c), lambda a, b, c: cid(a, b, c)),
        faces(1, None, (range(1, ny - 1), range(nx - 1), range(nz - 1)), +1, lambda a, b, c: cid(b, a - 1, c), lambda a, b, c: cid(b, a, c)),
        faces(2, None, (range(1, nz - 1), range(nx - 1), range(ny - 1)), +1, lambda a, b, c: cid(b, c, a - 1), lambda a, b, c: cid(b, c, a)),
    ])
    inlet = faces(0, None, ([0], range(ny - 1), range(nz - 1)), -1, lambda a, b, c: cid(a, b, c), zero)
    outlet = faces(0, None, ([nx - 1], range(ny - 1), range(nz - 1)), +1, lambda a, b, c: cid(a - 1, b, c), zero)
    sides = np.vstack([
        faces(1, None, ([0], range(nx - 1), range(nz - 1)), -1, lambda a, b, c: cid(b, a, c), zero),
        faces(1, None, ([ny - 1], range(nx - 1), range(nz - 1)), +1, lambda a, b, c: cid(b, a - 1, c), zero),
        faces(2, None, ([0], range(nx - 1), range(ny - 1)), -1, lambda a, b, c: cid(b, c, a), zero),
        faces(2, None, ([nz - 1], range(nx - 1), range(ny - 1)), +1, lambda a, b, c: cid(b, c, a - 1), zero),
    ])
    return {"nodes": nodes, "cells": (nx - 1) * (ny - 1) * (nz - 1),
            "zones": [("interior", interior), ("inlet", inlet), ("outlet", outlet), ("sides", sides)]}


# zone id, Fluent's boundary type (hex in the file) and the zone type word of section 45
_FACE_ZONES = {"interior": (3, 0x2, "interior"), "inlet": (4, 0xA, "velocity-inlet"), "outlet": (5, 0x5, "pressure-outlet"),
               "sides": (6, 0x7, "symmetry")}


def write_mesh(path: str | Path, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, names: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The box as a Fluent ASCII mesh file (indices in hexadecimal, as the format has them).  Returns the counts."""
    names = dict(ZONES, **(names or {}))
    m = mesh_arrays(xs, ys, zs)
    nn, nc = len(m["nodes"]), m["cells"]
    nf = sum(len(f) for _n, f in m["zones"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write('(0 "hullres: the propeller disk alone in uniform flow (open-water check)")\n(2 3)\n')
        fh.write(f"(10 (0 1 {nn:x} 0 3))\n(10 (1 1 {nn:x} 1 3)(\n")
        np.savetxt(fh, m["nodes"], fmt="%.10e")
        fh.write("))\n")
        fh.write(f"(12 (0 1 {nc:x} 0))\n(12 (2 1 {nc:x} 1 4))\n")
        fh.write(f"(13 (0 1 {nf:x} 0))\n")
        first = 1
        for zname, f in m["zones"]:
            zid, bc, _w = _FACE_ZONES[zname]
            fh.write(f"(13 ({zid:x} {first:x} {first + len(f) - 1:x} {bc:x} 4)(\n")
            np.savetxt(fh, f, fmt="%x")
            fh.write("))\n")
            first += len(f)
        fh.write(f"(45 (2 fluid {names['fluid']})())\n")
        for zname, _f in m["zones"]:
            zid, _bc, word = _FACE_ZONES[zname]
            fh.write(f"(45 ({zid} {word} {names[zname]})())\n")
    return {"file": str(path), "nodes": nn, "cells": nc, "faces": nf}


# --------------------------------------------------------------------------------------
# the case
# --------------------------------------------------------------------------------------
def setup_case(solver, mesh_file: str | Path, rho: float, mu: float, V_A: float, g: Dict[str, float], s: Dict[str, Any],
               log: Callable[[str], None]) -> Dict[str, Any]:
    """Single-phase water, SST k-omega, the inlet at V_A, the outlet at zero gauge pressure; initialised to V_A."""
    from . import solver_pyfluent as sol

    S = solver.settings
    S.file.read_mesh(file_name=str(Path(mesh_file).resolve()))
    out: Dict[str, Any] = {"mesh_check": None}
    try:
        out["mesh_check"] = S.mesh.check()
    except Exception as exc:
        log(f"mesh check: {exc}")
    S.setup.general.solver.type = "pressure-based"
    S.setup.general.solver.time.set_state("steady")
    sol._try(log, "gravity off", lambda: setattr(S.setup.general.operating_conditions.gravity, "enable", False))
    S.setup.models.viscous.model = "k-omega"
    sol._try(log, "SST", lambda: setattr(S.setup.models.viscous, "k_omega_model", "sst"))
    mats = S.setup.materials
    sol.ensure_water(mats, log)                    # created in the case: no database dialog in Fluent's window
    w = mats.fluid["water-liquid"]
    w.density.option, w.density.value = "constant", float(rho)
    w.viscosity.option, w.viscosity.value = "constant", float(mu)
    fz = S.setup.cell_zone_conditions.fluid[ZONES["fluid"]]
    sol._try(log, "water in the fluid zone", lambda: setattr(fz.general, "material", "water-liquid"), critical=True)
    bc = S.setup.boundary_conditions
    inl = bc.velocity_inlet[ZONES["inlet"]]
    sol._try(log, "inlet velocity normal to the boundary", lambda: setattr(inl.momentum, "velocity_specification_method", "Magnitude, Normal to Boundary"))
    inl.momentum.velocity_magnitude.value = float(V_A)
    tb = inl.turbulence
    sol._try(log, "inlet turbulence", lambda: (setattr(tb, "turbulence_specification", "Intensity and Viscosity Ratio"),
                                               setattr(tb, "turbulent_intensity", float(s["turbulence_intensity"])),
                                               setattr(tb, "turbulent_viscosity_ratio", float(s["viscosity_ratio"]))))
    sol._try(log, "outlet at zero gauge pressure", lambda: setattr(bc.pressure_outlet[ZONES["outlet"]].momentum.gauge_pressure, "value", 0.0))
    S.solution.methods.p_v_coupling.flow_scheme = "Coupled"
    sol._set_pseudo_transient(solver, log)
    # the check decides when a point has settled (its thrust and its inflow plane): Fluent's own residual criterion would
    # end the iterate calls early (seen live: 50 to 110 iterations per point at a scaled continuity of 1e-3)
    res_opt = S.solution.monitor.residual.options
    sol._try(log, "no residual stop", lambda: setattr(res_opt, "criterion_type", sol._pick(res_opt.criterion_type, ["none"], "none")))
    rv = S.setup.reference_values
    rv.area, rv.density, rv.velocity, rv.length = math.pi * g["R"] ** 2, float(rho), float(V_A), g["D"]
    init = S.solution.initialization
    sol._try(log, "initial values from the inlet", lambda: init.compute_defaults(from_zone_type="velocity-inlet", from_zone_name=ZONES["inlet"]))
    sol._try(log, "initialised", init.standard_initialize, critical=True)
    log(f"open water: water rho {rho:g} mu {mu:g}, V_A {V_A:.4g} m/s at the inlet")
    return out


def point(solver, info: Dict[str, Any], g: Dict[str, float], ow: pr.OpenWater, J: float, V_A: float, rho: float, s: Dict[str, Any],
          run_block: Callable[[int], None], log: Callable[[str], None]) -> Dict[str, Any]:
    """One advance ratio: load the disk at n = V_A / (J D), iterate until the applied thrust and the inflow plane have
    settled (``settle_updates`` checks within ``settle_tolerance``) or the iterations, and record what was measured."""
    from .powering import applied_thrust, inflow_speed, set_load

    D = g["D"]
    is_bollard = abs(float(J)) <= 1.0e-9 or abs(float(V_A)) <= 1.0e-9
    if is_bollard:
        n = float(s.get("bollard_rps") or (float(s.get("shaft_rpm") or 600.0) / 60.0))
    else:
        n = V_A / (J * D)
    T, Q, _J = pr.thrust_for(n, 0.0 if is_bollard else V_A, D, rho, ow)
    set_load(solver, T, Q)
    seen: List[Tuple[float, float]] = []
    done, settled = 0, False
    while done < int(s["iterations"]):
        k = int(s["check_every"])
        run_block(k)
        done += k
        if done < int(s["min_iterations"]):
            continue
        a = applied_thrust(solver, info.get("applied_report"))
        v = inflow_speed(solver, g)
        if a is None or v is None:
            continue
        seen.append((float(a), float(v)))
        last = seen[-int(s["settle_updates"]):]
        if len(last) == int(s["settle_updates"]):
            spread = max(max(abs(x[0] - last[-1][0]) / max(abs(last[-1][0]), 1e-12), abs(x[1] - last[-1][1]) / max(abs(last[-1][1]), 1e-12))
                         for x in last)
            if spread <= float(s["settle_tolerance"]):
                settled = True
                break
    applied, v_plane = (seen[-1] if seen else (applied_thrust(solver, info.get("applied_report")), inflow_speed(solver, g)))
    rec: Dict[str, Any] = {"J": J, "V_A": V_A, "n": n, "rpm": 60.0 * n, "T_target": T, "Q_target": Q,
                           "eta_0": ow.eta0(0.0 if is_bollard else J), "eta_d_bollard": ow.eta_d_bollard(0.0 if is_bollard else J),
                           "T_applied": applied, "iterations": done, "settled": settled}
    if applied is not None:
        rec["share"] = float(applied) / T if T else None
    if v_plane is not None:
        V_plane = float(v_plane) * 1.0                           # the plane's mean in m/s: inflow_speed returns u/V with V = 1
        rec["V_plane"] = V_plane
        rec["V_plane_over_V_A"] = (V_plane / V_A) if abs(float(V_A)) > 1.0e-9 else None
        T_used = float(applied) if applied else T
        V_est = 0.0 if is_bollard else pr.advance_speed(V_plane, T_used, rho, g["R"], g["hub_ratio"], g["inflow_offset"])
        rec["V_A_recovered"] = V_est
        rec["V_A_error_pct"] = (100.0 * (V_est - V_A) / V_A) if abs(float(V_A)) > 1.0e-9 else 0.0
        rec["J_recovered"] = (V_est / (n * D)) if (n > 0.0 and D > 0.0) else 0.0
        # the correction before 0.16.0 (the on-axis value of a uniformly loaded disk), for comparison
        V_axis = 0.0 if is_bollard else pr.advance_speed(V_plane, T_used, rho, g["R"], g["hub_ratio"], g["inflow_offset"], model="axis")
        rec["V_A_error_pct_axis_model"] = (100.0 * (V_axis - V_A) / V_A) if abs(float(V_A)) > 1.0e-9 else 0.0
    log(f"open water J {J:g}: n {60 * n:.4g} rpm, thrust {T:.4g} N applied {applied if applied is None else f'{applied:.4g}'} N, "
        + (f"inflow {rec['V_plane_over_V_A']:.4f} V_A, recovered V_A {rec['V_A_error_pct']:+.2f} %"
           if ("V_plane" in rec and rec.get("V_plane_over_V_A") is not None) else ("bollard inflow recorded" if "V_plane" in rec else "no inflow reading"))
        + ("" if settled else " (not settled)"))
    return rec


def figure(records: Sequence[Dict[str, Any]], out_png: Path) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    rec = [r for r in records if r.get("V_plane_over_V_A") is not None]
    if not rec:
        return None
    J = [r["J"] for r in rec]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(J, [r["V_plane_over_V_A"] for r in rec], "o-", label="inflow plane / V_A (with the disk's induction)")
    axes[0].plot(J, [r["V_A_recovered"] / r["V_A"] for r in rec], "s-", label="recovered V_A / V_A (annulus mean, Hough-Ordway)")
    if all(r.get("V_A_error_pct_axis_model") is not None for r in rec):
        axes[0].plot(J, [1.0 + r["V_A_error_pct_axis_model"] / 100.0 for r in rec], "^:", label="recovered V_A / V_A (on-axis, uniform)")
    axes[0].axhline(1.0, color="#64748B", ls="--", lw=1)
    axes[0].set_xlabel("J")
    axes[0].legend(fontsize=8)
    axes[1].plot(J, [100 * (r.get("share") or float("nan")) for r in rec], "o-", color="#C2410C")
    axes[1].axhline(100.0, color="#64748B", ls="--", lw=1)
    axes[1].set_xlabel("J")
    axes[1].set_ylabel("applied / target thrust [%]")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("The disk alone in uniform flow", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return str(out_png)


# --------------------------------------------------------------------------------------
# running it
# --------------------------------------------------------------------------------------
def inputs_from_run(work: Path) -> Tuple[dict, dict]:
    """The run's configuration over the program's defaults (a run folder of an earlier version lacks the keys added
    since: the open-water curve, the powering and the check's own settings), and the run's hydro parameters."""
    import yaml

    from .templates import deep_merge

    root = Path(__file__).resolve().parents[1]
    defaults = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cfg = deep_merge(defaults, yaml.safe_load((work / "config_run.yaml").read_text(encoding="utf-8")) or {})
    params = json.loads((work / "hydro" / "hull_params.json").read_text(encoding="utf-8"))
    return cfg, params


def run(work: str | Path, J: Optional[Sequence[float]] = None, probe: bool = False, dry: bool = False,
        log: Callable[[str], None] = print, launch=None) -> Dict[str, Any]:
    """The check for the propeller of a run folder (its disk size, its open-water curve, its water)."""
    from . import powering
    from . import solver_pyfluent as sol

    work = Path(work).resolve()
    cfg, params = inputs_from_run(work)
    s = settings(cfg)
    ps = powering.settings(cfg)
    pw_saved = _load_json(work / "post" / "powering.json") or {}
    dp = (pw_saved.get("disk_propeller") or {}) if isinstance(pw_saved, dict) else {}
    p = params.get("propeller") or {}
    D_val = (pw_saved.get("D") if isinstance(pw_saved, dict) else None) or dp.get("D_model") or p.get("diameter")
    if not D_val:
        raise ValueError("the run has no propeller plane (propeller.enabled and its diameter)")
    D = float(D_val)
    p_diam_orig = float(p.get("diameter") or D)
    hub_ratio = float((cfg.get("propeller") or {}).get("hub_ratio") or (float(p.get("hub_diameter") or 0.18 * p_diam_orig) / p_diam_orig))
    g = disk_geometry(D, hub_ratio, float(ps["thickness_over_D"]), float(ps["inflow_offset_over_D"]))
    if isinstance(pw_saved, dict) and pw_saved.get("D_mesh") and abs(D - float(pw_saved["D_mesh"])) > 1e-9 * float(pw_saved["D_mesh"]):
        g["thickness"] = float(ps["thickness_over_D"]) * float(pw_saved["D_mesh"])
    ow = powering.disk_curve(dp, cfg) if dp else pr.curve_from_cfg(cfg, work)
    water = (params.get("fluids") or {}).get("water") or {}
    rho, mu = float(water.get("rho", 998.2)), float(water.get("mu", 1.0e-3))
    V = float(params["speed"]["V"])
    res = _load_json(work / "post" / "resistance_results.json") or {}
    w = float(((res.get("nominal_wake") or {}).get("w_nominal")) or 0.2)
    V_A = V * (1.0 - w)                                          # the speed the disk meets behind the hull
    Js = [float(x) for x in (J or s["J"])]
    hi = ow.j_zero_thrust()
    Js = [x for x in Js if 0.0 < x < hi]
    out_dir = work / "open_water"
    out_dir.mkdir(parents=True, exist_ok=True)
    xs, ys, zs = grid(g, s)
    msh = write_mesh(out_dir / "open_water.msh", xs, ys, zs)
    summary: Dict[str, Any] = {"disk": g, "V_A": V_A, "w_used": w, "rho": rho, "mu": mu, "open_water": ow.source, "mesh": msh,
                               "J": Js, "settings": s, "records": [], "probe": bool(probe), "disk_propeller": dp or None}
    log(f"open water: a box of {msh['cells']:,} cells around a disk of D {D:.4g} m (thickness {g['thickness']:.4g} m, "
        f"{s['cells_across']} cells across); V_A {V_A:.4g} m/s; J {', '.join(f'{x:g}' for x in Js)}")
    if dry:
        (out_dir / "open_water.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        return summary
    solver = (launch or sol.launch_solver)(cfg, cwd=out_dir)
    progress.register_session(solver)
    try:
        summary["case"] = setup_case(solver, msh["file"], rho, mu, V_A, g, s, log)
        info = powering.setup_disk(solver, cfg, params, {"fluid": [ZONES["fluid"]]}, log, geometry=g)
        summary["disk_setup"] = {k: v for k, v in info.items() if k != "geometry"}
        if not info["enabled"]:
            summary["why"] = "the disk could not be set up: " + " | ".join(info["messages"])
            return summary
        if probe:                                                # set up, load 1 N, read it back; no iterations
            powering.set_load(solver, 1.0, 0.0)
            summary["T_applied_for_1N"] = powering.applied_thrust(solver, info.get("applied_report"))
            exact = math.pi * (g["R"] ** 2 - (g["hub_ratio"] * g["R"]) ** 2) * g["thickness"]
            summary["disk_volume_exact_m3"] = exact
            return summary
        rc = solver.settings.solution.run_calculation

        def block(k: int) -> None:
            rc.iterate(iter_count=int(k))
        for i, J_ in enumerate(Js):
            progress.report(task=f"open water: J {J_:g} ({i + 1} of {len(Js)})")
            summary["records"].append(point(solver, info, g, ow, J_, V_A, rho, s, block, log))
        summary["figure"] = figure(summary["records"], out_dir / "open_water.png")
    finally:
        (out_dir / "open_water.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        try:
            solver.exit()
        except Exception:
            pass
        progress.unregister_session(solver)
    return summary


def _load_json(p: Path) -> Optional[dict]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="The body-force disk alone in uniform flow (plan check L4), for a run's propeller")
    ap.add_argument("run_folder")
    ap.add_argument("--J", help="advance ratios, comma separated (default 0.3,0.5,0.7)")
    ap.add_argument("--probe", action="store_true", help="set the case and the disk up and load it, without iterating")
    ap.add_argument("--dry-run", action="store_true", help="write the mesh only; no Fluent")
    a = ap.parse_args(argv)
    J = [float(x) for x in a.J.split(",")] if a.J else None
    out = run(a.run_folder, J=J, probe=a.probe, dry=a.dry_run)
    print(json.dumps({k: v for k, v in out.items() if k not in ("settings",)}, indent=1, default=float)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
