"""
budget.py — iteration budgets counted in flow-through times.

The steady VOF solve marches in pseudo time.  Fluent's automatic pseudo time step (Theory Guide, pseudo-transient
method, automatic time step) is the smallest of a convective time L_s / U, a gravitational time sqrt(L_s / g) and
others, times the user's time-scale factor; L_s is the domain's length scale (conservative: the smaller of the cube
root of its volume and its largest extent).  At model scale in a towing-tank domain the gravitational time is the
smaller one (sqrt(g L_s) is several times the speed), so the pseudo time step does not depend on the speed and a
slower run needs more iterations for the water to pass the hull the same number of times.  These are estimates from
that rule, not values read from Fluent; they scale the budgets of the points of a sweep and say in the checks how many
times the water passes the hull in the iterations set.

    budget.hull_flow_throughs(params, cfg, 3000)           # how many hull lengths the water travels in 3000 iterations
    budget.sweep_iterations(params, cfg, speeds, 1500)     # the budget of each speed of a sweep
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

# The passes of the water past the hull a mean over a whole swing of the drag needs.  In the live runs that showed one,
# it first came at 6.5 to 13.4 passes: resistance runs (the Wigley hull 13.4 from a cold start, the transom hull 8.6 from
# a coarser mesh's solution and 6.5 at 1.1 m/s) and the bare hull of the self-propelled runs (7 to 12: the transom hull
# with one and two propellers, the cruiser stern).  Runs of 9 passes or fewer after a cold start or a speed step showed
# none (the warm sweep's 1.3 and 1.452 m/s, the transom hull continued to 700 iterations, a sequence's coarse level).
# With fewer, the drag given is the last iterations of a swing: 10 to 60 % off its whole-swing mean there.
SWING_PASSES_MIN = 15.0


def length_scale(domain: Dict[str, Any], method: str = "conservative") -> float:
    """Fluent's automatic length scale of the domain: the smaller (conservative) or larger (aggressive) of the cube
    root of the domain's volume and its largest extent."""
    lx = float(domain["x_out"]) - float(domain["x_in"])
    ly = float(domain["y_max"]) - float(domain.get("y_min", 0.0) or 0.0)
    lz = float(domain["z_top"]) - float(domain["z_bottom"])
    cube, ext = (lx * ly * lz) ** (1.0 / 3.0), max(lx, ly, lz)
    return max(cube, ext) if str(method).lower().startswith("aggr") else min(cube, ext)


def pseudo_time_step(params: Dict[str, Any], cfg: Dict[str, Any], V: Optional[float] = None) -> Dict[str, Any]:
    """{"dt", "L_s", "convective", "gravitational", "limited_by"}: the automatic pseudo time step at speed V."""
    scfg = cfg.get("solver") or {}
    V = float(V if V is not None else params["speed"]["V"])
    g = float(params.get("gravity") or 9.81) if not isinstance(params.get("gravity"), dict) else float(params["gravity"].get("g", 9.81))
    Ls = length_scale(params["domain"], str(scfg.get("length_scale_method", "conservative")))
    t_u, t_g = Ls / max(V, 1e-9), math.sqrt(Ls / g)
    f = float(scfg.get("time_scale_factor", 0.1))
    return {"dt": f * min(t_u, t_g), "L_s": Ls, "convective": t_u, "gravitational": t_g, "factor": f,
            "limited_by": "gravity" if t_g < t_u else "the speed"}


def hull_flow_throughs(params: Dict[str, Any], cfg: Dict[str, Any], iterations: int, V: Optional[float] = None) -> float:
    """How many hull lengths (waterline) the water travels in ``iterations`` pseudo time steps at speed V."""
    V = float(V if V is not None else params["speed"]["V"])
    L = float(params["hydrostatics"]["LWL"])
    return float(iterations) * pseudo_time_step(params, cfg, V)["dt"] * V / L


def sweep_iterations(params: Dict[str, Any], cfg: Dict[str, Any], speeds: List[float], base: int) -> List[int]:
    """The budget of each speed of a sweep: ``base`` at the fastest speed (the one the mesh is sized for) and, with
    sweep.scale_iterations_with_speed, as many more at a slower speed as the water needs to pass the hull as often,
    capped at sweep.max_iteration_factor times ``base``.  The convergence policy still ends a point early."""
    sw = cfg.get("sweep") or {}
    if not speeds:
        return []
    if not sw.get("scale_iterations_with_speed", True):
        return [int(base)] * len(speeds)
    cap = float(sw.get("max_iteration_factor", 2.0))
    v_ref = max(float(v) for v in speeds)
    per_it_ref = pseudo_time_step(params, cfg, v_ref)["dt"] * v_ref
    out = []
    for v in speeds:
        per_it = pseudo_time_step(params, cfg, float(v))["dt"] * float(v)
        out.append(int(math.ceil(min(cap, max(1.0, per_it_ref / per_it)) * int(base))))
    return out


def base_for_passes(params: Dict[str, Any], cfg: Dict[str, Any], speeds: List[float], need: float = SWING_PASSES_MIN) -> int:
    """The smallest budget at the fastest speed (rounded up to 50) that lets the water pass the hull ``need`` times at
    every speed, the slower speeds given as many more as sweep_iterations gives them (one speed: its own iterations)."""
    speeds = [float(v) for v in speeds]
    scale = [b / 1000.0 for b in sweep_iterations(params, cfg, speeds, 1000)]
    k = max(need / max(hull_flow_throughs(params, cfg, 1, v), 1e-12) / max(s, 1e-9) for v, s in zip(speeds, scale))
    return int(math.ceil(k / 50.0) * 50)


def words(params: Dict[str, Any], cfg: Dict[str, Any], iterations: int, V: Optional[float] = None) -> str:
    """'3000 iterations: the water passes the hull about 74 times (pseudo time step about 0.068 s, limited by gravity; an
    estimate from Fluent's automatic rule)'."""
    ts = pseudo_time_step(params, cfg, V)
    n = hull_flow_throughs(params, cfg, iterations, V)
    return (f"{int(iterations)} iterations: the water passes the hull about {n:.0f} times (pseudo time step about {ts['dt']:.3g} s, "
            f"limited by {ts['limited_by']}; an estimate from Fluent's automatic rule)")
