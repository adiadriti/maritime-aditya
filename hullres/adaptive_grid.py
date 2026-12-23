"""Cell-budgeted global mesh refinement for hull resistance.

Coarsen the base spacing only if the current resolution exceeds the budget.
The optional fourth solve is conditional on the three measured outputs.
"""

from __future__ import annotations

import hashlib
import json
import math

RATIO = 1.30


def plan(params, max_cells, target_pct, auto_extend):
    from .refine import estimate_cells

    if (
        type(max_cells) is not int
        or not 50_000 <= max_cells <= 500_000_000
        or not 0.1 <= target_pct <= 10
        or type(auto_extend) is not bool
    ):
        raise ValueError("Invalid refinement budget or GCI target")
    original = float(params["mesh_sizes"]["size_factor"])
    if not math.isfinite(original) or original <= 0:
        raise ValueError("A positive base mesh size is required")

    def cells(f):
        n = estimate_cells(params, f)
        if not math.isfinite(n) or n <= 0:
            raise ValueError("No usable cell estimate for the current geometry")
        return math.ceil(n)

    # Preserve the user's size as the medium level where possible. Reserve
    # capacity for the optional fourth level even though it may never run.
    power = 2 if auto_extend else 1
    lo = max(0.15 * RATIO**power, original)
    hi = 5 / RATIO
    if cells(lo / RATIO**power) > max_cells and hi >= lo:
        for _ in range(48):
            mid = (lo + hi) * 0.5
            if cells(mid / RATIO**power) > max_cells:
                lo = mid
            else:
                hi = mid
        lo = hi
    names = ["coarse", "medium", "fine"] + (["extra"] if auto_extend else [])
    rows = []
    for i, name in enumerate(names):
        f = math.ceil(lo * RATIO ** (1 - i) * 1.0e7) / 1.0e7
        rows.append(dict(name=name, factor=f, cells=cells(f), enabled=i < 3))
    allowed = all(0.15 <= r["factor"] <= 5 and r["cells"] <= max_cells for r in rows)
    if not allowed:
        message = "The cell limit cannot fit this study in the supported size range. Raise the budget or adjust the base mesh."
    else:
        message = "Three grids with fixed hull prism height. Cell counts are estimates. The solver checks the measured count before solving."
        if lo > original + 1.0e-6:
            message += " The medium spacing was increased to fit the budget."
        if auto_extend:
            message += (
                " A fourth grid is conditional on the measured resistance trend and remaining capacity."
            )
    return dict(
        levels=rows,
        max_cells=max_cells,
        target_pct=target_pct,
        auto_extend=auto_extend,
        can_apply=allowed,
        message=message,
    )


def config(proposal):
    if not proposal["can_apply"]:
        raise ValueError("The study exceeds its budget")
    return dict(
        levels={r["name"]: r["factor"] for r in proposal["levels"] if r["enabled"]},
        run_levels=["coarse", "medium", "fine"],
        adaptive={key: proposal[key] for key in ("max_cells", "target_pct", "auto_extend")},
    )


def decision(rows, settings):
    """Only spend an extra solve when three independent levels support that action."""
    from .refine import gci_from_rows

    def result(action, reason, **data):
        return dict(action=action, reason=reason, **data)

    if not settings:
        return None
    if len(rows) < 3:
        return result("collect", "Three solved grids are needed to estimate spatial uncertainty.")
    last = rows[-3:]
    if any(r.get("stopped") or not r.get("settled") for r in last):
        return result(
            "review",
            "One or more solves lack both residual and drag convergence. Resolve iteration error first.",
        )
    if any(
        not r.get("cell_count") or r.get("C_T") is None or not math.isfinite(r["C_T"]) or r["C_T"] <= 0
        for r in last
    ):
        return result("review", "Missing grid sizes or invalid total resistance coefficients.")
    counts = [r["cell_count"] for r in last]
    if any(b / a < 1.1**3 for a, b in zip(counts, counts[1:])):
        return result("review", "The measured grids are too similar or out of order.")
    stats = gci_from_rows(last, "C_T") or {}
    if stats.get("condition") != "monotonic convergence" or not (stats.get("R") or 0) > 0:
        return result(
            "review", "Resistance did not converge monotonically. Inspect the model and mesh quality."
        )
    pct = stats.get("gci_fine")
    if pct is None or not math.isfinite(pct):
        return result("review", "No usable resistance uncertainty estimate.")
    pct *= 100
    reliable = not stats.get("p_limited") and 0 < (stats.get("p") or 0) <= 2.000001
    if reliable and pct <= settings["target_pct"]:
        return result("met", "The fine-grid resistance GCI meets the requested spatial target.", gci_pct=pct)
    if len(rows) >= 4 or not settings["auto_extend"]:
        return result(
            "review", "Study limit reached. Check observed order and uncertainty before accepting this mesh."
        )
    factor = math.ceil(last[-1]["factor"] / RATIO * 1.0e7) / 1.0e7
    projected = math.ceil(counts[-1] * max(RATIO**3, counts[-1] / counts[-2]))
    if factor < 0.15 or projected > settings["max_cells"]:
        return result(
            "budget",
            "A fourth grid would exceed the supported spacing or cell budget.",
            estimated_cells=projected,
        )
    return result(
        "extend",
        "Run one extra grid to check the estimated error or apparent order.",
        factor=factor,
        estimated_cells=projected,
    )


def project_plan(sess, request, *, apply=False):
    from hullres_api.session import _fast_cell_count_params

    with sess._lock:
        sess.require_idle()
        p = sess.prj
        if p.full is None or p.hyd is None:
            raise ValueError("Import a valid hull and calculate hydrostatics first.")
        params = _fast_cell_count_params(p, sess._cached_features())
        proposal = plan(params, request.max_cells, request.target_pct, request.auto_extend)
        identity = [str(sess.work_dir()), p.cfg, p.draft, p.speed_ms, params, proposal]
        h = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str, allow_nan=False).encode())
        h.update(p.full.vertices.tobytes())
        h.update(p.full.faces.tobytes())
        proposal["token"] = h.hexdigest()
        if apply:
            if request.token != proposal["token"]:
                raise RuntimeError("The hull, settings or plan changed. Preview again.")
            p.cfg.setdefault("mesh", {})["refinement"] = config(proposal)
            sess._mesh_details_cache = (None, {})
            p.touch("mesh")
        return proposal
