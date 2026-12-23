"""
tank_inputs.py — the rows of the Tow tank page's input tree and their guide text: the template inputs
(``hullres.templates.INPUTS``) and a few rows of the page itself, in their groups. Plain data, shared by the page and
the help library (the guide links each input to its field).
"""

from __future__ import annotations

from typing import Any, Dict, List

from hullres import templates as tpl

# rows of the input tree that are not template inputs: (key, label, guide)
EXTRA_INPUTS: List[Dict[str, Any]] = [
    {"key": "speed.at_scale", "label": "Speed given for",
     "guide": "With a scale ratio above 1: whether the speed above is the model's or the ship's. A ship speed in m/s or "
              "knots runs as V/√λ on the model, at the same Froude number. A Froude number is the same at both scales."},
    {"key": "sweep.enabled", "label": "Resistance curve",
     "guide": "Several speeds on one mesh, made for the highest speed: the resistance as a curve against speed. One "
              "solve per speed."},
    {"key": "sweep.speed_min", "label": "Lowest speed", "guide": "The lowest speed of the curve, in the unit of the speed."},
    {"key": "sweep.speed_max", "label": "Highest speed", "guide": "The highest speed of the curve; the mesh is made for it."},
    {"key": "sweep.n_speeds", "label": "Number of speeds", "guide": "How many speeds, evenly spread from the lowest to the highest."},
]
GROUPS = [("Scale and model", ["hull.scale_ratio", "domain.symmetry"]),
          ("Water", ["fluids.water.type", "fluids.water.temperature_c", "fluids.water.density", "fluids.water.viscosity"]),
          ("Floating position", ["waterline.mode", "waterline.draft", "waterline.trim_deg", "waterline.draft_ap",
                                 "waterline.draft_fp", "waterline.displacement_t"]),
          ("Speed", ["speed", "speed.at_scale", "sweep.enabled", "sweep.speed_min", "sweep.speed_max", "sweep.n_speeds"]),
          ("Propeller", ["powering.propeller_update", "powering.max_passes",
                         "propeller.arrangement", "propeller.twin_hand", "propeller.y_over_B", "propeller.placement", "propeller.diameter_over_T", "propeller.z_over_T", "propeller.x_over_L_from_fp",
                         "propeller.hub_ratio", "propeller.tip_clearance_over_D", "propeller.hand", "propeller.open_water.source", "propeller.open_water.file",
                         "propeller.open_water.Z",
                         "propeller.open_water.AE_A0", "propeller.open_water.P_D", "propeller.open_water.chord_07_over_D",
                         "propeller.open_water.thickness_07_over_c", "propeller.open_water.test_reynolds"]),
          ("Propeller design data", ["propeller_design.max_diameter_over_T", "propeller_design.shaft_rpm", "propeller_design.diameter_rule",
                                     "propeller_design.diameter_tolerance", "propeller_design.wake_source",
                                     "propeller_design.cavitation_line", "propeller_design.shaft_efficiency", "propeller_design.sea_margin",
                                     "propeller_design.engine_margin"])]
SWEEP_KEYS = ("sweep.speed_min", "sweep.speed_max", "sweep.n_speeds")


def input_specs() -> Dict[str, Dict[str, Any]]:
    """Every row of the input tree: the template inputs and the extra rows, by key."""
    out = {i["key"]: i for i in tpl.INPUTS}
    out.update({i["key"]: i for i in EXTRA_INPUTS})
    return out


def guide_html() -> str:
    """The guide of the Tow tank page: the four steps and every input with a link back to it (help panel)."""
    specs = input_specs()
    parts = ["<p>A towing-tank run in four steps: open the hull, give its conditions, run, read the results. Every input "
             "below links to its field on the Tow tank page.</p>",
             "<p><b>What the run computes</b> (step 3): the resistance only, with the wake at the propeller disk calculated "
             "(the disk measures the flow, it does not push), or the resistance and the self-propulsion point (a working "
             "propeller disk, after the bare hull). Both give the propeller design data.</p>"]
    for grp, keys in GROUPS:
        parts.append(f"<p><b>{grp}</b></p><ul>")
        for k in keys:
            s = specs.get(k)
            if s:
                parts.append(f"<li><a href='input:{k}'>{s['label']}</a> — {s.get('guide', '')}</li>")
        parts.append("</ul>")
    return "".join(parts)


def guide_rows() -> List[tuple]:
    """(key, label, guide) of every row, in the order of the groups."""
    specs = input_specs()
    return [(k, specs[k]["label"], specs[k].get("guide", "")) for _g, keys in GROUPS for k in keys if k in specs]
