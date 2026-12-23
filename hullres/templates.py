"""
templates.py — tow-tank templates: an expert's set-up saved once, used by anyone for any hull.

A template is one YAML file:

    template: 1                       # format
    name: Calm-water resistance, displacement hull
    description: ...
    settings: {...}                   # a configuration patch: mesh, solver, post, domain rules ... (no hull-specific data)
    inputs: [ {key, label, kind, ...}, ... ]   # the inputs the Tow-tank page shows, in order, each with its guide text

"New from template" applies the settings over the program's defaults (``config.yaml``) and sets each input to the
template's default; the Tow-tank page then shows only those inputs, and "Expert properties" opens the rest.
"Save as template" writes the current project's expert settings with the input list. Nothing hull-specific is
written: no hull file, waterline, speed, sweep, user-drawn refinement boxes or absolute propeller position.
"""

from __future__ import annotations

import copy
import datetime as _dt
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

FORMAT = 1
SUFFIX = ".template.yaml"
EXPERT_SECTIONS = ("domain", "boundaries", "mesh", "solver", "post", "holtrop", "report", "propeller", "fluids", "stability", "sequence",
                   "powering")
# hull-specific entries that never go into a template (they belong to one hull, not to a way of working)
HULL_SPECIFIC = {
    "domain": ("bois",),
    "propeller": ("x", "y", "z", "diameter", "hub_diameter", "disks"),
    "stability": ("lcg", "kg", "tcg", "tow_height"),
    "boundaries": ("hull_groups", "face_groups", "faces"),
}

# The inputs of the Tow-tank page. kind: float | int | choice | bool | speed (value + unit + scale).
# show_if: {key: [values]} — shown only while another input has one of these values.
INPUTS: List[Dict[str, Any]] = [
    {"key": "hull.scale_ratio", "label": "Scale ratio λ (ship / model)", "kind": "float", "default": 1.0, "min": 1.0,
     "max": 500.0, "step": 1.0, "decimals": 3, "unit": "",
     "guide": "The ship is λ times the model. A ship-size hull file runs as its model at 1/λ of its size; the results are "
              "given for the model and, through ITTC-78 with the same λ, for the ship. 1 runs the hull at the file's size "
              "(a model file, or a full-scale run)."},
    {"key": "domain.symmetry", "label": "Model", "kind": "choice", "default": "auto",
     "choices": [["auto", "automatic"], ["half", "half (symmetry plane)"], ["full", "full"]],
     "guide": "Half the domain with a symmetry plane at the centre line is twice as fast and is exact for a symmetric hull "
              "in a symmetric flow. Automatic takes half only for a hull symmetric about its centre plane, upright, "
              "without drift and without a working propeller; full otherwise. The reason is shown beside it."},
    {"key": "fluids.water.type", "label": "Water", "kind": "choice", "default": "fresh",
     "choices": [["fresh", "fresh water"], ["sea", "sea water (35.165 g/kg)"], ["own", "own values"]],
     "guide": "Fresh or sea water take their density and viscosity from the ITTC table (7.5-02-01-03, 2011) at the "
              "temperature below, interpolated. 'Own values' uses the density and viscosity you type."},
    {"key": "fluids.water.temperature_c", "label": "Water temperature", "kind": "float", "default": 15.0, "min": 0.1,
     "max": 50.0, "step": 0.5, "decimals": 1, "unit": "°C", "show_if": {"fluids.water.type": ["fresh", "sea"]},
     "guide": "The temperature of the tank (model tests are usually 15-20 °C fresh water; ITTC-78 takes the ship in sea "
              "water at 15 °C)."},
    {"key": "fluids.water.density", "label": "Density", "kind": "float", "default": 998.2, "min": 500.0, "max": 2000.0,
     "step": 0.1, "decimals": 4, "unit": "kg/m³", "show_if": {"fluids.water.type": ["own"]},
     "guide": "The water's density, used for every force, the displacement and the Reynolds number."},
    {"key": "fluids.water.viscosity", "label": "Dynamic viscosity", "kind": "float", "default": 8.889e-4, "min": 1e-5,
     "max": 1e-1, "step": 1e-5, "decimals": 7, "unit": "Pa s", "show_if": {"fluids.water.type": ["own"]},
     "guide": "The water's dynamic viscosity μ (the kinematic viscosity is μ/ρ)."},
    {"key": "waterline.mode", "label": "Floating position", "kind": "choice", "default": "draft",
     "choices": [["draft", "draught and trim"], ["ap_fp", "draughts at AP and FP"], ["displacement", "displacement"]],
     "guide": "How the waterline is given: the draught from the hull's lowest point with a trim; the draughts at the aft "
              "and forward perpendiculars (they set the trim); or the displacement (the draught follows)."},
    {"key": "waterline.draft", "label": "Draught T", "kind": "float", "default": None, "min": 0.0, "max": 1e4, "step": 0.01,
     "decimals": 4, "unit": "m", "show_if": {"waterline.mode": ["draft"]},
     "guide": "The waterline height above the hull's lowest point. The hull is placed so that its lowest point is at -T."},
    {"key": "waterline.trim_deg", "label": "Trim", "kind": "float", "default": 0.0, "min": -10.0, "max": 10.0, "step": 0.05,
     "decimals": 3, "unit": "deg", "show_if": {"waterline.mode": ["draft"]},
     "guide": "Static trim, bow down positive."},
    {"key": "waterline.draft_ap", "label": "Draught at AP", "kind": "float", "default": None, "min": 0.0, "max": 1e4,
     "step": 0.01, "decimals": 4, "unit": "m", "show_if": {"waterline.mode": ["ap_fp"]},
     "guide": "The draught at the aft perpendicular, from the baseline through the hull's lowest point."},
    {"key": "waterline.draft_fp", "label": "Draught at FP", "kind": "float", "default": None, "min": 0.0, "max": 1e4,
     "step": 0.01, "decimals": 4, "unit": "m", "show_if": {"waterline.mode": ["ap_fp"]},
     "guide": "The draught at the forward perpendicular. A deeper bow is a bow-down trim. The perpendiculars are the ends "
              "of the waterline at the mean draught unless a length between perpendiculars is given (Expert properties)."},
    {"key": "waterline.displacement_t", "label": "Displacement", "kind": "float", "default": None, "min": 0.0, "max": 1e9,
     "step": 0.001, "decimals": 4, "unit": "t", "show_if": {"waterline.mode": ["displacement"]},
     "guide": "The mass of the hull as it floats, in the water chosen above; the draught follows from it."},
    {"key": "speed", "label": "Speed", "kind": "speed", "default": None,
     "guide": "The speed in m/s, knots or as a Froude number. With a scale ratio above 1 a speed in m/s or knots may be "
              "the ship's: the model then runs at V/√λ (the same Froude number). Keep the length Froude number below 0.4: "
              "this set-up is for displacement speeds."},
    {"key": "propeller.enabled", "label": "Wake at the propeller plane", "kind": "bool", "default": True,
     "guide": "Calculate the nominal wake at the propeller disk: the disk measures the flow there, it does not push. It "
              "gives the wake the propeller design data start from in a run of the resistance only."},
    {"key": "propeller.arrangement", "label": "Propellers", "kind": "choice", "default": "single",
     "choices": [["single", "one, on the centre line"], ["twin", "two, mirrored (twin screws)"]],
     "guide": "One propeller on the centre line (a single screw), or two mirrored about it (twin screws) turning opposite ways. "
              "Everything follows: the placement, the clearances, the self-propelled run (a twin pair runs in a half domain with "
              "the starboard propeller when the hull is symmetric) and the design data (Holtrop's twin-screw factors, each "
              "propeller carrying half the thrust)."},
    {"key": "propeller.twin_hand", "label": "Twin: turning", "kind": "choice", "default": "outward",
     "choices": [["outward", "outward (tops away from the centre line)"], ["inward", "inward (tops towards it)"]],
     "show_if": {"propeller.arrangement": ["twin"]},
     "guide": "Which way the twin propellers turn going ahead. Outward-turning, the usual choice: the blade tops move away "
              "from the centre line, the starboard propeller right-handed and the port one left-handed. Inward-turning: the "
              "reverse."},
    {"key": "propeller.y_over_B", "label": "Twin: shaft out y/B", "kind": "float", "default": 0.0, "min": 0.0, "max": 0.5,
     "step": 0.005, "decimals": 3, "show_if": {"propeller.arrangement": ["twin"]},
     "guide": "The starboard shaft's distance from the centre line over the waterline beam (the port one is its mirror image). "
              "0: searched with the automatic placement, between the tips the spacing apart and the tips within the beam."},
    {"key": "propeller.placement", "label": "Placement", "kind": "choice", "default": "auto",
     "choices": [["auto", "fits the stern (automatic)"], ["ratios", "as given (ratios below)"]],
     "guide": "Automatic: the disk is placed where it fits the stern, with a tip clearance to the hull and a tip "
              "immersion. As given: at the position and size the ratios below give."},
    {"key": "propeller.diameter_over_T", "label": "Diameter D/T", "kind": "float", "default": 0.5, "min": 0.2, "max": 1.2,
     "step": 0.01, "decimals": 3,
     "guide": "The propeller diameter over the draught. Single-screw merchant ships usually have 0.65 to 0.75; a smaller "
              "value leaves more clearance and loses efficiency. Automatic placement starts from it and makes it smaller "
              "until the disk fits."},
    {"key": "propeller.z_over_T", "label": "Shaft centre z/T", "kind": "float", "default": -0.6, "min": -1.0, "max": -0.1,
     "step": 0.01, "decimals": 3, "show_if": {"propeller.placement": ["ratios"]},
     "guide": "The height of the shaft centre over the draught, from the still waterline (negative: below it)."},
    {"key": "propeller.x_over_L_from_fp", "label": "Position x/L from FP", "kind": "float", "default": 1.0, "min": 0.5, "max": 1.2,
     "step": 0.005, "decimals": 4, "show_if": {"propeller.placement": ["ratios"]},
     "guide": "Where the disk is along the hull, from the forward perpendicular (0) to the aft end of the waterline (1)."},
    {"key": "propeller.hub_ratio", "label": "Hub ratio d_h/D", "kind": "float", "default": 0.18, "min": 0.1, "max": 0.35,
     "step": 0.005, "decimals": 3,
     "guide": "The hub diameter over the propeller diameter (the B-series: about 0.167 to 0.2)."},
    {"key": "propeller.model", "label": "Propulsion", "kind": "choice", "default": "none",
     "choices": [["none", "none (a towed hull)"], ["disk", "a working propeller (self-propelled)"]],
     "guide": "A towed hull gives the resistance. A working propeller solves the bare hull first, then turns a body-force "
              "disk on (the thrust and torque of its open-water curve, spread over the disk) and finds the rate of "
              "revolutions at which the thrust carries the hull: the self-propulsion point. It needs a full domain."},
    {"key": "powering.propeller_update", "label": "Propeller for the disk", "kind": "choice", "default": "after_bare_hull",
     "show_if": {"propeller.model": ["disk"]},
     "choices": [["given", "as given (the curve below)"], ["before_run", "designed before the run (Holtrop)"],
                 ["after_bare_hull", "redesigned after the bare hull (CFD resistance)"],
                 ["second_pass", "a second pass (CFD resistance, w and t)"],
                 ["synthesized_blade", "synthesized 3D blade (from Blade design)"]],
     "guide": "Which propeller the working disk carries. As given: the open-water curve and diameter below. Designed before "
              "the run: the program designs it from Holtrop and Mennen's estimate of the resistance and of w and t. Redesigned "
              "after the bare hull (the default): from the bare hull's CFD resistance, before the disk is switched on; no "
              "extra Fluent time. A second pass: then the self-propelled phase once more with the propeller recommended from "
              "the CFD resistance and the CFD's own w and t, on the same mesh and from the flow of the first pass (the bare hull "
              "is not solved again). Every option but 'as given' builds the mesh around the largest disk that fits the stern and "
              "chooses the diameter up to it (the diameter rule, or the shaft speed); a disk below 0.6 of it gets a new mesh."},
    {"key": "powering.max_passes", "label": "Passes at most", "kind": "int", "default": 2, "min": 2, "max": 3,
     "show_if": {"propeller.model": ["disk"], "powering.propeller_update": ["second_pass"]},
     "guide": "How many self-propelled passes the second-pass option may run: 2, or 3. It ends earlier when the recommended "
              "propeller changes by less than 1 % (pitch ratio, diameter and power) from the one the pass ran with."},
    {"key": "propeller.hand", "label": "Turning", "kind": "choice", "default": "right", "show_if": {"propeller.model": ["disk"]},
     "choices": [["right", "right-handed"], ["left", "left-handed"]],
     "guide": "Which way the propeller turns: right-handed turns clockwise seen from aft looking forward, left-handed the "
              "other way; it sets the direction of the swirl."},
    {"key": "propeller.open_water.source", "label": "Open-water curve", "kind": "choice", "default": "bseries",
     "show_if": {"propeller.model": ["disk"], "powering.propeller_update": ["given"]},
     "choices": [["bseries", "Wageningen B-series"], ["file", "a file (J, KT, KQ)"], ["table", "a table in the project file"],
                 ["synthesized_blade", "Synthesized 3D blade (Blade design)"]],
     "guide": "Where K_T and K_Q against J come from: a propeller of the Wageningen B-series (blades, area ratio, pitch "
              "ratio below), or measured curves of your own propeller (a table, or a CSV file with the columns J, KT, KQ)."},
    {"key": "propeller.open_water.file", "label": "Curve file", "kind": "file", "default": None,
     "show_if": {"propeller.model": ["disk"], "propeller.open_water.source": ["file"], "powering.propeller_update": ["given"]},
     "guide": "A CSV file of your propeller's open-water curve: a header naming the columns J, KT and KQ, then one row per "
              "advance ratio (K_T falling to zero). A table can also be written into the project file as "
              "propeller.open_water.table: [[J, KT, KQ], ...]."},
    {"key": "propeller.open_water.Z", "label": "Blades Z", "kind": "int", "default": 4, "min": 2, "max": 7,
     "show_if": {"propeller.model": ["disk"], "powering.propeller_update": ["given"]},
     "guide": "The number of blades: of the B-series propeller (2 to 7), or of your propeller, for the ship's powering."},
    {"key": "propeller.open_water.AE_A0", "label": "Area ratio AE/A0", "kind": "float", "default": 0.55, "min": 0.3, "max": 1.05,
     "step": 0.01, "decimals": 3, "show_if": {"propeller.model": ["disk"], "propeller.open_water.source": ["bseries"], "powering.propeller_update": ["given"]},
     "guide": "The expanded blade area over the disk area (0.30 to 1.05 in the series)."},
    {"key": "propeller.open_water.P_D", "label": "Pitch ratio P/D", "kind": "float", "default": 1.0, "min": 0.5, "max": 1.4,
     "step": 0.01, "decimals": 3, "show_if": {"propeller.model": ["disk"], "powering.propeller_update": ["given"]},
     "guide": "The pitch over the diameter at 0.7 R (0.5 to 1.4 in the B-series). For your own curve it enters the ship's "
              "powering only."},
    {"key": "propeller.open_water.chord_07_over_D", "label": "Chord at 0.7 R / D", "kind": "float", "default": 0.0, "min": 0.0,
     "max": 1.0, "step": 0.005, "decimals": 4, "show_if": {"propeller.model": ["disk"], "propeller.open_water.source": ["file", "table"], "powering.propeller_update": ["given"]},
     "guide": "The blade's chord at 0.7 of the radius, over the diameter. With the thickness and the test's Reynolds number it "
              "gives the ITTC-78 scale correction of your curve for the ship's powering; 0: not given (no correction, and the "
              "report says so). The B-series takes it from its own tables."},
    {"key": "propeller.open_water.thickness_07_over_c", "label": "Thickness / chord at 0.7 R", "kind": "float", "default": 0.0,
     "min": 0.0, "max": 0.3, "step": 0.002, "decimals": 4,
     "show_if": {"propeller.model": ["disk"], "propeller.open_water.source": ["file", "table"], "powering.propeller_update": ["given"]},
     "guide": "The blade section's largest thickness over its chord at 0.7 of the radius; 0: not given."},
    {"key": "propeller.open_water.test_reynolds", "label": "Reynolds number of the test", "kind": "float", "default": 0.0,
     "min": 0.0, "max": 1.0e8, "step": 1.0e4, "decimals": 0,
     "show_if": {"propeller.model": ["disk"], "propeller.open_water.source": ["file", "table"], "powering.propeller_update": ["given"]},
     "guide": "The Reynolds number of your curve's open-water test, at 0.7 R: chord times the section's speed "
              "sqrt(V_A^2 + (0.7 pi n D)^2) over the kinematic viscosity. ITTC asks for at least 200 000. 0: not given."},
    {"key": "propeller.tip_clearance_over_D", "label": "Tip clearance to the hull", "kind": "float", "default": 0.25, "min": 0.1,
     "max": 0.6, "step": 0.01, "decimals": 3,
     "guide": "The smallest distance from the blade tips to the hull, over the diameter, that the automatic placement keeps "
              "and the checks ask for. ABS calls 25 % of D the accepted standard; DNV asks (0.24 - 0.01 Z) D for a single "
              "screw (0.20 D for four blades). Less clearance raises the pressure pulses on the hull."},
    {"key": "propeller_design.max_diameter_over_T", "label": "Largest diameter D/T", "kind": "float", "default": 0.75, "min": 0.3,
     "max": 1.0, "step": 0.01, "decimals": 3,
     "guide": "The largest propeller the design data look at, over the draught; the stern's room may allow less. MAN's "
              "upper limits: 0.65 for bulk carriers and tankers, 0.75 for container ships, 0.85 for ro-pax."},
    {"key": "propeller_design.shaft_rpm", "label": "Shaft speed (0: free)", "kind": "float", "default": 0.0, "min": 0.0,
     "max": 3000.0, "step": 1.0, "decimals": 1,
     "guide": "The engine's (or the gearbox's) output speed, in revolutions per minute, at the ship's scale (the model turns "
              "√λ times faster). Given: the design finds the best diameter at that speed (0.95 of the open-water optimum for a "
              "single screw, 0.97 for twin, for the behind condition, at most the largest that fits the stern), and a working "
              "disk the program designs gets it. 0: the speed is free; the diameter follows the diameter rule, and the shaft "
              "speed the design recommends is given as a note (the set-up checks, the run's log, the Results page and the "
              "reports), for the ship and the model."},
    {"key": "propeller_design.diameter_rule", "label": "Diameter (no shaft speed)", "kind": "choice", "default": "efficiency",
     "choices": [["efficiency", "smallest within the tolerance of the best"], ["largest", "the largest that fits"]],
     "guide": "How the diameter is chosen when no shaft speed is given. With the speed free, a larger propeller turning slower is "
              "always a little more efficient, so the best is the largest that fits. 'Smallest within the tolerance': the "
              "design is made at diameters from the largest that fits downward and keeps the smallest whose efficiency eta_D is "
              "within the tolerance of the best: a lightly loaded propeller gets noticeably smaller (more clearance to the hull, "
              "lower pressure pulses) for almost no power, a heavily loaded one stays near the largest. 'The largest that fits': "
              "as before 0.19.0."},
    {"key": "propeller_design.diameter_tolerance", "label": "Tolerance on eta_D", "kind": "float", "default": 0.01, "min": 0.001,
     "max": 0.05, "step": 0.001, "decimals": 3, "show_if": {"propeller_design.diameter_rule": ["efficiency"]},
     "guide": "The share of the best quasi-propulsive efficiency eta_D that a smaller diameter may give up: 0.01 is 1 %."},
    {"key": "propeller_design.wake_source", "label": "Wake for the design", "kind": "choice", "default": "auto",
     "choices": [["auto", "the self-propulsion point, else Holtrop"], ["holtrop", "Holtrop 1984"],
                 ["cfd_nominal", "the CFD nominal wake"]],
     "guide": "Where the wake fraction, thrust deduction and relative rotative efficiency come from. Automatic: the CFD "
              "self-propulsion point when the run has one, else Holtrop's 1984 formulas. The CFD nominal wake is the towed "
              "hull's: the effective wake the working propeller sees is usually lower, so it is an upper estimate."},
    {"key": "propeller_design.cavitation_line", "label": "Cavitation limit", "kind": "choice", "default": "5",
     "choices": [["5", "Burrill, 5 % back cavitation"], ["10", "Burrill, 10 % back cavitation"]],
     "guide": "The line of Burrill's chart the blade area must stay below. 5 %: the traditional merchant-ship limit; 10 %: "
              "what ABS finds more appropriate for modern aerofoil sections."},
    {"key": "propeller_design.shaft_efficiency", "label": "Shaft efficiency", "kind": "float", "default": 0.99, "min": 0.9,
     "max": 1.0, "step": 0.005, "decimals": 3,
     "guide": "Delivered over brake power. MAN: about 0.99 for a directly coupled engine and a short shaft, 0.98 for a long "
              "shaft, 0.95 to 0.96 with a reduction gear."},
    {"key": "propeller_design.sea_margin", "label": "Sea margin", "kind": "float", "default": 0.15, "min": 0.0, "max": 0.5,
     "step": 0.01, "decimals": 3,
     "guide": "The extra power for wind, waves and fouling in service, as a fraction (MAN: typically 10 to 30 %, 15 % as a "
              "first estimate)."},
    {"key": "propeller_design.engine_margin", "label": "Engine margin", "kind": "float", "default": 0.10, "min": 0.0, "max": 0.5,
     "step": 0.01, "decimals": 3,
     "guide": "The share of the engine's rating kept in reserve: the specified rating is the service power over (1 - this) "
              "(MAN: typically 10 %)."},
]
INPUT_KEYS = [i["key"] for i in INPUTS]


# ---------------------------------------------------------------------------------------------------- dotted keys
def get_key(cfg: dict, key: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_key(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    node = cfg
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = node[part] = {}
        node = nxt
    node[parts[-1]] = value


def deep_merge(base: dict, patch: dict) -> dict:
    """``patch`` over ``base`` (a new dict); dicts merge, everything else replaces."""
    out = copy.deepcopy(base)
    for k, v in (patch or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def input_spec(key: str, template: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    for i in (template or {}).get("inputs") or INPUTS:
        if i.get("key") == key:
            return i
    return None


def visible(spec: dict, cfg: dict) -> bool:
    """Whether an input is shown for this configuration (its show_if condition)."""
    for k, values in (spec.get("show_if") or {}).items():
        if current_value(cfg, k) not in values:
            return False
    return True


def current_value(cfg: dict, key: str) -> Any:
    """An input's value in the configuration; 'waterline.mode' is read from which waterline inputs are set."""
    if key == "waterline.mode":
        wl = cfg.get("waterline") or {}
        if wl.get("draft_ap") is not None and wl.get("draft_fp") is not None:
            return "ap_fp"
        if wl.get("draft") is None and wl.get("displacement_t") is not None:
            return "displacement"
        return "draft"
    if key == "propeller_design.diameter_rule":
        return get_key(cfg, key) or "efficiency"
    if key == "fluids.water.type":
        return get_key(cfg, key) or "own"          # no type: the density and viscosity as written
    if key == "powering.propeller_update":
        return get_key(cfg, key) or "given"        # a project from before 0.19.0: the propeller given
    return get_key(cfg, key)


# ------------------------------------------------------------------------------------------------------ templates
def default_template() -> Dict[str, Any]:
    """The template that ships with hullres: today's rules (the program's defaults) and the standard inputs."""
    return {"template": FORMAT, "name": "Calm-water resistance, displacement hull",
            "description": "Bare-hull resistance in calm water at displacement speeds (length Froude number below 0.4), "
                           "model or full scale. Mesh, domain, boundary conditions, solver and post-processing follow the "
                           "program's rules for the hull and the speed. Fresh water at 15 °C unless you choose otherwise.",
            "settings": {"fluids": {"water": {"type": "fresh", "temperature_c": 15.0}}, "domain": {"symmetry": "auto"}},
            "inputs": copy.deepcopy(INPUTS), "builtin": True}


def expert_settings(cfg: dict, sections: Iterable[str] = EXPERT_SECTIONS) -> Dict[str, Any]:
    """The way-of-working part of a configuration, without anything that belongs to one hull."""
    out: Dict[str, Any] = {}
    for sec in sections:
        val = cfg.get(sec)
        if not isinstance(val, dict):
            continue
        val = copy.deepcopy(val)
        for k in HULL_SPECIFIC.get(sec, ()):
            val.pop(k, None)
        if sec == "fluids":
            water = val.get("water") or {}
            if str(water.get("type") or "own") in ("fresh", "sea"):     # the table gives these: keep the choice only
                water.pop("density", None)
                water.pop("viscosity", None)
            if not water.get("table_file"):
                water.pop("table_file", None)
        out[sec] = val
    return out


def make(cfg: dict, name: str, description: str = "", inputs: Optional[List[dict]] = None, author: str = "") -> Dict[str, Any]:
    return {"template": FORMAT, "name": str(name).strip() or "Template", "description": str(description or ""),
            "author": str(author or ""), "created": _dt.date.today().isoformat(),
            "settings": expert_settings(cfg), "inputs": copy.deepcopy(inputs if inputs is not None else INPUTS)}


def save(template: Dict[str, Any], path: str | Path) -> Path:
    from .progress import atomic_write_text

    path = Path(path)
    if not path.name.endswith(SUFFIX):
        stem = path.name
        for ext in (".yaml", ".yml", ".template"):
            if stem.lower().endswith(ext):
                stem = stem[:-len(ext)]
                break
        path = path.with_name((stem or "template") + SUFFIX)
    data = {k: v for k, v in template.items() if k != "builtin"}
    atomic_write_text(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def load(path: str | Path) -> Dict[str, Any]:
    """Read and check a template file; a ValueError says what is wrong with it."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path.name} is not a readable template: {exc}") from exc
    if not isinstance(data, dict) or data.get("template") != FORMAT:
        raise ValueError(f"{path.name} is not a template of this program (format {FORMAT})")
    if not isinstance(data.get("settings", {}), dict):
        raise ValueError(f"{path.name}: 'settings' must be a mapping")
    inputs = data.get("inputs") or []
    if not isinstance(inputs, list) or not all(isinstance(i, dict) and isinstance(i.get("key"), str) for i in inputs):
        raise ValueError(f"{path.name}: 'inputs' must be a list of inputs, each with a key")
    data.setdefault("name", path.name[: -len(SUFFIX)] if path.name.endswith(SUFFIX) else path.stem)
    data["path"] = str(path)
    return data


def apply(template: Dict[str, Any], base_cfg: dict) -> dict:
    """A new project's configuration: the template's settings over ``base_cfg`` (the program's defaults), then each
    input's default where neither gives a value."""
    cfg = deep_merge(base_cfg, template.get("settings") or {})
    for spec in template.get("inputs") or []:
        key, default = spec.get("key"), spec.get("default")
        if default is None or key in ("speed", "waterline.mode"):
            continue
        if get_key(cfg, key) is None:                 # the template's settings win; a default only fills a gap
            set_key(cfg, key, copy.deepcopy(default))
    cfg["template"] = {"name": template.get("name"), "path": template.get("path"),
                       "inputs": [i.get("key") for i in template.get("inputs") or [] if i.get("key")]}
    return cfg


def available(folder: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """The built-in template, then every readable template in ``folder`` (unreadable files are listed with the reason)."""
    out = [default_template()]
    if folder and Path(folder).is_dir():
        for p in sorted(Path(folder).glob("*" + SUFFIX)):
            try:
                out.append(load(p))
            except ValueError as exc:
                out.append({"name": p.name, "path": str(p), "error": str(exc)})
    return out
