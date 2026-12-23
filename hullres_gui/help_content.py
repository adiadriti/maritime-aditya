"""Help topics for the sidebar (see help.py for the format): the pages in the order of the navigation, the
reports and the glossary."""
from .help_glossary import TOPICS as _GLOSSARY
from .help_pages_run import TOPICS as _RUN
from .help_pages_setup import TOPICS as _SETUP

GROUPS = ["Getting started", "Tow tank", "Geometry", "Waterline", "Domain & BOI", "Boundaries", "Mesh", "Solve", "Results", "Blade design",
          "Studies", "Runs", "Checks", "Reports", "Glossary"]
_BLADE_TOPICS = [{
    "id": "blade_design",
    "group": "Blade design",
    "title": "First-principles marine propeller design",
    "keys": ["propeller", "blade", "lifting line", "lerbs", "eppler", "bem", "morino", "fem", "dnv", "abs", "iso 484", "cpp", "spindle", "step", "cmm"],
    "what": "Synthesizes a complete 3-D wake-adapted marine propeller from the hull's resistance, stern clearances and 3-component CFD wake field — without relying on legacy Wageningen B-series geometry.",
    "why": "Standard-series propellers use 1930s outer ogival sections that cavitate early in real ship wakes and require 10–25 % excess blade area. Direct variational lifting-line + inverse rooftop-Cp foils + 3-D Morino surface-panel BEM + 3-D Tet10 solid FEM produce higher efficiency, lower hull pressure pulses, class-compliant thickness, and hydro-elastically pre-deformed workshop STEP & CMM files.",
    "read": "Check that Class Scantlings report PASS, Goodman seawater fatigue safety factor >= 1.5, and 1xBPF hull pressure pulse stays below the ISO 20283-5 limit before exporting the unloaded CNC STEP and CMM point-normal CSV.",
}]
TOPICS = sorted(_SETUP + _RUN + _BLADE_TOPICS + _GLOSSARY, key=lambda t: GROUPS.index(t["group"]))
