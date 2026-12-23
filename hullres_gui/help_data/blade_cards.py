"""Contextual '?' help entries for the Blade Design (First Principles) workflow page."""

from __future__ import annotations

BLADE_CARD_TOPIC: dict[str, str] = {
    "HYDRODYNAMIC & WAKE INPUTS": "blade_design",
    "FOIL, SKEW, CLASS SCANTLINGS & ISO STANDARDS": "blade_design",
    "SYNTHESIZE, 3D PREVIEW & CFD VERIFICATION": "blade_design",
    "3D BLADE RESULTS, SCANTLINGS & CMM DOSSIER": "blade_design",
}

BLADE_ITEMS: dict[str, list[tuple[str, str, str]]] = {
    "HYDRODYNAMIC & WAKE INPUTS": [
        ("Propulsor architecture", "Fixed-Pitch Monobloc (FPP) or Controllable-Pitch (CPP) spherical-hub kinematics seam.", "FPP uses d_h/D ~ 0.16–0.20 and 0.25R class root scantlings; CPP uses d_h/D ~ 0.25–0.32, 0.35R scantlings, and SO(3) spindle pitch rotation."),
        ("Blade count Z / hand", "Number of blades (3 to 7, or automatic wake-adapted exploration) and rotation direction looking forward.", "Odd blade counts (Z = 5) minimize alternating thrust in single-screw wakes; twin screws typically use outward-turning pairs."),
        ("Prime-mover matching", "Free RPM (geared/electric optimum) or Fixed Engine MCR with light-running margin.", "Direct-drive two-stroke engines typically design 3–7 % light-running at calm-water trial so hull fouling moves along the layout envelope."),
    ],
    "FOIL, SKEW, CLASS SCANTLINGS & ISO STANDARDS": [
        ("2D hydrofoil synthesis", "Inverse Eppler / Prescribed-Cp custom sections or standard NACA 66 (DTMB mod) + a=0.8 mod.", "Inverse Eppler shapes each station's rooftop suction plateau and nose radius around your hull's exact circumferential wake swing, eliminating the 10–25 % excess area penalty of legacy Wageningen B-series."),
        ("Balanced tip skew & Kappel tip-rake", "Variation-diminishing F-Spline balanced skew paired with optional C2 endplate tip-rake over r/R > 0.76.", "Staggers radial entry into the 12 o'clock skeg wake peak while tip-rake acts as an endplate suppressing tip-vortex roll-up, boosting behind-hull efficiency and cutting 1×BPF pressure pulses."),
        ("Class society & ISO 484", "Embedded DNV-RU-SHIP Pt.4 Ch.5 + ABS Pt.4 Ch.3 scantlings and ISO 484-1/2 accuracy class.", "Every F-Spline variant embeds the DNV+ABS minimum thickness floor directly in its profile generator so 100 % of explored DoE designs are structurally class-compliant by construction."),
    ],
    "SYNTHESIZE, 3D PREVIEW & CFD VERIFICATION": [
        ("Parametric Optimization (Sobol + TSearch)", "Multi-stage F-Spline workflow: BladeAnalysis -> Quasi-random Sobol DoE -> Pareto Front -> Hilleary Constrained Tangent Search (TSearch) on 3D Morino BEM.", "Minimizes delivered shaft power P_D while enforcing exact thrust T == T_req, back cavitation <= 5 %, and 1×BPF hull pressure pulse <= ISO 20283-5 limit, and exports GenericBlade .pff alongside STEP CAD."),
        ("Synthesize / Optimize 3D propeller", "Executes single-pass synthesis or full Parametric F-Spline / Co-Kriging optimization and exports running STEP, unloaded CNC STEP, GenericBlade .pff, CMM CSV, PDF, and HTML.", "Single-pass takes ~4 s; full Sobol + 3D BEM TSearch optimization takes ~25–35 s without requiring an Ansys license."),
        ("Show unloaded CNC workshop shape", "Toggles between the hot/loaded running shape and the cold/unloaded workshop jig shape.", "Subtracts the 3D Tet10 FEM elastic deflection & washback twist so the physical propeller twists into exact design pitch under full MCR load."),
        ("Spindle pitch preview", "Rotates all blades rigidly in SO(3) around their radial spindle axes (-25° to +15°).", "Demonstrates off-design feathering/astern pitch kinematics for Controllable-Pitch Propellers (CPP)."),
    ],
    "3D BLADE RESULTS, SCANTLINGS & CMM DOSSIER": [
        ("Certification KPIs & Optimization Pareto", "Summary of K_T, K_Q, η_0, power saved vs Baseline 000 & Wageningen B-series, Tet10 von Mises stress, Goodman fatigue SF, spindle torque Q_s, 1×BPF pulses, and Pareto/F-Spline convergence charts.", "All checks must report PASS before releasing the unloaded STEP, GenericBlade .pff, and CMM point-normal table to manufacturing."),
    ],
}
