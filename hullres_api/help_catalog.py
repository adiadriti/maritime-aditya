"""
help_catalog.py — Exhaustive Engineering Help, Terms, Physical Significance, Outputs Gained & Workstation Readiness Catalog
for Adriti Maritime Studio v0.40.0 (5-Tab Unified Naval Hydrodynamics, Propulsor BEM/FEM, Maneuvering & Seakeeping Architecture).

Every section, card, expert drawer, 3D viewport tool, interactive chart, and TopBar/Wizard button across Tabs 1–5
synchronizes live to its exact Help topic and documents:
  1. What This Section Does (`what`)
  2. Engineering Significance — Why It Matters (`why`)
  3. Outputs & Deliverables Gained (`outputs`)
  4. Recommended Workflow & Typical Values (`read`)
  5. All Terms, Parameters & Readouts Explained (`cards`)
"""

from __future__ import annotations

import os
import platform
import shutil
import socket
import sys
from typing import Any, Dict, List, Optional

from hullres import checks as checks_mod
from .features import VALIDATION_WORKSPACE

GROUPS_ORDER: List[str] = ['Workspace & TopBar',
 'Central 3D Viewport & Opacity',
 '1 · Hull & Domain Studio',
 '2 · Tow Tank CFD Studio',
 '3 · Propulsor 3D & CAD',
 '4 · Self-Propulsion & Spiral',
 '5 · Dynamics & Seakeeping',
 '4 · Studies & Run Database',
 '5 · Engineering Reports Hub',
 'System & Requirements',
 'Naval Architecture & CFD Theory']

STUDIO_DEFAULT_GROUPS: Dict[str, List[str]] = {'hull': ['1 · Hull & Domain Studio',
          'Central 3D Viewport & Opacity',
          'Workspace & TopBar',
          'System & Requirements',
          'Naval Architecture & CFD Theory'],
 'cfd': ['2 · Tow Tank CFD Studio',
         'Central 3D Viewport & Opacity',
         'Workspace & TopBar',
         'System & Requirements',
         'Naval Architecture & CFD Theory'],
 'propulsor': ['3 · Propulsor 3D & CAD',
               'Central 3D Viewport & Opacity',
               'Workspace & TopBar',
               '4 · Self-Propulsion & Spiral',
               'System & Requirements',
               'Naval Architecture & CFD Theory'],
 'selfprop': ['4 · Self-Propulsion & Spiral',
              '2 · Tow Tank CFD Studio',
              '3 · Propulsor 3D & CAD',
              '4 · Studies & Run Database',
              'Workspace & TopBar'],
 'dynamics': ['5 · Dynamics & Seakeeping',
              '2 · Tow Tank CFD Studio',
              'Central 3D Viewport & Opacity',
              'Workspace & TopBar',
              'Naval Architecture & CFD Theory'],
 'studies': ['4 · Studies & Run Database',
             '4 · Self-Propulsion & Spiral',
             '5 · Engineering Reports Hub',
             '2 · Tow Tank CFD Studio',
             'Workspace & TopBar',
             'System & Requirements'],
 'reports': ['5 · Engineering Reports Hub',
             '4 · Self-Propulsion & Spiral',
             '5 · Dynamics & Seakeeping',
             '2 · Tow Tank CFD Studio',
             '3 · Propulsor 3D & CAD',
             '4 · Studies & Run Database']}

STUDIO_OVERVIEW_TOPIC: Dict[str, str] = {'hull': 's1_hull_cad',
 'cfd': 's2_speed_motion_waves',
 'propulsor': 's3_operating_point',
 'selfprop': 's4_coupled_selfprop_spiral',
 'dynamics': 's5_stanag_shol_twin_mmg',
 'studies': 's4_active_study',
 'reports': 's5_reports_hub'}

CARD_TOPICS: Dict[str, str] = {'HULL CAD & ORIENTATION': 's1_hull_cad',
 'CAD COORDINATE AXES & UNIT FACTOR': 's1_hull_cad',
 'DRAFT, TRIM, WATER & STABILITY': 's1_waterline_stability',
 'CG (LCG, KG, TCG), LPP & TOW HEIGHT': 's1_waterline_stability',
 'DOMAIN, BOIS & PROPELLER PLANE': 's1_domain_bois',
 'FLUENT BOUNDARY TYPES & FACE GROUPS': 's1_boundaries_prop_plane',
 'STERN PROPELLER PLANE & WAKE GRID': 's1_boundaries_prop_plane',
 'MESH SIZING, Y+ PRISMS & GCI': 's1_mesh_yplus_gci',
 'ALL 9 BASE SIZES, FREE-SURFACE PRISMS & CORES': 's1_mesh_advanced_gci',
 'VOF INTERFACE ADAPTION, BEACH & GCI STUDY': 's1_mesh_advanced_gci',
 'HYDROSTATICS': 's1_analytics_hydro',
 'HULL FEATURES': 's1_analytics_features',
 'EFFECTIVE MESH & Y+': 's1_analytics_mesh',
 'SPEED, MOTION & SEA STATE': 's2_speed_motion_waves',
 'SELF-PROPULSION & SPEED SWEEP': 's2_selfprop_sweep',
 'B-SERIES PARAMETERS & POWERING MARGINS': 's2_selfprop_sweep',
 'SOLVER, NUMERICS & BATCH QUEUE': 's2_solver_numerics_queue',
 'ADVANCED FLUENT TURBULENCE, VOF & URFS': 's2_solver_advanced_numerics',
 'CONVERGENCE MARKS & AUTO-STOP': 's2_solver_advanced_numerics',
 'OVERNIGHT BATCH RUN QUEUE': 's2_analytics_queue_gallery',
 'RESULTS & THEORY': 's2_analytics_results',
 'INTERACTIVE CFD': 's2_analytics_interactive',
 'SWEEP & QUEUE': 's2_analytics_queue_gallery',
 'FLOW PLOTS': 's2_analytics_queue_gallery',
 'OPERATING POINT & PROPULSOR TYPE': 's3_operating_point',
 'SHAFT INCLINATION, TWIN OFFSET, LRM & RANS–BEM': 's3_operating_point',
 'FOIL, SKEW, RAKE, NOZZLES & ESDS': 's3_foil_skew_nozzle_esd',
 'CLASS, ICE, ISO 484 & OPTIMIZER': 's3_class_ice_optimizer',
 'INTERACTIVE PLOTS': 's3_analytics_plots',
 'RADIAL NURBS & FILLET': 's3_analytics_nurbs',
 'KPIS & CAD EXPORTS': 's3_analytics_cad_openusd',
 '3D CAD & FOUNDRY EXPORTS': 's3_analytics_cad_openusd',
 'NURBS CAD & ISO 484 EXPORTS': 's3_analytics_cad_openusd',
 'RADIAL STATIONS': 's3_analytics_stations',
 'ACTIVE PARAMETRIC STUDY': 's4_active_study',
 'CREATE NEW PARAMETRIC STUDY': 's4_create_study',
 'PARAMETRIC STUDY DESIGN MATRIX': 's4_analytics_matrix',
 'SIMULATION RUN DATABASE': 's4_analytics_rundb',
 'PARAMETRIC RUN LEDGER': 's4_analytics_rundb',
 'RUN DATABASE': 's4_analytics_rundb',
 'HYDROSTATIC PARTICULARS & FORM COEFFICIENTS': 's1_analytics_hydro',
 'UI COMPLEXITY TIERS': 'ws_ui_tiers_wizard',
 'SIMULATION SCALE REGIME': 's1_scale_regime',
 'MODEL-SCALE VS FULL-SCALE': 's1_scale_regime',
 'OPEN-CHANNEL INCIDENT WAVES': 's2_open_channel_waves',
 'WMO SEA STATE PRESETS': 's2_open_channel_waves',
 'INCIDENT WAVE SPECTRUM': 's2_open_channel_waves',
 'HULL STANDARDS & IMO QUALIFICATION': 's2_hull_qualification_imo',
 'LIVE TELEMETRY': 's2_live_telemetry',
 'LIVE SOLVER TELEMETRY': 's2_live_telemetry',
 'IMPORT & SIMULATE CLIENT PROPELLER': 's3_client_propeller_import',
 'IMPORT CLIENT BLADE': 's3_client_propeller_import',
 'DESIGN ADRITI BLADE': 's3_operating_point',
 'PROPULSOR STANDARDS & CLASS QUALIFICATION': 's3_propulsor_qualification_benchmark',
 'IMPORTED CLIENT PROPELLER QUALIFICATION': 's3_propulsor_qualification_benchmark',
 'BEFORE VS. AFTER: ADRITI VS. IMPORTED CLIENT BLADE': 's3_propulsor_qualification_benchmark',
 'WAKE-ADAPTED 3D BLADE VS. UNIFORM OPEN-WATER': 's3_wake_vs_openwater',
 'WAKE-ADAPTED VS. OPEN-WATER': 's3_wake_vs_openwater',
 'OPEN-WATER CHARACTERISTICS': 's3_openwater_mrf_signoff',
 'PYFLUENT 3D OPEN-WATER MRF SIGN-OFF': 's3_openwater_mrf_signoff',
 '3D BEFORE VS. AFTER': 's3_before_after_3d_comparator',
 'SYNCHRONIZED 3D BEFORE VS. AFTER': 's3_before_after_3d_comparator',
 'MESH CUTS': 'vp_mesh_cuts_slicer',
 '3D PRE-MESH SIZING PREVIEW': 'vp_mesh_cuts_slicer',
 'ENGINEERING REPORTS HUB': 's5_reports_hub',
 'UNIFIED MASTER DOSSIER': 's5_reports_hub',
 'DISCIPLINE REPORTS': 's5_discipline_reports',
 'EXPORT HTML & REPORT FILES': 's5_export_bundle',
 'FOSSEN 6-DOF': 's2_fossen_maneuvering',
 'FOSSEN 6-DOF & MANEUVERING': 's2_fossen_maneuvering',
 'DYNAMICS & SEAKEEPING': 's2_fossen_maneuvering',
 'FOSSEN EQUATIONS PARAMETERS': 's2_fossen_maneuvering',
 'STEADY CAPTIVE MANEUVERING CFD': 's2_fossen_maneuvering',
 'IMO CRASH-STOP': 's2_crash_stop_4q',
 'CRASH-STOP 4Q': 's2_crash_stop_4q',
 'WAGENINGEN 4-QUADRANT': 's2_crash_stop_4q',
 'ILOS AUTOPILOT': 's2_ilos_autopilot_replay',
 'ILOS AUTOPILOT & WAYPOINTS': 's2_ilos_autopilot_replay',
 '3D SEA-TRIAL REPLAY': 'vp_sea_trial_replay',
 'SEA-TRIAL REPLAY': 'vp_sea_trial_replay',
 '360° SEAKEEPING': 's2_seakeeping_polar_360',
 '360° SEAKEEPING POLAR': 's2_seakeeping_polar_360',
 'STF 6-DOF RAOS': 's2_seakeeping_polar_360',
 'SEAKEEPING OPERABILITY': 's2_seakeeping_polar_360',
 'MANEUVERING TRAJECTORIES': 's2_fossen_maneuvering',
 'IMO MANEUVERABILITY': 's2_fossen_maneuvering',
 'STABILITY & GZ CURVE': 's1_waterline_stability',
 'HYDROSTATIC CURVES': 's1_analytics_hydro',
 'SECTIONAL AREA CURVE': 's1_analytics_hydro',
 'VORTEX STRUCTURES': 'vp_layers_transparency',
 'CPP & SERVO': 's3_cpp_combinator_servo',
 'CPP COMBINATOR, SPINDLE & HUB-SERVO': 's3_cpp_combinator_servo',
 'CPP COMBINATOR & SERVO': 's3_cpp_combinator_servo',
 'CONTROLLABLE-PITCH PROPELLER': 's3_cpp_combinator_servo',
 'NAVAL SHOWCASE': 'ws_naval_dtmb5415',
 'DTMB 5415': 'ws_naval_dtmb5415',
 'LOAD NAVAL COMBATANT': 'ws_naval_dtmb5415',
 'NAVAL APPENDAGES': 's1_naval_appendages',
 'APPENDAGE SUITE': 's1_naval_appendages',
 'STRUTS, SHAFTS, BILGE KEELS': 's1_naval_appendages',
 'APPENDAGES & ROLL DAMPING': 's1_naval_appendages',
 'COUPLED SELF-PROPULSION': 's4_coupled_selfprop_spiral',
 '2-PASS DESIGN SPIRAL': 's4_coupled_selfprop_spiral',
 'SHIP–PROPULSOR DESIGN SPIRAL': 's4_coupled_selfprop_spiral',
 'SHIP-PROPULSOR DESIGN SPIRAL': 's4_coupled_selfprop_spiral',
 'PROVENANCE & FIDELITY': 's4_coupled_selfprop_spiral',
 'CAUSAL PROVENANCE': 's4_coupled_selfprop_spiral',
 'CALM-TRIAL VS. SEA-MARGIN': 's4_coupled_selfprop_spiral',
 'EXTENSIBILITY PROVISIONS': 's4_coupled_selfprop_spiral',
 'OPTION-3 PROVISIONS': 's4_coupled_selfprop_spiral',
 'STANAG 4154': 's5_stanag_shol_twin_mmg',
 'HELICOPTER SHOL': 's5_stanag_shol_twin_mmg',
 'SHOL FLIGHT-DECK': 's5_stanag_shol_twin_mmg',
 'FLIGHT-DECK SHOL': 's5_stanag_shol_twin_mmg',
 'TWIN DIFFERENTIAL THRUST': 's5_stanag_shol_twin_mmg',
 'ASYMMETRIC TWIN-SCREW': 's5_stanag_shol_twin_mmg',
 'RUDDER JAM': 's5_stanag_shol_twin_mmg',
 '3D DOUBLE-BODY ADDED MASS': 's5_stanag_shol_twin_mmg',
 'REALISTIC PROPULSION SYSTEM ENVELOPE': 's3_realistic_system_envelope',
 'REALISTIC SYSTEM ENVELOPE': 's3_realistic_system_envelope',
 'VESSEL SYSTEM ENVELOPE': 's3_realistic_system_envelope',
 'MCR VS. CRUISE ENVELOPE': 's3_realistic_system_envelope',
 'UNIVERSAL REALISTIC PROPULSION': 's3_realistic_system_envelope',
 'AUTO-DESIGN BEST SYSTEM': 'ws_closed_loop_autopilot',
 'AUTO-SYNTHESIZE': 'ws_closed_loop_autopilot',
 'CLOSED-LOOP AUTO-PILOT': 'ws_closed_loop_autopilot',
 'AUTO-DESIGN': 'ws_closed_loop_autopilot',
 'AUTO-INFERRED CAD': 's1_auto_inferred_cad_envelope',
 'OPERATING ENVELOPE': 's1_auto_inferred_cad_envelope',
 'CAD & OPERATING ENVELOPE': 's1_auto_inferred_cad_envelope',
 'INFERRED SETUP': 's1_auto_inferred_cad_envelope',
 'ARCHITECTURE TRADE-OFF': 's3_architecture_tournament_upgrade',
 'ARCHITECTURE TOURNAMENT': 's3_architecture_tournament_upgrade',
 'RANKED PROPULSOR': 's3_architecture_tournament_upgrade',
 'TRADE-OFF MATRIX': 's3_architecture_tournament_upgrade',
 'SYSTEM UPGRADE': 's3_architecture_tournament_upgrade',
 'MINIMUM SYSTEM UPGRADE': 's3_architecture_tournament_upgrade',
 'UPGRADE TO PASS': 's3_architecture_tournament_upgrade',
 'CLOSED-LOOP REMEDIATION': 's5_closed_loop_remediation',
 'AUTO-REMEDIATE': 's5_closed_loop_remediation',
 'DYNAMICS REMEDIATION': 's5_closed_loop_remediation',
 'REMEDIATION SUMMARY': 's5_closed_loop_remediation'}


def _native_topics() -> List[Dict[str, Any]]:
    return [{'id': 'ws_overview',
  'group': 'Workspace & TopBar',
  'title': 'Adriti Maritime Studio Architecture & 6-Stage ITTC Causal Engineering Workflow',
  'keys': ['overview',
           'workflow',
           'studios',
           'splitters',
           'f1',
           'shortcuts',
           'ctrl+1',
           'ctrl+2',
           'ctrl+3',
           'ctrl+4',
           'ctrl+5',
           'ctrl+6',
           '6-stage',
           'design spiral',
           'provenance',
           'reports hub'],
  'what': 'Adriti Maritime Studio unifies ship hydrostatics & naval appendages, towed free-surface VOF resistance & '
          '3-component nominal wake, wake-adapted 3D propulsor synthesis, coupled behind-hull self-propulsion & '
          'parametric studies, 6-DOF maneuvering & seakeeping dynamics, and executive HTML/PDF/PPTX dossiers into '
          '6 causal ITTC/MARIN engineering stages sharing one live 3D viewport and provenance-tracked vessel state.',
  'why': 'Following the ITTC 7.5-02-03-01.4 causal design spiral prevents circular thrust-deduction or sea-margin '
         'feedback: upstream changes to draught, appendages, or speed automatically flag downstream stages with '
         'deterministic hash provenance until re-converged.',
  'read': '1. Stage 1 · Hull (Ctrl+1): Import STEP/IGES/STL hull CAD, set 1:λ vs. 1:1 scale regime, draught/trim, '
          'naval appendages (struts, shafts, bilge keels, twin rudders), BOIs, and poly-hexcore cell budgets.\n'
          '2. Stage 2 · Resistance (Ctrl+2): Run towed bare-hull + appendage resistance, dynamic sinkage/trim '
          '(enforcing 2-DOF heave/pitch freedom when incident waves are active), and extract 3-component nominal wake.\n'
          '3. Stage 3 · Propulsor (Ctrl+3): Synthesize wake-adapted 3D FPP/CPP/ducted blades for the Calm-Water Trial '
          'point while verifying heavy-sea MCR cavitation, ISO 17208-1 RNL/SL URN, Tet10 FEM, and STEP/IGES CAD.\n'
          '4. Stage 4 · Self-Prop (Ctrl+4): Execute coupled behind-hull self-propulsion, the 1-Click 2-Pass '
          'Ship–Propulsor Design Spiral (|Δt| ≤ 0.01), and project-scoped parametric speed/condition matrices.\n'
          '5. Stage 5 · Dynamics (Ctrl+5): Evaluate 3D double-body added mass, twin-screw MMG maneuvering & 4Q '
          'crash-stop, ILOS autopilot, NATO STANAG 4154 Ed. 3 seakeeping, and Flight-Deck Helicopter SHOL polars.\n'
          '6. Stage 6 · Dossiers (Ctrl+6): Preview, rebuild, and export provenance-stamped Unified Master and '
          'discipline HTML/PDF/PPTX/XLSX engineering dossiers.',
  'where': 'TopBar Center Stage Pipeline (1 · Hull → 6 · Dossiers) · Drag vertical pane splitters to resize any dock.',
  'related': ['ws_ui_tiers_wizard',
              'ws_topbar_projects',
              's1_naval_appendages',
              's4_coupled_selfprop_spiral',
              's5_stanag_shol_twin_mmg',
              's5_reports_hub'],
  'cards': [{'card': 'Global Keyboard Shortcuts & Causal Stage Pipeline',
             'rows': [['Ctrl+1 .. Ctrl+6',
                       'Switch Active Engineering Stage',
                       'Jumps directly across 1 · Hull, 2 · Resistance, 3 · Propulsor, 4 · Self-Prop, 5 · Dynamics, '
                       'and 6 · Dossiers.'],
                      ['T1 / T2 / T3 Provenance Badges',
                       'Fidelity Tier & Staleness Indicator',
                       'Displays whether each stage reflects T1 Empirical, T2 3D Panel/BEM, or T3 3D RANS Certified '
                       'physics, and highlights STALE stages when upstream hull/speed/blade hashes change.'],
                      ['F1',
                       'Toggle Synced Help Dock',
                       'Opens or closes this right-hand Help & Requirements dock, automatically synced to your '
                       'currently selected panel.'],
                      ['Ctrl+K',
                       'Command Palette',
                       'Searchable keyboard launcher (↑/↓/Enter) for stages, demos, presets, CAD exports, '
                       'and solver actions.'],
                      ['Ctrl+S / Ctrl+O',
                       'Save / Open Project Archive',
                       'Opens the Portable Project Archive modal with optional inclusion of solved 3D CFD & '
                       'Propulsor results.'],
                      ['F / Esc',
                       '3D Fit Camera / Exit Tool',
                       'Press F in the 3D viewport to fit the hull/stern camera; press Esc to exit Pick Faces, '
                       'Measure 3D, Move Gizmos, or popovers.']]}],
  'outputs': ['Unified live vessel state (`StudioState`) with deterministic Stage 1–6 input hash provenance and '
              'staleness tracking.',
              'Synchronized interactive 3D scene combining hull B-Rep, naval appendages, waterline/waves, 3D VOF CFD '
              'fields, and pitch-articulated 3D propulsor.',
              'Causal ITTC 7.5-02-03-01.4 deliverable chain: Hull & Appendages → Towed VOF & 3D Wake → Wake-Adapted '
              'Propulsor → Coupled Self-Propulsion Spiral → 6-DOF Maneuvering & SHOL → Unified Master Dossier.',
              'Portable project archives (`.amsproj` bundles) with optional solved 3D CFD, BEM/FEM, and 6-DOF '
              'simulator deliverables.']},
 {'id': 'ws_topbar_projects',
  'group': 'Workspace & TopBar',
  'title': 'TopBar: Project Archives, Validated Benchmarks, Expert Mode & Layouts',
  'keys': ['topbar',
           'project',
           'save',
           'open',
           'benchmark',
           'standard',
           'expert',
           'yaml',
           'quad',
           'split',
           '3d focus',
           'console',
           'doctor'],
  'what': 'Global application bar controlling project persistence (with or without heavy CFD/BEM results), 1-click '
          'validated CFD-vs-EFD benchmarks, Standard vs. Expert parameter depth, live YAML editing, workspace '
          'layout modes, and primary Studio execution.',
  'why': "Separating 'Setup Only' archives (kilobytes) from 'With Results' bundles (megabytes) makes sharing "
         'setups effortless while preserving instant 3D field reload for certified benchmarks and completed runs.',
  'read': '- Standard vs. Expert: Standard mode keeps daily naval-architectural inputs clean; Expert mode expands '
          'all dashed drawers (CAD axes, CG, Fluent URFs, 9 mesh base sizes, convergence auto-stop, overnight '
          'queue).\n'
          '- Workspace Layouts: Switch between Split (Inspector + 3D + Analytics), 3D Focus (full-width 3D '
          'canvas), and Quad 2×2 (4 simultaneous engineering charts).',
  'where': 'TopBar (Left Project Menu · Right Mode/Layout/Action Controls) & Bottom Status Bar.',
  'related': ['ws_overview', 'req_overview', 'req_ansys_licensing'],
  'cards': [{'card': 'TopBar & Bottom Status Controls',
             'rows': [['Project Menu (Top-Left)',
                       'Open / Save / Benchmarks',
                       'Load STEP/STL hulls, open bundled Wigley/Transom hulls or validated Fluent 2026 R1 '
                       'benchmarks, and save/load projects with or without results.'],
                      ['Standard / Expert',
                       'UI Parameter Depth Toggle',
                       'Expands or collapses advanced numerical drawers across Studios 1–3 without hiding any '
                       'active settings.'],
                      ['YAML',
                       'Live config.yaml Inspector',
                       'Inspect, edit, validate, and apply the complete underlying YAML configuration directly '
                       'in-place.'],
                      ['Split / 3D / Quad 2×2',
                       'Workspace Layout Switcher',
                       'Switches between 3-pane Split view, full-screen 3D Viewport focus, and synchronized 2×2 '
                       'multi-chart Quad view.'],
                      ['Primary Amber CTA',
                       'Context-Sensitive Run Button',
                       "Runs 'Verify Setup' in Studio 1, 'Run Tow Tank CFD' in Studio 2, 'Synthesize 3D Blade' in "
                       "Studio 3, and 'Build Study Dossier' in Studio 4."],
                      ['Console & Env Doctor',
                       'Bottom Telemetry & Provisioner',
                       'Streams live solver/mesher logs with severity highlighting and opens the Python / CUDA / '
                       'Ansys environment verifier.']]}],
  'outputs': ['Portable Project Archives saved either as lightweight `Setup Only` (`config.yaml` + hull CAD) or '
              'full `With Results` bundles.',
              '1-click reload of validated Ansys Fluent 2026 R1 CFD-vs-EFD benchmarks (Wigley VOF, DTMB P4119, '
              'MARIN Ka 4-70 + Kort 19A, 88 m Ship).',
              'Live validated `config.yaml` configuration state and instant workspace layout switching (`Split`, '
              '`3D Focus`, `Quad 2×2`).',
              'Real-time solver log stream and workstation/Python/CUDA/Ansys environment health report (`Env '
              'Doctor`).']},
 {'id': 'vp_navigation_tools',
  'group': 'Central 3D Viewport & Opacity',
  'title': 'Central 3D Viewport: Camera Presets, Pick Faces, Measure 3D & Gizmos',
  'keys': ['camera',
           'iso',
           'stern',
           'suction',
           'pick faces',
           'measure 3d',
           'ruler',
           'clearance',
           'snapshot',
           'mesh cuts',
           'move boi',
           'gizmo'],
  'what': 'Interactive CAD/CAE tools in the top-left 3D viewport bar for orthographic/perspective camera framing, '
          'direct B-Rep face boundary assignment, 3D stern tip-clearance measurement, pre-solve mesh cut-plane '
          'inspection, and interactive 3D BOI/disk placement.',
  'why': 'Catching a misclassified transom face, insufficient propeller-hull tip clearance (< 15–20% D), or '
         'misaligned Kelvin wake BOI in 3D before meshing prevents wasted multi-hour CFD runs.',
  'read': '- Pick Faces (Studio 1): Colors each STEP B-Rep face by CFD role (Hull blue, Transom red, Deck green, '
          'Symmetry slate); click any face to reassign.\n'
          "- Measure 3D: Click any two points on Hull, Shroud, or Blade (or click 'Auto Stern Clearance') to read "
          'exact Δs [mm], %D, and Δx/Δy/Δz.\n'
          '- Mesh Cuts: Overlays 8 naval-architectural 3D mesh cuts (Hull Surface, Y-Cut Buttock/Symmetry, Z-Cut '
          'Waterplane, Transverse X-Station, 5-Frame Station Rake, BOI & Kelvin Wake Mesh, Propeller Disk Cut, and '
          'Outer Box) with live X/Y/Z slice sliders and 1-click station presets.',
  'where': 'Central 3D Viewport -> Top-Left Floating Toolbar.',
  'related': ['vp_layers_transparency', 's1_domain_bois', 's1_mesh_yplus_gci'],
  'cards': [{'card': 'Top-Left 3D Viewport Toolbar',
             'rows': [['Iso / Side / Bow / Aft / Plan',
                       'Standard Naval Views',
                       'Frames the hull or tow-tank domain without resetting when you scrub draught or parameter '
                       'sliders.'],
                      ['Stern Rotor / Suction',
                       'Propulsor Close-Up Views',
                       "Appears when a 3D rotor is present; 'Suction' frames the forward blade back to inspect "
                       'peak -Cp and sheet cavitation.'],
                      ['Pick Faces',
                       'Interactive B-Rep Face Role Picker',
                       'Available in Studio 1 to inspect face area [m²] and assign ship, transom, deck, bulb, '
                       'skeg, or custom CFD wall zones.'],
                      ['Measure 3D',
                       'Two-Point 3D Clearance Ruler',
                       "Measures exact ship-scale distance [mm & m] and % propeller diameter D, with 1-click 'Auto "
                       "Stern Clearance'."],
                      ['Flow (3D Flow Direction Arrow)',
                          'Free-Stream U∞ & Inflow V_A Vectors',
                          'Toggles animated 3D inflow direction arrows ahead of the bow (with live speed & Froude badge + incident wave heading β vector) and upstream of the stern propeller disk.'],
                         ['Snapshot',
                       'High-Resolution PNG Capture',
                       'Downloads an instant PNG image of the current 3D engineering viewport.'],
                      ['Mesh Cuts',
                       '8-Zone Volume & Surface Mesh Slicer',
                       'Slices real Fluent .msh.h5 poly-hexcore cells or live pre-solve sizing across Hull, Y-Cut, '
                       'Z-Cut, X-Station, 5-Frame Rake, BOI Mesh, Prop Disk, and Outer Box with live X/Y/Z '
                       'sliders.'],
                      ['Move BOI/Disk',
                       'Interactive 3D Translation Gizmo',
                       'Available in Studio 1 to drag Box, Cylinder, or Kelvin Wedge BOIs and the stern actuator '
                       'disk directly in 3D.']]}],
  'outputs': ['Exact 3D ship-scale and model-scale clearance measurements (`Δs [mm]`, `% Propeller Diameter D`, '
              'and `Δx, Δy, Δz` components).',
              'Per-face CFD wall-zone assignments (`ship`, `transom`, `deck`, `bulb`, `skeg`, `symmetry`) stored '
              'directly on STEP B-Rep topology.',
              'Interactive 3D placement coordinates `(x, y, z)` for Box/Cylinder/Kelvin BOIs and the stern '
              'actuator/wake disk.',
              'High-resolution publication PNG snapshots of the current 3D engineering viewport.']},
 {'id': 'vp_layers_transparency',
  'group': 'Central 3D Viewport & Opacity',
  'title': 'Central 3D Viewport: X-Ray, Layers & Opacity (α) & Bottom Results HUDs',
  'keys': ['transparency',
           'opacity',
           'alpha',
           'xray',
           'x-ray',
           'layers',
           'ghost shroud',
           'clear water',
           'hull alpha',
           'wave alpha',
           'shroud alpha',
           'cpp',
           'helm'],
  'what': 'Real-time per-item opacity controls (5%–100%) across all 13 geometry and simulation result '
          'layers, paired with 1-click X-Ray mode and contextual bottom HUD bars for Studio 2 Tow-Tank CFD fields '
          'and Studio 3 Propulsor fields.',
  'why': 'Order-independent depth sorting lets you see internal BOIs and actuator disks through a 38% X-Ray '
         'hull, inspect rainbow 3D BEM blade Cp through a closed 360° Ghost Kort Shroud (35%), and view underwater '
         'hull Cp/y+ contours right through a translucent 3D Kelvin wave surface.',
  'read': "- Top-Left 'X-Ray': One-click toggle between 100% solid surfaces and see-through X-Ray (Hull 38%, CFD "
          'Hull 42%, Kort Shroud 35%).\n'
          "- Top-Right 'Layers & Opacity': 4 CAE presets ('Solid 100%', 'X-Ray Hull', 'Ghost Shroud', 'Clear "
          "Water') + individual 5%–100% sliders for all 13 items.\n"
          "- Bottom HUD Scrubbers: Adjust 'Hull α' & 'Wave α' inline in Studio 2, or 'Shroud α', 'CPP Δφ' (±15°), "
          "and 'Helm δ' (±35°) inline in Studio 3.",
  'where': "Central 3D Viewport -> Top-Left 'X-Ray', Top-Right 'Layers & Opacity', and Bottom Studio 2 / Studio 3 "
           'HUD Bars.',
  'related': ['vp_navigation_tools', 's2_analytics_results', 's3_analytics_plots'],
  'cards': [{'card': 'Scene Layers & Transparency (α) + Bottom Results HUDs',
             'rows': [['Solid 100% / X-Ray Hull / Ghost Shroud / Clear Water',
                       '1-Click CAE Opacity Presets',
                       "Instantly applies curated naval-architectural transparency combinations; click 'Reset' to "
                       'restore all 13 defaults.'],
                      ['Geometry & Mesh Domain Sliders (6)',
                       '5%–100% Layer Opacity',
                       'Independent visibility + opacity for Hull Geometry, Waterline/Waves, Tow-Tank Domain, BOI '
                       'Volumes, Actuator Disk, and 3D Mesh Cut-Planes.'],
                      ['Propulsor & CFD Results Sliders (7)',
                       '5%–100% Results Opacity',
                       'Independent visibility + opacity for 3D Rotor, Kort Shroud/PBCF/PSS, Rudder/Stock, '
                       'Sheet-Cavity Vapor, Tip/Hub Vortices, CFD Hull Contours, and CFD Kelvin Waves.'],
                      ['Studio 2 Bottom HUD (Hull CFD / Wave α)',
                       'Interactive 3D VOF Field Bar',
                       'Switches hull colormap (Surface Cp, Wall y+, Dynamic Pressure, Wall Shear τ_w, VOF α_w, '
                       'CAD Solid), toggles 3D Kelvin Waves, 3D Flow Planes, Wake Disk, Streamlines, Bare vs. '
                       'Self-Prop mode, Hull α, and Wave α.'],
                      ['Studio 3 Bottom HUD (Scalar / Shroud α / CPP / Helm)',
                       'Interactive 3D Stern Bar',
                       'Switches blade colormap (Cu3 Bronze, 3D BEM Cp, Thickness, Tet10 von Mises, Deflection, '
                       'r/R), 270°/360° Shroud, Shroud α, Spin Rotor, CPP Δφ (±15°), Helm δ (±35°), and Unloaded '
                       'CNC.']]}],
  'outputs': ['Artifact-free multi-layer 3D visualizations seeing internal BOIs, shaft lines, and blade `Cp` / '
              '`σ_vM` contours through translucent hulls and Kort shrouds.',
              'Interactive 3D hull scalar maps (`Surface Cp`, `Wall y+`, `Dynamic Pressure`, `Wall Shear τ_w`, '
              '`VOF α_w`) overlaid with 3D Kelvin free-surface waves.',
              'Interactive 3D rotor scalar maps (`Cu3 Bronze`, `3D BEM Cp`, `Thickness`, `Tet10 von Mises`, `FSI '
              'Deflection`, `r/R`) with live `±15°` CPP pitch and `±35°` rudder helm articulation.',
              'Cold-CNC unloaded workshop camber/pitch geometry preview (`Unloaded CNC` toggle) vs. hot running '
              'deflected shape.']},
 {'id': 'vp_flowfield_wakedisk',
  'group': 'Central 3D Viewport & Opacity',
  'title': 'Central 3D Viewport: 3D CFD Flow Planes, Wake Disk, Streamlines & Q/λ₂ Vortex Iso-Surfaces',
  'keys': ['flowfield',
           'flow planes',
           'wake disk',
           'nominal wake',
           'effective wake',
           'streamlines',
           'vorticity',
           'quiver',
           'animate flow',
           'bilge vortex',
           'slipstream',
           'q-criterion',
           'lambda2',
           'helicity',
           'suction pockets',
           'isosurface'],
  'what': 'Interactive 3D CFD volumetric post-processing inside the central viewport: Transverse X-Section slices '
          '(with continuous bow-to-wake scrubbing and secondary-flow quiver vectors), Longitudinal Centre-Plane (y '
          '= 0), Horizontal Depth Planes (0.25T–0.95T), 3D Stern Polar Wake Disk contours with tangential swirl '
          'arrows, 3D Volumetric Streamline Tubes with Lagrangian tracer animation, and real-time 3D Marching-Cubes '
          '/ Flying-Edges Vortex-Core Iso-Surfaces (Q-Criterion Q* = QL²/V² or Jeong–Hussain −λ₂*) + Hydrodynamic '
          'Suction Pockets (−Cp).',
  'why': 'Combining 3D Q-criterion / −λ₂ vortex tubes (colored by Normalized Helicity H_n or u/V) with translucent '
         '−Cp suction pockets immediately exposes counter-rotating bilge vortices, stern skeg separation, '
         'propeller inflow suction cones, and helical slipstream vortex cores.',
  'read': "- Toggle 'Vortex Cores' and switch between Hunt's 'Q*' and Jeong–Hussain '−λ₂*', then scrub the "
          'logarithmic threshold slider from bilge vortices up to intense propeller slipstream cores.\n'
          "- Color Vortex Cores by 'Helicity H_n' (−1 port blue ↔ +1 starboard red) to distinguish "
          'counter-rotating bilge vortices and right-handed propeller swirl.\n'
          "- Toggle 'Suction (−Cp)' alongside 'Layers & Opacity' α sliders to view translucent low-pressure "
          'bow-shoulder and stern-disk suction pockets around the vortex cores.',
  'where': '2 · Tow Tank CFD -> Central 3D Viewport Bottom Flow-Field & Vortex Iso-Surface HUD + Right Dock Polar '
           'Wake Disk Card.',
  'related': ['vp_layers_transparency',
              's2_analytics_results',
              's2_live_telemetry',
              's2_selfprop_sweep',
              's3_operating_point'],
  'cards': [{'card': '3D Flow-Field Planes, Wake Disk, Streamlines & Vortex/Suction Iso-Surfaces',
             'rows': [['Bare Hull / Self-Prop Toggle',
                       'Nominal Wake vs. Working Disk',
                       'Switches all 3D flow planes, polar wake disk, streamlines, and 3D vortex/suction '
                       'iso-surfaces between bare-hull and self-propelled actuator-disk solves.'],
                      ['X-Section Plane + Slider',
                       'Bow-to-Wake Transverse Slice',
                       'Continuous linear interpolation across 9 CFD stations; color by u/V, Wake w, Axial '
                       'Vorticity ω_x L/V, Cross-Flow |V_yz|/V, or TKE k/V², plus 3D secondary-flow quiver '
                       'arrows.'],
                      ['Centre (y=0) & Depth Planes',
                       'Longitudinal & Draft Cuts',
                       'Toggle y = 0 profile plane (u/V, w_z/V, Cp) and horizontal waterplanes at 25%, 50%, 75%, '
                       'or 95% draft (u/V, Wake, v/V, Cp).'],
                      ['3D Stern Wake Disk + Vectors',
                       'Polar Propeller Inflow / Jet',
                       'High-resolution polar annulus at (x_p, y_p, z_p) colored by w = 1 − u_a/V, u_a/V, Swirl '
                       "u_t/V, or Radial u_r/V with 0.7R & 12 o'clock TDC rings and swirl arrows."],
                      ['3D Streamlines + ▶ Animate',
                       'Volumetric Flow Tubes',
                       'Shaded 3D bow, bilge, and propeller-slipstream tubes colored by u/V with Lagrangian '
                       'pulse animation.'],
                      ['Vortex Cores (Q* / −λ₂*) + Slider',
                       '3D Coherent Vortex Tubes',
                       "Real-time 3D iso-surfaces of Hunt's Q-criterion or Jeong–Hussain −λ₂* colored by "
                       'Normalized Helicity H_n, Axial u/V, Vorticity ω_x, or Cp.'],
                      ['Suction Pockets (−Cp) + Slider',
                       '3D Low-Pressure Envelopes',
                       'Real-time 3D iso-surfaces of hydrostatic-head-free suction −Cp > threshold revealing '
                       'shoulder and stern-disk suction bulbs.']]}],
  'outputs': ['9-station interpolated transverse 3D CFD cross-sections colored by `u/V`, `Wake w`, `Axial '
              'Vorticity ω_x L/V`, `Cross-Flow |V_yz|/V`, or `TKE k/V²` with secondary-flow quiver vectors.',
              '3D Stern Polar Wake Disk contour (`w = 1 - u_a/V`, `u_a/V`, tangential swirl `u_t/V`, radial '
              "`u_r/V`) feeding Studio 3's circumferential wake harmonics.",
              'Real-time 3D coherent vortex-core iso-surfaces (`Hunt Q*` and `Jeong–Hussain -λ₂*`) colored by '
              'Normalized Helicity `H_n` (`-1` port ↔ `+1` starboard).',
              '3D hydrostatic-free low-pressure suction envelopes (`-Cp`) and animated Lagrangian volumetric '
              'streamlines.']},
 {'id': 's1_hull_cad',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Card 1: Hull CAD & Orientation',
  'keys': ['open hull',
           'step',
           'iges',
           'stl',
           'flip bow',
           'check hull solid',
           'auto-assign faces',
           'scale ratio',
           'units',
           'heel',
           'drift',
           'axes'],
  'what': 'Imports ship or model hull geometry (.step/.stp/.igs B-Rep solids or .stl/.obj/.ply surface meshes), '
          'verifies watertight closure, classifies CAD boundary faces, and defines scale ratio λ, unit conversion, '
          'static heel/drift, and coordinate axes.',
  'why': 'Every downstream hydrostatic integral, Reynolds/Froude number, prism layer height y₁, and boolean '
         'tow-tank subtraction depends on watertight geometry with the bow pointing into -x inflow and correct '
         'metre scaling.',
  'read': "- Click 'Check Hull Solid' after loading: verify 'Watertight: Yes' and inspect LWL [m] in the top-right "
          'Hydrostatics scorecard.\n'
          "- If LWL reads ~3000 m instead of ~3.0 m, your CAD was exported in millimetres — set 'Mesh Units → m' "
          "(or 'CAD Units Factor') to 0.001.\n"
          "- If the transom faces forward, click 'Flip Bow' so inflow meets the bow cleanly.",
  'where': '1 · Hull & Domain -> Left Inspector -> Card 1 · Hull CAD & Orientation.',
  'related': ['req_hull_cad_rules', 's1_waterline_stability', 's1_boundaries_prop_plane', 's1_analytics_features'],
  'cards': [{'card': '1 · Hull CAD & Orientation',
             'rows': [['Open Hull… / Reload / Flip Bow',
                       'Geometry File & Bow Direction',
                       'Opens a STEP/IGES/STL/OBJ hull, reloads from disk after external CAD edits, or reverses '
                       'bow ↔ stern orientation.'],
                      ['Check Hull Solid',
                       'Watertightness & Topology Audit',
                       'Checks manifold closure, open edges, degenerate triangles, surface area, and enclosed '
                       'volume.'],
                      ['Auto-Assign Faces',
                       'Automatic STEP Face Classifier',
                       'Classifies B-Rep faces into ship, transom, deck, bulb, skeg, and symmetry roles from '
                       'surface normals and position.'],
                      ['Scale Ratio λ (Ship/Model)',
                       'Geometric Scale L_ship / L_model',
                       'λ = 1 for full-scale ship or direct model analysis; λ > 1 enables Froude/ITTC-1978 '
                       'full-scale extrapolation.'],
                      ['Mesh Units → m',
                       'Coordinate Unit Multiplier [m/u]',
                       'Multiplies raw mesh coordinates into metres (1.0 for m, 0.001 for mm, 0.3048 for ft).'],
                      ['Static Heel (+Stbd) / Drift',
                       'Asymmetric Attitude Angles [°]',
                       "Applies fixed heel φ or yaw/drift β; non-zero values automatically switch 'Auto' symmetry "
                       'to Full Domain.'],
                      ['CAD Coordinate Axes (Expert)',
                       'Stern → Bow & Up Axes',
                       "Maps CAD native axes (+x/-x/+y/-y/+z/-z) into Studio's naval frame (+z up, stern/bow "
                       'longitudinal).']]}],
  'outputs': ['Watertightness & manifold topology certificate (`Watertight: Yes/No`, open-edge count, degenerate '
              'facet count, enclosed volume, surface area).',
              'Oriented, metre-scaled 3D hull surface/B-Rep ready for hydrostatic slicing and boolean tow-tank '
              'subtraction.',
              'Classified boundary-face map (`ship`, `transom`, `deck`, `bulb`, `skeg`, `symmetry`) for regional '
              'CFD force accounting.',
              'Synchronized model-to-ship geometric scale ratio `λ` and static attitude (`Heel φ`, `Drift β`).']},
 {'id': 's1_waterline_stability',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Card 2: Draft, Trim, Water & Stability',
  'keys': ['draft',
           'draught',
           'trim',
           'displacement',
           'ap',
           'fp',
           'z_wl',
           'waterline',
           'ittc',
           'seawater',
           'fresh',
           'density',
           'viscosity',
           'kg',
           'lcg',
           'gm'],
  'what': 'Defines how the hull floats on the still-water plane (live Design Draft cut, AP/FP draught marks, Target '
          'Displacement Δ in tonnes/kg, or direct z_wl), sets ITTC fresh/seawater density ρ and viscosity μ, and '
          'configures Center of Gravity (LCG, KG, TCG) and tow-point height.',
  'why': 'Submerged volume ∇, wetted surface area WSA, waterline length LWL, prismatic/block coefficients, and '
         'boundary-layer Reynolds number are all integrated directly below this exact waterline plane.',
  'read': "- Scrub 'Design Draft T' to watch the red/navy wet/dry paint line move smoothly in 3D "
          'without resetting your camera.\n'
          "- Switch 'Floating Position Input Mode' to 'Target Displacement Δ [tonnes]' to solve exact equilibrium "
          'draught T and z_wl from vessel mass [t or kg].\n'
          "- Open the 'CG (LCG, KG, TCG), Lpp & Tow Height' drawer to specify KG for intact GM_T and GZ(φ) "
          'righting-arm curves.',
  'where': '1 · Hull & Domain -> Left Inspector -> Card 2 · Draft, Trim, Water & Stability.',
  'related': ['s1_analytics_hydro', 'th_hydro_holtrop', 's1_hull_cad'],
  'cards': [{'card': '2 · Draft, Trim, Water & Stability',
             'rows': [['Design Draft T [m]',
                       'Keel-to-Waterline Draught [m]',
                       'Interactive waterline plane scrubber updating hydrostatics, Holtrop curve, and '
                       'SAC on commit.'],
                      ['Floating Position Input Mode',
                       '4 Equilibrium Definition Modes',
                       "Choose 'Draft from Keel + Static Trim', 'Draught Marks at AP & FP', 'Target Displacement Δ "
                       "[tonnes]', or 'Direct z_wl'."],
                      ['Target Δ [t] / Mass [kg]',
                       'Displacement Solver Inputs',
                       'Synchronized tonnes and kilogram inputs that solve exact equilibrium draught T and '
                       'waterline coordinate z_wl.'],
                      ['Trim (+Bow)',
                       'Static Longitudinal Trim Angle [°]',
                       'Rotates the hull about midship (+bow down / -stern down) or derives automatically from '
                       'T_AP and T_FP.'],
                      ['Water Standard (ITTC)',
                       'Fluid Property Standard',
                       'Choose ITTC Fresh Water, ITTC Seawater (35 g/kg salinity) as a function of Temperature '
                       '[°C], or Custom ρ / μ.'],
                      ['Water Density ρ / Viscosity μ',
                       'Fluid Density [kg/m³] & Dynamic Viscosity [Pa·s]',
                       'Fresh water at 15°C ≈ 999.1 kg/m³, 1.14×10⁻³ Pa·s; standard seawater at 15°C ≈ 1026.0 '
                       'kg/m³, 1.19×10⁻³ Pa·s.'],
                      ['CG (LCG, KG, TCG) & Tow Height',
                       'Intact Stability & Pitching Moment Inputs',
                       'Sets LCG (or locks to LCB), KG above keel for GM_T = KM_T - KG, transverse TCG, tow-line '
                       'height, and Lpp override.']]}],
  'outputs': ['Exact equilibrium floating plane (`Design Draft T [m]`, `z_wl [m]`, `T_AP`, `T_FP`, `Trim [°]`) '
              'solved from draught or target mass displacement `Δ [t / kg]`.',
              'Complete hydrostatic & form particulars: `∇ [m³]`, `Δ [t]`, `WSA [m²]`, `LWL`, `BWL`, `AWP`, '
              '`CB`, `CP`, `CM`, `CWP`, `LCB`, `LCF`.',
              'Intact transverse & longitudinal stability metrics: `KB`, `BM_T`, `KM_T`, `KM_L`, `GM_T = KM_T - '
              'KG`, and large-angle `GZ(φ)` righting-arm curve.',
              'ITTC-compliant water density `ρ [kg/m³]` and dynamic/kinematic viscosity `μ [Pa·s]`, `ν [m²/s]` at '
              'operating temperature.']},
 {'id': 's1_domain_bois',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Flow Domain & BOI Refinements',
  'keys': ['domain',
           'symmetry',
           'half',
           'full',
           'ittc',
           'workshop',
           'upstream',
           'downstream',
           'boi',
           'box',
           'cylinder',
           'kelvin',
           'wedge',
           'rename'],
  'what': 'Sizes the virtual tow-tank bounding box (Half y ≥ 0 or Full domain, Workshop vs. ITTC clearances) and '
          'manages volumetric Bodies of Influence (Box, Cylinder, and Kelvin Wake Wedge) with live 3D glass-shaded '
          'rendering, rename, and cell-count previews.',
  'why': 'Placing domain walls too close causes artificial blockage speedup, while volumetric BOIs concentrate '
         'poly-hexcore cells specifically inside the bow stagnation zone, stern boundary layer, and 19.47° Kelvin '
         'wave wedge without exploding far-field cell count.',
  'read': "- Use 'Half Body (y ≥ 0)' for symmetric upright straight-ahead runs to cut cell count and solve time in "
          'half.\n'
          "- Use 'ITTC (1.5L / 3L / 2L / 8T)' clearances for publication/sign-off accuracy, or 'Workshop' for "
          'rapid preliminary sweeps.\n'
          "- Click any BOI directly in the 3D viewport (or use 'X-Ray' to see BOIs inside the hull) to edit its "
          'cell size [mm], dimensions, or name.',
  'where': '1 · Hull & geometry -> Flow domain & Refinements (synced with 3D Viewport BOI overlays).',
  'related': ['s1_boundaries_prop_plane', 's1_mesh_yplus_gci', 'vp_layers_transparency'],
  'cards': [{'card': 'Flow Domain & BOI Refinements',
             'rows': [['Domain Symmetry',
                       'Auto / Half (y ≥ 0) / Full',
                       'Half domain clips geometry and BOIs cleanly at y = y_sym, halving poly-hexcore cell count '
                       'for symmetric cases.'],
                      ['Domain Preset',
                       'Workshop / ITTC / Custom',
                       'ITTC sets 1.5L upstream, 3.0L downstream, 2.0L half-width, and 8.0T water depth to '
                       'eliminate tank-wall blockage.'],
                      ['Upstream / Downstream / Half-Width',
                       'Horizontal Clearances [×LWL]',
                       'Distances from bow to inlet, stern to outlet (room for Kelvin wake + numerical beach), and '
                       'hull to side wall.'],
                      ['Water Depth / Air Height',
                       'Vertical Clearances [×T]',
                       'Water depth below waterline (≥ 5–8T avoids shallow-water wave speedup) and air headroom '
                       'above z_wl.'],
                      ['+ Box / + Cylinder / + Kelvin',
                       'Volumetric BOI Creators',
                       'Adds shaded refinement volumes for near-hull boxes, shaft/wake cylinders, or 19.47° Kelvin '
                       'free-surface wedges.'],
                      ['Inline BOI Editor & Rename',
                       'Selected BOI Parameters',
                       'Edit BOI name (auto-prefixed boi_*), target Cell Size [mm], Growth Rate, Center/Size/Yaw, '
                       'Cylinder Radius/Axis, or Kelvin Apex/Half-Angle.']]}],
  'outputs': ['Blockage-free virtual tow-tank fluid box (`Upstream`, `Downstream`, `Half-Width`, `Water Depth`, '
              '`Air Height`) in Half (`y ≥ 0`) or Full symmetry.',
              '3D volumetric refinement zones (`boi_*` Boxes, Shaft/Wake Cylinders, and `19.47°` Kelvin Wake '
              'Wedges) exported directly to Ansys Fluent Meshing.',
              'Live per-BOI poly-hexcore cell contribution estimates before running the mesher.',
              'Interactive 3D glass-shaded domain & BOI geometry overlays for visual clearance verification.']},
 {'id': 's1_boundaries_prop_plane',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Propeller Position & Fluent Boundary Groups',
  'keys': ['boundaries',
           'velocity-inlet',
           'pressure-outlet',
           'symmetry',
           'transom',
           'deck',
           'propeller plane',
           'propeller position',
           'actuator disk',
           'nominal wake',
           'polar grid'],
  'what': 'Configures shared stern Propeller Position (x, y, z, D, d_h/D, n_r × n_θ), Ansys Fluent outer-box '
          'boundary conditions, and B-Rep hull face wall groups.',
  'why': 'Separating transom and deck wall zones lets you inspect pressure vs. viscous forces per hull region, '
         'while the shared stern propeller position (Hull -> Propeller, Resistance -> Wake Disk, and '
         'Self-propulsion -> Rotor & Coupling) extracts the exact circumferential hull wake w(r, θ) needed by '
         "Stage 3's 3D wake-adapted blade synthesis.",
  'read': '- Standard outer boundaries: Inlet = velocity-inlet, Outlet = pressure-outlet (open-channel VOF), '
          'Centre = symmetry, Side/Bottom/Top = symmetry or slip.\n'
          "- Propeller Position (x, y, z, D) is shared live across 1 · Hull -> Propeller, 2 · Resistance -> Wake "
          "Disk, and 4 · Self-propulsion -> Rotor & Coupling. Changing x may update dependent z/D stern-aperture "
          "clearances unless z/D are explicitly fixed.\n"
          "- Enable 'Extract Nominal Wake on Propeller Disk' and verify the orange stern disk + slipstream cone "
          "sit cleanly inside the stern aperture (use 'Measure 3D' -> 'Auto Stern Clearance').",
  'where': "1 · Hull & geometry -> Propeller (shared with 2 · Resistance -> Wake Disk & 4 · Self-propulsion -> Rotor & Coupling) and Flow domain Boundaries.",
  'related': ['s1_domain_bois', 's2_selfprop_sweep', 'vp_navigation_tools', 's3_operating_point'],
  'cards': [{'card': 'Fluent Boundaries & Stern Propeller Plane Drawers',
             'rows': [['Domain Boundaries (6 Sides)',
                       'Inlet / Outlet / Side / Bottom / Top / Centre',
                       "Maps each tow-tank face to its Fluent boundary type; click 'Reset Fluent Types' to restore "
                       'open-channel VOF defaults.'],
                      ['Hull B-Rep Faces',
                       'Per-Face Wall Zone Group',
                       'Assigns CAD faces to ship, transom, deck, bulb, skeg, or appendage (synced live with 3D '
                       "'Pick Faces')."],
                      ['Extract Nominal Wake on Propeller Disk',
                       'Enable Stern Disk Plane',
                       'Activates polar velocity sampling on the propeller plane during bare-hull CFD or '
                       'body-force injection in self-propulsion.'],
                      ['Arrangement / Hub Ratio d_h/D',
                       'Single Centerline vs. Twin Mirrored',
                       'Configures single centerline screw or mirrored port/starboard twin disks and inner hub '
                       'cutout ratio.'],
                      ['Disk x, y, z, D [m]',
                       'Propeller Center & Diameter',
                       "Exact stern coordinates and diameter (also draggable interactively in 3D via 'Move "
                       "BOI/Disk')."],
                      ['Polar Grid n_r × n_θ',
                       'Wake Sampling Resolution',
                       'Radial × circumferential sample points (default 15 × 72 = 5° angular steps) exported to '
                       'Studio 3.']]}],
  'outputs': ['Complete Ansys Fluent boundary-type mapping (`velocity-inlet`, `pressure-outlet`, `symmetry`, '
              '`wall`) for all 6 outer tank faces.',
              'Regional hull wall-zone force breakdown (`ship`, `transom`, `deck`, `bulb`, `skeg`) in solver force '
              'monitors.',
              'Calibrated stern propeller disk definition `(x_p, y_p, z_p, D, d_h/D, n_r × n_θ)` for nominal wake '
              'extraction `w(r, θ)` and VOF body-force self-propulsion.',
              'Stern tip-clearance and free-surface submergence geometry documented in 2-view stern drawings '
              'inside HTML/PDF reports.']},
 {'id': 's1_mesh_yplus_gci',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Card 4: Mesh Sizing, y+ Prisms & Estimate Cells',
  'keys': ['mesh',
           'preview mesh',
           'pre-mesh',
           'coarse',
           'medium',
           'fine',
           'size factor',
           'y+',
           'yplus',
           'prisms',
           'estimate cells',
           'cell budget',
           'vram',
           'mesh cuts',
           'generate mesh'],
  'what': 'Controls poly-hexcore mesh resolution (Coarse/Medium/Fine, Global Size Factor), turbulent '
          'boundary-layer prism sizing (Target Wall y+, layers), instant license-free 3D Pre-Mesh Sizing Preview '
          '(before running Fluent Meshing), and the calibrated Cell / RAM / RTX GPU VRAM budget estimator.',
  'why': 'Skin-friction drag R_F accounts for 60–85% of merchant hull resistance; accurate R_F requires prism '
         'layers sized to ITTC-1957 wall y+ (y+ ≈ 30–150 for wall functions or y+ ≤ 1 for viscous-sublayer '
         'resolution) and crisp anisotropic free-surface prisms across z_wl.',
  'read': "- Click 'Preview Mesh' BEFORE clicking 'Generate Mesh' to inspect the live 2:1 Mosaic octree/hexcore "
          'refinement inside your Box/Cylinder/Kelvin BOIs, conformal y+ hull prism layers, and VOF free-surface '
          'prism stack instantaneously with zero Fluent license.\n'
          "- If an earlier .msh.h5 already exists on disk, toggle 'Pre-Mesh (Live)' vs. 'Saved .msh.h5' in the 3D "
          'banner to compare your updated sizing against the saved volume mesh.\n'
          "- Click 'Estimate Cells' to verify total cells, RAM [GB], and NVIDIA RTX GPU VRAM fit before meshing.",
  'where': '1 · Hull & Domain -> Left Inspector -> Card 4 · Mesh Sizing, y+ Prisms & GCI (also accessible in Card '
           '3 BOIs, Studio 2 Card 3, and Top-Left 3D Toolbar).',
  'related': ['s1_mesh_advanced_gci', 's1_analytics_mesh', 'th_vof_ittc_gci', 'req_hardware_vram'],
  'cards': [{'card': '4 · Mesh Sizing, y+ Prisms & GCI',
             'rows': [['Coarse / Medium / Fine',
                       'Mesh Quality Presets',
                       'Scales surface, BOI, and free-surface prism targets consistently (~0.5×, 1.0×, and 2.2× '
                       'cell density).'],
                      ['Global Size Factor',
                       'Continuous Scale Multiplier [0.5×..2.0×]',
                       'Multiplies linear cell sizes globally (halving the factor increases 3D volume cells by ~8× '
                       'for systematic refinement).'],
                      ['Target Hull Wall y+',
                       'Non-Dimensional First-Cell Height',
                       'Computes exact first prism height y₁ [mm] from flat-plate ITTC-1957 skin friction at '
                       'design speed and LWL.'],
                      ['Hull Prism Layers (0=Auto)',
                       'Boundary-Layer Layer Count',
                       'Number of near-wall inflation layers grown off the hull so total prism thickness covers '
                       'δ₉₉.'],
                      ['Preview Mesh (Before Meshing)',
                       'Instant 3D Pre-Mesh & Cut-Plane Slicer',
                       'Renders live 2:1 Mosaic octree/hexcore BOI refinement, conformal y+ hull prisms, and VOF '
                       "prism bands across 8 cut zones with X/Y/Z sliders, plus a 'Pre-Mesh (Live)' ↔ 'Saved "
                       ".msh.h5' switcher and '▶ Create Mesh' CTA."],
                      ['Use Recommended y+ / Estimate Cells',
                       'Auto-Sizing & Hardware Budget',
                       'Sets Re-appropriate y+ and opens the calibrated Poly-Hexcore Cell, RAM, RTX GPU VRAM & '
                       '3-Grid GCI breakdown card.'],
                      ['Preview Mesh + Generate Mesh',
                       'Pre-Check → Fluent Meshing Workflow',
                       "Preview sizing instantaneously first, then click 'Generate Mesh' to run hydrostatics, CAD "
                       'export, and Ansys Fluent watertight poly-hexcore meshing.']]}],
  'outputs': ['Instant license-free 3D Pre-Mesh Sizing Preview showing 2:1 Mosaic octree/hexcore '
              'transitions, hull `y+` prisms, and VOF free-surface layers.',
              'ITTC-1957 turbulent boundary-layer first-cell height `y₁ [mm]`, prism growth ratio, total inflation '
              'thickness, and `δ₉₉ [mm]` estimate.',
              'Calibrated 4-zone Poly-Hexcore Cell Budget (`BOIs`, `FS Prisms`, `Hull BL Prisms`, `Far-Field`) '
              'with System RAM `[GB]` and NVIDIA RTX GPU VRAM fit verdict.',
              'Production watertight Ansys Fluent poly-hexcore volume mesh (`.msh.h5`) when clicking `Generate '
              'Mesh`.']},
 {'id': 's1_mesh_advanced_gci',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Card 4 Drawers: 9 Base Sizes, VOF Adaption, Beach & GCI',
  'keys': ['min size',
           'max size',
           'free surface prisms',
           'curvature',
           'interface adaption',
           'numerical beach',
           'gci',
           'roache',
           'refinement'],
  'what': 'Expert drawers inside Card 4 exposing all 9 physical mesh dimensions, length-proportional auto-scaling, '
          'dynamic VOF free-surface mesh adaption, outlet numerical wave-damping beach length, and automated '
          '3-Grid ITTC Roache GCI uncertainty studies.',
  'why': 'Without an outlet numerical beach (~2 Kelvin wavelengths), stern waves reflect off the pressure outlet '
         'and contaminate drag convergence; 3-grid GCI quantifies exact numerical discretization uncertainty U_SN '
         '[%] for ITTC/class verification.',
  'read': "- Keep 'Scale Base Sizes with LWL / 3.014 m' ON when switching between model hulls (~3 m) and "
          'full-scale ships (~150 m) so cell counts stay invariant.\n'
          "- Keep 'Outlet Numerical Wave-Damping Beach' ON (2.0 × λ) for all calm-water and regular/irregular wave "
          'VOF runs.',
  'where': "1 · Hull & Domain -> Card 4 -> 'All 9 Base Sizes…' & 'VOF Interface Adaption, Beach & GCI Study' "
           'drawers.',
  'related': ['s1_mesh_yplus_gci', 'th_vof_ittc_gci', 's1_analytics_mesh'],
  'cards': [{'card': 'Advanced Mesh Sizes, VOF Adaption & 3-Grid GCI Drawers',
             'rows': [['Surface Min / Max / Hull Face / Default BOI Size',
                       'Core Linear Mesh Sizes [m]',
                       'Controls curvature capture at stem/sternpost, far-field hexcore limit, wetted hull '
                       'triangle size, and fallback BOI size.'],
                      ['FS Prism First Height / Layers / Growth',
                       'Waterline VOF Band Sizing',
                       'Builds thin horizontal cells across z = z_wl to keep the air–water interface crisp over '
                       '15–20 cells per wave height.'],
                      ['Steady VOF Interface Mesh Adaption',
                       'Dynamic Air–Water Refinement',
                       'Splits cells straddling 0.1 < α_w < 0.9 every N iterations up to Max Refine Level and '
                       'optionally freezes after convergence.'],
                      ['Outlet Numerical Wave-Damping Beach',
                       'Momentum Sink Zone [×λ]',
                       'Damps outgoing Kelvin and incident waves over 1.5–3.0 wavelengths upstream of the pressure '
                       'outlet.'],
                      ['Run 3-Level GCI Refinement Study',
                       'Automated Coarse/Medium/Fine Solve',
                       'Meshes and solves all enabled grid levels (√2 refinement ratio) and computes Roache '
                       'GCI_fine [%] and observed order p.']]}],
  'outputs': ['Length-invariant physical mesh sizing table (`[m]` and `[mm]`) written into the automated PyFluent '
              'watertight meshing journal.',
              'Dynamic VOF interface mesh adaption schedule keeping the air–water jump sharp (`15–20` cells across '
              'wave height).',
              'Reflection-free outlet numerical wave-damping beach (`1.5–3.0 × λ_Kelvin`) preventing stern-wave '
              'reflections.',
              '3-Grid Roache Grid Convergence Index (`GCI_fine [%]`, asymptotic range ratio, and observed order of '
              'accuracy `p`) across Coarse/Medium/Fine meshes.']},
 {'id': 's1_analytics_hydro',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Right Dock: Hydrostatics Tab (SAC, Holtrop & Stability)',
  'keys': ['hydrostatics',
           'sac',
           'sectional area curve',
           'holtrop',
           'mennen',
           'ittc',
           'lwl',
           'bwl',
           'wsa',
           'cb',
           'cp',
           'cm',
           'kb',
           'km',
           'gm',
           'gz',
           'preflight'],
  'what': 'Real-time naval-architectural dashboard displaying 6 headline KPI scorecards, the Sectional Area Curve '
          'A_x(x/LWL), Holtrop–Mennen (1984) baseline resistance curve R_T(V), hydrostatic particulars & form coefficients, '
          'intact stability, and ITTC preflight checks.',
  'why': 'Provides an instant physics sanity check in milliseconds: before running a single CFD iteration, you '
         'know exact displacement, LCB, transverse metacentric height GM_T, longitudinal volume distribution '
         'A_x(x), and empirical baseline resistance R_T.',
  'read': '- Sectional Area Curve A_x(x/LWL): Smooth bell/shoulder shape indicates fair volume distribution; '
          'abrupt kinks reveal CAD defects or unclosed transoms.\n'
          '- Intact Stability: Positive GM_T (> 0.15 m ship scale) confirms upright transverse stability; switch '
          "TopBar layout to 'Quad 2×2' to view GZ(φ) and Δ(T) simultaneously.",
  'where': "1 · Hull & Domain -> Right Analytics Dock -> 'Hydrostatics' tab.",
  'related': ['s1_waterline_stability', 'th_hydro_holtrop', 's1_analytics_features'],
  'cards': [{'card': 'Right Dock · Hydrostatics Tab',
             'rows': [['6 Headline KPI Scorecards',
                       'LWL · Δ · WSA · CB/CP/CM · Fn/Re · y₁',
                       'Live waterline length, mass/volume displacement, wetted/waterplane area, form '
                       'coefficients, Froude/Reynolds, and first prism height.'],
                      ['ITTC & Mesh Preflight Banner',
                       'All / Warnings / OK Filter',
                       "Appears when clicking 'Verify Setup'; checks watertightness, blockage, beach fit, y+, and "
                       'provides a 1-click jump to Studio 2.'],
                      ['Sectional Area Curve A_x(x/LWL)',
                       'Submerged Area Distribution [m²]',
                       'Plots submerged cross-sectional area from stern to bow along with midship area A_M and '
                       'longitudinal center of buoyancy LCB.'],
                      ['Holtrop–Mennen (1984) Curve',
                       'Empirical R_T(V) Baseline [N]',
                       'Statistical resistance benchmark plotted across speed [knots] for immediate comparison '
                       'against 3D VOF CFD.'],
                      ['Hydrostatic Particulars & Intact Stability',
                       'Particulars & Metacentric Heights',
                       'Full table of LWL, BWL, T, LOA, AWP, CWP, LCB, LCF, KB, BM_T, KM_T, KM_L, and GM_T.']]}],
  'outputs': ['6 live naval-architectural KPI scorecards (`LWL`, `Δ`, `WSA`, `CB/CP/CM`, `Fn/Re`, `First Prism '
              'y₁`).',
              'Interactive Sectional Area Curve `A_x(x/LWL)` pinpointing longitudinal volume distribution, '
              'shoulders, and `LCB`.',
              'Empirical Holtrop–Mennen (1984) bare-hull resistance & effective power curve `R_T(V)`, `P_E(V)` '
              'across speed.',
              'ITTC & Mesh Preflight diagnostic pass/warning checklist certifying geometry, blockage, beach '
              'length, and `y+` before CFD.']},
 {'id': 's1_analytics_features',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Right Dock: Hull Features Tab (Bulb, Transom & Envelope)',
  'keys': ['hull features',
           'bulbous bow',
           'transom',
           'submerged transom',
           'skeg',
           'envelope',
           'bounding box',
           'watertight'],
  'what': 'Automated geometric feature inspector reporting detected naval-architectural features (wet vs. dry '
          'transom, bulbous bow, skeg/keel, centerline symmetry closure) and exact model/ship bounding dimensions.',
  'why': 'A submerged transom generates separated turbulent stern wake requiring finer stern BOI resolution and '
         'modifies Holtrop transom pressure drag.',
  'read': "- Verify 'Model Envelope' vs. 'Ship Envelope (×λ)' matches your General Arrangement drawing.\n"
          '- Review any amber geometry warnings (e.g., open deck edges above z_wl or aspect-ratio slivers) before '
          'meshing.',
  'where': "1 · Hull & Domain -> Right Analytics Dock -> 'Hull Features' tab.",
  'related': ['s1_hull_cad', 'req_hull_cad_rules'],
  'cards': [{'card': 'Right Dock · Hull Features Tab',
             'rows': [['Detected Naval-Architectural Features',
                       'Transom, Bulb, Symmetry & Closure',
                       'Reports submerged transom area, bow bulb presence, centerline y=0 plane detection, and CAD '
                       'face count.'],
                      ['Loaded CAD / Mesh Envelope',
                       'X, Y, Z Extents & Facet Count',
                       'Displays exact model-scale and ship-scale bounding-box lengths, beams, depths, and '
                       'triangle/B-Rep counts.']]}],
  'outputs': ['Automated hull feature detection report (`Submerged Transom Area`, `Bulbous Bow`, `Centerline y=0 '
              'Closure`, `Appendage/Skeg`).',
              'Dual-scale bounding envelope table (`Model [m]` and `Ship ×λ [m]` length, beam, depth, '
              'triangle/face counts).',
              'Pre-meshing CAD topology warnings highlighting open deck edges, non-manifold seams, or unit-factor '
              'mismatches.',
              'Input form modifiers feeding transom pressure drag and bulbous-bow wave cancellation into baseline '
              'theory estimates.']},
 {'id': 's1_analytics_mesh',
  'group': '1 · Hull & Domain Studio',
  'title': 'Studio 1 · Right Dock: Effective Mesh & y+ Tab (Cell & VRAM Budget)',
  'keys': ['effective mesh',
           'cell budget',
           'ram',
           'vram',
           'gpu fits',
           'gci coarse',
           'gci fine',
           'ittc-57',
           'c_f',
           'boundary layer'],
  'what': 'Detailed mesh-engineering breakdown displaying the Fluent-calibrated Poly-Hexcore Cell Budget card, '
          'hardware RAM & NVIDIA RTX GPU VRAM fit check, 3-Grid GCI cell counts, derived physical mesh sizes '
          '[m/mm], and the ITTC-1957 turbulent boundary-layer y+ table.',
  'why': 'Confirms before launching Fluent Meshing that cell counts are properly balanced across BOIs, '
         'free-surface prisms, and hull boundary layers, and verifies whether Double-Precision GPU solving fits '
         'inside available VRAM.',
  'read': "- Green 'Fits X GB ✓' badge indicates your estimated poly-hexcore mesh fits comfortably in NVIDIA RTX "
          'GPU Double-Precision VRAM.\n'
          "- Amber '> X GB (CPU MPI)' badge advises switching Solver mode in Studio 2 to multi-core CPU MPI (or "
          'increasing Global Size Factor).',
  'where': "1 · Hull & Domain -> Right Analytics Dock -> 'Effective Mesh & y+' tab (auto-focused when clicking "
           "'Estimate Cells').",
  'related': ['s1_mesh_yplus_gci', 'req_hardware_vram', 'th_vof_ittc_gci'],
  'cards': [{'card': 'Right Dock · Effective Mesh & y+ Tab',
             'rows': [['Est. Poly-Hexcore Mesh Card',
                       '4-Zone Stacked Cell Bar + RAM/VRAM',
                       'Breaks total cells into BOI Volumes, Free-Surface Prisms, Hull BL Prisms, and Hexcore '
                       'Far-Field, plus GCI Coarse/Medium/Fine totals.'],
                      ['Effective Mesh Sizes Derived',
                       'Actual Metres / Millimetres Used',
                       'Lists exact scaled surface min/max, hull face size, BOI sizes, and prism thicknesses '
                       'written to the Fluent Meshing journal.'],
                      ['ITTC-57 Boundary-Layer y+ Table',
                       'Re, C_F, u_τ, y₁ & δ₉₉',
                       'Shows friction velocity u_τ, exact first-layer height y₁ [mm], total prism stack '
                       'thickness, and boundary-layer thickness δ₉₉.']]}],
  'outputs': ['4-zone stacked cell breakdown bar (`BOI Volumes`, `Free-Surface Prisms`, `Hull BL Prisms`, `Hexcore '
              'Far-Field`) + 3-grid GCI totals.',
              'Hardware readiness badge confirming System RAM `[GB]` and Double-Precision NVIDIA RTX GPU VRAM fit '
              '(`Fits X GB ✓` vs. `CPU MPI`).',
              'Exact scaled metre/millimetre table of all 9 mesh sizing controls passed to Ansys Fluent Meshing.',
              'ITTC-1957 flat-plate turbulent boundary-layer table (`Re_L`, `C_F0`, friction velocity `u_τ`, `y₁`, '
              'prism stack thickness, `δ₉₉`).']},
 {'id': 's2_speed_motion_waves',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Card 1: Speed, Motion & Sea State',
  'keys': ['speed',
           'knots',
           'froude',
           'fn',
           'motion',
           'captive',
           'quasi_static',
           'sinkage',
           'dfbi',
           'heave',
           'pitch',
           'waves',
           'stokes',
           'jonswap',
           'added resistance'],
  'what': 'Sets tow-tank carriage or ship speed (m/s, kn, or Froude number Fn), hull dynamic attitude mode '
          '(Captive, Quasi-Static sinkage/trim sequence, or transient 2-DOF DFBI free heave/pitch), and '
          'open-channel regular/irregular incident waves with live 3D wave preview.',
  'why': 'Above Fn ≈ 0.20, dynamic squat (sinkage) and bow-up/down trim alter resistance by 5–15%, while '
         'head/oblique sea waves introduce added wave resistance R_AW that governs realistic sea-margin powering.',
  'read': "- Enabling 'Open-Channel Incident Waves' immediately renders the 3D Stokes wave elevation mesh in the "
          'central viewport and previews wavelength λ, steepness H/λ, and analytical added resistance R_AW [N].\n'
          "- Use 'Captive' for fast baseline runs, 'Quasi-Static Sinkage & Trim' for steady calm-water attitude "
          "equilibrium, and '2-DOF DFBI' for unsteady wave seakeeping.",
  'where': '2 · Tow Tank CFD -> Left Inspector -> Card 1 · Speed, Motion & Sea State.',
  'related': ['s2_selfprop_sweep', 's2_solver_numerics_queue', 'vp_layers_transparency'],
  'cards': [{'card': '1 · Speed, Motion & Sea State',
             'rows': [['Speed / Unit / Given For',
                       'm/s · Knots [kn] · Froude [Fn]',
                       'Specify speed at Model or Ship scale; Froude scaling V_ship = V_model × √λ converts '
                       'automatically.'],
                      ['Hull Dynamic Motion Mode',
                       'Captive / Quasi-Static / 2-DOF DFBI',
                       'Fixed attitude, iterative hydrostatically-retrimmed mesh sequence, or transient '
                       '6-DOF/2-DOF dynamic fluid-body interaction.'],
                      ['Coarse-to-Fine Mesh Sequence',
                       'Multi-Grid Solution Interpolation',
                       'Initializes finer meshes from converged coarser VOF fields to accelerate free-surface '
                       'development.'],
                      ['Open-Channel Incident Waves',
                       'Stokes-5 / JONSWAP / Pierson–Moskowitz',
                       'Configures wave height H (or H_s), period T (or T_p), heading β (180° = head seas), '
                       'peak-enhancement γ, and spectral components N.']]}],
  'outputs': ['Synchronized model/ship speed state (`V_model [m/s]`, `V_ship [kn]`, Froude number `Fn`, Reynolds '
              'number `Re_L`, Kelvin wavelength `λ_K [m]`).',
              'Dynamic running attitude prediction (`Sinkage σ [mm]` and `Dynamic Trim τ [°]`) when `Quasi-Static` '
              'or `2-DOF DFBI` is active.',
              'Open-channel VOF wave boundary condition (`Stokes-5`, `JONSWAP`, or `Pierson–Moskowitz`) + '
              'analytical ISO 15016 `STAWAVE-2` added wave resistance `R_AW [N]`.',
              'Coarse-to-fine multi-grid initialization sequence accelerating VOF free-surface wave development.']},
 {'id': 's2_selfprop_sweep',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Card 2: Self-Propulsion, Propeller Position & Speed Sweep',
  'keys': ['self-propulsion',
           'propeller position',
           'x aft',
           'immersion',
           'tip submergence',
           'actuator disk',
           'sfc',
           'b-series',
           'wake',
           'thrust deduction',
           'speed sweep'],
  'what': 'Selects Bare-Hull Towed, Nominal Wake Sampling Disk, or Self-Propelled VOF Actuator Disk; displays and '
          'edits the exact Stern Propeller Position (x, y, z, Diameter D, Hub d_h/D, Shaft Immersion h, Tip '
          'Submergence); and configures Multi-Speed Resistance / Self-Propulsion Sweeps.',
  'why': 'Self-propulsion thrust deduction t, wake fraction w_T, and free-surface ventilation depend directly on '
         'where the actuator disk sits in the stern aperture (x aft of midship, y shaft offset, z below the z = 0 '
         'still waterline).',
  'read': '- Propeller Position in Self-Propulsion & Speed Sweep: Displayed and editable directly on Card 2 in '
          'both CFD coordinates (+x aft of midship, y offset, z relative to WL so h = -z is immersion) and CAD '
          "Model / Ship (×λ) coordinates, with a live 'Tip +mm below WL' submergence check.\n"
          '- Across a Multi-Speed Sweep, the disk stays fixed on the hull stern frame (x, y, z) across all speeds, '
          'solving equilibrium n_SP(V), K_T(V), K_Q(V) at every speed point (and is documented with a 2-view stern '
          'clearance drawing in the HTML/PDF reports).',
  'where': '2 · Tow Tank CFD -> Left Inspector -> Card 2 · Self-Propulsion & Speed Sweep.',
  'related': ['s1_boundaries_prop_plane', 's3_operating_point', 's2_analytics_results'],
  'cards': [{'card': '2 · Self-Propulsion & Speed Sweep',
             'rows': [['Propulsion Coupling Mode',
                       'Bare Towed / Wake Disk / Self-Propelled VOF',
                       'Controls whether the stern disk is off, passively sampling nominal wake w(r, θ), or '
                       'actively injecting axial/swirl momentum.'],
                      ['Stern Propeller Position (x, y, z, D)',
                       'CFD, CAD Model & Ship Coordinates',
                       'Shows and edits x Aft [m], y Offset [m], z WL [m], Diameter D [m], Hub d_h/D, Single/Twin '
                       "arrangement, Shaft Immersion h, and Tip Submergence ('Auto Stern' resets to hull-aperture "
                       'fit).'],
                      ['Open-Water Curve Source',
                       'Synthesized 3D Blade / B-Series / CSV',
                       'Selects the propeller K_T(J), K_Q(J) and radial loading law driving the VOF actuator '
                       'disk.'],
                      ['B-Series & Powering Margins (Expert)',
                       'Z, AE/A0, P/D, Sea Margin & η_S',
                       'Configures Wageningen B-Series geometry, Burrill/Keller cavitation sizing, sea margin '
                       '(15%), shaft efficiency, and self-propulsion passes.'],
                      ['Multi-Speed Resistance Sweep',
                       'Single-Mesh Speed Curve Solver',
                       'Meshes once at top speed and marches across Min/Max/Points or a custom speed list (solving '
                       'self-propulsion at each speed when enabled).'],
                      ['Sweep Existing Mesh',
                       'Solve Speeds Without Re-Meshing',
                       'Re-uses an already-generated .msh.h5 mesh to evaluate new speed points immediately.']]}],
  'outputs': ['Self-propulsion equilibrium operating point (`n_SP [RPM]`, advance ratio `J`, `K_T`, `10K_Q`, '
              'thrust `T`, torque `Q`, skin-friction correction `F_D`).',
              'Hull–propeller interaction factors extracted directly from 3D VOF CFD: Taylor wake fraction `w_T`, '
              'thrust deduction `t`, hull efficiency `η_H`, and quasi-propulsive efficiency `η_D`.',
              'Circumferential & radial stern wake field `w(r, θ)` (`polar_wake.csv` / `.json`) ready for 1-click '
              'import into Studio 3.',
              'Multi-speed resistance & self-propulsion curves `R_T(V)`, `P_E(V)`, `P_D(V)`, `n_SP(V)` solved '
              'across your speed matrix.']},
 {'id': 's2_solver_numerics_queue',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Card 3: Solver, Stages, GPU & Run Controls',
  'keys': ['solver',
           'fluent',
           'ansys',
           'mpi',
           'cores',
           'iterations',
           'gpu',
           'cuda',
           'rtx',
           'dry-run',
           'stages',
           'preflight',
           'build reports',
           'stop',
           'continue'],
  'what': 'Main execution deck for Ansys PyFluent tow-tank simulations: selects installed Ansys version (2024 R2 – '
          '2027+), MPI core count, max iterations, NVIDIA CUDA/RTX GPU solver acceleration, Dry-Run verification, '
          'individual pipeline stages, graceful Stop & Save, and Continue Last Solve.',
  'why': 'Stage pills let you re-run post-processing or report generation in seconds without re-solving, while '
         "'Stop & Save' writes clean .cas.h5/.dat.h5 files at the end of the current iteration so nothing is lost.",
  'read': "- Run 'Preflight Checks' (or 'Dry-Run Pipeline Verification') before a long solve to validate "
          'hydrostatics, CAD export, and PyFluent journal generation in ~5 seconds.\n'
          "- Enable 'NVIDIA CUDA / RTX GPU Acceleration' when Studio 1's Cell Budget badge confirms 'Fits X GB ✓' "
          'for 3–6× faster steady VOF iterations.',
  'where': '2 · Tow Tank CFD -> Left Inspector -> Card 3 · Solver, Numerics & Batch Queue.',
  'related': ['s2_solver_advanced_numerics',
              's2_analytics_queue_gallery',
              'req_hardware_vram',
              'req_ansys_licensing'],
  'cards': [{'card': '3 · Solver, Numerics & Batch Queue',
             'rows': [['Ansys Release Target',
                       'Auto / 2024 R2 .. 2027 R1+',
                       'Targets a specific installed Ansys Fluent release or automatically picks the newest '
                       'verified installation.'],
                      ['Solver MPI Cores / Max Iterations',
                       'Parallel Partitions & Iteration Cap',
                       'Physical CPU cores (not hyperthreads) for MPI partitioning and upper iteration ceiling '
                       '(auto-stop finishes earlier when converged).'],
                      ['NVIDIA CUDA / RTX GPU Acceleration',
                       'Native Fluent GPU Solver Toggle',
                       'Offloads linear-system & VOF flux assembly onto CUDA-capable NVIDIA RTX GPUs.'],
                      ['Dry-Run Pipeline Verification',
                       'No-License Setup & Journal Test',
                       'Executes hydrostatics, CAD export, and journal synthesis without launching Fluent to '
                       'verify zero configuration errors.'],
                      ['Stage Pills (hydro..report)',
                       'Selective Pipeline Stage Toggles',
                       'Toggle hydro, geometry, mesh, solve, post, and report stages individually.'],
                      ['Preflight Checks / Build Reports',
                       'Audit & Report Rebuilder',
                       'Runs ITTC preflight diagnostics or rebuilds PDF/HTML/DOCX engineering reports from '
                       'existing solved data.'],
                      ['Stop & Post-Process Now / Finish Stage / Discard / Force Kill',
                       '4-Mode Clean Mid-Run Stop',
                       'Interrupts PyFluent cleanly at iteration end, writes .cas.h5/.dat.h5, and runs 3D Post & '
                       "Reports ('save'), finishes the active stage ('stage'), discards unsaved steps ('discard'), "
                       "or kills the process tree ('terminate_discard')."],
                      ['Continue Last Solve (+Iters)',
                       'Checkpoint Resume',
                       'Appends +N iterations to a saved bare-hull or self-propelled .cas.h5/.dat.h5 solve.']]}],
  'outputs': ['Converged Ansys Fluent 2-phase VOF case & data checkpoints (`.cas.h5` and `.dat.h5`) on CPU MPI or '
              'NVIDIA CUDA/RTX GPU.',
              'Extracted 3D post-processing surfaces (hull scalar contours, 3D Kelvin free-surface '
              'elevation, 3D flow planes, vortex iso-surfaces).',
              'License-free `Dry-Run` verification bundle (`.py` PyFluent journals, watertight `.stl`/`.step` '
              'exports, and preflight audit).',
              'Standalone Tow-Tank CFD engineering reports (`.pdf`, interactive `.html`, `.pptx`, `.docx`, and '
              'simulation run ledger record).']},
 {'id': 's2_live_telemetry',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Right Dock: Live Telemetry Tab & Mid-Run Stop Control',
  'keys': ['live telemetry',
           'streaming',
           'stop and post-process',
           'mid-run stop',
           'rpm loop',
           'thrust balance',
           'moving mean',
           'wall time',
           'residuals'],
  'what': 'Real-time solver telemetry dashboard streaming per-iteration forces (R_T, R_F, R_P + '
          '100-iteration damped moving mean), scaled log10 residuals, self-propulsion actuator-disk RPM & '
          'thrust-balance updates, wall y+ & max-velocity robustness monitors, and 4-mode clean mid-run stop '
          'controls.',
  'why': 'Long 3D VOF runs take 15–90 minutes; watching live R_T moving-mean stabilization and self-propulsion '
         "thrust balance lets you click 'Stop & Post-Process Now' the moment engineering convergence is achieved — "
         'saving hours while still generating full 3D contours, flow fields, and PDF/HTML reports.',
  'read': "- Watch 'R_T Moving Mean (100-it)' flatten inside your ±0.5% engineering band; on self-propelled runs, "
          "confirm 'Thrust Balance |ΔT|/T' drops below 0.5%.\n"
          "- Click 'Stop & Post-Process Now' anytime during solving to finish the current iteration, write "
          '.cas.h5/.dat.h5, and run full 3D post-processing + reports.',
  'where': "2 · Tow Tank CFD -> Right Analytics Dock -> 'Live Telemetry' tab (and Left Inspector Card 3 Mid-Run "
           'Stop panel).',
  'related': ['s2_solver_numerics_queue', 's2_analytics_results', 'vp_flowfield_wakedisk'],
  'cards': [{'card': 'Right Dock · Live Solver Telemetry & Clean Mid-Run Stop',
             'rows': [['Stop & Post-Process Now',
                       'Graceful Iteration Interrupt + Post',
                       "Calls solution.run_calculation.interrupt('end of iteration'), writes final "
                       '.cas.h5/.dat.h5, extracts 3D surfaces/flowfields, and builds reports.'],
                      ['Finish Stage / Discard / Force Kill',
                       'Granular Stop Policies',
                       'Stops cleanly between pipeline stages, aborts without overwriting prior results, or '
                       'terminates unresponsive child processes.'],
                      ['Live Force & Moving-Mean Chart',
                       'R_T · R_T(100-it Mean) · R_F · R_P',
                       'Real-time full-ship resistance breakdown [N] with Phase-1 → Phase-2 self-propulsion '
                       'transition marker.'],
                      ['Self-Propulsion RPM & Thrust Loop',
                       'RPM · Thrust T vs R_T(SP)−F_D · J',
                       'Tracks every actuator-disk update toward self-propulsion equilibrium.'],
                      ['Log10 Residuals & Robustness Monitors',
                       'Continuity/VOF · Wall y+ · V_max',
                       'Tracks numerical equation convergence alongside hull wall y+ and domain peak velocity.']]}],
  'outputs': ['Real-time per-iteration force history (`R_T`, `100-iter Moving Mean`, viscous `R_F`, pressure '
              '`R_P`) streamed live from the active solver.',
              'Live self-propulsion actuator-disk controller trace (`RPM`, `Thrust T` vs. `R_T(SP) - F_D`, advance '
              'ratio `J`, `|ΔT|/T [%]`).',
              'Equation residual convergence curves (`Continuity`, `X/Y/Z-Momentum`, `k`, `ω`, `VOF`) + live `Wall '
              'y+` and `V_max` stability monitors.',
              'Graceful mid-run checkpoint & full 3D post-processing (`Stop & Post-Process Now`) at the end of the '
              'active iteration.']},
 {'id': 's2_solver_advanced_numerics',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Card 3 Drawers: Advanced Fluent Turbulence, VOF, URFs & Auto-Stop',
  'keys': ['sst',
           'geko',
           'k-epsilon',
           'compressive',
           'hric',
           'presto',
           'body-force-weighted',
           'urf',
           'pseudo time',
           'anti-diffusion',
           'turbulence damping',
           'auto-stop'],
  'what': 'Expert numerical drawers inside Card 3 controlling turbulence closures (k-ω SST, GEKO, Realizable k-ε), '
          'VOF interface schemes (Compressive, Modified HRIC), pressure/momentum discretization, under-relaxation '
          'factors (URFs), blow-up auto-retry, and engineering drag-band auto-stop.',
  'why': 'Open-channel ship VOF requires Modified Body-Force-Weighted pressure discretization, Compressive sharp '
         'VOF with free-surface turbulence damping (preventing unphysical eddy viscosity at z_wl from smearing '
         'Kelvin waves), and drag-band convergence monitoring.',
  'read': "- Default 'Stop on Engineering Drag Band' (0.5% band over 250 iterations after iter 400) stops "
          'automatically as soon as R_T stabilizes.\n'
          "- Click 'Reset Fluent Workshop Defaults' anytime to restore ITTC/Workshop-validated VOF numerics.",
  'where': "2 · Tow Tank CFD -> Card 3 -> 'Advanced Fluent Turbulence, VOF & URFs' & 'Convergence Marks & "
           "Auto-Stop' drawers.",
  'related': ['s2_solver_numerics_queue', 'th_vof_ittc_gci', 's2_analytics_interactive'],
  'cards': [{'card': 'Advanced Fluent VOF Numerics & Auto-Stop Drawers',
             'rows': [['Pseudo Time-Scale & Blow-Up Retry',
                       'Coupled Pseudo-Transient Step',
                       "Default 1.0; if divergence occurs, 'Auto-Retry Blow-Up' automatically restarts cleanly at "
                       '0.5× time-scale.'],
                      ['Turbulence Model & Wall Treatment',
                       'k-ω SST / GEKO / Realizable k-ε',
                       'k-ω SST with y+-insensitive wall treatment is standard for ship stern adverse pressure '
                       'gradients.'],
                      ['VOF, Pressure & Momentum Schemes',
                       'Compressive · Mod. Body-Force · 2nd-Order',
                       'Sharp Compressive VOF + Modified Body-Force-Weighted pressure prevents spurious velocities '
                       'at the hydrostatic jump.'],
                      ['Free-Surface Turbulence Damping & Anti-Diffusion',
                       'Interface Sharpness Controls',
                       'Suppresses turbulent eddy viscosity across the air–water jump so Kelvin waves propagate '
                       'cleanly without numerical damping.'],
                      ['URF Pressure / Momentum / VOF',
                       'Under-Relaxation Factors [0.05..1.0]',
                       'Default 0.5 / 0.5 / 0.5; lower to 0.35 for high-Froude transom-detachment or steep wave '
                       'cases.'],
                      ['Auto-Stop Policy, Window & Band %',
                       'Engineering Drag-Band Convergence',
                       'Stops automatically when C_D / R_T stays within ±Tolerance % across the trailing Window of '
                       'iterations.']]}],
  'outputs': ['Sharp, un-smeared 3D Kelvin free-surface wave field preserved via Compressive VOF + free-surface '
              'turbulence damping.',
              'Spurious-current-free air–water interface via Modified Body-Force-Weighted pressure discretization.',
              'Automated divergence recovery (restarting cleanly at `0.5×` pseudo time-scale if a transient '
              'startup spike occurs).',
              'Automatic iteration termination the moment `R_T` stabilizes inside your `±Band %` trailing '
              'convergence window.']},
 {'id': 's2_analytics_results',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Right Dock: Results & Theory Tab (Drag Split & Reports)',
  'keys': ['r_t',
           'r_f',
           'r_p',
           'c_t',
           'p_e',
           'effective power',
           'theory vs cfd',
           'pdf report',
           'html report',
           'wave profile'],
  'what': 'Primary CFD post-processing summary displaying Total Resistance R_T, Frictional vs. Pressure split (R_F '
          '/ R_P), Effective Power P_E, mean wetted Wall y+, downloadable PDF/HTML/DOCX reports, hull wave profile '
          'ζ(x/L), and the Theory vs. 3D CFD comparison table.',
  'why': 'Comparing 3D VOF frictional drag R_F against ITTC-1957 and total drag R_T against Holtrop–Mennen '
         'immediately highlights form-factor (1+k) effects, wave-making humps/hollows, or mesh y+ issues.',
  'read': '- Agreement within ±2–6% of experimental tow-tank data (e.g., Wigley hull at Fn = 0.267) confirms '
          'high-quality VOF & prism resolution.\n'
          "- Pair this tab with the bottom 3D viewport bar ('Hull α' & 'Wave α' sliders) to inspect bow stagnation "
          'Cp and Kelvin wave troughs simultaneously.',
  'where': "2 · Tow Tank CFD -> Right Analytics Dock -> 'Results & Theory' tab.",
  'related': ['s2_analytics_interactive', 'vp_layers_transparency', 'th_vof_ittc_gci'],
  'cards': [{'card': 'Right Dock · Results & Theory Tab',
             'rows': [['Total Resistance R_T & C_T',
                       'Axial Tow Force [N / kN] & Coefficient',
                       'Net longitudinal fluid force on wetted hull zones normalized by ½ρ V² WSA.'],
                      ['Frictional / Pressure Split (R_F / R_P)',
                       'Shear vs. Normal Pressure Drag',
                       'Decomposes R_T into tangential viscous shear R_F and normal pressure (form + wave-making) '
                       'drag R_P.'],
                      ['Effective Power P_E & Wall y+',
                       'P_E = R_T × V & Mean Wetted y+',
                       'Tow power required before propulsive efficiency η_D, plus area-weighted wetted hull y+ '
                       'verification.'],
                      ['Generated Engineering Reports',
                       '1-Click PDF / HTML / DOCX',
                       'Download or open self-contained sign-off reports containing mesh stats, wave cuts, '
                       'convergence, and full-scale extrapolation.'],
                      ['Theory vs. 3D VOF CFD Table',
                       'ITTC-57 & Holtrop Comparison',
                       'Side-by-side comparison of R_T, C_T, R_F, C_F, R_P, and P_E with percentage delta.']]}],
  'outputs': ['Certified resistance decomposition: `R_T`, `R_F` (viscous shear), `R_P` (form + wave pressure), '
              '`C_T`, `C_F`, `C_R`, and Effective Power `P_E [W / kW]`.',
              'ITTC-1978 full-scale ship sea-trial extrapolation (`R_TS [kN]`, `P_E,ship [kW]`, `P_D,ship [kW]`, '
              '`C_TS`).',
              'Side-by-side `Theory (ITTC-57 / Holtrop–Mennen) vs. 3D VOF CFD` comparison table with percentage '
              'deltas.',
              '1-click links to generated Tow-Tank PDF, standalone interactive HTML, PowerPoint, and Unified '
              'Reports Hub.']},
 {'id': 's2_analytics_interactive',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Right Dock: Interactive CFD Tab (Wave Cuts, y+, Forces & Residuals)',
  'keys': ['interactive cfd',
           'wave cuts',
           'kelvin',
           'y+ histogram',
           'dr/dx',
           'force convergence',
           'residuals',
           'log10'],
  'what': 'Hoverable scientific trace charts extracted directly from the 3D CFD solution: hull wave profile '
          'ζ(x/L), longitudinal Kelvin wave cuts at transverse y/L offsets, wetted Wall y+ area histogram, '
          'longitudinal dR/dx accumulation, force monitors, and log10 residuals.',
  'why': 'Mean y+ alone can hide local bow/skeg spikes; the wetted y+ area histogram proves what fraction of hull '
         'area sits inside the target log-law window, while Kelvin wave cuts validate free-surface sharpness away '
         'from the hull.',
  'read': '- Hover any chart to read exact station coordinates and values via interactive crosshairs.\n'
          "- Check 'Force & Moment Convergence Monitors' to confirm R_T has plateaued flat rather than oscillating "
          'at termination.',
  'where': "2 · Tow Tank CFD -> Right Analytics Dock -> 'Interactive CFD' tab.",
  'related': ['s2_analytics_results', 's2_solver_advanced_numerics'],
  'cards': [{'card': 'Right Dock · Interactive CFD Charts',
             'rows': [['Hull Wave Elevation ζ(x/L)',
                       'Waterline Contact Trace [m]',
                       'Shows bow wave crest (+x = -0.5), midship trough, and stern shoulder/transom wave along '
                       'the hull side.'],
                      ['Longitudinal Kelvin Wave Cuts',
                       'Transverse y/L Free-Surface Cuts',
                       'Normalized wave elevation ζ/L along longitudinal lines for direct comparison with '
                       'tow-tank wave probes.'],
                      ['Wetted Hull Wall y+ Histogram',
                       'Area-Weighted y+ Distribution',
                       'Verifies that wetted hull cells avoid the buffer layer (5 < y+ < 30) when using wall '
                       'functions.'],
                      ['Longitudinal dR/dx Accumulation',
                       'Sectional Drag Buildup [N/m]',
                       'Pinpoints exactly which longitudinal stations (bow bulb, shoulders, transom) contribute '
                       'pressure vs. friction drag.'],
                      ['Force Monitors & Scaled Residuals',
                       'Iterative Convergence History',
                       'Tracks R_T, heave, and continuity/momentum/turbulence/VOF log10 residuals vs. '
                       'iteration.']]}],
  'outputs': ['Hull waterline wave-contact profile `ζ(x/L)` capturing bow stagnation crest, shoulder trough, and '
              'stern wave.',
              'Longitudinal Kelvin wave-cut traces `ζ/L` at standard transverse `y/L` offsets for direct tow-tank '
              'wave-probe comparisons.',
              'Area-weighted wetted hull `Wall y+` histogram proving boundary-layer prism placement outside the '
              'buffer layer.',
              'Cumulative & sectional axial drag buildup `dR/dx` pinpointing bow, shoulder, parallel midbody, and '
              'transom drag sources.']},
 {'id': 's2_analytics_queue_gallery',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Studio 2 · Right Dock: Sweep & Queue and Flow Plots Tabs',
  'keys': ['queue', 'batch', 'overnight', 'start queue', 'requeue', 'sweep preview', 'flow plots', 'gallery'],
  'what': 'Manages sequential unattended batch CFD jobs (multiple draughts, speeds, GCI studies, or hulls), '
          'displays planned speed-sweep y+ estimates, and renders post-processed diagnostic figures.',
  'why': 'Lets you queue several loading conditions or hull variants in the afternoon and return to completed '
         'meshes, solutions, run database entries, and PDF reports.',
  'read': "- Add jobs via Card 3 -> 'Overnight Batch Run Queue', then click 'Start Queue' here or in Card 3.\n"
          "- Click 'Load' on any finished queue item to bring its 3D CFD fields and telemetry straight into Studio "
          '2.',
  'where': "2 · Tow Tank CFD -> Right Analytics Dock -> 'Sweep & Queue' & 'Flow Plots' tabs.",
  'related': ['s2_solver_numerics_queue', 's4_active_study'],
  'cards': [{'card': 'Right Dock · Sweep & Queue + Flow Plots',
             'rows': [['Start Queue / Clear Finished',
                       'Sequential Batch Runner',
                       'Executes queued jobs one by one in isolated run folders so a single failed case never '
                       'aborts subsequent runs.'],
                      ['Load / Requeue / Folder / Remove',
                       'Per-Job Queue Actions',
                       'Reloads a completed job into the 3D viewport, re-runs a modified case, or opens its run '
                       'directory.'],
                      ['Planned Speed Sweep & y+ Preview',
                       'Pre-Solve Sweep Table',
                       'Lists every sweep speed [m/s, kn, Fn] and its estimated hull wall y+ on the shared '
                       'top-speed mesh.'],
                      ['Flow Plots Gallery',
                       'Rendered Post-Processing Figures',
                       "High-resolution exported figures with 1-click 'Full Size' workstation viewer launch."]]}],
  'outputs': ['Unattended sequential multi-job CFD execution across isolated run directories with fault tolerance.',
              'Pre-solve speed-sweep `Wall y+` verification table across all planned Froude numbers.',
              'High-resolution post-processed publication plots (`.png` / `.svg`) ready for reports and external '
              'CAD/image viewers.',
              '1-click recall of any completed batch run into the 3D viewport and simulation run database.']},
 {'id': 's3_operating_point',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Studio 3 · Card 1: Operating Point, Bollard Pull & Shroud Type',
  'keys': ['operating point',
           'pull from hull',
           'transit',
           'bollard',
           'j=0',
           'dual_point',
           'kort',
           '19a',
           '37',
           'pumpjet',
           'fpp',
           'cpp',
           'twin',
           'rpm',
           'wake',
           'thrust'],
  'what': 'Defines the propulsor mission and stern arrangement: imports wake/thrust directly from Studio 1/2, '
          'selects Transit (V_S > 0), Static Bollard Pull (J = 0), or Dual-Point Tug/AHTS synthesis, chooses Open '
          'vs. MARIN Kort Shrouded (19A, 37, Pumpjet 33) architecture, and configures FPP/CPP shafts.',
  'why': "Matching rotor diameter D, pitch distribution P(r)/D, and shaft RPM to the vessel's actual stern wake "
         'w(r, θ) and immersion depth h maximizes quasi-propulsive efficiency η_D (or static bollard tonnes/100 '
         'kW) before cavitation limits are hit.',
  'read': "- Click 'Pull Operating Point from Hull / CFD Run' to populate V_S, required thrust T = R_T/(1-t), wake "
          'w_eff, t, and shaft depth h automatically.\n'
          '- Selecting a MARIN Kort shroud (19A/37/33) automatically activates the cylindrical Kaplan tip law '
          '(0.8% D throat gap, 0° generator rake, Oosterveld ring-vortex nozzle thrust K_T,noz).',
  'where': '3 · Propulsor 3D -> Left Inspector -> Card 1 · Operating Point & Propulsor Type.',
  'related': ['s3_foil_skew_nozzle_esd', 's3_class_ice_optimizer', 'th_propulsor_bem_cav'],
  'cards': [{'card': '1 · Operating Point & Propulsor Type',
             'rows': [['Pull Operating Point from Hull / CFD',
                       '1-Click Hull → Propulsor Sync',
                       'Imports ship speed, resistance/thrust, wake fraction w_eff, thrust deduction t, and shaft '
                       'immersion from Studio 1/2.'],
                      ['Operating Regime',
                       'Transit / Static Bollard (J=0) / Dual-Point',
                       'Switches between free-running ship transit, zero-speed self-induced slipstream bollard '
                       'pull, or weighted tug/AHTS trade-off.'],
                      ['Propulsor Shroud / Duct',
                       'Open · Kort 19A · Kort 37 · Pumpjet 33',
                       'Kort 19A maximizes ahead tow pull; Kort 37 balances ahead/astern tug pull; Pumpjet 33 '
                       'decelerates inflow to delay tip cavitation.'],
                      ['Architecture & Arrangement',
                       'FPP vs. CPP · Single vs. Twin-Screw',
                       'CPP automatically enlarges hub ratio d_h/D ≥ 0.27 for spindle-palm hardware and enables '
                       'live ±15° CPP pitch preview.'],
                      ['Blade Count Z & Diameter D',
                       'Z = 3..7 (or Auto) · D [m] (0 = Auto)',
                       'Leave Z = Auto and D = 0 to let Studio explore optimal blade count and stern-aperture '
                       'diameter automatically.'],
                      ['V_S, Thrust, w_eff, t & Depth h',
                       'Hydrodynamic Design Point',
                       'Ship speed [m/s], required thrust per shaft [kN], Taylor wake fraction, thrust deduction, '
                       'and hydrostatic shaft immersion [m].'],
                      ['Prime-Mover Matching & RPM',
                       'Optimize Free RPM vs. Fixed MCR',
                       'Either solves optimal shaft speed n* [RPM] or designs pitch P/D to absorb engine MCR at '
                       'fixed shaft RPM.']]}],
  'outputs': ['Wake-matched propulsor design specification (`D [m]`, blade count `Z`, optimal shaft speed `n* '
              '[RPM]`, pitch `P/D`, expanded area `A_E/A_0`).',
              'Open-screw vs. MARIN Kort-shrouded (`19A`, `37`, `Pumpjet 33`) thrust partition (`K_T,rotor + '
              'K_T,nozzle` and static bollard pull `[t]`).',
              'Synchronized hull-to-propulsor inflow state (`V_S`, required thrust `T_req`, radial wake `w(r, θ)`, '
              'thrust deduction `t`, immersion `h`).',
              'Single-screw or twin-screw shaft inclination & hub-ratio (`d_h/D`) configuration for FPP or CPP '
              'mechanisms.']},
 {'id': 's3_foil_skew_nozzle_esd',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Studio 3 · Card 2: Foil Synthesis, Skew, Filleted Hub, Rudders, ESDs & Auto-Optimize',
  'keys': ['eppler',
           'naca66',
           'skew',
           'rake',
           'tip unloading',
           'kappel',
           'pbcf',
           'pss',
           'fillet',
           'rudder',
           'spade',
           'costa bulb',
           'steerable nozzle',
           'auto-optimize',
           'auto-shape'],
  'what': 'Configures 2D blade section synthesis (Inverse Eppler prescribed-Cp, NACA 66 a=0.8, Wageningen B), '
          'balanced wake skew, tip unloading, Kappel endplate tip-rake, PBCF/PSS energy-saving devices, '
          'chordwise variable root fillets, DNV/ABS-scantling steering rudders, and local Auto-Optimize Blade Shape '
          'screening.',
  'why': "Balanced skew phases blade entry through the 12 o'clock hull wake peak so leading-edge pressure pulses "
         'cancel across radii, while Inverse Eppler roof-top profiles widen the cavitation bucket and variable '
         'root fillets eliminate hub-junction fatigue cracks.',
  'read': "- Increase 'Max Tip Skew' (22°–38° on open screws) and 'Tip Unloading' (12%–22%) to suppress 1×BPF hull "
          'pulses and tip-vortex cavitation.\n'
          '- PBCF and Rudder Costa Bulb are mutually exclusive hub-vortex recovery devices — enabling one '
          'automatically disables the other to prevent physical clash.\n'
          '- Auto-Optimize Blade Shape runs local 3D Morino BEM + Tet10 multi-candidate screening across the 7 '
          'parametric radial curves (~10–30 s, no Ansys Fluent license required). It updates the active blade curves '
          'in memory, records a job entry, clears prior RANS open-water sign-off until re-run, and can be reversed '
          'via Undo / Reset.',
  'where': '3 · Propulsor 3D -> Blade Shape & ESDs (Card 2).',
  'related': ['s3_operating_point', 's3_analytics_nurbs', 's3_analytics_cad_openusd'],
  'cards': [{'card': '2 · Foil, Skew, Rake, Nozzles & ESDs',
             'rows': [['2D Foil Synthesis',
                       'Inverse Eppler · NACA 66 (a=0.8) · B-Series',
                       'Inverse Eppler tailors suction roof-top pressure distribution at every radius to maximize '
                       'cavitation inception margin.'],
                      ['Max Tip Skew / Generator Rake / Tip Unloading',
                       'Spanwise Planform & Loading Laws',
                       'Controls azimuthal skew [°], axial generator tilt [°] (0° in Kort shrouds), and '
                       'circulation unloading near r/R → 1.'],
                      ['Kappel Tip-Rake / PBCF / PSS',
                       'Hydrodynamic Energy-Saving Devices',
                       'Endplate tip-rake barrier, Boss-Cap Fins (1–2% η_D hub-vortex recovery), and upstream '
                       'Pre-Swirl Stator.'],
                      ['Chordwise Variable Root Fillet',
                       'LE / Mid Suction / TE Fillet r/t',
                       'Builds signed-distance clearance-verified chordwise variable root fillets (thick mid-chord stress relief, '
                       'slender LE/TE hydrodynamic fairing).'],
                      ['Auto-Optimize Blade Shape',
                       'Local BEM + Tet10 Screening (~10–30 s, No Fluent)',
                       'Evaluates candidate radial curve perturbations locally without launching Fluent, logs a job '
                       'history entry, and updates the active blade curves (reversible via Undo/Reset).'],
                      ['Steering & Rudder System',
                       'Spade · Twisted-LE + Costa · Steerable Kort',
                       'Sizes rudder blade, Costa bulb, and forged stock diameter to DNV/ABS rules with live ±35° '
                       '3D helm articulation.']]}],
  'outputs': ['3D NURBS blade geometry combining prescribed-`Cp` Inverse Eppler / NACA 66 hydrofoils, balanced '
              'skew, rake, tip unloading, and Kappel tip-rake.',
              'Chordwise variable hub-root fillets (`LE`, `Mid-Suction`, `TE r/t`) verified clash-free via implicit '
              'signed-distance clearance audit.',
              'Integrated Energy-Saving Devices (`PBCF` boss-cap fins or upstream `Pre-Swirl Stator PSS`) '
              'recovering rotational slipstream losses.',
              'DNV/ABS-scantling steering rudder (`Spade`, `Twisted-LE + Costa Bulb`, or `Steerable Kort`) with '
              'forged stock sizing and `±35°` 3D helm polar.']},
 {'id': 's3_class_ice_optimizer',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Studio 3 · Card 3: Class Scantlings, Ice, URN, Co-Kriging & RANS Sign-Off',
  'keys': ['cu3',
           'nab',
           'dnv',
           'abs',
           'ice class',
           'iso 484',
           'silent-e',
           'imo mepc',
           'pareto',
           'nsga2',
           'nsga3',
           'cokriging',
           'inject to vof',
           'rans sign-off'],
  'what': 'Enforces certified alloy properties, DNV/ABS/LR + Finnish-Swedish Ice Class scantlings, ISO 484 CNC '
          'tolerances, and DNV SILENT-E / IMO URN limits; runs multi-objective NSGA-II/III Co-Kriging optimization; and '
          'launches 1-click VOF self-propulsion injection or 3D PyFluent MRF RANS sign-off.',
  'why': 'Co-Kriging couples thousands of fast lifting-line evaluations with targeted 3D Morino BEM infill and '
         'implicit signed-distance clearance checks, delivering a structurally certified, cavitation-mitigated 3D rotor '
         'ready for CNC machining and 3D RANS verification.',
  'read': "- Use 'Fast Direct Wake-Adapted Synthesis (~3 s)' for rapid design iteration, or 'Multi-Objective "
          "NSGA-II / NSGA-III' for full Pareto trade-off exploration.\n"
          "- After synthesis, click 'Inject to VOF' to wire radial dT/dr, dQ/dr into Studio 2, or 'Run PyFluent 3D "
          "RANS Sign-Off' for an independent viscous poly-hexcore MRF calculation.",
  'where': '3 · Propulsor 3D -> Left Inspector -> Card 3 · Class, Ice, ISO 484 & Optimizer.',
  'related': ['s3_analytics_plots', 's3_analytics_cad_openusd', 'th_fem_fsi_openusd'],
  'cards': [{'card': '3 · Class, Ice, ISO 484 & Optimizer',
             'rows': [['Certified Alloy & Class Rule',
                       'Cu3 NAB · Cu4 MAB · 12Cr-4Ni · DNV+ABS',
                       'Sets yield/fatigue strength in seawater and enforces minimum root/0.6R/tip blade thickness '
                       'scantlings.'],
                      ['Ice Class & ISO 484 Tolerance',
                       'None / IC..IA Super · ISO 484-1/2 Class S..III',
                       'Adds Finnish–Swedish Baltic ice-torque/pyramid-load thickness margins and ISO 484-1 / ISO '
                       '484-2 CNC pitch (`±0.5%` Class S to `±1.5%` Class III) and thickness (`+2%/-1%` Class S) '
                       'inspection tolerances.'],
                      ['Acoustic URN & 1×BPF Pulse Limit',
                       'DNV SILENT-E/R · ISO 20283-5 · IMO MEPC.833',
                       'Enforces DNV SILENT-E (`DNV-RU-SHIP Pt.6 Ch.7`) 1/3-octave URN source-level curve `[dB re '
                       '1 µPa @ 1 m]` and ISO 20283-5 1×BPF hull pressure-pulse ceiling (default `≤ 2.5 kPa`).'],
                      ['Synthesis & Optimization Engine',
                       'NSGA-II/III · Sobol+BEM · Direct',
                       'Selects multi-objective Pareto optimizer with Matérn-3/2 Co-Kriging BEM infill and implicit '
                       'signed-distance clearance constraints.'],
                      ['Inject to VOF / 3D OW Domain STEP',
                       'CFD Coupling Actions',
                       'Pushes custom radial body-force laws into Studio 2 or exports a ready-to-mesh '
                       'periodic/full MRF CFD domain STEP solid.'],
                      ['Run PyFluent 3D RANS Sign-Off',
                       'Automated 3D Viscous MRF Verification',
                       'Meshes and solves the 3D rotor (+ Kort shroud if ducted) in Ansys Fluent (CPU or RTX GPU) '
                       'and overlays K_T,RANS on the open-water curve.']]}],
  'outputs': ['Multi-objective Pareto-optimal 3D propulsor certified simultaneously for shaft power `P_D`, '
              'cavitation erosion `ERI`, `1×BPF` hull pulse, `URN`, and Class FEM safety factor.',
              'Classification scantling & ice-load compliance report (`DNV / ABS / LR` + `Finnish–Swedish Ice '
              'Class IC..IA Super` + `ISO 484` CNC tolerances).',
              'Radial body-force table (`dT/dr`, `dQ/dr`) injected directly into Studio 2 VOF self-propulsion with '
              '1 click (`Inject to VOF`).',
              'Automated Ansys PyFluent `360°` 3D viscous poly-hexcore MRF RANS open-water verification '
              '(`K_T,RANS`, `10K_Q,RANS`, `η_0,RANS`).']},
 {'id': 's3_analytics_plots',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Studio 3 · Right Dock: Interactive Plots Tab (Pareto, Cavitation, URN & Campbell)',
  'keys': ['pareto',
           'cavity map',
           'eri',
           'cis',
           'urn spectrum',
           'oaspl',
           'campbell',
           'resonance',
           'helm polar',
           'open water',
           'kt',
           'kq'],
  'what': 'Interactive certification dashboard presenting 6 propulsor KPI scorecards, the Clickable Pareto '
          'Frontier, 360° Azimuthal Sheet-Cavity Map, 1/3-Octave URN Source Spectrum, Campbell Modal Resonance '
          'Diagram, ±35° Steering Helm Polar, Bollard Trial Curve, and Open-Water K_T/10K_Q/η_0 curves.',
  'why': 'Clicking any candidate dot on the Pareto Frontier immediately morphs the 3D rotor in the central '
         'viewport and updates all KPIs, making trade-offs between shaft power P_D [kW], 1×BPF hull pulse [kPa], '
         'and cavitation erosion risk ERI completely visual.',
  'read': '- ERI < 0.35 = MINIMAL erosion risk; 1×BPF Hull Pulse below red dashed ISO 20283-5 line = PASS; Goodman '
          'Fatigue SF ≥ 1.50 = PASS.\n'
          '- Campbell Resonance Margin ≥ 15% confirms the 1st wet cantilever blade frequency f₁,wet avoids Z×RPM '
          'excitation.',
  'where': "3 · Propulsor 3D -> Right Analytics Dock -> 'Interactive Plots' tab.",
  'related': ['s3_class_ice_optimizer', 's3_analytics_nurbs', 'th_propulsor_bem_cav'],
  'cards': [{'card': 'Right Dock · Interactive Plots Tab',
             'rows': [['6 Certification KPI Scorecards',
                       'P_D · η_D / Pull · ERI · 1×BPF · URN · FEM SF',
                       'Color-coded pass/warn tiles summarizing power, efficiency/bollard pull, cavitation '
                       'erosion, hull pulse, noise margin, and Tet10 safety factor.'],
                      ['Clickable Pareto Frontier',
                       'P_D vs. 1×BPF Pulse / ERI / URN',
                       "Click any Pareto candidate dot to inspect its 3D geometry live; click 'Restore Winner' to "
                       'return to the certified optimum.'],
                      ['360° Azimuthal Sheet-Cavity Map',
                       'δ_cav(r, θ) Polar Contour [mm]',
                       'Shows suction-back and pressure-face vapor sheet thickness around the 360° wake disk (0° = '
                       "12 o'clock wake peak)."],
                      ['1/3-Octave URN & Campbell Diagram',
                       '10 Hz–100 kHz dB & Wet Modal Fan',
                       'Compares source levels against DNV SILENT-E / IMO limits and plots wet natural frequencies '
                       'vs. engine RPM harmonics.'],
                      ['Helm Polar, Bollard & Open-Water',
                       'F_Y(δ), Pull(P_D) & K_T/10K_Q/η_0(J)',
                       'Full maneuvering rudder force/stock-torque polars, ahead/astern tug pull curves, and '
                       'open-water characteristics.']]}],
  'outputs': ['6 color-coded certification KPI tiles (`Delivered Power P_D`, `η_D / Bollard Pull`, `Cavitation '
              'ERI`, `1×BPF Hull Pulse`, `URN Margin`, `Tet10 Goodman SF`).',
              'Interactive Clickable Pareto Frontier morphing the live 3D rotor and updating all charts on every '
              'candidate click.',
              '360° azimuthal unsteady sheet-cavitation thickness polar `δ_cav(r, θ) [mm]` and 1/3-octave URN '
              'spectrum (`10 Hz – 100 kHz`) vs. DNV SILENT-E / IMO limits.',
              'Wet Campbell modal resonance diagram (`f_1,wet` vs. `1×RPM` and `Z×RPM`), `±35°` rudder helm polar, '
              'bollard pull curve, and open-water `K_T / 10K_Q / η_0(J)` chart.']},
 {'id': 's3_analytics_nurbs',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Studio 3 · Right Dock: Radial NURBS & Fillet Tab (C² B-Spline & Root Clearance)',
  'keys': ['radial nurbs',
           'b-spline',
           'c2',
           'control points',
           'p0',
           'p4',
           'root fillet',
           'sdf',
           'clearance',
           'curvature',
           'fairness'],
  'what': 'Interactive C² cubic B-spline editor for fine-tuning P0..P4 control points across all 7 '
          'radial/chordwise laws (P/D, c/D, Skew, Rake, t/D, Camber f/c, and Fillet R(ξ)) with real-time 3D rotor '
          'morphing, C² second-derivative fairness plots, and implicit signed-distance clearance checks.',
  'why': 'Direct station-by-station table edits introduce spanwise ripples that trigger CNC chatter and local '
         'cavitation streaks; editing cubic B-spline NURBS control polygons guarantees C² curvature continuity from hub to '
         'tip.',
  'read': '- Drag or step any P0..P4 control point to sculpt the curve and watch the 3D rotor update live.\n'
          "- Confirm green 'C² Curvature Fair' and 'Clearance PASS' badges before clicking 'Refresh CAD' to write "
          'updated STEP AP242 & IGES 5.3 solids.',
  'where': "3 · Propulsor 3D -> Right Analytics Dock -> 'Radial NURBS & Fillet' tab.",
  'related': ['s3_foil_skew_nozzle_esd', 's3_analytics_cad_openusd'],
  'cards': [{'card': 'Right Dock · Radial NURBS & Fillet Tab',
             'rows': [['Law Selector (7 Spanwise/Chordwise Laws)',
                       'P/D · c/D · Skew · Rake · t/D · f/c · Fillet',
                       'Selects which radial B-spline distribution to inspect and sculpt interactively.'],
                      ['Control Polygon P0..P4',
                       'Hub-to-Tip NURBS Weights',
                       'Adjusts root, mid-span, and tip control points while preserving smooth C² second '
                       'derivatives d²y/du².'],
                      ['Implicit Signed-Distance Clearance Audit',
                       'Zero-Clash & Scantling Floor Check',
                       'Evaluates exact signed-distance fields to verify positive throat/blade clearance and class '
                       'thickness compliance.']]}],
  'outputs': ['C² curvature-continuous cubic B-spline radial laws across `P/D`, `c/D`, `Skew`, `Rake`, '
              '`t/D`, `Camber f/c`, and `Fillet R(ξ)`.',
              'Second-derivative fairness diagnostic curves `d²y/du²` guaranteeing ripple-free 5-axis CNC '
              'toolpaths.',
              'Implicit signed-distance clearance & class-thickness audit (`Clearance PASS` badge).',
              'Live-sculpted 3D rotor mesh & refreshed watertight STEP AP242 / IGES 5.3 NURBS solids.']},
 {'id': 's3_analytics_cad_openusd',
  'group': '3 · Propulsor 3D & CAD',
  'title': '3D NURBS CAD Solids & Foundry Inspection (STEP AP242 / IGES 5.3 / ISO 484)',
  'keys': ['cad',
           'nurbs',
           'b-rep',
           'manifold',
           'foundry',
           'step',
           'ap242',
           'iges',
           'cmm',
           'iso 484',
           'cold cnc',
           'offsets'],
  'what': 'Manufacturing and foundry CAD export hub generating exact watertight STEP AP242 & IGES 5.3 NURBS B-Rep '
          'solids (≤ 9.54 µm RMS fit for both running and cold-CNC unloaded cambered geometry), 5-axis ISO 484 CMM '
          'inspection probe tables, ITTC radial offset workbooks, and HTML/PDF certification dossiers.',
  'why': 'Delivers one single geometric source of truth simultaneously ready for 5-axis CNC blade machining, '
         'coordinate-measuring machine (CMM) foundry inspection to ISO 484-1 / ISO 484-2 tolerances, and Ansys '
         'SpaceClaim / Fluent watertight meshing.',
  'read': "- Set desired 'Helm δ' (±35°) and 'CPP Δφ' (±15°) in the bottom 3D viewport bar, then click 'Generate / "
          "Refresh CAD' to write watertight STEP AP242, IGES 5.3, and ISO 484 CMM deliverables.\n"
          '- Click any file badge to save a copy or launch directly in your local CAD / CAM workstation viewer.',
  'where': "3 · Propulsor 3D -> Right Analytics Dock -> 'KPIs & CAD Exports' tab.",
  'related': ['s3_analytics_stations', 'vp_layers_transparency', 'th_fem_fsi_openusd'],
  'cards': [{'card': 'Right Dock · KPIs & CAD Exports Tab',
             'rows': [['Running & Cold-CNC Unloaded STEP AP242',
                       '100% Watertight Manifold NURBS B-Rep',
                       'Writes exact STEP AP242 solids for hydrodynamic CFD meshing (hot running shape) and '
                       '5-axis CNC cambered workshop machining (inverse FSI unloaded shape).'],
                      ['Generate / Refresh CAD',
                       'STEP AP242 · IGES 5.3 · STL · CMM CSV',
                       'Exports exact analytical NURBS B-Rep solids for CAD/CFD plus 5-axis CMM surface-normal '
                       'probe coordinates and ISO 484 offsets.'],
                      ['Class & Hydro-Acoustic Sign-Off Table',
                       'Complete Numerical Dossier',
                       'Lists Model & Ship Rotor Thrust T [N / kN], Shaft Torque Q [N·m], η_0, η_D, ERI, CIS, '
                       '1×BPF, OASPL, σ_vM, Goodman SF, and f₁,wet.']]}],
  'outputs': ['Watertight `STEP AP242` (`.step`) and `IGES 5.3` (`.igs`) manifold NURBS B-Rep solids (`≤ 9.54 µm` '
              'RMS fit) for both hot running and cold-CNC unloaded cambered geometry.',
              'Articulated 3D stern propulsion assembly combining rotor, variable root fillets, hub/shaft, Kort '
              'shroud, PBCF/PSS energy-saving devices, and steering rudder.',
              '5-axis CMM inspection probe table (`ISO 484-1 / ISO 484-2` coordinates + surface normals `.csv`) and ITTC radial '
              'offsets workbook (`.xlsx`).',
              'Standalone 3D Propulsor & MRF Engineering Dossier (`.html` + `.pdf`) with 4-quadrant naval '
              'propeller shop drawing.']},
 {'id': 's3_analytics_stations',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Studio 3 · Right Dock: Radial Stations Tab (2D Foil Stack & Planform)',
  'keys': ['radial stations',
           '2d foil',
           'expanded outline',
           'planform',
           'camber',
           'thickness',
           'pitch angle',
           'circulation'],
  'what': 'Classical naval-architectural propeller drawing view pairing the 2D Expanded Blade Planform & Stacked '
          'Cylindrical Hydrofoil Sections (0.18R .. 1.00R) with the complete 9-column radial hydrodynamic & '
          'geometric station table.',
  'why': 'Lets propeller designers immediately inspect leading-edge skew sweep, root-to-tip thickness taper, '
         'camber line shape, and maximum-thickness circle placement in standard 2D shop-drawing projection '
         'alongside the interactive 3D rotor model.',
  'read': '- Click any radial chip (0.20R .. 0.95R) or hover the expanded planform to highlight that exact '
          'cylindrical hydrofoil section (Suction Back, Pressure Face, Mean Camber, and Max-t circle).',
  'where': "3 · Propulsor 3D -> Right Analytics Dock -> 'Radial Stations' tab.",
  'related': ['s3_foil_skew_nozzle_esd', 's3_analytics_nurbs'],
  'cards': [{'card': 'Right Dock · Radial Stations Tab',
             'rows': [['2D Expanded Blade Outline (Left SVG)',
                       'Developed Skewed Planform',
                       'Plots chordwise LE/TE sweep from hub d_h/D to tip 1.0R in ship millimetres.'],
                      ['Stacked Cylindrical Foil Profiles (Right SVG)',
                       'Suction, Pressure & Camber Curves',
                       'True-aspect-ratio hydrofoil sections stacked radially from root to tip with interactive '
                       'station selection.'],
                      ['9-Column Radial Station Table',
                       'r/R · c/D · P/D · φ · Skew · t_max · f/c · C_L · 100G',
                       'Exact geometric and Goldstein/BEM circulation values across all spanwise stations.']]}],
  'outputs': ['2D Expanded Blade Planform SVG showing developed leading/trailing-edge sweep in millimetres from '
              'hub `d_h/D` to tip `1.0R`.',
              'True-aspect-ratio stacked cylindrical hydrofoil sections (`0.18R .. 1.00R`) displaying Suction '
              'Back, Pressure Face, Mean Camber, and Max-`t` circle.',
              '9-column radial hydrodynamic & geometric table (`r/R`, `c/D`, `P/D`, pitch angle `φ [°]`, `Skew '
              '[°]`, `t_max [mm]`, `f/c`, `C_L`, circulation `100G`).',
              'Interactive station highlighter linking 2D shop-drawing radii directly to radial loading and '
              'cavitation behavior.']},
 {'id': 's4_active_study',
  'group': '4 · Studies & Run Database',
  'title': 'Studio 4 · Card 1: Active Parametric Study',
  'keys': ['active study', 'run study', 'rerun failed', 'csv', 'xlsx', 'dossier', 'pptx', 'delete study'],
  'what': 'Manages execution, recovery, spreadsheet export, and multi-design comparison dossier generation for the '
          'currently selected parametric study.',
  'why': 'Automates systematic speed-power curves, ballast/design/scantling draught matrices, and bow/stern '
         'hull-form trades with full fault isolation.',
  'read': "- Click 'Run Study' to solve all pending design rows sequentially; if one condition fails, 'Re-run "
          "Failed' solves only the failed rows.\n"
          "- Click 'Dossier' to generate comparative HTML/PDF/PPTX study reports, or 'CSV/XLSX' for spreadsheet "
          'post-processing.',
  'where': '4 · Studies & DB -> Left Inspector -> Card 1 · Active Parametric Study.',
  'related': ['s4_create_study', 's4_analytics_matrix', 's4_analytics_rundb'],
  'cards': [{'card': '1 · Active Parametric Study',
             'rows': [['Select Study',
                       'Workspace Study Switcher',
                       'Switches between saved Speed Series, Condition Table, and Multi-Hull studies in the '
                       'workspace.'],
                      ['Run Study / Re-run Failed',
                       'Batch Study Execution',
                       'Runs all designs or selectively retries interrupted/failed rows without repeating '
                       'converged points.'],
                      ['CSV/XLSX / Dossier / Delete',
                       'Export & Management Actions',
                       'Exports summary tables, builds multi-design engineering dossiers, or deletes a study (with '
                       "2-click 'Confirm?' protection)."]]}],
  'outputs': ['Batch multi-design CFD execution across all rows in the active Speed Series, Loading Condition '
              'Table, or Multi-Hull study.',
              'Comparative Multi-Design Study Engineering Dossier (`.html`, `.pdf`, and executive `.pptx` slide '
              'deck).',
              'Structured study summary workbooks (`.xlsx` and `.csv`) containing inputs, hydrostatics, `R_T`, '
              '`C_T`, `P_E`, and self-propulsion KPIs per row.',
              'Selective fault-isolated recovery (`Re-run Failed`) solving only interrupted rows without repeating '
              'converged points.']},
 {'id': 's4_create_study',
  'group': '4 · Studies & Run Database',
  'title': 'Studio 4 · Card 2: Create New Parametric Study',
  'keys': ['create study',
           'speed series',
           'condition table',
           'multiple hull files',
           'ballast',
           'scantling',
           'shared mesh'],
  'what': 'Wizard card building a new parametric study varying either a Speed Series, an arbitrary Loading '
          'Condition Table (Label, V, Draft, Trim, Δ), or Multiple Hull CAD Files.',
  'why': 'Clones your current verified baseline setup cleanly into numbered design folders (`design_001..N`), '
         'automatically defaulting speed units to m/s for model-scale hulls and knots for ship-scale vessels.',
  'read': "- For a constant-draught Speed Series, choose 'Shared One-Mesh Sweep' under 'Each Design Runs' to mesh "
          'once at top speed and sweep rapidly.\n'
          '- For Condition Tables (varying Draft, Trim, or Displacement Δ) or Multiple Hulls, each design '
          'automatically generates its own exact waterline mesh.',
  'where': '4 · Studies & DB -> Left Inspector -> Card 2 · Create New Parametric Study.',
  'related': ['s4_active_study', 's4_analytics_matrix'],
  'cards': [{'card': '2 · Create New Parametric Study',
             'rows': [['Study Name & Study Varies',
                       'Speed Series · Condition Table · Multiple Hulls',
                       'Defines study title and whether designs vary speed only, full loading conditions, or '
                       'separate STEP/STL hull files.'],
                      ['Each Design Runs',
                       'Own Mesh + Solve · Shared Sweep · Mesh Sequence',
                       'Selects per-design meshing vs. single-mesh speed sweep or quasi-static mesh sequencing.'],
                      ['Loading Conditions Table',
                       'Label · V · Draft [m] · Trim [°] · Δ [t]',
                       '4-column matrix for Ballast, Design, and Scantling conditions (leave Δ blank to use Draft '
                       'T, or set Δ [t] to solve equilibrium T).']]}],
  'outputs': ['Isolated numbered design workspaces (`studies/<study_name>/design_001..N`) cloned cleanly from your '
              'verified baseline setup.',
              'Shared-mesh multi-speed sweep schedule or per-condition equilibrium waterline meshing matrix '
              '(`Ballast`, `Design`, `Scantling`).',
              'Multi-hull trade-off matrix benchmarking candidate bow bulbs, transom shapes, or stern skegs under '
              'identical solver numerics.',
              "Automatic registration of the new study in Studio 4's Design Matrix and Studio 5's Reports Hub."]},
 {'id': 's4_analytics_matrix',
  'group': '4 · Studies & Run Database',
  'title': 'Studio 4 · Right Dock: Parametric Study Design Matrix',
  'keys': ['design matrix', 'study rows', 'load design', 'study resistance curve'],
  'what': 'Live status and results table for every design row in the active parametric study, paired with an '
          "automatic multi-design R_T curve and 1-click 'Load' back into Studios 1–3.",
  'why': 'Lets you compare R_T [N] and C_T across hull variants or loading conditions at a glance and load any '
         'winning design straight into the 3D viewport.',
  'read': "- Click 'Load' on any row in the Design Matrix to inspect its 3D hull, waterline, or solved 3D CFD "
          'contours in Studios 1–2.',
  'where': "4 · Studies & DB -> Right Analytics Dock -> Top 'Parametric Study Design Matrix' panel.",
  'related': ['s4_active_study', 's4_analytics_rundb'],
  'cards': [{'card': 'Right Dock · Parametric Study Design Matrix',
             'rows': [['Design Rows (#, Label, State, V, Draft, R_T, C_T)',
                       'Per-Condition Telemetry',
                       'Tracks ready/running/done/failed state and solved resistance metrics across all study '
                       'designs.'],
                      ['Load / Open Study Folder',
                       'Workspace Recall & File Access',
                       "Loads a specific design's configuration and results into the main workspace or opens the "
                       'study directory.']]}],
  'outputs': ['Live per-design telemetry table tracking state (`ready`, `running`, `done`, `failed`), `V`, `Draft '
              'T`, `R_T [N]`, and `C_T`.',
              'Comparative multi-design `R_T(V)` / condition bar & curve chart rendered automatically as rows '
              'complete.',
              "1-click `Load` restoring any study row's exact 3D hull, waterline, and solved 3D CFD fields into "
              'Studios 1–3.',
              'Direct filesystem access to individual design run folders and logs.']},
 {'id': 's4_analytics_rundb',
  'group': '4 · Studies & Run Database',
  'title': 'Studio 4 · Right Dock: Simulation Run Database & Multi-Run Overlay',
  'keys': ['run database', 'parametric ledger', 'rundb', 'compare runs', 'c_t vs fn', 'history', 'export csv'],
  'what': 'Persistent workspace-wide simulation run ledger automatically indexing every completed '
          'single solve, speed sweep, and GCI study with multi-run C_T(Fn) overlay plotting, filtering, '
          'configuration recall, and CSV export.',
  'why': "Even across separate projects and hulls, every completed run's Reynolds/Froude numbers, C_T, R_T, mesh "
         'count, and work directory remain searchable and plottable on a common non-dimensional C_T vs. Fn chart.',
  'read': "- Tick the 'Cmp' checkbox on 2 or more runs in the table to overlay their C_T vs. Froude number Fn "
          'curves directly above the table.',
  'where': "4 · Studies & DB -> Right Analytics Dock -> Bottom 'Simulation Run Database' panel.",
  'related': ['s4_analytics_matrix', 's2_analytics_results'],
  'cards': [{'card': 'Right Dock · Simulation Run Database',
             'rows': [['Cmp Checkboxes & C_T(Fn) Chart',
                       'Cross-Project Non-Dimensional Comparison',
                       'Overlays selected historical runs by Froude number Fn and total drag coefficient C_T.'],
                      ['Show Filter & Export CSV',
                       'all · single · sweep · refine',
                       'Filters the simulation run ledger by run type or exports the entire historical database to '
                       'CSV.'],
                      ['Load / Dir / Delete',
                       'Per-Run Recall & Cleanup',
                       "Restores a historical run's exact setup into Studio, opens its work_dir on disk, or "
                       'removes obsolete entries.']]}],
  'outputs': ['Persistent cross-project simulation run ledger indexing every completed '
              'single, sweep, and GCI run.',
              'Non-dimensional multi-run `C_T vs. Froude Number Fn` overlay chart comparing arbitrary historical '
              'hulls and loading conditions.',
              'Filtered CSV export of workspace-wide simulation history (`Re`, `Fn`, `LWL`, `Δ`, `Cells`, `y+`, '
              '`R_T`, `C_T`, `P_E`).',
              '1-click historical configuration & result recall from disk.']},
 {'id': 'req_overview',
  'group': 'System & Requirements',
  'title': 'Workstation, Software & License Readiness Overview',
  'keys': ['requirements', 'system', 'standalone', 'ansys', 'license', 'readiness', 'windows', 'ram', 'disk'],
  'what': 'Complete hardware, disk, Python 3.12, Ansys Fluent solver/licensing, and CAD geometry readiness '
          'specification for Adriti Maritime Studio.',
  'why': 'Verifying workstation readiness up front prevents mid-solve disk exhaustion, cloud-sync file locking, '
         'GPU VRAM overflows, and license timeouts.',
  'read': '- Standalone License-Free Mode: Studio 1 Hydrostatics/SAC/Holtrop, Studio 3 3D Propulsor Synthesis '
          '(Lifting-Line + 3D Morino BEM + Cavitation/URN + Tet10 FEM + Co-Kriging), and STEP AP242 / IGES 5.3 / '
          'ISO 484 CAD exports run 100% standalone on Windows 10/11 (≥ 8 GB RAM) with NO '
          'Ansys installation required.\n'
          '- Full Tow-Tank VOF & 3D MRF RANS Mode: Requires Ansys Fluent (2024 R2 – 2027 R1+), reachable Ansys CFD '
          'license, ≥ 16–32 GB RAM, and ≥ 20 GB local SSD space.',
  'where': "Help Sidebar -> 'Requirements' tab, or Bottom Status Bar -> 'Env Doctor'.",
  'related': ['req_hardware_vram', 'req_ansys_licensing', 'req_hull_cad_rules'],
  'outputs': ['Instant live pass/warn audit of OS, Python 3.12 runtime, System RAM, CPU cores, NVIDIA RTX GPU '
              'VRAM, Ansys Fluent discovery, license reachability, disk space, and OneDrive sync status.',
              'Clear separation of `100% License-Free Standalone` capabilities (Hydrostatics + 3D BEM/FEM '
              'Propulsor + STEP AP242 / IGES 5.3 CAD) vs. `Ansys Fluent VOF/MRF` requirements.',
              'Actionable remediation guidance (`Fix` notes) for any amber workstation warning before launching '
              'long CFD runs.',
              '1-click launch of `Env Doctor` for automated offline/online Python & CUDA dependency verification.'],
  'cards': [{'card': 'Workstation & Solver Readiness Checks',
             'rows': [['Operating System & Python Runtime',
                       '64-bit Windows 10/11 · CPython 3.12',
                       'Verifies the 64-bit OS and scientific Python environment powering geometry, hydrostatics, '
                       'BEM/FEM, and PyFluent.'],
                      ['System Memory (RAM) & CPU Cores',
                       'Total / Free GB & Logical Cores',
                       'Estimates maximum poly-hexcore mesh capacity (~1.3 GB RAM per 1M cells) and MPI parallel '
                       'core budget.'],
                      ['NVIDIA CUDA / RTX GPU Acceleration',
                       'Detected GPU & VRAM [GB]',
                       'Reports available VRAM and maximum Double-Precision poly-hexcore cell count (~3.5–4.5 GB '
                       'VRAM per 1M cells).'],
                      ['Ansys Fluent Solver Discovery',
                       '2024 R2 – 2027 R1+ Detection',
                       'Confirms installed Ansys Fluent path or indicates Standalone License-Free mode '
                       '(Hydrostatics + 3D Propulsor + CAD).'],
                      ['Ansys License Server & Free Disk Space',
                       'TCP Reachability & SSD GB',
                       'Checks license port connectivity and verifies ≥ 20 GB un-synced local disk space for '
                       '`.cas.h5/.dat.h5` checkpoints.']]}]},
 {'id': 'req_hardware_vram',
  'group': 'System & Requirements',
  'title': 'Memory, MPI Cores, NVIDIA RTX GPU VRAM & Local SSD Rules',
  'keys': ['vram', 'cuda', 'rtx', 'memory', 'ram', 'onedrive', 'dropbox', 'ssd', 'mpi', 'cores'],
  'what': 'Quantitative sizing rules linking poly-hexcore cell count to system RAM, NVIDIA RTX GPU VRAM, CPU MPI '
          'cores, and un-synced local storage.',
  'why': 'Poly-hexcore connectivity, coupled VOF matrices, and .h5 checkpoints require predictable memory '
         'footprints and un-locked local disk I/O.',
  'read': '- System RAM: Budget ~1.3 GB per 1 million poly-hexcore cells (~2 GB for a 1.5M-cell half-hull run; '
          '16–32 GB recommended for fine/full-ship grids).\n'
          '- NVIDIA RTX GPU Solver: Budget ~3.5–4.5 GB VRAM per 1 million cells in Double Precision (~2.5 GB in '
          'Single Precision). An 8 GB RTX GPU accelerates 0.4M–1.6M cell VOF/MRF meshes; use CPU MPI for larger '
          'grids.\n'
          '- Avoid Cloud-Synced Folders: Keep active run folders outside OneDrive/Dropbox/Google Drive (or pause '
          'sync) so .cas.h5/.dat.h5 files are never locked mid-write.',
  'where': "Studio 1 -> Card 4 -> 'Estimate Cells' & Help Sidebar -> 'Requirements' tab.",
  'related': ['req_overview', 's1_mesh_yplus_gci', 's2_solver_numerics_queue'],
  'outputs': ['Quantitative poly-hexcore capacity ceiling for your exact workstation RAM (`~1.3 GB / 1M cells`) '
              'and NVIDIA RTX GPU VRAM (`~3.5–4.5 GB / 1M DP cells`).',
              'Optimal physical MPI core-count recommendation avoiding hyperthread contention.',
              'Cloud-sync lock detection (`OneDrive` / `Dropbox`) protecting `.cas.h5` / `.dat.h5` checkpoints '
              'from mid-write file-lock crashes.',
              'Automatic CPU MPI vs. CUDA RTX GPU solver routing guidance.'],
  'cards': [{'card': 'Hardware Sizing Rules & Thresholds',
             'rows': [['System RAM Rule',
                       '~1.3 GB per 1M Poly-Hexcore Cells',
                       '16 GB RAM comfortably solves ~1.5M–4M cells; 32–64 GB RAM recommended for fine 3-grid GCI '
                       'or full-ship DFBI wave runs.'],
                      ['NVIDIA RTX GPU VRAM Rule',
                       '~3.5–4.5 GB VRAM / 1M DP Cells',
                       'Double-Precision VOF/MRF fits ~1.5M cells on an 8 GB RTX GPU, ~3.5M cells on 16 GB, and '
                       '~5.5M cells on 24 GB VRAM.'],
                      ['Physical MPI Cores',
                       'CPU Physical Cores (Not Hyperthreads)',
                       'Set MPI cores ≤ physical CPU cores (e.g., 8–16) to avoid memory-bandwidth contention '
                       'during coupled AMG solves.'],
                      ['Cloud-Synced Folder Check',
                       'Avoid OneDrive / Dropbox Work Dirs',
                       'Cloud sync daemons lock `.h5` files during parallel MPI writes; save active runs to a '
                       'local SSD folder such as `C:\\Projects`.']]}]},
 {'id': 'req_ansys_licensing',
  'group': 'System & Requirements',
  'title': 'Ansys Multi-Version Discovery (2024 R2 – 2027+) & Air-Gapped Bundle',
  'keys': ['ansys',
           '2024',
           '2025',
           '2026',
           '2027',
           'awp_root',
           'pyfluent',
           'license',
           'wheels',
           'airgapped',
           'offline',
           'uv'],
  'what': 'Automatic discovery of installed Ansys Fluent releases, TCP license-server reachability checks, and '
          'zero-internet offline wheelhouse provisioning.',
  'why': 'Naval shipyards and defense design bureaus frequently run air-gapped workstations or maintain multiple '
         'Ansys releases side-by-side.',
  'read': '- Solver Discovery: Scans AWP_ROOT242..AWP_ROOT271 and PYFLUENT_FLUENT_ROOT, adapting PyFluent '
          'TUI/settings calls automatically.\n'
          '- Air-Gapped Bundle: When ./wheels (170 wheels) and ./tools/python (Portable CPython 3.12.13) are '
          "present, first-run bootstrap and Env Doctor 'Verify / Repair' install 100% offline.",
  'where': "Bottom Status Bar -> 'Env Doctor' & Help Sidebar -> 'Requirements' tab.",
  'related': ['req_overview', 's2_solver_numerics_queue'],
  'outputs': ['Auto-detected Ansys Fluent installation list (`2024 R2` through `2027 R1+`) with exact `AWP_ROOT` '
              'paths.',
              'Live TCP socket reachability check against `ANSYSLMD_LICENSE_FILE` / `ANSYSLI_SERVERS` license '
              'ports.',
              '100% offline air-gapped provisioning verification (`./wheels` + `./tools/python`) for secure '
              'defense & shipyard networks.',
              'Version-adapted PyFluent meshing & solver journal generation.'],
  'cards': [{'card': 'Ansys Discovery, Licensing & Offline Provisioning',
             'rows': [['AWP_ROOT242 .. AWP_ROOT271',
                       'Multi-Version Ansys Discovery',
                       'Automatically locates Ansys 2024 R2, 2025 R1/R2, 2026 R1/R2, and 2027 R1+ installations.'],
                      ['ANSYSLMD_LICENSE_FILE',
                       'port@hostname License Target',
                       'Tested via fast non-blocking TCP connection so unreachable VPN/license servers are flagged '
                       'before meshing starts.'],
                      ['./wheels + ./tools/python',
                       'Air-Gapped Offline Wheelhouse',
                       'Allows 100% offline environment setup and repair on classified or shipyard-isolated '
                       'Windows workstations.']]}]},
 {'id': 'req_hull_cad_rules',
  'group': 'System & Requirements',
  'title': 'Hull CAD & Mesh Input Rules (Watertight STEP AP242 vs. STL)',
  'keys': ['step', 'iges', 'stl', 'watertight', 'manifold', 'deck', 'transom', 'half hull', 'units', 'millimetres'],
  'what': 'Geometric checklist ensuring an imported ship hull subtracts cleanly from the virtual tow-tank fluid '
          'box and meshes without leaks.',
  'why': 'Unclosed decks, missing transom caps, non-manifold edges, or 1000× mm/m scale errors cause boolean '
         'subtraction failures or invalid physics.',
  'read': '- Prefer Watertight STEP (.step/.stp) Solids: Preserves analytic B-Rep faces so ship, transom, deck, '
          'bulb, and symmetry faces are auto-classified and pickable in 3D.\n'
          '- Closed Deck & Centerline: Cap the top deck well above z_wl + wave crest height; if supplying a '
          'half-hull, cap the y = 0 symmetry plane cleanly.\n'
          "- Verify in Studio 1: Click 'Check Hull Solid' ('Watertight: Yes') and confirm LWL [m] matches your "
          'vessel before meshing.',
  'where': '1 · Hull & Domain -> Card 1 · Hull CAD & Orientation.',
  'related': ['s1_hull_cad', 's1_analytics_features'],
  'outputs': ['Clean boolean subtraction of the hull solid from the virtual tow-tank box without open-sheet leaks '
              'or sliver crashes.',
              'Preserved analytic `STEP AP242` B-Rep face topology enabling automatic `ship / transom / deck / '
              'bulb / skeg` classification.',
              'Verified metre coordinate scaling (`LWL [m]`) preventing `1000×` millimetre/metre Reynolds & Froude '
              'errors.',
              'Properly capped top deck and centerline `y = 0` symmetry plane ready for Half-Body or Full-Domain '
              'VOF meshing.'],
  'cards': [{'card': 'Hull CAD & Topology Checklist',
             'rows': [['Watertight Solid Closure',
                       'Zero Open / Non-Manifold Edges',
                       'Hull, deck cap, and transom must form a closed manifold volume so Fluent boolean fluid '
                       'subtraction succeeds cleanly.'],
                      ['STEP AP242 (.step/.stp)',
                       'Preferred Analytic B-Rep Format',
                       'Preserves exact NURBS surfaces and named face patches for 3D `Pick Faces` and `Auto-Assign '
                       'Faces`.'],
                      ['Bow Inflow Orientation',
                       'Bow into Flow · +Z Up',
                       'Use `Flip Bow` and `CAD Coordinate Axes` in Studio 1 Card 1 if your CAD uses Y-up or '
                       'reverse longitudinal coordinates.'],
                      ['Unit Scale Factor [m/u]',
                       '1.0 (m) · 0.001 (mm) · 0.3048 (ft)',
                       'Ensures `LWL [m]` reflects true physical dimensions before computing `Fn`, `Re`, and '
                       '`y₁`.']]}]},
 {'id': 'th_hydro_holtrop',
  'group': 'Naval Architecture & CFD Theory',
  'title': 'Hydrostatics, Form Coefficients (CB, CP, CM) & ITTC-1978/2021 Extrapolation',
  'keys': ['cb', 'cp', 'cm', 'cwp', 'lcb', 'froude', 'reynolds', 'holtrop', 'form factor', '1+k', 'ittc-1978', 'ittc-2021', 'ittc-1978/2021'],
  'what': 'First-principles naval-architectural definitions of hull form coefficients, Froude/Reynolds similarity, '
          'Holtrop–Mennen (1982/1984) statistical resistance prediction, and ITTC-1978/2021 (`ITTC 7.5-02-03-01.4`) '
          '3D form-factor model-to-ship performance extrapolation.',
  'why': 'Model tow tanks cannot match Froude number `Fn` and Reynolds number `Re` simultaneously; decomposing total '
         'drag into `Re`-dependent 3D viscous drag `(1+k) C_F(Re)` and `Fn`-dependent wave-making drag `C_W(Fn)` per '
         '`ITTC-1978/2021` is the international standard for full-scale sea-trial power prediction.',
  'read': '- Block Coefficient `CB = ∇ / (LWL · BWL · T)` [-]: `~0.40–0.55` fast patrol/combatants/ferries; '
          '`~0.60–0.70` container/cargo ships; `~0.78–0.85` bulkers/tankers.\n'
          '- Prismatic Coefficient `CP = ∇ / (A_M · LWL)` [-]: Governs longitudinal displacement distribution and '
          'bow/stern wave-making shoulder resistance.\n'
          '- ITTC-1978/2021 Full-Scale Extrapolation (`ITTC 7.5-02-03-01.4`): `C_TS = (1+k) C_FS + ΔC_F + C_A + C_W + '
          'C_AA`, assuming `C_W,ship(Fn) = C_W,model(Fn) = C_TM - (1+k) C_FM` and `R_TS = 0.5 ρ_S V_S² S_S C_TS` [N].',
  'where': 'Studio 1 -> Hydrostatics Tab & Studio 2 -> Results & Theory Tab.',
  'related': ['s1_analytics_hydro', 's1_scale_regime', 'th_vof_ittc_gci'],
  'outputs': ['Dimensionless hull form coefficients (`CB`, `CP`, `CM`, `CWP`, `LCB [%LWL]`, `L/B`, `B/T`, `L/∇^(1/3)`) '
              'benchmarking hull slenderness and fullness.',
              'Holtrop–Mennen (1984) component drag breakdown (`R_F(1+k₁)`, appendage `R_APP`, wave `R_W`, '
              'bulbous-bow `R_B`, immersed transom `R_TR`, correlation `R_A` [N]).',
              'ITTC-1978/2021 (`ITTC 7.5-02-03-01.4`) model-to-ship viscous/wave scaling (`C_TS`, `R_TS [kN]`, '
              '`P_E = R_TS · V_S [kW]`) with Townsin (2021) / Bowden–Davison hull roughness `ΔC_F`.',
              'Froude (`Fn [-]`) and Reynolds (`Re [-]`) similarity diagnostics across model (`1:λ`) and full-scale (`1:1`) regimes.'],
  'cards': [{'card': 'Governing Hydrostatic & ITTC-1978/2021 Equations, Symbols & Units',
             'rows': [['CB · CP · CM · CWP [-]',
                       'Dimensionless Hull Form Coefficients',
                       '`CB = ∇/(LWL·BWL·T)`, `CP = ∇/(A_M·LWL)`, `CM = A_M/(BWL·T)`, `CWP = A_WP/(LWL·BWL)` with '
                       'moulded volume `∇ [m³]`, midship area `A_M [m²]`, and waterplane area `A_WP [m²]`.'],
                      ['GM_T = KM_T - KG = KB + I_T/∇ - KG [m]',
                       'Transverse Metacentric Height (IMO IS Code 2008)',
                       'Initial intact roll stiffness `[m]` from center of buoyancy `KB [m]`, transverse waterplane '
                       'inertia `I_T [m⁴]`, and vertical CG `KG [m]` (`IMO IS Code` requires `GM_0 ≥ 0.15 m`).'],
                      ['Fn = V / √(g·LWL) [-] & Re = V·LWL / ν [-]',
                       'Froude & Reynolds Similarity Numbers',
                       '`V [m/s]`, gravity `g = 9.81 m/s²`, waterline length `LWL [m]`, kinematic viscosity '
                       '`ν = µ/ρ [m²/s]`; matching `Fn` preserves Kelvin wave elevation `ζ/LWL`.'],
                      ['C_TS = (1+k)C_FS + ΔC_F + C_A + C_W + C_AA [-]',
                       'ITTC-1978/2021 Total Ship Resistance Coeff.',
                       '`C_F0 = 0.075 / (log10(Re) - 2)²` (`ITTC-1957`), 3D form factor `(1+k)`, Townsin (2021) '
                       'hull roughness `ΔC_F(k_s, Re_S)` (`k_s = 150 µm`), correlation `C_A`, and air drag `C_AA`.']]}]},
 {'id': 'th_vof_ittc_gci',
  'group': 'Naval Architecture & CFD Theory',
  'title': 'Free-Surface VOF, ITTC-1957 Friction, Wall y+ & 3-Grid Roache GCI',
  'keys': ['vof',
           'volume of fluid',
           'ittc-1957',
           'y+',
           'wall function',
           'prism',
           'kelvin',
           '19.47',
           'gci',
           'roache',
           'uncertainty'],
  'what': 'Numerical physics of sharp Volume-of-Fluid (VOF) air–water interface capturing, turbulent '
          "boundary-layer y+ prism sizing, Lord Kelvin's 19.47° ship wave wedge, and Roache's 3-grid Grid "
          'Convergence Index (GCI).',
  'why': 'Capturing both thin viscous shear layers (millimetres thick) and Gravity-driven Kelvin waves (metres '
         'long) in one coupled RANS solve demands targeted prism inflation, free-surface turbulence damping, and '
         'systematic grid-convergence verification.',
  'read': '- ITTC-1957 Friction Line: C_F0 = 0.075 / (log10(Re) - 2)².\n'
          '- Wall y+ Regimes: Either target log-law wall functions (30 ≤ y+ ≤ 150, economical cell count) or '
          'resolve the viscous sublayer (y+ ≤ 1, 25–35 prism layers); avoid placing first cell centers in the '
          'buffer zone 5 < y+ < 25.\n'
          '- Roache GCI: GCI_fine < 2–3% with monotonic convergence confirms grid-independent resistance '
          'predictions.',
  'where': 'Studio 1 -> Card 4 & Effective Mesh Tab; Studio 2 -> Interactive CFD Tab.',
  'related': ['s1_mesh_yplus_gci', 's2_solver_advanced_numerics', 's2_analytics_interactive'],
  'outputs': ['ITTC-1957 turbulent skin-friction baseline `C_F0(Re)` and wall shear velocity `u_τ` for exact `y₁` '
              'prism sizing.',
              'Crisp air–water VOF volume-fraction field `α_w` capturing the `19.47°` Kelvin transverse & '
              'diverging wave pattern.',
              '3-Grid Roache Grid Convergence Index (`GCI_fine [%]`, apparent order `p`, Richardson extrapolated '
              'resistance `R_ext`).',
              'Verified `Wall y+` log-law (`30 ≤ y+ ≤ 150`) or viscous-sublayer (`y+ ≤ 1`) boundary-layer '
              'fidelity.'],
  'cards': [{'card': 'Key VOF, Boundary-Layer & GCI Terms',
             'rows': [['α_w (Volume Fraction)',
                       'Water Phase Fraction [0..1]',
                       '`α_w = 1` in water, `0` in air; the `α_w = 0.5` iso-surface defines the 3D free-surface '
                       'wave elevation `ζ(x, y)`.'],
                      ['y+ = u_τ · y₁ / ν',
                       'Dimensionless Wall Distance [-]',
                       'Target `30 ≤ y+ ≤ 150` for wall-function meshes or `y+ ≤ 1` for low-Re sublayer meshes; '
                       'avoid buffer zone `5 < y+ < 25`.'],
                      ['λ_Kelvin = 2π V² / g',
                       'Transverse Kelvin Wavelength [m]',
                       'Sets free-surface BOI spacing (`≥ 40–60` cells per `λ_K`) and outlet numerical beach '
                       'length (`≈ 2 λ_K`).'],
                      ['GCI_fine [%]',
                       'Roache Grid Convergence Index',
                       '`GCI_fine = 1.25 · |ε_{21}| / (r^p - 1)`; quantifies 95%-confidence numerical '
                       'discretization uncertainty on the fine grid.']]}]},
 {'id': 'th_propulsor_bem_cav',
  'group': 'Naval Architecture & CFD Theory',
  'title': 'Wake-Adapted Lifting-Line, 3D Morino BEM, Cavitation (ERI), ISO 484 / ISO 20283-5 & DNV SILENT-E URN',
  'keys': ['lifting line',
           'goldstein',
           'lerbs',
           'morino',
           'bem',
           'oosterveld',
           'kort',
           'sheet cavitation',
           'eri',
           'tvi',
           'urn',
           'silent-e',
           'dnv silent-e',
           'iso 484',
           'iso 20283-5'],
  'what': 'Hydrodynamic, manufacturing, vibration & hydro-acoustic theory uniting Goldstein/Lerbs wake-adapted '
          'lifting-line circulation, Oosterveld ring-vortex ducted propellers, unsteady 360° 3D Morino surface-panel '
          'BEM, sheet-cavitation erosion risk (`ERI`), `ISO 484-1/2` CNC tolerances, `ISO 20283-5` hull pressure '
          'pulses, and `DNV SILENT-E` (`DNV-RU-SHIP Pt.6 Ch.7`) 1/3-octave Underwater Radiated Noise (`URN`).',
  'why': 'A ship propeller operates inside a spatially non-uniform hull wake `w(r, θ) = 1 - u_a(r, θ)/V_S`; as each '
         "blade sweeps past the slow 12 o'clock top-dead-center wake peak, local angle of attack `α` surges, driving "
         'unsteady sheet cavitation, `1×BPF` hull pressure pulses (`ISO 20283-5`), and broadband cavitation noise (`DNV SILENT-E`).',
  'read': '- Quasi-Propulsive Efficiency (`ITTC-1978/2021`): `η_D = P_E / P_D = η_0 · η_H · η_R`, where hull '
          'efficiency `η_H = (1 - t)/(1 - w_eff)` and delivered power `P_D = 2π n Q` [W].\n'
          '- Ducted Thrust Partition (`Oosterveld 1970`): Total thrust `K_T,tot = K_T,rot + K_T,noz`; accelerating '
          'MARIN Kort `19A/37` shrouds carry `35–48%` of total static bollard pull (`J = 0`).\n'
          '- Standards Gates: `ISO 20283-5` (`Δp_1BPF ≤ 2.5 kPa`), `DNV SILENT-E` (`SL_1/3-oct(f)` margin `≥ 0 dB`), '
          'and `ISO 484-1/2` Class `S` (`±0.5%` local pitch, `+2%/-1%` thickness).',
  'where': 'Studio 3 -> Cards 1–3 & Interactive Plots Tab.',
  'related': ['s3_operating_point', 's3_analytics_plots', 's3_propulsor_qualification_benchmark', 'th_fem_fsi_openusd'],
  'outputs': ['Circumferentially wake-adapted radial circulation `G(r) = Γ(r)/(π D V_A)`, hydrodynamic pitch `P(r)/D`, '
              'and camber `f(r)/c` distributions.',
              'Unsteady `360°` 3D Morino perturbation-potential `φ` blade pressure `Cp(r, c, θ)`, sheet-cavity '
              'thickness `δ_cav(r, θ) [mm]`, and Erosion Risk Index `ERI [-]`.',
              'Oosterveld–MARIN ducted propeller rotor + shroud thrust partition (`K_T,rot`, `K_T,noz`) across '
              '`19A`, `37`, and `Pumpjet 33` nozzles.',
              '`DNV SILENT-E` / `IMO MEPC.1/Circ.833` 1/3-octave URN source spectrum `SL(f) [dB re 1 µPa @ 1 m]`, '
              '`ISO 20283-5` `1×BPF` / `2×BPF` hull pulses `[kPa]`, and `ISO 484-1/2` CMM tolerance tables.'],
  'cards': [{'card': 'Key Propulsor Hydrodynamic, Acoustic & Standards Equations',
             'rows': [['J · K_T · 10K_Q · η_0 [-]',
                       'Open-Water Dimensionless Similarity',
                       '`J = V_A/(nD)`, `K_T = T/(ρ n² D⁴)`, `K_Q = Q/(ρ n² D⁵)`, `η_0 = (J / 2π) · (K_T / K_Q)` '
                       'with `n [rev/s]`, `D [m]`, `V_A = V_S(1 - w_eff) [m/s]`, `ρ [kg/m³]`.'],
                      ['η_D = η_0 · η_H · η_R [-]',
                       'Quasi-Propulsive Coefficient (ITTC-1978/2021)',
                       'Product of open-water `η_0`, hull efficiency `η_H = (1 - t)/(1 - w_eff)`, and rotative '
                       'efficiency `η_R = K_Q,ow / K_Q,behind`; `P_D = P_E / η_D [kW]`.'],
                      ['σ_n = (p_0 + ρ g h - p_v) / (0.5 ρ n² D²) [-]',
                       'Rotational Cavitation Number & ERI [-]',
                       'Local static head at immersion `h [m]` vs. vapor pressure `p_v [Pa]`; sheet cavitation forms '
                       'where `-Cp > σ_local`, with `ERI < 0.20` certifying minimal trailing-edge cloud collapse risk.'],
                      ['Δp_1BPF [kPa] (ISO 20283-5) & SL(f) [dB] (DNV SILENT-E)',
                       'Blade-Rate Hull Pulse & 1/3-Octave URN',
                       'Blade-pass frequency `f_BPF = Z · n [Hz]` hull pressure pulse (`ISO 20283-5` limit `≤ 2.5 kPa`) '
                       'and `DNV SILENT-E` (`DNV-RU-SHIP Pt.6 Ch.7`) source level `[dB re 1 µPa @ 1 m]`.'],
                      ['ISO 484-1 (D > 2.5 m) / ISO 484-2 (D ≤ 2.5 m)',
                       'Foundry & 5-Axis CNC Inspection Classes',
                       'Defines permissible mean/local pitch (`±0.5%` Class `S`, `±0.75%` Class `I`), chord, rake, '
                       'and section thickness (`+2%/-1%` Class `S`) CMM tolerances.']]}]},
 {'id': 'th_fem_fsi_openusd',
  'group': 'Naval Architecture & CFD Theory',
  'title': 'Quadratic Tet10 FEM, Goodman Fatigue, Cold-CNC FSI & NURBS B-Rep CAD',
  'keys': ['tet10',
           'fem',
           'von mises',
           'goodman',
           'fatigue',
           'added mass',
           'campbell',
           'cold cnc',
           'fsi',
           'nurbs',
           'b-rep',
           'iso 484'],
  'what': 'Structural-hydro-elastic certification and manufacturing CAD methodology combining 10-node quadratic '
          'tetrahedral (Tet10) finite-element analysis, corrosive-seawater Goodman fatigue, inverse Cold-CNC '
          'fluid-structure deflection, and watertight manifold NURBS B-Rep solids.',
  'why': 'Linear Tet4 elements suffer shear locking in thin curved blades; quadratic Tet10 elements with 3D '
         'variable-fillet stress concentration K_t,3D and entrained-water added mass accurately predict root von '
         'Mises stress, wet natural frequencies, and cold workshop machining offsets.',
  'read': '- Goodman Safety Factor: Combines steady mean centrifugal + thrust bending stress σ_m with '
          'wake-harmonic alternating stress K_t,3D · σ_a against alloy endurance limit in seawater (require SF ≥ '
          '1.50).\n'
          '- Manifold NURBS B-Rep Kernel: Exports 100% watertight STEP AP242 and IGES 5.3 solid topology alongside '
          'ISO 484-1 / ISO 484-2 5-axis CMM inspection surface-normal probe coordinates.',
  'where': 'Studio 3 -> Card 3 & KPIs & CAD Exports Tab.',
  'related': ['s3_class_ice_optimizer', 's3_analytics_cad_openusd'],
  'outputs': ['3D 10-node quadratic tetrahedral (`Tet10`) root & blade von Mises stress field `σ_vM [MPa]` and tip '
              'deflection `δ_tip [mm]`.',
              'Seawater-corrosive Modified Goodman fatigue safety factor (`SF ≥ 1.50`) combining steady '
              'centrifugal/thrust mean stress `σ_m` with wake-harmonic alternating stress `K_t,3D · σ_a`.',
              'Cold-CNC inverse hydro-elastic workshop coordinates compensating elastic running deflection so the '
              'blade achieves design pitch under load.',
              '100% watertight manifold `STEP AP242` and `IGES 5.3` NURBS B-Rep solids for 5-axis CNC & CFD meshing.'],
  'cards': [{'card': 'Key Structural FEM, FSI & NURBS CAD Terms',
             'rows': [['Tet10 σ_vM [MPa]',
                       'Quadratic 10-Node von Mises Stress',
                       'Peak 3D root/blade equivalent stress under combined hydrodynamic pressure + centrifugal '
                       'body load.'],
                      ['Goodman SF',
                       'Seawater Fatigue Safety Factor',
                       '`1 / (σ_m/σ_UTS + K_t,3D·σ_a/σ_endurance)`; classification sign-off requires `SF ≥ 1.50`.'],
                      ['f_1,wet [Hz]',
                       '1st Wet Cantilever Blade Frequency',
                       'Fundamental blade bending mode lowered by entrained-water added mass; must clear `1×RPM` '
                       'and `Z×RPM` by `≥ 15%`.'],
                      ['Cold-CNC Cam & Manifold B-Rep',
                       'Inverse FSI & Watertight STEP/IGES CAD',
                       'Subtracts elastic running deflection `u_FSI` for CNC machining and writes watertight NURBS '
                       'B-Rep solids to `STEP AP242` and `IGES 5.3`.']]}]},
 {'id': 's5_reports_hub',
  'group': '5 · Engineering Reports Hub',
  'title': 'Unified & Individual Engineering Reports Hub (Ctrl+5)',
  'keys': ['reports',
           'unified',
           'pdf',
           'html',
           'pptx',
           'dossier',
           'propulsor report',
           'study report',
           'validation'],
  'what': 'Centralized 5-tab executive reporting hub combining a single Unified Ship–Propulsor Engineering Dossier '
          '(HTML + PDF) alongside individual tabs for Tow-Tank VOF CFD, 3D Propulsor & Open-Water MRF, Parametric '
          'Studies & Run Database, and CFD vs. EFD Validation.',
  'why': 'Client reviews and classification sign-offs require both a single executive end-to-end ship–propulsor '
         "report and immediate side-by-side access to each domain's dedicated PDF, interactive HTML, PowerPoint "
         '(.pptx), ISO 484 CMM CSV, and STEP/IGES CAD deliverables.',
  'read': '- ★ Unified Master Dossier: Combines Hull hydrostatics, Tow-Tank VOF drag & behind-hull '
          'self-propulsion, 3D Propulsor BEM/Cav/URN/FEM/OW-MRF, and Study matrices into one HTML & PDF report.\n'
          '- Individual Domain Tabs: Switch cleanly across Tow-Tank CFD, 3D Propulsor & MRF, Studies & DB, and CFD '
          'vs. EFD Validation with inline HTML/PDF preview and 1-click external launch.',
  'where': "TopBar -> 5 · Reports (Ctrl+5), or '5 · Reports Hub →' from Studios 2, 3, and 4.",
  'related': ['s2_analytics_results', 's3_analytics_cad_openusd', 's4_active_study'],
  'outputs': ['Unified End-to-End Ship–Propulsor Executive Master Dossier (`.html` + `.pdf`) combining Hull, '
              'Tow-Tank VOF, 3D Propulsor, OW MRF, and Studies.',
              'Inline interactive HTML & native PDF preview right inside Tab 5 with 1-click rebuild and external '
              'browser/viewer launch.',
              'Consolidated `exported_reports/` portal directory with a master `00_Reports_Portal_Index.html` '
              'linking every discipline report and CAD/CSV asset.',
              'Single-file Save-As or multi-report `.zip` / folder export ready for classification society or '
              'client sign-off.'],
  'cards': [{'card': '5 · Reports Hub Master Controls',
             'rows': [['★ Unified Master Dossier',
                       'End-to-End Ship–Propulsor Report',
                       'Synthesizes Hull Hydrostatics + IMO Qualification + Tow-Tank VOF + 3D Propulsor '
                       'BEM/FEM/OW-MRF + Studies into one executive HTML & PDF.'],
                      ['Interactive HTML / PDF Toggle',
                       'Inline Live Report Previewer',
                       'Switches the center document viewer between rich interactive HTML (embedded SVG charts & '
                       'tables) and print-paginated PDF.'],
                      ['Rebuild Report',
                       'On-Demand Document Regenerator',
                       'Re-renders the active report immediately whenever new hydrostatics, CFD, blade synthesis, '
                       'or study runs finish.'],
                      ['Export HTML / Export PDF / Open Externally',
                       'Single-Report Actions',
                       'Saves a cleanly named standalone copy via native file dialog or opens the file in your '
                       'default browser / Acrobat reader.']]}]},
 {'id': 'ws_ui_tiers_wizard',
  'group': 'Workspace & TopBar',
  'title': 'UI Complexity Tiers (Quick / Advanced)',
  'keys': ['quick',
           'advanced',
           'guided',
           'standard',
           'expert',
           'ui tier',
           'complexity'],
  'what': 'Controls how much numerical depth is exposed in the Stage Inspector (`Quick` vs. `Advanced` disclosure '
          'mode) across Stages 1 → 6.',
  'why': 'Users and project leads can work through hull qualification, wake-adapted propeller synthesis, dynamics, and '
         'reports in a focused `Quick` task view, while specialists can switch to `Advanced` at any moment to expose all '
         'Fluent URFs, mesh refinement controls, CAD axes, and convergence tolerances without losing state.',
  'outputs': ['Clean, task-appropriate inspector layouts (`Quick` focused workflow or `Advanced` full CFD/BEM/FEM '
              'controls).',
              'Direct stage navigation via the left Stage Rail (`1 · Hull & geometry` through `6 · Reports & studies`).',
              'Open a saved example from Demos or import your own CAD from the Project toolbar.',
              'Unified Master Dossier preview & multi-format HTML/PDF bundle export in Reports & studies.'],
  'read': '- `Quick`: Focused task view for vessel qualification, propulsor sizing, and design reviews.\n'
          '- `Advanced`: Expands every numerical control (`CAD Axes`, `CG/KG`, `Fluent Boundaries`, `Mesh Base Sizes`, '
          '`Turbulence/VOF URFs`, `Shaft Inclination & RANS–BEM`).',
  'where': 'Stage Inspector header (`Quick | Advanced` toggle) & left Stage Rail (`1 · Hull` → `6 · Reports`).',
  'related': ['ws_overview',
              's1_scale_regime',
              's2_hull_qualification_imo',
              's3_client_propeller_import',
              's5_reports_hub'],
  'cards': [{'card': 'UI Complexity Tiers Controls',
             'rows': [['Quick / Advanced',
                       'Inspector Depth Switcher',
                       'Persists your preferred parameter depth across stages without altering any underlying physics '
                       'or solver settings.'],
                      ['Stage Rail (1 → 6)',
                       'Hull, Resistance, Propulsor, Self-Prop, Dynamics & Reports',
                       'Provides direct navigation across every stage of the hydrodynamic and propulsor workflow.'],
                      ['1 · Hull & Geometry',
                       'Load Hull + Choose 1:λ vs. 1:1',
                       'Loads bundled showcases or custom STEP/STL CAD and sets Model-Scale tow-tank vs. '
                       'Full-Scale 1:1 ship regime.'],
                      ['2 · Resistance & Speed',
                       'Holtrop/ITTC-78 & VOF CFD',
                       'Evaluates empirical resistance, speed/waves, and licensed 3D VOF CFD resistance.'],
                      ['3 · Propulsor Design / Import',
                       'Synthesize Adriti or Import Client Blade',
                       'Runs wake-adapted 3D blade synthesis or imports an existing client propeller `.STEP` / '
                       '`.CSV` for side-by-side comparison.'],
                      ['6 · Reports & Studies',
                       '3D Comparator & Unified Dossier',
                       'Opens the 3D Before-vs-After Comparator (when a client blade is imported) and exports '
                       'standalone HTML & PDF reports.']]}]},
 {'id': 's1_scale_regime',
  'group': '1 · Hull & Domain Studio',
  'title': 'Simulation Scale Regime: Model-Scale Tow Tank (1:λ) vs. Full-Scale Ship (1:1)',
  'keys': ['scale regime',
           'model scale',
           'full scale',
           '1:1',
           '1:25',
           'lambda',
           'ittc-1978',
           'froude scaling',
           'cad drawn at',
           'sea trial'],
  'what': 'Bidirectionally switches the entire Studio between `Model-Scale Tow-Tank (1:λ)` simulation (with '
          'automatic ITTC-1978 full-scale sea-trial extrapolation) and direct `Full-Scale Ship (1:1)` viscous RANS '
          '& 3D propulsor simulation.',
  'why': 'Model-scale runs (`L ≈ 2–6 m`, fresh water, `y+ ≈ 45`) match physical towing-tank experiments '
         'directly at `Re ~ 10⁶–10⁷`, whereas direct `1:1` full-scale runs (`L ≈ 30–300 m`, seawater, `y+ ≈ 150`) '
         'eliminate Reynolds scale-effect uncertainty on stern wake `w(r, θ)`, vortex separation, and full-scale '
         'propeller inflow.',
  'outputs': ['Automatic Froude-consistent conversion of geometry (`×λ`), speed (`×√λ`), wave height (`×λ`), wave '
              'period (`×√λ`), displacement (`×λ³`), thrust (`×λ³`), and power (`×λ^3.5`).',
              'Automatic fluid & boundary-layer adaptation (`Fresh Water 15°C, y+ ≈ 45` for model tank vs. `ITTC '
              'Seawater 15°C, y+ ≈ 150` for `1:1` ship).',
              'Side-by-side `Tow-Tank Model Domain` and `Full-Scale Ship Sea Trial` readout tiles (`L [m]`, `Δ '
              '[t]`, `V [m/s & kn]`).',
              'ITTC-1978 3D form-factor + Bowden–Davison roughness extrapolation whenever solving in `Model-Scale '
              '(1:λ)` mode.'],
  'read': '- Use `Model-Scale (1:λ)` when validating against physical towing-tank carriage data or running '
          'model-basin wave tests.\n'
          '- Use `Full-Scale Ship (1:1)` when delivering ship-scale sea-trial power, full-scale wake-adapted '
          'propeller manufacturing CAD, and IMO EEDI/CII qualification.\n'
          '- Check `CAD: Model (...)` vs. `CAD: Ship (...)` badge; override `Uploaded CAD Drawn At` only if an '
          'unusual miniature drone/AUV or huge model confuses auto-detection.',
  'where': '1 · Hull & Domain -> Top of Left Inspector (`Simulation Scale Regime` card) & TopBar `1:λ Model | 1:1 '
           'Ship` pill.',
  'related': ['s1_hull_cad', 's1_waterline_stability', 'th_hydro_holtrop', 's2_open_channel_waves'],
  'cards': [{'card': 'Simulation Scale Regime Card & TopBar Pill',
             'rows': [['Model-Scale (1:λ)',
                       'Tow-Tank Domain + ITTC-1978 Scaling',
                       'Solves CFD & hydrostatics at model dimensions (`L_ship / λ`) in fresh water and '
                       'extrapolates full-scale ship resistance/power via ITTC-1978.'],
                      ['Full-Scale Ship (1:1)',
                       'Direct Ship-Scale Viscous Regime',
                       'Scales geometry, draught, speed, waves, and propeller directly to `1:1` ship metres in '
                       'standard seawater (`ρ = 1026 kg/m³`).'],
                      ['Scale Ratio λ (Ship/Model)',
                       'Linear Geometric Ratio `L_ship / L_model`',
                       'Defines the tow-tank scale factor (typical naval model ratios: `1:15` to `1:45`).'],
                      ['Uploaded CAD Drawn At',
                       'Auto / Model-Scale CAD / Ship CAD',
                       'Declares whether the raw CAD coordinates on disk represent the model (`~3 m`) or the '
                       'full-size ship (`~88 m`).'],
                      ['Full-Scale Ship Sea Trial Tile',
                       'Equivalent Ship `L · Δ · V_kn`',
                       'Always displays the corresponding full-scale vessel length `[m]`, displacement `[t]`, and '
                       'trial speed `[kn]` regardless of active mode.']]}]},
 {'id': 's2_open_channel_waves',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Open-Channel Incident Waves, WMO / Beaufort Presets (SS 2–7) & STAWAVE-2 Added Resistance',
  'keys': ['waves',
           'inlet',
           'open channel',
           'wmo',
           'beaufort',
           'sea state',
           'ss 2',
           'ss 4',
           'ss 5',
           'ss 6',
           'ittc',
           'stokes',
           'jonswap',
           'pierson-moskowitz',
           'stawave',
           'rao',
           'miche',
           'ursell',
           'added resistance'],
  'what': 'Configures open-channel VOF incident gravity waves at the velocity inlet — featuring 1-click WMO Sea '
          'State (`SS 2–7` / Beaufort `BF 3–8`) and ITTC regular Stokes-5 (`λ = 1.0 L`, `λ = 0.5 L`) presets, '
          'automatic Froude model/ship wave scaling, Miche/Ursell wave-breaking checks, 3D inlet wave '
          'visualization, and live wave spectrum `S_ζ(ω)` + hull added-resistance `RAO` analytics.',
  'why': 'Ships rarely steam in mirror-calm water: head and bow-quartering waves induce pitch/heave radiation '
         'damping and short-wave bow diffraction (`Added Resistance in Waves R_AW`), typically adding `8%–35%` to '
         'calm-water drag and governing realistic engine sea margin and IMO weather factor `f_w`.',
  'outputs': ['Exact Ansys Fluent open-channel VOF wave inlet parameters (`5th-Order Stokes` regular wave or '
              '`N`-component `JONSWAP` / `Pierson–Moskowitz` irregular sea).',
              'Froude-scaled wave height `H` (or `H_s`), wave period `T` (or `T_p`), wavelength `λ_wave [m]`, '
              'encounter ratio `λ_wave / LWL`, and wave steepness `H / λ_wave`.',
              'Hydrodynamic validity audit (`Miche Breaking Limit` check + `Ursell Number Ur` confirming '
              'deep/intermediate water regime before launching Fluent).',
              'ISO 15016 / ITTC `STAWAVE-2` mean added resistance `R_AW [N / kN]` (radiation + short-wave '
              'diffraction), encounter frequency `ω_e`, and live `S_ζ(ω)` + `R_AW / ζ_a²` RAO curves.'],
  'read': '- Click any **WMO / Beaufort pill** (`SS 2` Smooth .. `SS 6` Very Rough) to populate standard North '
          'Atlantic `H_s` and `T_p` automatically — if you are in `1:25 Model-Scale`, Studio automatically '
          'Froude-scales `H_model = H_ship / λ` and `T_model = T_ship / √λ`!\n'
          '- Click `ITTC λ = 1.0L` (peak pitch/heave resonance) or `ITTC λ = 0.5L` (short-wave bow reflection) for '
          'regular `Stokes-5` tow-tank wave benchmarks.\n'
          "- Confirm the green `Miche Valid ✓` badge (`H/λ` safely below `0.142 tanh(kd)`) and keep Studio 1's "
          '`Outlet Numerical Wave-Damping Beach` enabled (`2.0 × λ`).',
  'where': '2 · Tow Tank CFD -> Card 1 -> `Open-Channel Incident Waves` section + Right Dock `Results & Theory` -> '
           '`Incident Wave Spectrum & Hull Added-Resistance RAO` chart.',
  'related': ['s2_speed_motion_waves', 's1_scale_regime', 's1_mesh_advanced_gci', 'vp_layers_transparency'],
  'cards': [{'card': 'Open-Channel Wave Inlet, WMO Presets & Spectrum/RAO Readouts',
             'rows': [['SS 2..SS 7 (BF 3..BF 8) Pills',
                       '1-Click WMO Irregular Sea Presets',
                       'Applies standard WMO significant wave height `H_s` and modal peak period `T_p` with '
                       '`JONSWAP (γ=3.3, N=32)`, Froude-scaled automatically to active model or ship domain.'],
                      ['ITTC λ=1.0L / λ=0.5L Pills',
                       '1-Click Regular Stokes-5 Benchmarks',
                       'Sets regular 5th-order Stokes waves at resonant hull-length (`λ = LWL`) or short '
                       'diffraction (`λ = 0.5 LWL`) conditions with `H = LWL / 50`.'],
                      ['Wave Theory',
                       'Stokes-5 · JONSWAP · Pierson–Moskowitz',
                       '`Stokes-5` models nonlinear regular wave crests/troughs; `JONSWAP` models fetch-limited '
                       'coastal/North-Sea spectra; `Pierson–Moskowitz` models fully developed open-ocean seas.'],
                      ['Wave Height H / H_s [m] & Period T / T_p [s]',
                       'Primary Wave Amplitude & Period',
                       'Crest-to-trough height `H` and period `T` for regular waves, or significant wave height '
                       '`H_s = 4√m_0` and peak period `T_p` for irregular spectra.'],
                      ['Wave Heading β [°]',
                       'Propagation Direction (`180° = Head Seas`)',
                       '`180°` = pure head seas into the bow (maximum added resistance); `135°–150°` = '
                       'bow-quartering oblique seas (requires Full Domain, not Half symmetry).'],
                      ['JONSWAP Peak γ & Components N',
                       'Spectral Peakedness & Superposition Count',
                       'Standard `γ = 3.3` (or `1.0` for PM) discretized into `N = 20–48` random-phase harmonic '
                       'wave components at the Fluent VOF inlet.'],
                      ['λ_wave · Steepness H/λ · Miche Valid ✓',
                       'Dispersion & Wave-Breaking Audit',
                       "Solves finite-depth dispersion `ω² = gk tanh(kd)` and checks steepness against Miche's "
                       'breaking limit so inlet waves never break prematurely.'],
                      ['Est. Added Drag R_AW & RAO Chart',
                       'ISO 15016 STAWAVE-2 Added Resistance',
                       'Computes mean wave-induced resistance `R_AW` (`+Δ%` over calm-water drag) and plots wave '
                       'energy `S_ζ(ω) [m²·s]` alongside `R_AW(ω)/ζ_a²`.']]}]},
 {'id': 's2_hull_qualification_imo',
  'group': '2 · Tow Tank CFD Studio',
  'title': 'Hull Standards, Peer Fleet Benchmark & IMO EEDI / EEXI / CII Qualification',
  'keys': ['hull qualification',
           'grade',
           'imo',
           'eedi',
           'eexi',
           'cii',
           'admiralty',
           'peer fleet',
           'sfoc',
           'sea margin',
           'co2',
           'gm_ship',
           'quality gate'],
  'what': "Evaluates the active hull's full-scale hydrodynamic and regulatory standing across 4 engineering "
          'pillars: `1 · Peer Fleet Hydrodynamic Reality`, `2 · IMO EEDI / EEXI & CII Carbon Rating`, `3 · Service '
          'Powering & Fuel/CO₂ Rate`, and `4 · Intact Stability & ITTC CFD Quality Gate`.',
  'why': 'Raw Newtons of model drag `R_T` do not immediately tell a naval architect whether a hull will pass '
         'mandatory IMO MARPOL Annex VI carbon intensity rules or outperform existing sister vessels; this card '
         'translates solved CFD (or pre-CFD Holtrop) drag directly into Admiralty coefficient `C_Adm`, peer-fleet '
         '`%` delta, `gCO₂/(t·nm)`, and `A–E` CII rating.',
  'outputs': ['Composite Hull Standards Grade (`A+` through `D`, `0–100` score) with `CFD Certified ✓` vs. '
              '`Pre-CFD Preview` provenance badge.',
              'Full-scale sea-trial resistance `R_TS [kN]`, Admiralty coefficient `C_Adm = Δ^(2/3) V³ / P_B`, and '
              '`%` drag delta against statistical peer-fleet vessels.',
              'Attained vs. Required IMO Phase 2/3 `EEDI / EEXI [gCO₂/(t·nm)]` compliance margin and annual '
              'operational `CII` carbon rating (`A`, `B`, `C`, `D`, `E`).',
              'Service brake power `P_B [kW]` (including sea margin), daily physical fuel rate `[t/day]`, '
              '`[kg/nm]`, annual `CO₂ [t/yr]`, and IMO intact `GM_ship [m]` + `Wall y+` gate.'],
  'read': '- Select your **Benchmark Vessel Peer Category** (`General Cargo / Coaster`, `Container Feeder`, `Bulk '
          'Carrier / Tanker`, `Offshore Patrol / Naval`, `Harbor Tug / OSV`, `Passenger Ferry / Ro-Pax`) in the '
          'card header.\n'
          '- Click `Powering Basis` (in `Standard` / `Expert` mode) to set prime-mover `SFOC [g/kWh]`, `Sea Days / '
          'Year`, and `Sea Margin [%]` (`15%` standard).\n'
          '- Note: Before CFD runs, metrics reflect `Pre-CFD Preview` (Holtrop–Mennen); once Studio 2 VOF CFD '
          'finishes, the card upgrades automatically to `CFD Certified ✓`.',
  'where': '1 · Hull & Domain -> Right Dock (`Hydrostatics` tab top) AND 2 · Tow Tank CFD -> Right Dock (`Results '
           '& Theory` tab top).',
  'related': ['s1_scale_regime', 's1_analytics_hydro', 's2_analytics_results', 'th_hydro_holtrop'],
  'cards': [{'card': 'Hull Standards & IMO Qualification Card',
             'rows': [['Composite Grade (A+..D)',
                       '0–100 Multi-Pillar Engineering Score',
                       'Weights peer-fleet hydrodynamic drag, IMO EEDI/CII margin, service powering efficiency, '
                       'and intact `GM` / CFD `y+` quality.'],
                      ['Vessel Peer Category',
                       '6 Reference Ship Classes',
                       'Selects the appropriate IMO MARPOL Annex VI reference-line formula and peer-fleet '
                       'Admiralty coefficient distribution.'],
                      ['Powering Basis (SFOC, Sea Days, Margin)',
                       'Technical Propulsion Assumptions',
                       'Sets main-engine Specific Fuel Oil Consumption `[g/kWh]`, annual steaming days, and '
                       'realistic weather/fouling sea margin `[%]`.'],
                      ['1 · Peer Fleet Reality (`R_TS`, `C_Adm`)',
                       'Full-Scale Drag vs. Peer Vessels',
                       'Compares full-scale resistance `R_TS [kN]` and Admiralty coefficient against typical '
                       'merchant/naval vessels of equal displacement and speed.'],
                      ['2 · IMO EEDI & CII Carbon',
                       'Attained vs. Required `gCO₂/t·nm`',
                       'Evaluates mandatory IMO Energy Efficiency Design Index compliance and operational Carbon '
                       'Intensity Indicator rating (`A` best to `E` non-compliant).'],
                      ['3 · Powering & Fuel Rate',
                       '`P_B [kW]` · `t/day` · `kg/nm` · `tCO₂/yr`',
                       'Reports physical shaft/brake power, fuel mass burned per steaming day and nautical mile, '
                       'and annual `CO₂` mass emissions.'],
                      ['4 · Stability & CFD Gate',
                       '`GM_ship [m]` & Wetted `Wall y+`',
                       'Verifies IMO IS Code intact metacentric height (`GM ≥ 0.15 m`) and CFD boundary-layer '
                       'prism fidelity.']]}]},
 {'id': 's3_client_propeller_import',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Import & Simulate Client Propeller (3D STEP/IGES/STL, Offsets CSV/XLSX/PFF, Specs & OW Curve)',
  'keys': ['import client',
           'client blade',
           'client propeller',
           'step',
           'iges',
           'stl',
           'offsets',
           'pff',
           'template',
           'pin baseline',
           'reverse engineer'],
  'what': 'Imports an existing client, stock, or reference propeller from 4 industry formats — `3D CAD '
          '(.STEP/.IGES/.STL)`, `Radial Offsets (.CSV/.XLSX/.PFF)`, `Principal Specs (Z, D, P/D, AE/A0, Skew, '
          'Rake)`, or `Experimental Open-Water Curve (J, KT, KQ .CSV)` — reconstructs its 3D blade geometry, runs '
          'full 3D BEM + Cavitation + URN + Tet10 FEM certification, and optionally pins it as the baseline for '
          'side-by-side comparison.',
  'why': 'Shipowners and propulsion retrofits frequently start from a vendor `.STEP` solid or an inspection offset '
         'sheet; evaluating the existing propeller inside the exact same hull wake `w(r, θ)` and solver pipeline '
         'establishes an apples-to-apples physics baseline for efficiency `η`, shaft power `P_D`, cavitation '
         '`ERI`, hull pulse, and 3D MRF RANS.',
  'outputs': ['3D cylindrical hydrofoil reconstruction (extracting radial `c/D`, `P/D`, `t/D`, `camber f/c`, '
              '`skew`, and `rake` laws directly from imported `.STEP/.IGES/.STL` B-Rep/mesh geometry).',
              'Complete 3D Morino BEM, unsteady sheet-cavitation `ERI`, `1×BPF` hull pressure pulse, `DNV '
              'SILENT-E` URN, and `Tet10` structural FEM qualification of the imported client blade.',
              'Pinned Client Baseline snapshot unlocking `Before vs. After` engineering deltas and the '
              '`Synchronized 3D Before vs. After Comparator` once an Adriti blade is synthesized.',
              'Ready-to-run `360°` Ansys Fluent 3D MRF open-water domain and VOF actuator-disk radial body-force '
              'coupling for the imported client blade.'],
  'read': '- Switch the top toggle in Studio 3 Left Inspector from `Design Adriti Blade` to `Import Client '
          'Blade`.\n'
          '- Choose `3D CAD` to load a `.step/.stp/.igs/.stl` propeller file, or `Offsets CSV` (click `Template` '
          'to save a sample ITTC radial offset table).\n'
          '- Keep `Pin as Client Baseline...` checked if you want to click `Synthesize Adriti Design & Compare` '
          'afterward for side-by-side 3D & report comparison.',
  'where': '3 · Propulsor 3D -> Left Inspector Top Mode Switcher (`Import Client Blade`).',
  'related': ['s3_propulsor_qualification_benchmark',
              's3_before_after_3d_comparator',
              's3_operating_point',
              's3_openwater_mrf_signoff'],
  'cards': [{'card': 'Import & Simulate Client Propeller Card',
             'rows': [['Design Adriti Blade / Import Client Blade',
                       'Studio 3 Top Mode Switcher',
                       'Switches Left Inspector between wake-adapted blade synthesis and client propeller '
                       'CAD/offsets/CSV evaluation.'],
                      ['3D CAD / Offsets CSV / Specs / OW Curve',
                       '4 Client Input Formats',
                       'Accepts 3D CAD solids/meshes, ITTC/PFF radial section tables, principal drawing '
                       'particulars, or tow-tank `(J, K_T, K_Q)` test curves.'],
                      ['Template Button (Offsets Mode)',
                       'ITTC Radial Offsets CSV Generator',
                       'Exports a clean pre-formatted radial table (`r/R, c/D, P/D, t/c, f/c, skew_deg, rake_mm`) '
                       'for easy data entry.'],
                      ['Blades Z · Diameter D · RPM · Hand',
                       'Principal Rotor Metadata',
                       'Sets blade count, outer diameter `[m]`, operating shaft speed (`0 = Auto Match` to '
                       'required hull thrust `T_req`), and Right/Left-hand rotation.'],
                      ['Pin as Client Baseline Checkbox',
                       'Enable Side-by-Side Comparison',
                       'Stores the evaluated client propeller as the reference baseline and injects its radial '
                       'thrust/torque profile into Studio 2 VOF.'],
                      ['Import, Certify & Enable 3D MRF',
                       'Execute Reconstruction &BEM/FEM',
                       'Extracts radial geometry, solves 3D BEM/Cavitation/URN/FEM in ~2 seconds, renders the '
                       'client rotor in 3D, and enables PyFluent 3D MRF.']]}]},
 {'id': 's3_propulsor_qualification_benchmark',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Propulsor Standards & Class Qualification (+ Before vs. After Client Comparison)',
  'keys': ['propulsor qualification',
           'standards',
           'grade',
           'ideal limit',
           'actuator disk ceiling',
           'iso 20283',
           'dnv silent',
           'goodman',
           'before vs after',
           'client comparison',
           'ladder'],
  'what': 'Grades the active 3D propulsor against international hydrodynamic, acoustic, cavitation, and '
          'classification society structural standards (`A+..D`), and — strictly when a client propeller has been '
          'imported — presents the engineering `Before vs. After` comparison (`Δη`, `ΔP_B [kW]`, `ΔFuel [t/day]`, '
          '`ΔCO₂ [t/yr]`, `ΔPulse [%]`) and 3-rung physics ceiling ladder.',
  'why': 'Every propeller must simultaneously clear 4 competing physical gates: high open-water/behind-hull '
         'efficiency near the axial-momentum ideal ceiling, hull vibration pulse below `ISO 20283-5`, cavitation '
         'erosion `ERI ≤ 0.20` + `DNV SILENT` URN compliance, and `DNV/ABS` `Tet10` Goodman fatigue safety factor '
         '`≥ 1.50`.',
  'outputs': ['Composite Propulsor Standards Grade (`A+..D`, `0–100`) across Efficiency (`%` of Ideal '
              'Actuator-Disk Ceiling + Wageningen B-Series Ref), ISO 20283-5 Pulse, Cavitation/URN, and Class '
              '`Tet10` FEM.',
              'When a Client Blade is imported: verified engineering deltas (`+Δη [%]`, `-ΔP_B [kW]`, `-ΔFuel '
              '[t/day]`, `-ΔCO₂ [t/yr]`, and `-ΔPulse [%]`).',
              '3-Rung Hydrodynamic Ladder comparing `1 · Imported Client Baseline` → `2 · Adriti Wake-Adapted 3D '
              'Blade` → `3 · Ideal Actuator-Disk Physics Ceiling`.',
              '1-click `Optional ESD & Diameter Refinements` (`+PBCF`, `+Kort Shroud`, `+Optimal Diameter`) and '
              '`3D Before vs. After` comparator launch.'],
  'read': '- **Standard Single-Blade Mode** (no client blade imported): Displays pure 4-pillar Class & Standards '
          "qualification without any 'Before vs. After' clutter.\n"
          '- **Client Comparison Mode** (after importing a client blade and synthesizing an Adriti blade): Unlocks '
          'the `Before vs. After` comparison strip, `3D Before vs. After` button, and `Clear Client Blade` reset.',
  'where': '3 · Propulsor 3D -> Right Analytics Dock (Top Qualification / Comparison Card).',
  'related': ['s3_client_propeller_import',
              's3_before_after_3d_comparator',
              's3_wake_vs_openwater',
              's3_analytics_plots'],
  'cards': [{'card': 'Propulsor Qualification & Client Comparison Controls',
             'rows': [['1 · Hydrodynamic Efficiency',
                       '`η₀ [%]` vs. Ideal Limit & B-Series',
                       'Compares achieved efficiency against both the inviscid axial-momentum actuator-disk '
                       'ceiling and an equivalent Wageningen B-Series screw.'],
                      ['2 · ISO 20283-5 Hull Pulse',
                       '`Δp(1×BPF) [kPa]` Comfort Gate',
                       'Checks blade-rate hull pressure amplitude above the propeller against the ISO 20283-5 '
                       'accommodation vibration limit (`≤ 2.5 kPa`).'],
                      ['3 · Cavitation & URN Margin',
                       '`URN [dB]` & `ERI ≤ 0.200`',
                       'Verifies acoustic margin against DNV SILENT-E / IMO curves and confirms minimal unsteady '
                       'sheet-cavity erosion risk.'],
                      ['4 · Class Structural FEM',
                       '`Tet10 Goodman SF ≥ 1.50`',
                       'Verifies 3D quadratic finite-element root & blade fatigue safety factor in seawater under '
                       'DNV/ABS rules.'],
                      ['3D Before vs. After / Clear Client Blade',
                       'Client Comparison Actions',
                       'Opens the synchronized dual-viewport / ghost 3D comparator or clears the pinned client '
                       'blade to return to single-propulsor mode.']]}]},
 {'id': 's3_wake_vs_openwater',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Wake-Adapted 3D Blade vs. Uniform Open-Water (Wageningen B-Series) Design Comparison',
  'keys': ['wake-adapted',
           'open-water design',
           'wageningen',
           'b-series',
           'radial pitch',
           'p/d',
           'circulation',
           '100g',
           'camber',
           'hull wake',
           'eta_d',
           'reynolds scaling'],
  'what': "Physics-based comparison between the active **Wake-Adapted 3D Blade** (tailored radially to the ship's "
          'non-uniform stern boundary-layer wake `w(r, θ)`) and an equivalent **Uniform-Inflow Open-Water '
          '(`Wageningen B-Series`) Propeller** matched at the exact same `(T_req, D, n, Z)` operating point with '
          'ITTC-1978 Reynolds `ΔC_D(Re_0.75R)` scaling.',
  'why': 'A standard open-water catalog propeller assumes uniform inflow `V_A` from hub to tip (`constant P/D`), '
         "which overloads the inner/outer radii in a real ship wake and triggers severe 12 o'clock wake-peak "
         'cavitation and `1×BPF` pressure pulses. Wake adaptation unloads the root (`r/R < 0.35`) and tip (`r/R > '
         '0.88`), concentrates circulation `G(r)` at `0.55–0.80R`, and applies balanced skew + Eppler roof-top '
         'camber to cut shaft power `P_D` and hull vibration simultaneously.',
  'outputs': ['Matched operating-point comparison KPIs: `Quasi-Propulsive η_D [%]`, `Delivered Power P_D [kW]`, '
              '`1×BPF Hull Pulse [kPa]`, `Cavitation Erosion ERI`, and `Rotative Efficiency η_R`.',
              'Dual-curve **Radial Pitch `P(r)/D` & Circulation `100·G(r)`** chart (`Wake-Adapted` solid curves '
              'vs. `Uniform Open-Water` dashed constant-pitch / Goldstein curves across `0.20R–1.00R`).',
              'Dual-curve **Radial Hydrofoil Camber `f/c [%]` vs. Hull Wake `w(r)`** chart demonstrating how '
              'radial section adaptation tracks local hull wake retardation.',
              'Full `K_T(J)`, `10K_Q(J)`, and `η_0(J)` open-water curve overlay (`Wake-Adapted 3D BEM` solid vs. '
              '`Matched Wageningen B-Series` dashed) + dedicated tables in Studio 5 HTML/PDF reports.'],
  'read': '- Inspect the **left chart (`Radial Pitch P/D & Circulation 100·G`)**: notice reduced `P/D` at hub '
          '(`0.2R`, matching high inner hull wake `w(r)`) and controlled tip unloading near `0.95–1.0R` vs. the '
          'flat horizontal B-Series pitch line.\n'
          '- Inspect the **Open-Water `K_T / 10K_Q / η_0` chart below**: solid lines show your 3D blade, dashed '
          'lines show the Reynolds-consistent Wageningen B-Series reference, and `★` markers show Ansys Fluent 3D '
          'MRF RANS verification points.',
  'where': '3 · Propulsor 3D -> Right Analytics Dock -> `Interactive Plots` tab -> `Wake-Adapted 3D Blade vs. '
           'Uniform Open-Water (B-Series) Design` card.',
  'related': ['s3_operating_point', 's3_foil_skew_nozzle_esd', 's3_openwater_mrf_signoff', 'th_propulsor_bem_cav'],
  'cards': [{'card': 'Wake-Adapted vs. Open-Water (Wageningen B-Series) Comparison Card',
             'rows': [['Behind-Hull η_D (Wake vs. OW)',
                       'Quasi-Propulsive Efficiency Gain',
                       'Compares net ship propulsive efficiency `η_D = P_E / P_D` behind the hull wake, capturing '
                       'rotative efficiency `η_R` and radial loading recovery.'],
                      ['Delivered Power P_D [kW / W]',
                       'Shaft Power Required for `T_req`',
                       'Exact shaft power required to propel the hull at design speed `V_S` (`ΔP_D` saved by '
                       'wake-adapted radial circulation + foil camber).'],
                      ['1×BPF Hull Pulse & Cavitation ERI',
                       'Unsteady Wake-Peak Mitigation',
                       'Quantifies vibration pulse `[kPa]` and sheet-cavity erosion reduction achieved by balanced '
                       'skew + tip unloading vs. unskewed B-Series sections.'],
                      ['Radial P(r)/D & 100·G(r) Plot',
                       'Spanwise Pitch & Bound Vortex Law',
                       'Contrasts variable wake-adapted pitch & unloaded tip circulation against uniform-inflow '
                       'constant `P/D`.'],
                      ['Radial Camber f/c [%] & Wake w(r)',
                       'Section Adaptation vs. Stern Inflow',
                       'Shows radial hydrofoil camber ratio alongside radially averaged hull wake fraction `w(r) = '
                       '1 - u_a(r)/V_S`.']]}]},
 {'id': 's3_openwater_mrf_signoff',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'PyFluent 360° Open-Water 3D MRF RANS Sign-Off & Multi-J Curves',
  'keys': ['open-water mrf',
           'mrf',
           'rans sign-off',
           '360',
           'poly-hexcore',
           'multi-j',
           'kt_rans',
           'kq_rans',
           'eta_0',
           'view ow mrf mesh'],
  'what': 'Generates a watertight `360°` rotating cylindrical open-water CFD domain around the exact 3D NURBS '
          'rotor (+ Kort shroud when ducted), meshes it with Ansys Fluent poly-hexcore + boundary-layer prisms, '
          'solves viscous Moving Reference Frame (`MRF`) `k-ω SST` RANS at single design `J` or across a full '
          '`Multi-J` curve, and overlays `★` RANS results directly onto the `K_T / 10K_Q / η_0(J)` '
          'chart.',
  'why': 'Potential-flow 3D Morino BEM executes in ~2 seconds for optimization, while viscous 3D `k-ω SST` MRF '
         'RANS independently resolves 3D hub-corner separation, tip-vortex roll-up, Kort nozzle boundary-layer '
         'drag, and thick-root viscous torque `10K_Q` for final hydrodynamic sign-off.',
  'outputs': ['Watertight `360°` Open-Water MRF CAD assembly (`.step`) and Ansys Fluent poly-hexcore volume mesh '
              '(`open_water_mrf.msh.h5`).',
              'Viscous 3D RANS open-water thrust `K_T,RANS`, torque `10K_Q,RANS`, efficiency `η_0,RANS`, and `%` '
              'correlation delta against 3D BEM (`ΔK_T%`, `ΔK_Q%`).',
              'Multi-`J` open-water CFD table (`open_water_mrf_curve.csv`) and `★` RANS curve overlaid on Studio '
              "3's `Open-Water Characteristics` chart and Studio 5 reports.",
              'Interactive 3D volume mesh inspection inside the central viewport (`View OW MRF Mesh in 3D` '
              'button).'],
  'read': '- Click `Run Design-J MRF` to validate your design advance ratio `J_design` first (~3–8 min on RTX GPU '
          '/ multi-core MPI), or `Run Multi-J Curve` to sweep `5` advance ratios across the open-water curve.\n'
          '- Click `View OW MRF Mesh in 3D` once meshed to slice the rotating cylindrical MRF interface and blade '
          'prism layers directly in the 3D viewport!',
  'where': '3 · Propulsor 3D -> Card 3 (`Run PyFluent 3D RANS Sign-Off`) & Right Dock `Interactive Plots` -> '
           '`Open-Water Characteristics & PyFluent 3D MRF Sign-Off` card.',
  'related': ['s3_class_ice_optimizer', 's3_wake_vs_openwater', 'vp_mesh_cuts_slicer', 's5_discipline_reports'],
  'cards': [{'card': 'Open-Water Curve & PyFluent 3D MRF Sign-Off Controls',
             'rows': [['K_T(J) · 10K_Q(J) · η_0(J) Curves',
                       '3D BEM + B-Series + Fluent MRF Overlay',
                       'Plots non-dimensional thrust, `10×` torque, and open-water efficiency vs. advance ratio `J '
                       '= V_A/(nD)` with vertical `J_design` marker.'],
                      ['Run Design-J MRF / Run Multi-J Curve',
                       'Single-Point vs. Full-Curve 3D RANS',
                       'Launches automated SpaceClaim/Fluent watertight poly-hexcore meshing + coupled `k-ω SST` '
                       'MRF solving at `J_design` or across `J_min..J_max`.'],
                      ['View OW MRF Mesh in 3D',
                       '3D Rotating-Domain Mesh Inspector',
                       'Loads `open_water_mrf.msh.h5` directly into the central 3D Mesh Cuts slicer to inspect '
                       'blade surface triangles, prisms, and MRF cylinder cells.'],
                      ['BEM vs. 3D RANS Correlation Table',
                       '`K_T` · `10K_Q` · `η_0` · `Δ%`',
                       'Tabulates potential-flow BEM vs. viscous 3D Fluent RANS at every solved `J` point for '
                       'audit traceability.']]}]},
 {'id': 's3_before_after_3d_comparator',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Synchronized 3D Before vs. After Comparator (Side-by-Side Split & 1-Shaft Ghost Overlay)',
  'keys': ['before vs after',
           '3d comparator',
           'split',
           'ghost',
           '1-shaft',
           'shared colorbar',
           'suction cp',
           'von mises',
           'cavity',
           'spin'],
  'what': 'Full-workspace interactive 3D comparison theater (unlocked when a Client Propeller is imported) '
          'displaying the **Imported Client Blade (`BEFORE`)** and **Adriti Wake-Adapted 3D Blade (`AFTER`)** '
          'either in camera-locked Side-by-Side Split panes or superimposed on a single shaft (`1-Shaft Ghost '
          'Overlay`) with a mathematically locked shared scalar colorbar.',
  'why': 'Independent auto-scaled colorbars can make two very different pressure or stress fields look identical; '
         'locking both rotors to one **Shared Min–Max Colorbar** while orbiting, spinning, and toggling 3D '
         'sheet-cavitation vapor volumes reveals exact suction-peak relief, skew sweep differences, tip-vortex '
         'reduction, and root fillet stress improvements immediately.',
  'outputs': ['Camera-synchronized dual-viewport `BEFORE (Client)` vs. `AFTER (Adriti)` 3D inspection across `Iso`, '
              '`Suction`, `Aft`, and `Side` naval views.',
              '`1-Shaft Ghost Overlay` rendering the translucent cyan wireframe/glass Client Blade directly over '
              'the solid Adriti Blade on the same shaft axis to visualize Δskew, Δrake, Δchord, and Δdiameter.',
              'Locked shared-scale 3D vertex colormaps across `Cu3 Bronze`, `Suction Cp`, `Tet10 von Mises [MPa]`, '
              '`Thickness [mm]`, and `FSI Deflection [mm]`.',
              'Side-by-side 3D vapor sheet-cavity volumes (`Cavity`), helical tip/hub vortex tubes (`Vortices`), '
              'stern hull aperture (`Stern Hull α`), and verified engineering KPI banner.'],
  'read': '- Switch Scalar to **`Suction Cp`** and click camera **`Suction`** to see leading-edge low-pressure '
          'spikes on the imported client blade vanish on the wake-adapted Adriti blade under the exact same '
          'colorbar range.\n'
          '- Switch mode from **`Split Side-by-Side`** to **`1-Shaft Ghost`** to inspect exact geometric chord, '
          'pitch-twist, and tip-skew differences on one common hub.',
  'where': '3 · Propulsor 3D -> Click `3D Before vs. After` on the Client Comparison Card.',
  'related': ['s3_client_propeller_import', 's3_propulsor_qualification_benchmark', 'vp_layers_transparency'],
  'cards': [{'card': '3D Before vs. After Comparator Toolbar',
             'rows': [['Split Side-by-Side / 1-Shaft Ghost',
                       'Dual Synchronized Panes vs. Co-Axial Overlay',
                       'Compares Client (`Left`) and Adriti (`Right`) side-by-side with locked orbit cameras, or '
                       'overlays Client as a cyan ghost mesh on the same shaft.'],
                      ['Bronze / Suction Cp / von Mises / Thickness / Deflection',
                       'Locked Shared-Range 3D Scalar Modes',
                       'Applies one unified `[min .. max]` scalar colormap across both blades for rigorous visual '
                       'physics comparison.'],
                      ['Cavity · Vortices · Spin · Stern Hull α',
                       '3D Flow & Hull Aperture Toggles',
                       'Toggles 3D sheet-cavitation vapor pockets, helical tip/hub vortex filaments, synchronized '
                       'rotation, and stern hull X-ray opacity.'],
                      ['Iso / Suction / Aft / Side',
                       '1-Click Synchronized Camera Framing',
                       'Snaps both 3D viewports simultaneously to standard propeller inspection angles.'],
                      ['Exit 3D Compare',
                       'Return to Main Studio',
                       'Closes the comparison theater and returns cleanly to Studio 3.']]}]},
 {'id': 'vp_mesh_cuts_slicer',
  'group': 'Central 3D Viewport & Opacity',
  'title': '3D Pre-Mesh Sizing Preview & 8-Zone Volume Mesh Slicer (.msh.h5 / OW MRF)',
  'keys': ['mesh cuts',
           'pre-mesh',
           'slicer',
           'msh.h5',
           'octree',
           'hexcore',
           'prism',
           'station rake',
           'waterplane',
           'buttock',
           'openwater_mrf',
           'behind_mrf'],
  'what': 'Interactive 8-zone 3D mesh inspection bar inside the central viewport supporting both instant '
          'license-free **Pre-Mesh (Live)** octree/prism previews and actual Ansys Fluent **Saved Tow-Tank '
          '`.msh.h5`**, **Behind-Hull MRF `.h5`**, and **Open-Water MRF `.h5`** poly-hexcore volume meshes.',
  'why': 'Inspecting interior cell transitions, waterline free-surface prism bands, stern actuator-disk '
         'refinement, and hull boundary-layer prisms in 3D BEFORE committing to a multi-million-cell solve '
         'eliminates under-resolved Kelvin wakes and bad prism aspect ratios.',
  'outputs': ['8 toggleable 3D mesh cut zones: `Hull Surface`, `Y-Cut (Sym/Buttock)`, `Z-Cut (Waterplane)`, '
              '`X-Station Cut`, `5-Frame Station Rake`, `BOI & Wake Zones`, `Propeller Disk Cut`, and `Outer Box`.',
              'Continuous `X / Y / Z` slice-plane scrubbing across bow, midship, stern disk, waterline `z_wl`, and '
              'centerline `y = 0`.',
              'Direct source comparison between `Pre-Mesh (Live)`, `Tow-Tank .msh.h5`, `Behind-Hull MRF .h5`, and '
              '`360° OW MRF .h5` with exact face/cell counts.',
              '1-click `▶ Create Mesh` action launching Ansys Fluent watertight poly-hexcore meshing directly from '
              'the preview banner.'],
  'read': '- Click `Mesh Cuts` in the top-left 3D toolbar (or `Preview Mesh` in Studio 1 Card 4) at any time.\n'
          '- Toggle `Z-Cut (WL)` + `Y-Cut` to verify crisp horizontal free-surface prisms across `z_wl` and smooth '
          '2:1 hexcore growth inside your Kelvin & Stern BOIs.',
  'where': 'Central 3D Viewport -> Top-Left `Mesh Cuts` button & Top Mesh-Slicer Control Banner.',
  'related': ['vp_navigation_tools', 's1_mesh_yplus_gci', 's3_openwater_mrf_signoff'],
  'cards': [{'card': '3D Mesh Cuts & Source Slicer Controls',
             'rows': [['Source Selector (Pre-Mesh / .msh.h5 / OW MRF)',
                       'Live Sizing vs. Solved Fluent Grids',
                       'Switches between instant license-free pre-mesh preview, tow-tank `.msh.h5`, behind-hull '
                       'MRF, and `360°` open-water MRF meshes.'],
                      ['8 Zone Toggles (Hull, Y-Cut, Z-Cut, X-Cut…)',
                       'Selective Cut-Plane Visibility',
                       'Turns individual surface, symmetry, waterplane, transverse station, 5-frame rake, BOI, and '
                       'prop-disk cuts on or off.'],
                      ['X / Y / Z Slice Scrubbers + Presets',
                       'Interactive Cut-Plane Positioning',
                       'Sweeps cut planes continuously from bow to wake or snaps to `Bow`, `Midship`, `Prop Disk`, '
                       '`Centerline`, and `Waterline z_wl`.'],
                      ['▶ Create Mesh Button',
                       'Direct Fluent Meshing Trigger',
                       'Launches automated watertight poly-hexcore mesh generation once visual pre-mesh inspection '
                       'passes.']]}]},
 {'id': 's5_discipline_reports',
  'group': '5 · Engineering Reports Hub',
  'title': 'Individual Discipline Reports (Tow-Tank CFD, 3D Propulsor & MRF, Studies & Validation)',
  'keys': ['tow-tank report',
           'propulsor dossier',
           'studies report',
           'validation report',
           'cfd vs efd',
           'cmm csv',
           'offsets xlsx',
           'pptx'],
  'what': 'Dedicated per-discipline tabs inside `5 · Reports` (`Tow-Tank CFD`, `3D Propulsor & MRF`, `Studies & '
          'DB`, and `CFD vs. EFD Validation`) providing specialized deep-dive engineering dossiers, slide decks '
          '(`.pptx`), CNC/CMM manufacturing tables, and experimental validation benchmarks alongside the Unified '
          'Master Dossier.',
  'why': 'Different reviewers need different depth: hydrodynamicists inspect wave cuts and `Wall y+` histograms in '
         '`Tow-Tank CFD`, foundry/CNC & class engineers need the 4-quadrant propeller drawing, `ISO 484` CMM probe '
         'CSV, and `Tet10` FEM stress tables in `3D Propulsor & MRF`, and QA auditors review `CFD vs. EFD '
         'Validation`.',
  'outputs': ['`01 · Tow-Tank CFD Report` (`.html`, `.pdf`, `.pptx`): bare-hull & self-propelled drag tables, '
              'Kelvin wave cuts, `y+` histogram, wake disk, and stern clearance drawing.',
              '`02 · 3D Propulsor & MRF Dossier` (`.html`, `.pdf`, `ISO 484 CMM .csv`, `ITTC Offsets .xlsx`, `OW '
              'MRF .csv`, `.step`, `.igs`): 4-quadrant drawing, wake-vs-open-water tables, cavitation/URN, '
              'Campbell, and FEM.',
              '`03 · Parametric Study Dossier` (`.html`, `.pdf`, `.pptx`, `.xlsx`, `.csv`): '
              'multi-speed/multi-condition curves, GCI uncertainty, and design-matrix rankings.',
              '`04 · CFD vs. EFD Validation Dossier` (`.html`, `.pdf`): Ansys Fluent 2026 R1 correlation against '
              'UTokyo Wigley VOF, DTMB P4119 BEM/RANS, and MARIN Ka 4-70 + Kort 19A experimental data.'],
  'read': '- Click any of the 5 report cards in the left navigator of `5 · Reports` (or click `Propulsor HTML / '
          "PDF` directly on Studio 3's top report bar) to preview or export that discipline's deliverables.\n"
          '- When multiple Parametric Studies exist in the project, use the `Select Study Dossier` dropdown on the '
          '`Studies & DB` report tab to switch between them.',
  'where': '5 · Reports -> Left Discipline Cards (`Tow-Tank CFD`, `3D Propulsor & MRF`, `Studies & DB`, `CFD vs. '
           'EFD Validation`) & Studio 3 Prominent Reports Strip.',
  'related': ['s5_reports_hub', 's5_export_bundle', 's2_analytics_results', 's3_analytics_cad_openusd'],
  'cards': [{'card': 'Discipline Report Tabs & Linked Engineering Assets',
             'rows': [['Tow-Tank CFD Tab',
                       'Resistance, Waves & Self-Propulsion',
                       'Previews/exports VOF CFD HTML, PDF, and executive PowerPoint (`.pptx`) plus 1-click access '
                       'to the CFD `work_dir`.'],
                      ['3D Propulsor & MRF Tab',
                       'Blade Design, Class FEM & CNC Pack',
                       'Previews/exports Propulsor HTML & PDF plus `ISO 484 CMM .csv`, `ITTC Offsets .xlsx`, `3D '
                       'MRF OW .csv`, `.step`, and `.igs`.'],
                      ['Studies & DB Tab',
                       'Multi-Design & GCI Dossiers',
                       'Previews/exports active or historical Parametric Study HTML, PDF, `.pptx`, `.xlsx`, and '
                       '`.csv` tables.'],
                      ['CFD vs. EFD Validation Tab',
                       'Experimental Tow-Tank Correlation',
                       'Displays empirical validation accuracy against published UTokyo, DTMB, and MARIN '
                       'towing-tank & cavitation-tunnel tests.']]}]},
 {'id': 's5_export_bundle',
  'group': '5 · Engineering Reports Hub',
  'title': 'Export HTML & Report Files Hub (Standalone HTMLs, PDF, PPTX, XLSX, ZIP & Portal Index)',
  'keys': ['export all',
           'export html',
           'zip',
           'bundle',
           'portal index',
           'exported_reports',
           'standalone html',
           'share'],
  'what': 'One-click multi-report packaging center in `5 · Reports` that collects every generated standalone '
          'interactive `.html` (with self-contained embedded SVG charts & base64 figures), print `.pdf`, `.pptx`, '
          '`.xlsx/.csv`, and a master `00_Reports_Portal_Index.html` navigator into a chosen folder, a single '
          "`.zip` archive, or the project's `exported_reports/` hub.",
  'why': 'Standalone `.html` reports require zero external image folders or web servers — emailing or zipping the '
         'exported bundle lets any client or classification surveyor double-click `00_Reports_Portal_Index.html` '
         'in Chrome/Edge and browse every hull, CFD, propulsor, study, and validation report offline.',
  'outputs': ['Complete numbered deliverable folder (`00_Unified_Master`, `01_TowTank_CFD`, `02_Propulsor_3D`, '
              '`03_Study`, `04_CFD_vs_EFD_Validation`, plus `00_Reports_Portal_Index.html`).',
              'HTML-only lightweight executive bundle (`Export All HTMLs…`) ideal for instant email or Teams/Slack '
              'sharing.',
              'Single compressed client handover archive (`Export All (.zip)…`) bundling all `.html`, `.pdf`, '
              '`.pptx`, `.xlsx`, and `.csv` files.',
              'Synchronized workspace `exported_reports/` folder opened directly in Windows Explorer (`Open '
              'Unified Reports Folder`).'],
  'read': '- Click **`Export All HTML & Reports to Folder…`** to pick any destination folder and write all reports '
          '+ `00_Reports_Portal_Index.html` together.\n'
          '- Click **`Export All (.zip)…`** when preparing a single-file transmittal package for external '
          'stakeholders.',
  'where': '5 · Reports -> Left Sidebar -> `Export HTML & Report Files` card & TopBar `Export All HTML & '
           'PDFs` actions.',
  'related': ['s5_reports_hub', 's5_discipline_reports', 'ws_topbar_projects'],
  'cards': [{'card': 'Export HTML & Report Files Controls',
             'rows': [['Export All HTML & Reports to Folder…',
                       'Full Multi-Format Directory Export',
                       'Copies all ready `.html`, `.pdf`, `.pptx`, `.xlsx`, `.csv` files and generates '
                       '`00_Reports_Portal_Index.html` in your chosen folder.'],
                      ['Export All HTMLs…',
                       'Standalone Interactive HTML Pack',
                       'Exports only self-contained `.html` dossiers + the HTML Portal Index for lightweight '
                       'browser viewing anywhere.'],
                      ['Export All (.zip)…',
                       'Single-File Compressed Transmittal',
                       'Packages all available engineering reports and spreadsheets into one portable `.zip` '
                       'archive.'],
                      ['Open Unified Reports Folder',
                       'Workspace `exported_reports/` Sync',
                       'Synchronizes `<work_dir>/exported_reports/` on disk and opens it immediately in Windows '
                       'Explorer.']]}]},
 {'id': 's2_fossen_maneuvering',
  'group': '5 · Dynamics & Seakeeping',
  'title': 'Fossen 6-DOF / 4-DOF / 3-DOF Equations Parameters, IMO MSC.137 Maneuverability & Python Simulator',
  'keys': ['fossen',
           'fossen 2011',
           'fossen 2021',
           '6-dof',
           'maneuvering',
           'added mass',
           'coriolis',
           'damping',
           'sname prime',
           'nomoto',
           'turning circle',
           'zig-zag',
           'msc.137',
           'imo msc.137(76)',
           'python simulator',
           'rotating arm',
           'static drift'],
  'what': "Extracts all system matrices, hydrodynamic derivatives, hydrostatic restoring polynomials, propulsor/rudder "
          "actuator coefficients, and wave-drift loads for Thor I. Fossen's unified vectorial marine craft equations of "
          "motion (`Fossen 2011 / 2021`, *Handbook of Marine Craft Hydrodynamics and Motion Control*, Wiley: "
          "`(M_RB + M_A) nu_dot + (C_RB(nu) + C_A(nu)) nu + (D_L + D_NL(nu)) nu + g(eta) = tau_prop + tau_rudder + tau_wave`) "
          "in the standard SNAME / NED body-fixed frame (`+x_b` forward bow, `+y_b` starboard, `+z_b` downward about "
          "midship waterline `CO`), with built-in 4th-order Runge-Kutta (`RK4`) verification of `IMO Resolution MSC.137(76)` "
          "Turning Circle and Kempf Zig-Zag maneuvers plus 1-click standalone Python (`NumPy`) digital-twin export.",
  'why': 'Autopilot design, dynamic positioning (DP), trajectory tracking, and maritime autonomy require skew-symmetric '
         'energy-conserving Coriolis matrices (`C(nu) = -C(nu)^T`), positive-definite inertia (`M_RB + M_A > 0`), and '
         'strictly dissipative damping (`nu^T D nu >= 0`). Studio combines instant license-free 3D mesh hydrostatics + '
         '41-station 2D Lewis conformal mapping + Hoerner cross-flow strips with optional captive steady-state Ansys Fluent '
         'calibration (Steady Speed Sweep + Steady Static-Drift `beta` + Steady Rotating-Arm `MRF` `r\'`).',
  'outputs': ['Complete `6x6` (Full 6-DOF), `4x4` (`u, v, p, r`), and `3x3` (`u, v, r`) matrices `M_RB`, `M_A(omega=0)`, '
              '`M_A(omega_e)`, `C_RB(U0)`, `C_A(U0)`, `D_L`, and `G`, plus 5th-order large-angle `GZ(phi)` polynomial.',
              'Non-dimensional SNAME Prime (`L^2`-normalized) hydrodynamic derivatives (`X\'_udot`, `Y\'_vdot`, `N\'_rdot`, '
              '`X\'_u`, `X\'_|u|u`, `Y\'_v`, `Y\'_r`, `N\'_v`, `N\'_r`, `Y\'_|v|v`, `N\'_|r|r`, `K\'_p`, `Y\'_delta`, `N\'_delta`) '
              'with per-parameter provenance badges.',
              'Nomoto 1st- and 2nd-order autopilot transfer-function constants (`K\'`, `T\'`, `T_1`, `T_2`, `T_3`) and '
              'dynamic course-stability discriminant `C\'`.',
              'IMO Resolution MSC.137(76) time-domain RK4 trajectories & compliance pass/fail verdicts for the `35 deg` '
              'Starboard Turning Circle (`Advance / L <= 4.5`, `Tactical Diameter / L <= 5.0`) and `10/10` & `20/20` '
              'Kempf Zig-Zag tests (`1st & 2nd Overshoot Angles`).',
              'Runnable standalone Python 6-DOF simulator (`<vessel>_fossen_6dof.py` exposing `FossenVessel6DOF`), '
              'MATLAB Fossen MSS function (`<vessel>_fossen_mss.m`), compressed NumPy matrix archive (`.npz`), and '
              'structured `.json` / `.yaml` parameter bundles.'],
  'read': '- Open **Stage 5 (`5 · Ship dynamics` -> `Turning circle` or `Zig-zag 10/10 & 20/20`)** on any loaded hull to inspect matrices, SNAME derivatives, '
          'and IMO Turning/Zig-Zag trajectories immediately (zero Ansys license required).\n'
          '- Switch **`Evaluation Scale`** between `Active Workspace` and `Full-Scale Ship (1:1)` or tune gyradius ratios '
          '`(R_44/B, R_55/L, R_66/L)`.\n'
          '- To upgrade empirical sway/yaw derivatives (`Y\'_v, N\'_v, Y\'_r, N\'_r`) to viscous RANS accuracy without '
          'running transient CFD, click **`Create Steady Drift + Rotating-Arm MRF Study`** (runs in `Explorer` / `Studies DOE`).\n'
          '- Click **`Export Python 6-DOF (.py)`** to save a self-contained NumPy RK4 simulator ready to run or import '
          'directly into Python control/autonomy pipelines.',
  'where': 'Stage 5 (`5 · Ship dynamics` -> `Turning circle` / `Zig-zag 10/10 & 20/20`), Explorer (`Studies DOE` -> `Fossen Steady '
           'Maneuvering CFD` card), and Stage 6 (`Reports` -> Unified Master Dossier Section 6).',
  'related': ['s2_speed_motion_waves', 's1_waterline_stability', 's3_foil_skew_nozzle_esd', 's4_create_study'],
  'cards': [{'card': 'Fossen System Matrices & Coordinate Transformation',
             'rows': [['T_cfd_to_fossen = diag(-1, +1, -1)',
                       'Proper Orthogonal Frame Rotation (`det = +1`)',
                       'Maps Studio CFD axes (`-x` bow, `+y` stbd, `+z` up) onto Fossen SNAME body axes (`+x_b` fwd, '
                       '`+y_b` stbd, `+z_b` down) centered at midship waterline `CO = (0, 0, 0)`.'],
                      ['M_RB & C_RB(nu)',
                       '6x6 Rigid-Body Inertia & Skew-Symmetric Coriolis',
                       'Exact mass `m`, center of gravity `r_g = [LCG, TCG, T - KG]`, parallel-axis inertia `I_O` from '
                       '`R_44/B, R_55/L, R_66/L`, and skew-symmetric `C_RB(nu) = -C_RB(nu)^T`.'],
                      ['M_A(0), M_A(omega_e) & C_A(nu)',
                       '41-Station Lewis Conformal-Mapping Added Mass',
                       'Zero-frequency maneuvering added mass `M_A(omega=0)` and wave-encounter seakeeping added mass '
                       '`M_A(omega_e)` integrated across 41 submerged hull sections with Lamb 3D spheroid factors.'],
                      ['D_L & D_NL(nu)',
                       'Linear & Nonlinear Viscous / Cross-Flow Damping',
                       'Combines multi-speed surge resistance `(X_u, X_|u|u, X_uuu)`, Clarke/CFD sway-yaw damping '
                       '(separated from Munk Coriolis per Fossen Eq. 6.116), Ikeda roll damping, and 41-station Hoerner '
                       '2D cross-flow drag strips.'],
                      ['G & GZ(phi) Polynomial',
                       'Hydrostatic Stiffness & Large-Angle Roll Restoring',
                       'Exact 3D mesh `Z_z = rho g A_WP`, `Z_theta = -rho g A_WP x_CF`, `M_theta`, and 5th-order odd '
                       'roll restoring `GZ(phi) = k_1 phi + k_3 phi^3 + k_5 phi^5`.']]},
            {'card': 'Actuators, Autopilot Indices, Steady CFD & Python Exports',
             'rows': [['K_T(J), K_Q(J) & Rudder (Y_delta, N_delta, K_delta)',
                       'Coupled Propulsor & Slipstream Steering Allocation',
                       'Quadratic open-water `K_T(J), K_Q(J)` polynomials + `(1-t), w_T` paired with Studio 3 slipstream '
                       'rudder lift/drag/roll derivatives and SOLAS `2.32 deg/s` steering rate limit.'],
                      ["Nomoto K', T' & Course Stability C'",
                       'Linearized Sway-Yaw Autopilot Transfer Function',
                       'Non-dimensional turning gain `K\' = K (L/U_0)`, effective time lag `T\' = T (U_0/L)`, and '
                       'dynamic course-stability discriminant `C\' > 0`.'],
                      ['IMO MSC.137(76) Turning Circle & Zig-Zag',
                       'Built-In 4-DOF RK4 Maneuverability Verifier',
                       'Verifies `35 deg` Advance (`<= 4.5 L`) & Tactical Diameter (`<= 5.0 L`) plus `10/10` and `20/20` '
                       'Kempf Zig-Zag 1st/2nd overshoot angles against IMO regulatory limits.'],
                      ['Steady Drift (beta) + Steady Rotating-Arm MRF (r\')',
                       'Captive Steady-State Ansys Fluent Calibration',
                       'Generates Full-Domain steady oblique drift and steady cell-zone frame-motion (`MRF`) rotating-arm '
                       'runs in Explorer (`Studies DOE`) to calibrate viscous `Y\'_v, N\'_v, Y\'_r, N\'_r` on fixed poly-hexcore grids.'],
                      ['Export Python 6-DOF (.py / .npz / .json / .yaml)',
                       'Standalone NumPy Digital-Twin Deliverables',
                       'Writes runnable `<vessel>_fossen_6dof.py` (`FossenVessel6DOF` class + CLI demo), compressed '
                       'NumPy `.npz` arrays, and `.json`/`.yaml` parameter dictionaries.']]}]},
 {'id': 's2_crash_stop_4q',
  'group': '5 · Dynamics & Seakeeping',
  'title': 'IMO MSC.137(76) Full-Astern Crash-Stop & Wageningen 4-Quadrant Reversal',
  'keys': ['crash-stop',
           'stopping',
           '4-quadrant',
           'wageningen',
           'astern',
           'track reach',
           'head reach',
           'paddle-wheel',
           'lateral walk',
           '2-stroke',
           'cpp slew',
           'diesel-electric'],
  'what': 'Simulates the IMO Resolution MSC.137(76) Full-Astern Crash-Stop maneuver using nonsingular Wageningen '
          '4-quadrant propeller hydrodynamics (`beta_p = atan2(V_A, 0.7 * pi * n * D)` across `[-pi, +pi]`), '
          'prime-mover shaft/blade-pitch reversal physics (`Direct-Drive 2-Stroke Air-Reverse`, `Diesel-Electric VFD`, '
          'or `CPP Hydraulic Pitch Slew`), and single-screw astern paddle-wheel transverse walk.',
  'why': 'Standard 1st-quadrant `K_T(J)` polynomials become singular as shaft speed passes through `n = 0` during an '
         'emergency stop. A true 4-quadrant advance-angle formulation captures windmilling turbine torque during shaft '
         'coast-down, astern braking peak thrust in Quadrant 2 (`n < 0, V_A > 0`), loss of rudder slipstream authority, '
         'and starboard bow sheer on single-screw ships.',
  'outputs': ['IMO MSC.137(76) compliance verdict for `Track Reach / L <= 15.0 L`, alongside `Head Reach / L`, '
              '`Lateral Walk / L`, `Stop Time [s]`, and `Shaft Reversal Time [s]`.',
              'Time-domain deceleration curves for ship speed `u(t)/U_0`, shaft speed `n(t)/n_0` (or CPP pitch '
              '`p(t)`), and 4-quadrant propeller thrust `X_prop(t)`.',
              '2D earth-fixed Crash-Stop trajectory `(x_n/L, y_n/L)` showing single-screw starboard bow sheer vs. '
              'counter-rotating twin-screw straight-line stopping.',
              '1-click `3D Sea-Trial Replay` in the Central 3D Viewport showing the propeller visibly coasting down, '
              'reversing spin direction astern, and bringing the hull dead in the water.'],
  'read': '- Switch **`Prime-Mover Reversal Mode`** between `Direct-Drive 2-Stroke Diesel`, `Diesel-Electric VFD`, and '
          '`CPP Blade-Pitch Slew` to quantify how machinery selection shortens stopping track reach.\n'
          '- Click **`▶ 3D Replay Crash-Stop`** to watch the shaft slow, stop, and reverse spin direction live in the '
          'Central 3D Viewport.',
  'where': 'Stage 5 (`5 · Ship dynamics` -> `Crash-stop` / `Crash-Stop 4Q` sub-tab).',
  'related': ['s2_fossen_maneuvering', 's2_ilos_autopilot_replay', 'vp_sea_trial_replay'],
  'cards': [{'card': '4-Quadrant Propulsor & Prime-Mover Stopping Terms',
             'rows': [['Advance Angle beta_p = atan2(V_A, 0.7 pi n D)',
                       'Nonsingular 4-Quadrant Angle `[-180 deg, +180 deg]`',
                       'Replaces singular `J = V_A/(n D)` so ahead propulsion (`Q1`), astern crash-braking (`Q2`), '
                       'steady backing (`Q3`), and ahead acceleration from astern (`Q4`) remain smooth through `n = 0`.'],
                      ['2-Stroke Air-Reverse vs. VFD Electric vs. CPP Slew',
                       'Prime-Mover Reversal Dynamics',
                       '2-stroke diesels must coast down against water windmilling torque before starting air reverses '
                       'the shaft; VFD drives brake regeneratively; CPPs slew blade pitch at constant `+n_0` for '
                       'shortest stopping distance.'],
                      ['Track Reach / L <= 15.0 L',
                       'IMO MSC.137(76) Stopping Criterion',
                       'Total curved path length traveled from the Full-Astern telegraph order until surge velocity '
                       'reaches `u = 0` (dead in the water).'],
                      ['Single-Screw Paddle-Wheel Walk (Y_walk, N_walk)',
                       'Astern Transverse Stern Kick & Bow Sheer',
                       'Upper blades sweeping through high-wake stern water pull the stern to port (`Y_walk < 0`) and '
                       'sheer the bow to starboard (`N_walk > 0`); automatically cancelled on twin counter-rotating screws.']]}]},
 {'id': 's2_ilos_autopilot_replay',
  'group': '5 · Dynamics & Seakeeping',
  'title': 'Closed-Loop Fossen ILOS + PID Waypoint Autopilot & Environmental Drift',
  'keys': ['ilos',
           'autopilot',
           'line of sight',
           'waypoint',
           'pid',
           'crab angle',
           'cross-track error',
           'williamson',
           'harbor s-bend',
           'survey grid',
           'ocean current',
           'windage'],
  'what': "Runs a closed-loop guidance, navigation, and control (`GNC`) simulation coupling Thor I. Fossen's Integral "
          'Line-of-Sight (`ILOS`) path-following guidance law with a Nomoto pole-placement `PID` heading & speed '
          'autopilot across multi-waypoint missions (`Harbor S-Bend`, `IMO Williamson MOB Turn`, `Survey Grid`, or '
          '`Custom Waypoints`) under ocean current, Blendermann windage, and wave drift.',
  'why': 'Pure proportional LOS guidance develops a steady cross-track offset whenever a beam current or wind pushes '
         'the hull sideways. Fossen `ILOS` integrates cross-track error (`y_int`) to command the exact steady crab '
         'angle (`beta_crab = atan2(v, u)`) needed to drive steady-state cross-track error to zero while respecting '
         'SOLAS `2.32 deg/s` rudder rate saturation.',
  'outputs': ['Earth-fixed waypoint trajectory `(x_n/L, y_n/L)` overlaid on waypoint gates with RMS & peak cross-track '
              'error `[L, m]`.',
              'Closed-loop time histories of actual vs. commanded heading `psi(t) / psi_d(t)`, rudder deflection '
              '`delta(t)`, cross-track error `y_e(t)/L`, and steady crab angle `beta_crab(t)`.',
              'Synthesized pole-placement `PID` autopilot gains `(K_p, K_d, K_i)` and `ILOS` integral gain `kappa` '
              'bundled directly into exported Python (`FossenVessel6DOF.simulate_waypoint_mission`) scripts.',
              '1-click `3D Sea-Trial Replay` in the Central 3D Viewport with 3D waypoint buoys, wake ribbon, moving '
              'rudder, spinning propeller, and `Ship Chase Cam` / `Bird\'s-Eye` camera modes.'],
  'read': '- Choose a mission preset (`Harbor S-Bend`, `IMO Williamson MOB`, `Autonomous Survey Grid`) or edit '
          '`Custom Waypoints`, adjust `Current [kn, deg]` and `Wind [kn, deg]`, and click **`Run Autopilot`**.\n'
          '- Click **`▶ Play 3D Autopilot Mission`** to fly along the vessel in the Central 3D Viewport.',
  'where': 'Stage 5 (`5 · Ship dynamics` -> `Mission autopilot` / `ILOS Autopilot` sub-tab).',
  'related': ['s2_fossen_maneuvering', 's2_crash_stop_4q', 'vp_sea_trial_replay'],
  'cards': [{'card': 'ILOS Guidance, Pole-Placement PID & Environmental Loads',
             'rows': [['psi_d = pi_p - atan((y_e + kappa * y_int) / Delta)',
                       'Fossen Integral Line-of-Sight (`ILOS`) Law',
                       'Steers toward lookahead distance `Delta` (`~2.6 L`) along active leg `pi_p` while integral '
                       'state `y_int` cancels constant ocean-current and wind sideslip.'],
                      ['Pole-Placement PID (K_p, K_d, K_i)',
                       'Nomoto-Tuned Heading & Surge Speed Control',
                       'Computes `K_p = T omega_n^2 / K` and `K_d = (2 zeta omega_n T - 1) / K` directly from the '
                       'vessel\'s extracted Nomoto `(K, T)` constants, paired with a shaft-RPM surge PI governor.'],
                      ['Cross-Track Error RMS & Crab Angle',
                       'Path-Keeping Precision Metrics',
                       'RMS lateral offset `y_e / L` from the waypoint track and steady sideslip angle `beta_crab` '
                       'held into cross-current/wind.']]}]},
 {'id': 's2_seakeeping_polar_360',
  'group': '5 · Dynamics & Seakeeping',
  'title': 'Salvesen–Tuck–Faltinsen (STF) 6-DOF Motion RAOs & Dual 360° Seakeeping Operability Polar',
  'keys': ['seakeeping',
           'rao',
           'strip theory',
           'salvesen',
           'faltinsen',
           'salvesen-tuck-faltinsen 1970',
           'stf',
           'operability',
           'polar',
           'nordforsk',
           'nordforsk 1987',
           'stanag 4154',
           'nato stanag 4154',
           'msi',
           'slamming',
           'deck wetness',
           'propeller emergence'],
  'what': 'Computes full-scale 6-DOF frequency-domain Motion Response Amplitude Operators (`RAOs`) across all wave '
          'headings (`0 deg - 360 deg`) and ship speeds using `Salvesen–Tuck–Faltinsen (1970)` (`STF`, *Trans. SNAME* '
          '78:250–287: `[-omega_e^2 (M_RB + A(omega_e)) + i omega_e (B(omega_e) + B_visc) + C] xi_hat = F_FK + F_diff`, '
          '`omega_e = |omega - k U cos(beta)|`) forward-speed strip theory on the 41 Lewis conformal-mapping hull '
          'sections, and evaluates `NORDFORSK (1987)`, `NATO STANAG 4154`, and `Offshore/Cruise` seakeeping operability '
          'envelopes across all headings and speeds.',
  'why': 'Calm-water resistance alone cannot certify whether a vessel can maintain speed in rough seas without '
         'excessive roll, bow slamming, foredeck green-water wetness, propeller racing/emergence, or bridge motion '
         'sickness (`MSI %`). Dual `360 deg` polars immediately reveal dangerous beam-sea roll resonance and head-sea '
         'slamming sectors across all speeds and headings.',
  'outputs': ['Overall `360 deg Seakeeping Operability Index [%]` and active design-point RMS motions (`Heave`, `Roll`, '
              '`Pitch`, `Bridge/Bow Vertical & Lateral Accel [g]`, `2h MSI [%]`, `Ochi Slamming [%]`, `Deck Wetness [%]`, '
              '`Propeller Emergence [%]`).',
              'Interactive `Speed x Heading Operability Polar` (`kn` speed rings x `0..360 deg` compass sectors colored '
              'by criterion utilization `%` at active `H_s, T_p`).',
              'Interactive `Limiting H_s x Heading Polar` showing the maximum safe significant wave height `H_s,lim(beta)` '
              'and governing criterion around the `360 deg` compass at design speed `U_0`.',
              '6-DOF Motion RAO curves (`Heave [m/m]`, `Roll [deg/m]`, `Pitch [deg/m]`, `Bow Vertical Accel [g/m]`) vs. '
              'wavelength-to-ship-length ratio `lambda / L` (`0.2 - 3.0`).'],
  'read': '- Select **`NORDFORSK Merchant`**, **`NATO STANAG 4154 Naval`**, or **`NORDFORSK Offshore/Cruise`** to apply '
          'class-standard motion, acceleration, slamming, and `MSI` limits.\n'
          '- Toggle the 360° polar between **`Speed x Heading Operability`** and **`Limiting Hs(Heading)`** to inspect '
          'safe speed/course combinations or maximum operable wave height at every heading.',
  'where': 'Stage 5 (`5 · Ship dynamics` -> `Seakeeping & SHOL` / `360° Seakeeping` sub-tab).',
  'related': ['s2_open_channel_waves', 's2_fossen_maneuvering', 's1_waterline_stability'],
  'cards': [{'card': 'STF 6-DOF Strip Theory & Operability Criteria Terms',
             'rows': [['STF Forward-Speed Heave-Pitch & Ikeda Roll RAOs',
                       'Salvesen–Tuck–Faltinsen (1970) Strip Theory',
                       'Couples 41-station Lewis added mass/radiation damping with forward-speed `U/omega_e` convective '
                       'terms, Smith wave-decay attenuation, transverse beam-sinc diffraction, and Ikeda roll damping.'],
                      ['NORDFORSK / NATO STANAG 4154 / Offshore Presets',
                       'Authoritative Full-Scale Seakeeping Limits',
                       'Enforces Simultaneous ceilings on Roll/Pitch RMS, Bridge & FP Accelerations, ISO 2631 2h Motion '
                       'Sickness Incidence (`MSI %`), Ochi Bow Slamming (`<= 3%`), Deck Wetness (`<= 5%`), and Prop Emergence.'],
                      ['Dual 360-deg Operability Polars',
                       'Speed x Heading Utilization & Limiting H_s(beta)',
                       'Compass-rose polar (`180 deg` Head Seas at top, `90 deg` Stbd Beam right, `0 deg` Following '
                       'bottom) mapping safe green (`<= 80%`), amber (`80-100%`), and red (`> 100%`) operating zones.']]}]},
 {'id': 'vp_sea_trial_replay',
  'group': 'Central 3D Viewport & Opacity',
  'title': 'Central 3D Viewport · Interactive 6-DOF Sea-Trial Replay Arena',
  'keys': ['3d replay',
           'sea-trial replay',
           'chase cam',
           "bird's-eye",
           'wake ribbon',
           'rudder animation',
           'propeller reversal',
           'waypoint buoys',
           'scrubber'],
  'what': 'Transforms the main Central 3D Viewport into a live earth-fixed 6-DOF ocean maneuvering & sea-trial '
          'arena animating any Turning Circle, Kempf Zig-Zag, 4-Quadrant Crash-Stop, or Closed-Loop `ILOS` Autopilot '
          'Waypoint Mission directly with your actual 3D hull and propulsor geometry.',
  'why': '2D `(x, y)` plots alone make it hard to visualize dynamic inward/outward roll heel during tight turns, '
         'propeller shaft coast-down and reverse astern spin during a Crash-Stop, live `+-35 deg` rudder helm activity, '
         'and steady crab angles held into cross-currents.',
  'outputs': ['Continuous time-domain 6-DOF ship pose (`x_n, y_n, z_n, phi, theta, psi`) scaled seamlessly to your 3D hull mesh.',
              'Articulated stern rudder deflecting live by `delta(t)` and spinning 3D rotor reversing direction '
              'proportionally to `n(t)` during Crash-Stop.',
              'Speed-colored 3D Kelvin wake ribbon trail, numbered 3D waypoint gate buoys, timeline scrubber '
              '(`0.5x / 1x / 4x / 10x`), and `Ship Chase Cam` vs. `Tactical Bird\'s-Eye` camera toggle.'],
  'read': '- Launch from any sub-tab of **`Dynamics & Seakeeping`** via **`▶ 3D Replay`** (`Turn`, `Zig-Zag`, '
          '`Crash-Stop`, or `Autopilot Mission`).\n'
          '- Switch between **`Ship Chase Cam`** and **`Bird\'s-Eye`**, drag the timeline scrubber to inspect any '
          'instant, and click **`Exit 3D Replay`** to return to standard CAD/CFD inspection.',
  'where': 'Central 3D Viewport (when `3D Sea-Trial Replay Mode` is active) & `Dynamics & Seakeeping` panel.',
  'related': ['s2_ilos_autopilot_replay', 's2_crash_stop_4q', 's2_fossen_maneuvering', 'vp_navigation_tools'],
  'cards': [{'card': '3D Sea-Trial Replay Controls & Live Telemetry HUD',
             'rows': [['Play / Pause, Timeline Scrubber & Speed (0.5x..10x)',
                       'Interactive Time-Domain Playback',
                       'Scrub or play through the full 6-DOF maneuver at real-time (`1x`), slow-motion (`0.5x`), or '
                       'accelerated (`4x / 10x`) sea-trial speed.'],
                      ['Ship Chase Cam vs. Tactical Bird\'s-Eye',
                       'Camera Tracking Modes',
                       'Chase Cam follows astern-port of the moving vessel to highlight roll heel, rudder helm, and '
                       'propeller reversal; Bird\'s-Eye frames the entire trajectory and waypoint channel from above.'],
                      ['Exit 3D Replay',
                       'Restore Standard Studio 3D Scene',
                       'Exits Sea-Trial Replay and immediately restores your Tow-Tank domain, VOF contours, and gizmos.']]}]},
 {'id': 's3_cpp_combinator_servo',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'CPP Multi-Mode Combinator, Prime-Mover Envelope, Spindle Torque & Hub-Servo Sizing',
  'keys': ['cpp',
           'combinator',
           'pto',
           'spindle torque',
           'hydraulic servo',
           'hpu',
           'solas 15s',
           'palm bolts',
           'iso 898-1',
           'inter-blade clearance',
           'iso 3046',
           'sfoc',
           'engine load diagram',
           'pitch slew'],
  'what': 'Synthesizes and certifies a complete Controllable-Pitch Propeller (`CPP`) propulsion plant coupling '
          '3D Morino BEM `(K_T(J, Δφ), K_Q(J, Δφ))` off-design pitch aerodynamics, `ISO 3046` 2D prime-mover '
          'Specific Fuel Oil Consumption (`SFOC(N/N_MCR, P_B/P_MCR)`) optimization, prime-mover thermal BMEP & '
          'turbocharger surge boundaries, exact `SO(3)` Rodrigues spindle kinematics, 3D inter-blade passing '
          'clearance across `[-30° .. +25°]`, `SOLAS` 15-second full-astern hydraulic hub servo/HPU sizing, and '
          '`DNV-RU-SHIP Pt.4 Ch.5 / ISO 898-1` metric blade-palm bolt verification.',
  'why': 'Unlike a fixed-pitch screw constrained to a single `P_B ∝ N³` propeller law, a CPP independently schedules '
         'shaft speed `N(V_S)` and blade pitch offset `Δφ(V_S)` across loiter, endurance, cruise, sprint, or towing '
         'modes to track the prime-mover `ISO 3046` minimum-SFOC valley while avoiding low-RPM turbocharger surge '
         'and guaranteeing zero blade-to-blade collision during emergency crash-astern pitch reversal.',
  'outputs': ['6 CPP certification scorecards: `Weighted Fuel Saving vs. Constant-RPM PTO [%]`, `Min 3D Blade-Passing '
              'Clearance [mm]`, `Peak Spindle Torque [kN·m]`, `Hydraulic Servo Cylinder Bore & Pressure [mm / bar]`, '
              '`SOLAS 15 s Astern HPU Power [kW]`, and `ISO 898-1 / DNV Hub-Palm Bolts`.',
              'Interactive **CPP Variable-RPM Combinator vs. Constant-RPM PTO** curves (`V_S [kn]` vs. `RPM`, `Δφ [°]`, '
              '`P_B [kW]`, and `SFOC [g/kWh]`) with clickable mission-mode pills that rotate the 3D rotor live.',
              '**Prime-Mover Engine Load Diagram** plotting `Thermal BMEP Ceiling`, `Turbocharger Surge Limit`, '
              '`Continuous Service Ceiling`, `Cubic Propeller Law`, and optimized mode operating points.',
              '**Spindle Torque & 3D Inter-Blade Clearance vs. Pitch Travel `Δφ`** (`Q_hydro`, `Q_cent`, `Q_fric`, '
              '`Q_total` and `gap(Δφ) [mm]` across `[-30° .. +25°]`) wired directly into Studio 2 `4Q Crash-Stop` '
              'and `ILOS` Autopilot pitch scheduling.'],
  'read': '- Set **`Propulsor Architecture`** to **`CPP`** in Studio 3 Card 1 to unlock the **CPP Combinator, Spindle '
          '& Hub-Servo** controls in the Left Inspector and the **`CPP & Servo`** tab in the Right Analytics Dock.\n'
          '- Choose **`Mission Profile`** (`Naval Combatant: Loiter / ASW / Cruise / Sprint`, `Commercial Multi-Mode`, '
          'or `Offshore / Tug`) and toggle **`Variable-RPM Combinator`** vs. **`Constant-RPM PTO`**.\n'
          '- Click any mission-mode pill on the Combinator chart to preview its exact blade pitch `Δφ` in 3D, and '
          'verify positive 3D passing clearance across zero-pitch (`Δφ = -φ_0.7R`) before running Studio 2 Crash-Stop.',
  'where': '3 · Propulsor 3D -> Left Inspector (`CPP Combinator, Spindle & Hub-Servo`) + Right Dock (`CPP & Servo` tab) '
           '+ 2 · Tow Tank CFD (`Self-Propulsion` & `Dynamics & Seakeeping`).',
  'related': ['s3_operating_point', 's3_class_ice_optimizer', 's2_crash_stop_4q', 's2_ilos_autopilot_replay', 'ws_naval_dtmb5415'],
  'cards': [{'card': 'CPP Combinator, Spindle Kinematics & Hub-Servo Governing Equations',
             'rows': [['min_{N, Δφ} ṁ_fuel = P_B(N, Δφ) · SFOC(N/N_MCR, P_B/P_MCR)',
                       'Constrained Combinator Law (`ISO 3046`)',
                       'Minimizes fuel flow rate subject to exact thrust equilibrium `Z · T_1b(J, Δφ) = R_T/(1 - t)` '
                       'and prime-mover headroom `P_B ≤ (1 - m_eng) min(P_thermal, P_surge)`.'],
                      ['Q_spindle(Δφ) = |Q_hydro(Δφ) + Q_cent(Δφ)| + Q_fric(Δφ)',
                       '3-Component Blade Spindle Torque `[N·m]`',
                       'Combines 3D Morino BEM pressure-center moment `Q_hydro`, 3D Gauss-volume centrifugal twisting '
                       'moment `Q_cent = ∫ (r × ρ_m ω² r_⊥) · e_s dV`, and trunnion bearing friction `Q_fric`.'],
                      ['gap_3D(Δφ) = min_{p ∈ B_0, q ∈ B_1} ‖R(e_s, Δφ) p - R(e_s, Δφ) q‖',
                       '3D Inter-Blade Passing Clearance `[mm]`',
                       'Evaluates exact spatial separation between adjacent blades rotated rigidly about their tilted '
                       'spindle axes across `[-30° .. +25°]`, including flat zero-pitch pass-through `Δφ = -φ_0.7R`.'],
                      ['P_HPU = (p_peak · V_swept) / (t_rev · η_vol · η_HPU)',
                       'SOLAS 15 s Astern Servo & HPU Sizing',
                       'Sizes double-acting internal hub servo cylinder bore `D_piston < 0.76 D_hub`, peak oil '
                       'pressure `[bar]`, yoke stroke, and hydraulic power unit (`HPU`) motor power for `15 s` reversal.'],
                      ['SF_bolt = R_p0.2 / √(σ_axial² + 3 τ_torsion²) ≥ 2.20',
                       'DNV-RU-SHIP Pt.4 Ch.5 / ISO 898-1 Palm Bolts',
                       'Sizes preloaded Class 10.9 / Super-Duplex blade-palm bolts and hardened crash-astern shear '
                       'dowels under combined root bending `M_root` and centrifugal pull `F_cent`.']]}]},
 {'id': 'ws_naval_dtmb5415',
  'group': 'Workspace & TopBar',
  'title': '1-Click Naval Surface Combatant Showcase: DTMB Model 5415 (142 m · Twin Z=5 Stealth CPP)',
  'keys': ['dtmb 5415',
           '5415',
           'naval',
           'surface combatant',
           'destroyer',
           'frigate',
           'sonar dome',
           'stealth cpp',
           'stanag 4154',
           'silent-e',
           'twin screw',
           'showcase'],
  'what': 'Loads a complete, pre-solved `1:1` full-scale **DTMB 5415 Naval Surface Combatant** multi-disciplinary '
          'engineering showcase (`L_WL = 142.0 m`, `B_WL = 19.06 m`, `T = 6.15 m`, `Δ ≈ 8,635 t`, `C_B ≈ 0.506`, '
          '`20.0 kn` sustained cruise at `Fn = 0.276` with `~29.8 kn` Flank Sprint MCR structural sizing) featuring '
          'the canonical bow sonar dome, flared naval forebody, transom stern, Twin `Z = 5` high-skew `Cu3-NAB` '
          'stealth Controllable-Pitch Propellers (`D = 5.14 m`, `D/T = 0.835`, `c_tip/D ≥ 0.28`) vs. pinned Legacy '
          '4-Blade Stock Baseline (`D = 5.14 m`), 4-Mode Naval CPP Combinator & Hub-Servo sizing, `Fossen 6-DOF` + '
          'SOLAS `CPP` 4-Quadrant Crash-Stop, `NATO STANAG 4154` `360°` Seakeeping Polar, and the Unified Master '
          'Naval Engineering Dossier.',
  'why': 'David Taylor Model Basin (`DTMB`) Model 5415 is an `ITTC / NATO AVT` reference surface '
         'combatant hull form. Pairing its high-speed sonar-dome hull hydrodynamics with realistic `D = 5.14 m` '
         '(`17 ft` surface-combatant class, `D/T = 0.835`) Twin `Z = 5` wake-adapted stealth CPPs — structurally '
         'and cavitation-area sized for `~29.8 kn` Flank Sprint MCR while acoustically optimized at `20.0 kn` '
         'Cruise — demonstrates end-to-end naval ship synthesis across resistance, `DNV SILENT-E` URN stealth, '
         'multi-mission gas-turbine/CODAG combinator scheduling, emergency astern stopping, and `STANAG 4154` '
         'helicopter/weapon-system seakeeping operability in one click.',
  'outputs': ['Watertight `1:1` full-scale DTMB 5415 hull (`142.0 m L_WL`, bow sonar dome + transom stern) with '
              'verified upright `GM_T`, large-angle `GZ(φ)` righting-arm curve, and pre-mesh sizing.',
              'Twin `Z = 5`, `D = 5.14 m` (`D/T = 0.835`) high-skew wake-adapted `Cu3-NAB` stealth CPP sized for '
              '`100% Flank Sprint MCR` (`AE/A0 ≈ 0.74`, `t/c_outer ≥ 0.040`) and certified at `20.0 kn` Cruise to '
              '`DNV SILENT-E` underwater radiated noise, realistic Tip-Vortex `CIS`, and `Tet10` Goodman fatigue, '
              'alongside a matched `5.14 m` Legacy 4-Blade Naval Stock propeller for `3D Before vs. After` inspection.',
              '4-mode Naval Combatant CPP Combinator (`Quiet Patrol / Loiter 35%`, `ASW Tow / Endurance 55%`, '
              '`Sustained Cruise 80%`, `Flank Sprint 100%`), prime-mover load envelope, spindle torque, and hub servo.',
              'Full-scale `IMO MSC.137(76)` Turning/Zig-Zag, `CPP` 15 s Pitch-Slew Crash-Stop, `ILOS` Waypoint '
              'Autopilot, `NATO STANAG 4154` `360°` Seakeeping Polar, and Unified Master Naval HTML/PDF Dossier.'],
  'read': '- Open Demos and select the DTMB 5415 naval example. Use Hull & geometry to inspect the hull '
          'and righting-arm curve, then choose Run checks.\n'
          '- Review the twin controllable-pitch propellers under Propulsor and the crash-stop and '
          'seakeeping results under Ship dynamics. Open Reports & studies to inspect the project report.',
  'where': 'Demos → DTMB 5415 or Stage 1 · Hull & geometry (left Stage Rail).',
  'related': ['s3_realistic_system_envelope', 's3_cpp_combinator_servo', 's1_naval_appendages', 's4_coupled_selfprop_spiral', 's5_stanag_shol_twin_mmg', 's3_before_after_3d_comparator', 's5_reports_hub'],
  'cards': [{'card': 'DTMB 5415 Naval Combatant Principal Particulars & Mission Envelope',
             'rows': [['L_WL = 142.0 m · B_WL = 19.06 m · T = 6.15 m',
                       'Canonical ITTC / DTMB 5415 Hull Form',
                       'Slender displacement combatant (`C_B ≈ 0.506`, `C_P ≈ 0.618`, `Δ ≈ 8,635 t` in seawater) '
                       'with sub-surface bow sonar dome and transom stern.'],
                      ['Twin Z = 5 · D = 5.14 m Stealth CPP (`D/T = 0.835`)',
                       'Dual-Point Flank MCR + Acoustic Cruise Certification',
                       'Outward-turning twin high-skew wake-adapted `Cu3-NAB` rotors sized at `~29.8 kn` Flank '
                       'Sprint MCR and certified at `20.0 kn` Cruise to `DNV SILENT-E` URN, `dp_1BPF ≤ 1.8 kPa`, '
                       'and `DNV+ABS` `Tet10` fatigue gates.'],
                      ['4-Mode Naval Combinator + SOLAS 15 s Hub Servo',
                       'Loiter · ASW Tow · Sustained Cruise · Flank Sprint',
                       'Schedules `(RPM, Δφ)` across the naval speed envelope while sizing internal hub servo bore, '
                       'oil pressure, HPU power, and `ISO 898-1` palm bolts.'],
                      ['NATO STANAG 4154 & IMO MSC.137(76) Dynamics',
                       'Full-Scale Combatant Seakeeping & Stopping',
                       'Evaluates `360°` STF seakeeping operability (`Roll ≤ 4.0°`, `Pitch ≤ 1.5°`, `MSI`, slamming) '
                       'and twin-screw `CPP` hydraulic pitch-reversal Crash-Stop.']]}]},
 {'id': 's1_naval_appendages',
  'group': '1 · Hull & Domain Studio',
  'title': 'Stage 1 Naval Appendage Suite: Struts, Shafts, Bilge Keels, Skeg, Twin Rudders & Scale Factor β',
  'keys': ['appendages',
           'struts',
           'v-struts',
           'shafts',
           'bossings',
           'bilge keels',
           'skeg',
           'twin rudders',
           '1+k2',
           'beta',
           'ittc 7.5-02-03-01.4',
           'fin stabilizer',
           'roll damping'],
  'what': 'Configures full-scale and model-scale hull appendages — twin V-struts, exposed propeller shafts, hull '
          'bossings, bilge keels, centerline skeg, twin horn/spade rudders, and active fin stabilizers — computing '
          '`ITTC 7.5-02-03-01.4` appendage resistance `R_app`, equivalent `(1 + k_2)` form factor, propeller-plane '
          'wake shadows, and Ikeda/Himeno roll-damping augmentation.',
  'why': 'On twin-screw naval combatants, patrol vessels, and ferries, exposed shafting, V-struts, twin rudders, '
         'and bilge keels account for `8%–16%` of calm-water resistance, imprint localized axial velocity deficits '
         'onto the Stage 3 propeller disc (governing wake-peak sheet cavitation and `1×BPF` pressure pulses), and '
         'provide essential nonlinear roll damping in beam/quartering seas.',
  'outputs': ['Per-component wetted surface `S_app,i [m²]`, Holtrop–Mennen form factor `(1 + k_2,i)`, and `ITTC-1957` '
              'frictional/viscous drag contribution.',
              'Scale-extrapolated full-scale appendage resistance coefficient `C_AppS = (1 - β) · C_AppM` per '
              '`ITTC 7.5-02-03-01.4` (`β ∈ [0.60, 1.00]`, default `0.75` when scaling from model tests).',
              'Angular V-strut and inclined-shaft wake shadow perturbations injected into Stage 3 wake-adapted '
              'blade synthesis (`360°` unsteady Morino BEM & cavitation audit).',
              'Passive bilge-keel vortex roll damping (`Ikeda/Himeno`) and optional active fin-stabilizer roll '
              'reduction propagated directly into Stage 5 `6-DOF` maneuvering & `STANAG 4154` seakeeping.'],
  'read': '- Enable **`Naval Appendage Suite`** in Stage 1 (`1 · Hull`) for twin-screw combatants, OSVs, and Ro-Pax '
          'vessels.\n'
          '- Toggle **`Twin V-Struts`**, **`Exposed Shafts`**, **`Bilge Keels`**, and **`Twin Rudders`** to match '
          'your stern arrangement; keep **`ITTC β = 0.75`** for `1:λ` model-to-ship extrapolation (`β = 1.0` applies '
          'unreduced full-scale Reynolds skin friction directly).\n'
          '- Enable **`Active Fin Stabilizer`** when evaluating warship weapon/helicopter `SHOL` roll limits in Stage 5.',
  'where': 'Stage 1 · Hull Left Inspector (`Naval Appendages & Roll Damping` Card) & Unified Master Dossier Section 2.',
  'related': ['s1_hull_cad', 's1_scale_regime', 's4_coupled_selfprop_spiral', 's5_stanag_shol_twin_mmg'],
  'cards': [{'card': 'Naval Appendage Resistance, Wake Shadow & Roll-Damping Parameters',
             'rows': [['Twin V-Struts & Exposed Shafts',
                       '1 + k_2 ≈ 1.85–2.80 + Stern Wake Shadows',
                       'Adds wetted area and viscous drag of twin shaft brackets and inclined shafts while superimposing '
                       'circumferential strut wake deficits on the Stage 3 propeller plane.'],
                      ['Bilge Keels (`L_BK / L_WL`, `b_BK / B`)',
                       '1 + k_2 ≈ 1.40 + Ikeda Vortex Roll Damping',
                       'Minimal calm-water frictional penalty (`1%–3%`) in exchange for `35%–55%` higher nonlinear '
                       'roll damping `K_|p|p` near roll resonance.'],
                      ['Twin Rudders & Centerline Skeg',
                       '1 + k_2 ≈ 1.65–2.20 + Course Stability `C\'`',
                       'Accounts for twin rudder profile drag in propeller race and skeg lateral area stabilizing '
                       'Stage 5 yaw-sway derivatives `Y_v\'` and `N_r\'`.'],
                      ['ITTC Scale Factor β (`0.60 – 1.00`)',
                       'ITTC 7.5-02-03-01.4 Model-to-Ship Scaling',
                       'Corrects excessive laminar/transitional appendage drag on small tow-tank models via '
                       '`C_AppS = (1 - β) C_AppM` (`β = 0.75` standard ITTC naval value).'],
                      ['Active Fin Stabilizer',
                       'Closed-Loop Roll-Rate Damping Augmentation',
                       'Models retractable midship fin lift damping at forward speed (`Fn > 0.12`) for Stage 5 '
                       '`STANAG 4154` and `SHOL` flight-deck operability envelopes.']]}]},
 {'id': 's4_coupled_selfprop_spiral',
  'group': '4 · Self-Propulsion & Spiral',
  'title': 'Stage 4 Coupled Self-Propulsion, 2-Pass Design Spiral & Provenance Tier DAG',
  'keys': ['self-propulsion',
           'design spiral',
           'two-pass',
           '2-pass',
           'calm trial',
           'sea margin',
           'provenance',
           'staleness',
           'fidelity tier',
           't1',
           't2',
           't3',
           'ittc 1978',
           'thrust deduction'],
  'what': 'Executes Stage 4 coupled behind-hull ship–propulsor equilibrium and the **1-Click Closed-Loop 2-Pass '
          'Design Spiral** (`Stage 2 Towed Resistance & 3-Comp Wake → Stage 3 Calm-Trial Wake-Adapted Blade Synthesis '
          '→ Stage 4 Coupled Self-Propulsion & Pitch/RPM Convergence Gate`), governed by deterministic Stage 1–6 '
          'input-hash provenance (`T1 / T2 / T3`) and Option-3 architectural extensibility provisions.',
  'why': 'Standard `ITTC 7.5-02-03-01.4` (`1978/2021`) propulsion prediction strictly separates **Calm-Water Trial '
         'Synthesis** (`T_trial = (R_TS + R_app - F_D) / (N_p (1 - t))`, setting hydrodynamic pitch `P/D`) from '
         '**Sea-Margin Service Envelope** (`(1 + SM) · R_TS`, checking MCR torque, heavy-running cavitation, and '
         'root fatigue). Baking sea margin into primary pitch synthesis over-pitches the rotor; closing the 2-pass '
         'loop ensures thrust deduction `t` and shaft speed `n` converge self-consistently (`|Δt| ≤ 0.01`, `|Δn/n| ≤ 0.5%`).',
  'outputs': ['Converged 2-pass equilibrium report (`state.spiral`): Pass-1 vs. Pass-2 thrust deduction `t`, effective '
              'wake `w_T`, shaft speed `RPM`, pitch ratio `P/D_0.7R`, Calm-Trial `P_D [kW]`, and Sea-Margin `P_B [kW]`.',
              'Dual-condition `BladeDesignSpec`: `conditions[0]` (`calm_trial`, weight `0.70`) for primary wake-adapted '
              'circulation & pitch + `conditions[1]` (`sea_margin_service`, weight `0.30`) for heavy-weather MCR checks.',
              'Deterministic 6-Stage Provenance & Staleness DAG (`state.provenance`): `T1_EMPIRICAL`, `T2_PANEL_BEM`, '
              'and `T3_RANS_CERTIFIED` badges plus automatic `STALE` flags whenever upstream draught, appendages, '
              'speed, or blade geometry change.',
              'Project-scoped Parametric Studies & Simulation Run Ledger isolated strictly to the active vessel '
              'workspace (zero cross-project hull contamination).'],
  'read': '- After configuring Hull & Appendages (Stage 1), Resistance (Stage 2), and Propulsor specs (Stage 3), open '
          '**Stage 4 · Self-Prop** and click **`Run 2-Pass Ship–Propulsor Spiral`**.\n'
          '- Verify the TopBar provenance pills show green/cyan `T2`/`T3` tiers with `0` stale stages and check '
          '`|Δt| ≤ 0.010` in the Spiral Convergence table before exporting Stage 6 Dossiers.',
  'where': 'Stage 4 · Self-Prop Left/Right Panes, TopBar Stage Provenance Strip, & Unified Master Dossier Section 1.',
  'related': ['s2_selfprop_sweep', 's3_operating_point', 's3_wake_vs_openwater', 's4_active_study', 's5_reports_hub'],
  'cards': [{'card': 'ITTC 2-Pass Spiral, Calm-Trial Separation & Provenance Tiers',
             'rows': [['Calm-Water Trial (`conditions[0]`) vs. Sea-Margin (`conditions[1]`)',
                       'ITTC 7.5-02-03-01.4 Powering Split',
                       'Synthesizes hydrodynamic blade pitch at the `0%` margin Calm-Water Trial point while auditing '
                       'cavitation, engine MCR torque, and `Tet10` root stress at `(1 + Sea Margin)`.'],
                      ['1-Click 2-Pass Ship–Propulsor Spiral',
                       '|Δt| ≤ 0.010 & |Δn / n| ≤ 0.50% Gate',
                       'Chains Stage 2 towed resistance/wake → Stage 3 wake-adapted BEM synthesis → Stage 4 coupled '
                       'behind-hull thrust-deduction update and pitch/RPM trim until converged.'],
                      ['T1 / T2 / T3 Provenance & Staleness DAG',
                       'SHA-256 Input Hash Causal Tracking',
                       'Tracks `hull_hash → towed_cfd_hash → blade_hash → selfprop_hash → dynamics_hash`; marks '
                       'downstream stages `STALE` immediately if an upstream input is edited.'],
                      ['Option-3 Architectural Seams',
                       'Research-Grade Solver Plug-In Readiness',
                       'Exposes clean solver interfaces for Iterative Free-Wake Vortex-Sheet Relaxation, Coupled '
                       'Hull–Propeller BEM Acoustic Scattering, Added-Mass Wetted FSI, and Cummins Memory Kernels.']]}]},
 {'id': 's5_stanag_shol_twin_mmg',
  'group': '5 · Dynamics & Seakeeping',
  'title': 'Stage 5 3D Double-Body Added Mass, Twin-Screw MMG Asymmetry, NATO STANAG 4154 & Helicopter SHOL Polar',
  'keys': ['stanag 4154',
           'shol',
           'helicopter',
           'flight deck',
           'mii',
           'slams per hour',
           'double body',
           'frank close-fit',
           'twin differential thrust',
           'rudder jam',
           'mmg',
           'cummins'],
  'what': 'Upgrades Stage 5 (`5 · Dynamics`) with 3D zero-frequency double-body boundary-element rigid-body added mass '
          '`M_A(0)`, 2D Frank close-fit + `2.5D` forward-speed radiation strips `A_ij(ω), B_ij(ω)`, asymmetric '
          'twin-screw `MMG` differential-RPM & rudder-jam casualty maneuvering, `NATO STANAG 4154 Ed. 3` hourly event '
          'rates (`slams/h`, `wetnesses/h`, `MII/min`), and `360°` Flight-Deck Helicopter `SHOL` operability polars.',
  'why': 'Naval combatants and offshore vessels require distinct zero-frequency maneuvering inertia `M_A(0)` vs. '
         'wave-frequency radiation `A(ω)`, split port/starboard propeller-rudder force vectors `(X_P,p, X_P,s, N_diff)` '
         'for shaft-casualty/harbor-twist trials, and `STANAG 4154 Ed. 3` / `SHOL` flight-deck limits (`pitch ≤ 3°`, '
         '`roll ≤ 4°`, `heave vel ≤ 1.0 m/s`, `lat acc ≤ 0.15 g`) at the aft helideck coordinates `(x_h, y_h, z_h)`.',
  'outputs': ['3D Double-Body Potential-Flow zero-frequency added-mass matrix `M_A(0)` (`surge X_u_dot`, `sway Y_v_dot`, '
              '`yaw N_r_dot`, `roll K_p_dot`) paired with 2D Frank close-fit wave-frequency strip hydrodynamics.',
              'Twin-screw `MMG` differential shaft speed (`twin_diff_rpm_pct ∈ [-100%, +100%]`) and single-rudder jam '
              '(`rudder_jam_deg ∈ [-35°, +35°]`) yaw-moment & turning-circle response.',
              '`NATO STANAG 4154 Ed. 3` hourly slamming rate (`≤ 20 / h`), deck-wetness rate (`≤ 30 / h`), and '
              'Motion-Induced Interruption (`MII / min`) crew postural stability index at bridge and flight deck.',
              '`360°` Flight-Deck Helicopter `SHOL` (`Ship–Helicopter Operating Limits`) limiting wave-height polar '
              '`H_s,lim(β)` and operability percentage across headings `0°–360°`.'],
  'read': '- Open **Stage 5 · Dynamics** (`Ctrl+5`) and switch the polar selector between **`Hull Mission Operability '
          '(NORDFORSK / STANAG 4154)`** and **`Flight-Deck Helicopter SHOL Polar`**.\n'
          '- Adjust **`Twin Diff RPM [%]`** or **`Rudder Jam [deg]`** on Twin-Screw hulls (such as DTMB 5415) to '
          'verify asymmetric propulsion steering authority and casualty recovery.',
  'where': 'Stage 5 · Dynamics Left Inspector & Right Polar/Trajectory Analytics + Unified Master Dossier Section 6.',
  'related': ['s2_fossen_maneuvering', 's2_seakeeping_polar_360', 's2_crash_stop_4q', 's2_ilos_autopilot_replay', 'ws_naval_dtmb5415'],
  'cards': [{'card': 'Stage 5 Naval Maneuvering, STANAG 4154 Ed. 3 & Flight-Deck SHOL Controls',
             'rows': [['3D Double-Body M_A(0) + Frank Close-Fit Strips',
                       'Separated Maneuvering vs. Wave Radiation',
                       'Solves zero-frequency Neumann double-body panels on the wetted hull for `M_A(0)` while '
                       'retaining frequency-dependent 2D source/conformal strip damping `B_ij(ω)` for seakeeping.'],
                      ['Twin Differential RPM [%] & Rudder Jam [°]',
                       'Split Port/Starboard MMG Force Coupling',
                       'Evaluates yaw moment `N_diff = (T_port - T_stbd) · y_p` and asymmetric propeller-race '
                       'inflow onto twin rudders during split-throttle turns or steering-gear jam casualties.'],
                      ['NATO STANAG 4154 Ed. 3 Rates (`slams/h`, `MII/min`)',
                       'Ochi Up-Crossing & Graham MII Postural Model',
                       'Converts spectral relative bow velocity/motion variances and lateral effective gravity into '
                       'certified naval hourly slam/wetness counts and Motion-Induced Interruptions per minute.'],
                      ['Flight-Deck Helicopter SHOL 360° Polar',
                       'Helideck `(x_h, y_h, z_h)` Launch/Recovery Limits',
                       'Transfers 6-DOF ship RAOs to the aft flight-deck touchdown point (`Pitch ≤ 3.0°`, `Roll ≤ 4.0°`, '
                       '`Vertical Vel ≤ 1.0 m/s`, `Lateral Accel ≤ 0.15 g`) across `0°–360°` wave headings.']]}]},
 {'id': 's3_realistic_system_envelope',
  'group': '3 · Propulsor 3D & CAD',
  'title': 'Universal Realistic Propulsion System Envelope: 7-Archetype Classifier & Dual-Point MCR Sizing',
  'keys': ['realistic envelope',
           'vessel archetype',
           'naval combatant',
           'flank sprint',
           'mcr sizing',
           'dual-point',
           'd/t',
           'tip clearance',
           'burrill',
           'keller',
           'ae/a0',
           'outer thickness floor',
           'tip-vortex cis',
           'chesnakas-jessup',
           'bosschers',
           'mccormick'],
  'what': 'Automatically classifies **any** imported hull geometry and mission regime (`L_WL`, `B_WL`, `T`, `C_B`, '
          '`C_P`, `L/B`, `B/T`, `Fn`, transom immersion, bow sonar dome / bulb, shaft arrangement, nozzle/bollard '
          'mode, ice class, and `URN` notation) into one of **7 first-principles vessel propulsion archetypes** — '
          'enforcing shipyard diameter-to-draught (`D/T`) & stern/keel clearance laws, **100% MCR structural & '
          'expanded-area (`AE/A0`) sizing** alongside **Cruise / Service hydrodynamic & acoustic optimization**, '
          'foundry/shock outer foil thickness floors (`t/c` across `0.85R–0.995R`), and viscous Tip-Vortex '
          'Cavitation Inception Speed (`CIS`) physics.',
  'why': 'Designing a marine propulsor solely at a single calm-water cruise speed produces unphysical engineering '
         'failure modes: on naval combatants (`20 kn` Cruise vs. `~30 kn` Flank Sprint) or tugs (`Transit` vs. '
         '`J = 0` Bollard), blade area `AE/A0`, `DNV/ABS/LR` root scantlings, `Tet10` solid stresses, CPP hub servo, '
         'and palm bolts would be severely undersized for `100% MCR`, while oversized `D/T` starves stern-counter '
         'tip clearance (`c_tip/D < 0.28`) and triggers excessive `1×BPF` pressure pulses and premature cavitation.',
  'outputs': ['Automatic **7-Archetype Detection Badge & Engineering Summary** (`Naval Combatant`, `Naval OPV / '
              'Survey`, `Merchant Slow-Speed Full-Block`, `Merchant Fast Fine-Form`, `Tug / Offshore Workboat`, '
              '`Ice / Polar Class`, or `Subsurface / Pumpjet`) with manual override or `Manual Strict` bypass.',
              'Dual-Point **100% MCR Structural & Cavitation-Area Point** (`V_MCR`, `P_MCR`, `N_MCR`, `T_MCR`, '
              '`AE/A0_min`) vs. **Cruise / Service Acoustic & Wake-Adaptation Point** (`V_cruise`, `P_D`, `N_cruise`, '
              '`dp_1BPF`, `URN` margin) reported side-by-side in Stage 3 and the Unified Master Dossier.',
              'Enforced shipyard diameter envelope `D/T`, stern-counter tip clearance `c_tip/D`, keel grounding '
              'clearance, and foundry/shock outer foil thickness floor `t/c_min(0.85R–0.995R)`.',
              'Physically realistic **Tip-Vortex `CIS` [kn]** combining azimuthal peak `|dΓ(r,θ)/dr|_tip`, '
              'inclined-shaft + wake-harmonic crossflow `Δα_tip(θ)`, Chesnakas–Jessup / Bosschers viscous core '
              'suction, and McCormick `Re^0.35` boundary-layer scaling.'],
  'read': '- Keep **`Realistic Propulsion System Envelope`** set to **`Auto-Adapt from Hull & Mission Regime`** '
          '(default) in Stage 3 (`3 · Propulsor`) so diameter `D/T`, blade count `Z`, `100% MCR` `AE/A0` & '
          'scantlings, and outer foil `t/c` floors adapt automatically to any hull you load.\n'
          '- In **Expert Mode**, select a specific vessel archetype to force a particular shipyard rule set, or '
          'choose **`Manual Strict (User Inputs Only)`** when reproducing an unconstrained academic open-water test '
          '(model-scale propellers with `D < 0.50 m` automatically preserve their exact benchmark diameter).',
  'where': 'Stage 3 · Propulsor Left Inspector (`Realistic Propulsion System Envelope` card & live diagnostic banner) '
           '+ Unified Master Engineering Dossier Section 4.',
  'related': ['s3_operating_point', 's3_class_ice_optimizer', 's3_cpp_combinator_servo', 'ws_naval_dtmb5415', 's4_coupled_selfprop_spiral'],
  'cards': [{'card': '7 Universal Vessel Propulsion Archetypes & Governing Shipyard Envelopes',
             'rows': [['Naval Combatant (`L/B ≥ 6.8, C_B ≤ 0.56`)',
                       'Flank Sprint MCR + Stealth Cruise Dual-Point',
                       'Infers `V_flank = max(V_S, 0.41√(g L_WL))` (`~29.8 kn` on `142 m`) to size `Z = 5`, Burrill '
                       '`AE/A0 ∈ [0.72, 0.78]`, `DNV/ABS` scantlings, `Tet10` FEM, CPP servo & bolts at `100% Flank '
                       'MCR` (`t/c_outer ≥ 0.040`), while enforcing `D/T ∈ [0.78, 0.85]` (`0.835 T`), `c_tip/D ≥ 0.28`, '
                       'and certifying `dp_1BPF ≤ 1.8 kPa` + `DNV SILENT-E` URN at quiet Cruise.'],
                      ['Naval OPV / Survey (`0.50 ≤ C_B ≤ 0.62`, `ICES 209 / SILENT-R`)',
                       'Pursuit MCR + Quiet Patrol / Survey',
                       'Enforces `D/T ∈ [0.74, 0.82]`, `c_tip/D ≥ 0.26`, `AE/A0 ∈ [0.60, 0.70]` and `t/c_outer ≥ 0.038` '
                       'at Pursuit MCR with radiated-noise & Tip-Vortex `CIS` optimization at survey speed.'],
                      ['Merchant Slow-Full (`C_B ≥ 0.73, Fn ≤ 0.20`) & Fast-Fine (`0.58 ≤ C_B < 0.73`)',
                       '100% SMCR Sea/Engine Margin + Grounding & Pulse Gates',
                       'Slow-speed tankers/bulkers enforce `D/T ∈ [0.62, 0.71]` (`+0.04 D` above baseline, `Z = 4–5`, '
                       '`AE/A0 = 0.46–0.58`, `t/c_outer ≥ 0.035`); fast container/LNG/Ro-Pax enforce `D/T ∈ [0.65, 0.76]`, '
                       '`Z = 5–6`, `AE/A0 = 0.68–0.86`, `t/c_outer ≥ 0.036`, and `dp_1BPF ≤ 1.8 kPa` at `100% SMCR`.'],
                      ['Tug / Workboat, Ice / Polar (`IC..IA Super`) & Subsurface Pumpjet',
                       'Bollard `J = 0`, Ice-Torque Pyramid & Rotor-Stator Solidity',
                       'Tugs size `AE/A0 = 0.65–0.80` & Kaplan wide tips (`t/c_tip ≥ 0.045`) at `J = 0` `100% MCR` '
                       '+ Free-Running Transit; Ice ships cap skew `≤ 20°` with `t/c_0.9R ≥ 0.052` & `t_tip/D ≥ 0.009`; '
                       'Pumpjets enforce high-solidity `Z = 5–7`, `AE/A0 = 0.72–0.88`, and immersion-head `CIS`.'],
                      ['Chesnakas–Jessup / Bosschers + McCormick `Re^0.35` Tip-Vortex CIS',
                       'Azimuthal Wake + Shaft-Inclination Vortex-Core Inception',
                       'Couples peak azimuthal circulation gradient `|dΓ(r,θ)/dr|_tip` and inclined-shaft crossflow '
                       '`Δα_tip(θ)` with viscous vortex-core radius scaling so Tip-Vortex `CIS` realistically governs '
                       'quiet twin-screw inception (`~20–23 kn` wake-adapted vs. `~13–16 kn` unadapted stock).']]}]}]


_CATALOG_CACHE: Optional[Dict[str, Any]] = None


def _autopilot_wave1_topics() -> List[Dict[str, Any]]:
    return [
        {
            "id": "ws_closed_loop_autopilot",
            "group": "Workspace & TopBar",
            "title": "1-Click Closed-Loop Auto-Design Best System (Stage 1 → 6 Autonomous Synthesis)",
            "keys": ["auto-design", "auto-synthesize", "closed-loop", "autonomous", "stage 1 to 6", "best system"],
            "what": (
                "Executes a deterministic closed-loop naval architectural and propulsor synthesis across Stages 1 through 6 "
                "from any raw hull CAD file: automatic CAD unit/axis/topology normalization, regime-adaptive resistance, "
                "discrete propulsor architecture tournament (1–4 shafts, FPP/CPP, Open/Kort 19A/37/Pumpjet/Waterjet, "
                "Z=3–7, joint (RPM, D), ESDs), iterative self-propulsion wake re-convergence, closed-loop IMO/STANAG "
                "dynamics remediation, and hash-verified Unified Master Dossier export."
            ),
            "why": (
                "Eliminates manual multi-tab trial-and-error and open-loop mismatches: if downstream self-propulsion shifts "
                "effective wake w_T or shaft speed RPM, or if IMO MSC.137(76) / NATO STANAG 4154 gates require larger "
                "rudder area, faster CPP astern slew, or roll appendages, the controller automatically loops back and "
                "re-certifies upstream powering."
            ),
            "outputs": [
                "Stage-by-stage engineering convergence log (Stage 1 → Stage 6) with pre/post KPI verification.",
                "Certified global-optimum propulsor & appendage configuration across 1–4 shafts and 5 hull regimes.",
                "Synchronized hash-verified Unified Master Engineering Dossier (HTML + PDF) with zero stale stages.",
            ],
            "read": (
                "- Load any raw .step, .iges, .stl, or .obj hull in Stage 1 and click Auto-Design Best System in the TopBar or Stage 1 Inspector.\n"
                "- Lock individual parameters (speed, draught, shaft count, or diameter) beforehand when designing against fixed shipyard contract constraints."
            ),
            "where": "TopBar (Auto-Design Best System) and Stage 1 · Hull & Domain.",
            "related": ["s1_auto_inferred_cad_envelope", "s3_architecture_tournament_upgrade", "s4_coupled_selfprop_spiral", "s5_closed_loop_remediation"],
            "cards": [
                {
                    "card": "Closed-Loop Stage 1 → 6 Autonomous Synthesis Pipeline",
                    "rows": [
                        [
                            "Stages 1–2 · CAD Normalization & Multi-Regime Drag",
                            "Units, Axes, Topology & 5-Regime Physics",
                            "Normalizes raw CAD units/axes/centerline and evaluates displacement, multihull, planing, barge, bollard, or submerged drag.",
                        ],
                        [
                            "Stages 3–4 · Architecture Tournament & Coupled Spiral",
                            "Discrete System Search + Iterative Re-Synthesis",
                            "Ranks 1–4 shafts, FPP/CPP, shrouds, Z=3–7, (RPM, D), and ESDs, re-synthesizing Stage 3 if coupled Stage 4 wake shifts > 1.5%.",
                        ],
                        [
                            "Stages 5–6 · IMO/STANAG Auto-Remediation & Master Dossier",
                            "Rudder, CPP Slew & Roll Sizing + Report Sign-Off",
                            "Sizes rudder A_R, CPP reversal time, and bilge keels/fins for IMO MSC.137(76) & STANAG 4154, then builds the Unified Master Dossier.",
                        ],
                    ],
                }
            ],
        },
        {
            "id": "s1_auto_inferred_cad_envelope",
            "group": "1 · Hull & Domain Studio",
            "title": "Stage 1 · Auto-Inferred CAD Orientation, Topology & Operating Envelope Card",
            "keys": ["auto-inferred cad", "units", "mm to m", "up axis", "bow axis", "topology", "catamaran", "planing", "submerged", "bollard"],
            "what": (
                "Inspects raw uploaded hull geometry to automatically detect dimensional units (mm, cm, in, ft, m), "
                "vertical/longitudinal axes (±Z/±Y, bow toward -x), transverse symmetry plane y_sym, vessel topology "
                "(Monohull, Catamaran, Trimaran, SWATH, Barge, Planing, Submerged), design draught T, service speed V_S, "
                "seawater/freshwater properties, and 1:1 vs. 1:λ tow-tank model scale."
            ),
            "why": (
                "Prevents raw CAD unit/axis pitfalls (1000× millimetre scaling errors, stern-first inflow, off-centerline "
                "monohulls mirrored into false catamarans, or superstructure masts distorting 50%-depth waterlines) while "
                "preserving 1-click user override pills."
            ),
            "outputs": [
                "Detected CAD unit scale, up_axis, length_axis, centerline shift dy, and watertightness diagnostics.",
                "Topology & vessel archetype classification (Monohull, Catamaran demihull spacing ±y_demi, Planing, Barge, Submerged).",
                "1-click 1:1 Full-Scale Ship vs. 1:λ Tow-Tank Model ambiguity resolution when 0.5 m ≤ L ≤ 10 m.",
            ],
            "read": (
                "- Review the non-blocking Auto-Inferred CAD & Operating Envelope card immediately after loading a hull.\n"
                "- If your hull measures 1–10 m in raw CAD, use the 1-click pill to confirm whether it is a 1:1 small craft or a 1:λ tow-tank model."
            ),
            "where": "Stage 1 · Hull & Domain Left Inspector (Auto-Inferred CAD & Operating Envelope card).",
            "related": ["s1_hull_cad", "s1_scale_regime", "s1_waterline_stability", "ws_closed_loop_autopilot"],
            "cards": [
                {
                    "card": "Auto-Inferred CAD & Operating Envelope Controls",
                    "rows": [
                        [
                            "Units, Up Axis & Bow Direction",
                            "Automatic Frame Normalization",
                            "Converts mm/cm/in/ft to metres, aligns deck/keel vertical axis to +z, and maps stem/bow to -x inflow.",
                        ],
                        [
                            "Topology & Demihull Detection",
                            "7-Regime Geometric Classifier",
                            "Distinguishes monohulls, split-waterplane multihulls (±y_demi), hard-chine planing hulls, bluff barges, and submerged bodies (A_WP = 0).",
                        ],
                        [
                            "1:1 Boat vs. 1:λ Tow-Tank Model Pill",
                            "Scale-Ambiguity Override",
                            "Switches instantaneously between 1:1 seawater full-scale physics and 1:λ freshwater ITTC-1978/2021 model extrapolation.",
                        ],
                    ],
                }
            ],
        },
        {
            "id": "s3_architecture_tournament_upgrade",
            "group": "3 · Propulsor 3D & CAD",
            "title": "Stage 3 · Ranked Propulsor Architecture Trade-Off Matrix & Minimum System Upgrade",
            "keys": ["architecture tournament", "trade-off matrix", "minimum system upgrade", "1 to 4 shafts", "kort 19a", "kort 37", "pumpjet", "waterjet"],
            "what": (
                "Screens discrete propulsion architectures (1–4 shafts, FPP vs. CPP, Open vs. Kort 19A / 37 / Pumpjet 33 / Waterjet, "
                "wake-adapted blade count Z = 3–7, joint (RPM, D) matching, and PBCF / Pre-Swirl Stator / Twisted Costa Rudder) "
                "and provides a Dual-Track Minimum System Upgrade to Pass recommendation whenever user-locked constraints are physically infeasible."
            ),
            "why": (
                "Continuous blade-section optimization alone cannot rescue an overloaded single-screw disk or a bare open rotor at static bollard; "
                "comparing discrete system architectures side-by-side identifies the global delivered-power minimum that satisfies DNV/ABS 100% MCR "
                "strength, cavitation ERI, ISO 20283-5 hull pulses, and DNV SILENT-E underwater radiated noise."
            ),
            "outputs": [
                "Ranked multi-architecture table (η_D, total P_D [kW], Δp_1BPF [kPa], ERI, URN margin [dB], Tet10 SF, PASS/CHECK).",
                "High-speed Waterjet regime assessment when Fn > 0.70 or V_S > 38 kn.",
                "1-click Minimum System Upgrade to Pass patch whenever locked diameter, RPM, shroud, or shaft count blocks compliance.",
            ],
            "read": (
                "- Inspect the Ranked Propulsor Architecture Trade-Off Matrix in Stage 3 to compare why the winning configuration beat alternatives.\n"
                "- When an amber Minimum System Upgrade to Pass card appears on a locked design, click Apply Upgrade & Re-Synthesize to relax only the governing bottleneck."
            ),
            "where": "Stage 3 · Propulsor (Ranked Propulsor Architecture Trade-Off Matrix & Minimum System Upgrade cards).",
            "related": ["s3_realistic_system_envelope", "s3_operating_point", "s3_foil_skew_nozzle_esd", "ws_closed_loop_autopilot"],
            "cards": [
                {
                    "card": "Architecture Tournament & Dual-Track Constraint Escalation",
                    "rows": [
                        [
                            "Discrete Architecture Matrix (1–4 Shafts · Shrouds · ESDs)",
                            "Multi-Regime System Ranking",
                            "Evaluates shaft count, FPP/CPP, Open / Kort 19A / 37 / Pumpjet, Z = 3–7, (RPM, D), and swirl-recovery ESDs against class gates.",
                        ],
                        [
                            "Minimum System Upgrade to Pass",
                            "Dual-Track Constraint Relaxation",
                            "Preserves buildable geometry under user locks while pre-computing the smallest unlock (D, RPM, shroud, or 1 → 2 shafts) that achieves full compliance.",
                        ],
                    ],
                }
            ],
        },
        {
            "id": "s5_closed_loop_remediation",
            "group": "5 · Dynamics & Seakeeping",
            "title": "Stage 5 · Closed-Loop Maneuvering & Seakeeping Auto-Remediation",
            "keys": ["auto-remediate", "closed-loop remediation", "imo msc.137(76)", "rudder sizing", "cpp slew", "bilge keels", "fin stabilizer"],
            "what": (
                "Automatically sizes minimum-drag rudder area A_R / (L·T) & aspect ratio, CPP crash-stop pitch-slew rate, "
                "non-protruding bilge keels, and active fin-stabilizer damping whenever IMO MSC.137(76) turning/zig-zag/stopping "
                "or NATO STANAG 4154 / NORDFORSK / SHOL seakeeping operability gates require remediation."
            ),
            "why": (
                "Closes the naval architectural loop between hydrodynamic appendages and 6-DOF vessel safety: any appendage "
                "wetted-area increase exceeding 1.5% resistance automatically updates Stage 4 delivered powering so speed, "
                "maneuverability, and seakeeping remain mutually consistent."
            ),
            "outputs": [
                "Before vs. After KPI verification (Tactical Diameter / L, 10/10 Overshoot, Crash-Stop Reach / L, 360° Operability [%]).",
                "Applied rudder, CPP reversal-slew, bilge-keel, and active fin-stabilizer engineering updates.",
                "Recommended safe heavy-weather speed & heading sector envelope (V_opt, β_safe).",
            ],
            "read": (
                "- Click Auto-Remediate & Re-Certify in Stage 5 whenever an IMO MSC.137(76) or STANAG / NORDFORSK gate shows CHECK.\n"
                "- Review the remediation banner to inspect exact appendage updates and any Stage 4 resistance/powering re-sync."
            ),
            "where": "Stage 5 · Dynamics & Seakeeping (Closed-Loop Remediation banner & controls).",
            "related": ["s5_stanag_shol_twin_mmg", "s2_fossen_maneuvering", "s2_crash_stop_4q", "s2_seakeeping_polar_360", "ws_closed_loop_autopilot"],
            "cards": [
                {
                    "card": "Stage 5 Closed-Loop Safety Gate Auto-Remediation",
                    "rows": [
                        [
                            "IMO MSC.137(76) Turning & Zig-Zag Gate",
                            "Minimum-Drag Rudder Sizing",
                            "Optimizes A_R / (L·T), aspect ratio, and high-lift rudder configuration until Advance ≤ 4.5 L, TD ≤ 5.0 L, and 10/10 overshoot pass.",
                        ],
                        [
                            "IMO Full-Astern Crash-Stop Gate",
                            "CPP Pitch-Slew & Astern Schedule",
                            "Tunes cpp_slew_time_s and astern braking torque within hub-servo limits so track reach satisfies IMO MSC.137(76) (including heavy-displacement §5.3.3).",
                        ],
                        [
                            "STANAG 4154 / NORDFORSK / SHOL Operability Gate",
                            "Bilge-Keel, Fin-Stabilizer & Speed/Heading Envelope",
                            "Sizes non-protruding roll-damping appendages and computes safe heavy-weather (V_opt, β) operating sectors.",
                        ],
                    ],
                }
            ],
        },
    ]


def _project_help_topics() -> Dict[str, Dict[str, Any]]:
    """Use the project-only controls in F1 help, search results and related topics."""
    return {
        "ws_topbar_projects": {
            "title": "Projects, offline demos and setup checks",
            "keys": ["project", "demos", "open", "save", "import hull", "run checks", "YAML", "diagnostics"],
            "what": "Open an existing project, import a hull or explore an offline demonstration.",
            "why": "Check units, hull orientation, draft and operating conditions before starting a solver job.",
            "read": (
                "1. Save your work, then choose Demos → Wigley hull or Transom hull. "
                "Choose Import hull to work with your own geometry.\n"
                "2. In Design, select Hull & geometry and choose Run checks. Review the Checks panel.\n"
                "3. In Solve, use Estimate resistance for an empirical estimate. "
                "Run Fluent requires a configured installation and license.\n"
                "4. Select Review to inspect results. Save a separate project before editing a demo."
            ),
            "where": "Project toolbar beside Import hull. Use the Stage Rail (Hull & geometry → Reports & studies) or More tools for Project YAML and System diagnostics.",
            "outputs": [
                "Project archives with setup files and optional results.",
                "Project checks and workstation diagnostics for the current setup.",
            ],
            "cards": [{
                "card": "Project toolbar",
                "rows": [
                    ["Open project / Save project", "Project archive", "Restore a project or save a copy."],
                    ["Demos", "Offline demonstrations", "Load a hull or an example with stored results."],
                    ["Run checks", "Hull & geometry", "Review setup issues before solving."],
                    ["Project YAML", "Project settings", "Inspect the active configuration under More tools."],
                    ["System diagnostics", "Workstation", "Check local dependencies and solver availability."],
                ],
            }],
        },
        "s5_reports_hub": {
            "title": "Reports & studies · Project reports",
            "keys": ["reports", "unified", "build report", "studies", "dossier", "PDF", "HTML"],
            "what": "Review results from the active project together or open a report for one discipline.",
            "why": "A stored report can describe earlier inputs. Check the project, run and operating conditions before export.",
            "read": (
                "1. Select Reports & studies in the model tree. Choose Unified Master Dossier for the project summary.\n"
                "2. Use Build report after changing the project or completing another run. "
                "Review any warnings and missing results before sharing it.\n"
                "3. Choose an available HTML or PDF preview. Use Client Handover Pack to export the files."
            ),
            "where": "Model tree → Reports & studies → Engineering Dossiers.",
            "outputs": ["Project report and individual reports for available results."],
            "related": ["s5_discipline_reports", "s5_export_bundle", "s6_dossier_three_layer_standard"],
            "cards": [{
                "card": "Engineering Dossiers",
                "rows": [
                    ["Unified Master Dossier", "Project summary", "Review the available results across disciplines."],
                    ["Build report", "Refresh", "Generate a report for the active project."],
                    ["HTML / PDF", "Preview", "Inspect the report in an available format."],
                ],
            }],
        },
        "s5_discipline_reports": {
            "title": "Resistance, self-propulsion, propulsor and study reports",
            "keys": ["resistance", "self-propulsion", "propulsor", "MRF", "studies", "CMM", "offsets", "CSV"],
            "what": "Choose a discipline to inspect its results and supporting files.",
            "why": "Check the calculation method, loads and operating conditions for each run before comparing results.",
            "read": (
                "Select a report under Engineering Dossiers. Open Files & Discipline Rebuilds to save "
                "an available file or rebuild its report. If results are missing, return to the source stage."
            ),
            "where": "Reports & studies → Engineering Dossiers.",
            "outputs": [
                "Resistance and self-propulsion reports for completed runs.",
                "Propulsor reports with available blade offsets, inspection tables and open-water curves.",
                "Study summaries, comparison tables and spreadsheets for the selected study.",
            ],
            "cards": [{
                "card": "Discipline reports",
                "rows": [
                    ["Resistance & Self-Prop CFD", "Tow tank", "Inspect resistance, wake and powering results."],
                    ["3D Propulsor & MRF", "Propulsor", "Inspect geometry, operating points and loads."],
                    ["Studies & DB", "Study comparison", "Check inputs and results across runs."],
                ],
            }],
        },
        "s5_export_bundle": {
            "title": "Export project reports to a folder or ZIP",
            "keys": ["export", "folder", "zip", "client handover pack", "save as", "HTML", "PDF"],
            "what": "Save one file or collect the available project reports in a folder or ZIP archive.",
            "why": "Choose a fresh destination and review the exported files to avoid sharing outdated results.",
            "read": (
                "Use Export All Reports to Folder or Export ZIP for a report package. "
                "For a single file, expand Files & Discipline Rebuilds and use Save As. "
                "Save your project separately to retain editable inputs and optional solver results."
            ),
            "where": "Reports & studies → Client Handover Pack.",
            "outputs": ["Selected project files or an archive containing the available reports."],
            "cards": [{
                "card": "Client Handover Pack",
                "rows": [
                    ["Export All Reports to Folder", "Folder", "Choose a destination for the reports."],
                    ["Export ZIP", "Archive", "Collect the available reports in one portable file."],
                    ["Open Folder", "Workspace", "Open the project report directory."],
                    ["Export Interactive HTMLs Only", "HTML", "Save only the available HTML reports."],
                ],
            }],
        },
        "s6_dossier_three_layer_standard": {
            "title": "Navigate report sections and review project checks",
            "what": "Use the section bar above a report to move between its summary, analysis and appendices.",
            "why": "Review input assumptions, solver convergence, mesh quality and unresolved warnings before export.",
            "read": (
                "Open the HTML report and choose a heading in Jump to Section. "
                "For PDF files use the viewer controls. Available sections depend on the selected report."
            ),
            "where": "Reports & studies → report preview → Jump to Section.",
            "related": ["s5_reports_hub", "s5_discipline_reports", "s5_export_bundle"],
        },
    }


def build_help_catalog_static() -> Dict[str, Any]:
    global _CATALOG_CACHE
    if _CATALOG_CACHE is not None:
        return _CATALOG_CACHE

    w1_topics = _autopilot_wave1_topics()
    w1_by_id = {t["id"]: t for t in w1_topics}
    w1_aliases = [
        {**w1_by_id["ws_closed_loop_autopilot"], "id": "ws_autopilot_closed_loop"},
        {**w1_by_id["s1_auto_inferred_cad_envelope"], "id": "s1_auto_setup_card"},
        {**w1_by_id["s3_architecture_tournament_upgrade"], "id": "s3_architecture_tournament"},
        {
            **w1_by_id["s3_architecture_tournament_upgrade"],
            "id": "s3_system_upgrade_advisor",
            "title": "Stage 3 · Minimum System Envelope Upgrade Advisor (Dual-Track Escalation)",
        },
        {**w1_by_id["s5_closed_loop_remediation"], "id": "s5_auto_remediation"},
        {
            "id": "s6_dossier_three_layer_standard",
            "group": "5 · Engineering Reports Hub",
            "title": "Stage 6 · Unabridged Engineering Monographs & Section Jump Navigation",
            "keys": ["jump to section", "executive summary", "technical analysis", "ittc 7.5-03", "verification", "compliance", "monograph", "dossier", "engineering note"],
            "what": (
                "Generates full-length, unabridged naval-architectural and classification monographs in HTML, PDF, and slide formats, "
                "presenting all seven chapters continuously from top to bottom without hiding sections: "
                "Executive Summary (multi-paragraph quantitative synthesis, compliance status cards, power waterfall, and hull profile), "
                "Technical Analysis (un-truncated hydrostatics, IMO IS Code stability, two-phase VOF resistance, ITTC-1978 waterfall, 3-component wake, wake-adapted 3D propulsor stations, 29-band URN, curved Tet10 FEM, 3D Open-Water MRF, and 6x6 Fossen maneuvering/seakeeping/SHOL matrices), "
                "and Verification & Appendices (itemized ITTC 7.5-03 / 7.5-02 matrix, canonical EFD validation, provenance hashes, and deliverables manifest)."
            ),
            "why": (
                "Provides naval architects, classification surveyors, and program managers with complete, un-abbreviated engineering equations, "
                "station-by-station tables, and vector/contour figures in one continuous monograph with instant smooth-scroll chapter navigation."
            ),
            "read": (
                "- Click 'Top / Overview' to scroll to the monograph cover, table of contents, and nomenclature table.\n"
                "- Click '1 · Executive Summary' to jump to the multi-paragraph synthesis, status cards, and power waterfall.\n"
                "- Click '2–6 · Technical Analysis' to jump to the full hydrostatics, CFD, propulsor, MRF, and 6-DOF chapters.\n"
                "- Click '7 · Verification & Appendices' to jump to the itemized ITTC / Classification verification matrix and deliverables inventory."
            ),
            "where": "Stage 6 · Dossiers & Export (and Stage 3 · Propulsor Report tab) -> Jump to Section Bar.",
            "related": ["ws_closed_loop_autopilot", "s5_closed_loop_remediation"],
            "cards": [
                {
                    "card": "Report View Section Filter",
                    "rows": [
                        ["Executive Summary", "Principal Particulars & Key Findings", "Concise active-voice engineering conclusions, domain PASS/WARN status cards, and power waterfall visuals."],
                        ["Technical Analysis", "Hydrodynamics, Propulsor & 6-DOF", "Numbered naval-architectural sections with standalone vector SVG charts, solver contours, and Engineering Notes."],
                        ["Verification & Compliance", "ITTC 7.5-03 / 7.5-02 & Class Matrix", "Itemized verification gates auditing residuals, GCI, wall y+, free-surface capture, scaling, and class rules."],
                    ],
                }
            ],
        },
    ]
    raw_topics = list(_native_topics()) + w1_topics + w1_aliases
    overrides = {} if VALIDATION_WORKSPACE else _project_help_topics()
    clean_topics: List[Dict[str, Any]] = []
    for t in raw_topics:
        if t["id"] in overrides:
            t = {**t, **overrides[t["id"]]}
        cards_clean = []
        for c in t.get("cards") or []:
            rows_clean = [[str(r[0]), str(r[1]), str(r[2])] for r in (c.get("rows") or []) if len(r) >= 3]
            if rows_clean:
                cards_clean.append({"card": str(c.get("card") or t["title"]), "rows": rows_clean})
        inputs_clean = [[str(x[0]), str(x[1]), str(x[2])] for x in (t.get("inputs") or []) if len(x) >= 3]
        outputs_clean = [str(o) for o in (t.get("outputs") or []) if str(o).strip()]
        clean_topics.append(
            {
                "id": str(t["id"]),
                "group": str(t["group"]),
                "raw_group": str(t["group"]),
                "title": str(t["title"]),
                "keys": [str(k) for k in (t.get("keys") or [])],
                "what": str(t.get("what") or ""),
                "why": str(t.get("why") or ""),
                "outputs": outputs_clean,
                "read": str(t.get("read") or ""),
                "where": str(t.get("where") or ""),
                "related": [str(r) for r in (t.get("related") or [])],
                "inputs": inputs_clean,
                "cards": cards_clean,
            }
        )

    rank = {g: i for i, g in enumerate(GROUPS_ORDER)}
    clean_topics.sort(key=lambda x: rank.get(x["group"], 99))

    _CATALOG_CACHE = {
        "groups": list(GROUPS_ORDER),
        "studio_groups": dict(STUDIO_DEFAULT_GROUPS),
        "studio_overview_topic": dict(STUDIO_OVERVIEW_TOPIC),
        "card_topics": dict(CARD_TOPICS),
        "topics": clean_topics,
    }
    return _CATALOG_CACHE


def evaluate_live_requirements(session: Any) -> List[Dict[str, Any]]:
    """Run instantaneous workstation readiness checks matching Studio's runtime requirements."""
    out: List[Dict[str, Any]] = []
    hw = getattr(session, "_hw_cache", None) or session.refresh_hardware_cache()
    base_root = getattr(session, "root", None) or session.prj.base_dir

    out.append(
        {
            "name": "Operating System & Python Runtime",
            "status": "ok",
            "detail": f"{platform.system()} {platform.release()} · Python {sys.version.split()[0]} (64-bit)",
            "fix": None,
        }
    )

    try:
        import psutil  # type: ignore

        ram_gb = psutil.virtual_memory().total / 1e9
        avail_gb = psutil.virtual_memory().available / 1e9
        out.append(
            {
                "name": "System Memory (RAM) & CPU Cores",
                "status": "ok" if ram_gb >= 15.0 else "warn",
                "detail": f"{ram_gb:.1f} GB total ({avail_gb:.1f} GB free) · {hw.get('cpu_count', 4)} logical cores (~{int(ram_gb / 1.3)}M poly-hexcore cells capacity)",
                "fix": None if ram_gb >= 15.0 else "≥ 16–32 GB RAM recommended for Medium/Fine 3D VOF meshes.",
            }
        )
    except Exception:
        out.append(
            {
                "name": "CPU Cores",
                "status": "ok",
                "detail": f"{hw.get('cpu_count', 4)} logical cores detected",
                "fix": None,
            }
        )

    gpu = hw.get("gpu") or {}
    if gpu.get("available"):
        vram_gb = round(float(gpu.get("vram_mib") or 0) / 1024.0, 1)
        out.append(
            {
                "name": "NVIDIA CUDA / RTX GPU Acceleration",
                "status": "ok",
                "detail": f"{gpu.get('name', 'NVIDIA GPU')} ({vram_gb} GB VRAM · ~{max(0.3, round(vram_gb / 4.2, 1))}M DP cells)",
                "fix": None,
            }
        )
    else:
        out.append(
            {
                "name": "NVIDIA CUDA / RTX GPU Acceleration",
                "status": "info",
                "detail": "No CUDA GPU detected — multi-core CPU MPI solver active",
                "fix": "Optional: NVIDIA RTX GPU (≥ 8 GB VRAM) accelerates Fluent VOF & MRF solves.",
            }
        )

    insts = hw.get("ansys_installations") or []
    if insts:
        fl_lbl = hw.get("active_fluent_label") or insts[0].get("fluent_label") or insts[0].get("label") or "Ansys Fluent"
        out.append(
            {
                "name": "Ansys Fluent Solver Discovery",
                "status": "ok",
                "detail": f"{fl_lbl} ({insts[0].get('root_path', '')})",
                "fix": None,
            }
        )
    else:
        out.append(
            {
                "name": "Ansys Fluent Solver Discovery",
                "status": "warn",
                "detail": "Standalone Mode (Hydrostatics + 3D Propulsor + STEP AP242 / IGES 5.3 CAD active; Fluent not found)",
                "fix": "Install Ansys 2024 R2–2027 R1+ or set PYFLUENT_FLUENT_ROOT to run VOF / MRF RANS.",
            }
        )

    lic = os.environ.get("ANSYSLMD_LICENSE_FILE") or os.environ.get("ANSYSLI_SERVERS")
    if lic:
        reach = None
        hp = lic.split(";")[0]
        if "@" in hp:
            port_s, host_s = hp.split("@", 1)
            try:
                with socket.create_connection((host_s, int(port_s)), timeout=1.0):
                    reach = True
            except Exception:
                reach = False
        out.append(
            {
                "name": "Ansys License Server",
                "status": "ok" if reach is not False else "warn",
                "detail": f"{lic}" + ("" if reach is None else (" (reachable)" if reach else " (unreachable)")),
                "fix": None if reach is not False else "Verify Ansys License Manager is running and reachable.",
            }
        )
    else:
        out.append(
            {
                "name": "Ansys License Environment",
                "status": "info",
                "detail": "Using workstation default Ansys Licensing configuration",
                "fix": None,
            }
        )

    wd = session.work_dir()
    try:
        probe_dir = wd if wd.exists() else base_root
        free_gb = shutil.disk_usage(probe_dir).free / 1e9
        out.append(
            {
                "name": "Free Disk Space (Work Folder)",
                "status": "ok" if free_gb >= 20.0 else "warn",
                "detail": f"{free_gb:.1f} GB free at {probe_dir}",
                "fix": None if free_gb >= 20.0 else "Free ≥ 20 GB disk space before running multi-speed VOF solves.",
            }
        )
    except Exception:
        pass

    synced = checks_mod.in_synced_folder(wd)
    if synced:
        out.append(
            {
                "name": "Cloud-Synced Work Folder Check",
                "status": "warn",
                "detail": f"Active work_dir lies inside {synced} ({wd})",
                "fix": f"Pause {synced} sync during Fluent runs or save the project onto a non-synced local SSD path (e.g. C:\\Projects) so .h5 files are not locked.",
            }
        )
    else:
        out.append(
            {
                "name": "Local Un-Synced Work Folder",
                "status": "ok",
                "detail": f"Local path verified ({wd})",
                "fix": None,
            }
        )

    wh_dir = base_root / "wheels"
    wh_cnt = len(list(wh_dir.glob("*.whl"))) if wh_dir.is_dir() else 0
    out.append(
        {
            "name": "Air-Gapped Offline Wheelhouse",
            "status": "ok" if wh_cnt > 20 else "info",
            "detail": f"{wh_cnt} local wheels in ./wheels" if wh_cnt else "Online PyPI mode (no ./wheels folder)",
            "fix": None,
        }
    )
    return out


build_live_requirements = evaluate_live_requirements
