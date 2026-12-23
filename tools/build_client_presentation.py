#!/usr/bin/env python3
"""Build the 12-Slide Executive Keynote Deck (HTML5 + Native 16:9 PPTX) for Adriti Maritime Studio.

Aesthetic: "Luminous Apple-Keynote / Swiss-Minimalist Light" (#FFFFFF / #F8FAFC)
Outputs:
  - docs/Adriti_Maritime_Studio_Naval_Client_Presentation.html
  - docs/Adriti_Maritime_Studio_Naval_Client_Presentation.pptx
  - Latest_v0.37.0_Studio_Packages/Adriti_Maritime_Studio_Naval_Client_Presentation.html
  - Latest_v0.37.0_Studio_Packages/Adriti_Maritime_Studio_Naval_Client_Presentation.pptx
  - Latest_v0.37.0_Studio_Packages/Adriti_Maritime_Studio_Client_Demo_Pack/Adriti_Maritime_Studio_Naval_Client_Presentation.{html,pptx}
"""

from __future__ import annotations

import base64
import html
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
WDB_ROOT = REPO_ROOT.parent
ASSET_DIRS = [
    REPO_ROOT / "docs" / "presentation_assets",
    Path(r"C:\Users\Santhan\.gemini\antigravity\brain\aeae32cf-07d0-4769-80dc-3afb4ac8d9c6"),
]

# Luminous Apple-Keynote / Swiss-Minimalist Light Palette
C_BG_LIGHT = RGBColor(0xFA, 0xFC, 0xFF)       # #FAFCFF luminous canvas
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)          # #FFFFFF pure card surface
C_SLATE_50 = RGBColor(0xF8, 0xFA, 0xFC)       # #F8FAFC subtle surface
C_SLATE_100 = RGBColor(0xF1, 0xF5, 0xF9)      # #F1F5F9 window titlebar / soft shadow
C_SLATE_200 = RGBColor(0xE2, 0xE8, 0xF0)      # #E2E8F0 crisp hairline border
C_SLATE_300 = RGBColor(0xCB, 0xD5, 0xE1)      # #CBD5E1 window frame border

C_INK = RGBColor(0x0F, 0x17, 0x2A)            # #0F172A bold dark-navy headline
C_BODY = RGBColor(0x33, 0x41, 0x55)           # #334155 crisp slate copy
C_SUB = RGBColor(0x47, 0x55, 0x69)            # #475569 subtitle slate
C_MUTED = RGBColor(0x64, 0x74, 0x8B)          # #64748B secondary label
C_FOOTER = RGBColor(0x94, 0xA3, 0xB8)         # #94A3B8 whisper-light footer

# Eyebrow & Accent Colors (Ocean Blue, Sea Emerald, Warm Amber, Soft Rose)
C_PILL_BG = RGBColor(0xE0, 0xF2, 0xFE)        # #E0F2FE
C_PILL_BD = RGBColor(0xBA, 0xE6, 0xFD)        # #BAE6FD
C_PILL_TXT = RGBColor(0x03, 0x69, 0xA1)       # #0369A1

C_BLUE = RGBColor(0x02, 0x84, 0xC7)           # #0284C7 Ocean Blue
C_EMERALD = RGBColor(0x05, 0x96, 0x69)        # #059669 Sea Emerald
C_AMBER = RGBColor(0xD9, 0x77, 0x06)          # #D97706 Warm Amber
C_ROSE = RGBColor(0xE1, 0x1D, 0x48)           # #E11D48 Legacy Pain Rose

C_ROSE_BG = RGBColor(0xFF, 0xF1, 0xF2)        # #FFF1F2
C_ROSE_SUM = RGBColor(0xFF, 0xE4, 0xE6)       # #FFE4E6
C_ROSE_BD = RGBColor(0xFE, 0xCD, 0xD3)        # #FECDD3

C_EM_BG = RGBColor(0xEC, 0xFD, 0xF5)          # #ECFDF5
C_EM_SUM = RGBColor(0xD1, 0xFA, 0xE5)         # #D1FAE5
C_EM_BD = RGBColor(0xA7, 0xF3, 0xD0)          # #A7F3D0

C_AMB_BG = RGBColor(0xFF, 0xFB, 0xEB)         # #FFFBEB
C_AMB_SUM = RGBColor(0xFE, 0xF3, 0xC7)        # #FEF3C7
C_AMB_BD = RGBColor(0xFD, 0xE6, 0x8A)         # #FDE68A

# Subtle macOS/Studio window dots (#FDA4AF, #FCD34D, #6EE7B7)
DOT_ROSE = RGBColor(0xFD, 0xA4, 0xAF)
DOT_GOLD = RGBColor(0xFC, 0xD3, 0x4D)
DOT_MINT = RGBColor(0x6E, 0xE7, 0xB7)

ACCENT_MAP = {
    "cyan": ("#0284C7", C_BLUE, C_PILL_BG),
    "gold": ("#D97706", C_AMBER, C_AMB_SUM),
    "emerald": ("#059669", C_EMERALD, C_EM_BG),
    "coral": ("#E11D48", C_ROSE, C_ROSE_BG),
}

FONT_MAIN = "Segoe UI"


# ==============================================================================
# AUTHORITATIVE 12-SLIDE EXECUTIVE DECK SPECIFICATION
# ==============================================================================
SLIDES: List[Dict[str, Any]] = [
    # SLIDE 1 — HERO COVER
    {
        "num": 1,
        "kind": "hero",
        "eyebrow": "NAVAL & COMMERCIAL SHIP DESIGN PLATFORM",
        "title": "Adriti Maritime Studio",
        "subtitle": "From Bare Hull to Silent Propulsion and Sea Trial — In One Unified Platform.",
        "badges": [
            ("One Unified Platform", "cyan"),
            ("Naval-Grade Physics", "gold"),
            ("100% Air-Gapped", "emerald"),
        ],
        "hero_note": "Shown Live · 142 m Twin-Screw Surface Combatant with Stealth Controllable-Pitch Propulsors",
        "image": "stage3_dtmb5415_propulsor_cpp_rudder_urn.png",
        "window_caption": "Stage 3 · Twin 5-Blade Stealth Propulsor, Rudder & Acoustic Sign-Off",
        "speaker_notes": (
            "Welcome to Adriti Maritime Studio. Traditionally, naval architects and propulsion engineers "
            "stitch together six separate tools to move from hull lines to towing-tank resistance, wake-adapted "
            "propeller synthesis, underwater acoustics, structural scantlings, and maneuvering sea trials. "
            "Adriti unifies that entire workflow inside one clean, air-gapped desktop platform."
        ),
    },
    # SLIDE 2 — THE OLD WAY VS. ADRITI STUDIO
    {
        "num": 2,
        "kind": "contrast",
        "eyebrow": "WHY LEGACY WORKFLOWS SLOW SHIP DESIGN",
        "title": "The Old Way vs. Adriti Studio",
        "subtitle": "Replace fragile file handoffs across six disconnected tools with one live ship model.",
        "legacy_silos": [
            "Hull CAD",
            "CFD Mesher",
            "Propeller Code",
            "Acoustic Tool",
            "Structural FEA",
            "Sea-Trial Scripts",
        ],
        "legacy_summary": "Broken file handoffs. Late cavitation surprises. Weeks lost per design cycle.",
        "adriti_spokes": [
            ("Hull & Appendages", "Instant stability, drag, and appendage wake"),
            ("Stealth Propulsor", "Wake-adapted blades, servo, and acoustics"),
            ("Coupled Powering", "Automatic behind-hull thrust and shaft balance"),
            ("360° Sea Trials", "Turning, crash-stop, and helicopter envelopes"),
        ],
        "adriti_summary": "Change draft or speed once — hull, wake, stealth propeller, strength, and maneuvering update together.",
        "stats": [
            ("6 → 1", "Unified Engineering Platform", "Replaces six disconnected legacy tools", "cyan"),
            ("Weeks → Hours", "Design Spiral Turnaround", "Rapid hull-to-propulsor iteration speed", "gold"),
            ("Zero", "Manual File Handoffs", "Every stage shares one live vessel state", "emerald"),
        ],
        "speaker_notes": (
            "In conventional shipyards and design offices, hull hydrostatics, CFD meshing, propeller design, "
            "acoustic prediction, finite-element checks, and maneuvering simulation sit in separate silos. "
            "Whenever draft or speed changes, engineers export files by hand and risk stale assumptions. "
            "Adriti links all six disciplines to one live digital vessel model."
        ),
    },
    # SLIDE 3 — SIX SEAMLESS STAGES, START TO SIGN-OFF
    {
        "num": 3,
        "kind": "pipeline",
        "eyebrow": "CAUSAL NAVAL ARCHITECTURE PIPELINE",
        "title": "Six Seamless Stages, Start to Sign-Off",
        "subtitle": "Structured in the exact physical sequence naval architects test and certify a ship.",
        "stages": [
            ("01", "Hull & Stability", "Hull CAD, naval appendages, and intact righting arm.", "cyan"),
            ("02", "Resistance & Wake", "Towed drag, dynamic squat, and stern wake capture.", "cyan"),
            ("03", "Propulsor & CPP", "Silent wake-adapted 3D blades, hub servo, and rudder.", "gold"),
            ("04", "Self-Propulsion", "Coupled hull-rotor balance and certified ship powering.", "gold"),
            ("05", "Maneuvering & Seas", "IMO turning, crash-stop, and flight-deck operability.", "emerald"),
            ("06", "Certified Dossiers", "Executive reports, provenance audit, and CNC CAD.", "emerald"),
        ],
        "spiral_title": "CLOSED-LOOP DESIGN SPIRAL  ·  STAGES 02 ⇄ 04",
        "spiral_desc": (
            "Stage 02 stern wake shapes the custom 3D propeller in Stage 03, then Stage 04 automatically "
            "converges behind-hull thrust, shaft speed, and delivered power."
        ),
        "speaker_notes": (
            "The top navigation bar follows the exact international towing-tank sequence: bare hull and "
            "appendages in Stage 1, towed resistance and stern wake in Stage 2, wake-adapted propulsor and "
            "rudder synthesis in Stage 3, coupled behind-hull self-propulsion in Stage 4, maneuvering and "
            "seakeeping in Stage 5, and unified certification dossiers in Stage 6."
        ),
    },
    # SLIDE 4 — INSTANT HULL INTELLIGENCE & MESH PREVIEW
    {
        "num": 4,
        "kind": "feature",
        "eyebrow": "STAGE 01  ·  HULL, APPENDAGES & STABILITY",
        "title": "Instant Hull Intelligence & Mesh Preview",
        "subtitle": "Go from raw hull geometry to verified hydrostatics, naval appendages, and mesh slices in seconds.",
        "image": "stage1_dtmb5415_hull_appendages_gz.png",
        "window_caption": "Stage 1 · 142 m Surface Combatant — Appendages, Stability & 3D Mesh Slices",
        "cards": [
            ("Drop In Any Hull CAD", "Import STEP, IGES, or STL hulls with automatic watertightness and intact stability checks.", "cyan"),
            ("Model Tank or Full-Scale Ship", "Switch seamlessly between towing-tank model scale and full-scale ocean vessel with naval appendages.", "emerald"),
            ("Slice the Mesh Before Solving", "Inspect boundary-layer prisms and refinement zones interactively before launching a single solver core.", "gold"),
        ],
        "speaker_notes": (
            "In Stage 1, engineers drop in any hull solid or mesh. Adriti immediately computes displacement, "
            "sectional area curves, and large-angle righting arms, accounts for twin V-struts, shafts, bilge "
            "keels, rudders, and fin stabilizers, and previews three-dimensional mesh slices prior to solving."
        ),
    },
    # SLIDE 5 — VIRTUAL TOWING TANK & REAL OCEAN WAVES
    {
        "num": 5,
        "kind": "feature",
        "eyebrow": "STAGE 02  ·  RESISTANCE, SQUAT & STERN WAKE",
        "title": "Virtual Towing Tank & Real Ocean Waves",
        "subtitle": "Predict calm-water drag, wave added resistance, and three-dimensional stern inflow with confidence.",
        "image": "stage2_dtmb5415_towed_squat_wake.png",
        "window_caption": "Stage 2 · Virtual Towing Tank — Dynamic Squat, Sea States & Stern Wake Capture",
        "cards": [
            ("Calm Water to Rough Sea States", "Run calm-water sweeps or Beaufort irregular ocean waves with built-in free-motion physical safeguards.", "cyan"),
            ("True High-Speed Squat & Trim", "Capture dynamic running sinkage, bow trim, and wetted-transom behavior across the speed envelope.", "gold"),
            ("Automated GPU Ansys Fluent", "Generate poly-hexcore meshes, stream live convergence, and extract clean stern wake fields automatically.", "emerald"),
        ],
        "speaker_notes": (
            "Stage 2 automates the complete free-surface towing tank in Ansys Fluent. Built-in physical "
            "safeguards release heave and pitch motions in waves, capture high-speed dynamic squat and trim, "
            "and extract three-component stern wake fields ready for propeller design."
        ),
    },
    # SLIDE 6 — SILENT, WAKE-ADAPTED PROPULSORS
    {
        "num": 6,
        "kind": "comparator",
        "eyebrow": "STAGE 03  ·  WAKE-ADAPTED 3D PROPULSOR SYNTHESIS",
        "title": "Silent, Wake-Adapted Propulsors",
        "subtitle": "Compare any existing client blade side-by-side in 3D against a custom wake-adapted upgrade.",
        "kpis": [
            ("−80%", "Hull Vibration", "Balanced tip skew suppresses wake pressure pulses.", "cyan"),
            ("+25%", "Efficiency Gain", "Wake-adapted pitch recovers stern rotational energy.", "gold"),
            ("DNV SILENT-E", "Acoustic Stealth", "Certified underwater radiated noise compliance.", "emerald"),
        ],
        "image": "verified_studio3_comparator_fem_urn.png",
        "window_caption": "Stage 3 · Synchronized 3D Before vs. After Client Propeller Comparator",
        "left_callout": ("BEFORE · Legacy Stock Blade", "Uniform catalog pitch suffers sheet cavitation and high hull pulses."),
        "right_callout": ("AFTER · Adriti Stealth Rotor", "Custom 3D radial pitch, camber, and skew tailored to the ship's wake."),
        "speaker_notes": (
            "Rather than selecting a generic catalog series designed for uniform open water, Stage 3 "
            "synthesizes custom 3D foil sections, radial pitch, balanced skew, and tip unloading directly in "
            "the ship's wake. Clients can also import their existing STEP propeller for an instant 3D comparison."
        ),
    },
    # SLIDE 7 — MULTI-MISSION NAVAL CPP, HUB SERVO & CLASS STRENGTH
    {
        "num": 7,
        "kind": "feature",
        "eyebrow": "STAGE 03  ·  NAVAL CONTROLLABLE-PITCH & CLASS STRENGTH",
        "title": "Multi-Mission Naval CPP, Hub Servo & Class Strength",
        "subtitle": "Co-design quiet patrol loiter, endurance cruise, and flank sprint with full mechanical sign-off.",
        "image": "dtmb5415_studio3_cpp_charts.png",
        "window_caption": "Stage 3 · Twin Stealth CPP — Multi-Mission Combinator, Hub Servo & Class Scantlings",
        "cards": [
            ("Loiter to Flank-Sprint Combinator", "Co-optimize variable-speed pitch schedules across patrol, cruise, and sprint for +31% fuel endurance.", "emerald"),
            ("Hub Servo & Zero Blade Clash", "Size hydraulic servo bore, astern slew power, palm bolts, and blade-passing clearances automatically.", "cyan"),
            ("DNV / ABS / LR & Ice Sign-Off", "Verify root stresses, hydroelastic blade deflection, and wet modal resonance margins in one click.", "gold"),
        ],
        "speaker_notes": (
            "Naval combatants and offshore vessels operate across dramatically different mission profiles. "
            "Adriti co-optimizes controllable-pitch combinator schedules from quiet loiter to flank sprint, "
            "sizes the internal hydraulic hub servo, guarantees zero blade-to-blade clash through astern slew, "
            "and certifies classification society and ice-class structural strength."
        ),
    },
    # SLIDE 8 — CLOSED-LOOP SELF-PROPULSION & DATA PROVENANCE
    {
        "num": 8,
        "kind": "feature",
        "eyebrow": "STAGE 04  ·  COUPLED SELF-PROPULSION & PROVENANCE",
        "title": "Closed-Loop Self-Propulsion & Data Provenance",
        "subtitle": "Certify true behind-hull shaft power, sea margins, and regulatory ratings with full audit traceability.",
        "image": "stage4_dtmb5415_selfprop_spiral_provenance.png",
        "window_caption": "Stage 4 · Coupled Self-Propulsion — Two-Pass Design Spiral & Provenance Badges",
        "cards": [
            ("True Behind-Hull Equilibrium", "Couple the custom 3D propeller directly into the hull wake to solve exact shaft speed.", "cyan"),
            ("One-Click Two-Pass Convergence", "Automate the complete resistance-to-propulsor design spiral and separate calm trial from sea-margin power.", "gold"),
            ("Verified Fidelity Badges Everywhere", "Every metric carries live Tier 1–3 solver badges and automatic upstream change alerts.", "emerald"),
        ],
        "speaker_notes": (
            "Delivered shaft power and IMO regulatory ratings are signed off in Stage 4, once hull and "
            "propeller reach true behind-hull thrust and torque equilibrium. One click converges the two-pass "
            "design spiral, separates calm-water trial power from service sea margins, and tracks data provenance."
        ),
    },
    # SLIDE 9 — EMERGENCY CRASH-STOP & AUTONOMOUS 3D SEA TRIALS
    {
        "num": 9,
        "kind": "feature",
        "eyebrow": "STAGE 05  ·  MANEUVERING, CRASH-STOP & SURVIVABILITY",
        "title": "Emergency Crash-Stop & Autonomous 3D Sea Trials",
        "subtitle": "Validate IMO turning circles, full-astern stopping reach, and damaged-rudder steering early in design.",
        "image": "dtmb5415_studio2_cpp_crashstop_replay.png",
        "window_caption": "Stage 5 · Six-Degree-of-Freedom Sea-Trial Arena — Full-Astern CPP Crash-Stop Replay",
        "cards": [
            ("IMO Turning & Full-Astern Stopping", "Simulate 35° turning circles, Kempf zig-zags, and four-quadrant crash-stop braking tracks instantly.", "gold"),
            ("Twin-Screw Rudder-Jam Survivability", "Prove mission recovery under jammed rudders using asymmetric twin-shaft differential thrust steering.", "emerald"),
            ("Interactive 3D Mission Replay", "Fly chase and bird's-eye cameras over animated turning, stopping, and cross-wind waypoint tracks.", "cyan"),
        ],
        "speaker_notes": (
            "Stage 5 evaluates IMO turning, zig-zag overshoot, and full-astern crash-stop head reach with "
            "live controllable-pitch reversal, verifies twin-screw differential-RPM steering during rudder-jam "
            "casualties, and animates every maneuver in an interactive three-dimensional sea-trial replay."
        ),
    },
    # SLIDE 10 — 360° NAVAL SEAKEEPING & HELICOPTER FLIGHT-DECK ENVELOPES
    {
        "num": 10,
        "kind": "feature",
        "eyebrow": "STAGE 05  ·  NATO STANAG 4154 & FLIGHT-DECK OPERABILITY",
        "title": "360° Seakeeping & Helicopter Flight-Deck Envelopes",
        "subtitle": "Map safe speed-heading envelopes for hull motions, bridge crew readiness, and aft helicopter decks.",
        "image": "stage5_dtmb5415_dynamics_shol_twin_mmg.png",
        "window_caption": "Stage 5 · 360° Helicopter Flight-Deck SHOL Polar & NATO STANAG 4154 Seakeeping",
        "cards": [
            ("NATO STANAG 4154 Operability", "Track roll, pitch, keel slamming per hour, deck wetness, and forward-bridge crew motion limits.", "cyan"),
            ("Helicopter Flight-Deck SHOL Polar", "Generate 360° speed-heading launch and recovery envelopes for aft helicopter deck motion safety.", "emerald"),
            ("Sonar-Dome & Fin-Stabilizer Accuracy", "Capture bulbous bow sonar overhangs, high-speed transom effects, and active fin roll damping.", "gold"),
        ],
        "speaker_notes": (
            "For surface combatants and offshore patrol vessels, seakeeping defines mission availability. "
            "Stage 5 maps full 360-degree operability polars against NATO STANAG 4154 slamming, deck wetness, "
            "and bridge motion criteria, and switches cleanly to aft flight-deck helicopter launch and recovery envelopes."
        ),
    },
    # SLIDE 11 — TANK-VALIDATED ACCURACY & ONE-CLICK DOSSIERS
    {
        "num": 11,
        "kind": "feature",
        "eyebrow": "STAGE 06  ·  VALIDATION, DOSSIERS & MANUFACTURING",
        "title": "Tank-Validated Accuracy & One-Click Dossiers",
        "subtitle": "Deliver boardroom-ready certification reports and 5-axis manufacturing CAD from one air-gapped app.",
        "image": "stage6_dtmb5415_dossiers_light.png",
        "fallback_image": "stage6_dtmb5415_dossiers_provenance_dark.png",
        "window_caption": "Stage 6 · Unified Ship–Propulsor Executive Dossier & Provenance Audit",
        "cards": [
            ("Proven Against DTMB & MARIN Tests", "Benchmarked within 1–2% of classic towing-tank resistance, open-water, and ducted-nozzle experiments.", "emerald"),
            ("Executive Reports & 5-Axis CNC Files", "Export unified HTML/PDF dossiers, STEP/IGES NURBS rotor solids, and ISO 484 inspection tables.", "cyan"),
            ("100% Sovereign Air-Gapped Desktop", "Runs entirely on local workstation GPUs and CPUs — zero cloud uploads, telemetry, or lock-in.", "gold"),
        ],
        "speaker_notes": (
            "Every physical solver in Adriti Studio is validated against published towing-tank and cavitation-tunnel "
            "benchmarks from UTokyo, DTMB, and MARIN. Stage 6 compiles the complete provenance ledger, drawings, "
            "and charts into standalone HTML and PDF dossiers alongside 5-axis STEP AP242 and IGES 5.3 CAD solids."
        ),
    },
    # SLIDE 12 — WHY ADRITI STUDIO IS UNMATCHED
    {
        "num": 12,
        "kind": "closing",
        "eyebrow": "EXECUTIVE SUMMARY",
        "title": "Why Adriti Studio Is Unmatched",
        "subtitle": "Superior speed, deeper naval physics, and complete data sovereignty in one platform.",
        "rows": [
            (
                "Design Cycle",
                "Weeks of manual file handoffs across 5–6 disconnected tools",
                "Hours in one live, self-consistent ship-to-propulsor digital twin",
            ),
            (
                "Propulsor Synthesis",
                "Generic catalog propellers designed in uniform open water",
                "Custom 3D wake-adapted stealth blades with live client 3D comparison",
            ),
            (
                "Naval CPP & Strength",
                "Separate combinator spreadsheets and manual FEA mesh exports",
                "Integrated multi-mission combinator, hub servo & DNV/ABS/Ice strength",
            ),
            (
                "Maneuvering & Flight Deck",
                "Late-stage specialist studies long after hull lines are frozen",
                "Instant 4-quadrant crash-stop, rudder-jam & 360° helicopter SHOL polars",
            ),
            (
                "Security & Deployment",
                "Cloud license servers, vendor lock-in & fragile custom scripts",
                "100% air-gapped native desktop executable on your own hardware",
            ),
        ],
        "cta_kicker": "READY FOR LIVE DEMONSTRATION",
        "cta_text": "Explore the 142 m Twin-CPP Naval Combatant live — or drop in your own hull CAD for an immediate propulsion & sea-trial assessment.",
        "speaker_notes": (
            "Adriti Maritime Studio compresses weeks of fragmented hull, CFD, propulsor, CPP servo, structural, "
            "and maneuvering workflows into hours — 100% air-gapped on your own workstation. Let us launch "
            "the live studio and walk through a vessel together."
        ),
    },
]


# ==============================================================================
# ASSET RESOLVER & STRICT QUALITY / COMPLIANCE VERIFIERS
# ==============================================================================
def resolve_slide_image(slide_spec: Dict[str, Any]) -> Path:
    candidates = [slide_spec["image"]]
    if slide_spec.get("fallback_image"):
        candidates.append(slide_spec["fallback_image"])
    for fname in candidates:
        for d in ASSET_DIRS:
            cand = d / fname
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Missing presentation screenshot asset: {candidates}")


def image_to_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


FORBIDDEN_SLIDE_MATH = [
    r"\bw_TS\b",
    r"\batan2\b",
    r"\bcKDTree\b",
    r"\bNSGA-II\b",
    r"\bTet10\b",
    r"\bSNNM\b",
    r"M_A\(0\)",
    r"1\+k",
    r"->",
]

FORBIDDEN_GLOBAL_BUZZWORDS = [
    r"\b60\s*fps\b",
    r"\bfps\b",
    r"OpenUSD",
    r"\.usda\b",
    r"\.usdc\b",
    r"\bSMLib\b",
    r"\bWebGL\b",
    r"Three\.js",
    r"\bHRBS\b",
    r"\bPBR\b",
    r"\bSQLite\b",
    r"\bpymoo\b",
    r"\bFidget\b",
    r"\bNumba\b",
    r"\bCapytaine\b",
    r"\bF-Spline\b",
    r"\bFastAPI\b",
    r"\bTauri\b",
    r"\bWebSocket\b",
    r"Zero-Lag",
    r"<\s*\d+\s*ms\b",
    r"[\$€£¥]\s*\d",
    r"\bROI\b",
    r"\bOPEX\b",
    r"\bCAPEX\b",
    r"\bpayback\b",
    r"\b\x63\x61\x65\x73\x65\x73\b",
    r"\bMaxsurf\b",
    r"\bShipflow\b",
    r"\bOrca3D\b",
]


def verify_slide_copy_specs() -> None:
    assert len(SLIDES) == 12, f"Expected 12 slides, got {len(SLIDES)}"
    for s in SLIDES:
        sn = s["num"]
        face_strings: List[str] = [s["eyebrow"], s["title"], s.get("subtitle", "")]
        if s["kind"] == "hero":
            face_strings.extend([s["hero_note"], s["window_caption"]])
            face_strings.extend(b[0] for b in s["badges"])
        elif s["kind"] == "contrast":
            face_strings.extend(s["legacy_silos"])
            face_strings.extend([s["legacy_summary"], s["adriti_summary"]])
            for t, d in s["adriti_spokes"]:
                face_strings.extend([t, d])
            for v, lbl, sub, _ in s["stats"]:
                face_strings.extend([v, lbl, sub])
        elif s["kind"] == "pipeline":
            face_strings.extend([s["spiral_title"], s["spiral_desc"]])
            for code, t, d, _ in s["stages"]:
                face_strings.extend([code, t, d])
                wc = len(d.split())
                assert wc <= 14, f"Slide {sn} stage '{t}' too long ({wc} words): {d}"
        elif s["kind"] == "feature":
            face_strings.append(s["window_caption"])
            cards = s["cards"]
            assert len(cards) <= 3, f"Slide {sn} exceeds max 3 cards"
            for t, d, _ in cards:
                face_strings.extend([t, d])
                wc = len(d.split())
                assert 8 <= wc <= 16, f"Slide {sn} card '{t}' must be 8..16 words, got {wc}: {d}"
        elif s["kind"] == "comparator":
            face_strings.append(s["window_caption"])
            for v, t, d, _ in s["kpis"]:
                face_strings.extend([v, t, d])
                wc = len(d.split())
                assert wc <= 14, f"Slide {sn} KPI '{t}' too long ({wc} words): {d}"
            for side in (s["left_callout"], s["right_callout"]):
                face_strings.extend([side[0], side[1]])
        elif s["kind"] == "closing":
            face_strings.extend([s["cta_kicker"], s["cta_text"]])
            for cap, leg, adr in s["rows"]:
                face_strings.extend([cap, leg, adr])

        joined_face = " | ".join(face_strings)
        for pat in FORBIDDEN_SLIDE_MATH:
            m = re.search(pat, joined_face)
            assert not m, f"Slide {sn} contains forbidden variable-soup '{m.group(0)}' in: {joined_face}"

        joined_all = joined_face + " | " + s["speaker_notes"]
        for pat in FORBIDDEN_GLOBAL_BUZZWORDS:
            m = re.search(pat, joined_all, flags=re.IGNORECASE)
            assert not m, f"Slide {sn} contains forbidden buzzword '{m.group(0)}'"


# ==============================================================================
# HTML5 LUMINOUS LIGHT KEYNOTE GENERATOR (1600x900 LOCKED 16:9 STAGE)
# ==============================================================================
def build_html_deck() -> str:
    uri_cache: Dict[int, str] = {}
    for s in SLIDES:
        if "image" in s:
            uri_cache[s["num"]] = image_to_data_uri(resolve_slide_image(s))

    def esc(txt: str) -> str:
        return html.escape(txt, quote=True)

    def render_window_frame(sn: int, caption: str, extra_cls: str = "") -> str:
        uri = uri_cache[sn]
        return f"""
        <div class="app-window {extra_cls}">
          <div class="app-window-bar">
            <div class="app-dots">
              <span class="dot dot-r"></span>
              <span class="dot dot-y"></span>
              <span class="dot dot-g"></span>
            </div>
            <div class="app-caption">{esc(caption)}</div>
            <div class="app-live-pill"><span class="live-dot"></span>LIVE STUDIO</div>
          </div>
          <div class="app-window-body">
            <img src="{uri}" alt="{esc(caption)}" draggable="false" />
          </div>
        </div>
        """

    slide_blocks: List[str] = []
    notes_json_entries: List[str] = []

    for s in SLIDES:
        sn = s["num"]
        active_cls = " active" if sn == 1 else ""
        notes_escaped = esc(s["speaker_notes"]).replace("\n", " ")
        notes_json_entries.append(f'{sn}: "{notes_escaped}"')

        header_html = f"""
        <header class="slide-header">
          <div class="eyebrow-pill">{esc(s["eyebrow"])}</div>
          <h1 class="slide-title">{esc(s["title"])}</h1>
          <p class="slide-subtitle">{esc(s["subtitle"])}</p>
        </header>
        """

        footer_html = f"""
        <footer class="slide-footer">
          <div class="footer-brand">ADRITI MARITIME STUDIO &nbsp;·&nbsp; UNIFIED HULL, PROPULSOR &amp; SEA-TRIAL PLATFORM</div>
          <div class="footer-num">{sn:02d} / 12</div>
        </footer>
        """

        if s["kind"] == "hero":
            badges_html = "".join(
                f'<div class="hero-badge badge-{tone}"><span class="badge-dot"></span>{esc(lbl)}</div>'
                for lbl, tone in s["badges"]
            )
            body_html = f"""
            <div class="hero-grid">
              <div class="hero-left">
                <div class="eyebrow-pill eyebrow-lg">{esc(s["eyebrow"])}</div>
                <h1 class="hero-title">{esc(s["title"])}</h1>
                <p class="hero-lead">{esc(s["subtitle"])}</p>
                <div class="hero-badges">{badges_html}</div>
                <div class="hero-showcase-caption">
                  <span class="showcase-spark"></span>
                  <span>{esc(s["hero_note"])}</span>
                </div>
              </div>
              <div class="hero-right">
                {render_window_frame(sn, s["window_caption"], "hero-window")}
              </div>
            </div>
            """
            inner = body_html + footer_html

        elif s["kind"] == "contrast":
            silos_html = []
            for idx, name in enumerate(s["legacy_silos"]):
                silos_html.append(f'<div class="silo-chip"><span class="silo-idx">0{idx+1}</span><span>{esc(name)}</span></div>')
                if idx in (0, 1, 3, 4):
                    silos_html.append('<div class="silo-x">✕</div>')
            spokes_html = "".join(
                f"""
                <div class="twin-spoke">
                  <div class="spoke-check">✓</div>
                  <div>
                    <div class="spoke-title">{esc(t)}</div>
                    <div class="spoke-desc">{esc(d)}</div>
                  </div>
                </div>
                """
                for t, d in s["adriti_spokes"]
            )
            stats_html = "".join(
                f"""
                <div class="stat-tile accent-top-{tone}">
                  <div class="stat-val text-{tone}">{esc(val)}</div>
                  <div class="stat-meta">
                    <div class="stat-lbl">{esc(lbl)}</div>
                    <div class="stat-sub">{esc(sub)}</div>
                  </div>
                </div>
                """
                for val, lbl, sub, tone in s["stats"]
            )
            inner = f"""
            {header_html}
            <div class="contrast-layout">
              <div class="contrast-panels">
                <div class="contrast-card legacy-card">
                  <div class="contrast-kicker text-coral">THE OLD WAY &nbsp;·&nbsp; SIX DISCONNECTED TOOLS</div>
                  <div class="silo-grid">{"".join(silos_html)}</div>
                  <div class="contrast-summary legacy-summary">{esc(s["legacy_summary"])}</div>
                </div>
                <div class="contrast-vs">VS</div>
                <div class="contrast-card adriti-card">
                  <div class="contrast-kicker text-emerald">THE ADRITI WAY &nbsp;·&nbsp; ONE LIVE SHIP DIGITAL TWIN</div>
                  <div class="twin-hub-banner">LIVE UNIFIED VESSEL MODEL &nbsp;·&nbsp; SINGLE SOURCE OF TRUTH</div>
                  <div class="twin-spokes-grid">{spokes_html}</div>
                  <div class="contrast-summary adriti-summary">{esc(s["adriti_summary"])}</div>
                </div>
              </div>
              <div class="stats-row">{stats_html}</div>
            </div>
            {footer_html}
            """

        elif s["kind"] == "pipeline":
            stage_cards = []
            for idx, (code, t, d, tone) in enumerate(s["stages"]):
                in_spiral = code in ("02", "03", "04")
                sp_cls = " stage-in-spiral" if in_spiral else ""
                stage_cards.append(
                    f"""
                    <div class="stage-card accent-top-{tone}{sp_cls}">
                      <div class="stage-num text-{tone}">STAGE {esc(code)}</div>
                      <div class="stage-title">{esc(t)}</div>
                      <div class="stage-desc">{esc(d)}</div>
                      <div class="stage-tag">{'Design Spiral Core' if in_spiral else ('Vessel Foundation' if code == '01' else ('Mission Verification' if code == '05' else 'Client Delivery'))}</div>
                    </div>
                    """
                )
                if idx < len(s["stages"]) - 1:
                    stage_cards.append('<div class="stage-arrow">→</div>')

            inner = f"""
            {header_html}
            <div class="pipeline-layout">
              <div class="stages-track">{"".join(stage_cards)}</div>
              <div class="spiral-connector-row">
                <div></div>
                <div class="spiral-bracket">
                  <span>▲</span>
                  <span class="spiral-bracket-lbl">ITERATIVE CLOSED-LOOP DESIGN SPIRAL (STAGES 02 – 04)</span>
                  <span>▲</span>
                </div>
                <div></div>
              </div>
              <div class="spiral-band">
                <div class="spiral-badge">⇄ &nbsp;{esc(s["spiral_title"])}</div>
                <div class="spiral-text">{esc(s["spiral_desc"])}</div>
              </div>
            </div>
            {footer_html}
            """

        elif s["kind"] == "feature":
            cards_html = "".join(
                f"""
                <div class="feature-card accent-left-{tone}">
                  <div class="feature-step text-{tone}">0{idx+1}</div>
                  <div class="feature-card-title">{esc(t)}</div>
                  <div class="feature-card-desc">{esc(d)}</div>
                </div>
                """
                for idx, (t, d, tone) in enumerate(s["cards"])
            )
            inner = f"""
            {header_html}
            <div class="feature-split">
              <div class="feature-cards-col">{cards_html}</div>
              <div class="feature-shot-col">
                {render_window_frame(sn, s["window_caption"])}
              </div>
            </div>
            {footer_html}
            """

        elif s["kind"] == "comparator":
            kpis_html = "".join(
                f"""
                <div class="comp-kpi-card accent-top-{tone}">
                  <div class="comp-kpi-val text-{tone}">{esc(v)}</div>
                  <div class="comp-kpi-right">
                    <div class="comp-kpi-title">{esc(t)}</div>
                    <div class="comp-kpi-desc">{esc(d)}</div>
                  </div>
                </div>
                """
                for v, t, d, tone in s["kpis"]
            )
            l_title, l_desc = s["left_callout"]
            r_title, r_desc = s["right_callout"]
            inner = f"""
            {header_html}
            <div class="comp-layout">
              <div class="comp-kpi-row">{kpis_html}</div>
              <div class="comp-stage-row">
                <div class="comp-wing comp-wing-before">
                  <div class="wing-pill wing-pill-amber">{esc(l_title)}</div>
                  <p>{esc(l_desc)}</p>
                </div>
                <div class="comp-center-shot">
                  {render_window_frame(sn, s["window_caption"], "comp-window")}
                </div>
                <div class="comp-wing comp-wing-after">
                  <div class="wing-pill wing-pill-emerald">{esc(r_title)}</div>
                  <p>{esc(r_desc)}</p>
                </div>
              </div>
            </div>
            {footer_html}
            """

        elif s["kind"] == "closing":
            rows_html = "".join(
                f"""
                <div class="cmp-row">
                  <div class="cmp-col-cap">{esc(cap)}</div>
                  <div class="cmp-col-leg"><span class="cmp-x">✕</span><span>{esc(leg)}</span></div>
                  <div class="cmp-col-adr"><span class="cmp-check">✓</span><span>{esc(adr)}</span></div>
                </div>
                """
                for cap, leg, adr in s["rows"]
            )
            inner = f"""
            {header_html}
            <div class="closing-layout">
              <div class="cmp-table">
                <div class="cmp-head">
                  <div class="cmp-col-cap">CAPABILITY</div>
                  <div class="cmp-col-leg">LEGACY DISCONNECTED TOOLS</div>
                  <div class="cmp-col-adr">ADRITI MARITIME STUDIO</div>
                </div>
                {rows_html}
              </div>
              <div class="cta-banner">
                <div class="cta-pill">{esc(s["cta_kicker"])}</div>
                <div class="cta-copy">{esc(s["cta_text"])}</div>
              </div>
            </div>
            {footer_html}
            """
        else:
            raise ValueError(f"Unknown slide kind: {s['kind']}")

        slide_blocks.append(
            f'<section class="slide{active_cls}" id="slide-{sn}" data-slide="{sn}">{inner}</section>'
        )

    thumbs_html = "".join(
        f'<button type="button" class="thumb-item" onclick="goToSlide({s["num"]}); toggleGrid(false);">'
        f'<span class="thumb-num">{s["num"]:02d}</span>'
        f'<span class="thumb-title">{esc(s["title"])}</span>'
        f'</button>'
        for s in SLIDES
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Adriti Maritime Studio — Executive Capabilities Presentation</title>
<style>
  :root {{
    --bg-canvas: #FFFFFF;
    --bg-soft: #F8FAFC;
    --bg-chrome: #F1F5F9;
    --border-hairline: #E2E8F0;
    --border-frame: #CBD5E1;
    --ink-navy: #0F172A;
    --ink-body: #334155;
    --ink-sub: #475569;
    --ink-muted: #64748B;
    --ink-footer: #94A3B8;
    --pill-bg: #E0F2FE;
    --pill-bd: #BAE6FD;
    --pill-txt: #0369A1;
    --cyan: #0284C7;
    --gold: #D97706;
    --emerald: #059669;
    --coral: #E11D48;
  }}

  *, *::before, *::after {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  html, body {{
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: #EEF2F6;
    color: var(--ink-navy);
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Inter", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
    user-select: none;
  }}

  #viewport {{
    position: fixed;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #E2E8F0;
  }}

  #deck-stage {{
    position: relative;
    width: 1600px;
    height: 900px;
    overflow: hidden;
    background:
      radial-gradient(900px 500px at 88% 12%, rgba(2, 132, 199, 0.055), transparent 70%),
      radial-gradient(760px 460px at 10% 90%, rgba(217, 119, 6, 0.04), transparent 70%),
      linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
    box-shadow: 0 24px 70px rgba(15, 23, 42, 0.14);
    transform-origin: center center;
  }}

  .slide {{
    position: absolute;
    inset: 0;
    width: 1600px;
    height: 900px;
    padding: 44px 64px 48px 64px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    opacity: 0;
    visibility: hidden;
    transform: translateY(8px);
    transition: opacity 0.28s ease, transform 0.28s ease, visibility 0.28s;
    overflow: hidden;
  }}

  .slide.active {{
    opacity: 1;
    visibility: visible;
    transform: translateY(0);
    z-index: 2;
  }}

  /* Airy Swiss-Minimalist Header & Whisper-Light Footer (NO heavy dark bars!) */
  .slide-header {{
    flex-shrink: 0;
    margin-bottom: 16px;
  }}

  .eyebrow-pill {{
    display: inline-flex;
    align-items: center;
    padding: 5px 13px;
    border-radius: 999px;
    background: var(--pill-bg);
    border: 1px solid var(--pill-bd);
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: var(--pill-txt);
    margin-bottom: 10px;
  }}

  .eyebrow-lg {{
    font-size: 12px;
    margin-bottom: 16px;
  }}

  .slide-title {{
    font-size: 38px;
    font-weight: 850;
    letter-spacing: -0.022em;
    line-height: 1.12;
    color: var(--ink-navy);
    margin-bottom: 6px;
  }}

  .slide-subtitle {{
    font-size: 17.5px;
    font-weight: 450;
    color: var(--ink-sub);
    line-height: 1.35;
  }}

  .slide-footer {{
    flex-shrink: 0;
    height: 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-top: 1px solid var(--border-hairline);
    padding-top: 10px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    color: var(--ink-footer);
  }}

  .footer-num {{
    font-variant-numeric: tabular-nums;
    color: var(--ink-muted);
    font-weight: 700;
  }}

  /* Accent Helpers */
  .text-cyan {{ color: var(--cyan); }}
  .text-gold {{ color: var(--gold); }}
  .text-emerald {{ color: var(--emerald); }}
  .text-coral {{ color: var(--coral); }}

  .accent-left-cyan {{ border-left: 4px solid var(--cyan) !important; }}
  .accent-left-gold {{ border-left: 4px solid var(--gold) !important; }}
  .accent-left-emerald {{ border-left: 4px solid var(--emerald) !important; }}

  .accent-top-cyan {{ border-top: 3.5px solid var(--cyan) !important; }}
  .accent-top-gold {{ border-top: 3.5px solid var(--gold) !important; }}
  .accent-top-emerald {{ border-top: 3.5px solid var(--emerald) !important; }}

  /* Sleek Light-Silver Application Window Frame */
  .app-window {{
    background: #FFFFFF;
    border: 1px solid var(--border-frame);
    border-radius: 14px;
    box-shadow:
      0 22px 50px rgba(15, 23, 42, 0.11),
      0 4px 14px rgba(15, 23, 42, 0.05);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    width: 100%;
  }}

  .app-window-bar {{
    height: 34px;
    padding: 0 14px;
    background: var(--bg-chrome);
    border-bottom: 1px solid var(--border-hairline);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-shrink: 0;
  }}

  .app-dots {{
    display: flex;
    align-items: center;
    gap: 6px;
  }}

  .dot {{
    width: 9.5px;
    height: 9.5px;
    border-radius: 50%;
    display: inline-block;
  }}
  .dot-r {{ background: #FDA4AF; }}
  .dot-y {{ background: #FCD34D; }}
  .dot-g {{ background: #6EE7B7; }}

  .app-caption {{
    font-size: 12px;
    font-weight: 650;
    color: var(--ink-sub);
    letter-spacing: 0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}

  .app-live-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    background: #DCFCE7;
    border: 1px solid #86EFAC;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.07em;
    color: #047857;
    flex-shrink: 0;
  }}

  .live-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #059669;
  }}

  .app-window-body {{
    padding: 6px;
    background: #F8FAFC;
    display: flex;
    align-items: center;
    justify-content: center;
  }}

  .app-window-body img {{
    display: block;
    width: 100%;
    height: auto;
    aspect-ratio: 1600 / 960;
    object-fit: contain;
    border-radius: 7px;
    border: 1px solid var(--border-hairline);
  }}

  /* SLIDE 1: HERO COVER (LUMINOUS LIGHT) */
  .hero-grid {{
    flex: 1;
    display: grid;
    grid-template-columns: 536px 1fr;
    gap: 42px;
    align-items: center;
    min-height: 0;
  }}

  .hero-title {{
    font-size: 56px;
    font-weight: 850;
    line-height: 1.05;
    letter-spacing: -0.028em;
    color: var(--ink-navy);
    margin-bottom: 18px;
  }}

  .hero-lead {{
    font-size: 21.5px;
    line-height: 1.42;
    color: var(--ink-sub);
    font-weight: 450;
    margin-bottom: 26px;
  }}

  .hero-badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 26px;
  }}

  .hero-badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 15px;
    border-radius: 999px;
    font-size: 13.5px;
    font-weight: 700;
    background: #FFFFFF;
    border: 1px solid var(--border-frame);
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
    color: var(--ink-navy);
  }}

  .badge-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
  }}
  .badge-cyan .badge-dot {{ background: var(--cyan); }}
  .badge-gold .badge-dot {{ background: var(--gold); }}
  .badge-emerald .badge-dot {{ background: var(--emerald); }}

  .hero-showcase-caption {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 11px 15px;
    border-radius: 10px;
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    font-size: 13px;
    color: #0369A1;
    font-weight: 600;
  }}

  .showcase-spark {{
    width: 8px;
    height: 8px;
    border-radius: 2px;
    transform: rotate(45deg);
    background: var(--gold);
    flex-shrink: 0;
  }}

  /* SLIDE 2: CONTRAST DIAGRAM (LIGHT) */
  .contrast-layout {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 18px;
    min-height: 0;
  }}

  .contrast-panels {{
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 54px 1.12fr;
    align-items: stretch;
    gap: 14px;
    min-height: 0;
  }}

  .contrast-vs {{
    align-self: center;
    width: 46px;
    height: 46px;
    margin: 0 auto;
    border-radius: 50%;
    background: #FFFFFF;
    border: 1px solid var(--border-frame);
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12.5px;
    font-weight: 850;
    color: var(--ink-sub);
    letter-spacing: 0.06em;
  }}

  .contrast-card {{
    border-radius: 16px;
    padding: 22px 26px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.05);
  }}

  .legacy-card {{
    background: linear-gradient(180deg, #FFF5F5 0%, #FFFFFF 100%);
    border: 1px solid #FECDD3;
    border-top: 3.5px solid var(--coral);
  }}

  .adriti-card {{
    background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%);
    border: 1px solid #A7F3D0;
    border-top: 3.5px solid var(--emerald);
  }}

  .contrast-kicker {{
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }}

  .silo-grid {{
    display: grid;
    grid-template-columns: 1fr 26px 1fr 26px 1fr;
    row-gap: 14px;
    align-items: center;
    margin: 14px 0;
  }}

  .silo-chip {{
    background: #FFFFFF;
    border: 1px solid #FDA4AF;
    border-radius: 10px;
    padding: 13px 12px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 14.5px;
    font-weight: 750;
    color: var(--ink-navy);
    box-shadow: 0 4px 10px rgba(225, 29, 72, 0.05);
  }}

  .silo-idx {{
    font-size: 10.5px;
    font-weight: 800;
    color: var(--coral);
    letter-spacing: 0.1em;
  }}

  .silo-x {{
    text-align: center;
    font-size: 16px;
    font-weight: 900;
    color: var(--coral);
  }}

  .twin-hub-banner {{
    margin-top: 10px;
    padding: 9px 16px;
    border-radius: 10px;
    background: #E0F2FE;
    border: 1px solid #7DD3FC;
    text-align: center;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.12em;
    color: #0369A1;
  }}

  .twin-spokes-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin: 12px 0;
  }}

  .twin-spoke {{
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 12px 14px;
    display: flex;
    align-items: flex-start;
    gap: 10px;
    box-shadow: 0 4px 10px rgba(15, 23, 42, 0.04);
  }}

  .spoke-check {{
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: #DCFCE7;
    color: #059669;
    font-size: 12px;
    font-weight: 900;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
  }}

  .spoke-title {{
    font-size: 14.5px;
    font-weight: 750;
    color: var(--ink-navy);
    margin-bottom: 2px;
  }}

  .spoke-desc {{
    font-size: 12.5px;
    color: var(--ink-sub);
    line-height: 1.3;
  }}

  .contrast-summary {{
    padding: 12px 16px;
    border-radius: 10px;
    font-size: 14px;
    font-weight: 650;
    line-height: 1.35;
  }}

  .legacy-summary {{
    background: #FFE4E6;
    color: #9F1239;
  }}

  .adriti-summary {{
    background: #D1FAE5;
    color: #065F46;
  }}

  .stats-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 20px;
    flex-shrink: 0;
  }}

  .stat-tile {{
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    padding: 17px 24px;
    display: flex;
    align-items: center;
    gap: 20px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
  }}

  .stat-val {{
    font-size: 33px;
    font-weight: 850;
    letter-spacing: -0.02em;
    white-space: nowrap;
  }}

  .stat-lbl {{
    font-size: 15.5px;
    font-weight: 750;
    color: var(--ink-navy);
    margin-bottom: 2px;
  }}

  .stat-sub {{
    font-size: 13px;
    color: var(--ink-sub);
  }}

  /* SLIDE 3: 6-STAGE PIPELINE (LIGHT) */
  .pipeline-layout {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 14px;
    min-height: 0;
  }}

  .stages-track {{
    display: grid;
    grid-template-columns: 1fr 22px 1fr 22px 1fr 22px 1fr 22px 1fr 22px 1fr;
    align-items: stretch;
    gap: 6px;
  }}

  .stage-card {{
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    padding: 24px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 300px;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.05);
  }}

  .stage-in-spiral {{
    background: linear-gradient(180deg, #FFFBEB 0%, #FFFFFF 100%);
    border-color: #FCD34D;
    box-shadow: 0 14px 32px rgba(217, 119, 6, 0.10);
  }}

  .stage-num {{
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.14em;
    margin-bottom: 10px;
  }}

  .stage-title {{
    font-size: 20px;
    font-weight: 800;
    color: var(--ink-navy);
    line-height: 1.2;
    margin-bottom: 12px;
  }}

  .stage-desc {{
    font-size: 14.5px;
    color: var(--ink-sub);
    line-height: 1.45;
    flex: 1;
  }}

  .stage-tag {{
    margin-top: 18px;
    padding-top: 12px;
    border-top: 1px solid var(--border-hairline);
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-muted);
  }}

  .stage-arrow {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    font-weight: 800;
    color: var(--cyan);
  }}

  .spiral-connector-row {{
    display: grid;
    grid-template-columns: 1fr 3.16fr 2.08fr;
    align-items: center;
  }}

  .spiral-bracket {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 18px;
    border-left: 2px solid #F59E0B;
    border-right: 2px solid #F59E0B;
    border-bottom: 2px solid #F59E0B;
    border-radius: 0 0 10px 10px;
    background: #FEF3C7;
    color: #B45309;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.12em;
  }}

  .spiral-band {{
    background: linear-gradient(90deg, #FFFBEB 0%, #F0F9FF 100%);
    border: 1px solid #FCD34D;
    border-radius: 14px;
    padding: 18px 26px;
    display: flex;
    align-items: center;
    gap: 22px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
  }}

  .spiral-badge {{
    padding: 9px 18px;
    border-radius: 999px;
    background: #FEF3C7;
    border: 1px solid #F59E0B;
    font-size: 12px;
    font-weight: 850;
    letter-spacing: 0.11em;
    color: #92400E;
    white-space: nowrap;
    flex-shrink: 0;
  }}

  .spiral-text {{
    font-size: 16px;
    font-weight: 550;
    color: var(--ink-navy);
    line-height: 1.4;
  }}

  /* SLIDES 4, 5, 7, 8, 9, 10, 11: FEATURE SPLIT (3 WHITE CARDS + 63% LIGHT-SILVER SCREENSHOT) */
  .feature-split {{
    flex: 1;
    display: grid;
    grid-template-columns: 468px 1fr;
    gap: 32px;
    align-items: center;
    min-height: 0;
  }}

  .feature-cards-col {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}

  .feature-card {{
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 13px;
    padding: 20px 22px;
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.055);
  }}

  .feature-step {{
    font-size: 11.5px;
    font-weight: 850;
    letter-spacing: 0.14em;
    margin-bottom: 5px;
  }}

  .feature-card-title {{
    font-size: 18.5px;
    font-weight: 800;
    color: var(--ink-navy);
    margin-bottom: 6px;
    line-height: 1.25;
  }}

  .feature-card-desc {{
    font-size: 14.5px;
    color: var(--ink-sub);
    line-height: 1.42;
  }}

  .feature-shot-col {{
    display: flex;
    align-items: center;
    justify-content: center;
    min-width: 0;
  }}

  /* SLIDE 6: TOP 3 KPIS + LARGE FRAMED BEFORE/AFTER COMPARATOR */
  .comp-layout {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 16px;
    min-height: 0;
  }}

  .comp-kpi-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    flex-shrink: 0;
  }}

  .comp-kpi-card {{
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 13px 20px;
    display: flex;
    align-items: center;
    gap: 16px;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
  }}

  .comp-kpi-val {{
    font-size: 28px;
    font-weight: 850;
    letter-spacing: -0.02em;
    white-space: nowrap;
  }}

  .comp-kpi-title {{
    font-size: 15px;
    font-weight: 800;
    color: var(--ink-navy);
  }}

  .comp-kpi-desc {{
    font-size: 12.5px;
    color: var(--ink-sub);
    line-height: 1.3;
  }}

  .comp-stage-row {{
    flex: 1;
    display: grid;
    grid-template-columns: 295px auto 295px;
    gap: 24px;
    align-items: center;
    justify-content: center;
    min-height: 0;
  }}

  .comp-center-shot {{
    width: fit-content;
    margin: 0 auto;
  }}

  .comp-window {{
    width: 758px;
  }}

  .comp-window .app-window-body img {{
    width: 100%;
    height: auto;
  }}

  .comp-wing {{
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 18px 16px;
    font-size: 13.5px;
    line-height: 1.45;
    color: var(--ink-sub);
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
  }}

  .wing-pill {{
    display: inline-block;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.03em;
    margin-bottom: 10px;
  }}
  .wing-pill-amber {{ background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }}
  .wing-pill-emerald {{ background: #DCFCE7; color: #065F46; border: 1px solid #86EFAC; }}

  /* SLIDE 12: CLOSING COMPARISON TABLE + CTA BANNER (LIGHT) */
  .closing-layout {{
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 22px;
    min-height: 0;
  }}

  .cmp-table {{
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}

  .cmp-head, .cmp-row {{
    display: grid;
    grid-template-columns: 280px 1fr 1.15fr;
    gap: 16px;
    align-items: center;
  }}

  .cmp-head {{
    padding: 0 18px 4px 18px;
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.13em;
    color: var(--ink-muted);
  }}

  .cmp-head .cmp-col-adr {{
    color: var(--emerald);
    padding-left: 14px;
  }}

  .cmp-row {{
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 14.5px;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
  }}

  .cmp-col-cap {{
    font-weight: 800;
    color: var(--ink-navy);
    font-size: 15.5px;
  }}

  .cmp-col-leg {{
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--ink-muted);
  }}

  .cmp-x {{
    color: var(--coral);
    font-weight: 900;
    font-size: 14px;
    flex-shrink: 0;
  }}

  .cmp-row .cmp-col-adr {{
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--ink-navy);
    font-weight: 700;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    padding: 9px 14px;
    border-radius: 9px;
  }}

  .cmp-check {{
    color: var(--emerald);
    font-weight: 900;
    font-size: 15px;
    flex-shrink: 0;
  }}

  .cta-banner {{
    background: linear-gradient(90deg, #F0F9FF 0%, #ECFDF5 100%);
    border: 1px solid #7DD3FC;
    border-radius: 14px;
    padding: 18px 26px;
    display: flex;
    align-items: center;
    gap: 22px;
    box-shadow: 0 10px 26px rgba(2, 132, 199, 0.08);
  }}

  .cta-pill {{
    padding: 9px 16px;
    border-radius: 999px;
    background: var(--cyan);
    color: #FFFFFF;
    font-size: 11.5px;
    font-weight: 850;
    letter-spacing: 0.12em;
    white-space: nowrap;
    flex-shrink: 0;
  }}

  .cta-copy {{
    font-size: 16.5px;
    font-weight: 700;
    color: var(--ink-navy);
  }}

  /* Progress Bar & Subtle Light Keynote HUD */
  #progress-track {{
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 4px;
    background: #E2E8F0;
    z-index: 20;
  }}

  #progress-fill {{
    height: 100%;
    width: 8.333%;
    background: linear-gradient(90deg, var(--cyan), var(--emerald));
    transition: width 0.28s ease;
  }}

  #hud-controls {{
    position: absolute;
    bottom: 11px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 25;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid var(--border-frame);
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    opacity: 0.32;
    transition: opacity 0.2s ease;
  }}

  #hud-controls:hover {{
    opacity: 1;
  }}

  .hud-btn {{
    background: transparent;
    border: none;
    color: var(--ink-sub);
    font-size: 12px;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    cursor: pointer;
  }}
  .hud-btn:hover {{
    background: #E0F2FE;
    color: #0369A1;
  }}

  /* Slide Overview Grid & Speaker Notes Drawer (Light) */
  #grid-modal {{
    position: absolute;
    inset: 0;
    z-index: 40;
    background: rgba(248, 250, 252, 0.98);
    padding: 56px 72px;
    display: none;
    flex-direction: column;
    gap: 24px;
  }}
  #grid-modal.open {{ display: flex; }}

  .grid-title {{
    font-size: 24px;
    font-weight: 850;
    color: var(--ink-navy);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  .thumbs-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
  }}

  .thumb-item {{
    background: #FFFFFF;
    border: 1px solid var(--border-frame);
    border-radius: 12px;
    padding: 20px;
    text-align: left;
    color: var(--ink-navy);
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 8px;
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.05);
  }}
  .thumb-item:hover {{
    border-color: var(--cyan);
    background: #F0F9FF;
  }}
  .thumb-num {{ font-size: 12px; font-weight: 800; color: var(--cyan); letter-spacing: 0.12em; }}
  .thumb-title {{ font-size: 15px; font-weight: 750; line-height: 1.3; }}

  #notes-drawer {{
    position: absolute;
    left: 64px;
    right: 64px;
    bottom: 52px;
    z-index: 35;
    background: rgba(255, 255, 255, 0.98);
    border: 1px solid var(--cyan);
    border-radius: 12px;
    padding: 16px 22px;
    display: none;
    box-shadow: 0 20px 50px rgba(15, 23, 42, 0.18);
  }}
  #notes-drawer.open {{ display: block; }}
  .notes-kicker {{ font-size: 11px; font-weight: 800; letter-spacing: 0.14em; color: var(--cyan); margin-bottom: 6px; }}
  #notes-body {{ font-size: 14px; line-height: 1.5; color: var(--ink-body); }}
</style>
</head>
<body>
  <div id="viewport">
    <div id="deck-stage">
      {"".join(slide_blocks)}

      <div id="hud-controls">
        <button type="button" class="hud-btn" onclick="prevSlide()">← Prev</button>
        <span id="hud-counter" style="font-size:11.5px;font-weight:700;color:#64748B;padding:0 6px;">01 / 12</span>
        <button type="button" class="hud-btn" onclick="nextSlide()">Next →</button>
        <button type="button" class="hud-btn" onclick="toggleGrid()">Grid (G)</button>
        <button type="button" class="hud-btn" onclick="toggleNotes()">Notes (N)</button>
      </div>

      <div id="notes-drawer">
        <div class="notes-kicker">PRESENTER SPEAKER NOTES</div>
        <div id="notes-body"></div>
      </div>

      <div id="grid-modal">
        <div class="grid-title">
          <span>Slide Navigator (12 Slides)</span>
          <button type="button" class="hud-btn" onclick="toggleGrid(false)" style="font-size:15px;">✕ Close</button>
        </div>
        <div class="thumbs-grid">{thumbs_html}</div>
      </div>

      <div id="progress-track"><div id="progress-fill"></div></div>
    </div>
  </div>

<script>
  const TOTAL_SLIDES = 12;
  const SPEAKER_NOTES = {{
    {", ".join(notes_json_entries)}
  }};
  let currentSlide = 1;

  function fitStage() {{
    const stage = document.getElementById("deck-stage");
    if (!stage) return;
    const scale = Math.min(window.innerWidth / 1600, window.innerHeight / 900);
    stage.style.transform = `scale(${{scale.toFixed(5)}})`;
  }}

  function goToSlide(n) {{
    const target = Math.max(1, Math.min(TOTAL_SLIDES, Number(n) || 1));
    currentSlide = target;
    document.querySelectorAll(".slide").forEach((el) => {{
      el.classList.toggle("active", Number(el.getAttribute("data-slide")) === target);
    }});
    const pct = (target / TOTAL_SLIDES) * 100;
    const fill = document.getElementById("progress-fill");
    if (fill) fill.style.width = `${{pct.toFixed(3)}}%`;
    const ctr = document.getElementById("hud-counter");
    if (ctr) ctr.textContent = `${{String(target).padStart(2, "0")}} / 12`;
    const nb = document.getElementById("notes-body");
    if (nb) nb.textContent = SPEAKER_NOTES[target] || "";
    if (window.location.hash !== `#slide-${{target}}`) {{
      history.replaceState(null, "", `#slide-${{target}}`);
    }}
  }}

  function nextSlide() {{ goToSlide(currentSlide < TOTAL_SLIDES ? currentSlide + 1 : 1); }}
  function prevSlide() {{ goToSlide(currentSlide > 1 ? currentSlide - 1 : TOTAL_SLIDES); }}

  function toggleGrid(force) {{
    const gm = document.getElementById("grid-modal");
    if (!gm) return;
    const next = typeof force === "boolean" ? force : !gm.classList.contains("open");
    gm.classList.toggle("open", next);
  }}

  function toggleNotes(force) {{
    const nd = document.getElementById("notes-drawer");
    if (!nd) return;
    const next = typeof force === "boolean" ? force : !nd.classList.contains("open");
    nd.classList.toggle("open", next);
  }}

  window.goToSlide = goToSlide;
  window.nextSlide = nextSlide;
  window.prevSlide = prevSlide;

  window.addEventListener("resize", fitStage);
  window.addEventListener("keydown", (e) => {{
    if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") {{
      e.preventDefault();
      nextSlide();
    }} else if (e.key === "ArrowLeft" || e.key === "PageUp") {{
      e.preventDefault();
      prevSlide();
    }} else if (e.key === "Home") {{
      goToSlide(1);
    }} else if (e.key === "End") {{
      goToSlide(TOTAL_SLIDES);
    }} else if (e.key === "g" || e.key === "G") {{
      toggleGrid();
    }} else if (e.key === "n" || e.key === "N") {{
      toggleNotes();
    }} else if (e.key === "Escape") {{
      toggleGrid(false);
      toggleNotes(false);
    }}
  }});

  fitStage();
  const m = (window.location.hash || "").match(/slide-(\\d+)/);
  goToSlide(m ? parseInt(m[1], 10) : 1);
</script>
</body>
</html>
"""


# ==============================================================================
# NATIVE 16:9 POWERPOINT GENERATOR (LUMINOUS LIGHT AESTHETIC, NO HEAVY BARS)
# ==============================================================================
def _set_bg(slide, color: RGBColor = C_BG_LIGHT) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_rgb: RGBColor | None = C_WHITE,
    line_rgb: RGBColor | None = C_SLATE_200,
    line_pt: float = 0.85,
    rounded: bool = True,
    shadow_backing: bool = False,
):
    if shadow_backing:
        sh = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
            Inches(left + 0.03),
            Inches(top + 0.04),
            Inches(width),
            Inches(height),
        )
        if rounded and len(sh.adjustments) > 0:
            sh.adjustments[0] = 0.045
        sh.fill.solid()
        sh.fill.fore_color.rgb = C_SLATE_100
        sh.line.fill.background()
        sh.shadow.inherit = False

    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.045
    if fill_rgb is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_rgb
    else:
        shp.fill.background()
    if line_rgb is not None:
        shp.line.color.rgb = line_rgb
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def _add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    size_pt: float = 14.0,
    color: RGBColor = C_INK,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_MAIN
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_eyebrow_pill(slide, left: float, top: float, text: str) -> None:
    pill_w = min(5.6, max(2.4, len(text) * 0.095 + 0.36))
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(pill_w), Inches(0.27))
    if len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.5
    shp.fill.solid()
    shp.fill.fore_color.rgb = C_PILL_BG
    shp.line.color.rgb = C_PILL_BD
    shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    _add_text(
        slide, left + 0.12, top + 0.02, pill_w - 0.24, 0.23,
        text, size_pt=8.8, color=C_PILL_TXT, bold=True, valign=MSO_ANCHOR.MIDDLE
    )


def _add_header_and_footer(slide, s: Dict[str, Any], include_header: bool = True) -> None:
    # Open white space at top & bottom (NO heavy dark header/footer bars!)
    if include_header:
        _add_eyebrow_pill(slide, 0.55, 0.32, s["eyebrow"])
        _add_text(slide, 0.55, 0.64, 12.2, 0.48, s["title"], size_pt=27.0, color=C_INK, bold=True)
        _add_text(slide, 0.55, 1.13, 12.2, 0.28, s["subtitle"], size_pt=13.0, color=C_SUB, bold=False)

    # Whisper-light minimalist footer: 1px #E2E8F0 hairline + muted #94A3B8 text
    _add_box(slide, 0.55, 7.05, 12.233, 0.010, fill_rgb=C_SLATE_200, line_rgb=None, rounded=False)
    _add_text(
        slide,
        0.55,
        7.10,
        9.5,
        0.24,
        "ADRITI MARITIME STUDIO  ·  UNIFIED HULL, PROPULSOR & SEA-TRIAL PLATFORM",
        size_pt=8.5,
        color=C_FOOTER,
        bold=True,
    )
    _add_text(
        slide,
        11.4,
        7.10,
        1.38,
        0.24,
        f"{s['num']:02d} / 12",
        size_pt=9.0,
        color=C_MUTED,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )


def _add_framed_screenshot(
    slide,
    slide_spec: Dict[str, Any],
    caption: str,
    left: float,
    top: float,
    width: float,
) -> float:
    """Render a sleek Light-Silver application bezel + exact 5:3 screenshot."""
    img_path = resolve_slide_image(slide_spec)
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)  # 1600 / 960 = 1.6667

    pad = 0.07
    bar_h = 0.31
    img_w = width - 2 * pad
    img_h = img_w / aspect
    total_h = bar_h + img_h + pad

    # Outer Light-Silver window frame with subtle shadow backing
    _add_box(
        slide, left, top, width, total_h,
        fill_rgb=C_WHITE, line_rgb=C_SLATE_300, line_pt=1.0, rounded=True, shadow_backing=True
    )
    # Light-silver top titlebar (#F1F5F9)
    _add_box(slide, left + 0.02, top + 0.02, width - 0.04, bar_h - 0.02, fill_rgb=C_SLATE_100, line_rgb=None, rounded=False)
    _add_box(slide, left + 0.02, top + bar_h - 0.01, width - 0.04, 0.01, fill_rgb=C_SLATE_200, line_rgb=None, rounded=False)

    # 3 subtle pastel window dots (#FDA4AF, #FCD34D, #6EE7B7)
    for idx, dc in enumerate([DOT_ROSE, DOT_GOLD, DOT_MINT]):
        dot = slide.shapes.add_shape(
            MSO_SHAPE.OVAL,
            Inches(left + 0.14 + idx * 0.14),
            Inches(top + 0.115),
            Inches(0.085),
            Inches(0.085),
        )
        dot.fill.solid()
        dot.fill.fore_color.rgb = dc
        dot.line.fill.background()

    # Muted slate window title caption
    _add_text(
        slide,
        left + 0.60,
        top + 0.06,
        width - 1.82,
        0.22,
        caption,
        size_pt=9.5,
        color=C_SUB,
        bold=True,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # LIVE STUDIO emerald pill
    _add_box(
        slide,
        left + width - 1.15,
        top + 0.065,
        1.01,
        0.19,
        fill_rgb=C_EM_SUM,
        line_rgb=C_EM_BD,
        line_pt=0.75,
        rounded=True,
    )
    _add_text(
        slide,
        left + width - 1.15,
        top + 0.065,
        1.01,
        0.19,
        "LIVE STUDIO",
        size_pt=7.5,
        color=C_EMERALD,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Crisp 5:3 screenshot
    slide.shapes.add_picture(
        str(img_path),
        Inches(left + pad),
        Inches(top + bar_h),
        width=Inches(img_w),
        height=Inches(img_h),
    )
    return total_h


def build_pptx_deck(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.500)
    blank_layout = prs.slide_layouts[6]

    for s in SLIDES:
        slide = prs.slides.add_slide(blank_layout)
        _set_bg(slide, C_BG_LIGHT)
        kind = s["kind"]

        if kind == "hero":
            _add_header_and_footer(slide, s, include_header=False)
            _add_eyebrow_pill(slide, 0.60, 0.96, s["eyebrow"])
            _add_text(slide, 0.60, 1.36, 4.55, 1.25, s["title"], size_pt=38.0, color=C_INK, bold=True)
            _add_text(slide, 0.60, 2.70, 4.50, 1.12, s["subtitle"], size_pt=16.0, color=C_SUB, bold=False)

            badge_positions = [(0.60, 4.02, 2.22), (2.92, 4.02, 2.18), (0.60, 4.54, 2.22)]
            for (lbl, tone), (bx, by, bw) in zip(s["badges"], badge_positions):
                _, rgb, _ = ACCENT_MAP[tone]
                _add_box(slide, bx, by, bw, 0.40, fill_rgb=C_WHITE, line_rgb=C_SLATE_300, line_pt=0.9, rounded=True, shadow_backing=True)
                _add_text(
                    slide, bx + 0.12, by + 0.05, bw - 0.24, 0.30, f"●  {lbl}",
                    size_pt=10.5, color=rgb, bold=True, valign=MSO_ANCHOR.MIDDLE
                )

            _add_box(slide, 0.60, 5.18, 4.50, 0.68, fill_rgb=C_PILL_BG, line_rgb=C_PILL_BD, line_pt=0.8, rounded=True)
            _add_text(
                slide, 0.74, 5.26, 4.22, 0.52, s["hero_note"],
                size_pt=10.5, color=C_PILL_TXT, bold=True, valign=MSO_ANCHOR.MIDDLE
            )

            _add_framed_screenshot(slide, s, s["window_caption"], left=5.28, top=1.20, width=7.52)

        elif kind == "contrast":
            _add_header_and_footer(slide, s, include_header=True)
            # Left Legacy Silo Panel (Soft Rose Light Card)
            _add_box(slide, 0.55, 1.54, 5.78, 3.84, fill_rgb=C_ROSE_BG, line_rgb=C_ROSE_BD, line_pt=1.0, rounded=True, shadow_backing=True)
            _add_box(slide, 0.55, 1.54, 5.78, 0.05, fill_rgb=C_ROSE, line_rgb=None, rounded=False)
            _add_text(slide, 0.78, 1.70, 5.30, 0.26, "THE OLD WAY  ·  SIX DISCONNECTED TOOLS", size_pt=10.0, color=C_ROSE, bold=True)

            for idx, name in enumerate(s["legacy_silos"]):
                row_i = idx // 3
                col_i = idx % 3
                cx = 0.78 + col_i * 1.82
                cy = 2.12 + row_i * 1.04
                _add_box(slide, cx, cy, 1.54, 0.78, fill_rgb=C_WHITE, line_rgb=C_ROSE_BD, line_pt=0.85, rounded=True)
                _add_text(slide, cx + 0.10, cy + 0.08, 1.34, 0.22, f"0{idx+1}", size_pt=8.5, color=C_ROSE, bold=True)
                _add_text(slide, cx + 0.10, cy + 0.30, 1.34, 0.38, name, size_pt=11.0, color=C_INK, bold=True)
                if col_i < 2:
                    _add_text(slide, cx + 1.55, cy + 0.22, 0.26, 0.34, "✕", size_pt=12.0, color=C_ROSE, bold=True, align=PP_ALIGN.CENTER)

            _add_box(slide, 0.78, 4.28, 5.32, 0.90, fill_rgb=C_ROSE_SUM, line_rgb=None, rounded=True)
            _add_text(slide, 0.92, 4.38, 5.04, 0.70, s["legacy_summary"], size_pt=11.2, color=RGBColor(0x9F, 0x12, 0x39), bold=True, valign=MSO_ANCHOR.MIDDLE)

            # Center VS badge
            vs = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(6.43), Inches(3.22), Inches(0.46), Inches(0.46))
            vs.fill.solid()
            vs.fill.fore_color.rgb = C_WHITE
            vs.line.color.rgb = C_SLATE_300
            vs.line.width = Pt(1.0)
            _add_text(slide, 6.43, 3.28, 0.46, 0.34, "VS", size_pt=9.8, color=C_SUB, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

            # Right Adriti Unified Panel (Luminous Mint-White Card)
            _add_box(slide, 7.00, 1.54, 5.78, 3.84, fill_rgb=C_EM_BG, line_rgb=C_EM_BD, line_pt=1.0, rounded=True, shadow_backing=True)
            _add_box(slide, 7.00, 1.54, 5.78, 0.05, fill_rgb=C_EMERALD, line_rgb=None, rounded=False)
            _add_text(slide, 7.22, 1.70, 5.34, 0.26, "THE ADRITI WAY  ·  ONE LIVE SHIP DIGITAL TWIN", size_pt=10.0, color=C_EMERALD, bold=True)
            _add_box(slide, 7.22, 2.02, 5.34, 0.36, fill_rgb=C_PILL_BG, line_rgb=C_PILL_BD, line_pt=0.8, rounded=True)
            _add_text(
                slide, 7.22, 2.05, 5.34, 0.30, "LIVE UNIFIED VESSEL MODEL  ·  SINGLE SOURCE OF TRUTH",
                size_pt=9.2, color=C_PILL_TXT, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
            )

            for idx, (st_title, st_desc) in enumerate(s["adriti_spokes"]):
                r_i = idx // 2
                c_i = idx % 2
                sx = 7.22 + c_i * 2.72
                sy = 2.50 + r_i * 0.84
                _add_box(slide, sx, sy, 2.60, 0.74, fill_rgb=C_WHITE, line_rgb=C_SLATE_200, line_pt=0.8, rounded=True)
                _add_text(slide, sx + 0.10, sy + 0.08, 2.40, 0.26, f"✓  {st_title}", size_pt=10.5, color=C_EMERALD, bold=True)
                _add_text(slide, sx + 0.10, sy + 0.35, 2.40, 0.34, st_desc, size_pt=9.2, color=C_SUB, bold=False)

            _add_box(slide, 7.22, 4.28, 5.34, 0.90, fill_rgb=C_EM_SUM, line_rgb=None, rounded=True)
            _add_text(slide, 7.36, 4.38, 5.06, 0.70, s["adriti_summary"], size_pt=11.0, color=RGBColor(0x06, 0x5F, 0x46), bold=True, valign=MSO_ANCHOR.MIDDLE)

            # Bottom 3 Pure-White Stat Tiles
            for idx, (val, lbl, sub, tone) in enumerate(s["stats"]):
                _, rgb, _ = ACCENT_MAP[tone]
                tx = 0.55 + idx * 4.16
                _add_box(slide, tx, 5.58, 3.91, 1.24, fill_rgb=C_WHITE, line_rgb=C_SLATE_200, line_pt=0.9, rounded=True, shadow_backing=True)
                _add_box(slide, tx, 5.58, 3.91, 0.05, fill_rgb=rgb, line_rgb=None, rounded=False)
                _add_text(slide, tx + 0.18, 5.72, 3.55, 0.44, val, size_pt=22.0, color=rgb, bold=True)
                _add_text(slide, tx + 0.18, 6.18, 3.55, 0.26, lbl, size_pt=11.5, color=C_INK, bold=True)
                _add_text(slide, tx + 0.18, 6.44, 3.55, 0.28, sub, size_pt=9.8, color=C_SUB, bold=False)

        elif kind == "pipeline":
            _add_header_and_footer(slide, s, include_header=True)
            card_w = 1.84
            gap_w = 0.238
            for idx, (code, st_title, st_desc, tone) in enumerate(s["stages"]):
                _, rgb, _ = ACCENT_MAP[tone]
                cx = 0.55 + idx * (card_w + gap_w)
                in_spiral = code in ("02", "03", "04")
                fill_c = C_AMB_BG if in_spiral else C_WHITE
                line_c = C_AMBER if in_spiral else C_SLATE_200
                _add_box(slide, cx, 1.66, card_w, 3.40, fill_rgb=fill_c, line_rgb=line_c, line_pt=0.95, rounded=True, shadow_backing=True)
                _add_box(slide, cx, 1.66, card_w, 0.055, fill_rgb=rgb, line_rgb=None, rounded=False)
                _add_text(slide, cx + 0.14, 1.84, card_w - 0.28, 0.24, f"STAGE {code}", size_pt=9.5, color=rgb, bold=True)
                _add_text(slide, cx + 0.14, 2.14, card_w - 0.28, 0.58, st_title, size_pt=14.0, color=C_INK, bold=True)
                _add_text(slide, cx + 0.14, 2.80, card_w - 0.28, 1.45, st_desc, size_pt=11.0, color=C_SUB, bold=False)
                tag_lbl = "SPIRAL CORE" if in_spiral else ("FOUNDATION" if code == "01" else ("OPERABILITY" if code == "05" else "DELIVERY"))
                _add_text(slide, cx + 0.14, 4.62, card_w - 0.28, 0.26, tag_lbl, size_pt=8.5, color=C_MUTED, bold=True)
                if idx < 5:
                    _add_text(
                        slide, cx + card_w, 3.12, gap_w, 0.40, "→",
                        size_pt=15.0, color=C_BLUE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
                    )

            spiral_x = 0.55 + 1 * (card_w + gap_w)
            spiral_w = 3 * card_w + 2 * gap_w
            _add_box(slide, spiral_x, 5.16, spiral_w, 0.28, fill_rgb=C_AMB_SUM, line_rgb=C_AMBER, line_pt=0.9, rounded=True)
            _add_text(
                slide, spiral_x, 5.17, spiral_w, 0.26,
                "▲   ITERATIVE CLOSED-LOOP SPIRAL (STAGES 02 – 04)   ▲",
                size_pt=8.8, color=RGBColor(0x92, 0x40, 0x0E), bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
            )

            _add_box(slide, 0.55, 5.54, 12.23, 1.24, fill_rgb=C_WHITE, line_rgb=C_AMB_BD, line_pt=1.1, rounded=True, shadow_backing=True)
            _add_box(slide, 0.78, 5.78, 3.92, 0.76, fill_rgb=C_AMB_SUM, line_rgb=C_AMBER, line_pt=0.9, rounded=True)
            _add_text(
                slide, 0.88, 5.84, 3.72, 0.64, f"⇄  {s['spiral_title']}",
                size_pt=10.2, color=RGBColor(0x92, 0x40, 0x0E), bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
            )
            _add_text(
                slide, 4.92, 5.72, 7.62, 0.88, s["spiral_desc"],
                size_pt=12.8, color=C_INK, bold=False, valign=MSO_ANCHOR.MIDDLE
            )

        elif kind == "feature":
            _add_header_and_footer(slide, s, include_header=True)
            # Left column: 3 Elevated Pure-White Cards with 3pt Accent Bars
            for idx, (ctitle, cdesc, tone) in enumerate(s["cards"]):
                _, rgb, _ = ACCENT_MAP[tone]
                cy = 1.56 + idx * 1.79
                _add_box(slide, 0.55, cy, 3.82, 1.62, fill_rgb=C_WHITE, line_rgb=C_SLATE_200, line_pt=0.9, rounded=True, shadow_backing=True)
                _add_box(slide, 0.55, cy, 0.055, 1.62, fill_rgb=rgb, line_rgb=None, rounded=False)
                _add_text(slide, 0.76, cy + 0.14, 3.44, 0.22, f"0{idx+1}", size_pt=9.5, color=rgb, bold=True)
                _add_text(slide, 0.76, cy + 0.38, 3.44, 0.36, ctitle, size_pt=14.0, color=C_INK, bold=True)
                _add_text(slide, 0.76, cy + 0.78, 3.44, 0.72, cdesc, size_pt=11.2, color=C_SUB, bold=False)

            # Right column: Huge 62.1% Light-Silver Framed Screenshot
            _add_framed_screenshot(slide, s, s["window_caption"], left=4.52, top=1.56, width=8.28)

        elif kind == "comparator":
            _add_header_and_footer(slide, s, include_header=True)
            for idx, (kval, ktitle, kdesc, tone) in enumerate(s["kpis"]):
                _, rgb, _ = ACCENT_MAP[tone]
                kx = 0.55 + idx * 4.16
                _add_box(slide, kx, 1.50, 3.91, 0.98, fill_rgb=C_WHITE, line_rgb=C_SLATE_200, line_pt=0.9, rounded=True, shadow_backing=True)
                _add_box(slide, kx, 1.50, 3.91, 0.05, fill_rgb=rgb, line_rgb=None, rounded=False)
                _add_text(slide, kx + 0.16, 1.62, 1.65, 0.72, kval, size_pt=19.5, color=rgb, bold=True, valign=MSO_ANCHOR.MIDDLE)
                _add_text(slide, kx + 1.84, 1.62, 1.95, 0.30, ktitle, size_pt=12.0, color=C_INK, bold=True)
                _add_text(slide, kx + 1.84, 1.93, 1.95, 0.46, kdesc, size_pt=9.5, color=C_SUB, bold=False)

            l_title, l_desc = s["left_callout"]
            r_title, r_desc = s["right_callout"]

            _add_box(slide, 0.55, 3.62, 2.48, 2.15, fill_rgb=C_WHITE, line_rgb=C_AMB_BD, line_pt=1.0, rounded=True, shadow_backing=True)
            _add_box(slide, 0.55, 3.62, 2.48, 0.05, fill_rgb=C_AMBER, line_rgb=None, rounded=False)
            _add_text(slide, 0.70, 3.78, 2.18, 0.42, l_title, size_pt=11.0, color=C_AMBER, bold=True)
            _add_text(slide, 0.70, 4.26, 2.18, 1.35, l_desc, size_pt=10.5, color=C_SUB, bold=False)

            _add_framed_screenshot(slide, s, s["window_caption"], left=3.18, top=2.56, width=6.96)

            _add_box(slide, 10.30, 3.62, 2.48, 2.15, fill_rgb=C_WHITE, line_rgb=C_EM_BD, line_pt=1.0, rounded=True, shadow_backing=True)
            _add_box(slide, 10.30, 3.62, 2.48, 0.05, fill_rgb=C_EMERALD, line_rgb=None, rounded=False)
            _add_text(slide, 10.45, 3.78, 2.18, 0.42, r_title, size_pt=11.0, color=C_EMERALD, bold=True)
            _add_text(slide, 10.45, 4.26, 2.18, 1.35, r_desc, size_pt=10.5, color=C_SUB, bold=False)

        elif kind == "closing":
            _add_header_and_footer(slide, s, include_header=True)
            _add_text(slide, 0.72, 1.52, 2.50, 0.26, "CAPABILITY", size_pt=9.5, color=C_MUTED, bold=True)
            _add_text(slide, 3.35, 1.52, 4.30, 0.26, "LEGACY DISCONNECTED TOOLS", size_pt=9.5, color=C_MUTED, bold=True)
            _add_text(slide, 7.90, 1.52, 4.75, 0.26, "ADRITI MARITIME STUDIO", size_pt=9.5, color=C_EMERALD, bold=True)

            for idx, (cap, leg, adr) in enumerate(s["rows"]):
                ry = 1.84 + idx * 0.78
                _add_box(slide, 0.55, ry, 12.23, 0.68, fill_rgb=C_WHITE, line_rgb=C_SLATE_200, line_pt=0.85, rounded=True, shadow_backing=True)
                _add_text(slide, 0.72, ry + 0.12, 2.50, 0.44, cap, size_pt=12.0, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE)
                _add_text(slide, 3.35, ry + 0.12, 4.35, 0.44, f"✕  {leg}", size_pt=10.8, color=C_MUTED, bold=False, valign=MSO_ANCHOR.MIDDLE)
                _add_box(slide, 7.78, ry + 0.08, 4.88, 0.52, fill_rgb=C_EM_BG, line_rgb=C_EM_BD, line_pt=0.85, rounded=True)
                _add_text(slide, 7.92, ry + 0.10, 4.62, 0.48, f"✓  {adr}", size_pt=11.0, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE)

            # Bottom Luminous Sky-Emerald CTA Banner
            _add_box(slide, 0.55, 5.88, 12.23, 0.94, fill_rgb=C_PILL_BG, line_rgb=C_PILL_BD, line_pt=1.1, rounded=True, shadow_backing=True)
            _add_box(slide, 0.78, 6.12, 2.78, 0.46, fill_rgb=C_BLUE, line_rgb=None, rounded=True)
            _add_text(
                slide, 0.78, 6.14, 2.78, 0.42, s["cta_kicker"],
                size_pt=9.2, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE
            )
            _add_text(
                slide, 3.76, 6.02, 8.82, 0.66, s["cta_text"],
                size_pt=12.5, color=C_INK, bold=True, valign=MSO_ANCHOR.MIDDLE
            )

        notes_slide = slide.notes_slide
        notes_slide.notes_text_frame.text = s["speaker_notes"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


def audit_pptx_geometry_and_text(pptx_path: Path) -> Tuple[int, int]:
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == 12, f"Expected 12 PPTX slides, found {len(prs.slides)}"
    sw_in = prs.slide_width.inches
    sh_in = prs.slide_height.inches
    total_shapes = 0
    for idx, sl in enumerate(prs.slides, start=1):
        # Verify luminous light background on EVERY slide
        bg_rgb = sl.background.fill.fore_color.rgb
        assert bg_rgb[0] >= 245 and bg_rgb[1] >= 248 and bg_rgb[2] >= 250, f"Slide {idx} is not Light bg: {bg_rgb}"
        for shp in sl.shapes:
            total_shapes += 1
            l_in = shp.left.inches
            t_in = shp.top.inches
            w_in = shp.width.inches
            h_in = shp.height.inches
            assert l_in >= -0.02 and t_in >= -0.02, f"Slide {idx} shape negative pos ({l_in:.2f}, {t_in:.2f})"
            assert l_in + w_in <= sw_in + 0.08, f"Slide {idx} shape exceeds right edge ({l_in + w_in:.2f} > {sw_in:.2f})"
            assert t_in + h_in <= sh_in + 0.08, f"Slide {idx} shape exceeds bottom edge ({t_in + h_in:.2f} > {sh_in:.2f})"
            if shp.has_text_frame:
                txt = shp.text_frame.text
                for pat in FORBIDDEN_SLIDE_MATH:
                    assert not re.search(pat, txt), f"PPTX Slide {idx} has variable soup ({pat}) in '{txt}'"
                for pat in FORBIDDEN_GLOBAL_BUZZWORDS:
                    assert not re.search(pat, txt, flags=re.IGNORECASE), f"PPTX Slide {idx} has buzzword ({pat}) in '{txt}'"
        notes_txt = sl.notes_slide.notes_text_frame.text or ""
        assert len(notes_txt) > 40, f"PPTX Slide {idx} missing substantive speaker notes"
        for pat in FORBIDDEN_GLOBAL_BUZZWORDS:
            assert not re.search(pat, notes_txt, flags=re.IGNORECASE), f"PPTX Slide {idx} notes buzzword ({pat})"
    return len(prs.slides), total_shapes


def main() -> None:
    verify_slide_copy_specs()

    docs_dir = REPO_ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    html_primary = docs_dir / "Adriti_Maritime_Studio_Naval_Client_Presentation.html"
    pptx_primary = docs_dir / "Adriti_Maritime_Studio_Naval_Client_Presentation.pptx"

    html_content = build_html_deck()
    html_no_b64 = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "DATA_URI", html_content)
    for pat in FORBIDDEN_GLOBAL_BUZZWORDS:
        m = re.search(pat, html_no_b64, flags=re.IGNORECASE)
        assert not m, f"HTML deck contains forbidden buzzword: {m.group(0)}"

    html_primary.write_text(html_content, encoding="utf-8")
    build_pptx_deck(pptx_primary)
    n_slides, n_shapes = audit_pptx_geometry_and_text(pptx_primary)

    pkg_root = WDB_ROOT / "Latest_v0.37.0_Studio_Packages"
    mirror_dirs = [pkg_root]
    demo_pack = pkg_root / "Adriti_Maritime_Studio_Client_Demo_Pack"
    if demo_pack.is_dir():
        mirror_dirs.append(demo_pack)
        if (demo_pack / "docs").is_dir():
            mirror_dirs.append(demo_pack / "docs")

    for md in mirror_dirs:
        md.mkdir(parents=True, exist_ok=True)
        shutil.copy2(html_primary, md / html_primary.name)
        shutil.copy2(pptx_primary, md / pptx_primary.name)

    print(f"[OK] Built Luminous Light HTML: {html_primary} ({html_primary.stat().st_size / 1e6:.2f} MB)")
    print(f"[OK] Built Luminous Light PPTX: {pptx_primary} ({pptx_primary.stat().st_size / 1e6:.2f} MB) — {n_slides} slides, {n_shapes} shapes verified")


if __name__ == "__main__":
    main()
