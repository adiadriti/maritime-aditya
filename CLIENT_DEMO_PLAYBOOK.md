# Adriti Maritime Studio (v0.46.0) — 6-Stage Naval Client Demo Playbook

> [!TIP]
> **Instant Pre-Solved Naval & Tow-Tank Showcases**: Launching `Adriti_Maritime_Studio.exe` inside `Adriti_Maritime_Studio_v0.46.0_Client_Demo_Pack` boots immediately into a ready-to-demonstrate workspace, with **1-Click Naval Surface Combatant (`DTMB 5415 · 142 m · Twin Z=5 Stealth CPP`)** and pre-solved VOF/MRF showcases available offline with zero solver wait time.

---

## 1. Pre-Call 60-Second Checklist

1. **Instant Launch**: Double-click `Launch_Client_Demo.bat` or `Adriti_Maritime_Studio.exe`.
2. **Fresh Presentation Workstation**: Extract `Adriti_Maritime_Studio_v0.46.0_Final_Release.zip` and launch `Adriti_Maritime_Studio.exe` once before screen-sharing so the local Python environment check completes ahead of the briefing. *(No Ansys license checkout is required during the live walkthrough unless you choose to launch a fresh viscous CFD solve.)*
3. **24-Slide Adriti Maritime Studio v0.46.0 Client Showcase**: Open `Adriti_Maritime_Studio_v0.46.0_Client_Showcase.pptx` or `Adriti_Maritime_Studio_v0.46.0_Client_Showcase.pdf` (bundled directly in this folder alongside `Launch_Client_Demo.bat`) alongside the live Studio.
4. **In-App Equation & Standards Guide**: Press `F1` at any point to dock the **64-topic Context-Synced Studio Help & Theory Guide** alongside any stage.

---

## 2. Minute-by-Minute Walkthrough (`20-Minute` Causal 6-Stage Naval Track)

```mermaid
flowchart LR
    S1["00:00–03:30
1 · Hull, Appendages
& Intact GZ(phi)"] --> S2["03:30–06:30
2 · Towed Resistance,
Squat & 3-Comp Wake"]
    S2 --> S3["06:30–11:30
3 · Twin Stealth CPP,
Servo, Rudder & URN"]
    S3 --> S4["11:30–14:30
4 · 2-Pass Spiral,
Provenance & Sign-Off"]
    S4 --> S5["14:30–18:00
5 · CPP Crash-Stop &
STANAG / SHOL Polar"]
    S5 --> S6["18:00–20:00
6 · Master Dossiers,
GCI & EFD Validation"]
```

### Stage 1 (`Ctrl+1`) · Hull, Naval Appendages & Intact Stability (`00:00 – 03:30`)
- **1-Click DTMB 5415 Naval Combatant**:
  - Click **`Load Naval Combatant (DTMB 5415 · Twin CPP)`** in the Guided Onboarding bar (or TopBar **Project Menu**).
  - Orbit the watertight `1:1` full-scale `142.0 m` combatant hull (`Δ = 8,646.4 t`, `T = 6.15 m`, `C_B = 0.506`) showing the submerged bow sonar dome, immersed transom, and 3D inflow velocity vector.
- **Naval Appendages, Stability & Interactive Pre-Mesh**:
  - Expand **Step 2B · Appendages & Roll-Damping Surfaces** to show twin V-struts, shafts, bossings, bilge keels, twin rudders, and active fin stabilizers (`ITTC 7.5-02-03-01.4` `(1 - β) C_AppM` scaling).
  - Highlight the **Sectional Area Curve**, **Intact Stability Righting Arm `GZ(φ)`** (`GM_T = 1.996 m`), and click **`Preview Mesh`** to slice through the `1.81M`-cell octree/hexcore preview (`y_1 = 1.27 mm`). Note how shaft brake power `P_B` and `IMO EEDI/CII` are causally deferred to Stage 4.

### Stage 2 (`Ctrl+2`) · Towed Resistance, Squat, Form Factor & 3D Wake (`03:30 – 06:30`)
- **Rigorous Attitude, Form-Factor & Wave Safeguards**:
  - Show the **Attitude Mode** selector (`Single-Mesh Quasi-Static Squat` tilting the open-channel free surface without CAD remeshing, plus `2-DOF DFBI`) and **Form-Factor `(1+k)`** selector (`Prohaska`, `Double-Body RANS`, and `Naval Transom k=0`).
  - Toggle **Open-Channel Incident Waves** (`WMO SS 4–5` Stokes-5 / JONSWAP) to highlight the automatic **ITTC Wave-DFBI Guard** and bow-sector **`STAWAVE-2` (`135°–225°`) / `SNNM`** gate.
  - Inspect 3D flow slices, vortex cores, and the tilted shaft-plane 3-component nominal wake `(w_x, w_t, w_r)`, then click **`3 · Propulsor →`**.

### Stage 3 (`Ctrl+3`) · Wake-Adapted Twin Stealth CPP, 7-Curve Parametric Engine, Hub-Servo & URN (`06:30 – 11:30`)
- **Twin 5-Blade Stealth CPP, Conformal Circular Palms & Rudder Scantlings**:
  - Orbit the **Twin Outward-Turning 5-Blade Cu3 Nickel-Al Bronze CPP** rotors (`D = 5.14 m`, `η_0 = 0.666`, conformal bolted circular blade-palm collars & truncated boss cap), switch live across all **5 Hub Shapes × 5 Boss/Fairwater Cap Shapes** (including PBCF hub fins, Costa bulb, and spherical CPP hubs), and inspect **Twisted-LE Rudders** (`Step 2B`, visible across Guided, Standard, and Expert tiers).
  - Click **`Compare 3D: Before vs. After`** to contrast the legacy 4-blade baseline naval propeller (`55.3%` η, `13.21 kPa` pulse) against the wake-adapted 5-blade stealth CPP (`66.6%` η, `-821.0 kW` shaft power cut per shaft, `0.90 kPa` pulse).
- **Step 2C · 7-Curve Parametric Radial Distribution, Kappel Tip-Rake & 1-Click Auto-Optimizer**:
  - Open **Step 2C · Parametric Radial Curves & Tip-Rake** to inspect all 7 parametric cylindrical & 2D hydrofoil laws (`Pitch P/D`, `Chord c/D`, `Balanced Skew`, `Generator Rake & Kappel / CLT Endplate Tip-Rake x_tip/D`, monotonic `10·t_max/D`, `Camber f_0/c`, and radial 2D hydrofoil section blending) with explicit 5-point `C²` B-spline control polygons and the **10-Stage Propulsion Design Procedure (`10/10 PASS`)** provenance checklist.
  - Click **`Auto-Optimize 7 Curves + Tip-Rake`** (`Balanced Power & Pulse`, `Minimum Shaft Power`, or `Cavitation & Acoustic Stealth`) to execute a joint 7-curve + endplate tip-rake multi-objective search certified by 3D Morino BEM matched-thrust re-trim, unsteady cavitation/URN, curved `Tet10` solid FEM, and the 5-Gate Independent Audit.
- **`CPP & Servo` Mechanics, `ISO 17208-1` URN & `Tet10` Solid FEM**:
  - Open the **`CPP & Servo`** right-dock tab: click across the 4 naval mission pills (**Flank Sprint 100%**, **Sustained Cruise 80%**, **ASW Tow / Endurance 55%**, **Quiet Patrol / Loiter 35%**) to articulate 3D blade pitch live while reviewing `+31.7%` weighted fuel saving vs. fixed-RPM PTO, `607.7 mm` clash-free reversal clearance, `Ø790 mm / 115 bar` hub servo, `94.6 kW` SOLAS `15 s` HPU, and `8×M60` palm bolts (`SF 28.1`).
  - Toggle **`ISO 17208-1 RNL` ↔ `ISO 17208-2 SL`** on the URN spectrum (`+19.0 dB` `DNV SILENT-E` margin) and inspect 3D face-normal-traction **`Tet10` Solid FEM** (`SF 4.76`), **1/Z Periodic Ansys Fluent rotor setups**, plus untessellated **`STEP AP242` / `IGES 5.3` / Rhino `.3dm`** CAD (monobloc FPP or individual 5-axis CNC CPP blade+palm in Hot or `Unloaded CNC` cold-jig states).

### Stage 4 (`Ctrl+4`) · Coupled Self-Propulsion, 2-Pass Spiral & Sign-Off (`11:30 – 14:30`)
- **Closed-Loop 2-Pass Spiral & Provenance Tier DAG**:
  - Click **`Run 2-Pass Coupled Spiral (Fast BEM + SFC)`** to converge hull–propulsor interaction (`w_TS = 0.095`, `t = 0.085`, `η_H = 1.011`, `η_R = 1.012`, `η_D = 69.7%`).
  - Point out the separated **Calm-Trial `P_D` (`6,001 kW`)** vs. **Service `P_B` (`7,006 kW` with `+15%` sea margin)**, `IMO EEDI/CII Grade A` sign-off, **`T1 / T2 / T3` Provenance Badges** (which automatically flag `STALE` if upstream hull or blade inputs change), and the **Option-3 Extensibility Architecture** drawer.

### Stage 5 (`Ctrl+5`) · 6-DOF Twin-MMG Maneuvering, CPP Crash-Stop & SHOL Polar (`14:30 – 18:00`)
- **3D Panel `M_A(0)`, Rudder-Jam Survivability & Live CPP Crash-Stop Replay**:
  - Highlight `3D Double-Body Hess-Smith M_A(0)` and `Twin Diff ΔRPM` / `Rudder Jam δ_jam` survivability controls.
  - Open **`2 · Crash-Stop (4-Quadrant)`** and click **`3D Replay Crash-Stop`** to watch the twin CPP blades slew to `-25.8°` astern in 3D waves, halting the `142 m` combatant in **`1.33 L` (`189.5 m`, `32.0 s`)**.
- **`NATO STANAG 4154 Ed. 3` & `360°` Flight-Deck Helicopter `SHOL` Polar**:
  - Open **`4 · 360° Seakeeping Polar`** (`24`-panel 2D Frank Close-Fit + `2.5D` high-speed strip theory). Review `Keel Slams / Hour`, `Deck Wetness / Hour`, and `Bridge MII / min`, then toggle **`Hull STANAG Polar` ↔ `Flight-Deck SHOL Polar`** to display the `360°` helicopter launch/recovery envelope.

### Stage 6 (`Ctrl+6`) · Master Dossiers, Studies, Combined GCI & EFD Validation (`18:00 – 20:00`)
- **Unified Naval Master Dossier & EFD Benchmarks**:
  - Toggle **Dark Studio Mode** and press `F1`. Show the **Unified Ship–Propulsor Engineering Dossier** (`HTML` + `PDF` + `ZIP`) containing the 6-Stage Provenance Ledger, 2-Pass Spiral, Naval Appendages, 4-Mode CPP & Servo charts, and `360°` `SHOL` Polar, plus the 3 bundled **CFD vs. EFD Validation Reports** (`UTokyo Wigley`, `DTMB P4119`, `MARIN Ka 4-70 + Kort 19A`).

---

## 3. Recommended Live Demo Actions vs. Offline Solver Runs

| Action During Live Briefing | Response Speed | Ansys License Needed? | Recommendation |
| :--- | :--- | :--- | :--- |
| Switch Stages `Ctrl+1..6` or load `DTMB 5415` / Tow-Tank Showcases | Immediate | No | **Perform live freely** |
| Scrub Draft/Trim, `±35°` Rudder Helm, `CPP Δφ` Pitch, Mission Pills, `X-Ray` | Real-time interactive | No | **Perform live freely** |
| Click **`Run 2-Pass Coupled Spiral (Fast BEM + SFC)`** in Stage 4 | Few seconds | No | **Great live highlight** |
| Launch **3D Crash-Stop Replay**, **ILOS Replay**, or toggle **`SHOL Polar`** | Immediate | No | **Great live highlight** |
| Open **Unified Master Dossier (`HTML` / `PDF`)** or `F1` Theory Guide | Immediate | No | **Strong closing moment** |
| Launch full **PyFluent VOF / 3D Rotor MRF Solve** | Multi-minute HPC run | Yes (Ansys Fluent) | **Use pre-solved showcases live** |
