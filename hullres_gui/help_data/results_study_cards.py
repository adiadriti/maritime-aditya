"""Card '?' help items for Results, Runs, and Checks pages."""

from __future__ import annotations

RESULTS_STUDY_CARD_TOPIC: dict[str, str] = {
    'CFD COEFFICIENTS (POST STAGE)': 'res_coefficients',
    'REPORTS': 'rep_page',
    'FULL-SCALE EXTRAPOLATION (ITTC-78) AND HOLTROP BASELINE': 'res_coefficients',
    'RESISTANCE CURVE — SPEED SWEEP': 'res_curve',
    'WALL Y+ ON THE HULL': 'res_yplus',
    'NOMINAL WAKE AT THE PROPELLER PLANE': 'res_wake',
    'PROPELLER: SELF-PROPULSION AND DESIGN DATA': 'res_propeller',
    'MESH REFINEMENT STUDY (GCI)': 'res_refinement',
    'MESH SEQUENCE': 'res_sequence',
    'THEORY AND CFD SIDE BY SIDE': 'res_theory',
    'WAVE PROFILE ON THE HULL': 'res_wave_profile',
    'RESULTS ON THE GEOMETRY': 'res_views',
    'SCENES WITH THEIR CHARTS': 'res_views',
    'FLOW AROUND THE HULL': 'res_flow',
    'CENTRE OF GRAVITY, STABILITY AND MOMENTS': 'res_moments',
    'RUN DATABASE': 'runs_page',
    'COMPARE SELECTED RUNS': 'runs_page',
    'SET-UP CHECKS': 'chk_page',
    'ENVIRONMENT: PACKAGES, ANSYS 2026 R1, LICENCE, GRAPHICS': 'chk_env',
}

RESULTS_STUDY_ITEMS: dict[str, list[tuple[str, str, str]]] = {
    'CFD COEFFICIENTS (POST STAGE)': [
        ('Domain', '',
         'Whether the run used a half domain (one side of the ship with a symmetry plane) or a full domain. For a half domain the '
         'forces below are already doubled to the whole ship.'),
        ('C_T (CFD)', 'Total resistance coefficient',
         'The total resistance made dimensionless: C_T = R_T / (½ρV²S), with ρ the water density, V the speed and S the wetted '
         'surface at rest. It lets hulls of different size be compared: typical values are 0.003 to 0.006 for models and 0.0015 to '
         '0.003 for ships. In the CFD it is the sum of friction and pressure, C_T = C_F + C_P.'),
        ('C_F (CFD shear)', 'Frictional resistance coefficient, from the wall shear stress computed by the CFD',
         'The part of the resistance that comes from water rubbing along the hull, divided by ½ρV²S. For most ships at moderate '
         "speed it is 60 to 85 % of the total. It should be 2 to 10 % above the value of the ITTC-57 line in the row 'C_F ITTC-57' "
         'below.'),
        ('C_P (CFD pressure)', 'Pressure resistance coefficient, from the pressure computed by the CFD',
         'The part of the resistance that comes from pressure pushing on the hull, divided by ½ρV²S. It contains the resistance '
         'from making waves and the pressure loss due to viscosity, and it is the part that depends on the shape of the hull.'),
        ('C_R = C_T − C_F', 'Residuary resistance coefficient',
         "What is left of the total after the friction is taken away, here with the CFD's own friction. In model testing this part "
         'is kept the same between model and ship at equal Froude number.'),
        ('C_F ITTC-57', 'Frictional resistance coefficient from the 1957 friction line of the International Towing Tank Conference',
         'The standard friction coefficient of a smooth surface at the Reynolds number of the run, 0.075 / (log₁₀ Re − 2)². It is '
         'the yardstick for the CFD friction above.'),
        ('C_W estimate', 'Wave resistance coefficient (estimate)',
         'An estimate of the part of the resistance spent on making the wave pattern: C_W ≈ C_T − (1 + k) × C_F, with C_T from the '
         'CFD, C_F from the ITTC-57 line and the form factor (1 + k) from Holtrop-Mennen (the next row). It is zero at very low '
         'speed and grows quickly above Fn 0.25. Treat the value as an estimate: it inherits the uncertainty of the form factor.'),
        ('(1+k) Holtrop', 'Form factor from the Holtrop-Mennen method',
         'The ratio of the viscous resistance of the hull to the friction of a flat plate of the same length and area; a fuller '
         'hull has a larger k. Slender hulls 1.05 to 1.15, cargo ships 1.15 to 1.30. The value comes from an empirical formula, not'
         ' from the CFD.'),
        ('R_T full ship [N]', 'Total resistance of the whole ship',
         "The still-water resistance force in newtons for the complete hull, both sides. 'Full ship' means the whole hull at the "
         'size that was run, not a model result scaled up to the real ship.'),
        ('P_E [W]', 'Effective power',
         'The power needed to tow the hull at this speed, in watts: P_E = R_T × V. Dividing it by the propulsive efficiency (0.5 to'
         ' 0.75) gives the power the engine must deliver to the propeller.'),
        ('Holtrop R_T [N]', 'Total resistance from the Holtrop-Mennen method',
         'The resistance estimated by Holtrop-Mennen, a set of formulas fitted to hundreds of model tests, from the main dimensions'
         ' and form coefficients of the hull. It is a baseline to compare the CFD with; expect agreement within about 10 % for '
         'conventional ships.'),
        ('Holtrop C_T', 'Total resistance coefficient from the Holtrop-Mennen method',
         'The same empirical estimate as a coefficient, to compare directly with C_T (CFD).'),
        ('Fluent cd_drag', 'Drag coefficient reported by Fluent',
         'The drag coefficient that Fluent itself recorded at the last iteration. It should agree with C_T (CFD), which the program'
         ' computes from the forces; a difference points to a problem in the reference values.'),
        ('Fluent cf_friction', 'Friction coefficient reported by Fluent',
         'The friction coefficient that Fluent recorded at the last iteration. It should agree with C_F (CFD shear).'),
        ('Vertical force [N, up +]', '',
         'The vertical force of the flow on the hull in newtons, with the buoyancy at rest taken away; positive is upwards. At '
         'moderate speeds it is usually negative: the moving hull is pulled down, which makes a free ship sink a little under way.'),
        ('Pitch moment about the LCG on the waterline [N·m, bow up +]', 'LCG = longitudinal centre of gravity',
         'The turning moment of the flow that tilts the hull fore and aft, in newton-metres, with the part at rest taken away; '
         'positive lifts the bow. It is taken about the centre of gravity; when the height KG is not given, as here, about the '
         'point at the LCG on the still waterline.'),
        ('Pitch moment about the CG [N·m, bow up +]', 'CG = centre of gravity',
         'The same row when the height of the centre of gravity (KG) is given: the moment is then taken about the centre of gravity'
         ' itself.'),
        ('Pitch moment about midship [N·m, bow up +]', '',
         'The same row for results without centre-of-gravity data: the moment is then taken about midship.'),
        ('Sinkage est. [m, down +]', 'Estimated sinkage (est. = estimated)',
         'How much deeper the hull would float under way if it were free to move, in metres at midship; positive is down. The run '
         'holds the hull fixed, and this is estimated from the vertical force. Typical values are 0.1 to 0.3 % of the length at Fn '
         '0.25 to 0.3.'),
        ('Trim est. [deg, bow down +]', 'Estimated trim (est. = estimated)',
         'The fore-and-aft tilt the hull would take under way if it were free, in degrees; positive is bow down. It is estimated '
         'from the pitch moment. Above about half a degree, a second run with that trim modelled is worthwhile.'),
        ('Cells', '', 'The number of cells in the mesh of this run.'),
        ('OPEN REPORT FOLDER', '',
         "Opens the output folder of the run in the file explorer. The reports are in its 'report' subfolder and the result files "
         "in 'post'."),
        ('RELOAD RESULTS', '',
         'Reads the result files of the output folder again and refreshes every card of this page, for example after the post stage'
         ' was run again.'),
    ],
    'REPORTS': [
        ('BUILD REPORTS', '',
         'Writes the reports ticked below into the report folder, from the latest post-processed results. They are built in the '
         'background; the log says when they are written.'),
        ('OPEN PDF', 'PDF = portable document format', 'Opens the newest PDF report of this run.'),
        ('OPEN HTML', 'HTML = hypertext markup language, the format of web pages',
         'Opens the newest HTML report of this run in the web browser.'),
        ('OPEN POWERPOINT', '', 'Opens the newest PowerPoint deck of this run.'),
        ('REPORT FOLDER', '', "Opens the folder that holds the reports and, under 'data', the numbers behind every chart."),
        ('PDF report (reportlab)', '',
         'Ticked: a PDF document for printing and filing is built. reportlab is the name of the software library that writes it.'),
        ('interactive HTML report', '',
         'Ticked: a web page is built in which every chart can be zoomed and hovered for values and the solution is shown in 3-D. '
         'By default it is a single file that opens without an internet connection.'),
        ('PowerPoint deck (python-pptx)', '',
         'Ticked: a slide deck is built, ready to present: a title slide, the conditions, the key results with the verdict, then '
         'one picture per slide (hydrostatics, convergence, forces, sinkage and trim, the scenes on the geometry, the free surface '
         "over the wave profile, y+) and the checks. Every picture's full caption is in the slide's notes. python-pptx is the "
         'library that writes it.'),
    ],
    'FULL-SCALE EXTRAPOLATION (ITTC-78) AND HOLTROP BASELINE': [
        ('enable ITTC-78 full-scale ship extrapolation', 'ITTC-78 = 1978 International Towing Tank Conference performance prediction method',
         'Ticked: the post stage extrapolates model-scale CFD resistance to the full-scale ship using the ITTC-78 method with form '
         'factor (1+k), Townsin roughness allowance and optional air resistance.'),
        ('Scale ratio λ', 'λ = L_ship / L_model',
         'Geometric scale ratio between the full-scale ship and the CFD model for ITTC-78 extrapolation.'),
        ('Hull roughness k_s', 'Equivalent sand-grain hull surface roughness in micrometres',
         'Average hull roughness k_s of the full-scale ship in micrometres (150 μm is the standard new-building value in ITTC-78).'),
        ('Form factor 1+k', '',
         "Three-dimensional viscous form factor (1+k) for ITTC-78 extrapolation. Leave at 'Holtrop (auto)' to estimate 1+k from "
         'Holtrop-Mennen, or enter a value from a low-speed / Prohaska run.'),
        ('Transverse air area', 'A_XV, projected above-water transverse area',
         'Projected transverse area of the hull and superstructure above the waterline, in square metres, for the ITTC-78 '
         "air-resistance allowance ('none (0)' omits air drag)."),
        ('Air drag coefficient C_DA', 'C_DA = air resistance coefficient',
         'Aerodynamic drag coefficient on the transverse above-water area in ITTC-78 (default 0.8).'),
        ('Holtrop stern shape C_stern', '',
         'Holtrop-Mennen stern-shape parameter: −25 for pram with gondola, −10 for V-shaped sections, 0 for normal sections, +10 '
         'for U-shaped sections with Hogner stern.'),
        ('include correlation allowance C_A in Holtrop baseline', 'C_A = model-ship correlation allowance',
         'Ticked: includes the model-ship correlation allowance C_A in the Holtrop-Mennen baseline curve (keep unticked for smooth '
         'model-scale CFD comparisons).'),
    ],
    'RESISTANCE CURVE — SPEED SWEEP': [
        ('Holtrop range', '',
         'The lowest and highest speed, in knots, over which the Holtrop-Mennen estimate (the empirical baseline) is drawn in the '
         'charts below. It is set automatically from the design speed and the sweep until you change it.'),
        ('UPDATE', '', 'Redraws the charts with the range typed beside it.'),
        ('Total resistance R_T', '',
         'A chart of the resistance force in newtons against the speed in knots: the Holtrop-Mennen curve in grey, the CFD result '
         'at the design speed as a red point and the CFD sweep in blue. The resistance should rise smoothly and ever faster.'),
        ('Coefficients against Fn', 'Fn = Froude number',
         'A chart of C_T, C_F and C_P against the Froude number, with the Holtrop-Mennen curve and the ITTC-57 friction line. Humps'
         ' and hollows of C_T show where the bow and stern waves add up or cancel.'),
        ('Effective power P_E', '',
         'A chart of the towing power R_T × V in watts against the speed in knots. It grows faster than the cube of the speed.'),
        ('V [m/s]', 'Speed in metres per second', 'The speed of this point of the sweep.'),
        ('kn', 'Knots', 'The same speed in knots: 1 knot = 0.5144 m/s.'),
        ('Fn', 'Froude number', 'The same speed as a Froude number, Fn = V / √(g·L).'),
        ('C_T', 'Total resistance coefficient', 'The total resistance divided by ½ρV²S at this speed.'),
        ('C_F', 'Frictional resistance coefficient',
         'The friction part of the resistance at this speed. It falls slowly as the speed rises.'),
        ('C_P', 'Pressure resistance coefficient',
         'The pressure part of the resistance at this speed, which contains the wave making. It rises with the Froude number.'),
        ('R_T [N]', 'Total resistance', 'The resistance force of the whole ship at this speed, in newtons.'),
        ('y+', 'Mean dimensionless distance of the first cell from the wall',
         'The area-weighted mean y+ on the hull at this speed. It should lie between 30 and 300 with wall functions.'),
        ('w_n', 'Nominal wake fraction',
         '1 − u/V averaged over the propeller disk at this speed: how much slower the water reaches the propeller position than the'
         ' ship moves. A dash means the wake measurement was off.'),
    ],
    'WALL Y+ ON THE HULL': [
        ('Verdict', '',
         'The coloured mark at the top: good when more than 90 % of the wetted hull area lies inside the band, acceptable from 70 '
         '%, poor below that. y+ is the dimensionless distance of the first cell from the wall, and the friction can be trusted '
         'only when it is in the range the wall treatment expects.'),
        ('SHOW Y+ IN 3-D', '', 'Paints the computed y+ on the hull in the 3-D view, so you can see where it is too low or too high.'),
        ('CAD HULL', 'CAD = computer-aided design', 'Removes the colouring and shows the plain hull geometry again.'),
        ('CFD field on the hull', 'CFD = computational fluid dynamics',
         'Chooses a computed quantity to paint on the hull: the pressure coefficient C_p (the pressure without the still-water '
         'head, divided by ½ρV²), the static pressure in pascals (it includes the still-water head), the wall shear stress '
         '(friction per square metre), the water volume fraction (1 in water, 0 in air) or y+.'),
        ('SHOW FIELD IN 3-D', '', 'Paints the chosen quantity on the hull in the 3-D view.'),
        ('FREE SURFACE IN 3-D', '',
         'Shows the computed water surface (where the water fraction is 0.5) in the 3-D view, coloured by its height: the wave '
         'pattern of the ship.'),
        ('HIDE', '', 'Removes the computed water surface from the 3-D view.'),
        ('Area-weighted mean', '',
         'The average y+ over the wetted hull, in which each cell counts in proportion to its area. It should be near the target.'),
        ('Min / max', '',
         'The lowest and highest y+ found on the hull. Low values at the bow and stern ends and where the flow separates are '
         'normal.'),
        ('p5 / p50 / p95', '5th, 50th and 95th percentile',
         '5 % of the hull faces have a y+ below p5, half are below p50 (the median) and 95 % are below p95. Together they show the '
         'spread without the few extreme values.'),
        ('Target', '', 'The y+ the wall layers were sized for, from the prism-layer calculator on the Mesh page.'),
        ('Band', '',
         'The range counted as on target: from half to twice the target y+ (30 to 300 when the hull has no prism layers and so no '
         'target).'),
        ('Wetted area inside the band', '',
         'The share of the wetted hull area whose y+ lies inside the band, in per cent. More than 90 % is good; if most of the hull'
         ' is outside, correct the target y+ or the sizing speed and mesh again.'),
        ('y+ distribution (area weighted)', '',
         'A histogram of how much hull area has each y+, on a logarithmic axis, with the band shaded.'),
    ],
    'NOMINAL WAKE AT THE PROPELLER PLANE': [
        ('SHOW WAKE ON THE DISK IN 3-D', '',
         'Shows the propeller disk in the 3-D view coloured by the water speed through it, so you can see where behind the hull the'
         ' flow is slow.'),
        ('Nominal wake fraction w_n', '',
         'The wake fraction says how much slower the water flows into the propeller position than the ship moves: w_n = 1 − (mean '
         "u) / V, averaged over the disk between hub and tip. 'Nominal' means without a working propeller. Single-screw full ships "
         'have 0.30 to 0.45, fine ships 0.20 to 0.30, twin-screw ships 0.05 to 0.20; models read higher than ships.'),
        ('Mean u/V', 'Mean axial velocity divided by the ship speed',
         'The average speed of the water through the disk along the ship, divided by the ship speed; it equals 1 − w_n. A value of '
         '1 would be undisturbed water.'),
        ('r-weighted wake', 'Radius-weighted wake fraction',
         'The same average with each part of the disk weighted by its radius as well as its area. It gives more weight to the outer'
         ' part of the disk, where the propeller blades do most of their work.'),
        ('Local range', '',
         'The lowest and highest local value of 1 − u/V on the disk. A wide range means an uneven inflow, which is what causes '
         'propeller vibration.'),
        ('Disk', '',
         'The disk that was used: x in metres behind midship, z in metres relative to the still water (negative below) and its '
         'diameter D.'),
        ('Plane points', '',
         'The number of flow samples on the propeller plane from which the disk values were interpolated (for a half domain after '
         'mirroring to both sides). Very few points mean the mesh at the propeller position is coarse.'),
        ('Circumferential mean wake w(r)', '',
         'A chart of the wake averaged around each ring of the disk against the radius r divided by the tip radius R. The wake is '
         'usually largest near the hub.'),
    ],
    'PROPELLER: SELF-PROPULSION AND DESIGN DATA': [
        ('Recommendation', '',
         'The recommended Wageningen B-series propeller: B5-75 means five blades and an expanded blade-area ratio of 0.75. With its'
         ' diameter, pitch ratio at 0.7 R, rate of revolutions, open-water efficiency eta_0, quasi-propulsive efficiency eta_D and '
         'delivered power, and why it was chosen.'),
        ('Self-propulsion point (CFD)', '',
         "The rate of revolutions at which the working disk's thrust carries the hull (less the friction correction), with its "
         "thrust and delivered power, at the model's scale. Only in a self-propelled run."),
        ('Thrust deduction t · wake w_T', 'Thrust deduction fraction and effective (Taylor) wake fraction',
         't = (T - R_T) / T: how much more thrust than towed resistance the propeller must give. w_T = 1 - V_A / V from the thrust '
         'identity: how much slower the water reaches the working propeller than the ship moves.'),
        ("Ship's powering (ITTC-78)", '',
         "The self-propulsion point taken to the ship by the ITTC-78 method: rpm, delivered power, the ship's wake and eta_D."),
        ('Designed for', '',
         "The scale, speed and resistance the propeller is designed for: the ship's (ITTC-78) when the run has a scale, with where "
         'the resistance came from.'),
        ('Wake w · thrust deduction t', '',
         "The wake fraction and thrust deduction the design used, and their source: the self-propulsion point, Holtrop's 1984 "
         "formulas, or the CFD nominal wake (the Tow tank input 'Wake for the design')."),
        ('Holtrop 1984', "Holtrop's statistical propulsion factors",
         "Holtrop's single-screw formulas for w, t and the relative rotative efficiency eta_R, from the hull's form; flagged when "
         "outside MAN's typical ranges (w 0.20 to 0.45, t 0.10 to 0.30, eta_R 1.00 to 1.07)."),
        ('CFD nominal wake w_n', '',
         "The towed hull's wake on the propeller disk from the CFD flow, at the model and taken to the ship by the ITTC-78 wake "
         'scaling. The effective wake of a working propeller is usually lower.'),
        ('Room at the stern', '',
         'The largest disk that meets the class clearances to the hull at this stern (the tip 0.25 D, at 0.7 R (0.35 - 0.02 Z) D, '
         '0.035 D above the base line, the tip 0.2 D under the water), and where it fits.'),
        ('Thrust asked', '',
         "T = R_T / (1 - t) at the speed of advance V_A = V (1 - w), and the shaft's immersion that sets the cavitation number."),
        ('Brake power (MCR)', "Brake power and the engine's specified rating",
         'P_B = P_D / shaft efficiency; with the sea margin and the engine margin: P_B (1 + sea margin) / (1 - engine margin), the '
         'rating to look for in an engine (MAN).'),
        ('Z', 'Number of blades', "The candidate's number of blades, 3 to 6."),
        ('A_E/A_0', 'Expanded blade-area ratio',
         "The blades' expanded area over the disk area: Keller's minimum for the thrust and the shaft's immersion, rounded up to "
         "0.05, raised further if Burrill's check asks for it, within the B-series' tested range."),
        ('P/D', 'Pitch ratio at 0.7 R', 'The pitch over the diameter that gives the best open-water efficiency for the thrust.'),
        ('rpm', 'Rate of revolutions', "Revolutions per minute at the design point (the ship's when the run has a scale)."),
        ('η_0', 'Open-water efficiency', 'J K_T / (2 π K_Q) at the operating point.'),
        ('η_D', 'Quasi-propulsive efficiency',
         'η_0 η_H η_R: the effective power over the delivered power. The recommendation picks the highest.'),
        ('P_D', 'Delivered power', 'The power at the propeller: P_E / η_D.'),
        ('Burrill', "Burrill's back-cavitation margin",
         "How far the blade loading tau_c is below Burrill's line at the cavitation number at 0.7 R, in per cent; negative: above "
         'the line.'),
        ('Note', '',
         "Recommended, passes or fails; its tooltip gives the reason (the cavitation check, the series' range, or how far its η_D "
         'is below the recommended).'),
        ('MAKE THE DESIGN DATA', '',
         "Works the design data out again from this run's results, with the design inputs the Tow tank page has now (shaft speed, "
         'wake, cavitation limit, margins).'),
        ('RECOMPUTE OVER WHOLE PERIODS', '',
         "For a self-propelled run whose resistance kept swinging: the self-propulsion point again, from the run's own record and "
         "without Fluent. The bare hull's resistance and the self-propelled hull's updates are averaged over whole periods of the "
         "swing, the ship's powering, the design data and the reports follow. The run's own point stays in "
         'post/powering_as_run.json.'),
        ('USE THE RECOMMENDED PROPELLER', '',
         'Sets the recommended propeller in the project: the B-series curve (Z, A_E/A_0, P/D) and its diameter over the draught, '
         'placed automatically. A self-propelled run then tests it.'),
    ],
    'MESH REFINEMENT STUDY (GCI)': [
        ('Level', '', 'The mesh level of the row: coarse, medium or fine.'),
        ('Factor', '',
         'The number by which every cell size was multiplied for this level: about 1.414 for coarse, 1 for medium, 0.707 for fine.'),
        ('Cells', '', 'The number of cells in the mesh of this level.'),
        ('C_T', 'Total resistance coefficient',
         'The total resistance divided by ½ρV²S on this mesh. The three values should approach a limit steadily as the mesh gets '
         'finer.'),
        ('C_F', 'Frictional resistance coefficient',
         'The friction part of the resistance on this mesh. It changes little between levels because y+ is kept the same.'),
        ('C_P', 'Pressure resistance coefficient',
         'The pressure part of the resistance on this mesh. It is the part most sensitive to the mesh, because it depends on the '
         'waves.'),
        ('R_T [N]', 'Total resistance', 'The resistance force of the whole ship on this mesh, in newtons.'),
        ('C_T fine / medium / coarse', 'Total resistance coefficient on the three meshes',
         'The three results side by side, finest first.'),
        ('Cells fine / medium / coarse', '', 'The cell counts of the three meshes, finest first.'),
        ('Refinement ratio r21 / r32', '',
         'How much coarser each mesh is than the next finer one, as a ratio of cell sizes worked out from the cell counts: r21 '
         'medium to fine, r32 coarse to medium. With the default factors every cell size differs by 1.41 between levels; the ratio '
         'from the cell counts can be somewhat smaller.'),
        ('Convergence ratio R', '',
         'The change from medium to fine divided by the change from coarse to medium. Between 0 and 1 the result converges '
         'steadily, which is the healthy case; negative means it oscillates; above 1 it diverges.'),
        ('Condition', '', 'The kind of convergence that the ratio R indicates, in words.'),
        ('Observed order p', '',
         'How fast the error shrinks as the mesh is refined: the error is proportional to the cell size to the power p. Between 1 '
         "and 2 is expected for this solver. '(limited)' means the measured value was not used as it stood: it was capped at 4, or "
         'the theoretical order 2 was taken because the results oscillate, diverge or come from only two meshes.'),
        ('Extrapolated C_T', '',
         "The value C_T would have on an infinitely fine mesh, estimated from the three results by Richardson's method."),
        ('Relative error fine-medium', '', 'The difference between the fine and medium results as a percentage of the fine one.'),
        ('GCI fine', 'Grid convergence index of the fine mesh',
         'The estimated numerical uncertainty of the fine-mesh result due to the mesh, in per cent. 1 to 3 % on C_T is good.'),
        ('Numerical uncertainty of C_T (fine)', '',
         'The same uncertainty as an absolute value of C_T: quote the fine result as C_T ± this value.'),
        ('GCI medium', 'Grid convergence index of the medium mesh',
         'The same uncertainty for the medium mesh, which is the mesh of a normal run.'),
        ('Asymptotic ratio (→ 1)', '',
         'A check that the three meshes are fine enough for the estimate to be valid. A value close to 1 confirms it.'),
        ('C_T against the relative cell size', '',
         'A chart of the three results against the cell size relative to the medium mesh, with the extrapolated value as a dashed '
         'line.'),
    ],
    'MESH SEQUENCE': [
        ('Mesh', '',
         "The meshes of the sequence, coarse to fine. The last one is the run's own; '(again)' marks the last mesh solved once more"
         ' at the sinkage and trim it pointed to, because they had not settled.'),
        ('Size factor', '',
         "How much larger every cell size of the mesh is than in the run's own mesh (1 for the last one). The cell count about "
         'doubles from one mesh to the next.'),
        ('Cells', '', 'The number of cells of the mesh.'),
        ('Iterations', '', 'The iterations the mesh was solved for.'),
        ('Wall time', '', 'The time the mesh took from its hydrostatics to its forces: geometry, meshing, the solve and its forces.'),
        ('Started from', '',
         "'the mesh before' when the solution of the previous mesh was carried over (Fluent's interpolation), 'the initialisation' "
         'when it started from still water.'),
        ('Ended', '',
         'Why the mesh stopped: its drag settled; its drag and the sinkage and trim its forces give settled (with free sinkage and '
         'trim); or its iteration cap.'),
        ('C_T', '', 'The total resistance coefficient of the mesh.'),
        ('Free sinkage / trim [mm / deg]', '',
         'The sinkage at midship (down +) and the trim (bow down +) the forces of the mesh point to. With free sinkage and trim the'
         ' next mesh is solved there; when the last two differ by less than the tolerance, the attitude has settled.'),
    ],
    'THEORY AND CFD SIDE BY SIDE': [
        ('Group', '',
         'Which comparisons the table shows: all of them, or one group (resistance, friction, the ship by ITTC-78, waves, the '
         "boundary layer and the wall, the set-up's estimates, propulsion, hydrostatics, a speed sweep)."),
        ('Quantity', '',
         'What is compared, with its symbol: for example the total resistance R_T, the wake fraction w or the wavelength.'),
        ('Theory', '',
         "The value from the published method named in the last column: Holtrop and Mennen, the ITTC-57 line, ITTC-78, Kelvin's "
         "wave theory, the flat plate, momentum (actuator-disk) theory, the set-up's estimates or the hydrostatics."),
        ('CFD', 'Computational fluid dynamics',
         'The value this run computed, or what the run did, when there is a counterpart; a dash when there is none.'),
        ('Comparison', '',
         'How far the CFD is from the theory, in per cent (CFD above or below) or as a ratio. A large difference is a finding to '
         'look at, not by itself an error of either: the methods are estimates with their own range.'),
        ('Method / note', '',
         "The method, its formula, and what the comparison means: for example that Holtrop's split of the resistance is not the "
         "CFD's split into pressure and shear."),
    ],
    'WAVE PROFILE ON THE HULL': [
        ('Free-surface elevation along the hull', '',
         'A chart of the height of the water surface along the side of the hull. Expect a crest just behind the bow, a trough near '
         'the forward shoulder and a second crest towards the stern.'),
        ('x / L', 'Position along the hull divided by the waterline length',
         'The horizontal axis: the position along the hull as a fraction of the length, from the bow at −0.5 to the stern at +0.5, '
         'with midship at 0.'),
        ('z / L', 'Wave height divided by the waterline length',
         'The vertical axis: the height of the water surface above (positive) or below (negative) the still water level, as a '
         'fraction of the length.'),
    ],
    'RESULTS ON THE GEOMETRY': [
        ('View', '',
         'Chooses one of the pictures the post stage drew on the hull and around it: pressure coefficient with the wave profile, '
         'skin friction with the flow direction at the surface, where along the length the resistance comes from, the wave pattern '
         'with the Kelvin wedge, wave cuts, the flow at half draught, the wake plane and 3-D renderings, and the pictures of the '
         'flow around the hull (streamlines, sections, vorticity, centre plane, depth planes, propeller disk, boundary layer) when '
         'the flow field was read. The caption under the picture explains the selected one.'),
        ('OPEN IMAGE', '', 'Opens the selected picture at full size in the image viewer of the computer.'),
        ('VIEWS FOLDER', '',
         'Opens the folder that holds all the pictures of this run. Next to each picture is a CSV file with the numbers it was '
         'drawn from (the same name; pictures drawn from the same data share one file).'),
    ],
    'SCENES WITH THEIR CHARTS': [
        ('Layout', '',
         'Shows a picture of the solution above the chart that goes with it: the free surface over the wave profile on the hull; '
         'the pressure on the hull over the resistance along it; the skin friction over the shear share of the drag; the wall y+ '
         'over its distribution; the propeller plane over the nominal wake; the drag over the sinkage and trim as the solve went '
         'on; where the drag comes from over what the solve cost in wall time. Only the layouts of which this run has a picture are'
         ' listed; a missing half says so.'),
        ('OPEN BOTH IMAGES', '', 'Opens the two pictures of the layout at full size in the image viewer of the computer.'),
    ],
    'FLOW AROUND THE HULL': [
        ('READ THE FLOW FIELD', '',
         'Reads the flow from the case and data files Fluent saved at the end of the solve of this run folder and draws its '
         'pictures. It runs in a separate process and needs no licence: about 20 s and 1-2 GB for 1.5 million cells. The post stage'
         ' does this by itself (post.flow_field); the button is for a folder solved before, or after the files changed. Not '
         'available while a run is going.'),
        ('Plane', '',
         'Which plane to show: a transverse section across the hull (x constant, looking forward), the centre plane (y = 0, seen '
         'from the side), a horizontal plane at a depth below the still water, or the propeller plane with the disk (dashed '
         'circle).'),
        ('Position', '',
         'Where the plane lies: for the sections, nine stations from 0.1 L behind the bow to 0.3 L behind the stern; for the depth '
         'planes, 25, 50, 75 and 95 % of the draught below the still water.'),
        ('Colour', '',
         'The quantity coloured in: the axial velocity u/V (the wake is where it is below 1), the axial vorticity ωx L/V (the spin '
         "of the water about the ship's length: bilge vortices), the turbulent kinetic energy k/V², or the pressure coefficient of "
         'the flow C_p (the still-water head taken off).'),
        ('in-plane flow as arrows', '',
         'Draws the velocity across the plane as arrows (the secondary flow): in the sections it shows the water going down at the '
         'bow, round the bilge and up at the stern. The longest arrows are those of the fastest tenth of the points.'),
        ('streamlines in the 3-D view', '',
         "Draws the flow field's streamlines round the hull in the 3-D view, coloured by the axial velocity u/V: lines from a rake "
         'ahead of the bow and from the bilge, followed downstream (the computed half mirrored). They show where the water goes: '
         'round the bilge, into the wake, past the propeller. Leaving the Results page hides them.'),
        ("this plane's arrows in the 3-D view", '',
         'Draws the in-plane flow of the transverse section or the propeller plane chosen above as arrows at its place in the 3-D '
         'view, coloured by u/V, so the secondary flow is seen against the hull. Changing the position moves them; leaving the '
         'Results page hides them.'),
    ],
    'CENTRE OF GRAVITY, STABILITY AND MOMENTS': [
        ('KG [m]', 'Height of the centre of gravity (G) above the keel (K)',
         "The height of the centre of gravity used for this run, in metres, or 'not given'. It is set on the Waterline page."),
        ('LCG [m, + fwd]', 'Longitudinal centre of gravity',
         'The fore-and-aft position of the centre of gravity, in metres from midship, positive towards the bow. Without an input it'
         ' is at the centre of buoyancy, so that the hull floats level.'),
        ('GM_T [m]', 'Transverse metacentric height',
         'The height of the transverse metacentre above the centre of gravity, in metres: the measure of stability against heeling.'
         " Positive means the ship returns upright. Shows 'needs KG' when KG is not given."),
        ('GM_L [m]', 'Longitudinal metacentric height',
         'The same for trim: the stiffness of the ship against a fore-and-aft tilt, in metres. It is always large.'),
        ('Trim at rest [deg, bow down +]', '',
         'The further tilt the hull would take at rest because the centre of gravity is not above the centre of buoyancy, in '
         'degrees; positive is bow down. Zero when the LCG is at the LCB.'),
        ('Maximum KN (cross curve, KG not given) [m] at [deg]', 'KN = righting arm measured from the keel',
         'The largest value of the stability curve and the heel angle at which it occurs. With a KG the curve is GZ, the righting '
         'arm: the horizontal distance between the lines of weight and buoyancy when the ship is heeled, which is what rights it. '
         'Without a KG, as here, the program shows KN, the same arm measured from the keel; GZ = KN − KG × sin(heel).'),
        ('Maximum GZ [m] at [deg]', 'GZ = righting arm',
         'The same row when KG is given: the largest righting arm in metres and the heel angle at which it occurs. A peak beyond 25'
         ' to 30° is healthy.'),
        ('Deck edge immersed at [deg]', '',
         'The heel angle at which the edge of the deck goes under water. Beyond it the righting arm stops rising steeply.'),
        ('Check', '',
         'A warning from the stability calculation, for example that the hull is not stable upright or that it would trim at rest '
         'from the attitude the run models.'),
        ('Pitch moment about the LCG on the still waterline (KG not given) [N·m, bow up +]', 'LCG = longitudinal centre of gravity',
         'The turning moment of the flow that tilts the hull fore and aft, in newton-metres, with the part at rest taken away; '
         'positive lifts the bow. The words in the middle name the point it is taken about: the centre of gravity, or the LCG on '
         'the still waterline when KG is not given.'),
        ('Trimming moment about the LCG on the still waterline (KG not given) with the tow [N·m, bow up +]', 'LCG = longitudinal centre of gravity',
         'The pitch moment above plus the moment of the towing or thrust force, which balances the resistance at the tow height set'
         ' on the Waterline page. It is the moment that actually trims a free hull; a negative value gives a bow-down trim.'),
        ('Pitch moment about the CG [N·m, bow up +]', 'CG = centre of gravity',
         'The same pitch-moment row when KG is given: the moment is taken about the centre of gravity itself.'),
        ('Trimming moment about the CG with the tow [N·m, bow up +]', 'CG = centre of gravity',
         'The same trimming-moment row when KG is given.'),
        ('Sinkage midship / FP / AP [mm, down +]', 'FP = forward perpendicular, AP = aft perpendicular',
         'How much deeper the hull would float under way if it were free to move, at midship, at the bow end of the waterline (FP) '
         'and at the stern end (AP); positive is down. A larger value at the FP than at the AP means the bow goes down.'),
        ('Trim of the free hull [deg, bow down +]', '',
         'The fore-and-aft tilt the hull would take under way if it were free, in degrees; positive is bow down. Above about half a'
         ' degree, a second run with that trim modelled is worthwhile.'),
        ('Heel of the free hull [deg, stbd down +]', 'stbd = starboard',
         'Shown for a full domain with a KG: the sideways tilt the hull would take under way if it were free, in degrees; positive '
         'when the starboard side goes down.'),
        ('Stability curve', '',
         'The picture under the table: the righting arm (GZ, or KN without a KG) against the heel angle, with a cross-section of '
         'the heeled hull.'),
    ],
    'RUN DATABASE': [
        ('ID', 'Identifier', 'The number the database gave the run.'),
        ('Created', '', 'The date and time at which the run was recorded.'),
        ('Project', '', 'The name of the project the run belongs to.'),
        ('Kind', '',
         'What the row is: single (one run), sweep (a whole speed sweep), sweep-point (one speed of a sweep), refine (a whole '
         'refinement study) or refine-level (one mesh of a study).'),
        ('V [m/s]', 'Speed in metres per second', 'The speed of the run.'),
        ('Fn', 'Froude number', 'The speed as a Froude number, Fn = V / √(g·L).'),
        ('C_T', 'Total resistance coefficient',
         'The total resistance divided by ½ρV²S. In the row of a whole refinement study it is the value extrapolated to an '
         'infinitely fine mesh; the row of a whole sweep has none.'),
        ('C_F', 'Frictional resistance coefficient', 'The friction part of the resistance.'),
        ('C_P', 'Pressure resistance coefficient', 'The pressure part of the resistance, which contains the wave making.'),
        ('R_T [N]', 'Total resistance', 'The resistance force of the whole ship, in newtons.'),
        ('Cells', '', 'The number of cells in the mesh.'),
        ('y+', 'Mean dimensionless distance of the first cell from the wall',
         'The area-weighted mean y+ on the hull: 30 to 300 with wall functions.'),
        ('w_n', 'Nominal wake fraction',
         '1 − u/V averaged over the propeller disk: how much slower the water reaches the propeller position than the ship moves.'),
        ('T [m]', 'Draught', 'The depth of the hull below the water in the run, in metres.'),
        ('Trim modelled [deg]', '', 'The fixed trim at which the hull was held in the run, in degrees, positive bow down.'),
        ('LCG [m]', 'Longitudinal centre of gravity',
         'The fore-and-aft position of the centre of gravity used, in metres from midship, positive forward.'),
        ('KG [m]', 'Height of the centre of gravity above the keel', 'In metres; empty when it was not given.'),
        ('Sinkage est. [m]', 'Estimated sinkage',
         'How much deeper the hull would float under way if it were free, in metres, positive down.'),
        ('Trim est. [deg]', 'Estimated trim',
         'The tilt the hull would take under way if it were free, in degrees, positive bow down.'),
        ('Domain', '', 'Whether the run used a half domain (one side with a symmetry plane) or a full domain.'),
        ('Status', '', "The state of the record, normally 'finished'."),
        ('Show', '', 'Filters the list by kind of run: all, single, sweep, sweep-point, refine or refine-level.'),
        ('REFRESH', '', 'Reads the database again, so that runs finished since the page was opened appear.'),
        ('OPEN FOLDER', '', 'Opens the output folder of the selected run in the file explorer.'),
        ('OPEN REPORT', '', 'Opens the report of the selected run: the interactive HTML report, or the PDF when there is no HTML.'),
        ('LOAD CONFIGURATION', '',
         'Loads the settings with which the selected run was made back into the project, so that it can be repeated or varied.'),
        ('EXPORT CSV', 'CSV = comma-separated values',
         'Saves the runs of the database with all their recorded values as a CSV file that a spreadsheet opens. It writes the runs '
         "the filter 'Show' shows (all of them with 'all'; the newest 500), whatever the selection is."),
        ('DELETE', '',
         'Removes the selected rows from the database after a confirmation; deleting a sweep or a refinement study also removes the'
         ' rows of its points or levels. The run folders stay on disk.'),
    ],
    'COMPARE SELECTED RUNS': [
        ('C_T against Fn of the selected runs', 'C_T = total resistance coefficient, Fn = Froude number',
         'A chart with one point for each run selected in the table above: its total resistance coefficient against its Froude '
         'number. Select several rows (Ctrl or Shift and click) to compare hulls, meshes or settings at a glance.'),
    ],
    'SET-UP CHECKS': [
        ('CHECK SET-UP', '',
         'Runs the hydrostatics on the loaded hull and inspects the whole set-up. It takes a few seconds and needs no Ansys '
         'licence. The same checks run automatically before a full run.'),
        ('Status', '',
         'The outcome of each check. OK: nothing to do; WARN: the run would work but the point deserves a look; FAIL: the run would'
         ' not work or would give a wrong answer, so fix it; INFO: a fact for your information.'),
        ('Area', '',
         'The part of the set-up the check belongs to: geometry, domain, boi (refinement regions), sizing (mesh sizes), solver, '
         'propeller, speed, sweep or project.'),
        ('Check', '', "The name of the check, for example 'Hull watertight' or 'Domain depth vs wavelength'."),
        ('Detail / fix', '', 'What was found, with the numbers, and after the arrow what to change when the check does not pass.'),
    ],
    'ENVIRONMENT: PACKAGES, ANSYS 2026 R1, LICENCE, GRAPHICS': [
        ('Status', '',
         'The outcome of each check of the computer: OK, WARN, FAIL or INFO, with the same meaning as for the set-up checks.'),
        ('Check', '',
         'What was tested: the Python version and environment, a Python package the program needs, the Ansys installation and its '
         'releases, the licence server, the PyFluent launch command, the graphics driver or the free disk space.'),
        ('Detail / fix', '', 'What was found and, after the arrow, how to put it right.'),
        ('RUN ENVIRONMENT CHECKS', '',
         'Tests the computer; nothing is installed and no Ansys product is started. Run it once after installing: a licence server '
         'that cannot be reached is the usual cause of a run that fails at the geometry stage, the first stage that starts an Ansys'
         ' product.'),
        ('INSTALL MISSING', '',
         'Enabled only when the environment checks found a missing package. Runs the install command and shows it with its output '
         "in the box below: 'uv sync --all-extras' for the project when uv is installed, which brings the whole Python environment "
         "in line with the lock file of the project and not only the missing packages, otherwise 'pip install' of the missing "
         'packages. Restart the program afterwards. It cannot install Ansys or a licence.'),
    ],
}
