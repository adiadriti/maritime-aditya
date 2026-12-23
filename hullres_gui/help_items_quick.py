"""The '?' of the cards that came with the Quick start page, the mesh picture, continuing a solve, the run queue
and the report cover: for each card the topic of the help library it opens, and one entry per label, tick box
and button — (label as shown, full form, what it means).  Same format as help_items.py; help.py joins the two."""

from .tank_inputs import guide_rows as _guide_rows   # the rows of the Tow tank page's input tree, with their guide text

CARD_TOPIC = {
    # Tow tank
    "1 · HULL": "tt_hull",
    "2 · CONDITIONS": "tt_conditions",
    "WHAT THE INPUTS GIVE": "tt_values",
    "3 · RUN": "tt_run",
    "4 · RESULTS": "tt_results",
    # Mesh
    "LOOK AT THE MESH": "mesh_look",
    # Solve
    "RUN QUEUE": "solve_queue",
    # Results
    "REPORT COVER": "rep_cover",
    # Studies
    "STUDY": "study_designs",
    "NEW STUDY": "study_new",
    "CURVES": "study_curves",
    "COMPARE WITH THE BASE": "study_compare",
}

ITEMS = {
    # ------------------------------------------------------------------------------------------ Studies
    "STUDY": [
        ("Study", "", "The study shown: the studies of this project's output folder, the newest last."),
        ("REFRESH", "", "Reads the studies and the states of their designs again."),
        ("Designs", "", "How many designs the study has and how many are done, waiting, running, stopped, failed or not run."),
        ("Design", "", "The number of the design; design 1 is the base."),
        ("Label", "", "The name of the design (from its inputs unless given)."),
        ("State", "", "waiting or running in the queue, done, stopped, failed (the reason as the tip), not run, or changed since its run."),
        ("Speed", "", "The speed of the design, in the unit of the study (the ship's when the project gives the ship's speed)."),
        ("Draught [m]", "", "The draught of the design, from the hull's lowest point."),
        ("Trim [deg]", "", "The trim of the design at rest, bow down positive."),
        ("Displacement [t]", "", "The displacement of the design (instead of a draught)."),
        ("Hull file", "", "The hull of the design."),
        ("R_T [N]", "R_T = total resistance", "The total resistance of the design (model scale)."),
        ("C_T", "total resistance coefficient", "R_T / (½ ρ V² S) with the static wetted surface."),
        ("P_E [W]", "P_E = effective power", "R_T × V."),
        ("Sinkage [mm]", "", "The sinkage of the free hull at midship, down positive (empty when the sanity limits rule it out)."),
        ("Trim free [deg]", "", "The trim of the free hull, bow down positive."),
        ("Verdict", "", "The physical sanity limits: plausible, check, or invalid."),
        ("RUN THE STUDY", "", "Puts every design without a result in the run queue, each in its own folder, and starts the queue."),
        ("RUN AGAIN WHAT FAILED OR WAS STOPPED", "", "Puts the designs that failed, were stopped or changed since their run in the queue again."),
        ("LOAD INTO THE PAGES", "", "Loads the selected design's configuration into the pages: its hull, conditions and output folder, so the "
                                    "Results page shows its results."),
        ("OPEN FOLDER", "", "Opens the selected design's folder (the study's folder when no design is selected)."),
        ("EXPORT CSV AND EXCEL", "", "Writes study_results.csv, study_results.xlsx and study_curves.png into the study's folder."),
        ("Designs at once", "",
         "How many designs run at the same time. 1 runs them one after the other in the run queue. With more, each design runs in "
         "a process of its own, and the solver and mesher cores are shared out between them (the project's count divided by "
         "this number). Each design takes a Fluent licence and the HPC licences of its cores. A design that finds no licence "
         "free fails, and Run again what failed starts it later. Stop… asks every running design to stop as a single run does. "
         "Terminate… ends every running design and its Fluent session at once, after asking whether the files are kept; the "
         "designs still waiting stay in the queue."),
        ("STUDY REPORT", "",
         "Writes the study's report into its folder and opens it: study_report.html, interactive (the table, the curves, the "
         "designs' own reports linked, and the base and any design in 3-D), study_report.pdf and study_deck.pptx (the table, "
         "the curves and a page per design with its numbers and its pressure picture)."),
        ("COMPARE IN 3-D", "",
         "Writes the study report and opens it at the 3-D comparison: the base design and the design selected in the table, side "
         "by side, the hull coloured by its pressure coefficient and the free surface by its elevation, on one colour scale for "
         "every design. Turning or zooming one view does the same to the other."),
    ],
    "NEW STUDY": [
        ("Name", "", "The name of the study; its folder is named after it."),
        ("Varies", "", "Speeds; a table of conditions (speed, draught, trim, displacement); or hull files."),
        ("Each design", "", "One mesh per design; a mesh sequence per design (coarse to fine, free sinkage and trim); or, for speeds, all "
                            "speeds on one mesh, each started from the one before."),
        ("Speed unit", "", "m/s, knots or Froude number, for every speed of the study."),
        ("Speeds", "", "The speeds of the study, separated by commas."),
        ("Conditions", "", "One row per design; an empty cell keeps the base's value."),
        ("Speed", "", "The speed of the row's design."),
        ("Draught [m]", "", "The draught of the row's design."),
        ("Trim [deg]", "", "The trim of the row's design, bow down positive."),
        ("Displacement [t]", "", "The displacement of the row's design (instead of a draught)."),
        ("Label", "", "A name for the row's design (optional)."),
        ("Hull file (path)", "", "Another hull for the row's design (a CAD solid; optional)."),
        ("ADD A ROW", "", "A new row in the table of conditions."),
        ("REMOVE THE ROW", "", "Removes the selected row."),
        ("Hull files", "", "One design per hull file (CAD solids: STEP, IGES, Parasolid, scdocx)."),
        ("ADD HULL FILES…", "", "Choose hull files for the study."),
        ("REMOVE THE FILE", "", "Removes the selected file."),
        ("MAKE THE STUDY", "", "Writes the study, with the project as it is now as its base, into the studies folder next to the output folder."),
    ],
    "CURVES": [
        ("Total resistance", "", "R_T against the speed (or the design)."),
        ("Sinkage of the free hull (down +)", "", "The sinkage at midship against the speed (or the design)."),
        ("Trim of the free hull (bow down +)", "", "The trim against the speed (or the design)."),
    ],
    "COMPARE WITH THE BASE": [
        ("Picture", "", "Which picture is shown for both designs."),
        ("Design 1 (the base)", "", "The picture of design 1."),
        ("the selected design", "", "The picture of the design selected in the table."),
    ],
    # ------------------------------------------------------------------------------------------ Tow tank
    "1 · HULL": [
        ("OPEN HULL…", "",
         "Choose the hull file. A STEP file (a CAD solid) is best: its faces stay separate, so the transom and the deck can get "
         "their own boundary. A closed STL (a triangle mesh) works too. Half a hull, cut at the centre plane, is mirrored for you."),
        ("CHECK THE HULL", "",
         "Checks the hull as read: a closed surface (no holes), every edge shared by exactly two faces (no non-manifold edges), "
         "normals pointing outward, no faces of zero area, and dimensions that look like metres. It lists what is wrong and where; "
         "a surface mesh (STL) can be repaired (duplicate points merged, normals turned, small holes closed) and saved as a new file."),
        ("GEOMETRY PAGE", "",
         "Opens the Geometry page, where you can check which way the hull points (the bow must face the inflow), which axis is up "
         "and the unit of the file. Do this once for a new hull: a hull the wrong way round gives a wrong resistance without any warning."),
        ("Loaded", "",
         "The file name and the overall length, beam (width) and depth of the hull as it will run, in metres. If these numbers are "
         "a thousand times too large the file is in millimetres: set its unit on the Geometry page."),
        ("Axes", "",
         "Which axis of the file runs from the stern to the bow and which one is up. In the run the bow faces the inflow; if the "
         "hull would run backwards, turn it on the Geometry page."),
        ("Hull check", "", "The result of 'Check the hull': what was found and what to do about it."),
    ],
    "2 · CONDITIONS": [
        ("Input", "", "The name of an input of the run. Hover over it for its meaning; the guide in the help panel explains each one."),
        ("Value", "", "The value of that input. Inputs that do not apply to this set-up are hidden."),
    ] + [(lab, "", g) for _k, lab, g in _guide_rows()]
      + [("compute a resistance curve", "", "Tick for several speeds on one mesh: the resistance as a curve against speed."),
         ("measure the wake in the propeller disk", "", "Tick to sample the nominal wake in the propeller disk (it does not change the flow)."),
         ("CHOOSE CURVE…", "", "Opens a file dialog for the CSV file of the propeller's open-water curve (columns J, KT, KQ). The "
          "path appears beside it, and you can also type it there.")],
    "WHAT THE INPUTS GIVE": [
        ("Scale used", "", "1 : λ — the model that runs is 1/λ of the hull file. 1 : 1 runs the file at its size."),
        ("Length overall LOA", "Length overall", "From the foremost to the aftmost point of the hull, at the scale of the run (the ship's in brackets)."),
        ("Beam B", "Breadth", "The greatest width of the hull."),
        ("Depth D", "Moulded depth (here: keel to the highest point)", "The height of the hull from its lowest to its highest point."),
        ("Waterline length LWL", "Length on the waterline", "The length of the hull at the still waterline: the length of the Froude and Reynolds numbers."),
        ("Draught T", "Draught", "The depth of the hull's lowest point below the still water."),
        ("Trim", "", "The static trim, bow down positive."),
        ("Draughts at AP / FP", "Aft and forward perpendiculars", "The draughts at the two perpendiculars, when the floating position is given that way."),
        ("Displacement", "", "The mass of water the hull displaces: its mass as it floats (the ship's, in brackets, in the same water)."),
        ("LCB", "Longitudinal centre of buoyancy", "Where the buoyancy acts along the hull, from midship, positive forward."),
        ("Water", "", "Fresh or sea water at a temperature (ITTC table), or your own values."),
        ("Density", "ρ (rho)", "The water's density in kg/m³."),
        ("Viscosity", "μ dynamic, ν kinematic (ν = μ/ρ)", "How thick the water is; it sets the Reynolds number and the friction."),
        ("Speed of the model", "", "The speed the run uses, in m/s and knots."),
        ("Speed of the ship", "", "With a scale ratio above 1: the ship's speed at the same Froude number (V_model × √λ)."),
        ("Froude number Fn", "Length Froude number V/√(gL)", "Sets the wave pattern. Above 0.4 this set-up for displacement speeds loses validity (shown in red)."),
        ("Reynolds number Re", "V·L/ν", "Sets the friction and the boundary layer."),
        ("Domain", "", "Half (a symmetry plane at the centre line, twice as fast) or full, with the reason."),
    ],
    "3 · RUN": [
        ("The run computes", "",
         "What the run is for. Resistance only: the towed hull's resistance, with the wake at the propeller disk calculated "
         "(the disk measures the flow, it does not push). Resistance and self-propulsion: the same bare hull first, then a "
         "working propeller disk and the rate of revolutions at which its thrust carries the hull; at a scale, the ship's "
         "powering. Both end with the propeller design data."),
        ("Resistance only", "", "The towed hull: resistance, wake at the propeller disk, waves, sinkage and trim. No working propeller."),
        ("Resistance and self-propulsion", "self-propelled run",
         "The bare hull until its drag has settled (the resistance), then the body-force disk with the open-water curve of "
         "step 2, until the thrust balances the resistance less the friction correction. It needs a full domain and takes "
         "longer."),
        ("Propeller disk", "", "Whether the wake at the propeller disk is calculated in a run of the resistance only."),
        ("calculate the wake at the propeller disk", "nominal wake",
         "Ticked: the axial velocity over the propeller disk is read from the towed hull's flow (the nominal wake w_n, its "
         "radial and circumferential distribution). The disk does not push. Always on for a self-propelled run."),
        ("In this run", "", "What the choice above computes, in a sentence."),
        ("COARSE", "", "A coarse mesh: about a third of the cells, for a quick look that the set-up runs."),
        ("MEDIUM", "", "The sizes derived for this hull: normal work."),
        ("FINE", "", "About three times the cells of medium: the number for a report."),
        ("Mesh", "", "How fine the mesh is; one choice sets every size together. The level between and every size are on the Mesh page."),
        ("With this choice", "", "What the choice gives for this hull: the number of cells (once checked), the first cell at the hull and the wall y+."),
        ("Processor cores", "", "The cores the solver runs on. Use the physical cores of the machine, leaving one or two free."),
        ("Iterations", "", "The number of solver iterations (per speed for a curve; on the last mesh for a mesh sequence)."),
        ("Mesh sequence", "",
         "Ticked: the run is solved on several meshes, from coarse to the one chosen above (five by default, the cells about doubling "
         "from one to the next). Each mesh starts from the solution of the one before, read onto it by Fluent's interpolation; the "
         "coarse meshes stop once their drag has settled, so most of the iterations are cheap. The last mesh is the run's: the "
         "results, the reports and a later continuation are the usual ones. Not with a resistance curve."),
        ("Sinkage, trim", "free sinkage and trim",
         "Ticked: between two meshes the hull is set to the sinkage and trim its forces give (the vertical force and the pitch moment "
         "about the centre of gravity balanced by the hydrostatic stiffness against the weight at rest), and the domain is built again "
         "around it. So the last mesh is solved with the hull where a free model would float. Only for an upright hull without drift."),
        ("The meshes", "", "How many meshes, their sizes against the one chosen above, and how long the coarse ones run."),
        ("solve on a sequence of meshes, coarse to fine", "", "The switch of the mesh sequence (see 'Mesh sequence' above)."),
        ("move the hull to its sinkage and trim between the meshes", "", "The switch of the free sinkage and trim (see 'Sinkage, trim' above)."),
        ("Ready?", "", "Whether everything a run needs is given, or what is still missing."),
        ("RUN TOW TANK", "", "Hydrostatics, checks, domain, mesh, solve, post-processing and the reports, one after the other."),
        ("ADD TO THE QUEUE", "", "Put this set-up in the run queue of the Solve page instead of starting it now."),
    ],
    "4 · RESULTS": [
        ("Last run", "", "Which run the numbers are from: its speed, Froude number and the verdict of the sanity limits."),
        ("Total resistance R_T", "", "The hull's resistance and its coefficient C_T = R_T / (½ ρ V² S)."),
        ("Friction / pressure", "C_F, C_P", "The friction (wall shear) and pressure parts of C_T."),
        ("Effective power P_E", "", "R_T × V: the power needed to tow the hull."),
        ("Against Holtrop-Mennen", "", "How far the CFD C_T is from the empirical estimate of the same hull."),
        ("Sinkage (heave) / trim (pitch)", "", "How much the free hull would sink and trim under these forces (from the hydrostatic stiffness)."),
        ("Ship (ITTC-78)", "", "The ship's resistance and effective power, extrapolated from the model with the scale ratio."),
        ("Self-propulsion", "",
         "For a self-propelled run (a working propeller): the rate of revolutions at which the thrust carries the hull, the thrust "
         "and the delivered power, or why the point was not computed. The Results page and the reports give t, w_T and the efficiencies."),
        ("Mesh sequence", "",
         "For a run on a sequence of meshes: how many, how many started from the solution of the one before, and whether the sinkage "
         "and trim had settled between the last two (the sanity limits mark the run 'check' when they had not)."),
        ("Mean wall y+ on the hull", "y+ = the wall distance of the first cell in viscous units",
         "The area-weighted mean y+ of the first cells on the hull. Keep it out of 5 to 30, where the wall treatment is least exact."),
        ("Fastest flow in the domain", "",
         "The highest flow speed anywhere in the domain, and how many times the ship speed it is. Round a calm-water hull it stays "
         "within about twice the ship speed; far above that are spurious velocities, usually in the air at the free surface."),
        ("Propeller design data", "",
         "The recommended Wageningen B-series propeller for this hull: blades and blade-area ratio (B5-75: five blades, "
         "A_E/A_0 0.75), diameter, pitch ratio, rate of revolutions and the quasi-propulsive efficiency eta_D, at the ship's "
         "scale when the run has one. The Results page has the candidates and why the others were not chosen."),
        ("Verdict", "", "The physical sanity limits: plausible, plausible with values to check, or not valid."),
        ("RESULTS PAGE", "", "Every result of the run: resistance, wave pattern, y+, wake, flow views, convergence."),
        ("OPEN THE REPORT", "", "The PDF report of the last run."),
        ("OPEN THE POWERPOINT", "",
         "The PowerPoint deck of the last run: the conditions, the key results with the verdict, then one picture per slide."),
    ],
    # ------------------------------------------------------------------------------------------ Mesh
    "LOOK AT THE MESH": [
        ("Draw", "",
         "Which surfaces of the generated mesh are drawn in the 3-D view."),
        ("hull surface", "",
         "The surface mesh on the hull: the faces of the cells that touch it. Look for cells that follow the shape, with no large "
         "flat patches across the bilge or the bow."),
        ("centre plane", "",
         "The faces of the cells on the centre plane of a half domain: a vertical cut through the volume mesh along the ship. It "
         "shows the thin layers at the hull, the thin layers at the water surface and the growth of the cells into the far field. "
         "A full domain has no centre plane."),
        ("still-water plane", "",
         "The faces of the cells on the plane of the undisturbed water surface: a horizontal cut through the volume mesh. It shows "
         "the fine cells around the hull and behind it, where the waves are."),
        ("outer boundaries", "",
         "The inflow, outflow, side, top and bottom of the domain. Rarely needed: they are far from the hull and coarse."),
        ("SHOW THE MESH", "",
         "Reads the mesh file of the output folder and draws the ticked surfaces with their cell edges. Only those surfaces are "
         "read, so it takes about a second even for millions of cells. The line below gives the cell count and, for each surface, "
         "the number of faces and their typical size."),
        ("HIDE THE MESH", "",
         "Removes the mesh picture; the hull, the domain and the refinement boxes are shown again."),
    ],
    # ------------------------------------------------------------------------------------------ Solve
    "RUN": [
        ("Continue for", "",
         "How many more iterations 'Continue the solve' runs. They are added to the iterations the saved solve already has."),
        ("CONTINUE THE SOLVE", "",
         "Starts Fluent, reads the saved state of the last solve and runs the iterations given beside it, without setting the case "
         "up or initialising again. The state is the case and data the solve wrote when it ended, or, after a crash or a "
         "terminate, the last autosave. The monitors and the two convergence checks carry on from the earlier history, the pseudo "
         "time-scale factor of 'Run settings' is applied, and the results and reports are rebuilt at the end. The line below the "
         "button says what it would start from, or why it cannot."),
        ("tell me when a run or the queue ends", "",
         "When a run with Fluent stages (or any run longer than a minute) ends, fails or is stopped, a Windows notification "
         "appears and the button of this program in the taskbar flashes until you look at the window. For the queue, once at its end."),
        ("with a sound", "",
         "Also plays the Windows default sound with the notification."),
    ],
    "RUN QUEUE": [
        ("What to run", "",
         "What the entry does when its turn comes: one run at the project speed (mesh, solve, report), a speed sweep (one mesh, "
         "every speed of the sweep, the resistance curve), or the mesh refinement study (three meshes, with the uncertainty estimate)."),
        ("Name", "",
         "A name for the entry, used in the list and in the name of its output folder. Left empty, it is made from the project "
         "name, the draught and the speed."),
        ("ADD THIS SET-UP TO THE QUEUE", "",
         "Stores a complete copy of the set-up as it is now (hull, waterline, speed, domain, boundaries, mesh and solver settings) "
         "as a new entry with its own output folder. Later changes on the pages do not change entries that are already in the queue."),
        ("START THE QUEUE", "",
         "Runs every waiting entry, one after the other. The set-up pages are locked while it runs. An entry that fails is marked "
         "and the next one starts; Stop… or Terminate… ends the running entry and leaves the rest waiting. With 'Dry run' "
         "pressed in the action bar the entries only print their plan."),
        ("REMOVE", "",
         "Takes the selected entry out of the list. Files it has already written stay on disk."),
        ("RUN AGAIN", "",
         "Lets the selected entry wait again, for example after it was stopped or failed."),
        ("CLEAR FINISHED", "",
         "Takes every entry that has ended (finished, stopped or failed) out of the list. Their files stay on disk and their "
         "results stay in the run database of the Runs page."),
        ("OPEN FOLDER", "",
         "Opens the output folder of the selected entry: its mesh, case and data files, results and reports."),
        ("LOAD INTO THE PAGES", "",
         "Opens the selected entry's set-up as an unsaved project with its output folder, so that every page, the Results page "
         "included, shows that run."),
        ("State", "",
         "Waiting, running, finished, stopped (by you) or failed, with the time the entry took. The list is kept when the program "
         "is closed; an entry that was running then is shown as stopped."),
        ("Result", "",
         "For a finished single run: the total resistance coefficient C_T, the total resistance R_T in newtons, the iterations "
         "and whether the engineering convergence check was reached. For a sweep: the number of speeds and the range of the "
         "resistance. For a failed entry: the last line of the error."),
    ],
    # ------------------------------------------------------------------------------------------ Results
    "REPORT COVER": [
        ("Title", "",
         "The title on the cover and in the page header of both reports. Empty: 'Still-water resistance' followed by the project name."),
        ("Client", "",
         "Who the report is for. Printed under the title and in the table of the cover."),
        ("Project number", "",
         "Your job, order or document number. Printed under the title and in the table of the cover."),
        ("Revision", "",
         "The issue of the document (A, 0, Rev 2 …), so that a corrected report can be told from the one it replaces."),
        ("Prepared by", "",
         "The company or person who made the report. Empty: Adriti Techno Engineering."),
        ("Checked by", "",
         "The person who checked the report. Printed on the cover when given."),
        ("Approved by", "",
         "The person who approved the report for issue. Printed on the cover when given."),
        ("Date on the cover", "",
         "The date printed on the cover, as you type it. Empty: the day the report is built."),
        ("Client logo", "PNG, JPEG = picture file formats",
         "A picture file drawn on the cover of both reports, at the right under the title band. The line shows the file that is "
         "set, and says so when the file cannot be found."),
        ("CHOOSE LOGO…", "",
         "Choose the picture file (PNG or JPEG) of the client's logo."),
        ("REMOVE LOGO", "",
         "The reports are built without a client logo again."),
    ],
}
