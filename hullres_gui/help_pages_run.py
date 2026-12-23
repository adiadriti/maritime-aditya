"""Help topics: Mesh, Solve, Results, Runs, Checks and the reports."""


def T(id, group, title, keys, what, why, read, where="", related=()):
    return {"id": id, "group": group, "title": title, "keys": list(keys), "what": what, "why": why, "read": read, "where": where,
            "related": list(related)}


MESH, SOLVE, RES, RUNS, CHK, REP = "Mesh", "Solve", "Results", "Runs", "Checks", "Reports"
STUDY = "Studies"

TOPICS = [
    # ================================================================== Mesh
    T("mesh_page", MESH, "The Mesh page", ["mesh", "meshing", "sizes", "cells"],
      "Where the cell sizes are set and the mesh is made. The mesh is produced by Fluent Meshing from the domain the geometry "
      "stage built.",
      "The mesh decides both the accuracy and the cost of the run.",
      "Choose Coarse, Medium or Fine on the card 'Mesh quality' at the top, look at the wall y+ and the cell estimate it shows, "
      "then press 'Generate mesh'. Everything else is folded under 'All mesh settings in detail': open it to see which rule gave "
      "each size for this hull, or to change a single value. To judge the mesh, run the refinement study.",
      related=["mesh_quality", "mesh_sizes", "mesh_effective", "mesh_yplus_calc", "mesh_refinement", "gl_mesh"]),
    T("mesh_quality", MESH, "Mesh quality: coarse, medium, fine", ["coarse", "medium", "fine", "quality", "level", "size factor", "y+"],
      "One choice that sets every cell size together. Medium is the mesh derived for this hull and these speeds. Coarse makes "
      "every cell edge about 1.4 times longer (about a third of the cells), fine about 0.7 times (about three times the cells). "
      "The Level slider moves the choice inside its class: to the left coarser, to the right finer. The number behind it is the "
      "size factor: 1.00 is medium, 1.41 coarse, 0.71 fine.",
      "The cell count decides the time of the run and the memory it needs; the cell size decides the accuracy. A coarse mesh "
      "answers in a fraction of the time and is right for a first look or a wide speed sweep; a fine mesh is for the final number.",
      "The table under the slider is worked out at once for this hull: the size of the cells on the hull and in the wave zone, "
      "the height of the first cell at the hull, and the wall y+ that this first cell gives at the speed the mesh is sized for "
      "(the highest speed of a sweep) and at every other speed that will run. The first cell moves with the level, so y+ rises "
      "on a coarser mesh and falls on a finer one, but it is kept between 30 and 300, the range in which the wall functions of "
      "the turbulence model are valid. 'Estimate' runs the set-up checks once and adds the cell count. Run coarse, medium and "
      "fine and compare the resistance: if it changes by less than a per cent or two between medium and fine, medium is enough.",
      "mesh.size_factor, mesh.yplus_factor, mesh.quality",
      related=["mesh_page", "mesh_yplus_calc", "mesh_effective", "mesh_refinement", "gl_yplus"]),
    T("mesh_sizes", MESH, "Sizes (metres, before scaling)", ["min size", "max size", "face size", "BOI size", "growth rate", "curvature"],
      "The base cell sizes, given for the 3.014 m reference hull: the smallest and largest surface cell, the size on the hull, the "
      "size inside the wave-zone box, the first cell height and number of layers at the free surface, the growth rate between "
      "neighbouring cells and the curvature angle.",
      "They are the starting point from which the sizes of your hull are derived.",
      "Each is multiplied by L / 3.014 and then tightened where your hull and speed need it (see 'Effective sizes'). Change these "
      "only to make the whole mesh coarser or finer; the size factor of the refinement study does that in one step.",
      "mesh.min_size, max_size, face_size_ship, boi_size, prism_first_height, prism_layers, growth_rate",
      related=["mesh_effective", "mesh_refinement"]),
    T("mesh_effective", MESH, "Effective sizes for this hull", ["automatic", "auto size", "derived", "scaled"],
      "The sizes that will actually be used, after scaling with the hull length and applying the automatic rules: the hull face "
      "size (limited by draught/18 and beam/30), the wave-zone size (at most a 33rd of the wavelength at the speed the mesh is sized for), the "
      "smallest size (a few cells on a transom edge or a bulb), the free-surface first height and band (from the dynamic head "
      "V²/2g) and the hull prism layers.",
      "A slow full ship has short waves and needs finer cells at the free surface than its length suggests; a fast boat needs a "
      "thicker band of layers and a taller domain; a full-scale ship needs many more wall layers. The rules handle these without "
      "your tuning anything.",
      "The rule that set each value is listed in hydro/hydrostatics.md under 'How the set-up was sized'. If the wave zone is "
      "limited ('0.4 x the L-scaled value') the lowest speed is too low for an affordable mesh: narrow the speed range. Switch "
      "mesh.auto_size off to use the plain length-scaled values.",
      "mesh.auto_size, mesh.cells_per_wavelength, mesh.auto_bois",
      related=["gl_wavelength", "gl_boi", "geo_found"]),
    T("mesh_yplus_calc", MESH, "Prism-layer calculator (hull y+)", ["y+", "prism", "first height", "layers", "boundary layer"],
      "It computes the height of the first cell on the hull from the target y+, the speed and the length, and builds the stack of "
      "layers above it. It shows the boundary-layer thickness, how much of it the stack covers, and the ratio of the last layer to "
      "the surface cell size.",
      "The friction is right only if the first cell is at the height the wall treatment expects.",
      "Target y+ 50 suits model scale with wall functions. Above a Reynolds number of 10⁷ the target rises automatically, to 300 "
      "at 10⁹. The last-layer ratio should be 0.3 to 1: when a fixed layer count would end far thinner, the program switches to "
      "an automatic count. For a wall-resolved run set the target to 1 and expect several times more cells.",
      "mesh.hull_prisms.target_yplus, layers, growth, auto",
      related=["gl_yplus", "gl_prism_layers", "gl_wall_functions", "res_yplus"]),
    T("mesh_adaption", MESH, "Interface adaption", ["adaption", "refine", "interface", "dynamic"],
      "An option that lets Fluent refine the cells at the water surface during the solve, where the volume fraction changes.",
      "It sharpens the waves without refining the whole free surface in advance.",
      "It adds cells as the run goes, so the cell count and the time per iteration grow. Each adaption disturbs the solution for a "
      "few iterations (the residuals jump). It is frozen after the set iteration so that the solution can settle. Leave it off for "
      "a first run.",
      "solver.interface_adaption",
      related=["gl_vof", "gl_residual"]),
    T("mesh_beach", MESH, "Numerical beach", ["beach", "damping", "reflection", "outlet", "waves"],
      "A zone before the outlet where Fluent damps the waves (its numerical beach), from a start point to the outlet.",
      "Waves that reach the outlet partly reflect and travel back towards the hull, where they disturb the wave pattern and the "
      "drag. Damping them first removes the reflection, in the way a beach does in a towing tank.",
      "On by default, two wavelengths long but never more than half the water behind the stern. The damping acts on the vertical "
      "velocity relative to the inflow, so the current through the domain is not slowed. The report's set-up table says where it "
      "went; 'none' with a reason when the domain is too short behind the hull.",
      "solver.numerical_beach.enabled, wavelengths, max_share_behind_stern",
      related=["mesh_adaption", "gl_vof"]),
    T("mesh_refinement", MESH, "Mesh refinement study (coarse / medium / fine, GCI)", ["refinement", "GCI", "study", "levels", "size factor"],
      "Three complete runs on meshes whose cell sizes differ by a factor of √2 from one to the next, followed by an estimate of the "
      "error that the mesh leaves in the result.",
      "One mesh gives a number; three give the number and its numerical uncertainty. It is the only way to know whether the mesh "
      "is fine enough when there is no experiment.",
      "It costs about four times one run. The wall y+ is kept the same on all three. Read the result on the Results page: a GCI of "
      "a few per cent with an observed order between 1 and 2 is a sound result.",
      "mesh.refinement.levels, run_levels",
      related=["gl_gci", "res_refinement"]),
    T("mesh_stats", MESH, "Mesh statistics", ["cell count", "orthogonal quality", "skewness", "quality"],
      "After meshing the page shows the number of cells and the minimum orthogonal quality.",
      "A few very distorted cells can make the solve diverge.",
      "Orthogonal quality runs from 0 (worst) to 1. A minimum above 0.1 is fine, 0.05 to 0.1 is marginal, below 0.05 expect "
      "trouble: reduce the size jump between hull and wave zone, or look for slivers in the hull surface.",
      related=["gl_mesh", "solve_diverged"]),
    # ================================================================== Solve
    T("solve_page", SOLVE, "The Solve page", ["solve", "run", "solver", "Fluent"],
      "Where the run is configured, started and watched: iterations, cores, the speed sweep, the convergence checks, and the live "
      "progress.",
      "A run takes hours; this page tells you during that time whether it is going well and when it is good enough to stop.",
      "Start with the defaults. While it runs, read the callout 'What the checks say' under the two convergence pills.",
      related=["solve_settings", "solve_marks", "solve_checks_say", "solve_progress", "solve_stop"]),
    T("solve_settings", SOLVE, "Run settings", ["iterations", "cores", "processors", "time scale factor"],
      "The maximum number of iterations, the number of processor cores Fluent uses, and the time-scale factor of the "
      "pseudo-transient solver.",
      "Too few iterations stop the run before the waves have settled; the core count sets the speed; the time-scale factor trades "
      "stability against speed.",
      "3000 iterations is a safe budget for one speed. Use the physical cores of the machine, leaving one or two free. Keep the "
      "time-scale factor at 0.1 and halve it if a run diverges.",
      "solver.iterations, solver.processor_count, solver.time_scale_factor",
      related=["gl_iteration", "gl_pseudo_transient", "solve_diverged"]),
    T("solve_sweep", SOLVE, "Speed sweep — resistance curve", ["sweep", "speeds", "curve", "range"],
      "A series of runs at several speeds on one mesh, giving the resistance curve. The speeds are given as a list or as a range, "
      "in m/s, knots or Froude numbers.",
      "A ship is judged over a range of speeds, and the humps and hollows of the curve show where it runs efficiently.",
      "One mesh serves the whole sweep and it is sized for the highest speed: the first cell at the hull (y+), the fine band at "
      "the free surface and the cells of the wave zone. Before the sweep starts the program asks which mesh to use: 'Remesh for "
      "the highest speed', or 'Use the current mesh'. It tells you the speed the current mesh was sized for and recommends "
      "remeshing when that is below the highest speed of the sweep (y+ would be above its target and the bow wave could rise out "
      "of the fine band). At the lower speeds the waves are shorter, so they get fewer cells per wavelength; the set-up checks "
      "state the number, and three to six speeds within a factor of 1.5 is a practical sweep. Each speed is a full solve.",
      "sweep.enabled, sweep.speeds, sweep.unit, sweep.waves_sized_for (top or lowest)",
      related=["res_curve", "wl_speed", "mesh_effective", "mesh_quality"]),
    T("solve_locked", SOLVE, "The set-up is locked while a run is going", ["lock", "locked", "running", "cannot change", "grey"],
      "From the moment a run starts until it ends, the Geometry, Waterline, Domain & BOI, Boundaries and Mesh pages "
      "show their values but cannot change them; an amber line at the top of each says so. The water plane and the boxes in the "
      "3-D view cannot be dragged, and another hull or project cannot be opened.",
      "The mesh and the case that Fluent is solving were built from these values. A value changed half way would no longer "
      "describe the run, and the report would state a set-up that was not computed.",
      "Use Stop… or Terminate… first if the set-up must change. The Solve page, the Results page, the help and the '?' of every "
      "card keep working during the run.",
      related=["solve_page", "solve_stop", "solve_terminate"]),
    T("solve_advanced", SOLVE, "Advanced Fluent settings", ["turbulence model", "VOF scheme", "numerics", "relaxation"],
      "The turbulence model, the scheme that keeps the water surface sharp, and the numerical schemes and relaxation factors of the "
      "solver. Folded by default.",
      "They are the solver's internals; the defaults follow Ansys's own procedure for ship resistance.",
      "Open it only with a reason, and change one thing at a time. Lower relaxation factors make a difficult case more stable and "
      "slower.",
      "solver.advanced",
      related=["gl_kw_sst", "gl_vof"]),
    T("solve_marks", SOLVE, "Convergence marks and auto-stop", ["convergence", "numerical", "engineering", "residual target", "window", "tolerance", "stop policy"],
      "Two checks run on every iteration. Numerical: every scaled residual is below the target (0.001). Engineering, or 'steady "
      "drag': over the last window of iterations the drag coefficient stays within a band (0.5 %) of its mean, its two half-window "
      "means differ by less than half that, and its fitted trend is less than a quarter of it.",
      "Residuals show that the equations are being satisfied; the steady-drag check shows that the answer you want has stopped "
      "changing. A free-surface run often satisfies the second while the continuity residual hovers just above its target.",
      "The stop policy decides what ends the run: none (run all iterations), numerical, engineering, either, or both. 'Both' is a "
      "sound choice for unattended runs. When the drag oscillates more slowly than half the window, the check lengthens its window "
      "to two periods of the oscillation, so it does not pass and fail in turn. Neither check counts before the minimum iteration "
      "number.",
      "solver.convergence: residual_target, window, tolerance_pct, min_iterations, stop_on",
      related=["solve_checks_say", "gl_residual", "solve_uncertainty"]),
    T("solve_checks_say", SOLVE, "What the checks say", ["statement", "narrative", "status", "converged", "drifting"],
      "A plain-language statement under the convergence pills, renewed with every progress report. It says which check holds and "
      "since which iteration, which does not and why (with the measured number and the number allowed), whether the largest "
      "residual is falling and when it would reach the target, the period of the drag's oscillation if it has one, the iterative "
      "uncertainty, and what the stop policy will do.",
      "It is the information you need to decide whether to let the run go on, stop it and keep the result, or change something. "
      "For example: 'All residuals have been below 0.001 since iteration 2252. The drag coefficient is still drifting very "
      "slightly (0.19 % over the last 200 iterations; 0.125 % allowed), so the steady-drag check is not yet held.'",
      "If the residuals hold and the drag drifts by a fraction of a per cent, the result is usable to about that accuracy: stop and "
      "save if that is good enough. If a residual is rising, or the drag varies by several per cent after a thousand iterations, "
      "let it run or look at the mesh. The same statement is written to the log at every tenth of the run, shown in the Stop "
      "dialog, and printed in the reports.",
      related=["solve_marks", "solve_stop", "solve_uncertainty"]),
    T("solve_uncertainty", SOLVE, "Iterative uncertainty and the period mean", ["U_I", "oscillation", "period", "mean"],
      "The drag of a steady free-surface run usually oscillates a little around its final value. The iterative uncertainty is half "
      "the range of the drag over the checking window. The post stage also reports the coefficients averaged over two whole "
      "periods of that oscillation.",
      "The value at the last iteration depends on where the oscillation happened to be when the run ended; the period mean does "
      "not.",
      "An iterative uncertainty of 0.2 % is very good; 1 % is acceptable for comparing designs; several per cent means the run was "
      "stopped too early. Quote the period mean with the uncertainty: C_T = 0.00475 ± 0.2 %.",
      related=["solve_checks_say", "res_bottom_line"]),
    T("solve_progress", SOLVE, "Simulation progress", ["progress", "ETA", "iteration", "seconds per iteration", "residual chart"],
      "The progress bar covers the whole run (finished stages plus the share of the current one). The table lists the stage, the "
      "iteration, the elapsed time, the measured seconds per iteration, the estimated time to go, the largest residual, the drag "
      "and friction coefficients, the average y+ and the state of the two checks. Below it is the residual chart.",
      "It tells you how long the run will take and whether it behaves.",
      "Residuals should fall and level off; C_d should approach a steady value within a few hundred iterations and then oscillate "
      "gently. The row 'Steady-drag criteria' shows the three measured values against their limits.",
      related=["solve_checks_say", "gl_residual", "solve_monitors"]),
    T("solve_monitors", SOLVE, "Monitors", ["cd", "cf", "drag", "monitor", "history", "chart export"],
      "Charts of the quantities Fluent records every iteration: the drag and friction coefficients, the drag force and the y+ of "
      "the hull.",
      "The history of the drag is the direct evidence of convergence.",
      "Look for a curve that has flattened. Right-click a chart to export its data as CSV or JSON.",
      related=["solve_progress", "solve_marks"]),
    T("solve_stop", SOLVE, "Stop…", ["stop", "save", "discard", "interrupt"],
      "Ends the run in an orderly way and asks what to do with it. Save the current state: finish the iteration block, write case "
      "and data, post-process and report the solution as it is. Discard: write nothing more. Stop after the current stage: let the "
      "solve run to its end and start nothing after it.",
      "A run that is converged enough need not burn the rest of its iterations, and a run that is going wrong should be ended "
      "without losing what it has.",
      "The dialog shows what the convergence checks say at that moment: use it to decide. A stop while Fluent is still starting "
      "or setting up keeps nothing, because nothing has been computed; a stop during meshing lets the mesh finish and ends the run "
      "before the solve. In a sweep the finished speeds are kept and reported.",
      related=["solve_checks_say", "solve_terminate"]),
    T("solve_terminate", SOLVE, "Terminate…", ["kill", "terminate", "abort"],
      "Kills the Fluent process immediately and asks whether to keep the files already on disk or delete the partial solver "
      "output.",
      "It is for a run that hangs or that you need gone at once.",
      "Nothing is written after the kill; the latest autosave, if any, is the most recent state on disk. Prefer Stop… whenever "
      "Fluent still responds.",
      related=["solve_stop"]),
    T("solve_diverged", SOLVE, "A diverging solve", ["diverge", "divergence", "blow up", "floating point", "NaN"],
      "A solve diverges when its residuals grow without bound instead of falling, ending in meaningless numbers. The program "
      "watches for it between blocks of iterations: a scaled residual above 1 (worse than at the start) and ten times its recent "
      "low for five iterations, the drag running away at every one of five iterations, or a value that is not a number.",
      "Iterating on would only use the licence; and a diverged solution must not be post-processed as if it were a result.",
      "The solve first goes back to the older of its last two healthy states and carries on with the time-scale factor halved "
      "(at most twice; the reports say so). If it blows up again, or no healthy state was kept, the run stops with a statement "
      "naming the equation and the iteration. Then: halve the time-scale factor again, check the minimum orthogonal quality of "
      "the mesh, make sure the free-surface band is not thicker than the air height, and run the solve stage again. A brief "
      "jump after a mesh adaption is normal and is not counted.",
      "solver.divergence_check, solver.divergence_retry, solver.time_scale_factor",
      related=["solve_settings", "mesh_stats", "gl_pseudo_transient"]),
    # ================================================================== Results
    T("res_page", RES, "The Results page", ["results", "output", "post"],
      "Everything the run produced: the resistance and its parts, the comparison with the empirical estimate, y+, the wake, the "
      "wave profile, the views drawn on the hull, stability and moments, and the buttons that build the reports.",
      "It is where the engineering answer is read and judged.",
      "Start with the bottom line at the top, then check y+ and convergence before trusting the coefficients.",
      related=["res_bottom_line", "res_coefficients", "res_yplus", "res_views", "rep_page"]),
    T("res_bottom_line", RES, "Bottom line", ["summary", "bottom line", "verdict"],
      "A few sentences at the top of the page that state the result and how far to trust it: C_T with the resistance and effective "
      "power, the share of friction, the period-mean value with its iterative uncertainty, the difference from Holtrop-Mennen, the "
      "state of the convergence checks, the y+ verdict, the sinkage and trim the free hull would take, the nominal wake, and for a "
      "transom stern the transom's contribution.",
      "It answers 'what came out and is it good?' before you read any table.",
      "Units follow the size: millimetres and newtons for a model, metres and kilonewtons or meganewtons for a ship.",
      related=["res_coefficients", "solve_checks_say", "solve_uncertainty"]),
    T("res_coefficients", RES, "CFD coefficients (post stage)", ["C_T", "C_F", "C_P", "R_T", "P_E", "table", "vertical force", "pitch moment"],
      "The table of results for the whole ship: C_T, C_F, C_P, C_R, the wave-resistance estimate C_W, the form factor, the "
      "resistance R_T, the effective power P_E, the Holtrop-Mennen values beside them, Fluent's own monitor values, the vertical "
      "force and pitch moment, and the sinkage and trim estimates.",
      "These are the numbers that go into a powering calculation.",
      "C_T = C_F + C_P. Compare C_F with the ITTC-57 line and C_T with Holtrop. Signs: vertical force up positive, pitch moment "
      "bow up positive, sinkage down positive, trim bow down positive. For a half domain the forces are already doubled.",
      related=["gl_ct", "gl_cf", "gl_cp_pressure", "gl_cw", "gl_holtrop", "gl_effective_power", "gl_sinkage_trim"]),
    T("res_curve", RES, "Resistance curve — speed sweep", ["curve", "sweep", "R_T vs speed", "hump"],
      "After a speed sweep: R_T, the coefficients and P_E against speed and Froude number, with the Holtrop-Mennen curve.",
      "It shows where on its speed range the hull is efficient.",
      "R_T should rise smoothly and ever faster. C_T against Fn shows humps where the bow and stern waves add up and hollows where "
      "they cancel; a service speed in a hollow is economical. A self-propelled sweep adds rpm, t and w_T at each speed. The "
      "verdict column gives each speed's sanity verdict; hover it for the values to check (a drag that has not settled, a "
      "thrust balance that has not settled, a thrust deduction outside 0 to 1), and an open ring marks that speed on the curves. "
      "R_T and the coefficients are the mean over a whole swing of the drag where one was found, else the last iteration; hover "
      "C_T to R_T to see which. A speed needs about 15 passes of the water past the hull for a whole swing: the set-up check "
      "'Sweep iteration budget' says when sweep.iterations_per_speed gives fewer.",
      related=["solve_sweep", "gl_fn", "gl_wave_resistance"]),
    T("res_yplus", RES, "Wall y+ on the hull", ["y+", "yplus", "histogram", "band", "verdict"],
      "Statistics of y+ over the wetted hull: the area-weighted mean, the range, the share of the area inside the target band, a "
      "histogram, and a verdict (good, acceptable, poor). 'Show y+ in 3-D' paints it on the hull.",
      "It is the check that the mesh at the wall did what the calculator planned, and so that the friction can be trusted.",
      "Good: more than 90 % of the wetted area inside the band (half to twice the target). Low values at the bow and stern ends and "
      "in separated regions are normal. If most of the hull is outside the band, correct the target y+ or the sizing speed and "
      "re-mesh.",
      related=["gl_yplus", "mesh_yplus_calc", "gl_cf"]),
    T("res_wake", RES, "Nominal wake at the propeller plane", ["wake", "w_n", "disk", "radial", "propeller"],
      "The wake fraction w_n averaged over the propeller disk, its distribution along the radius, and a picture of the axial "
      "velocity u/V on the disk. u/V = 1 is undisturbed flow; lower values are the hull's wake.",
      "It is the inflow the propeller designer must work with.",
      "A deep, narrow deficit at the top of the disk (12 o'clock) is typical of single-screw ships and is what causes propeller "
      "vibration. If part of the disk is inside the hull or above the water, that part is left out of the mean and the statement "
      "says how much. The model-scale wake is larger than the ship's.",
      related=["gl_nominal_wake", "gl_wake_fraction", "dom_propeller"]),
    T("res_propeller", RES, "Propeller: self-propulsion and design data", ["propeller", "design", "B-series", "Keller", "Burrill",
                                                                          "self-propulsion", "eta_D", "clearance"],
      "The self-propulsion point of a self-propelled run, and the recommended data for the design of the propeller from "
      "any run: a Wageningen B-series propeller for each blade number from 3 to 6, with the one recommended.",
      "It is where the propeller design starts: the diameter the stern has room for, the blade area cavitation asks for, "
      "the pitch and rate of revolutions of the best efficiency, and the power the engine must give.",
      "The chain: the resistance (the ship's by ITTC-78 when the run has a scale); the wake w, thrust deduction t and eta_R "
      "(the CFD self-propulsion point, or Holtrop 1984); the room at the stern (class clearances: ABS 25 % D at the tip, "
      "DNV at 0.7 R); Keller's minimum blade area; the pitch ratio of the best open-water efficiency for the thrust "
      "T = R_T / (1 - t) at V_A = V (1 - w); Burrill's back-cavitation check at 0.7 R (5 % or 10 % line); eta_D = "
      "eta_0 eta_H eta_R; the brake power with the shaft efficiency and the sea and engine margins (MAN). The best eta_D "
      "that passes is recommended. Twin screws, ducted, controllable-pitch and highly skewed propellers, the blade sections "
      "and the excitation analysis are for the later propeller-design subsystem.",
      related=["res_wake", "gl_nominal_wake", "gl_wake_fraction"]),
    T("res_refinement", RES, "Mesh refinement study (GCI)", ["GCI", "refinement", "uncertainty", "Richardson", "order"],
      "The result of the three-mesh study: each level's cell count and coefficients, the observed order of convergence p, the value "
      "extrapolated to an infinitely fine mesh, and the grid convergence index of the fine and medium meshes.",
      "It is the numerical uncertainty of the result due to the mesh.",
      "Quote the fine-mesh value with its GCI as the uncertainty. Monotonic convergence with p between 1 and 2 is the healthy case. "
      "If the three values oscillate, or the differences are smaller than the iterative uncertainty of each run, the estimate is "
      "not reliable: run each level longer.",
      related=["gl_gci", "mesh_refinement", "solve_uncertainty"]),
    T("res_sequence", RES, "Mesh sequence", ["sequence", "coarse to fine", "levels", "free sinkage", "free trim", "interpolation"],
      "The run solved on a sequence of meshes, coarse to fine: each mesh starts from the solution of the one before, and with free "
      "sinkage and trim the hull is moved between the meshes to the sinkage and trim its forces give. The table lists each mesh "
      "with its cells, iterations, wall time, why it stopped, its C_T and the attitude it pointed to; the picture shows the drag "
      "over all the meshes and the attitude from mesh to mesh.",
      "The coarse meshes are cheap and bring the flow and the attitude close to their end state, so the fine mesh needs far "
      "fewer iterations than when it starts from still water.",
      "C_T should change less and less from mesh to mesh. The sentence under the table says whether the sinkage and trim settled "
      "between the last two meshes; if not, the last mesh was solved once more (shown as '(again)'), and if they still had not "
      "settled, continue the run or add a level.",
      related=["res_refinement", "res_moments"]),
    T("res_theory", RES, "Theory and CFD side by side", ["theory", "holtrop", "kelvin", "flat plate", "actuator disk", "momentum theory",
                                                         "comparison", "empirical"],
      "Every result the program computes from published methods, beside the CFD value it can be compared with: Holtrop and "
      "Mennen's resistance and its components, the ITTC-57 friction, the ITTC-78 extrapolation term by term with Holtrop's "
      "ship estimate, Kelvin's wavelength and the bow-wave head, the flat-plate boundary layer and the y+ target, the set-up's "
      "cell count and passes of the water, Holtrop's propulsion factors, momentum theory at the disk, and the hydrostatics.",
      "The theory shows whether the CFD is in the expected range and where it differs; the CFD shows what the regression or the "
      "linear theory cannot (the real split of the resistance, the wake of this stern, the waves of this hull).",
      "Read the Comparison column: a few per cent on R_T is typical for a hull inside Holtrop's data; the wake and the thrust "
      "deduction of a twin or unusual stern can differ widely from Holtrop's regression, which is why the run measures them. "
      "The same tables are in the PDF, HTML and PowerPoint reports and in post/theory.json.",
      related=["res_propeller", "gl_holtrop"]),
    T("res_wave_profile", RES, "Wave profile on the hull", ["wave profile", "elevation", "crest", "trough"],
      "The height of the water surface along the side of the hull, from bow to stern.",
      "It shows the bow wave, the trough along the shoulders and the stern wave, and it is a classic quantity to compare with tank "
      "measurements.",
      "Expect a crest just aft of the stem (up to a third of the dynamic head V²/2g), a trough near the forward shoulder and a "
      "second crest towards the stern. For a transom stern the water line across the transom is reported separately, with whether "
      "the transom runs wet or dry.",
      related=["gl_free_surface", "gl_transom"]),
    T("res_views", RES, "Results on the geometry", ["views", "Cp", "skin friction", "wave pattern", "wave cuts", "streamlines", "dR/dx"],
      "Pictures of the solution drawn on the hull and around it. Pressure coefficient on the hull with the wave profile. Skin "
      "friction with limiting streamlines (the direction of the flow at the surface). Where the resistance comes from: the force "
      "per metre of length, split into pressure and friction, over the sectional-area curve. The wave pattern with the Kelvin "
      "wedge. Longitudinal wave cuts. The flow at half draught. The wake plane with the propeller disk. Two 3-D renderings.",
      "A number says how much; these show why. They locate the regions of the hull that cause the resistance.",
      "Pressure: red at the bow (stagnation), blue along the shoulders (suction). Friction: highest at the bow, falling aft; "
      "streamlines that converge or reverse mark separation. dR/dx: positive where the hull is pushed back; for a transom stern the "
      "transom's force is drawn as a separate bar at the stern. Wave cuts lie outside the hull's beam. All views scale with the "
      "hull.",
      related=["gl_kelvin_wedge", "gl_cp_pressure", "gl_cf", "gl_transom", "res_flow"]),
    T("res_flow", RES, "Flow around the hull", ["flow field", "sections", "secondary flow", "vorticity", "bilge vortex", "centre plane",
                                               "depth planes", "propeller disk", "boundary layer", "streamlines", "flowfield.npz"],
      "Pictures of the water around the hull, read back from the case and data files Fluent saved at the end of the solve: "
      "3-D streamlines past the hull; nine transverse sections from the bow to behind the stern with the flow across them as "
      "arrows; the same sections coloured by the axial vorticity; the centre plane with the axial velocity and the pressure of the "
      "flow; horizontal planes at four depths; the flow into the propeller disk; velocity profiles of the boundary layer on the side. "
      "They are listed with the other views under 'Results on the geometry'.",
      "The resistance numbers say how much; these show where the water goes and why. Bilge vortices, a thick wake or a separated "
      "stern flow cost resistance and spoil the inflow to the propeller, and they are found here rather than in a table.",
      "Velocities are divided by the ship speed V. In the sections, red and blue vorticity of equal size either side of the centre "
      "line is a pair of bilge vortices turning opposite ways (the computed half is mirrored). A dark, deep wake behind the stern is "
      "a thick boundary layer or separation. On the centre plane the pressure is that of the flow alone (the still-water head is "
      "taken off): red at the stem, blue under the mid-body. The boundary-layer thickness is compared with a flat plate of the same "
      "length. The reading needs no licence and takes about 20 s for 1.5 million cells; it is switched by post.flow_field (and "
      "post.flow_field_studies for speed-sweep and refinement points). It is the flow of the last iteration saved: an unconverged "
      "run shows an unconverged flow.",
      related=["res_views", "gl_axial_vorticity", "gl_bl_thickness", "gl_wake_harmonics", "gl_nominal_wake"]),
    T("res_moments", RES, "Centre of gravity, stability and moments", ["moments", "pitch", "sinkage", "trim", "GZ", "stability"],
      "The stability values at the run's loading condition (KG, GM, the righting-arm curve), the hydrodynamic forces and moments "
      "about the centre of gravity, and the sinkage and trim the hull would take if it were free.",
      "The moment of the flow about the centre of gravity is what trims a ship under way.",
      "Moments are bow up positive, trims bow down positive: a negative pitch moment gives a positive (bow-down) trim. Without a KG "
      "the reference point is the LCG on the still waterline and the curve shown is KN, not GZ. A trim estimate above about half a "
      "degree is worth a second run with that trim modelled.",
      related=["gl_sinkage_trim", "gl_gm", "gl_gz", "gl_kn", "wl_cg"]),
    # ================================================================== Runs
    T("study_page", STUDY, "The Studies page", ["study", "studies", "designs", "speeds", "conditions", "hull variants", "design table"],
      "Several designs of this project run one after the other: a range of speeds, a table of conditions (speed, draught, trim, "
      "displacement), or several hull files. The project as it is when the study is made is its base (design 1); each design "
      "changes only what its row gives.",
      "It answers the questions a towing tank answers with a series of runs: the resistance and power against speed, the effect "
      "of a draught or a trim, which of several hulls is best, with every design set up the same way.",
      "Make a study in 'New study', then 'Run the study': each design becomes an entry of the run queue (Solve page) in a folder "
      "of its own, and the table fills as they finish. 'Load into the pages' brings a design back into the pages, its results on "
      "the Results page. 'Export CSV and Excel' writes the table into the study's folder.",
      related=["study_new", "study_designs", "study_curves", "study_compare", "solve_queue"]),
    T("study_new", STUDY, "New study", ["new study", "varies", "speeds", "table", "hull files", "each design", "one mesh for all speeds"],
      "What the study varies (speeds; a table of conditions; hull files), how each design runs (one mesh; a mesh sequence, coarse "
      "to fine; or, for speeds, all of them on one mesh, each speed started from the one before) and the values.",
      "One mesh for all speeds is the quickest way to a resistance curve; a run per design gives each design the mesh made for "
      "it, and with the mesh sequence its own sinkage and trim.",
      "A row changes only the inputs it gives: an empty cell keeps the base's value. A hull file must be a CAD solid (the domain is "
      "built from it); the base hull's boxes, propeller position and centre of gravity are not carried over to another hull.",
      related=["study_page", "tt_run"]),
    T("study_designs", STUDY, "The designs of a study", ["design table", "state", "run again", "load", "export", "excel", "csv"],
      "One row per design: its inputs, its state (waiting, running, done, stopped, failed, not run, or changed since its run) and "
      "what it gave: total resistance, C_T, effective power, the sinkage and trim of the free hull, the verdict of the sanity limits.",
      "The state is read from the design's own folder first: a result there whose configuration is the design's own is done; a "
      "row whose inputs changed since does not show the old result as its own.",
      "'Run again what failed or was stopped' puts those designs (and changed ones) in the queue again. The exported table writes "
      "the folders relative to the study, so the study folder can be moved or sent.",
      related=["study_page", "solve_queue"]),
    T("study_curves", STUDY, "Curves of a study", ["curves", "resistance curve", "sinkage", "trim", "speed"],
      "The total resistance, the sinkage and the trim of the free hull against the speed (when every design has one) or the design.",
      "The shape of the curves shows what the table hides: a hump of the wave resistance, a trim that changes sign.",
      "The study's folder also gets study_curves.png (resistance, and sinkage and trim on two axes) with the export.",
      related=["study_page"]),
    T("study_compare", STUDY, "Compare with the base", ["compare", "base", "pictures", "scenes"],
      "The same picture of design 1 (the base) and of the design selected in the table, side by side: the hydrostatics, the "
      "convergence, the free surface and wave profile, the views on the geometry.",
      "A change of speed, draught or hull shows in the wave pattern and the pressure on the hull at a glance.",
      "Each picture keeps its own colour scale: compare the shapes and read the values on each scale. A click opens a picture at "
      "full size. For one scale and linked cameras, use Compare in 3-D on the Study card (it opens the study report in the "
      "browser).",
      related=["study_page", "res_views"]),
    T("runs_page", RUNS, "The Runs page", ["database", "history", "compare", "runs"],
      "A list of every finished run, sweep and refinement study, kept in a small database. Each row shows the speed, the "
      "coefficients, the cell count, y+, the wake, the loading condition (draught, modelled trim, LCG, KG) and the sinkage and trim "
      "estimates.",
      "It keeps the history of a project in one place and makes runs comparable.",
      "Select rows to plot their C_T against Froude number, open a run's folder or report, load its configuration back into the "
      "project, or export the table to CSV. Deleting a row removes the record, not the run folder.",
      "database.path",
      related=["gs_project"]),
    # ================================================================== Checks
    T("chk_page", CHK, "The Checks page", ["checks", "set-up checks", "warnings", "fail"],
      "A list of automatic checks on the set-up, each marked OK, WARN, FAIL or INFO with a one-line reason and a suggested fix. "
      "They cover the hull, the domain, the refinement boxes, the mesh sizes, the wall layers, the solver settings, the propeller "
      "plane and the sweep.",
      "They catch the mistakes that waste a day of computing: a hull outside the domain, waves the mesh cannot resolve, a y+ in "
      "the wrong range.",
      "FAIL means the run would not work or would give a wrong answer: fix it. WARN means it would run but deserves a look. INFO "
      "states a fact, such as the transom regime. The checks run automatically before 'Run all'.",
      related=["chk_env", "mesh_effective", "dom_extents"]),
    T("chk_env", CHK, "Environment checks", ["environment", "Ansys", "licence", "packages", "doctor"],
      "Checks of the computer: the Python packages, the Ansys installation and its version, the licence server, the graphics "
      "driver and the free disk space.",
      "A run can only start if Fluent and a licence are found.",
      "Run them once after installing. A missing licence server is the usual cause of a run that fails at its first stage.",
      related=["chk_page"]),
    # ================================================================== Reports
    T("rep_page", REP, "The reports", ["report", "PDF", "HTML", "PowerPoint", "slides", "deck", "build reports"],
      "'Build reports' on the Results page writes three documents into the report folder: a PDF for printing and filing, an "
      "interactive HTML page in which every chart can be zoomed and hovered and the solution is shown in 3-D, and a PowerPoint "
      "deck to present the run (one picture per slide, the captions in the notes). Every run writes them at its end too.",
      "The report is the record of the run: set-up, mesh, results, convergence and the evidence for each.",
      "The reports are built in the background; the log says when they are written. They always reflect the latest post-processed "
      "results in the folder.",
      related=["rep_sections", "rep_export"]),
    T("rep_sections", REP, "Sections of a report", ["sections", "contents", "bottom line", "convergence"],
      "Bottom line; hull and hydrostatics; domain and mesh; resistance at the design speed with the empirical comparison; "
      "convergence marks with 'What the checks say'; wave pattern and profile; wall y+; nominal wake; the results on the geometry; "
      "centre of gravity, stability and moments; speed sweep; refinement study; theory and CFD side by side; the files of the run.",
      "The order follows the questions a reviewer asks: what was run, what came out, can it be trusted.",
      "Read the bottom line and the convergence section first. If the report says the solver folder holds a later solve than the "
      "results, the monitor charts are left out on purpose: re-run the post stage.",
      related=["res_bottom_line", "solve_checks_say"]),
    T("rep_export", REP, "Chart data export", ["CSV", "JSON", "PNG", "download", "data folder"],
      "Every chart of the HTML report has buttons to download it as a picture (PNG) or its data (CSV, JSON). The same data files "
      "are written to report/data.",
      "The numbers behind a chart can go straight into a spreadsheet or another report.",
      "If a CSV is open in another program when the report is rebuilt, the new data are written to a file with a date in its name "
      "and the log says so.",
      related=["rep_page"]),
]


# ====================================================================== added with the Quick start page
TOPICS += [
    T("mesh_look", MESH, "Look at the mesh", ["show mesh", "view mesh", "cut", "prism layers", "surface mesh", "before solving"],
      "After meshing, the mesh can be drawn in the 3-D view before anything is solved: the surface mesh on the hull, and two "
      "cuts through the volume mesh, the centre plane (half domain) and the still-water plane.",
      "A solve takes hours and a poor mesh wastes them. A minute spent looking at the mesh catches the usual faults: no layers "
      "at the hull, a water surface that is not resolved, cells that jump in size.",
      "On the centre plane look for a stack of thin layers along the hull and a band of thin layers at the water surface that "
      "runs from the inflow to the outflow. On the still-water plane look for fine cells around the hull and in a wedge behind "
      "it, where the waves are, growing smoothly towards the boundaries. On the hull, the cells should follow the shape. The "
      "line under the buttons gives the cell count and the typical face size of each surface. The picture is read from the mesh "
      "file of the output folder, without Fluent; it is removed when you leave the Mesh page.",
      "mesh/<project>_hull.msh.h5, mesh/mesh_manifest.json",
      related=["mesh_page", "mesh_quality", "mesh_effective"]),
    T("solve_continue", SOLVE, "Continue a solve", ["continue", "more iterations", "restart", "resume", "autosave", "crash", "not converged"],
      "'Continue the solve' on the card 'Run' adds iterations to the solve that is saved in the output folder. Fluent is "
      "started, the saved case and data are read, and the solver goes on from that state: nothing is set up or initialised again.",
      "A run often turns out to need more iterations than were given, and a long run can be cut short by a crash, a power cut "
      "or a stop. Starting again from zero would throw the computed hours away.",
      "The line under the button says what it starts from: the state the last solve ended with (a finished run, a stop with "
      "'keep', or the convergence policy), or, when the solve did not end properly, the last autosave (written every 'Autosave "
      "every' iterations of the card 'Run settings'). The monitor curves and the two convergence checks carry on from the earlier "
      "history, so the engineering check judges the whole run. The pseudo time-scale factor of 'Run settings' is applied: lower "
      "it first if the solve was restless. The state the continuation started from is kept until the new one is written; a "
      "continuation that is discarded, fails or diverges leaves the earlier result as it was. It is not offered when the mesh "
      "was generated again after the solve, and it applies to a single run, not to the points of a sweep.",
      "command line: --stages continue,post,report --iterations N; solver.continue_iterations",
      related=["solve_page", "solve_settings", "solve_marks", "solve_stop"]),
    T("solve_queue", SOLVE, "The run queue", ["queue", "batch", "overnight", "several runs", "line up", "draughts"],
      "A list of runs that are carried out one after the other. Each entry is a complete copy of the set-up at the moment it "
      "was added, with its own output folder.",
      "Several loading conditions, speeds or hulls can be prepared during the day and computed overnight or over a weekend, "
      "without anyone starting each run by hand.",
      "Set the project up, press 'Add this set-up to the queue', change what differs (the draught, the speed, the hull) and add "
      "again. 'Start the queue' runs the waiting entries in the order of the list. An entry that fails is marked and the next "
      "one starts. Stop… or Terminate… ends the running entry and leaves the rest waiting; 'Start the queue' goes on with them "
      "later. Each entry writes below a folder next to the project's output folder (its name ends in _queue), and every "
      "finished entry appears in the run database of the Runs page, where runs are compared. 'Load into the pages' opens an "
      "entry so that the Results page shows it. The list is kept when the program is closed.",
      related=["solve_page", "solve_alert", "runs_page"]),
    T("solve_alert", SOLVE, "Being told when a run ends", ["alert", "notification", "sound", "finished", "taskbar", "tell me"],
      "When a run or the queue ends, a Windows notification appears, the program's button in the taskbar flashes until you look "
      "at the window, and, if ticked, the Windows default sound plays. The two tick boxes are on the card 'Run'.",
      "Runs take hours. Nobody watches a progress bar that long; the machine should say when it is done or has failed.",
      "The alert comes for runs that used Fluent or lasted longer than a minute, whether they finished, were stopped or failed; "
      "the text gives the resistance of a finished run or the last line of an error. For the queue it comes once, at its end. "
      "Windows may hold notifications back while 'Do not disturb' is on; the flashing taskbar button still shows.",
      related=["solve_page", "solve_queue"]),
    T("rep_cover", REP, "The report cover", ["cover", "client", "project number", "revision", "logo", "prepared by", "title"],
      "What the first page of the PDF and the HTML report says about the document: title, client, project number, revision, "
      "who prepared, checked and approved it, the date and an optional client logo. The fields are on the Results page, folded "
      "under 'Cover details'.",
      "A report that is passed on needs to be identified: which job it belongs to, which issue it is and who stands behind it.",
      "Fill what applies; an empty line is left out of the report. The logo is a PNG or JPEG file, drawn at the right under "
      "the title band. Press 'Build reports' afterwards: the reports are rebuilt from the results on disk, the run is not "
      "repeated. The values are saved with the project.",
      "report.title, report.client, report.project_number, report.revision, report.author, report.checked_by, report.approved_by, "
      "report.date, report.client_logo",
      related=["rep_page"]),
]
