"""Card '?' help items for Mesh and Solve pages."""

from __future__ import annotations

RUN_CARD_TOPIC: dict[str, str] = {
    'MESH QUALITY': 'mesh_quality',
    'SIZES (METRES, BEFORE SCALING)': 'mesh_sizes',
    'PRISM-LAYER CALCULATOR — HULL Y+ AT THE SIZING SPEED': 'mesh_yplus_calc',
    'INTERFACE ADAPTION (STEADY)': 'mesh_adaption',
    'NUMERICAL BEACH (BEFORE THE OUTLET)': 'mesh_beach',
    'MESH REFINEMENT STUDY (COARSE / MEDIUM / FINE, GCI)': 'mesh_refinement',
    'EFFECTIVE SIZES FOR THIS HULL': 'mesh_effective',
    'RUN': 'solve_page',
    'RUN SETTINGS': 'solve_settings',
    'SPEED SWEEP — RESISTANCE CURVE': 'solve_sweep',
    'ADVANCED FLUENT SETTINGS': 'solve_advanced',
    'CONVERGENCE MARKS AND AUTO-STOP': 'solve_marks',
    'SIMULATION PROGRESS': 'solve_progress',
    'MONITORS (REPORT FILE, REFRESHED WHILE RUNNING)': 'solve_monitors',
}

RUN_ITEMS: dict[str, list[tuple[str, str, str]]] = {
    'MESH QUALITY': [
        ('COARSE', '',
         'Every cell edge about 1.4 times longer than on the medium mesh, which gives about a third of the cells. For a first look,'
         ' for checking that a new hull runs at all, and for wide speed sweeps.'),
        ('MEDIUM', '', 'The mesh derived for this hull and these speeds by the sizing rules (size factor 1.00). The normal choice.'),
        ('FINE', '',
         'Every cell edge about 0.7 times the medium one, which gives about three times the cells, the run time and the memory. For'
         ' the final number, and to show that the result no longer depends on the mesh.'),
        ('Level', '',
         'Moves the choice inside its class: to the left coarser, to the right finer. Coarse covers size factors 2.0 to 1.2, medium'
         ' 1.2 to 0.85, fine 0.85 to 0.5. Click the slider first; the wheel then moves it.'),
        ('For this hull', '', 'The quantities that the chosen quality fixes, worked out for the hull that is loaded.'),
        ('With this choice', '', 'Their values with the quality and the level chosen above. They change as you move the slider.'),
        ('Hull face size', '',
         'The edge length of the surface cells on the hull, also given as a fraction of the ship length. Smaller cells follow the '
         'shape of the hull more closely.'),
        ('Wave-zone cell size', '',
         'The edge length of the cells in the box around the hull where the waves are, with the number of cells per wavelength at '
         'the highest speed. About 33 or more resolves the wave pattern; ITTC asks for about 40.'),
        ('First cell at the hull', '',
         'The height of the first of the thin cell layers (prism layers) on the hull, and how many layers there are. This height '
         'decides the wall y+.'),
        ('Wall y+', 'y-plus, the dimensionless wall distance',
         'The distance of the first cell from the hull measured in the units of the boundary layer, at the speed the mesh is sized '
         'for (the highest speed of a sweep). 30 to 300 is the range of the wall functions; below 1 the wall is resolved; 5 to 30 '
         'is the buffer layer, which is avoided. It rises with the speed.'),
        ('Wall y+ at the other speeds', '',
         'The same first cell gives a lower y+ at every lower speed of a sweep; the values are listed so that you can see they stay'
         ' in the range.'),
        ('Cells (estimate)', '',
         'The number of cells the mesh will have, from the volumes of the refinement boxes and the sizes above. Count about 1.3 GB '
         "of memory per million cells for meshing and solving. It appears after 'Estimate'."),
        ('GENERATE MESH', '',
         'Runs the stages up to and including the mesh (hydrostatics, set-up checks, geometry of the flow domain, mesh) without '
         'solving. Use it to look at the cell count and the mesh quality before a long solve.'),
        ('ESTIMATE', '', 'Runs the set-up checks once, without Ansys. They give the cell estimate shown in the table.'),
    ],
    'SIZES (METRES, BEFORE SCALING)': [
        ('Surface min size', '',
         'The smallest cell edge allowed on surfaces, in metres, for the 3.014 m reference hull (default 0.010). It is used where '
         'the surface curves sharply or two surfaces come close.'),
        ('Surface max size', '',
         'The largest cell edge allowed on surfaces, in metres, for the reference hull (default 0.080). It applies on the outer '
         'faces of the domain, far from the hull, and is also the largest cell of the volume mesh.'),
        ('Hull face size', '',
         'The cell edge on the hull surface, in metres, for the reference hull (default 0.010). It decides how well the shape of '
         'the hull and the pressure on it are resolved.'),
        ('Default BOI size', 'BOI = body of influence',
         'The cell size inside the wave-zone refinement box, in metres, for the reference hull (default 0.040). It decides how well'
         ' the waves are resolved.'),
        ('Free-surface prism first height', '',
         'The thickness of the thinnest layer of flat cells at the still water surface, in metres, for the reference hull (default '
         '0.001). Thin layers are needed there because the surface between water and air is a sharp jump.'),
        ('Growth rate', '',
         'How quickly cells may grow from one to the next away from a fine region: 1.2 means up to 20 % larger than the neighbour. '
         'Lower values give a smoother, larger mesh.'),
        ('Curvature normal angle [°]', '',
         'The largest angle allowed between neighbouring surface cells on a curved surface, in degrees (default 18). A smaller '
         'angle puts more cells on curved parts such as the bow and the bilge.'),
        ('Free-surface prism growth', '',
         'The ratio of the thickness of each layer at the water surface to the one before it (default 1.05, each layer 5 % '
         'thicker).'),
        ('Free-surface prism layers', '',
         'The number of thin layers on each side of the still water surface (default 25). Together they form a band that should '
         'cover the height of the waves; the program adds layers at high speed.'),
        ('scale sizes with LWL / 3.014 m', 'LWL = length on the waterline',
         'Ticked: every size above is multiplied by the waterline length of your hull divided by 3.014 m, so the mesh has the same '
         'number of cells along a hull of any size. Unticked: the sizes are used as typed and the automatic sizing is off.'),
        ('imprint the midplane_finer band (workshop; half domain only)', '',
         'Ticked: a band on the symmetry plane around the hull is meshed as finely as the hull itself, as in the Ansys workshop '
         'this set-up follows. It exists only in a half domain.'),
        ('Meshing processes', '',
         'The number of processor cores Fluent Meshing uses to build the mesh. More cores mesh faster; use no more than the '
         'physical cores of the machine.'),
    ],
    'PRISM-LAYER CALCULATOR — HULL Y+ AT THE SIZING SPEED': [
        ('use exactly this target y+ (no change for the Reynolds number or the mesh quality)', '',
         'Ticked, the target y+ above is used as it is. Unticked (the default), the program adjusts it: above a Reynolds number of '
         '1e7 it rises towards 300 (wall functions at full scale), and the mesh quality (coarse, fine) moves it with the rest of '
         'the mesh, kept inside 30-300. Tick it to get the y+ you set, for example a wall-resolved 1; the number of layers is still'
         ' chosen so the stack reaches the hull face size. The y+ the run reaches on the hull is reported on the Results page (card'
         " 'Wall y+ on the hull')."),
        ('USE RECOMMENDED', '',
         "Sets the target y+ recommended for this hull (the line above the button) and ticks 'use exactly'. The recommendation is "
         'worked out for every hull from its own numbers: wall functions (y+ 30-300) when the boundary layer is thick enough, with '
         'the target raised so that the lowest speed of a sweep stays above 30 and raised with the Reynolds number at full scale; a'
         ' wall-resolved first cell (y+ about 1) when the boundary layer is too thin for wall functions. The other choice is given '
         'as the alternative, with its first cell and layer count.'),
        ('grow prism layers on the hull (first height from the target y+ at the top speed)', '',
         'Ticked: thin flat cells (prism layers) are stacked on the hull surface to resolve the boundary layer, the thin sheet of '
         'slowed water next to the hull that carries all the friction. The thickness of the first layer is computed from the target'
         ' y+ at the highest speed of the run.'),
        ('Target y+', 'y+ = dimensionless distance of the first cell from the wall',
         'y+ measures how far the first cell centre is from the hull in units of the boundary layer: y+ = y·u_τ / ν. The input is '
         'the value you want; the table row is the value actually used. 30 to 300 is the range for wall functions (50 is the '
         'default at model scale, rising to 300 at full scale); below 1 resolves the flow down to the wall and costs several times '
         'more cells; 5 to 30 is best avoided.'),
        ('Layers (0 = choose from the boundary layer)', '',
         'The number of prism layers on the hull. With 0 the program chooses the count so that the stack covers the estimated '
         'boundary layer or its last layer reaches about 0.8 of the hull face size.'),
        ('Growth rate', '', 'The ratio of the thickness of each layer to the one below it (default 1.2, each layer 20 % thicker).'),
        ('First height override', '',
         'A fixed thickness of the first layer in millimetres, used instead of the value computed from the target y+. Leave it at '
         "'from y+' unless you must reproduce a given mesh."),
        ('Sizing speed [m/s]', '',
         'The speed for which the layers are sized: the highest speed of the run (the top speed of a sweep, otherwise the design '
         'speed). y+ grows with speed, so every lower speed stays below the target.'),
        ('Re', 'Reynolds number',
         'Re = V·L / ν at the sizing speed: the ratio of inertia to viscous forces. It sets the friction and the thickness of the '
         'boundary layer.'),
        ('ITTC-57 C_F', 'Frictional resistance coefficient from the 1957 friction line of the International Towing Tank Conference',
         'The standard friction coefficient of a smooth surface at this Reynolds number, C_F = 0.075 / (log₁₀ Re − 2)². The '
         'calculator uses it to estimate the friction on the hull before any flow is computed.'),
        ('Wall shear tau_w [Pa]', 'Wall shear stress τ_w, in pascals',
         'The estimated mean friction force per square metre of hull: τ_w = ½ρV²·C_F.'),
        ('u_tau [m/s]', 'Friction velocity u_τ',
         'A velocity scale built from the wall shear stress, u_τ = √(τ_w / ρ) = V·√(C_F / 2). It is what turns a distance from the '
         'wall into y+.'),
        ('First layer height [mm]', '',
         'The thickness of the first prism layer on the hull, in millimetres: 2 × y+ × ν / u_τ, so that the centre of the first '
         'cell sits at the target y+.'),
        ('Layers', '', 'The number of prism layers that will be built, as typed or as chosen by the program.'),
        ('Growth', '', 'The ratio of the thickness of each layer to the one below it.'),
        ('Stack thickness [mm]', '', 'The total thickness of all the layers together, in millimetres.'),
        ('Last layer height [mm]', '',
         'The thickness of the outermost layer, in millimetres. It should be close to the size of the surface cells so that the '
         'mesh passes smoothly from the layers into the cells outside them.'),
        ('Boundary layer at stern (flat plate) [mm]', '',
         'An estimate of how thick the boundary layer has grown by the time it reaches the stern, in millimetres, from the formula '
         'for a flat plate: 0.37·L / Re^0.2.'),
        ('Stack / boundary layer', '',
         'The stack thickness divided by the boundary-layer thickness. Around 1 means the layers cover the whole boundary layer; '
         'below 0.3 the program advises more layers or a higher growth rate.'),
        ('Hull face size [mm]', '',
         'The edge length of the surface cells on the hull that the layers sit on, in millimetres, after scaling and automatic '
         'sizing.'),
        ('Last layer / face size', '',
         'The thickness of the last layer divided by the hull face size. 0.3 to 1 gives a smooth step into the mesh outside; below '
         '0.3 the step is abrupt, above 1.5 the last layer is too thick.'),
        ('y+ at 1.452 m/s', 'y+ expected at the named speed',
         'The y+ that the chosen first layer height gives at the speed named in the row, here the design speed; with a speed sweep '
         'there is one such row for each speed. It should stay inside the range the wall treatment expects (30 to 300 with wall '
         'functions).'),
    ],
    'INTERFACE ADAPTION (STEADY)': [
        ('refine the mesh at the air/water interface during the run (predefined VOF criterion)', 'VOF = volume of fluid, the method that tracks the water surface',
         'Ticked: while it solves, Fluent splits the cells where the water surface currently lies into smaller ones and merges them'
         ' again where the surface has moved away. It sharpens steep waves without refining the whole surface in advance, at the '
         'cost of more cells and a jump in the residuals after each adaption. Off by default.'),
        ('Every N iterations', '',
         'How often the mesh is adapted, in iterations (default 100). Each adaption disturbs the solution for a few iterations, so '
         'do not adapt too often.'),
        ('Maximum refinement level', '',
         'The highest refinement level Fluent may reach when it splits cells at the water surface (1 to 4, default 2). Higher '
         'levels multiply the cell count quickly; the set-up checks warn above level 2.'),
        ('Minimum cell length', '',
         "Cells are not split below this edge length, in millimetres. 'auto' uses half the first height of the free-surface layers."),
        ('Freeze the mesh after iteration', '',
         "The iteration after which the mesh is no longer adapted, so that the solution can settle on a fixed mesh. 'never' keeps "
         'adapting to the end.'),
    ],
    'NUMERICAL BEACH (BEFORE THE OUTLET)': [
        ('damp the waves before the outlet so that they leave without coming back', '',
         "Ticked (the default): Fluent's numerical beach damps the vertical motion of the water over the last part of the domain, "
         'relative to the inflowing current, so the waves die out before the outlet instead of reflecting back towards the hull. '
         'The current itself is not slowed.'),
        ('Length in wavelengths', '',
         'How long the beach is asked to be, in Kelvin transverse wavelengths (2 π V² / g at the speed the mesh is sized for, so '
         'the longest wave of a sweep). Two is usual. It is capped at half the water between the stern and the outlet, so the stern'
         ' wave and the near wake are never damped; when less than half a wavelength fits there is no beach and the set-up log says'
         ' so Fluent 2026 R1 does not take this length: it sets the beach to two of its own wavelengths, computed from the inflow, '
         'before the outlet; the set-up log and the solver manifest give the beach Fluent applied.'),
    ],
    'MESH REFINEMENT STUDY (COARSE / MEDIUM / FINE, GCI)': [
        ('Run', '',
         'Tick the levels to include in the study. Three levels give the observed order of convergence; with only two the program '
         'assumes the theoretical order 2, which makes the error estimate weaker.'),
        ('Level', '', 'The name of the mesh level: coarse, medium (the mesh of a normal run) or fine.'),
        ('Size factor', '',
         'The number by which every cell size is multiplied for this level: 1.414 (√2) for coarse, 1 for medium, 0.707 for fine. A '
         'step of √2 between levels is the recommendation of the International Towing Tank Conference. The first layer on the hull '
         'is kept the same so that y+ does not change.'),
        ('Cells (estimate)', '',
         'A rough count of the cells of this level, in millions (M), from the medium estimate divided by the cube of the size '
         'factor. Check it against the memory of the machine: the set-up checks count about 1.3 GB per million cells.'),
        ('RUN REFINEMENT STUDY', '',
         'Runs the whole study: hydrostatics, checks and geometry once, then mesh, solve and post-processing for each ticked level,'
         ' then the report. It costs about four times a single run. The result is the GCI, the grid convergence index: the '
         'numerical uncertainty of the result due to the mesh, shown on the Results page.'),
    ],
    'EFFECTIVE SIZES FOR THIS HULL': [
        ('Sizing', '',
         'Whether the sizes below were derived automatically from the hull and the speed range, or are only the base values scaled '
         'with the length (automatic sizing switched off).'),
        ('Scale factor L / 3.014', 'L = length on the waterline',
         'The waterline length of your hull divided by the 3.014 m of the reference hull. Every base size is multiplied by it; '
         'during a refinement study the size factor of the level is shown as well.'),
        ('Hull face size', '',
         'The cell edge that will be used on the hull surface, also given as a fraction of the length (L/n), with the rule that set'
         ' it. The automatic rule limits it to about 1/18 of the draught and 1/30 of the beam so that the cross-section is '
         'resolved.'),
        ('Smallest / largest surface size', '',
         'The smallest and largest cell edges allowed on surfaces, with the rule that set the smallest. A transom edge or a bulb '
         'needs a few small cells across it.'),
        ('Wave-zone cell size', '',
         'The cell size inside the refinement box around the hull at the level of the water surface, with the rule that set it. It '
         'is chosen from the length of the waves at the speed the mesh is sized for, the highest speed of the run; the lower speeds'
         ' of a sweep have shorter waves and so fewer cells per wavelength.'),
        ('Cells per wavelength at the lowest speed', '',
         'How many wave-zone cells fit into one wavelength (the distance between two wave crests, 2πV²/g) at the lowest speed of '
         'the run. With a single speed it is the same number as at the highest speed. In a sweep it is lower, because the mesh is '
         'sized for the highest speed; below about 20 the set-up checks warn that the waves at that speed are under-resolved.'),
        ('Free-surface first cell height', '',
         'The thickness of the thinnest layer of cells at the still water surface, with the rule that set it. Slow runs with low '
         'waves need a thinner layer.'),
        ('Free-surface band each side', '',
         'The number of thin layers and their total thickness above and below the still water. The band should cover the height of '
         'the waves: at least 0.44 of V²/2g at the highest speed, and no more than 0.8 of the air height or 0.9 of the draught.'),
        ('Sizing speed / bow rise V²/2g', '',
         'The highest speed of the run, for which the layers are sized, and the dynamic head V²/2g at that speed: the height to '
         'which water can pile up at the bow. The ratio in brackets compares the free-surface band with that rise.'),
        ('Domain top / bottom', '',
         'The heights of the top and bottom faces of the domain in metres relative to the still water (z = 0, positive up), each '
         'with the rule that set it.'),
        ('Outflow', '',
         'The x position of the outflow face in metres (positive is behind midship), with the rule that set it: the configured '
         'distance, or lengthened to hold 1.5 wavelengths behind the hull.'),
        ('Refinement box boi_wake', 'BOI = body of influence, a region of finer mesh',
         "One row for each body of influence, with its name and cell size. '(derived: follows the hull)' means the program made it "
         "and keeps it fitted to the hull, the waterline and the speed; '(yours)' means you added or edited it and it stays as you "
         'made it. boi_wake is the default box around the hull and its near wake.'),
        ('Added at the hydro stage', '',
         'Refinement boxes that the first stage of a run will add by itself for this hull: one behind a transom that reaches below '
         'the water and, when the wake measurement is on, one around the propeller disk.'),
        ('Cells per wavelength at the highest speed', '',
         'How many wave-zone cells fit into one transverse wave at the highest speed that runs on the mesh, the speed the mesh is '
         'sized for. 33 or more is resolved.'),
    ],
    'RUN': [
        ('RUN SOLVER + POST', 'POST = post-processing',
         'On the Solve page: solves the flow on the mesh that already exists, then extracts the results (post-processing) and '
         'builds the reports. Use it after changing only solver settings, when no new mesh is needed.'),
        ('RUN EVERYTHING', '',
         'On the Solve page: runs all seven stages in order: hydrostatics, set-up checks, geometry, mesh, solve, post-processing '
         'and report.'),
        ('STOP…', '',
         'Ends the run in an orderly way and asks what to keep: save the current state and report it as it is, discard it, or let '
         'the current stage finish and start nothing after it. The dialog shows what the convergence checks say at that moment.'),
        ('TERMINATE…', '',
         'Kills the Fluent process at once and asks whether to keep or delete the files already on disk. Nothing is written after '
         'the kill, so prefer STOP… whenever Fluent still responds.'),
    ],
    'RUN SETTINGS': [
        ('Hull motion', '',
         'How the hull attitude is treated during the run: Captive holds the hull fixed at its static draught and trim; '
         'Quasi-static sinkage & trim runs the coarse-to-fine mesh sequence and re-floats the hull between meshes from the '
         'hydrodynamic vertical force and pitch moment; Transient 2-DOF DFBI frees heave and pitch dynamically.'),
        ('Iterations', '',
         'The maximum number of solver steps. The solver starts from a guess and improves it step by step; a resistance run needs a'
         ' few thousand because the wave pattern takes time to form. 3000 is a safe budget for one speed.'),
        ('Pseudo time-scale factor', '',
         'A factor on the pseudo time step that Fluent works out by itself for marching towards the steady solution (default 0.1). '
         'A larger value converges in fewer iterations but can become unstable; halve it if a run diverges.'),
        ('after a blow-up, go back to a healthy state and retry with half the time-scale factor', '',
         'Ticked (the default): while the solve runs, the data of the last two healthy block ends are kept; if the solve blows up, '
         'it goes back to the older of them and carries on with the time-scale factor halved, at most twice. The iteration count '
         'stays the same, the replaced iterations leave every chart, and the reports say that it happened. Unticked: a blow-up '
         'stops the solve. It is not used with interface adaption, whose mesh changes as the solve runs.'),
        ('Solver processes', '',
         'The number of processor cores Fluent uses for the solve. Use the physical cores of the machine, leaving one or two free.'),
        ('Precision', '',
         'The number format of the solver: double (about 16 significant digits) or single (about 7). Keep double: the small '
         'pressure differences of a free-surface flow need it.'),
        ('Autosave every', '',
         'The number of iterations between automatic saves of the Fluent data file into the solver folder of the run (default 500);'
         ' only the two most recent are kept. They are what is left on disk if the run is terminated or the machine fails, and the '
         'state from which a solve that did not finish can be continued.'),
        ('show the Fluent window while it runs (ui_mode gui)', 'gui = graphical user interface',
         'Ticked: the Fluent window is visible during the run, so you can watch or inspect the case there. Unticked: Fluent runs '
         "hidden, which is the normal way. 'ui_mode' is the name of this setting in the project file."),
    ],
    'SPEED SWEEP — RESISTANCE CURVE': [
        ('run a speed sweep on one mesh (sized for the top speed) → resistance curve', '',
         'Ticked: the run solves several speeds one after another on the same mesh and gives the resistance as a curve against '
         'speed. The mesh (wall layers, free-surface band and wave zone) is sized for the highest speed, so the lower speeds have '
         'fewer cells per wavelength; the set-up checks say how many. Each speed is a full solve.'),
        ('Unit / definition', '',
         'The unit of the speeds typed below (m/s, knots or Froude number) and how they are given: as a range with evenly spaced '
         'points, or as a list.'),
        ('Range min / max / points', '',
         'The lowest speed, the highest speed and the number of speeds, spaced evenly between the two. Three to six speeds within a'
         ' factor of 1.5 make a practical sweep.'),
        ('List', '',
         "The speeds typed one by one, separated by commas, in the unit chosen above. Used when the definition is 'list'."),
        ('Iterations per speed', '',
         "The number of iterations for each speed of the sweep. 'same as above' uses the iteration count of the run settings."),
        ('include the design speed', '',
         'Ticked: the speed set on the Waterline page is added to the sweep when it is not already among the speeds.'),
        ('#', '', 'The number of the speed in the sweep, in the order the speeds are run.'),
        ('V [m/s]', 'Speed in metres per second', 'The speed of this point of the sweep.'),
        ('V [kn]', 'Speed in knots', 'The same speed in knots: 1 knot = 0.5144 m/s.'),
        ('Fn', 'Froude number',
         'The same speed as a Froude number, Fn = V / √(g·L): the speed made independent of the size of the ship.'),
        ('hull y+ (est.)', 'Estimated y+ on the hull (est. = estimated)',
         'The y+ expected at this speed with the first layer height chosen for the highest speed. y+ is the dimensionless distance '
         'of the first cell from the wall; it should stay between 30 and 300 with wall functions.'),
        ('RUN SPEED SWEEP', '',
         'Runs the whole sweep: hydrostatics, checks, geometry and mesh once, then solve and post-processing for each speed, then '
         'the report with the resistance curve.'),
        ('SWEEP ON THE EXISTING MESH', '',
         'Runs the sweep and the report on the mesh that is already in the output folder, without meshing again. The mesh must have'
         ' been made with the sweep switched on, so that it is sized for these speeds.'),
        ('Which mesh? (asked when the sweep starts)', '',
         'One mesh serves the whole sweep and has to suit its highest speed. When a mesh exists the program tells you the speed it '
         'was sized for and asks whether to remesh for the highest speed or to use the current mesh.'),
    ],
    'ADVANCED FLUENT SETTINGS': [
        ('Turbulence model', '',
         "The model that supplies the effect of the turbulent eddies, which are too small to compute directly. The default 'sst' is"
         ' the k-ω SST model (shear stress transport), the standard for ship flows. The others (k-ω BSL, GEKO, realizable k-ε, '
         'Spalart-Allmaras) are for comparison only.'),
        ('Near-wall treatment', '',
         "The wall treatment handed to Fluent's turbulence model. 'default' leaves Fluent's own treatment for the chosen model "
         'untouched, which is what the workshop set-up uses. The other entries (enhanced wall treatment, scalable wall functions, '
         'Menter-Lechner) are requested from Fluent and skipped with a note in the log when the model does not offer them.'),
        ('VOF scheme', 'VOF = volume of fluid',
         'The discretisation scheme of the volume-fraction equation, the equation that moves the water surface from cell to cell. '
         "'compressive' is the default and the workshop setting; HRIC stands for high-resolution interface capturing. If the Fluent"
         " release does not offer the chosen scheme, the program applies 'compressive'."),
        ('Interface type', '',
         "The interface modelling option of Fluent's VOF model: 'sharp' (the default and the workshop setting for the free surface "
         "of a ship), 'sharp/dispersed' or 'dispersed'. The program passes the choice on to Fluent as it is."),
        ('Pressure scheme', '',
         "How the pressure is interpolated to the faces of the cells. The default 'modified-body-force-weighted' is the workshop "
         "setting; 'presto!' stands for pressure staggering option. If the Fluent release does not offer the chosen scheme, the "
         'program applies the nearest one it offers and says so in the log.'),
        ('Momentum scheme', '',
         "The discretisation scheme of the momentum (velocity) equations. 'second-order-upwind' is the default and the workshop "
         "setting; 'first-order-upwind' is the lower-order choice, and bounded central differencing and QUICK are offered as well. "
         'If the Fluent release does not offer the chosen scheme, the program applies second-order upwind.'),
        ('Turbulence scheme', '',
         'The same choice for the equations of the turbulence model (k and ω for SST): second-order upwind (the default) or '
         'first-order upwind. Keep second order for a final result.'),
        ('Gradient scheme', '',
         "How the gradients (slopes) of the flow quantities in each cell are computed. 'green-gauss-node-based' is the default and "
         'the workshop setting; least-squares cell-based and Green-Gauss cell-based are the other choices.'),
        ('interfacial anti-diffusion', '',
         "Ticked (the default, as in the workshop): Fluent's interfacial anti-diffusion option of the VOF model is switched on, a "
         'correction that works against the numerical smearing of the water surface. Unticked: it is switched off.'),
        ('curvature correction', '',
         'Ticked: the curvature correction of the turbulence model is switched on. Unticked (the default, as in the workshop): it '
         'is switched off.'),
        ('production limiter', '',
         'The production limiter is an option of the turbulence model that limits its production term. Ticked (the default): the '
         'program switches it on. Unticked: the program switches it off.'),
        ('warped-face gradient correction', '',
         "Ticked (the default, as in the workshop): the program switches on Fluent's warped-face gradient correction, a correction "
         'of the gradients on cells whose faces are not flat. Unticked: it is switched off.'),
        ('Anti-diffusion factor', '',
         'The factor of the interfacial anti-diffusion; the field takes 0 to 2 and the default is 1. The program sends it to Fluent'
         ' only when the anti-diffusion is ticked and the value is not 1.'),
        ('URF pressure', 'Under-relaxation factor for pressure',
         'An under-relaxation factor is the share of each computed change that the solver applies per iteration, between 0 and 1. '
         'Lower values make a difficult case more stable and slower. This one is the explicit relaxation factor for pressure of the'
         ' pseudo-transient solver; the default is 0.7.'),
        ('URF momentum', 'Under-relaxation factor for momentum (velocity)',
         'The same factor for the velocity equations. The default is 0.3.'),
        ('URF volume fraction', 'Under-relaxation factor for the volume fraction',
         'The same factor for the equation that moves the water surface. The default is 0.5.'),
        ('VOF cutoff', 'VOF = volume of fluid',
         "The volume-fraction cutoff of Fluent's VOF model, passed on as typed (default 1e-8, the workshop value). Leave it unless "
         'a Fluent recommendation says otherwise.'),
        ('Inlet turbulence: intensity / length [× L]', '',
         'The turbulence of the water entering the domain: the intensity is the size of the velocity fluctuations as a fraction of '
         'the speed (default 0.04, that is 4 %), and the length scale is given as a fraction of the waterline length (default '
         '0.03). The same two values are used for water that flows back in at the outflow.'),
        ('RESET TO WORKSHOP DEFAULTS', '',
         'Returns every setting of this card to the values of the Ansys workshop on ship resistance that this set-up follows.'),
        ('free-surface turbulence damping', '',
         'Switches on interfacial turbulence damping at the air/water free surface in k-ω turbulence models so excessive eddy '
         'viscosity at the sharp density jump does not artificially damp the ship waves.'),
        ('Turbulence damping factor', '',
         'The interfacial turbulence damping coefficient passed to Fluent when free-surface turbulence damping is enabled (default '
         '10).'),
    ],
    'CONVERGENCE MARKS AND AUTO-STOP': [
        ('When to stop', '',
         'What ends the solve before the iteration count is used up: nothing (run all iterations), the numerical mark, the '
         "engineering mark, whichever comes first, or both together. 'Both' is a sound choice for a run left unattended."),
        ('Numerical: all residuals below', '',
         'The target for the numerical mark. A residual measures how far the current solution is from satisfying one of the flow '
         'equations; the mark is reached when every scaled residual is below this value. The usual target is 0.001.'),
        ('Engineering: quantity', '',
         'The monitored quantity that must become steady for the engineering mark. The default cd_drag is the drag coefficient; the'
         ' others are the drag force, the friction coefficient, the vertical force coefficient and the pitch moment coefficient.'),
        ('Window [iterations] / band tolerance', '',
         'The engineering mark is reached when, over the last window of iterations (default 200), the range of the quantity (its '
         'highest minus its lowest value) is no more than the band tolerance (default 0.5 % of its mean), with no drift and no '
         'steady trend. A narrower band or a longer window is stricter.'),
        ('Not before iteration', '',
         'Neither mark counts before this iteration (default 200), because the first iterations can look steady by accident.'),
    ],
    'SIMULATION PROGRESS': [
        ('Progress bar', '',
         'The share of the whole run that is done: the finished stages plus the fraction of the current one, with a short summary.'),
        ('numerical', 'Numerical convergence mark',
         'Green with a tick once every scaled residual is below the target, with the iteration at which that happened; until then '
         'it shows the largest residual against the target.'),
        ('engineering', 'Engineering convergence mark',
         'Green with a tick once the monitored quantity (the drag coefficient unless you chose another) has been steady within the '
         'band over the window; until then it names the criterion that fails (band, drift or trend) with its value and limit.'),
        ('WHAT THE CHECKS SAY', '',
         'A plain-language statement of the two convergence checks, renewed with every progress report: which holds and since when,'
         ' which does not and why, and what the stop policy will do.'),
        ('Stage', '',
         'The stage of the run that is in progress (hydro, check, geometry, mesh, solve, post, report; sweep or refine for a study;'
         ' continue for more iterations on a saved solve) and its number among the stages of this run.'),
        ('Task', '', 'What the current stage is doing at the moment.'),
        ('Point', '', 'In a speed sweep or a refinement study: which speed or mesh level is being solved, out of how many.'),
        ('Iteration', '', 'The current solver iteration out of the maximum, with the percentage.'),
        ('Elapsed (run / stage)', '', 'The time since the run started and since the current stage started, as hours:minutes:seconds.'),
        ('Seconds per iteration', '', 'The measured time one solver iteration takes.'),
        ('Estimated time to go', '',
         'The remaining iterations times the measured seconds per iteration. The run may end sooner if the stop policy is met.'),
        ("Fluent's remaining-time estimate (this block)", '',
         "Fluent's own estimate for the block of iterations it is working on, which is shorter than the whole solve."),
        ('Cells created', '',
         'During meshing: the number of cells of the volume mesh, shown as soon as Fluent Meshing has reported it.'),
        ('Residuals (max)', '',
         'The largest scaled residual at this iteration and the equation it belongs to. It should fall by two to three orders of '
         'magnitude and then level off.'),
        ('Continuity residual', '',
         'The residual of the mass-conservation equation. With a free surface it often stalls just above the target while the '
         'forces are already steady.'),
        ('C_d (drag coefficient)', 'Drag coefficient',
         "Fluent's running value of the total resistance coefficient, R / (½ρV²S). In a half domain both the force and the "
         'reference area are those of half the ship, so the value is that of the whole ship. It should approach a steady value '
         'within a few hundred iterations and then oscillate gently.'),
        ('C_f (friction coefficient)', 'Frictional resistance coefficient',
         'The running value of the part of the resistance that comes from friction on the hull. It settles sooner than C_d.'),
        ('Drag force [N]', '',
         "The running drag force in newtons from Fluent's monitor, on the hull surface that is in the mesh. In a half domain that "
         'is half the ship: the full-ship resistance R_T on the Results page is twice this value. In a full domain it is the whole '
         'ship.'),
        ('Hull y+ (average)', 'y+ = dimensionless distance of the first cell from the wall',
         'The running average of y+ over the hull. It should be near the target of the prism-layer calculator.'),
        ('Numerical mark', '',
         'Whether the numerical convergence mark is reached, and since which iteration; otherwise the largest residual against the '
         'target.'),
        ('Engineering mark', '',
         'Whether the engineering convergence mark is reached, and since which iteration; otherwise which criterion fails.'),
        ('Steady-drag criteria', '',
         'The three measured values of the engineering check against their limits: the band (the spread of the drag over the '
         'window), the drift between the means of the two halves of the window (at most half the band tolerance) and the fitted '
         'trend (at most a quarter of it).'),
        ('Iterative uncertainty (± half the range)', '',
         'Half the range of the drag over the checking window, in per cent: how far the value could move if the run were stopped '
         'now. 0.2 % is very good, 1 % acceptable for comparing designs.'),
        ('Drag oscillation period', '',
         'The number of iterations of one swing of the drag about its mean, when it oscillates. When two periods are longer than '
         'the window, the check lengthens its window to two periods so that it does not pass and fail in turn.'),
        ('Stop policy', '', "What will end the solve, as chosen under 'When to stop' on the card 'Convergence marks and auto-stop'."),
        ('Failed', '', 'Shown only when a stage failed, with the reason. The log under the 3-D view has the details.'),
        ('Scaled residuals (from the Fluent transcript)', '',
         'A chart of the residual of each equation against the iteration, on a logarithmic scale: continuity (mass), the three '
         'velocity components, k and omega (turbulence) and vf-water (the water fraction). Falling curves that level off show a '
         'converging run.'),
    ],
    'MONITORS (REPORT FILE, REFRESHED WHILE RUNNING)': [
        ('Drag / friction coefficient', '',
         'A chart of the coefficients Fluent writes to its report file while it runs, against the iteration: the drag coefficient '
         '(cd_drag), the friction coefficient (cf_friction) and, on the same axis, the vertical-force and pitch-moment coefficients'
         ' (cz_vertical, cm_pitch). A curve that has flattened is the direct evidence of convergence.'),
        ('Force reports', '',
         'A chart of the force Fluent records every iteration, in newtons: the drag force on the hull surface that is in the mesh '
         '(rt_drag_force). In a half domain it is the force on half the ship.'),
        ('Wall y+ on the hull', 'y+ = dimensionless distance of the first cell from the wall',
         'A chart of the area average, the highest and the lowest y+ on the hull against the iteration.'),
        ('EXPORT MONITORS (CSV)', 'CSV = comma-separated values',
         'Saves every recorded quantity against the iteration as a CSV file, a plain table that a spreadsheet opens.'),
        ('EXPORT MONITORS (JSON)', 'JSON = JavaScript object notation',
         'Saves the same data as a JSON file, a structured text format that programs and scripts read easily.'),
    ],
}
