"""Help topics: getting started and the set-up pages (Geometry, Waterline, Domain & BOI, Boundaries)."""


def T(id, group, title, keys, what, why, read, where="", related=()):
    return {"id": id, "group": group, "title": title, "keys": list(keys), "what": what, "why": why, "read": read, "where": where,
            "related": list(related)}


GS, GEO, WL, DOM, BND = "Getting started", "Geometry", "Waterline", "Domain & BOI", "Boundaries"

TOPICS = [
    # ================================================================== Getting started
    T("gs_page", GS, "What this program does", ["overview", "introduction", "start"],
      "It computes how much force it takes to move a ship hull through calm water at a given speed, by simulating the flow of water "
      "and air around the hull with Ansys Fluent. You give it a hull file, where the water sits and the speed; it builds the flow "
      "domain, meshes it, solves the flow, and reports the resistance with the wave pattern, the friction on the hull and the wake "
      "at the propeller.",
      "The resistance decides the power, the fuel use and the speed of a ship. Computing it before building a model or a ship lets "
      "you compare hull forms cheaply.",
      "Work through the pages on the left from top to bottom. Each page prepares one part of the run; the Results page shows what "
      "came out. Everything that depends on the size and shape of the hull (mesh sizes, domain, propeller plane, refinement boxes, "
      "views) is derived from the hull you load, so a different hull needs no re-tuning.",
      related=["gs_walkthrough", "gs_help", "gl_still_water", "gl_ct"]),
    T("gs_walkthrough", GS, "One complete run, step by step", ["workflow", "steps", "how to", "tutorial"],
      "A run has seven stages that always happen in the same order: hydro (hydrostatics and sizing), check (set-up checks), geometry "
      "(the flow domain around the hull), mesh, solve, post (extracting results) and report.",
      "Knowing the order tells you what to redo after a change: a new speed needs a new solve but not always a new mesh; a new "
      "draught needs everything.",
      "- Geometry: open the hull file and confirm which way the bow points.\n"
      "- Waterline: set the draught or displacement and the speed.\n"
      "- Domain & BOI: usually nothing to change; look at the domain box in the 3-D view.\n"
      "- Boundaries: usually nothing to change.\n"
      "- Mesh: check the effective sizes and the estimated cell count.\n"
      "- Checks: run the set-up checks; fix anything marked FAIL.\n"
      "- Run all (action bar). Watch the Solve page; read 'What the checks say'.\n"
      "- Results: read the bottom line, then build the reports.",
      related=["gs_action_bar", "solve_checks_say", "res_bottom_line"]),
    T("gs_action_bar", GS, "The action bar", ["run all", "hydro only", "dry run", "buttons", "toolbar"],
      "The row of buttons above the 3-D view. PROJECT opens the project menu (new, open, save, output folder). Open hull loads a "
      "hull file. Run all runs every stage. Hydro only runs the hydrostatics and the set-up checks, which takes seconds and needs no "
      "Ansys licence. Dry run, when ticked, makes any run print its plan without starting Ansys.",
      "It is where a run starts and stops.",
      "Stop… ends a run in an orderly way and asks what to keep. Terminate… kills Fluent at once. Iso, Top, Side, Front, Fit and Fit "
      "hull move the camera. Show domain toggles the domain box. Screenshot saves the 3-D view. The ? button at the right end opens "
      "this help.",
      related=["solve_stop", "solve_terminate", "gs_help"]),
    T("gs_help", GS, "This help sidebar", ["help", "?", "F1", "search"],
      "The panel you are reading. It opens and closes with the ? button at the right end of the action bar or with F1.",
      "Every page, input, table row, chart and coefficient has an entry that says what it is, why it matters and how to read its "
      "value.",
      "With 'follow the page' ticked it shows the topics of the page you are on. Type in the search box to find a term on any page "
      "(try 'y+', 'GM' or 'wake'). The Glossary group at the end explains the terms of ship resistance and CFD. Links under "
      "'Related' jump to other topics.",
      related=["gs_page", "gs_resize"]),
    T("gs_resize", GS, "Resizing the panels", ["splitter", "layout", "window", "narrow", "resize"],
      "The window has three columns: the 3-D view with the log under it, the page column, and this help. The grey bars between "
      "them, and between the 3-D view and the log, are handles.",
      "On a small screen you can give the space to the part you are working with.",
      "Drag a handle to resize; it turns amber under the mouse. The buttons of the action bar wrap onto a second row when the "
      "column is narrow; in a very narrow column the view buttons fold into one 'VIEW' menu so that the 3-D view keeps its room. "
      "On a narrow page the input fields move below their labels.",
      related=["gs_help", "gs_tables", "gs_wheel"]),
    T("gs_card_help", GS, "The '?' on every card", ["question mark", "card", "section", "what does this mean", "abbreviation"],
      "Every card (the boxes with a dark title bar) has a round '?' at the right of its title. It opens this help beside the page "
      "on that card.",
      "The card is explained where you are working, without searching the library.",
      "The text starts with 'Every item on the card': each label, table row, tick box and button of that card with the full name "
      "behind its abbreviation (KM_T = height of the transverse metacentre above the keel) and what it means. Below it follow "
      "what the card is for, why it matters and how to read it.",
      related=["gs_help"]),
    T("gs_tables", GS, "Tables", ["table", "column", "width", "drag", "left", "align"],
      "Every table shows its values at the left edge of the column, next to the name they belong to. The columns take the width "
      "of their contents and follow the width of the page.",
      "A value at the far right of a wide column is hard to match to its row.",
      "Drag the line between two column titles to change a width; a column you have set keeps its width. Double-click the line to "
      "fit the contents again. A long text wraps inside its cell and the row grows.",
      related=["gs_resize"]),
    T("gs_wheel", GS, "The mouse wheel", ["wheel", "scroll", "zoom", "graph", "selected"],
      "The wheel scrolls the page. It zooms a graph, or changes a number, a choice or a slider, only after you have clicked that "
      "graph or field. Click anywhere else and the wheel scrolls the page again.",
      "Scrolling down a page must not zoom every graph and alter every number the pointer passes over.",
      "A graph that is selected has a dark frame. In the 3-D view the wheel always zooms.",
      related=["gs_resize", "gs_viewport"]),
    T("gs_viewport", GS, "The 3-D view", ["viewport", "3D", "camera", "rotate"],
      "The picture of the hull, the water plane, the domain box, the refinement boxes and the propeller disk. After a run it also "
      "shows results painted on the hull and the computed free surface.",
      "It shows at a glance whether the hull points the right way, floats at the right depth and sits inside the domain.",
      "Drag with the left button to rotate, with the middle button to pan, and scroll to zoom. The amber plane is the still "
      "waterline: drag it to change the draught. The hull below water is drawn darker.",
      related=["wl_drag_plane", "dom_boi"]),
    T("gs_status", GS, "Status bar and log", ["console", "log", "status", "progress bar"],
      "The dark bar at the bottom shows the state of the hull and of the run, the two convergence marks (NUM and ENG) and a progress "
      "bar while a run is going. The text area under the 3-D view is the log.",
      "The log records everything the program and Fluent say, including warnings; it is the first place to look when something "
      "fails.",
      "During the solve the log gets a line starting with [checks] at every tenth of the iterations and whenever a convergence "
      "check is reached or lost.",
      related=["solve_checks_say", "solve_marks"]),
    T("gs_project", GS, "Projects and run folders", ["project", "save", "work folder", "output folder", "config"],
      "A project is one YAML file holding every setting. A run writes its files into the output (work) folder: hydro, checks, "
      "geometry, mesh, solver, post and report subfolders.",
      "Keeping settings and results together makes a run reproducible: the folder holds the configuration that produced it.",
      "Save the project before a long run. Choose the output folder from the PROJECT menu; keep it on a local disk, not in a "
      "synchronised cloud folder. Each finished run is also listed on the Runs page.",
      related=["runs_page"]),
    # ================================================================== Geometry
    T("geo_page", GEO, "The Geometry page", ["hull", "load", "import", "geometry"],
      "Where the hull is loaded and its orientation and units are confirmed.",
      "Everything else is derived from the hull: if it points the wrong way or is in the wrong units, every later number is wrong.",
      "Open a file, check the dimensions in the table against what you expect, check the bow points towards the inflow in the 3-D "
      "view, and read the card 'What the program found on this hull'.",
      related=["geo_file", "geo_orientation", "geo_found"]),
    T("geo_file", GEO, "Hull file", ["STEP", "STL", "CAD", "open hull", "half hull"],
      "The hull as a STEP solid (preferred: its faces can be picked and named) or as a closed STL surface. It may be the whole "
      "hull or one half cut on the centre plane.",
      "The solver needs a closed, watertight body: a hull with gaps or an open deck cannot be subtracted from the water.",
      "The 'Input' row says whether a half or a full hull was recognised. 'Watertight' must read True. If it does not, close the "
      "surface in the CAD system (cap the deck) and export again.",
      "hull.file, hull.mesh_file",
      related=["geo_dims", "gl_half_domain"]),
    T("geo_orientation", GEO, "Length axis, up axis and 'Turn hull around'", ["axis", "bow", "direction", "flip", "orientation"],
      "The axis of the file that points from the stern to the bow, and the axis that points up. The program turns the hull so that "
      "the bow faces the inflow.",
      "Hull files come in every orientation. A hull run stern-first gives a wrong resistance without any error message.",
      "Look at the 3-D view: the fine end should face the inflow face of the domain. If not, press 'Turn hull around'. The program "
      "warns when it finds a flat end face at the bow and none at the stern.",
      "hull.length_axis, hull.up_axis",
      related=["gl_cfd_frame", "geo_found"]),
    T("geo_units", GEO, "Units scale", ["millimetres", "units", "scale", "mm"],
      "The factor that converts the file's length unit to metres: 1 for a file in metres, 0.001 for millimetres. STEP files carry "
      "their unit and have a separate CAD units factor.",
      "A hull read 1000 times too large or too small gives a Reynolds number, and so a friction, that is far off.",
      "Check 'Length overall' in the dimensions table. The set-up checks warn when the waterline length is outside 0.3 to 500 m.",
      "hull.units_scale, hull.cad_units_scale",
      related=["geo_dims"]),
    T("geo_dims", GEO, "Dimensions (as loaded)", ["length overall", "beam", "height", "triangles"],
      "The size of the box around the hull after orientation and scaling: length overall, beam, height from keel to deck, and the "
      "number of triangles of the surface.",
      "It is the quick check that the right file was read in the right units.",
      "Compare with the drawing. For a half hull the beam shown is that of the mirrored, complete hull.",
      related=["geo_units", "geo_file"]),
    T("geo_found", GEO, "What the program found on this hull", ["features", "transom", "bulb", "flat bottom", "detected", "automatic"],
      "A summary of the shape measured at the current waterline: the stern type (pointed or transom), the transom's immersion and "
      "breadth, a bulbous bow, the share of flat bottom, a parallel middle body, the scale (model or full) and where the propeller "
      "disk was placed.",
      "These findings drive the automatic set-up. A transom gets a refinement box behind it and its own force in the results; a "
      "full-scale hull gets wall-function layers; the propeller disk is placed under the run of a transom stern instead of in the "
      "transom plane.",
      "Read it after loading a hull and after changing the draught. If it says 'transom stern' for a hull with a pointed stern, or "
      "the reverse, the hull probably points the wrong way. The transom Froude number tells whether the transom will run wet or dry.",
      related=["gl_transom", "gl_bulbous_bow", "dom_propeller", "mesh_effective"]),
    # ================================================================== Waterline
    T("wl_page", WL, "The Waterline page (water baseline)", ["waterline", "draught", "draft", "speed", "hydrostatics"],
      "Where you say how deep the hull floats and how fast it moves. The page then shows the hydrostatics: the properties of the "
      "underwater hull.",
      "The underwater shape and the speed define the problem. The domain, the mesh and the frame of reference are all built from "
      "this waterline.",
      "Set the draught or the displacement, an optional trim, then the speed. Check the hydrostatics table against known values of "
      "the ship (displacement, wetted surface, block coefficient).",
      related=["wl_draft", "wl_speed", "wl_hydro_table", "wl_cg"]),
    T("wl_draft", WL, "Draught, displacement and waterline height", ["draft", "T", "displacement", "tonnes", "loading condition"],
      "Three ways to fix the same thing. The draught is the depth of the lowest point of the hull below the water. The displacement "
      "is the mass of the ship in tonnes; the program finds the draught at which the hull displaces that mass.",
      "A ship is defined by its loading condition, which is a displacement. A draught is easier to read off a drawing.",
      "Type one and the others follow. After loading a different hull the waterline starts at a share of that hull's depth, not at "
      "the previous hull's draught: set the real condition.",
      "waterline.draft, waterline.displacement_t",
      related=["gl_displacement", "wl_trim", "wl_drag_plane"]),
    T("wl_drag_plane", WL, "Dragging the water plane", ["drag", "slider", "plane"],
      "The amber plane in the 3-D view is the still water surface. It can be dragged up and down with the mouse; the slider on the "
      "page does the same.",
      "It is the fastest way to explore how the hydrostatics change with draught.",
      "The table updates when you release the mouse.",
      related=["wl_draft", "gs_viewport"]),
    T("wl_trim", WL, "Trim", ["trim", "bow down", "pitch", "attitude"],
      "A fixed rotation of the hull about the transverse axis, in degrees, positive bow down. The hull is then held at this "
      "attitude during the run.",
      "A ship rarely floats exactly level, and a trim of a degree changes the resistance by several per cent.",
      "When you change the trim the program keeps the displacement and re-floats the hull, as a real ship would. Leave it at zero "
      "unless you know the floating trim. The stability card tells you the trim the hull would take for a given centre of gravity.",
      "waterline.trim_deg",
      related=["wl_cg", "gl_sinkage_trim"]),
    T("wl_speed", WL, "Speed: m/s, knots or Froude number", ["speed", "velocity", "knots", "Fn", "sizing speed"],
      "The speed of the ship through the water, entered in metres per second, in knots, or as a Froude number.",
      "It sets the wave pattern and the friction. Entering the Froude number makes a set-up carry over to a hull of another size.",
      "One knot is 0.5144 m/s. The Reynolds number shown tells whether this is a model-scale or a full-scale run. After loading a "
      "hull of a different length the program keeps the Froude number and rescales the speed. With a speed sweep, the mesh is "
      "sized for the highest speed.",
      "speed.speed_ms, speed.speed_knots, speed.froude",
      related=["gl_fn", "gl_re", "solve_sweep"]),
    T("wl_hydro_table", WL, "Hydrostatics at this waterline", ["hydrostatics", "LWL", "BWL", "WSA", "table", "coefficients"],
      "The properties of the underwater hull at rest: waterline length L_WL and beam B_WL, draught T, displaced volume and mass, "
      "wetted surface, waterplane and midship areas, the form coefficients C_B, C_P, C_M, C_WP, the centres LCB and LCF, and the "
      "stability heights KB, BM and KM.",
      "They are the reference values of the whole calculation (L for the Froude and Reynolds numbers, the wetted surface for the "
      "coefficients) and the check that the hull was read correctly.",
      "Compare displacement and wetted surface with the ship's documents: they should agree within a per cent. LCB and LCF are in "
      "metres from midship, positive forward. Each quantity has its own entry in the Glossary.",
      related=["gl_cb", "gl_wetted_surface", "gl_lcb", "gl_bm", "gl_displacement"]),
    T("wl_cg", WL, "Centre of gravity and stability", ["CG", "LCG", "KG", "TCG", "GM", "stability", "tow height"],
      "The position of the ship's centre of gravity: LCG along the length (metres from midship, positive forward), KG above the "
      "keel, TCG off the centreline. With it the card shows the metacentric heights GM_T and GM_L, the trim and heel the ship takes "
      "at rest, and warnings.",
      "The resistance run itself does not need it. It is needed for stability, for the moments about the centre of gravity, and "
      "for the trim estimate of the free hull.",
      "Leave 'at the LCB' ticked if you do not know LCG: the hull then floats level. Tick 'KG not known' if you do not know KG: "
      "GM is then not shown. A warning that the hull 'trims a further x degrees' means the given LCG does not match the modelled "
      "trim; it tells you the trim and displacement to set. The tow height is where the towing force acts; it defaults to the "
      "height of the centre of gravity.",
      "stability.lcg, stability.kg, stability.tcg, stability.tow_height",
      related=["gl_gm", "gl_gz", "gl_kn", "gl_mct", "res_moments"]),
    # ================================================================== Domain & BOI
    T("dom_page", DOM, "The Domain & BOI page", ["domain", "BOI", "box", "extents"],
      "Where the block of water and air around the hull is defined, with the regions of finer mesh and the propeller plane.",
      "The domain must be large enough that its outer faces do not disturb the flow at the hull, and the fine mesh must be where "
      "the waves are.",
      "The defaults suit most hulls and are widened automatically when the waves are long or the deck is high. Look at the box in "
      "the 3-D view: the hull should sit well inside it.",
      related=["dom_symmetry", "dom_extents", "dom_boi", "dom_propeller"]),
    T("dom_symmetry", DOM, "Symmetry: half or full hull body", ["half", "full", "symmetry", "heel", "drift"],
      "Half: only the starboard side is computed, with a symmetry plane on the centreline. Full: both sides are computed.",
      "The half domain needs half the cells and half the time, and is exact for a ship going straight and upright.",
      "Choose full only for a heel angle, a drift angle or an asymmetric hull; those inputs appear when full is selected. A half or "
      "a full hull file works with either choice.",
      "domain.symmetry, hull.heel_deg, hull.drift_deg",
      related=["gl_half_domain"]),
    T("dom_extents", DOM, "Domain extents", ["upstream", "downstream", "depth", "air height", "width", "size"],
      "The distances from the hull to the outer faces, as multiples of the ship length L and the draught T: 0.5 L ahead, 1 L "
      "behind, 1.5 L to the side, 5 T below and 1 T above the water by default.",
      "Faces too close reflect waves back onto the hull and change the resistance. A bottom too shallow slows the waves "
      "(shallow-water effect).",
      "The program enlarges these where needed: at least 1.5 wavelengths behind the hull and half a wavelength of depth at the "
      "highest speed, a top above 1.5 times the dynamic head V²/2g and clear of the deck. The reason for each extent is written in "
      "hydro/hydrostatics.md.",
      "domain.upstream_L, downstream_L, half_width_L, depth_T, air_height_T",
      related=["gl_wavelength", "chk_page"]),
    T("dom_boi", DOM, "Bodies of influence", ["BOI", "refinement", "wake box", "wedge", "cylinder"],
      "Regions inside which the mesh is finer. The default is a box around the hull and its near wake at the level of the free "
      "surface. For a transom stern the program adds a box behind the transom and one around the propeller disk.",
      "The waves and the wake need small cells; the far field does not.",
      "Boxes derived by the program follow the hull, the waterline and the speed until you edit them; an edited box is kept as you "
      "made it. Add a box, a Kelvin wedge or a cylinder with the buttons; move and resize the selected one in the card 'Selected "
      "BOI' or with the handles in the 3-D view. The cell size inside each is in metres.",
      "domain.bois",
      related=["gl_boi", "gl_kelvin_wedge", "mesh_effective"]),
    T("dom_propeller", DOM, "Propeller plane (nominal wake)", ["propeller", "disk", "diameter", "hub", "wake plane"],
      "A disk at the position of the propeller, defined by its centre, diameter and hub diameter. No propeller is modelled: the "
      "disk is where the inflow to the propeller is measured after the run.",
      "The nominal wake on this disk is what a propeller designer needs from a resistance calculation.",
      "With placement 'auto' the program places it for any stern: the largest disk that keeps the class clearances to the hull "
      "(the tip 0.25 D), at the most forward station where it does (behind a pointed stern, ahead of a transom under the "
      "hull), checked to lie in the water. Type a position or diameter to place "
      "it yourself. The results say what share of the disk lies inside the hull or in air. With twin screws (propeller.arrangement "
      "twin) there are two disks, mirrored about the centre plane: the starboard shaft's distance out is searched between the tips "
      "a quarter of a diameter apart and the tips within the waterline beam (both project choices: no class rule gives them), or "
      "set as y/B; the port disk is drawn as its mirror image.",
      "propeller.arrangement, propeller.placement, propeller.y_over_B, propeller.x, z, diameter, hub_ratio",
      related=["gl_nominal_wake", "gl_wake_fraction", "res_wake"]),
    # ================================================================== Boundaries
    T("bnd_page", BND, "The Boundaries page", ["boundary conditions", "faces", "types", "inlet", "outlet"],
      "The list of the faces of the domain and of the hull, with the Fluent boundary type of each.",
      "Boundary conditions tell the solver what happens at the edges: where water enters, where it leaves, what is a solid wall.",
      "The defaults are right for a towing condition in open water and seldom need changing: inflow pressure-inlet, outflow "
      "pressure-outlet, hull wall, side, top, bottom and centre plane symmetry.",
      related=["bnd_types", "bnd_groups"]),
    T("bnd_types", BND, "Boundary types", ["pressure-inlet", "pressure-outlet", "symmetry", "wall", "open channel"],
      "Inflow: an open-channel pressure inlet that sets the speed of the water and the level of the free surface. Outflow: a "
      "pressure outlet with the same water level. Wall: a solid no-slip surface (the hull). Symmetry: a frictionless plane with no "
      "flow through it.",
      "A wrong type changes the physics: a no-slip tank wall would grow its own boundary layer; a symmetry top lets nothing in or "
      "out.",
      "Keep the hull a wall. Use symmetry on the side, top and bottom for open water. Change a face only for a specific reason, "
      "such as modelling a tank bottom.",
      "boundaries.types",
      related=["bnd_page"]),
    T("bnd_groups", BND, "Hull face groups (assigned automatically)", ["groups", "named selection", "pick", "transom face", "deck", "auto", "assign"],
      "Named sets of hull faces. When you load a hull from a STEP file, whose faces are separate, the program assigns them by "
      "itself from where each face lies and which way it looks: a flat face looking aft at the stern end is the transom, a face "
      "looking up at the top of the hull is the deck, the closing face of a half hull is the centre plane, and everything else is "
      "the hull surface ('ship').",
      "A group becomes its own wall zone in Fluent, so the transom and the deck can be looked at and reported apart from the "
      "shell. The centre-plane face of a half hull lies in the symmetry plane and is not a wall.",
      "Check the result: the column 'Found from the shape' in the list says what was found for every face, and each group has its "
      "own colour in the 3-D view. To change a face, click it, type or choose its group and press Apply. 'Auto-assign hull faces' "
      "does the assignment again; 'Clear hull groups' puts every face back into 'ship' and stops the automatic assignment for "
      "this project. A bent face is never taken for a transom or a deck (nine tenths of its area must look the same way). A mesh "
      "file (STL) is one surface with nothing to assign; its transom force is still reported.",
      "boundaries.hull_face_groups, boundaries.auto_groups",
      related=["bnd_page", "gl_transom"]),
]


# ====================================================================== Tow tank
TT = "Tow tank"
TOPICS += [
    T("tt_page", TT, "The Tow tank page", ["tow tank", "towing tank", "first run", "simple", "steps", "guide", "template"],
      "One page for a whole towing-tank run in four steps: open the hull and check it; give its conditions (scale, model, "
      "water, floating position, speed, propeller plane); run; read the results. It is the first entry of the list on the "
      "left, marked with a star. A template can decide which inputs it shows.",
      "The other pages hold several hundred settings. Almost all of them follow from the hull and the speed, so a run does "
      "not need them; they are the expert properties, there to see what was chosen and to change it when you have a reason.",
      "Work from top to bottom. The panel 'What the inputs give' shows at once what each input means for the hull: its size "
      "at this scale, the water's density and viscosity, the draught, the speed and the Froude number (in red above 0.4). "
      "'Ready?' on step 3 says what is still missing. Every input below links to its field on the page.",
      related=["tt_hull", "tt_conditions", "tt_values", "tt_run", "tt_results", "gs_walkthrough"]),
    T("tt_hull", TT, "1 · Hull", ["hull", "file", "STEP", "STL", "open", "check", "closed", "watertight", "non-manifold"],
      "The hull file to compute, and a check that it can be computed: a closed surface, every edge shared by exactly two "
      "faces, normals pointing out, and dimensions that look like metres.",
      "Everything else is derived from this shape: the domain, the cell sizes, the refinement boxes and the propeller plane. A "
      "hull with a hole or a pierced face meshes badly or not at all, and a hull the wrong way round gives a wrong resistance "
      "without a warning.",
      "After loading, read the length, beam and depth: they are in metres at the scale of the run. 'Check the hull' lists what "
      "is wrong and where (the faces are shown in the 3-D view); a surface mesh (STL) can be repaired and saved as a new file. "
      "The axes line says which way the file points; turn it on the Geometry page if the bow is at the wrong end.",
      related=["geo_file", "geo_orientation"]),
    T("tt_conditions", TT, "2 · Conditions", ["inputs", "scale", "water", "temperature", "draught", "trim", "AP", "FP",
                                              "speed", "knots", "Froude", "curve", "propeller"],
      "The few inputs of the run, as a tree: the scale between the ship and the model, half or full model, the water, the "
      "floating position, the speed (one speed or a resistance curve) and the propeller plane. Only the inputs that apply are "
      "shown.",
      "These are the inputs a towing tank asks for. Everything else of the set-up is derived from them and the hull.",
      "Change a value and the panel 'What the inputs give' follows at once, as does the water plane in the 3-D view. The "
      "inputs are explained one by one below; each link brings you to its field.",
      related=["tt_values", "wl_draft", "wl_speed", "solve_sweep", "gl_fn"]),
    T("tt_values", TT, "What the inputs give", ["values", "dimensions", "density", "viscosity", "Froude", "Reynolds", "domain"],
      "What the inputs mean for this hull: the scale used, the length, beam and depth, the waterline length, draught, trim "
      "and displacement, the water's density and viscosity, the speed of the model (and of the ship), the Froude and "
      "Reynolds numbers, and the domain (half or full) with the reason.",
      "It is the check before a run: a dimension a thousand times too large, a draught at the deck or a Froude number beyond "
      "the displacement-speed range shows here first.",
      "Values in brackets are the ship's when the scale ratio is above 1. The Froude number turns red above 0.4: the set-up "
      "is for displacement speeds, where the hull's sinkage and trim stay small.",
      related=["tt_conditions", "gl_fn"]),
    T("tt_run", TT, "3 · Run", ["run", "start", "mesh", "coarse", "medium", "fine", "cores", "iterations", "queue", "sequence",
                                "sinkage", "trim", "free model"],
      "How fine the mesh is, the number of processor cores and of iterations, the mesh sequence (several meshes from coarse to "
      "fine, each started from the one before, the hull moved to its sinkage and trim between them), and the buttons that start "
      "the run or line it up in the queue.",
      "Finer cells give a more accurate result and a longer run: fine has about three times the cells of medium, coarse about "
      "a third. Cores and iterations decide how long the run takes; too few iterations give a resistance that has not settled.",
      "'Ready?' must say yes. While the run goes the Solve page shows the progress and the two convergence checks, and the "
      "inputs are locked. When it ends you are told, and step 4 shows the main numbers.",
      related=["mesh_quality", "solve_page", "solve_continue", "solve_queue", "solve_alert"]),
    T("tt_results", TT, "4 · Results", ["results", "resistance", "power", "sinkage", "trim", "heave", "pitch", "verdict", "report"],
      "The main numbers of the last run of this project: total resistance and its coefficient, friction and pressure parts, "
      "effective power, the difference from Holtrop-Mennen, the sinkage and trim the forces give, the ship's resistance and "
      "power (ITTC-78) when the run was at a scale, the mean wall y+, the fastest flow in the domain, and the verdict of the "
      "sanity limits.",
      "It answers the run's question at a glance; the Results page and the report hold everything else.",
      "Read the verdict first: 'plausible, with values to check' lists why (for example a drag that has not settled). "
      "'Results page' opens every result; 'Open the report' the PDF; 'Open the PowerPoint' the deck.",
      related=["res_page", "res_bottom_line", "rep_page"]),
]
from .tank_inputs import guide_rows as _guide_rows  # noqa: E402  (plain data: the input rows and their guide text)

for _t in TOPICS:
    if _t["id"] in ("tt_page", "tt_conditions"):
        _t["inputs"] = _guide_rows()
