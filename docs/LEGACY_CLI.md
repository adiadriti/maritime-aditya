# hullres — hull still-water resistance with PyAnsys Geometry + PyFluent

A scripted, parametric version of the Ansys workshop *Free Surface Flow Around a
Wigley Hull* (Fluent 2023 R2), built as the first module of the WDB
(Warship Design Bureau) propulsion-design demo: **upload a hull, get the
resistance curve, the wall y+, the nominal wake and the wave pattern back** —
with the hydrostatics, domain, mesh, solver settings and post-processing all
derived from the hull geometry and the speeds, and an Adriti-style PDF report plus
an interactive HTML report (the CFD solution in 3-D, hover graphs, CSV/JSON export)
at the end — with live progress, two convergence marks and a stop / terminate
that keeps or discards the current state.

```
hull CAD (STEP/IGES/x_t/scdocx)  or  STL
        │
        ▼
 ┌──────────────┐  trimesh/scipy        hull_params.json: LWL, BWL, T, ∇, WSA, LCB, KB, CB/CP/CM/CWP, Fn, Re,
 │ 1  hydro     │  ───────────────────▶ ITTC-57 Cf, Holtrop-Mennen, half/full domain box, mesh sizes, the
 └──────────────┘                       hull prism layers from the y+ calculator (sized at the top sweep speed),
        │                               propeller disk, baseline-adjustment transform
        ▼
 ┌──────────────┐  hullres.checks       geometry, domain, BOIs, sizing / y+, cell budget, solver, propeller,
 │ 2  check     │  ───────────────────▶ sweep consistency -> ok / warn / fail with a fix each
 └──────────────┘
        ▼
 ┌──────────────┐  PyAnsys Geometry     hull re-oriented and translated (WL → z=0, midship → x=0), trim /
 │ 3  geometry  │  ───────────────────▶ heel / drift, half hull (or mirrored full hull), water+air blocks,
 └──────────────┘                       hull subtracted, BOI bodies, midplane_finer imprint, named selections
        ▼
 ┌──────────────┐  PyFluent meshing     Watertight workflow: face sizing, BOIs, surface mesh, boundaries,
 │ 4  mesh      │  ───────────────────▶ uniform prisms on the free surface, y+-sized prisms on the hull,
 └──────────────┘                       poly-hexcore → .msh.h5
        ▼
 ┌──────────────┐  PyFluent solver      VOF implicit/sharp, open-channel inlet/outlet, SST (advanced block for
 │ 5  solve     │  ───────────────────▶ other models / schemes), coupled pseudo-transient, optional steady
 └──────────────┘                       interface adaption, y+ monitors → .cas.h5/.dat.h5
        ▼
 ┌──────────────┐  field data/reduction C_T C_F C_P C_R C_W, R_T, P_E, vertical force & pitch moment, y+ report
 │ 6  post      │  ───────────────────▶ and hull_yplus.vtp, nominal wake on the propeller disk, free surface,
 └──────────────┘                       theory and CFD side by side, Markdown/JSON/CSV/PNG
        ▼
 ┌──────────────┐  sweep / refine       every speed on the same mesh → resistance curve;  coarse/medium/fine
 │ 7  studies   │  ───────────────────▶ meshes → observed order, Richardson extrapolation, GCI
 └──────────────┘
        ▼
 ┌──────────────┐  reportlab + plotly   Adriti-style PDF and the interactive HTML report (summary, hull, set-up,
 │ 8  report    │  ───────────────────▶ mesh pictures, results, convergence marks, 3-D CFD view, waves, y+, wake,
 └──────────────┘  + sqlite             curve, GCI, theory and CFD, checks, configuration; chart data as CSV/JSON) and the run database
```

While a stage runs, `hullres/progress.py` reports where it is (stage, meshing task,
sweep point, iteration / count, s per iteration, ETA, residuals, monitors) to
`<work_dir>/progress.json`, to the console (`[progress]` lines) and to the GUI's
progress bar; `hullres/convergence.py` evaluates the **numerical** mark (every
scaled residual below the target) and the **engineering** mark (the drag
coefficient steady within a band over a window) live and can stop the solve at
either or both (`solver.convergence.stop_on`) or let it run the full count.

Everything is driven by one project file (`config.yaml`, the defaults reproduce
the workshop case: Wigley hull, L = 3.014 m, V = 1.452 m/s, Fn = 0.267).

The same pipeline has a desktop front-end, **`hullres_gui`** (PySide6 + PyVista),
in which the hull faces are pickable, the waterline is dragged or typed,
the domain is half or full, several bodies of influence and the propeller disk
are edited in 3-D or by numbers, boundary faces get their Fluent types by
clicking, the prism-layer calculator sizes the hull y+ live, the speed sweep,
and the refinement study are one button each, and the
stages run in the background with live monitors.
`docs/gui_technology_recommendation.md` explains the choice of stack.

## Quick start (GUI)

On the Ansys workstation double-click **`launch.bat`** (Linux/macOS: `./launch.sh`).
It installs the `uv` environment manager once if it is missing, runs `uv sync`
(creates `.venv` next to the project the first time and afterwards only installs
what is missing — a few milliseconds when everything is there), and starts the
GUI.  It opens with no hull: **Open hull…** takes any STEP/IGES solid or a closed STL
(the Wigley demo is `examples/wigley/wigley_half.step`; `python -m hullres_gui --demo` opens with it loaded).  The left column is the workflow:

| Step | What you do | What it writes |
|---|---|---|
| ★ Tow tank | a towing-tank run in four steps on one page: **1 Hull** (open, **Check the hull**), **2 Conditions** (a tree of the inputs: scale ratio, half/full model, water type and temperature, floating position by draught and trim / draughts at AP and FP / displacement, speed or a resistance curve, the propeller plane), **3 Run** (mesh quality, cores, iterations; **Run tow tank** or **Add to the queue**), **4 Results** (the main numbers of the last run); beside the inputs, what they give (dimensions, water properties, speeds, Froude number in red above 0.4); the guide in the help panel links every input to its field | the same keys as the pages below |
| Geometry | open the hull, confirm which axis points to the bow / up, turn the hull around if needed | `hull.*` |
| Waterline | drag the water plane, move the slider, or type draft / displacement / trim; hydrostatics update live; set the speed | `waterline.draft`, `trim_deg`, `speed` |
| Domain & BOI | **half or full hull body** (full: heel and drift angles); domain extents as multiples of L and T; add box / cylinder / Kelvin-wedge BOIs, resize with the handles, rotate by dragging a face, move with the gizmo or type the numbers; place the **propeller disk** for the nominal wake | `domain.symmetry`, `hull.heel_deg/drift_deg`, `domain.*`, `domain.bois`, `propeller.*` |
| Boundaries | click a face (click again to cycle to the face behind); set its Fluent type, make an end face the inflow, group hull faces into named selections | `boundaries.types`, `boundaries.hull_face_groups` |
| Mesh | sizes; the **prism-layer calculator** (target y+ → first height at the highest sweep speed, y+ at every other speed); **interface adaption** on/off; the **mesh refinement study** button (coarse / medium / fine, GCI) | `mesh.*`, `mesh.hull_prisms`, `solver.interface_adaption`, `mesh.refinement` |
| Solve | iterations, processes, *show the Fluent window*; the **speed sweep** (list or range in m/s / kn / Fn, one mesh sized for the top speed); the **convergence marks and auto-stop** (residual target, monitored quantity, window, band, policy); **Stop…** / **Terminate…**; the **simulation progress** card (bar with percentage, stage, iteration, s/it, ETA, residual plot, convergence pills); the folded **advanced Fluent settings** (turbulence model, wall treatment, VOF scheme, interface type, anti-diffusion, discretisation, URFs — Fluent/workshop defaults unless opened); live monitors with CSV/JSON export | `solver.*`, `solver.convergence`, `sweep.*`, `solver.advanced` |
| Results | Holtrop-Mennen baseline and the CFD **resistance curve**, coefficients, **wall y+** (statistics, histogram, hull coloured by y+ in 3-D), the **CFD fields on the hull** (C_p, pressure, wall shear, water fraction) and the **CFD free surface** in 3-D, **nominal wake** (w_n, radial distribution, disk coloured by u/V), refinement study with GCI, theory and CFD side by side, **Build reports** (PDF + interactive HTML) | reads `runs/<project>/` |
| Studies | several designs of the project run one after the other: a range of **speeds**, a **table of conditions** (speed, draught, trim, displacement) or **hull files**; each design runs in the run queue in a folder of its own (one mesh, a mesh sequence, or for speeds all on one mesh); the design table with its state and numbers, **curves** (resistance, sinkage, trim against speed), the base design's picture **beside** the selected one's, *Load into the pages*, CSV and Excel export | `<work_dir>_studies/<study>/` |
| Runs | the run database: every finished run / sweep / study with its headline numbers; compare, open, reload a configuration, export, delete | `database.path` |
| Checks | **Check set-up** (geometry, domain, BOIs, sizing / y+, cell budget, solver, propeller, sweep — ok / warn / fail with a fix each; also run before every *Run all*) and the environment checks (packages, Ansys install, licence, GPU); **Install missing** runs `uv sync` | — |

The **Project** menu (new / open / save / save as / recent, Ctrl+N/O/S, *Output
folder…*, and the templates: *New from template…*, *Save as template…*, *Template folder…*) keeps everything in one YAML that `run_hull_resistance.py` runs
headless, so a GUI session is always reproducible on a cluster.  At start-up a
dialog asks **where the project should live** (project file, `runs/<project>`
outputs and the run database go into that folder; a recent project can be opened
instead; the question can be switched off), and before every run that launches
Ansys a **run dialog** asks for the solver and meshing cores, the precision, the
iterations, the stop-check block, the Fluent window and the output folder (also
switchable off; the answers are stored in the project).  **Stop…** asks whether
the current state is saved (case + data written, post-processed and reported),
discarded, or whether the stage should finish; **Terminate…** kills Fluent at
once and asks whether the files on disk are kept or the partial solver outputs
deleted.  The scripted smoke test `python tests/gui_driver.py` exercises every
interaction without a mouse and saves screenshots to `tests/_gui_shots/`.

The look is the Adriti Design System (navy structure, amber accent, white
pages, Cambria titles and Calibri text, hairlines and square corners) applied
through one Qt style sheet in `hullres_gui/theme.py`; the mapping from the
design-system rules to the widgets is tabulated in
`docs/gui_technology_recommendation.md`.

![full domain with heel](docs/img/gui_full_domain.png)
![bodies of influence and propeller disk](docs/img/gui_bois.png)
![mesh: prism calculator](docs/img/gui_mesh.png)
![solve: sweep and advanced settings](docs/img/gui_solve.png)
![solve: live simulation progress with the convergence marks](docs/img/gui_progress.png)
![results: hull coloured by y+](docs/img/gui_results.png)
![checks](docs/img/gui_checks.png)

## Quick start (command line)

Install the Python side with `uv sync --all-extras`
(or `pip install -r requirements.txt` into a Python 3.12/3.13 environment; the
Ansys packages only work next to a licensed Ansys 2025 R1 or newer
installation; 2026 R1 is what the API names were validated against).  Inside
the `uv` environment the commands are `uv run --no-sync hullres-run config.yaml`,
`uv run --no-sync hullres-gui` and `uv run --no-sync hullres-doctor` (`--no-sync`
keeps the extras installed; `uv run --all-extras …` is the alternative). Generate the demo
hull with `python tools/make_wigley_hull.py --out examples/wigley` — it writes
closed STL meshes and, when CadQuery is installed, STEP solids of the half and
full Wigley hull. Then run `python run_hull_resistance.py config.yaml --dry-run`
to see the whole plan without launching any Ansys product, and
`python run_hull_resistance.py config.yaml` to run hydro, check, geometry, mesh,
solve, post and report (with `sweep.enabled`: hydro, check, geometry, mesh, sweep and report; with
`sequence.enabled`: hydro, check, sequence and report). Individual stages are selected with
`--stages hydro,geometry` and so on; `--stages continue,post,report --iterations 1000`
adds 1000 iterations to the solve of the run folder; `--stages sweep,report` runs the speed sweep
on the existing mesh, `--stages refine` the coarse/medium/fine study, `--check`
only the set-up checks. Each stage writes into `runs/<project>/<stage>/` and
records its outputs in `runs/<project>/pipeline_state.json`, so a failed stage
can be re-run alone. `--setup-only` writes the Fluent case without iterating,
`--iterations 500` is handy for a first smoke run (it also applies per sweep
speed and per refinement level); `--processors 8 --mesh-processors 4` set the
cores, `--work-dir D:\runs\hullA` the output folder, `--stop-on either` lets the
solve end at the first convergence mark, and the `[progress]` lines (every 5 % of
a solve, every stage change) can be silenced with `--quiet-progress`.
`<work_dir>/progress.json` always holds the latest state for other tools.

The hydrostatics stage (`python -m hullres.hydrostatics config.yaml examples/wigley/wigley_half.stl --out runs/hydro`)
needs no Ansys licence at all and is the part a WDB engineer re-runs per loading condition.

## What the user supplies

`hull.file` is the hull as a CAD solid (STEP, IGES, Parasolid, scdocx, dsco; a
half hull or a full hull, bow pointing along `hull.length_axis`, deck up along
`hull.up_axis`, any units via `hull.units_scale`). An STL/OBJ may be given as
`hull.mesh_file` for the hydrostatics; otherwise the CAD body is tessellated
automatically. The waterline comes from one of `draft`, `displacement_t`,
`volume_m3` or `waterline_z`, optionally with a static `trim_deg`. A draft is measured from the
lowest point of the hull as trimmed, so to keep the displacement at another trim give it as
`displacement_t` as the only waterline condition (`draft`, `volume_m3` and `waterline_z` null);
the GUI keeps the displacement when the trim or heel is changed or the hull is reloaded or turned
around. The speed is
`speed_ms`, `speed_knots` or `froude`. Fluid presets are in
`hullres/naval_arch.py` (workshop fresh water, ITTC fresh/sea water).

## Any hull: what is derived by itself

Nothing in the set-up is tuned to one hull. The hydro stage measures the hull at its waterline
(`hullres/features.py`: transom, bulb, flat bottom, parallel body, scale, the wavelengths of the
speed range) and derives from it, by the rules of `hullres/autosize.py`:

| What | Rule (the length-scaled workshop value is the starting point) |
|---|---|
| Wave-zone cell size | at most the wavelength at the lowest speed / 33 |
| Hull face size | at most draught / 18 and beam / 30 |
| Smallest surface size | a few cells on an immersed transom and on a bulb |
| Free-surface first cell and band | V²/2g / 100; 0.44 V²/2g, inside the air height and the draught |
| Hull prism layers | y+ 50 up to Re 10⁷, rising to 300 at Re 10⁹; an automatic layer count when the configured one would end below 0.3 of the face size |
| Domain | the ratios of the configuration, but at least 1.5 wavelengths behind the hull, half a wavelength deep, a top above 1.5 V²/2g and clear of the deck |
| Refinement boxes | the wave zone; behind an immersed transom; around a propeller disk under the run |
| Propeller disk | any stern: the largest disk (from `diameter_over_T` × T down) that keeps the class clearances to the hull (the tip 0.25 D, at 0.7 R (0.35 − 0.02 Z) D, the tip 0.035 D above the base line, 0.2 D and half the stern wave's V²/2g under the water, a quarter of D from a transom plane), at the most forward station where it does |

`hydro/hydrostatics.md` lists what was found and the rule that set each value; the GUI shows the
same on the Geometry page (*What the program found on this hull*) and the Mesh page (*Effective
sizes for this hull*). `mesh.auto_size: false` gives the plain length-scaled values;
`propeller.placement: ratios | absolute` and an explicit list of bodies of influence override the
rest. The Wigley demo keeps its validated values under these rules. The post-processing and the
views read the same record: the wave profile and the waterline of a transom stern, the wake of a
disk under the hull, the transom's own force, units that suit a model or a ship.
`examples/transom` is a second test hull (flat bottom, immersed transom).

The boundary conditions stay yours to choose (Boundaries page, `boundaries.types`).

**The hull as understood** (0.19.0). The hydro stage draws `hydro/hull_as_understood.png`: the profile, the
waterplane and the body plan with what the tool found marked on them (the ends of the waterline, the keel and the still
waterline, the stern and the transom's immersed part, a bulb, the parallel middle body, the flat bottom, twin skegs,
the propeller disks). It is the first figure of the reports' hull section; a wrong reading shows there before any run.

## Working in the GUI: quality, help marks, lock

- **Mesh quality.** The Mesh page starts with Coarse / Medium / Fine and a Level slider; the table under it gives, for
  the loaded hull, the cell sizes, the first cell at the hull and the wall y+ at the speed the mesh is sized for.
  Medium is the mesh the rules derive (`mesh.size_factor: 1.0`); coarse is 1.41, fine 0.71, and `mesh.yplus_factor`
  moves the first cell with it inside y+ 30-300. All other mesh settings are folded under 'All mesh settings in detail'.
- **A '?' on every card.** It opens the help on that card with every item of the card explained: the full name behind
  each abbreviation and what it means.
- **Hull faces.** A STEP hull you load is assigned by itself (transom, deck, hull surface; `ship_transom`, `ship_deck`);
  check it on the Boundaries page.
- **Speed sweep.** One mesh, sized for the highest speed; the program asks whether to remesh for it or to use the mesh
  that is there (`sweep.waves_sized_for: lowest` resolves the shortest waves too).
- **Lock.** While a run is going the set-up pages cannot change.
- **Tables and wheel.** Values start at the left of their cell, columns fit and can be dragged; the wheel scrolls the
  page and acts on a graph or a field only after it was clicked.

## Continue, queue, alert, mesh picture, report cover

- **Continue the solve** (Solve page, card 'Run'): more iterations from the saved state of the last solve, in a new
  Fluent session, without setting up or initialising again. It starts from the case and data the solve ended with,
  or from the last autosave of a solve that did not finish. The monitors and both convergence checks carry on from
  the earlier history; the earlier state is kept until the new one is written. Command line:
  `python run_hull_resistance.py config.yaml --stages continue,post,report --iterations 1000`.
- **Run queue** (Solve page): each entry is a copy of the whole set-up with its own output folder
  (`<output folder>_queue/<nn>_<name>`). Add, change the draught or the speed, add again, then 'Start the queue'.
  A failed entry does not stop the queue; a stop ends the running entry and leaves the rest waiting. The list is
  kept in `~/.hullres/run_queue.json` (`HULLRES_QUEUE_FILE` overrides the place).
- **Alert**: a Windows notification and a flashing taskbar button when a run or the queue ends; a sound if ticked.
- **Look at the mesh** (Mesh page): the hull surface mesh and two cuts through the volume mesh (centre plane,
  still-water plane) in the 3-D view, read from the `.msh.h5` file without Fluent.
- **Report cover** (Results page, 'Cover details'): title, client, project number, revision, prepared / checked /
  approved by, date and a client logo; `report.project_number`, `report.revision`, `report.checked_by`,
  `report.approved_by`, `report.date`, `report.client_logo` in the project file.

## Help, run statements and resizing

The **?** button at the right of the action bar (F1) opens the help sidebar: every page, input,
table, chart and coefficient with what it is, why it matters and how to read it, for someone new
to the subject, with a glossary and a search. During the solve the Solve page states in words
which convergence check holds, which does not and why (*What the checks say*); the same statement
is logged, shown in the Stop dialog and printed in the reports, and the Results page opens with a
bottom line. The panels resize by their splitter handles.

## Half or full hull body

`domain.symmetry: half` (or `auto` on an upright symmetric hull) meshes one side with a symmetry midplane —
the standard still-water run at half the cost, including a self-propelled mirrored twin-screw pair turning opposite
ways (the starboard propeller disk is modelled and the centre plane is exact). `full` meshes both sides: a half
hull is mirrored in the geometry stage, the blocks span −y_max … y_max, there is
no midplane band, the reference area is the whole wetted surface and the forces
are not doubled. The full body is used with a single working propeller (whose swirl turns one way), with `hull.heel_deg` and
`hull.drift_deg` (static heel, starboard down positive; drift, bow to starboard
positive) or an asymmetric hull; the set-up checks refuse heel/drift or a single working disk in a half
domain.

## Speed sweep and resistance curve

`sweep.enabled: true` with a list or a range of speeds (`unit` m/s, kn or Fn)
runs every speed on **one mesh in one Fluent session**: the case is set up at
the first speed, then only the inlet velocity, the `u_ship` expression, the
reference velocity and the report file change (`solver_pyfluent.retarget_speed`),
the open-channel initialisation puts the free surface back and the next point is
iterated; with `sweep.warm_start: true` (the default since 0.12.0, not with interface adaption) the next speed
starts from the solution of the speed before instead, and each point records which start it had. Each speed has its own folder with the full post output;
`sweep/sweep_results.csv/json`, `resistance_curve.png` (R_T, C_T/C_F/C_P and P_E
against speed / Fn with the Holtrop-Mennen curve) and `sweep_report.md` aggregate them. Because
the free-surface prism band and the hull prism layers are sized for the
**highest** sweep speed, y+ and the band stay on the safe side at every lower
speed; the dry run prints the y+ every point will see.

**Iterations per speed** (0.19.0). At model scale Fluent's automatic pseudo time step is set by gravity, not by the
speed, so a slower speed needs more iterations for the water to pass the hull as often. A sweep gives each slower speed
that many more, up to twice `iterations_per_speed` (`sweep.scale_iterations_with_speed`, `sweep.max_iteration_factor`);
the convergence policy still ends a point early. The set-up checks say how many times the water passes the hull in the
iterations set (an estimate from Fluent's documented rule, not read from Fluent).

## Prism-layer calculator and wall y+ report

`mesh.hull_prisms` grows prism layers on the hull with the first height computed
from the target y+ at the sizing speed: Re → ITTC-57 C_F → u_τ = V √(C_F/2) →
h₁ = 2 y⁺ ν / u_τ; the layer count follows the flat-plate boundary-layer
thickness at the stern unless given, and the stack is checked against the
surface mesh size. The Mesh page shows the design live (`hullres/yplus.py`,
`calculator_table`). After a run the post stage adds `yplus_avg/max/min`
report definitions, pulls the y+ field over the hull faces, computes
area-weighted statistics (mean, percentiles, fraction of the wetted area inside
the target band → good / acceptable / poor), draws `yplus_histogram.png` and
writes `hull_yplus.vtp`, which the Results page paints on the hull in 3-D.

**The y+ recommended for a hull** (`yplus.recommend_yplus`) is worked out for every hull from its own numbers
(length, the speeds the mesh is sized for, the fluid, its form), not from a table of hulls:

- wall functions (first cell at y+ 30-300) are the normal choice for resistance. The target at the highest speed is
  at least 50 (the centre of the ITTC 30-100 band), raised so that the lowest speed of a sweep stays above 30, and
  raised with the Reynolds number at full scale (up to 300 at Re 1e9);
- a wall-resolved first cell (y+ about 1) is recommended instead when the boundary layer is too thin for wall
  functions (a y+ 50 cell would be more than 20 % of it at 0.1 L, as on small, slow models) or the target would
  leave the log layer;
- the other approach is always given as the alternative, with its first cell and layer count; for full forms
  (C_B ≥ 0.75), an immersed transom or a long parallel body ending in a short run, the wall-resolved first cell is
  noted as the better choice for the stern flow and the wake.

The recommendation is a note of the set-up checks and appears on the Mesh page, in the card *Prism-layer calculator*.
**Use recommended** sets it; **use exactly this target y+** (`mesh.hull_prisms.target_mode: exact`) keeps the value
you set as it is: without it the target is adjusted for the Reynolds number above 1e7 and moved with the mesh quality
(coarse, fine) inside 30-300. Either way the number of prism layers is chosen so that the stack reaches the hull
face size (a wall-resolved y+ 1 gets about 34 layers). The y+ the run reaches is on the Results page (*Wall y+ on
the hull*): on the fast transom trial hull a target of 50 gave an area-weighted 51 (99.9 % of the wetted area inside
the band).

## Mesh refinement study and GCI

`--stages refine` (the *Run refinement study* button) re-meshes the same
geometry at the `mesh.refinement.levels` factors (√2, 1, 1/√2 by default — the
ITTC recommendation; every isotropic size scales, the hull prism first height
stays fixed so y+ does not drift), solves and post-processes each level and
computes the Richardson extrapolation and grid-convergence index after
Celik et al. (2008) with the convergence classification of Stern et al.
(`hullres/gci.py`): convergence ratio R, observed order p, extrapolated C_T,
GCI of the fine grid, asymptotic-range check. Output in `refine/`
(`refinement_results.json/csv/md`, `refinement_convergence.png`).

## Nominal wake at the propeller plane

The `propeller` block (absolute CFD-frame metres or ratios of L / T; `enabled`,
`x`, `y`, `z`, `diameter`, `hub_ratio`, polar resolution) places the disk; the
Domain page draws it in amber. The post stage creates a yz plane surface in
Fluent at x_p, reads the axial velocity and the water fraction, mirrors a half
model, interpolates onto a polar grid and integrates: the nominal wake fraction
w_n = 1 − ∫u dA/(V A), the r-weighted mean, the circumferential-mean radial
distribution w(r/R), the circumferential distribution at 0.7 R, a polar contour
of u/V (`nominal_wake.png`), CSV tables and `propeller_disk_wake.vtp` for the
3-D view (`hullres/wake.py`).

## Interface adaption and the advanced Fluent settings

`solver.interface_adaption` switches Fluent's predefined steady VOF adaption on
(`mesh.adapt.predefined_criteria.multiphase.vof`, dynamic adaption every N
iterations up to a maximum level, minimum cell length ½ h₁ by default, optional
freeze after an iteration count) — no transient run is involved, the mesh is
adapted between pseudo-transient iterations. The `solver.advanced` block holds
the turbulence model (SST, BSL, GEKO, realizable k-ε, Spalart-Allmaras), wall
treatment, VOF scheme (compressive, HRIC …), interface type, anti-diffusion,
discretisation, gradient scheme and the URFs; the defaults are the workshop
values and the GUI keeps the block folded away unless opened.

**Numerical beach** (0.19.0, `solver.numerical_beach`, on by default). Fluent's numerical beach damps the waves over the
last part of the domain before the outlet so they do not reflect back: two Kelvin wavelengths long, but never more
than half the water behind the stern; damping of the vertical velocity relative to the inflow, so the current is not
slowed. The Mesh page has its switch and length; the reports' set-up table says where it went, or why there is none.
Fluent 2026 R1 does not take the length through its settings interface: it sets the beach to two of its own
wavelengths, computed from the inflow, before the outlet. The tool reads the beach Fluent applied from the setup case
file and logs it (`numerical beach in the case file: ...`); the theory tables use that beach.

## Set-up checks, run database and the PDF report

Every run is judged directly against naval-architecture theory (*Theory and CFD side by
side*), its numerical and engineering convergence marks, physical sanity limits and, where wanted, a mesh refinement study.
`hullres/checks.py` inspects every area of a case before it runs (the `check`
stage, the Checks page, and automatically before *Run all*). Every finished
run, sweep and study is recorded in the SQLite run database
(`hullres/rundb.py`, Runs page, WAL mode with busy-timeout retries for concurrent runs), with the loading condition (draught, the modelled trim and heel,
LCG, KG) and the free hull's sinkage and trim estimate (`sinkage_free_m`, `trim_free_deg`; the
sweep and refinement CSVs carry the same). `hullres/report_pdf.py` builds the
Adriti-style PDF (`runs/<project>/report/<project>_report.pdf`) and
`hullres/report_html.py` the interactive HTML report
(`runs/<project>/report/<project>_report.html`) from whatever the work directory
holds.

## Progress, convergence marks, stop and terminate

Every stage reports its progress through `hullres/progress.py`: the stage and
its task (the Fluent Meshing task names, "setting up the case", the
post-processing steps), the sweep point or refinement level, and during the
solve the iteration, the iteration count, the measured seconds per iteration and
the ETA, Fluent's own remaining-time estimate, the latest residuals and the
monitor values — all parsed from the Fluent transcript while it streams. The GUI
shows a progress bar with its percentage in the bottom bar and the full picture
on the Solve page (large bar, table, live residual plot); the command line
prints `[progress]` lines; `<work_dir>/progress.json` is rewritten at most once
a second for anything else that wants to watch a run.

Two **convergence marks** are evaluated live (`hullres/convergence.py`,
`solver.convergence` in the project file): the *numerical* mark is reached when
every scaled residual Fluent prints (continuity, momentum, k, ω, volume fraction)
is below `residual_target` (1e-3, Fluent's default; the continuity residual of a
pseudo-transient VOF run often stays above that while the forces are perfectly
steady — which is why the second mark exists); the *engineering* mark is reached
when the monitored quantity (`cd_drag` by default) stays inside `tolerance_pct`
(0.5 %) of its mean over the last `window` (200) iterations, the two
half-window means differ by less than half the band and the linear trend fitted
across the window amounts to less than a quarter of it (no drift, no steady
ramp). Nothing is declared before `min_iterations`. The marks are shown as pills in the GUI with the
iteration at which each was reached, stored in `resistance_results.json`, printed
in the Markdown, PDF and HTML reports and drawn as dashed lines in the monitor
and residual charts. The engineer chooses the **stop policy**: run the full
iteration count (`none`), or stop when the numerical, the engineering, either or
both marks are reached — the solve then writes case + data and goes on to
post-processing and the reports exactly as a complete run would.

The solve iterates in blocks of `solver.stop_check_every` (20) iterations;
between blocks the stop request and the convergence policy are checked.
**Stop…** asks whether the current state is *saved* (the running block is
interrupted where Fluent supports `run_calculation.interrupt` — 2026 R1 does,
within a few iterations — case + data are written, the post stage and the
reports run), *discarded* (nothing more is written, Fluent closes) or whether
the stage should *finish* first (for a sweep or refinement study: the current
point). A *Save* or *Discard* while Fluent is still starting or setting up a case keeps nothing
of that solve, since nothing has been computed yet: a single solve ends *STOPPED BEFORE THE FIRST
ITERATION · NOTHING KEPT*; in a sweep or refinement study the point being set up is dropped and the
finished ones are kept and reported, and the GUI says how many. *Stop after the current stage* lets
that solve run to its end. A stop during the hydro, geometry or mesh stage lets that stage finish
(meshing cannot be interrupted) and ends the run before the solve, whatever the answer; the GUI
ends *STOPPED BEFORE THE SOLVE STAGE*. After any stop no further Ansys work starts, but the post-processing
and the reports of what finished are still written, so a sweep stopped after
three speeds reports three speeds. A convergence auto-stop ends only the point
it applies to; a sweep or refinement study carries on with the next one. **Terminate…** kills the Fluent session immediately and
asks whether the files already on disk are kept or the partial solver outputs
deleted.

**Fluent's leftover MPI processes.** Fluent starts its compute nodes through Intel MPI (`mpiexec.exe` and
`hydra_pmi_proxy.exe`). When a session's exit is cut short (its transcript has no *Auto-Transcript Stop Time* line,
and an `FM_<host>_<pid>` folder stays in the mesh folder), those two keep running for good. After every stage that
starts Fluent, and at the end of a run, the pipeline ends the ones its own finished sessions left: each is tied to its
session by the node port and the process ids in the session's transcript, and nothing of a session that still runs
is touched (`hullres/fluent_mpi.py`). The same look is taken for a design killed while running at once. For an older
run folder: `python -m hullres.fluent_mpi <run folder> --dry-run` says what it would end, and without `--dry-run`
ends it.

## The tow-tank inputs: water, scale, floating position, model

**Water** (`fluids.water`). `type: fresh` or `sea` takes the density and the viscosity from the ITTC table
(Recommended Procedure 7.5-02-01-03, rev. 02, 2011: fresh water, and standard seawater of 35.16504 g/kg) at
`temperature_c` (0.1 to 50 °C), interpolated linearly between the table's whole degrees; `table_file` takes a CSV of
your own (temperature_c, density, kinematic_viscosity or viscosity). `type: own` (the default of `config.yaml`, with the
workshop values) uses `density` and `viscosity` as written. The set-up checks say which water the run uses.

**Scale ratio** (`hull.scale_ratio`, λ = ship / model). A ship-size hull file runs as its model at 1/λ of its size:
the hydro stage, the geometry stage and the GUI read it at that size. With `speed.at_scale: ship` a speed in m/s or
knots is the ship's, and the model runs at V/√λ, the same Froude number (a Froude number is the same at both scales).
With λ above 1 the post stage always extrapolates to the ship with ITTC-78 and the same λ. Every other length in the
configuration (draughts, CG, absolute propeller position, refinement boxes) is at the scale of the run; changing λ on
the Tow tank page scales them with it, so the ship's condition stays.

**Floating position.** Besides the draught (from the hull's lowest point) with a trim, or a displacement, the
waterline can be given by the draughts at the aft and forward perpendiculars (`waterline.draft_ap`, `draft_fp`,
optional `lpp`): the perpendiculars are the ends of the waterline at the mean draught (or `lpp` apart about its
middle), both draughts are measured from the baseline through the lowest point, and the trim is
arcsin((T_FP − T_AP)/Lpp), so both draughts are reproduced exactly.

**Half or full model** (`domain.symmetry: auto`, the default). A half domain with a symmetry plane is chosen for a hull that
is symmetric about its centre plane (the largest distance of the mirrored hull from itself below 0.1 % of its length),
upright, without drift, and either towed or propelled by mirrored twin screws turning opposite ways; full otherwise (including a single working propeller). The reason is shown on the Tow tank page and
in the set-up checks. `half` and `full` are used as written.

**Froude number.** Above Fn 0.4 the set-up checks and the Tow tank page warn that this set-up is for displacement
speeds.

## Mesh sequence with free sinkage and trim

*Mesh sequence* on the Tow tank page (step 3), `sequence.enabled: true` (the command line then runs it by default), or the pipeline stage `sequence`
(`--stages hydro,check,sequence,report`) solves the run on several meshes, coarse to fine, instead of one. The
defaults are five meshes whose sizes are 2.52, 2.0, 1.59, 1.26 and 1.0 times the run's own (the cells about
doubling from one to the next; `levels`, `ratio`).

- **Each mesh starts from the one before.** Its solution is written with Fluent's interpolation file
  (`file.interpolate.write_data`) and read onto the next mesh after its initialisation
  (`file.interpolate.read_data`). A mesh whose start could not be interpolated starts from the flat initialisation,
  and the table says so.
- **The coarse meshes stop early.** They stop once their drag has settled: the steady-drag check, with a tolerance
  that falls from `level_tolerance_pct` (2 %) at the first mesh to the run's own at the last, over a window of
  `level_window` (100) iterations, and at most `level_iterations` (600) iterations. The last mesh runs the run's own
  iterations and stop policy.
  - **With free sinkage and trim** (`level_attitude_stop: true`), a coarse mesh also waits for the sinkage and trim
    its forces give to settle over the same window. Their band is held against the tolerance between two meshes
    (below), loosened in the ratio of the mesh's drag tolerance to the last mesh's. Without the vertical-force and
    pitch-moment monitors the drag alone decides.
- **Free sinkage and trim** (`free_motion: true`, an upright hull without drift). Between two meshes the hull is
  moved to the sinkage and trim its forces give (quasi-static).
  - The step is a Newton step on what is left of the total vertical force and pitch moment about the centre of
    gravity once the weight is balanced, using the hydrostatic stiffness of the hull as it floats then.
  - The weight is the displacement at the waterline given; the moment includes the tow force.
  - The step is limited to `step_limit` (a quarter) of the draught.
  - The loads are averaged over whole periods of their oscillation, and at least the steady-drag window.
  - The domain is then built again around the moved hull.
  - The sinkage and trim are settled when they change between the last two meshes by less than
    `attitude_tolerance` × the length, or 2 % of their own size.
  - **When they have not settled**, the last mesh is solved once more (`repeat_last`, default 1). It is solved at the
    sinkage and trim it pointed to, from its own solution, with the domain built again. The first solve's history and
    results are kept in `sequence/<k>_level<k>/`, and the reports show one more mesh of the same size, marked
    *(again)*. If they still have not settled, the sanity limits mark the run *check*.
- **What stays fixed.** The centre of gravity stays on the ship. The coefficients keep the reference values of the
  hull at rest (static wetted surface, length, speed), so they are comparable from mesh to mesh. The run's
  hydrostatics and stability in the reports are those at rest. The pose the last mesh was solved at, and the free
  sinkage and trim against the hull at rest, are given beside them.
- **Where the outputs go.** The last mesh is the run's own (`hydro/`, `geometry/`, `mesh/`, `solver/`, `post/`), so
  the reports, the GUI and a later continuation treat it as any run. The coarser meshes are kept in
  `sequence/<k>_level<k>/`, with:
  - `sequence/sequence_results.json|csv|md`: the meshes, their cells, iterations, wall time, start, why they
    stopped, C_T, where they were solved and where their forces pointed;
  - `sequence/sequence_history.csv|png`: the drag of every mesh on one iteration count, the mesh changes marked.

  The reports and the deck have a *Mesh sequence* section with the wall time per mesh. The Results page has a *Mesh
  sequence* card, and the set-up checks list the meshes the sequence will run.
- **Resuming.** An interrupted sequence goes on from its next mesh when it is run again with the same set-up
  (`resume`, `sequence/sequence_state.json`).
- **Not combined** with a speed sweep: the sequence runs the design speed.

## Self-propelled run: the propeller as a body-force disk

`propeller.model: disk` makes the run self-propelled: on the Tow tank page, step 3, *The run computes*: *Resistance
and self-propulsion*. *Resistance only* is the towed hull, with the wake at the propeller disk calculated (the disk
measures the flow, it does not push; the tick *calculate the wake at the propeller disk*). The disk sits where the
propeller plane is (placed from the stern, or given); a single working propeller uses a full domain (its swirl turns one
way), while a mirrored twin-screw pair turning opposite ways uses a half domain with the starboard disk when the hull is symmetric.

1. **Phase 1, the bare hull.** It runs until its drag has settled (the steady-drag check, at most
   `powering.bare_iterations`). Its full post-processing is the run's resistance: R_T, C_T, the waves, the views, the
   nominal wake and ITTC-78 are those of the towed hull.
2. **Phase 2, the disk.** It goes on in the same session: momentum sources, on every fluid zone of the case (a VOF
   case can split water and air into zones), in a thin cylinder (`thickness_over_D`) between the hub and the tip, carrying the thrust and torque of the propeller's open-water curve with the
   Hough–Ordway radial distribution, and turning with the hand of the propeller (`propeller.hand`).
   - **The speed of advance** is the area mean of the axial velocity over the disk's annulus on a plane
     `inflow_offset_over_D` upstream, less the area mean of the velocity the disk itself induces there. The induction
     is that of the disk's own loading: each ring of the disk carries its share of the Hough–Ordway thrust, its far-wake
     velocity follows from momentum theory, and the wake is a set of nested vortex cylinders whose ring vortices are
     integrated exactly (linear actuator-disk theory, `propeller.induced_annulus_mean`). The induction is that of the
     thrust the disk is measured to carry.
   - **From the inflow plane to the disk.** The inflow plane lies upstream of the disk (`inflow_to_disk: true`). Its
     speed of advance is moved to the disk plane by the bare hull's own difference between the two planes, both area
     means of the nominal wake with the same masks. The shift is in the result (`plane_shift`).
     The mean uses the polar grid of the nominal wake, with the cells inside the hull, without a flow sample or in air
     left out. The plane moves towards the disk (not closer than 0.2 D) while the hull covers more than 5 % of its
     annulus. The speed of advance gives J = V_A/(nD), and the curve gives K_T and K_Q.
   - **The rate of revolutions** moves between the blocks towards the point where the thrust equals the resistance of
     the self-propelled hull less the skin-friction correction F_D of ITTC-78. F_D = q S (C_TM − C_TS) at a scale, and
     zero for a run at ship scale. The moves are relaxed and limited, and the drag is averaged over `powering.window`
     iterations.
   - **The load** is scaled to what the disk's cells carry: a `VolumeInt` report of the source is compared with the
     thrust it should give (the scaling stays between 0.5 and 2).
   - **The disk must be seen to act.** Phase 2 does not start without the `VolumeInt` report. It ends with the reason,
     and no self-propulsion point, when that report reads zero or nothing on two updates, or when the drag or the inflow
     plane cannot be read on three updates running.
   - **The end:** the phase ends when the thrust balance has held within `tolerance` (0.5 %) for two updates and the
     drag has settled, or at `self_propelled_iterations` (null: `solver.iterations`).
   - **The point is reported at the balance itself.** It is the thrust the last update asked for (the self-propelled
     hull's resistance less F_D), at the rate the curve needs for it at the last speed of advance. So an imbalance left
     when the phase ends does not enter the result.
3. **The result** goes in `post/powering.json`, the *Self-propulsion point* section of the reports and the deck, and
   the Tow tank results card: n, T, Q, P_D = 2πnQ, the thrust deduction t, the effective wake w_T by thrust identity,
   J_T and the efficiencies, with the history of the loop in `powering_history.png`. **At a scale, the ship's powering
   follows** (below). Phase 2 writes into
   `solver/selfprop/`: its report file, the state of the loop after every update (`powering_state.json`) and its case
   and data (`<project>_selfprop.cas.h5`). `solver/` keeps the bare hull's, and the run's case stays the bare hull's,
   so a later post-processing gives the towed hull again; it keeps the self-propulsion point of `post/powering.json`.
   The sanity check marks a point to check when the balance had not settled, the load scaling hit its limit, or t or
   w_T lies outside 0 to 1.

**Open-water curves** (`propeller.open_water`). They come from the Wageningen B-series (`Z`, `AE_A0`, `P_D` within the
series' range; the 1975 polynomials at Re 2·10⁶, no Reynolds correction), from a `table` of J, K_T, K_Q rows, or from a
CSV `file` with the columns J, KT, KQ (the Tow tank page has a *Choose curve…* button; a relative path is taken from
the project file's folder). The B-series coefficients are in `hullres/data/bseries.json` with their sources. The 1975
original was not available: the coefficients come from three later transcriptions, and they reproduce Helma's (2020)
published values to every printed digit and Ekinci's (2011) to three figures. At the far corner of the range
(6–7 blades, A_E/A_0 0.30, P/D 1.4, outside the models actually tested) the fitted K_T bends up slightly with J.

**The ship's powering (ITTC-78).** When the run is at a scale (λ > 1), the model's self-propulsion point is taken to the
ship by the ITTC-78 performance prediction method (procedure 7.5-02-03-01.4, 2021 revision):
- t and η_R are the model's.
- **C_TS** is the resistance extrapolation's. It has the 1978 roughness allowance, C_A 0, the form factor, and the air
  resistance C_AAS = C_DA ρ_A A_VS/(ρ_S S_S) when `post.ittc78_extrapolation.air_transverse_area_m2` is given (C_DA 0.8).
  The air resistance stays out of F_D, which is the model's friction correction.
- **The form factor 1+k** is Holtrop's regression unless `post.ittc78_extrapolation.one_plus_k` gives it, for example
  from a low-speed or double-body run, or a Prohaska test. It is the largest single lever: ±0.05 moves the ship's
  delivered power by 3 to 4 %.
- **The full-scale wake.** w_TS = (t + w_R) + (w_TM − t − w_R)·[(1+k)C_FS + ΔC_F]/[(1+k)C_FM], at most w_TM. Here w_R
  is `powering.rudder_wake` (0.04 with a rudder behind the propeller, 0 without), and the form factor, C_FS, C_FM and
  ΔC_F are those of the resistance's extrapolation.
- **The ship's open-water curve.** It is the model's corrected for the blade-section drag at 0.7 R:
  - ΔK_T = −ΔC_D·0.3·(P/D)·(cZ/D) and ΔK_Q = ΔC_D·0.25·(cZ/D), with ΔC_D = C_DM − C_DS;
  - C_DM is taken at the open-water test's Reynolds number, and C_DS for a blade roughness k_p
    (`powering.blade_roughness`, 30 µm).
  - The B-series takes the blade section from its own tables and the test Reynolds number as 2·10⁶. A curve of your
    own needs `chord_07_over_D`, `thickness_07_over_c` and `test_reynolds`; without them the curve is not corrected,
    and the report says so.
- **The ship's loading** K_T/J² = S_S C_TS/[2 D_S² (1 − t)(1 − w_TS)²] gives J_TS. From it follow n_S, T_S, Q_S, P_DS
  and η_D, in `powering.json` → `ship`, the reports, the deck, the Tow tank card and the study table.
- **A cross-check for a B-series curve.** The series' own Reynolds correction (Oosterveld and van Oossanen 1975) is
  applied at the ship's Reynolds number, and its P_DS is given beside the ITTC-78 one.
  - Its coefficients agree in two independent transcriptions.
  - They reproduce a printed program output to every digit: Z 4, A_E/A_0 0.6293, P/D 0.8171, J 0.5408, Re 3.68·10⁷
    gives K_T 0.1615 and K_Q 0.02205.

**A working disk in other kinds of run.**
- **Continue.** `--stages continue` (or *Continue*) goes on with the self-propelled phase from its saved case, data and
  loop state (`solver/selfprop/`). The rpm, the load and its scaling carry on where they were, and the new rows of the
  report are merged at the end.
- **Speed sweep.** Every speed runs bare, then with the disk, in the one session. The disk of the speed before has no
  load while the next speed's bare hull settles, and the table and curves carry n, P_D, t and w_T.
- **Mesh sequence.** The coarse meshes are bare. The last mesh runs bare, then with the disk. When the last mesh will
  be solved again for its sinkage and trim, the disk waits for that solve, which then starts from the bare solution.

**The disk alone in uniform flow** (plan check L4, `python -m hullres.openwater <run folder>`). The run's disk is put in
a box of water at its speed of advance, without a hull or a free surface.
- **The mesh** is a structured hexahedral grid written by the program in Fluent's mesh-file format, so no meshing
  licence is needed: three cells across the disk's thickness, twelve over its radius, growing to the boundaries
  (`open_water_check`).
- **What it measures,** for a few advance ratios at a fixed rate of revolutions:
  - the thrust the discrete disk carries against its target;
  - the inflow plane's mean against V_A;
  - the speed of advance the run's correction recovers, against V_A. The correction before 0.16.0 is shown too.
- **Other modes.** `--probe` sets the case and the disk up and loads it without iterating, and `--dry-run` writes the
  mesh only.

**Limits.**
- **Efficiencies.** With a disk loaded from open-water curves the relative rotative efficiency is 1 by construction,
  and w_T depends on the inflow model.
- **A half domain** set by hand for a single working propeller fails the set-up checks (mirrored counter-rotating twin screws may use a half domain), and so does a tip less than a tenth of a diameter under the
  still water.
- **The inflow model.** It is linear actuator-disk theory: no wake contraction, inviscid. The offline tests check it
  against its exact limits.
  - **Checked live** (the disk in uniform flow, Fluent 2026 R1, 12 November 2026): it recovers the speed of advance
    within 0.2 to 0.6 % at self-propulsion loadings (C_Th 1 to 3), and within 1.7 % near the bollard condition.
  - The remaining error is always low: the wake contraction the theory leaves out.
  - An independent estimate puts the contraction's effect at 0.5 to 1.2 % of V_A, half a diameter upstream, for disk
    loadings C_Th 1.4 to 2.5.
- **Assumptions with their sizes** (from an independent review on three model and ship cases):
  - The area mean weights the wake by r. A blade-element weighting by r·c(r) would give a mean about 3 % lower for a
    typical single-screw wake, about ±1 % of P_DS.
  - η_R = 1: a propeller with η_R 1.02 would need 2 % less power.
  - The model's curve is the B-series at Re 2·10⁶, not the model propeller's own Reynolds number.
  - One propeller; no appendages or bilge keels; the ITTC defaults w_R 0.04 and k_p 30 µm.
- **Checked live without iterating only.** `tools/probe_disk.py <run folder>` sets the disk up in one Fluent session
  on a finished run, without iterating. It runs in `<run folder>/probe_disk/` and writes `probe_disk.json` there.
  - **Confirmed** (Fluent 2026 R1): the mixture-phase momentum sources with the disk's expressions, and a `VolumeInt`
    report that follows the load.
  - **Not run yet:** an iterating self-propelled run.

**When the drag oscillates** (a free surface often makes it swing slowly), every resistance the self-propelled run
uses is a mean over whole periods of its own oscillation:
- the bare hull's resistance;
- the window the rpm loop steers by (at least one period);
- the reported point, when the loop has not settled.

The results say which (`R_T0_basis`, `point_basis`), and `R_T0_basis` gives the swing's lowest and highest drag
beside its mean.

**The drag over its swing in every report.** The post stage keeps the drag's mean over whole periods of its swing
(`coefficients_period_mean`; the last 200 iterations when no whole swing is found, said so) together with its
minimum and maximum over that same window, for R_T and C_T, and the iterations it covers. A single run's PDF and HTML
give R_T and C_T over the swing as min / mean / max in the results table, and a sentence in the bottom line; the deck,
the Results card and the GUI's results table give them too. **Where a whole swing is found, the run's R_T, C_T,
C_F, C_P, C_R, C_W and P_E are its means over it** (as the ship's ITTC-78 extrapolation takes them), and every
report, the run database, the studies and the theory tables take those; the last iteration's values are kept beside
them (`full_ship_last`, and in the reports). Without a whole swing they stay the last iteration's, and the reports say
so. The vertical force and the pitch moment (the free hull's estimate) stay the last iteration's. A sweep gives them per speed (`R_T_min_N`, `R_T_mean_N`, `R_T_max_N`, `C_T_min`, `C_T_mean`, `C_T_max`,
`swing_over` in its CSV, the note under its table, and min-to-max bars on its R_T and C_T curves).

The disk's refinement box sets the mesh's smallest size, so the
disk gets the three cells across its thickness that the box asks for; the set-up check counts them. The first live
self-propelled run (12 November 2026, CHANGELOG 0.17.0) had one cell across the disk and a window shorter than the
swing.

## Propeller design data

After every post stage, and after a self-propelled phase, the run makes recommended data for the design of the
propeller (`hullres/propdesign.py`; `python -m hullres.propdesign <run folder>`; the Results page, card *Propeller:
self-propulsion and design data*, also *Make the design data* with the Tow tank page's design inputs). Written to
`post/propeller_design.json`, `.csv` and `.png`, with a section in the PDF, the HTML report and the deck.

At the ship's scale when the run has one; each step a published method:

| Step | Method |
|---|---|
| Resistance | the CFD resistance, extrapolated to the ship by ITTC-78; before a run, Holtrop and Mennen |
| w, t, η_R | the CFD self-propulsion point taken to the ship (ITTC-78); otherwise Holtrop's 1984 single-screw formulas. The CFD nominal wake is shown beside them, and can be chosen (an upper estimate of the effective wake) |
| Diameter | the largest that keeps the class clearances at this stern (`sternroom.fit`, from `propeller_design.max_diameter_over_T` × T down; MAN: 0.65 tankers, 0.75 container ships) |
| Blade area | Keller's minimum (K 0.2, single screw), rounded up to 0.05, within the B-series' tested range for that blade number |
| Pitch and rpm | the best open-water efficiency for T = R_T/(1 − t) at V_A = V(1 − w), at that diameter (the B-series polynomials, exactly) |
| Cavitation | Burrill at 0.7 R, the 5 % back-cavitation line (or 10 %, ABS for modern sections); the blade area is raised until it passes |
| Power | η_D = η_0 η_H η_R, P_D = P_E/η_D; the brake power with the shaft efficiency and MAN's sea (15 %) and engine (10 %) margins |
| Shaft speed given | also the optimum diameter at that speed, 0.95 of the open-water optimum for the behind condition (Carlton), at most the room |

- **The recommendation:** the best η_D among the candidates (Z = 3 to 6) that pass. Candidates within 0.5 % of it count
  as equal, and then five blades are chosen: ABS favours five for a conventional single-screw stern. Every other
  candidate carries its reason.
- **Use the recommended propeller** (the Results page) sets the B-series curve and the diameter in the project, for a
  self-propelled run that tests it.
- **The checks of the set-up** report the tip and 0.7 R clearances, the baseline clearance, the tip immersion and D/T.
  For a working disk they add the B-series range, Keller's blade area and Burrill's margin at the thrust Holtrop's
  resistance asks for.
- **Not in this version** (the later propeller-design subsystem): more than two propellers, ducted, controllable-pitch
  and highly skewed propellers, the blade sections, strength and the hull-excitation analysis.

## One or two propellers

`propeller.arrangement: single | twin` (the Tow tank page, *Propeller*; or *Propellers* on the Domain & BOI page). One
module, `hullres/arrangement.py`, holds the disks; everything else asks it.

- **Twin screws** are mirrored about the centre plane and turn outward by default (`propeller.twin_hand`: starboard
  right-handed, port left-handed). `propeller.y_over_B` sets the starboard shaft's distance out; 0 searches it.
- **The placement, for any stern:** under the hull (the hull's section above each disk across its width), the tips
  0.25 D to the hull and at least 0.25 D apart, within the waterline beam; of the lateral positions, the one whose disk
  is nearest the stern end, and of those within half a diameter the one farthest out. A fine stern with no room under
  it gets the pair behind its end, and the set-up checks warn that it suits a single screw. The spacing, the beam limit
  and the lateral choice are project choices: no class rule gives them.
- **The self-propelled run** uses a half domain with the starboard disk when the hull is symmetric (a mirrored pair
  with opposite hands is exact there); each propeller carries (R − F_D)/N_P; t, P_D and η_D are the ship's.
- **The ship's powering** follows ITTC 7.5-02-03-01.4 for N_P propellers; twin screws on open shafts keep
  w_TS = w_TM (`powering.twin_wake_scaling: true` scales it, for a twin skeg).
- **The design data** use Holtrop and Mennen's 1982 twin-screw factors, Keller's K 0.1, 0.97 of the open-water optimum
  diameter, each propeller's thrust, and give the powers in total and per shaft.
- **The reports' Propulsion chapter** (`hullres/propulsion_report.py`, the same in the PDF, the HTML report and the
  deck): the propellers on the hull, how the propeller is modelled, the self-propulsion procedure, the point per
  propeller and in total, the ship's powering step by step, the factors against Holtrop's and the typical ranges, and
  the propeller recommendation with its decision matrix, the blade-area steps, the reasons for the choice, the same
  design on Holtrop's factors and Burrill's chart.
- **`python tools/validate_designs.py`** runs the set-up, the placement, the checks and the design data on the example
  and trial hulls with one and two propellers and writes a table (markdown and HTML) of what each gives and whether it
  holds; `--hull FILE:DRAUGHT:FROUDE` adds any hull.

**Twin skegs** (0.19.0). The set-up finds two skegs under the stern (the section's bottom lowest off the centre plane,
a tunnel between). With two propellers, each goes on its skeg's line behind the skeg's end, and the ship's wake is
scaled as for a single screw automatically (`powering.twin_wake_scaling: null`; the ITTC procedure's advice for a twin
skeg); open shafts keep w_TS = w_TM. The trial hulls include a twin-skeg hull (`trial_hulls/twin_skeg.stl`).

## Theory and CFD side by side (0.19.0)

Every result the program computes from published methods sits beside the CFD value it can be compared with
(`hullres/theory.py`): on the Results page (card *Theory and CFD side by side*, a group at a time or all), in a chapter
of the PDF, HTML and PowerPoint reports, and in `post/theory.json`. The groups: the resistance at the model's speed
(Holtrop and Mennen's total and components against the CFD's force, shear and pressure), the friction line, ITTC-78 to
the ship with Holtrop's ship estimate beside it, the waves (Kelvin's wavelength against the fitted wavelength of the
centre-line cut, the bow-wave head, the transom's regime), the boundary layer and the wall, the set-up's estimates
against the run, the propulsion factors and momentum theory against the self-propulsion point, the hydrostatics, and a
speed sweep. Each row names its method; a large difference is a finding to look at, not by itself an error of
either.

## The propeller the disk carries (0.19.0)

A self-propelled run asks which propeller its disk works with (Tow tank page, *Propeller for the disk*):
**as given** (your curve and diameter), **designed before the run** (Holtrop and Mennen's estimate), **redesigned after
the bare hull** (its CFD resistance; the default, no extra Fluent time) or **a second pass** (then once more with the
propeller recommended from the CFD resistance and the CFD's own w and t, on the same mesh, without a second bare hull).
The mesh is built around the largest disk that fits the stern, and the design chooses the diameter up to it: at the
shaft speed you give, or, without one, the smallest within 1 % of the best efficiency (or the largest), with the
recommended shaft speed given as a note for the ship and the model. A disk below 0.6 of the mesh's gets a new mesh,
started from the bare hull's solution. The reports' propulsion chapter says how the propeller was chosen.

## Studies

A study (the *Studies* page) runs several designs of the project one after the other: a range of speeds, a table of
conditions (speed, draught, trim, displacement and hull file in any combination; an empty cell keeps the base's value),
or hull files (CAD solids). The project as it is when the study is made is its base (design 1), kept in `study.json`; each design
changes only what its row gives. A draught replaces the base's draughts at the perpendiculars, and a speed replaces the
speed given in another unit. Another hull file leaves out the base hull's boxes, propeller position, centre of gravity
: the stages derive them for the new hull.

Each design runs as an entry of the run queue (Solve page) in `<work_dir>_studies/<study>/<nn>_<label>/`, with one mesh
or a mesh sequence. A study of speeds may instead run all of them on one mesh, as one speed sweep in
`<study>/all_speeds/`. The queue carries the designs out one after the other, survives a restart, and *Run again what
failed or was stopped* puts those designs back.

**States.** A design's state is read from its own folder first: a result whose configuration is the design's own is
*done*, and a row whose inputs changed since its run shows *changed since its run* instead of the old result. A design
with nothing in its folder yet takes the state of its queue entry.

**The table and the curves.** The table gives the total resistance, C_T, C_F, effective power, the sinkage and trim of
the free hull, the ship's values at a scale, the verdict, cells and iterations. The curves draw the resistance, the
sinkage and the trim against the speed, or against the design. *Compare with the base* shows the same picture of
design 1 and of the selected design side by side; each keeps its own colour scale. *Load into the pages* loads a
design's configuration into the pages, so the Results page shows its results. For one colour scale and linked 3-D
cameras, use *Compare in 3-D* (below).

**Exports.** *Export CSV and Excel* writes `study_results.csv`, `study_results.xlsx` (folders relative to the study)
and `study_curves.png` into the study's folder.

**The study's report.** *Study report* (or `python -m hullres.study_report <study folder>`) writes three files into the
study folder:
- `study_report.html`:
  - the design table;
  - the curves;
  - each design's own reports, linked;
  - the base and any design in 3-D.
- `study_report.pdf`: the table, the curves, and a page per design with its numbers and its pressure picture.
- `study_deck.pptx`: the same as slides.

*Compare in 3-D* opens the report at the comparison with the selected design. The hull is coloured by C_p and the free
surface by its elevation, on one colour scale for every design. The cameras are linked: turning or zooming one view
does the same to the other.

**Several designs at once.** *Designs at once* above 1 runs each design as a process of the command-line pipeline in
its own folder, at most that many at a time. Each gets the project's solver and mesher cores divided by that number,
and writes `run.log` and `job_config.yaml` in its folder. *Stop…* asks each one to stop as a single run stops (the
command line reads `<work_dir>/stop.request`; for a stop that keeps or discards the state it also asks Fluent to end
the running block at the end of the current iteration, as the GUI does for its own run). *Terminate…* ends each running design's process tree, Fluent included,
and asks first whether the files are kept or what each design wrote in its solver folder is deleted; the designs still
waiting stay in the queue. Each running design is recorded as stopped, and *Run again what failed or was stopped*
starts it again. Designs of the same hull open its CAD file at the same moment; each opening zips the file for
the geometry service in a folder of its own (`geometry_pygeometry.open_cad`).

Each running design takes a Fluent licence and the HPC licences of its cores. A design that finds none free fails, and
*Run again what failed* starts it later. From the command line: `python -m hullres.parallel <study folder> --at-once 2`.

## Hull check

*Check the hull* (Tow tank page, step 1) says whether the hull is fit to compute: one closed surface (no edge with one
face), every edge shared by exactly two faces (no non-manifold edge: pierced or touching surfaces, a seam that meets
itself), normals that can be made consistent — the same clean-up the hydro stage applies (points merged, normals
turned outward) is applied first. Faces of zero area, duplicate faces and a length that looks like millimetres are
listed as notes. The places found are marked in the 3-D view. A surface mesh (STL) can be repaired (points merged,
degenerate and duplicate faces dropped, normals turned, small holes closed) into `<name>_repaired.stl`, which is then
loaded. A half hull is checked mirrored, as the hydro stage uses it.

**Faces that cross each other** (the surface passes through itself, two patches overlap) are found too: an edge of one
face that passes through another face it shares no point with, farther than 1e-4 times the hull's length from the
edges. A touch along an edge or at a point does not count. The GUI's quick check leaves the test out above 400 000
faces, or when the faces lie so close that more than 6 million pairs would be compared, and says so.
`python -m hullres.hullcheck <file>` runs it in full.

**Healing** (0.19.0). Before the hydrostatics, a hull surface that is not closed and manifold is healed: points a
rounding step apart merged, fins of zero thickness (the two sides touching) dropped, small holes closed; a symmetric
whole hull whose two sides touch at a point or an edge (a pinch at a pointed stern) is rebuilt from its starboard half;
a STEP whose faces are not sewn is sewn across small gaps and meshed again. What was done is printed in the hydro log.

## Templates

A template (`*.template.yaml`) is a way of working saved once: a configuration patch with the expert settings (mesh,
solver, post-processing, domain rules, water) and the list of inputs the Tow tank page shows, each with its guide
text. Nothing of a hull goes into it (no hull file, waterline, speed, sweep, user-drawn refinement boxes, absolute
propeller position or CG). *Project ▸ New from template…* applies one over the program's defaults; *Save as
template…* writes the current project's way of working into the template folder (*Template folder…*). The built-in
template, "Calm-water resistance, displacement hull", is today's rules with fresh water at 15 °C.

## Divergence and physical sanity limits

**Divergence.** Between blocks of iterations the solve is stopped, with what to do, when (`ConvergenceMonitor.diverged`):

- a residual or the drag coefficient is not a number;
- a scaled residual stands above 1 (worse than at the start: Fluent scales each residual by its largest value in the
  first iterations) and above 10 times its lowest value of the last 100 iterations, for 5 iterations in a row;
- the drag grows in size at every one of the last 5 iterations to more than 10 times its typical size before them.

Nothing but a not-a-number is judged in the first 30 iterations. A diverged solve is not post-processed.

**Retry after a blow-up** (`solver.divergence_retry`, on by default). While the solve runs, the data of every block
end that is healthy (no condition of the divergence rule holds on its own) are saved, and the last two are kept in
`solver/rollback/`. After a blow-up the solve reads the older of them back and carries on with the pseudo time-scale
factor halved, at most twice; the iteration count stays, and the replaced iterations leave the convergence history,
the report-file history and the charts. The reports and the sanity verdict say that it happened. The folder is removed
when the solve ends. It is not used with interface adaption (the mesh changes as the solve runs). On the live
cruiser-stern trial run the rule fired at iteration 100 (blow-up from about iteration 85 at time-scale factor 0.1); the
retry would go back to iteration 60, and a separate live run of the same hull at 0.05 ran 200 iterations without
blowing up. On 18 November the retry ran live on that hull: the blow-up was found at iteration 100, the solve went
back to iteration 60 at 0.05 and recovered, and ran its 300 iterations. Fluent does not write over a report file
that exists, so after a retry the rows go to `coefficients_from_<n>.out` and are merged into the report file when
the solve ends.

**Sanity limits** (`hullres/sanity.py`). After every post stage the results are tested against limits that are the
same for every hull, each a ratio between two quantities of the same run: the total resistance must be positive and
between 0.7 and 25 times the ITTC-57 friction line (above 6 times it, or outside 0.5-2 times the Holtrop-Mennen
estimate of the same hull, it is marked to check); the friction from the wall shear within 0.5-2 times that line;
the flow's vertical force below 25 % (check) and 60 % (invalid) of the buoyancy at displacement speeds (Fn < 1); the
estimated sinkage below 25 % / 60 % of the draught and the trim below 3° / 10°; the dynamic wetted area within
0.8-1.25 of the static one; the nominal wake within -0.1 to 0.8; no scaled residual above 1 at the end. A drag that
has not settled (the steady-drag check not held, or too few iterations to judge) and a solve that recovered from a
blow-up are marked to check as well, so a resistance that is not yet a settled value never stands alone on the summary
page. The verdict (*plausible*, *check* or *not valid*, with the reasons) opens the summary of both reports and the
Results page's bottom line; a sinkage and trim estimate outside the limits is not shown as a result.

## Interactive HTML report

`report.html: true` (default) writes `runs/<project>/report/<project>_report.html`
next to the PDF: one self-contained file (Plotly.js embedded; `report.html_plotlyjs:
cdn` keeps it small at the price of needing internet access to view it). Every
chart is interactive — hover shows the values, drag zooms, the iteration charts
have a range slider — and carries **PNG / CSV / JSON download buttons**; the data
behind every chart are also written to `report/data/<chart>.csv|json` when the
report is built. The **CFD solution in 3-D** is the hull surface coloured by wall
y+, pressure coefficient, static pressure, wall shear stress or water fraction
(dropdown; hover gives the local value), the free surface coloured by its
elevation, the axial velocity on the propeller plane and the surface **mesh as a
wireframe**; buttons switch between the whole ship (the computed half mirrored in
the browser) and the half that was solved. The report also holds the mesh
statistics with **Fluent pictures of the mesh** (hull surface mesh, volume mesh on
the centre plane, on the midship section and on the still-water plane), the
interpolated wave-pattern heatmap, the monitor and residual histories, the
convergence marks and everything the PDF has. The post stage writes the data for
it: `post/surfaces_3d.npz` (hull vertices, triangles, wireframe edges and vertex
fields; free-surface vertices and triangles from the iso-surface connectivity;
propeller-plane points), `post/hull_fields.vtp` and `post/free_surface.vtp` (the
same surfaces for the GUI viewport) and `post/mesh_*.png`. In the GUI every
pyqtgraph chart exports its curves as CSV or JSON from its right-click menu.

## PowerPoint deck

`report.pptx: true` (default) writes `runs/<project>/report/<project>_results.pptx` with the other reports, at the end
of every run and from *Build reports* (python-pptx, MIT licence; `python -m hullres.report_pptx <run folder>` builds it
from a run folder). A 16:9 deck: a title slide (the project, the report title, the speed and Froude number, the scale
and the water, who prepared it and for whom from the report cover), the conditions, the key results with the verdict
of the sanity limits and the two convergence marks, then one picture per slide: the hydrostatics, the convergence of
C_d and C_f with their moving mean, the vertical force and pitch moment, the sinkage and trim at every iteration, every
view on the geometry, the free surface over the wave profile, the y+ distribution, the resistance curve of a speed
sweep, and a slide of the checks. Each picture's full caption is in the slide's notes. The file's own properties
(title, author) are the report cover's.

## Tow-tank pictures and checks

- **Hydrostatics** (`hydro/hydrostatics.png`, drawn by the hydro stage): the hull as it floats in the run, from the
  side and from ahead, with the centre of buoyancy, the centre of flotation, the transverse metacentre and the centre of
  gravity when it is given, and the main values beside it. A long, low hull has its heights stretched in the side view
  (the factor is in its title); the view from ahead is to scale.
- **Fastest flow in the domain** (Fluent report `v_max`, the largest velocity magnitude over the fluid zones, monitored
  with the forces): above 10 times the ship speed the sanity limits mark the run *check*; a calm-water hull flow stays
  within about twice it, and far above it are spurious velocities, usually in the air at the free surface. It is not
  one of the quantities the blow-up check judges.
- **Sinkage and trim at every iteration** (`post/attitude_history.csv|png`): the attitude the free hull would take under
  each iteration's vertical force, pitch moment and resistance, with the same linear hydrostatic response as the final
  estimate, which it ends on. How much both still moved over the steady-drag window is in the results
  (`attitude_history`) and the reports.
- **Forces** (`post/forces_history.png`): the vertical-force and pitch-moment coefficients and the fastest flow at every
  iteration. The C_d and C_f chart carries their moving mean over the steady-drag window, in the PDF, the interactive
  report and the GUI's live charts.
- **Shear and pressure shares** (`post/force_shares.png`, interactive in the HTML report): the shares of the drag from
  the shear on the wall and from the pressure at every iteration, with their moving means. They are the friction
  monitor over the drag monitor, which have the same reference values. The mean over the window is in the results
  (`force_shares`).
- **Wall time** (`post/wall_time.png`, interactive in the HTML report): the wall time since the solve started and the
  seconds per iteration. The solve writes `solver/wall_time.csv` at every block; a continuation carries on from its
  time. After a retry from a blow-up, the replaced iterations leave the file. The total and the median time per
  iteration are in the results (`wall_time`).
- **Free surface over the wave profile** (`post/free_surface_profile.png`): the free surface from above, to scale, over
  the wave profile on the hull and along the centre line of the domain ahead of and behind it, both against x/L from the
  stern (0) to the bow (1); the profiles as numbers in `wave_profile_hull_xl.csv` and `wave_profile_centreline_xl.csv`.
- **Wall y+ on the hull** (`post/views/hull_yplus.png`, a view on the geometry): the side view coloured by the first
  cell's y+ on a log scale, its area-weighted mean printed in the picture, and the share of the wetted hull in the
  buffer layer (5 < y+ < 30) in the caption.

The Tow tank page's results card also shows the mean wall y+ and the fastest flow, and opens the deck.

## CFD results on the geometry

`post.cfd_views: true` (default) has the post stage draw the solution on the hull, its
waterline and its sections. The views are interactive in the HTML report (hover for the
values, PNG / CSV / JSON export) and PNG in the PDF and in `post/views/`:

| View | What it shows |
|---|---|
| Pressure coefficient on the hull | side view coloured by C_p = (p − ρg·depth) / ½ρV² (the still-water head removed, so only the flow's own pressure shows), with the computed wave profile on the hull and the still waterline; the dry hull is grey |
| Skin friction with limiting streamlines | local C_f = τ_w / ½ρV² on the wetted hull; white lines follow the wall-shear direction |
| Where the resistance comes from | dR/dx of the hydrodynamic pressure, the friction and their sum (N per metre, whole ship) over the sectional-area curve, and the resistance accumulated from the bow; the face integrals reproduce Fluent's pressure and viscous forces |
| Wave pattern | free-surface elevation (the half model mirrored), the hull at its computed waterline, the Kelvin wedge of 19.47° from the stem and the wave-cut lines |
| Longitudinal wave cuts | z(x) at y/L = 0.1, 0.2 and 0.3 with the hull's extent and where the Kelvin wedge reaches each cut |
| Flow at half draught | u/V and streamlines on the horizontal plane z = −T/2 with the hull section |
| Wake plane | u/V on the propeller plane with the disk, the hub, the hull section and the free surface |
| 3-D renderings (`post.renders_3d`) | the free surface around the hull from the bow quarter, and the hull coloured by C_p with the computed waterline (PyVista off screen, in a separate process) |

For them the post stage extracts, besides the surfaces of the 3-D view, the face centroids,
area vectors, face pressure and water fraction and the wall-shear vectors of the hull, the
iso-line of water fraction 0.5 on the hull (the computed waterline) and the horizontal plane at
half draught with u, v and the water fraction (`post/surfaces_3d.npz`). A view whose data are
missing, as in a run folder of an older version, is skipped with the reason.
`python -m hullres.cfd_views runs/<project>` redraws the views of a run folder and records them in
its results, so that the next *Build reports* includes them; it refuses a folder whose latest
post-processing exported no 3-D surfaces (the `post/surfaces_3d.npz` there is an earlier post's).
In the GUI the
*Results* page shows them in the card *Results on the geometry* (pick a view; *Open image*,
*Views folder*).

**The numbers behind every picture.** Each picture of `post/views/` gets a CSV with the data it was drawn from
(`hullres/scene_data.py`; `views.json` names it). The data are in the CFD frame, in metres, with the values the picture
shows (C_p, u/V, ...): the hull's points or faces, the free surface's points, the sampled planes, the flow-field grids,
the boundary-layer profiles and the streamlines. Pictures drawn from the same data share one file: the 3-D renderings
use the wave plan's and the C_p view's, and the vorticity sections use the flow sections'.

**Scenes with their charts.** The Results page's card *Scenes with their charts* shows a picture of the solution
above the chart that goes with it (`hullres/layouts.py`):
- the free surface over the wave profile;
- the pressure on the hull over the resistance along it;
- the skin friction over the shear share;
- the wall y+ over its distribution;
- the propeller plane over the nominal wake;
- the drag over the sinkage and trim;
- the shares over the wall time.

Only the layouts the run has a picture for are listed.

## Flow around the hull (sections, vorticity, streamlines)

`post.flow_field: true` (default) has the post stage read the flow back from the case and data Fluent saved at
the end of the solve (`solver/<project>_final.cas.h5` / `.dat.h5`) and draw it, besides the views on the hull:

| View | What it shows |
|---|---|
| Streamlines around the hull | 3-D streamlines from a rake ahead of the bow and from the bilge, coloured by u/V, seen from below the bow quarter and the stern quarter |
| Flow through transverse sections | nine sections from 0.1 L behind the bow to 0.3 L behind the stern: u/V with the in-plane (secondary) flow as arrows, the hull section and the free surface |
| Axial vorticity in the transverse sections | ωx L/V in the same sections: the bilge vortices and the vortex pair behind the stern |
| Flow on the centre plane | u/V with the streamlines in the plane, and the pressure coefficient of the flow (Fluent's static pressure less the still-water head) |
| Flow around the hull at four depths | u/V and the streamlines on horizontal planes at 25, 50, 75 and 95 % of the draught |
| Flow into the propeller disk | u/V and the in-plane velocity on the propeller plane; axial and tangential velocity round the disk at four radii; the wake harmonics at 0.7 R |
| Boundary layer on the side | velocity profiles along the hull normal at four stations, from the cells as Fluent stored them, and δ99 against a flat plate |

The files are read with VTK's Fluent reader (`vtkFLUENTCFFReader`), so **no licence is used**, in a separate
process: about 20 s and 1-2 GB for 1.5 million cells. It needs VTK 9.3 or newer (in the `gui` extra, and pulled in by
the `ansys` extra through PyVista); without it the flow views are skipped with the reason. The cells of all zones are merged so that the field is
continuous through the still-water plane; the still-water head is taken off in every cell before the
interpolation. A half-domain run is mirrored about the centre plane. Checked against the surfaces Fluent exported
itself from the same state: v/V on a horizontal plane within 0.008 rms, the water fraction on Fluent's free
surface 0.50, the nominal wake 0.0444 against 0.0442. What was sampled is kept in `post/flowfield.npz`;
a file read from an earlier solve than the one in the folder (continued or solved again since) is not shown.

| Key | Default | |
|---|---|---|
| `post.flow_field` | `true` | read the flow at the end of the post stage of a single run |
| `post.flow_field_studies` | `false` | also for every point of a speed sweep or refinement study (Fluent is still open then) |
| `post.flow_field_density` | `1.0` | grid density of the planes: 0.5 quick, 2 fine |
| `post.flow_field_timeout_s` | `900` | |

`python -m hullres.flowfield runs/<project> --views` reads it for a run folder solved before (and draws the views);
the GUI does the same with *Read the flow field*. On the *Results* page the card **Flow around the hull** browses
the planes: pick a transverse section, the centre plane, a depth plane or the propeller plane, colour it by u/V,
ωx L/V, k/V² or C_p, with the in-plane flow as arrows; the value under the mouse is shown below the graph. Both
reports have a section *Flow around the hull*. It is the flow of the last iteration saved: an unconverged run shows
an unconverged flow.

**In the 3-D view and from Fluent** (0.19.0). The flow card's *streamlines in the 3-D view* and *this plane's arrows
in the 3-D view* draw the streamlines, and a section's or the propeller plane's in-plane flow as arrows, round the hull
in the 3-D view. The post stage also saves five scenes rendered by Fluent itself (`post.fluent_scenes`): C_p and the wall
shear on the hull, the axial velocity on the centre plane and at the propeller plane, and pathlines. Among the CFD
views: the girth C_p round transverse sections, a separation map (where the wall shear turns against the flow) and a
view of the hull bottom. A full domain gives the wave profile of each side.

## Centre of gravity, stability and moments

The centre of gravity is an input (`stability:` in the project file, or the card *Centre of
gravity and stability* on the GUI's *Waterline* page, where GM, the trim and heel at rest
and the moment centre update live):

| Key | Meaning |
|---|---|
| `lcg` | m from midship (the middle of the waterline length), positive forward, the convention of the LCB; `null` = at the LCB, i.e. the hull floats level, as the CFD models it |
| `kg` | m above the keel; `null` = not known: KM only, and the cross curve KN instead of GZ |
| `tcg` | m from the centre plane, positive to starboard |
| `tow_height` | m above the keel where the tow or thrust force acts, for the trim estimate; `null` = at the height of the CG |
| `gz_max_deg`, `gz_step_deg`, `hydrostatic_curves` | range and step of the righting-arm curve; the hydrostatic curves on or off |

The values are fixed to the ship: LCG from the midship of the level hull, KG above its keel; a
modelled trim or heel moves them with the hull. With a modelled heel or drift (full domain) the
stability values are those of the hull at its trim only, re-floated at the same displacement. The
demo project sets `kg: 0.100` as an example for a ballasted Wigley model: set your model's value. A
new project, or a different hull loaded into a project, starts with the CG unknown. The block coefficient C_B, the centre of buoyancy (LCB, KB) and the metacentric radii were
already in the hydrostatics; with the CG the stages add:

- **Hydro stage**: GM_T and GM_L, MCT 1 cm with GM_L, the trim and heel the CG takes at rest (a
  warning when they differ from the attitude the CFD models), the **righting-arm curve GZ(φ)** at
  fixed trim from the closed hull (maximum, angle of vanishing stability, area under the curve to
  30° and 40°, deck-edge immersion; the slope at 1° is checked against KM − KG; without a KG the
  cross curve KN with its maximum and the deck-edge immersion), and the
  **hydrostatic curves** from 35 % to 135 % of the draught (`hydro/stability_gz.png`,
  `hydro/hydrostatic_curves.png`, `stability` in `hull_params.json`).
- **Solve stage**: the pitch-moment monitor `cm_pitch` is taken about the CG; a full domain also
  monitors the side force and the roll and yaw moments about the CG.
- **Post stage**: the forces and moments of the whole ship about the CG (without a KG, about the LCG
  on the still waterline, the point the solver's monitor uses), the still-water load integrated over
  the CFD hull faces and the tow force's moment shown separately, and the **sinkage and trim the
  hull would take if free**:
  the heave of the LCF from ρgA_WP, the pitch from the moment about the LCF over ρg∇GM_L, heave and
  pitch coupled through the CG; sinkage at midship, the LCF, the FP and the AP; with a full domain
  also the heel. These are in `resistance_results.json` (`stability`, `moments_cg`,
  `attitude_estimate`) and in the reports, whose GZ chart has a heel slider that heels the midship
  section with B, G and the righting arm. The GUI's *Results* page shows the same values and the
righting-arm figure in the card *Centre of gravity, stability and moments*.

The CG is not part of the configuration fingerprint, so changing it needs no new mesh: the post
stage recomputes the stability values when the CG differs from the hydro stage's. The trim of a
captive-run estimate depends on where the tow force acts: for the converged Wigley at Fn 0.267 it is
0.006° bow down with the tow through the CG (KG 0.100 m) and 0.018° with the tow on the still
waterline; the sinkage, 5.6 mm, does not depend on it.

## What comes out

`hydro/hull_params.json` and `hydro/hydrostatics.md` hold the NAPA-HYD style
table (T, DISP, VOLM, LCB, KB, LCF, AWP, WSA, BMT, BML, KMT, KML, TPC, MCT,
CB, CP, CM, CWP, LWL, BWL, freeboard), the speed numbers, the Holtrop-Mennen
baseline and the "water baseline adjustment" (the rigid transform applied to
the CAD so that the free surface is z = 0 and midship x = 0). `geometry/`
holds the exported domain and `geometry_manifest.json` (named selections,
bodies, log). `mesh/` holds `<project>_hull.msh.h5` and the mesh manifest.
`solver/` holds the set-up case, the final case+data, the autosaves and
`coefficients.out` (C_d, C_f, drag force, vertical-force and pitch-moment
coefficients, hull y+ mean / max / min per iteration). `post/` holds
`resistance_report.md`, `resistance_results.json`, `wave_profile_hull.csv`,
`free_surface_elevation.csv`, `convergence_cd_cf.png`, `wave_profile_hull.png`,
`wave_pattern.png`, `yplus_histogram.png`, `hull_yplus.vtp`, `nominal_wake.png`,
`nominal_wake_*.csv`, `propeller_disk_wake.vtp`, `surfaces_3d.npz`,
`hull_fields.vtp`, `free_surface.vtp`, the views on the geometry in `views/`,
`stability_gz.png`, `hydrostatic_curves.png`, `forces_history.png`, `attitude_history.png|csv`,
`free_surface_profile.png`, the `convergence`, `stability`,
`moments_cg` and `attitude_estimate` blocks in the results JSON and, when Fluent can render, the workshop-style z-coordinate contour picture
and the mesh pictures `mesh_hull_surface.png`, `mesh_midplane_cut.png`,
`mesh_midship_cut.png`, `mesh_free_surface_cut.png`. `sweep/` and `refine/` hold
the study aggregates, `sequence/` the coarser meshes of a mesh sequence and its table and history, `checks/` the set-up checks, `report/` the PDF, the HTML
report, the PowerPoint deck and `report/data/` with the CSV / JSON of every chart; `hydro/hydrostatics.png` the
hull as it floats; `progress.json` at
the top is the live state of the last run.

For the workshop case the numbers to expect are C_d = 0.00488 and
C_f = 0.00371 on a half-hull wetted area of 0.6758 m² (the hydrostatics stage
reproduces that area to 0.01 %), with a bow-wave crest of about +0.038 m and a
trough of −0.019 m on the hull. All coefficients are referenced to the static
wetted surface of the hydrostatics (the ITTC convention, the same area Holtrop
uses); the dynamic wetted area of the converged solution
is reported next to them. The vertical force Fluent reports on the captive hull
contains the hydrostatic buoyancy (ρgV of the modelled hull), so the moments about
the CG and the sinkage (positive down) and trim (bow-down positive) of the free hull
are computed without it (section *Centre of gravity, stability and moments*).

## How the workshop PDF was turned into code

`docs/workshop_settings_extracted.md` lists every value from the 44 slides and
the script line that reproduces it. Three findings from the scrutiny are worth
knowing before a demo. The Reynolds number quoted on slide 25 (4.4075 × 10⁶)
does not match the water viscosity set on slide 10 (8.889 × 10⁻⁴ Pa·s gives
4.91 × 10⁶), so the ITTC-57 reference C_f is 0.00341 with the panel values rather
than 0.00348; the suite always computes Re from the material values it actually
sets. The prism stack on the free surface (1 mm × 25 × 1.05 = 47.7 mm per side)
is 0.44 of the bow stagnation rise V²/2g, which is the reason the interface
stays inside the fine band; the suite keeps that ratio when the speed changes.
Finally, `midplane_finer` is a separate face on the symmetry plane next to the
hull that the workshop created in Discovery; the geometry stage re-creates it by
imprinting a line on the symmetry plane at the BOI height, and falls back to a
single midplane face if the imprint is refused.

## Where this sits in the WDB scope and how it maps to NAPA

WDB's PSI group asked for a functional-design tool running on their Fluent and
Mechanical licences, starting with still-water drag/wake and powering. This
package is the still-water resistance module: it takes a hull from the design
office, produces the hydrostatics a naval architect expects, the CFD resistance
split and the empirical cross-check, and leaves the wake field in the Fluent
case for the propeller module that follows.

NAPA's SH (Ship Hydrodynamics / Powering) task does the empirical side with
Holtrop-Mennen 1984 as the default statistical method, its HYD task produces
the hydrostatic table, and its CFD manager exports the hull surface (STL/panel
model) and reads optimum floating position and trim curves back from an
external solver. The table shows the correspondence.

| NAPA | hullres |
|---|---|
| HYD task: T, DISP, VOLM, LCB, KB, LCF, WLA, WSA, KMT, KML, TPC, MCT, CB/CP/CM/CWP | `hydrostatics.hydrostatics_at`, same quantity names in `hydrostatics.md` |
| Hull-form export (STL, IGES/STEP) to external CFD | `hull.file` (STEP/IGES) + `tessellate_cad_to_stl` |
| SH task: Holtrop 1984 resistance and powering | `naval_arch.holtrop_resistance` (form factor, wave, bulb, transom, correlation allowance, 1984 wave term) |
| ITTC-57 friction line, ITTC-78 model–ship extrapolation | `naval_arch.ittc57_cf`, `naval_arch.ittc78_extrapolate` |
| CFD manager: resistance, sinkage/trim (optimum floating position) | captive CFD: R_T, C_T/C_F/C_P/C_R/C_W, vertical force and pitch moment with linear sinkage/trim estimates; free sinkage and trim are quasi-static, the hull moved between the meshes of a mesh sequence (a transient six-DOF solve is not planned) |
| Reference-project corrections | not implemented — the natural place is a correction factor on C_R in `post_pyfluent` |

## The PyAnsys libraries this uses, and why these APIs

PyFluent (`ansys-fluent-core`, stable 0.39–0.43 at the time of writing,
documented against Fluent 2026 R1) exposes three programming styles. The
meshing stage uses the classic `workflow.TaskObject[...]` interface with the
journal argument names (`BOIControlName`, `BlLabelList`, `FaceScope.GrowOn`,
`CFDSurfaceMeshControls.MinSize`, …) because that interface is identical from
2022 R2 to 2026 R1 and matches what Fluent records in its own Python journals;
the newer `meshing.watertight()` / `WatertightMeshing` object API renames tasks
between releases (`add_local_sizing` → `add_local_sizing_wtm`,
`create_volume_mesh` → `create_volume_mesh_wtm`) and was avoided for
portability. The solver stage uses the settings API (`solver.settings.setup…`,
`solution…`, `results…`) with the exact attribute names of the 2026 R1
generated classes, every optional setting wrapped so that a missing attribute on
an older release is logged, not fatal; phase-specific boundary conditions go
through `phase["mixture"]` as in the PyFluent cavitation example. Post-processing
uses the field-data API (`SurfaceFieldDataRequest`, `SurfaceDataType.Vertices`)
to pull iso-surface vertices into NumPy, the reduction API
(`solver.fields.reduction.pressure_force/viscous_force`) for the
pressure/viscous split, report definitions for the workshop monitors, named
expressions (`get_value()`), and the Fluent graphics objects for the contour
picture; PyFluent-Visualization (`Contour`, `GraphicsWindow`) is used when
installed. The idioms follow the current PyFluent cheat sheet
(`pyfluent.Solver.from_install()`, `from ansys.fluent.core.solver import *`,
`VariableCatalog`), which also works with the paths used here.

PyAnsys Geometry (`ansys-geometry-core`) drives Ansys Geometry Service,
Discovery or SpaceClaim through one `Modeler`: `open_file` for the hull,
`Body.rotate/translate/scale/mirror` for the baseline adjustment,
`GeometryCommands.split_body(plane=…)` to cut a full hull (25 R2+, boolean
fallback otherwise), `Sketch.box` + `Component.extrude_sketch` for the fluid
and BOI blocks, `Body.subtract` for the hull, `Body.imprint_curves` for
`midplane_finer`, `Design.create_named_selection` for the Fluent labels,
`Component.set_shared_topology(SHARETYPE_SHARE)` so that the free-surface face
is shared by the air and water bodies, and `export_to_scdocx/pmdb/fmd`.
`PrepareTools.create_box_enclosure` (26 R1+) could replace the sketch
extrusions but was not used so the script also runs on 2024 R2 backends.

PyPrimeMesh (`ansys-meshing-prime`) is the other PyAnsys meshing route
(`prime.lucid.Mesh`, `surface_mesh`, `volume_mesh(prism_layers=…)`); it was not
used because the workshop's free-surface prism band grows on an *internal*
face shared by two fluid regions, which the Fluent Meshing watertight workflow
handles directly.

## Compatibility and what was verified

`python tools/validate_api_paths.py` checks every settings path and meshing
argument against the generated classes of the installed PyFluent, without a
Fluent licence. With `ansys-fluent-core 0.42.2`: Fluent 2026 R1 — all 164
solver paths (including `p_v_controls`, `single_valued_expression`, `turbulence_damping`,
`numerical_beach`, `run_calculation.interrupt`, `file.interpolate`, `report_definitions.volume`,
`results.graphics.{mesh,pathline}`, `phase[m].sources`, the y+ surface reports, the propeller
plane surface, and the predefined VOF adaption settings) and all meshing arguments present; 2025 R2 —
163 of 164 present (the predefined VOF adaption criterion is a 2026 R1 addition; on older releases the solver logs that interface adaption is
unavailable and runs without it), and 2025 R1 — 160 of 164 present, with the release-specific spellings
(`multiphase.model` vs `multiphase.models`, outlet `pressure_spec_method`,
`flat_init`, `file.auto_save`) handled by the fallbacks in
`solver_pyfluent.py`; 2024 R2 — meshing fine, but the VOF options are not in
that release's settings API, so the solver stage stops with a message (a TUI
journal would be needed there).

**v0.20 hardening and concurrency capabilities:**
- **OS process-tree safety and session registry:** spawned parallel workers are bound to a Win32 Job Object (`KILL_ON_JOB_CLOSE | BREAKAWAY_OK`), POSIX process groups escalate `SIGTERM` → `SIGKILL`, and `progress.py` tracks and terminates both PyFluent sessions and PyAnsys Geometry `Modeler` backends cleanly.
- **Instant scoped MPI cleanup:** `fluent_mpi.sweep` inspects transcripts strictly inside the target run folder, returns immediately (`0.0 s` wait) when transcripts completed normally or when no matching PIDs remain (even while unrelated Fluent sessions run elsewhere on the workstation), and supports forced hung-node cleanup (`include_hung_nodes=True`) plus `/proc` and `ps` on POSIX.
- **Concurrent persistence:** `rundb.py` runs SQLite in `WAL` mode with `busy_timeout`, lock retries, read-only `write=False` safety and strict `try/finally` handle closure; `runqueue.py` tracks owner PID liveness before marking running jobs interrupted; state and template files write atomically via PID+thread-unique `.tmp` files with `PermissionError` backoff.
- **Studies, trial hulls and test suite:** study designs overriding draught or displacement preserve implied `draft_ap`/`draft_fp` trim, design fingerprints ignore CPU core counts and post-only CG changes, `make_trial_hulls.py` generates `BRepCheck_Analyzer`-verified whole and half STEP hulls including a bulbous-bow `cargo_bulb` form, and the automated suite covers 480+ tests (`pytest`, with session-level CAD tessellation and mesh-load caching).

**Run live on a workstation with Ansys 2026 R1** (Windows 11, 24 cores,
PyFluent 0.42.2, PyAnsys Geometry 0.18.4; the full account is in
`AUDIT_REPORT.md`): the complete pipeline on the Wigley demo from the
hydrostatics to the PDF report, `hullres-run config.yaml --iterations 60`.
Geometry Service built and exported the domain in 10 s; Fluent Meshing produced
1 158 422 poly-hexcore cells (minimum orthogonal quality 0.18) in 2.5 min on
8 processes; the solver set-up was checked step by step in the Fluent session
(steady after the VOF model, valid named expressions, `cf_friction` report,
pseudo-time global time step, pressure/momentum relaxation 0.7/0.3, energy
frozen, open-channel inlet/outlet, wetted area of the initialised field
0.67569 m² against 0.67571 m² from the hydrostatics, vertical force at rest
373.4 N against ρgV/2 = 372.3 N); 60 iterations took 6.9 s each on
16 processes; the post stage produced the forces, the y+ report (area-weighted
mean 50.5 on the wetted hull for a target of 50 — 99 % of the wetted area
inside 25–100, so the prism-layer calculator does what it promises), the hull
wave profile (bow crest +0.040 m against +0.038 m in the workshop), the
mirrored Kelvin pattern, the nominal wake and the PDF.
A converged resistance needs the configured 3000 iterations (about six hours
on that machine); after 60 the drag coefficient was still falling. A
3000-iteration run of the same case gave, at iteration 300, C_T 0.00532
(+9 % against the workshop's C_d 0.00488) and C_F 0.00356 (−4 % against
0.00371), with neither convergence mark reached (continuity residual 4.6e-2,
C_d spread 32 % over the last 200 iterations); its saved state at iteration
2000 was post-processed in full with the 0.5.0 code (`AUDIT_REPORT.md`
section 9.5).

Also executed: the hydrostatics on the generated Wigley hull against the
analytical values (∇ = 4/9 LBT, CB = 0.444, KB = 5T/8, BM_T from the exact
waterplane inertia) and against the workshop's wetted area; Holtrop-Mennen on a
container-ship case and on the Wigley model (C_T 0.00468 without correlation
allowance vs 0.00488 CFD); the three Ansys stages with mock sessions
(`tests/test_smoke_mock_sessions.py`); the prism-layer calculator, GCI, wake
integration, sweep sizing, full-domain parameters, refinement scaling,
set-up checks, run database, PDF build, the
command-line path handling and the regression tests of the audit; the progress
parser on real 2026 R1 transcript lines, the convergence marks and every stop
policy, the block-wise solve with save / discard / converged stops, the HTML
report build and its exports, the views on the geometry, the stability and moment
values and the fixes of the reviews, the any-hull set-up, self-propulsion, twin screws, studies, healing, concurrency and the GUI changes through 0.20 (484 tests in `tests/`); the GUI scripted smoke test on a
real display (110 checks, including the progress card, the convergence pills, the
stop / terminate / run / project dialogs, the chart export, the centre-of-gravity card and the
threaded report build). Not run live: the
speed sweep and the refinement study (mock sessions only) and the full-domain
heel/drift geometry path.

**0.5.0 run live on the same workstation** (`AUDIT_REPORT.md` section 9): the post
and report stages on the finished 60-iteration case with a 4-process Fluent
session — the 3-D export of the hull (30 177 vertices, five fields), the free
surface (41 354 vertices, 79 212 triangles from the iso-surface connectivity) and
the propeller plane (7 704 points), the four Fluent mesh pictures, the convergence
assessment, the PDF and the 14 MB self-contained HTML report, which was opened in a
browser (3-D scene with the field dropdown, whole-ship / half / mesh buttons,
interactive charts with their download buttons, no console errors); and a GUI
probe with a real solve, the live progress card and a stop-and-save request
issued while Fluent iterated.

Things Fluent 2026 R1 does that the code now relies on (all found in the live
sessions): enabling VOF makes the solver transient until steady is re-asserted;
a phase volume fraction cannot appear in a named expression (the wetted area is
integrated from the face data instead); expression reports are
`single_valued_expression` objects; pressure/momentum relaxation sits in
`controls.p_v_controls`; the energy equation is called `temperature`;
`dynamic_adaption` is a command; the hull force contains the hydrostatic
buoyancy; Fluent Meshing's *Update Boundaries* needs the old label/type lists
to re-type a label; report files carry their header as `("Iteration" …)`; a
mesh written in mm is scaled to metres automatically when the solver reads it.

## Extending the demo

A full-scale frigate changes only the project file: sea-water density and
viscosity, speeds in knots, `mesh.scale_with_length` keeps the workshop ratios
and the prism-layer calculator keeps the hull y+ where it is wanted at the top
speed. Sinkage and trim can be iterated from the linear estimates in the report
(re-run the hydro stage with the new draft/trim). ITTC-78 extrapolation is
switched on in `post`. Appendages and a superstructure would enter as extra
bodies in the CAD and extra named selections. Free sinkage and trim are quasi-static (the mesh
sequence); a transient six-DOF solve and remote execution are not planned.

## Layout

```
run_hull_resistance.py           orchestrator CLI (stages hydro, check, geometry, mesh, solve, continue, post, sweep, refine, report; dry-run; state file)
config.yaml                      all inputs (workshop defaults) — the project file the GUI opens and saves
hullres/naval_arch.py            fluids, Fn/Re, ITTC-57, Holtrop-Mennen 1984, ITTC-78, prism-band helpers
hullres/hydrostatics.py          hull loading, half/full handling, attitude, waterline solve, NAPA-style hydrostatics, parametric set-up
hullres/yplus.py                 prism-layer calculator (target y+ -> first height at the sizing speed) and y+ statistics
hullres/sweep.py                 speed list, per-speed parameters, sweep run on one mesh, resistance curve
hullres/refine.py                coarse / medium / fine study, aggregation, convergence figure
hullres/gci.py                   Richardson extrapolation and grid-convergence index
hullres/wake.py                  propeller disk, nominal wake integration, polar figure, CSV, disk surface
hullres/checks.py                set-up checks: geometry, domain, BOIs, sizing, solver, propeller, sweep
hullres/rundb.py                 SQLite run database
hullres/progress.py              live progress (stage, iteration, ETA, residuals, monitors), transcript parser, progress.json, session interrupt / terminate
hullres/convergence.py           numerical and engineering convergence marks, stop policy, final assessment from the report file and transcript
hullres/report_pdf.py            Adriti-style PDF report (reportlab)
hullres/report_html.py           interactive HTML report (Plotly): 3-D CFD view, hover charts, mesh pictures, CSV/JSON export of every chart
hullres/report_pptx.py           PowerPoint deck of a run (python-pptx): conditions, key results, one picture per slide
hullres/hydro_figure.py          the hydrostatics picture of the hydro stage (B, F, M, G and the main values)
hullres/scene_words.py           the sentences that go with the tow-tank pictures in every report
hullres/sequencing.py            the mesh sequence: levels, the pose of the hull, the Newton step to free sinkage and trim, resume
hullres/studies.py               studies of several designs: speeds, a table of conditions or hull files on the run queue; table, curves, exports
hullres/propeller.py             open-water curves (table, Wageningen B-series), Hough-Ordway disk loading and its Fluent expressions, inflow, rpm loop, powering
hullres/powering.py              the self-propelled run: bare hull, then the body-force disk with the rpm loop between the solver's blocks
hullres/data/bseries.json        the Wageningen B-series coefficients and their sources
tools/probe_disk.py              asks a Fluent session what it offers for the disk's source terms (no iterations)
hullres/geometry_pygeometry.py   PyAnsys Geometry domain builder, half or full domain (+ CAD tessellation to STL)
hullres/meshing_pyfluent.py      PyFluent meshing-mode watertight workflow (free-surface and hull prism layers)
hullres/solver_pyfluent.py       PyFluent solver set-up and run (VOF open channel, advanced block, interface adaption, speed re-targeting),
                                 and continuing a solve from its saved state or its last autosave
hullres/runqueue.py              the run queue: copies of the set-up that run one after the other
hullres/meshview.py              the face zones of Fluent's HDF5 mesh file, for the mesh picture (no Fluent needed)
hullres/report_cover.py          the cover details both reports share (client, project number, revision, logo)
hullres/post_pyfluent.py         forces, coefficients, y+ report, nominal wake, free surface, figures, Markdown report
hullres/bois.py                  bodies of influence (box / cylinder / Kelvin wedge) shared by all stages and the GUI
hullres/boundaries.py            boundary roles, Fluent types, hull face groups
hullres/cad_tessellate.py        licence-free STEP -> STL (cadquery/OpenCascade) for the hydro stage
hullres_gui/                     PySide6 + PyVista desktop GUI (app, state, viewport, panels_quick/setup/run/study/extra, workers, dialogs, alerts, doctor, theme, widgets)
launch.bat / launch.sh           one-click start: uv sync (installs only what is missing) + hullres-gui
pyproject.toml / uv.lock         project metadata, extras (gui / ansys / cad / test) and the reproducible lock
tools/make_wheelhouse.bat        wheel download for air-gapped machines (launch.bat --offline)
tools/make_wigley_hull.py        demo hull generator (STL + STEP, STEP exported in mm)
tools/validate_api_paths.py      API-name validation against the installed PyFluent
tests/                           analytical hydrostatics tests, mock-session smoke tests, feature tests, headless GUI test
docs/gui_technology_recommendation.md   why PySide6 + PyVista (+ uv), alternatives, install/connect, licences
docs/workshop_settings_extracted.md   slide-by-slide extraction of the Ansys workshop
examples/wigley/                 generated Wigley hull files
```

References: Ansys Fluent Multiphase Workshop "Free Surface Flow Around a Wigley
Hull" (2023 R2); Sarda, O. P., *Turbulent Flows Past Ship Hulls*, PhD, Univ. of
Iowa 1986; Kajitani, H. et al., *The summary of the cooperative experiment on
Wigley parabolic model in Japan*, 2nd DTNSRDC Workshop on Ship Wave-Resistance
Computations (1983); Celik, I. B. et al.,
*Procedure for estimation and reporting of uncertainty due to discretization in
CFD applications*, ASME J. Fluids Eng. 130 (2008); ITTC 1957 (Madrid)
correlation line; Holtrop, J. & Mennen, G. G. J., *An approximate power
prediction method*, ISP 29 (1982); Holtrop, J., *A statistical re-analysis of
resistance and propulsion data*, ISP 31 (1984); ITTC Recommended Procedures
7.5-02-03-01.4 (1978 performance prediction) and 7.5-03-01-01 (uncertainty
analysis in CFD); PyFluent documentation (fluent.docs.pyansys.com, 2026 R1) and
cheat sheet; PyAnsys Geometry documentation (geometry.docs.pyansys.com); NAPA
SH/HYD manuals and release notes 2019.2–2022.2.
