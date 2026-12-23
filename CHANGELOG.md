no# Changelog

## 0.20.0 — full engineering audit, ITTC physics upgrades & GUI overhaul (25 November 2026)

### CFD & Hydrodynamics Process Upgrades (`WP-1`, `WP-2`, `WP-7`)
- **Free-surface turbulence damping & calm-water inlet turbulence** (`hullres/solver_pyfluent.py`, `config.yaml`): enabled Egorov interfacial turbulence damping (`visc.turbulence_damping`, default factor `10.0`) to suppress spurious free-surface eddy viscosity, switched default inlet turbulence to marine calm-water `Intensity and Viscosity Ratio` (`0.5 %`, $\mu_t/\mu = 2.0$), and switched air to incompressible `constant` density (`1.225 kg/m³`) with Energy disabled unless `ideal-gas` is requested.
- **ITTC 7.5-03-02-03 domain clearances & deck clearance fix** (`hullres/autosize.py`, `hullres/checks.py`, `config.yaml`): added `domain.preset: ittc | workshop` defaulting to deep-water ITTC clearances (`upstream 1.5 L`, `downstream 2.5 L`, `depth >= max(1.0 L, 6 T, 0.5 λ)`, `air >= max(0.5 L, z_deck + 2 T)`), eliminated the 3-cell slip-lid Venturi nozzle / tall-deck truncation bug, lowered finite-depth check threshold from $Fn_h < 0.60$ to $Fn_h < 0.30$, added `boi_propeller` for pointed/cruiser stern apertures, and configured translational moving-wall velocity `[V, 0, 0]` on towing-tank `"wall"` boundaries.
- **Direct numerical beach setup & sweep state isolation** (`hullres/solver_pyfluent.py`): configured `beach_fs_level`, `beach_bottom_level`, and `End and Start Points` directly without `beach_inlet_bndr` locking out the beach length in Fluent 2026 R1; updated the beach per speed in `retarget_speed()` while resetting `time_step_size_scale_factor` and clearing per-speed `divergence_retries`/`stopped` flags.
- **Water-only hull force split, vectorized post & ASME/ITTC GCI** (`hullres/post_pyfluent.py`, `hullres/gci.py`, `hullres/refine.py`, `hullres/yplus.py`): separated $\alpha_{\text{water}}$-weighted hydrodynamic forces from above-water air drag (preventing double-counting in `ittc78_extrapolate`), hardened `parse_report_file` and `period_mean_coefficients`, vectorized polygon geometry/triangulation and cached gRPC surface fetches, enforced low-sweep-speed $y^+ \ge 30$ floor, and brought `gci.py`/`refine.py` into full compliance with ITTC 7.5-03-01-01 / ASME V&V 20 (`f_ext = None` on divergent/oscillatory grids, oscillatory $U_G = 0.5(S_{\max}-S_{\min})$, $p \ge 0.5$ floor, $F_s = 3.0$ on 2-grid/clamped-$p$, locked `yplus_factor = 1.0`).
- **CAD double-scaling fix & transient 2-DOF DFBI motion** (`hullres/geometry_pygeometry.py`, `hullres/motion_dfbi.py`, `hullres/sweep.py`): fixed the $1/\lambda^2$ double model-scaling bug in `tessellate_cad_to_stl` and restored `_compare_hull_boxes` verification; added `solver.motion: captive | quasi_static | dfbi_2dof` supporting transient URANS + Fluent Six-DOF heave/pitch motion and `sweep.free_motion`.

### Naval Architecture, IMO Stability, Propulsion & Reporting (`WP-1`, `WP-3`)
- **Full-scale powering & AST safety** (`hullres/propeller.py`, `hullres/openwater.py`, `hullres/propdesign.py`, `hullres/sternroom.py`, `config.yaml`): fixed `ship_powering()` and `openwater.py` to use resized `p["D"]` and redesigned `p["disk_propeller"]`, set `behind_diameter_factor: null` (`0.95` single / `0.97` twin), applied full-scale B-series Reynolds correction in `propdesign.py`, blocked single-screw working disks in `half` domains, excluded the hub circle in `sternroom.disk_inside`, clamped `advance_speed`, and replaced `eval()` with a safe `ast` evaluator.
- **Hydrostatics, IMO 2008 IS Code & scaling formulas** (`hullres/hydrostatics.py`, `hullres/stability.py`, `hullres/naval_arch.py`, `hullres/tank.py`): required `body_count == 1` in `make_full_hull()` (preventing half-hull centreplane cap `WSA` inflation), tightened `is_cap` and auto-capped open planar decks, tracked trimmed midship/perpendicular draughts, defaulted model-scale Holtrop `include_correlation_allowance` to `False`, guarded all Holtrop singularities, added Holtrop 1984 `1+k`, Prohaska regression, ITTC 2021 Townsin roughness, Schuster/Scott/Tamura tank blockage, 2D free-to-trim $GZ(\phi)$, $\phi_v$ area clamping, and all 6 IMO MSC.267(85) criteria at ship scale.
- **Report XML/XSS hardening & portability** (`hullres/report_pdf.py`, `hullres/report_html.py`, `hullres/report_pptx.py`, `hullres/study_report.py`, `hullres/report_cover.py`): escaped `&`, `<`, `>` in ReportLab `Paragraph` inputs and `<script>` JSON / HTML captions, added the missing PDF sweep `"Verdict"` column, paginated long PPTX tables, and resolved portable figure paths across moved folders.

### Frontend GUI, Concurrency, Packaging & QA (`WP-4`, `WP-5`, `WP-6`, `WP-7`)
- **GUI state integrity, visuals, High-DPI & full modular subpackage architecture** (`hullres_gui/*`): fixed relative-hull project reopen wiping draft/CG/BOIs/propeller, protected `ROOT/config.yaml` via `hullres/data/default_config.yaml` and `Save As…` routing, eliminated the `÷ √λ` speed-shrinking loop between `Tow tank` and `Waterline`, routed `RUN ALL` through `default_stages()`, generated custom QSS chevron icons, fixed `#danger:disabled` and run-control states, added centralized VTK scalar-bar slot management + `clear_all()` + 3D `"BOW · FLOW (+X) →"` cue + page-gated waterline dragging, unified multi-solid STEP sewing in `cad.py`, made `Nav` scrollable/collapsible for `1280×720` High-DPI displays, moved heavy checks/reports onto cancellable background `QThread`s, and refactored all monolithic GUI modules (`app.py`, `state.py`, `viewport.py`, `panels_*.py`, `help_items.py`) into focused subpackages (`state/`, `panels/`, `panels/results/`, `help_data/`, `scene/`, `window/`) with full backwards-compatible facades.
- **OS process safety, SQLite WAL, packaging & `trial_hulls`** (`hullres/progress.py`, `hullres/parallel.py`, `hullres/fluent_mpi.py`, `hullres/rundb.py`, `hullres/runqueue.py`, `pyproject.toml`, `requirements.txt`, `trial_hulls/make_trial_hulls.py`): added Win32 Job Objects, Geometry `modeler` session registration, zero-hang scoped `fluent_mpi.sweep`, inter-stage CLI/parallel `stop.request` (`"stage"` mode), SQLite WAL + read-only `connect(write=False)` + PID-checked `RunQueue` + atomic `.tmp` writes, synced `h5py`/`python-pptx`/`XlsxWriter` dependencies, expanded `doctor.py` and `validate_api_paths.py` (`164/164` paths), generated 8 watertight whole/half trial STEP hulls (including `cargo_bulb`), and added session-cached `tests/conftest.py`.

## 0.19.0 — the pending items (14 November 2026)

What was still open after 0.18.0, done in order. The offline part is below; what the live runs found is added at the
end of this section as they finish.

### Added

- **The flow in the 3-D view** (the Results page's *Flow around the hull* card): *streamlines in the 3-D view* draws
  the flow field's streamlines round the hull, coloured by u/V; *this plane's arrows in the 3-D view* draws the in-plane
  flow of a transverse section or the propeller plane as arrows at the plane's place. Leaving the page clears both.
- **Two hull maps and a bottom view** (`hullres/hull_maps.py`), among the CFD views and in the reports:
  - *girth Cp*: the pressure coefficient round the girth of transverse sections, from the keel to the waterline;
  - *separation map*: where the wall shear turns against the flow (side and bottom), and how much of the wetted
    surface that is;
  - *hull bottom*: the pressure on the hull seen from below, for flat-bottomed hulls.
- **Scenes rendered by Fluent itself** in the post stage (`post.fluent_scenes`, on by default): the pressure
  coefficient and the wall shear on the hull, the axial velocity on the centre plane and at the propeller plane, and
  pathlines from a rake ahead of the bow, saved to post/views/ and shown with the other views.
- **The wave profile of each side** in a full domain: both sides' profiles in the free-surface figure, their own CSV
  files, and how far they differ (the largest and the rms difference, and where).
- **The hull as understood** (`hullres/hull_figure.py`, hydro/hull_as_understood.png, first figure of the reports'
  hull section): the profile, the waterplane and the body plan with what the tool found marked on them: the ends of
  the waterline, the keel and the still waterline, the stern (a transom and its immersed part), a bulb, the parallel
  middle body, the flat bottom, twin skegs and the propeller disks. A wrong reading shows here before any run.
- **Healing of the hull** (`hullcheck.repair`, `hydrostatics.make_full_hull`, `cad_tessellate`):
  - points a rounding step apart are merged, and fins of zero thickness (two faces on the same points, back to back,
    where the two sides of a hull touch) dropped;
  - a whole hull, symmetric about the centre plane, whose sides touch (a pinch at a pointed stern) is rebuilt from its
    starboard half, as a half file is;
  - a STEP whose faces are not sewn (small gaps between them) is sewn with OpenCascade's sewing and shape fixing, at
    gaps from 1e-5 to 1e-3 of its size, and meshed again;
  - **the whole cruiser-stern trial hull now loads**: its one edge of four faces at the foot of the stern made the
    hydro stage stop; it comes out closed and manifold with the volume of its half file mirrored (to 0.1 %).
- **A numerical beach** before the outlet (`solver.numerical_beach`, on by default): Fluent's numerical beach on every
  fluid zone, over the last part of the domain: two Kelvin wavelengths (2π V²/g at the speed the mesh is sized for)
  but at most half the water between the stern and the outlet, so the stern wave and the near wake are never damped;
  none, with the reason, when less than half a wavelength fits. It damps the vertical velocity relative to the inflow
  (*One Dimensional*), so the current is not slowed. The setting names are those of PyFluent's 2026 R1 schema
  (`cell_zone_conditions.fluid[z].multiphase.numerical_beach`, `beach_*`). A switch and the length on the Mesh page;
  the reports' set-up table says where the beach went.
- **Iteration budgets in passes of the water** (`hullres/budget.py`): Fluent's automatic pseudo time step estimated
  from its documented rule (the smaller of L_s/U and √(L_s/g), times the time-scale factor). At model scale gravity
  sets it, so a slower speed needs more iterations for the water to pass the hull as often. A sweep now gives each
  slower speed that many more iterations, up to twice the budget (`sweep.scale_iterations_with_speed`,
  `sweep.max_iteration_factor`); the convergence policy still ends a point early. The checks say how many times the
  water passes the hull in the iterations set (an estimate).
- **Twin skegs** (`features.find_skegs`):
  - found on the hull: at stations over the aft 45 % of the waterline, the section's bottom lowest off the centre
    plane, at least 0.15 T deeper than at the centre plane, with a tunnel between; at three stations or more;
  - with two propellers, each goes **on its skeg's line, behind the skeg's end** (the shaft coming out of the skeg);
  - the ship's wake is then **scaled as for a single screw automatically** (`powering.twin_wake_scaling: null`, the
    new default; the procedure's advice for a twin skeg); open shafts keep w_TS = w_TM; true / false force either;
  - a **twin-skeg trial hull** (`trial_hulls/twin_skeg.stl`, made by `make_twin_skeg_stl.py` from the form in
    `make_trial_hulls.py`), in the design matrix with the other hulls.

### Added — the propeller the working disk carries, chosen by the program

You choose at the start (Tow tank page, *Propeller for the disk*; `powering.propeller_update`):

- **As given**: the open-water curve and diameter of the configuration, as before 0.19.0 (also what a configuration
  without the key keeps).
- **Designed before the run**: the program designs it from Holtrop and Mennen's estimate of the resistance, w and t.
  Until now the pipeline had no such step: the curve was an input, and the twin runs of 13 November had theirs designed
  by a set-up script.
- **Redesigned after the bare hull** (the default): from the bare hull's CFD resistance, extrapolated to the ship
  (ITTC-78), with Holtrop's w and t, before the disk is switched on. No extra Fluent time.
- **A second pass**: then the self-propelled phase once more with the propeller recommended from the CFD resistance and
  the CFD's own w and t, on the same mesh and from the flow of the first pass; the bare hull is not solved again. It ends
  when the recommendation changes by less than 1 % (pitch ratio, diameter, power) or after `powering.max_passes` (2, at
  most 3). Each pass's point is kept (`post/powering_pass<k>.json`).

The diameter:

- Every option but *as given* builds the mesh around the **largest disk that fits the stern**; the design may choose any
  diameter up to it, on the same shaft centre (every clearance only grows). The disk's thickness stays that of the
  mesh's disk, so a smaller disk keeps its three cells across; its inflow plane moves with it, and the bare hull's
  wake over the resized disk is read at the disk plane.
- **A shaft speed given** (`propeller_design.shaft_rpm`, the ship's): the best diameter at it (0.95 / 0.97 of the
  open-water optimum), at most the largest that fits.
- **No shaft speed**: the **diameter rule** (`propeller_design.diameter_rule`): *efficiency* (the default), the smallest
  diameter whose best eta_D is within `diameter_tolerance` (1 %) of the best over every diameter that fits; or
  *largest*, as before. The shaft speed the design recommends is given as a **note**, for the ship and the model (√λ
  faster): in the set-up checks, the run's log, the Results page and the reports.
- **Below 0.6 of the mesh's disk** (`powering.same_mesh_floor`): a new mesh (`hullres/remesh.py`). The first mesh's
  bare-hull solution is written for interpolation; the hydrostatics, the domain and the mesh are made again in
  `<run>/remesh/` around the chosen disk; the solution is interpolated onto it and settles for 200 iterations without
  the disk (`powering.settle_iterations`); the first mesh's resistance and F_D are kept; then the self-propelled phase.
  The run's `post/powering.json` says where its point was computed.

What else follows: the set-up checks name the option, the diameter rule and the mesh's limits, with the pre-run
estimate and its shaft speed; a continuation and the recompute tool use the curve and diameter the disk carried
(`powering.disk_curve`); the reports' propulsion chapter has *How the propeller was chosen* (each design, the diameter's
reason, the shaft-speed note, the mesh, the passes); the design matrix checks the choice in every cell and has a
full-scale pass (`--full-scale`). Not run in Fluent yet: the resized disk, the second pass and the new mesh.

### Added — theory and CFD side by side

- **Every theoretical result beside its CFD value** (`hullres/theory.py`; post/theory.json, written with the reports;
  a chapter *Theory and CFD side by side* in the PDF, HTML and PowerPoint reports; a card of the same name on the
  Results page, with a group selector). The groups:
  - **resistance at the model's speed**: Holtrop and Mennen's R_T, C_T and P_E against the CFD; the flat-plate R_F
    against the CFD's shear; the form factor and which one the extrapolation used; the residuary resistance
    (R_W + R_TR + R_B + R_APP) against (C_T − (1 + k) C_F) ½ ρ V² S with the same 1 + k; everything but the
    flat-plate friction against the pressure force (with the note that the two splits differ); Holtrop's validity;
  - **friction**: the ITTC-57 line against the CFD's C_F;
  - **from the model to the ship**: ITTC-78 term by term, and Holtrop's ship R_TS and P_E beside the extrapolation's;
  - **waves**: Kelvin's transverse wavelength 2π V²/g against the wavelength of the sine that fits the centre-line
    cut behind the stern best (least squares; the search window follows the theory, the answer does not); the Kelvin
    angle; the bow-wave head V²/2g against the highest water on the hull; the transom's expected regime against its
    wetted height; the depth Froude number;
  - **boundary layer and wall**: the flat-plate thickness against the CFD's δ99 at the flow field's stations; the first
    cell height; the y+ target against the measured mean;
  - **the set-up's estimates**: the cell count against the mesh, the passes of the water and the pseudo time step
    against what the run did, the blockage;
  - **propulsion**: Holtrop's w, t, η_R and η_H against the self-propulsion point; the nominal wake; momentum theory
    (thrust loading, the actuator disk's ideal efficiency against η_0, the induced velocity at the disk and at the
    inflow plane); the design made before the run against the ship's rpm and power, when there is one;
  - **hydrostatics and stability**, and a **speed sweep** (Holtrop at every speed) when the run has one.
  A group that cannot be made says why; the others stay. On the twin rerun: R_T 3.6 % below Holtrop, the residuary
  10 % below, the wavelength 3.8 % below Kelvin's, R_TS 1.8 % below Holtrop's ship estimate, w and t far below Holtrop's
  twin-screw formulas (the point of computing them).
- **For any hull and any size**: the tables word themselves for the hull as run (no "model" where it is a ship); the
  CFD of a smooth hull is compared with Holtrop's total less the correlation allowance, which has its own row; lengths
  go to mm or m by size; a drag that is zero or negative says the run diverged. The design matrix
  (`tools/validate_designs.py`) checks the tables in every cell: six hull shapes (Wigley, transom, cruiser stern, full
  cargo, fast transom, twin skeg), single and twin, at model scale (λ 25) and at full scale, on a CFD result made equal
  to the theory: every like-with-like row must read "the same", nothing may be missing, the ITTC-78 group must appear
  exactly when a model is extrapolated. All 24 cells pass.
- **The domain behind the stern is long enough to measure the waves** (`domain.wave_window_wavelengths`, 1.6): the
  wavelength is fitted over at least 1.5 undamped waves from 0.25 L behind the stern, and with the numerical beach on
  the old 1 L behind the stern left that only for slow hulls (0.5 to 1.0 wave for the others). With the beach on, the
  domain now holds 1.6 wavelengths of undamped water from 0.25 L behind the stern, then the beach (`autosize.
  behind_for_wave_window`; never shorter than `domain.downstream_L`; 0 switches it off). Cost on the hull matrix (the
  set-up's cell estimate): full cargo (Fn 0.18) none, twin skeg (Fn 0.20) +5 %, Wigley, transom and cruiser stern
  (Fn 0.26-0.27) +24 to +30 %, fast transom (Fn 0.40) +54 to +64 % (its domain behind the stern goes from 1.5 L to 3.7 L).

### Removed — validation

- **Validation against experiments is no longer part of the tool**: the built-in cases (`hullres/validation.py`: the
  Wigley cooperative experiment, KCS and DTMB 5415), the Validation page, the Results page's validation card, the
  comparison in the post stage, the set-up checks about a case, the experiment curve over the sweep, the measured wave
  profile over the hull's (`post.experimental_wave_profile`), the reports' validation sections, the run database's
  validation columns (an older database keeps them, unused) and the `validation` block of the configuration (an
  older project's block is ignored and left out when the project is saved). The Wigley stays as an example hull. A run
  is judged by the theory beside it, its convergence marks and, where wanted, a mesh refinement study.

### Fixed

- **Holtrop's curves left out the transom and the bulb** outside the set-up: the sweep's per-speed Holtrop values, the
  sweep figure, the HTML report's sweep chart and the GUI's Holtrop range built Holtrop's input without the immersed
  transom area and the bulb, so a transom hull's curve lacked R_TR (3.9 N of 22.2 N on the twin hull) and its R_W was
  off. One input now (`naval_arch.holtrop_input`: the hydrostatics, the transom and bulb found on the hull, the
  configuration, a scale), and the sweep gives the set-up's value at the design speed exactly.
- The Results page's form-factor row says which 1 + k the run used (*(1+k) used (Holtrop)* or *(given)*), not always
  "Holtrop"; the sweep table has Holtrop's R_T beside the CFD's.
- **The numerical beach in 2026 R1** goes on the mixture phase of each zone (`phase["mixture"].multiphase`); the
  zone's own multiphase group is inactive in a VOF case, which stopped the beach in the first live run of 0.19.0.
- **The scripted GUI run's native heap abort (0xC0000374)**, open since 0.7.0. Found: with PyVista 0.49 and VTK 9.6,
  a surface built without a copy from a temporary NumPy view of another surface's points, when those points wrap a
  NumPy array (`pv.PolyData(np.asarray(other.points))`), damages the heap, and the next VTK allocation of that size
  stops the process. Bisected with heap sweeps to `post_pyfluent._write_vtp`, then reproduced in a short script
  (4 aborts in 4 runs; none with a copy). Every surface the program builds now takes its own copy (`deep=True`, 18
  places). The GUI run: 6 of 6 clean (before: most runs aborted). A regression test runs the pattern in a child process.
- The solver's tick boxes *curvature correction*, *production limiter* and *warped-face gradient correction* now set
  the option both ways (each only switched one way before).
- The Boundaries page no longer offers velocity-inlet for the inflow (the solver sets up the open-channel inflow as a
  pressure inlet only).
- *Export CSV* on the Runs page writes the runs the filter *Show* shows, not the whole database.
- *Install missing* is enabled only when the environment checks found a missing package.
- The iteration count goes to `run_calculation.parameters.iter_count` (2026 R1; `run_calculation.iter_count` is an
  alias there).

### Fixed after the live runs (14-17 November 2026)

- **The numerical beach in 2026 R1** goes on each zone's mixture phase (the zone's own group is inactive in a VOF case).
  Fluent then takes the free-surface and bottom levels from the inflow and **sets the beach's length itself**: two of
  its own wavelengths before the outlet (1.19 m on the transom model, where two Kelvin wavelengths are 2.70 m). The
  length mode, the wave length, the number of wave lengths and given levels are all inactive through the settings
  interface, with or without an inlet, so the tool cannot change that length. The start and end points are still
  written for a release that takes them, and **the beach Fluent applies is read from the setup case file**
  (`solver_pyfluent.beach_from_case`, `x_start_effective` in the solver manifest; the set-up log says when it is
  shorter than asked). The theory tables' wave window ends where that beach really starts.
- **Fluent's pathline scene**: the number of steps is `pathline[name].option.step` in 2026 R1 (the `options` group is
  deprecated and has no step count).
- **No information box from Fluent's material database**: the water material is created in the case and given its
  density and viscosity, instead of being copied from Fluent's database. The copy made 2026 R1 open an information box
  ("Available material properties or methods have changed ... copied from database") even with its window hidden.
  Checked live on 16 November: no box in the self-propelled sweep's Fluent session (the first line of that text is
  still printed in the log when the two-phase model is switched on). The database copy is only the fallback
  (`solver_pyfluent.ensure_water`, also for the open-water run).
- **A re-run in the same folder solved on the earlier run's mesh**: Fluent Meshing's write leaves an existing file in
  place when it is driven from a script, while the stage logged "mesh written" (15 November: a fast-transom re-run
  made 5.93 M cells, and the solve read the earlier 11.1 M-cell file at about 9 minutes per iteration). The mesh stage
  now removes the earlier file first and stops when no new file is written (`meshing_pyfluent.replace_old_mesh`); the
  solve stops when the mesh it reads holds more than 1 % more or fewer cells than the mesh stage made
  (`solver_pyfluent.stale_mesh`).
- **A re-run in the same folder read the earlier run's drag**: Fluent does not write over an existing report file; it
  writes the new history to `coefficients_1_1.out` while the tool reads `coefficients.out` (16 November: the
  self-propelled run took 140 N, the mean of a stopped run's first nine iterations, for a bare-hull drag of 18.7 N,
  loaded the disk for 159 N and stopped when the drag "could not be read"). A fresh solve, and every speed of a sweep,
  now removes the earlier run's report files first (`solver_pyfluent.clear_report_files`).
- **The command line runs the sweep a configuration enables**: with `sweep.enabled` and no `--stages`, it ran one
  point at the design speed; it now runs hydro, check, geometry, mesh, sweep and report (`default_stages`;
  with `--setup-only` it keeps the one solve, which writes the case and stops).
- **A self-propelled sweep's table and reports showed no self-propulsion results**: the sweep's table, curve, PDF,
  HTML, deck and the GUI's sweep table now give, at every speed, R_T0 with its basis, the rpm, T, t, w_T, eta_D, P_D,
  the ship's delivered power and whether the thrust balance settled, and every speed's sanity verdict with its values
  to check (a resistance-only sweep shows its verdicts too); an open ring marks such a speed on the curves.
- **The bare hull of a self-propelled sweep kept its own iteration cap at every speed** (600 on 16 November, while
  the sweep's 968 and 800 went to the disk). Each phase now gets at least the sweep's budget of the speed and at least
  its own setting scaled with the speed (`powering.sweep_phase_iterations`); the dry run and the "Sweep iteration
  budget" check count both phases (the estimate before the run left the bare hull out: 5 h said, 6.7 h taken).
- **R_T0 from no whole swing of the bare hull's drag**: at 1.452 m/s the drag swung 17 to 50 N after the speed step and
  R_T0 was the mean of the last 100 iterations, 35.7 N against about 22 N (Holtrop 22.2 N, the twin run 22.8 N), so t
  came out at -0.372. The sanity check now says so at the self-propulsion point, and a new set-up check, "Bare-hull
  iterations", warns when the bare hull's cap gives fewer than about 15 passes of the water past the hull, with the
  `powering.bare_iterations` that gives them. The figure is from the saved drag histories of four live runs (the
  transom hull with one and two propellers, half and full domain, and the cruiser stern): the swing lasted 4 to 6
  passes and a mean over a whole swing first came at 7 to 12; before that the mean of the last iterations was 10 to
  35 % off. Leaving out the speed step's first iterations did not help the 1.452 m/s history.
- **A resistance sweep with too few iterations per speed got a note, not a warning** (the warm sweep, 17 November:
  about 8 passes of the water past the hull per speed; 1.3 and 1.452 m/s ended on a rising drag, 50 and 55 % above
  Holtrop). The "Sweep iteration budget" check now applies the same rule as the bare hull's to every speed of a
  resistance sweep: it warns below about 15 passes, with the `sweep.iterations_per_speed` that gives them
  (`budget.SWING_PASSES_MIN`, `budget.base_for_passes`). In every saved live history that showed a whole swing of the
  drag it first came at 6.5 to 13.4 passes (the Wigley hull 13.4, the transom hull 8.6 and 6.5, the bare hulls 7 to
  12); none of the runs of 9 passes or fewer after a cold start or a speed step showed one.
- **The sweep's table took each speed's last iteration**, wherever the drag stood in its swing, while the ship's
  extrapolation took the mean over whole swings. The table, CSV, curve, reports and the GUI's sweep table now give R_T,
  P_E and the coefficients as the mean over a whole swing where one was found, else the last iteration, with the basis
  in a note (and on hover in the GUI) and the last iteration's R_T beside it (`R_T_last_N`, `drag_basis`). The warm
  sweep's 1.1 m/s: 11.96 N over its one whole swing, 11.15 N at the last iteration (Holtrop 11.75 N).
- **Terminate did nothing while a study's designs ran at once**: it acted only on a run of the GUI's own thread, said
  "nothing is running", and its button stayed greyed out. It now ends every running design's process tree, Fluent
  included, in a helper thread, after the same choice as for a single run (keep the files, or delete what each design
  wrote in its solver folder once it has ended); the designs still waiting stay in the queue, and each design is
  recorded as stopped (`parallel.Pool.terminate`, `parallel.kill_trees`). Deleting the partial outputs is one rule for
  a single run and for a design run at once (`parallel.discard_partial`), and it now keeps an earlier run's final case
  and data in the folder instead of taking them for this run's. The Stop and Terminate dialogs name the designs
  running and how far each has got.
- **A Stop of the designs running at once waited for the end of the iteration block**: each design read its
  `stop.request` only between blocks of `solver.stop_check_every` (20) iterations, so on 17 November the two designs
  ran 18 and 20 more iterations (about four minutes) before they stopped, while the GUI's Stop of its own run asks
  Fluent to end the block at the end of the current iteration. The command line now watches its `stop.request` and,
  for a stop that keeps or discards the state, asks Fluent the same (`watch_stop_file`); a stop after the stage still
  lets the stage finish, and the check between the blocks stays as the fallback.
- **Fluent's MPI processes were left running when a session's exit was cut short**: its `mpiexec.exe` and
  `hydra_pmi_proxy.exe` stayed for good (four pairs found running on 17 November, from two runs of 16 November and two
  studies of 17 November). Of the 34 Fluent Meshing sessions on record, 7 ended that way (no *Auto-Transcript Stop
  Time* in the transcript, the `FM_<host>_<pid>` folder left behind); Fluent's own clean-up script does not list
  these two. The pipeline now ends them after every stage that starts Fluent and at the end of a run (`fluent_mpi`):
  each is tied to its session by the node port and the host and node process ids in the session's transcript; a
  session whose host or a node still runs is left alone, and so are proxies that could belong to a session launched in
  the same seconds. A design killed while running at once is looked after from the pool. Checked on this PC's
  leftovers: of every Fluent session in the runs folder, exactly the three pairs still running were tied to their
  transcripts.
- The set-up checks report the domain **as built** (the automatic sizing may lengthen it), not the configured ratio.
- The last wording that called the workshop mesh or the Fluent release "validated" is reworded.

### Fixed after the live runs of 18 November 2026

- **After a divergence retry the drag history ended in the blow-up**: Fluent does not write over an existing report
  file, so once the retry had read the kept state back it started `coefficients_<n>.out` on its own, and the post stage
  read `coefficients.out`, which stopped at the blow-up (the cruiser-stern hull at time-scale factor 0.1: -2064 N at
  iteration 100, while the solve had recovered to 300 iterations). After a retry the report file is now pointed at
  `coefficients_from_<n>.out` (the name the live charts already merge) and merged into the report file when the solve
  ends, also after a continuation's own merge and per sweep speed; a file Fluent starts itself is merged when the name
  cannot be set (`solver_pyfluent.merge_retry_parts`).
- **Two designs at once opening the same CAD file could fail in the geometry stage**: ansys-geometry-core zips the file
  to `<temp folder>/<file name>.zip` for the geometry service and deletes the zip afterwards, so the study's two speeds
  (one STEP) shared one zip and one run deleted it under the other (`FileNotFoundError` on `transom_half.zip`). Each
  opening now zips into a folder of its own, removed afterwards (`geometry_pygeometry.open_cad`).
- **The label after a Terminate of the designs at once read blank**: the window's log line written just after it also
  sets the label, and replaced "DESIGNS AT ONCE TERMINATED". The log line is now written first.

### Added after the live runs (17 November 2026)

- **The drag over its whole swing as min, mean and max** (asked on 17 November). The post stage keeps, beside the
  mean over whole periods of the drag's swing, its minimum and maximum over the same window for R_T and C_T, and the
  iterations that window covers (`period_mean_coefficients`; `swing_range`, `swing_sentence`). Shown:
  - a single run: the PDF's and HTML's results table (two rows, R_T and C_T as min / mean / max, the window beside
    them; the R_T row above is labelled the last iteration), a sentence in the bottom line, the deck's results slide,
    the Results card's summary and the GUI's results table, and the markdown summary;
  - a sweep: per speed in the CSV (`R_T_min_N`, `R_T_mean_N`, `R_T_max_N`, `C_T_min`, `C_T_mean`, `C_T_max`,
    `swing_over`), in the note under the table of every report and on hover in the GUI's table, and as min-to-max bars
    on the R_T and C_T curves;
  - a self-propelled run: R_T0's description gives the swing's minimum and maximum beside its mean.
  Where no whole swing was found the spread over the last iterations is given and said to be that. A result written
  before keeps its reports as they were (nothing is made up). From the saved drag histories of the 17 November warm
  sweep: at 1.1 m/s, over its one whole swing of 361 iterations, R_T ran from 10.3 to 14.43 N, mean 11.96 N (the last
  iteration 11.15 N); at 1.452 m/s, with no whole swing, the last 200 iterations ran from 23.8 to 34.32 N and the last
  iteration was the highest of them.

- **A single run's resistance is the mean over the whole swing of its drag** (chosen on 17 November), no longer the
  last iteration, which lands anywhere on a swing of ±15 to 20 % (the warm sweep's 1.1 m/s: 10.3 to 14.43 N). Where
  the post stage finds a whole swing, R_T, C_T, C_F, C_P, C_R, C_W and P_E (and the pressure and viscous parts) become
  their means over it (`post_pyfluent.headline_from_period_mean`), as the sweep's table and the ship's ITTC-78
  extrapolation already took them; the last iteration's are kept in `full_ship_last` and shown beside the mean in the
  PDF, HTML, deck, Results card and GUI table. The vertical force and the pitch moment stay the last iteration's. The
  run database, studies, theory tables, design data and the bare hull's friction correction take the mean with the
  rest. Without a whole swing nothing changes and the reports say the values are the last iteration's. The recompute
  tool works from the last iteration's values, so a repeat gives the same means. Results written before keep their
  last-iteration headline.

### Checked live (14-15 November 2026)

- **Twin propellers in a full domain** (both disks modelled, 2.64 M cells, 8.0 h): settled at 1016 rpm, 8.79 N per
  propeller, t -0.004, w_T 0.060; the ship at 200.6 rpm and 2699 kW. The half domain with one mirrored disk gave 201.6
  rpm and 2780 kW: the half-domain assumption holds to 3 % in power.
- **The mesh sequence** (7.4 h): a coarse mesh, the hull moved to its free attitude, the solution interpolated onto the
  fine mesh, and the fine mesh solved again when the attitude had moved: every step works. With 1000 iterations per
  level the attitude had not settled (the sinkage still moved 0.56 mm against 0.4 mm): give the levels more iterations
  for a settled free attitude.
- **Continuing a solve** (1.3 h): 300 more iterations from the saved state at iteration 400, the reports rebuilt.
- **The self-propelled run, again** (16 November, 1.8 h): started without the sweep stage, it ran one speed (1.452 m/s)
  only, on 1.82 M cells. It found the two faults above (the earlier run's drag file, the default stages); no
  self-propulsion point came out of it. The bare hull's drag had not settled in 600 iterations (27.8 N at 420, 18.7 N
  at 600). No information box in Fluent's session (the water material created in the case).
- **The self-propelled sweep** (16-17 November, 6.7 h, 1.82 M cells, 2968 iterations): both speeds bare and then with
  the disk in one session. 1.2 m/s settled: R_T0 14.78 N (one whole swing; Holtrop 14.1 N), 999 rpm, T 10.86 N, t
  -0.018, w_T 0.040. 1.452 m/s is not usable: R_T0 from no whole swing (above), the thrust balance not settled. One
  report file per speed folder and the solver's cell count equal to the mesh stage's (1,818,406): the 16 November
  fixes held.
- **The warm-started resistance sweep** (17 November, 3.5 h, 1.13 M cells, half domain, 2065 iterations): the three
  speeds on one mesh in one session, the second and third started from the speed before; Fluent's scenes saved at every
  speed. No speed's drag settled in its 600 to 792 iterations (about 8 passes): 1.1 m/s gave one whole swing (11.96 N,
  Holtrop 11.75 N); 1.3 and 1.452 m/s ended on a rising drag with no whole swing after the speed step and are not
  usable. The warm start did not shorten the settling there: the transom hull started cold at 1.452 m/s swung the
  same way. Both findings above came from it.
- **A study's designs at once** (17 November, 2.9 h; two speeds, two Fluent sessions with 8 solver cores each, through
  the code the Studies page uses): both designs ran at the same time to the end, each with its case, data and report,
  and the study's table and curves were written. Stop with the state kept reached both: each ended its iteration
  block, kept its state and was post-processed and reported (444 s from the request to the end). Ending the process
  trees, what Terminate now does, ended both Fluent sessions in 3.5 s with no solver process left. Two at once took 12
  to 15 s per iteration each, against 5 to 6 s for one design with all 16 cores on the same mesh: on that 24-core PC
  they finish a study no sooner. One of the two Fluent Meshing sessions of the second and third study left its
  mpiexec and hydra_pmi_proxy processes running after it ended (a few MB each; it happened in earlier single runs
  too): fixed above.

### Not done

- The KCS case (pending item 10) was dropped with validation.
- The self-propelled sweep gave a settled point at one of its two speeds (17 November); the bare-hull iteration rule
  and the new checks have not run in Fluent. The cruiser's divergence retry and the tow-tank inputs have not run live;
  the warm-started sweep and the studies' designs at once ran on 17 November (above). The GUI's Terminate for designs
  at once has not been pressed in a live run: the kill it uses was run live from a script.
- The propeller choice (designed before the run, after the bare hull, a second pass, a new mesh below 0.6 D) has not
  run in Fluent.

## 0.18.0 — one or two propellers, for any design (13 November 2026)

### Added

- **One module owns the arrangement** (`hullres/arrangement.py`). Nothing else knows how many propellers there are.
  - `Disk` and `Arrangement`: one disk on the centre line, or a twin pair mirrored about it with opposite hands.
  - `modelled(domain)`: the disks the CFD domain holds (all of them in a full domain; the starboard disk of a mirrored,
    opposite-handed pair in a half domain). `allows_half()` says when a half domain is exact.
  - **The run folder:** `params["propellers"]` (the list) and `params["arrangement"]` (the number, the kind, the hands,
    the rule). `params["propeller"]` stays the first (starboard) disk, so older readers keep working, and a folder
    without the list reads as one propeller.
  - **Three counts, kept apart:** the propellers on the ship (N_P, in the powering formulas), the disks in the domain
    (sources, reports, inflow) and the hull-force factor (the hull's forces only).
- **The inputs** (the Tow tank page's *Propeller* group, and a *Propellers* selector on the Domain & BOI page):
  - `propeller.arrangement`: single (one, on the centre line) or twin (two, mirrored);
  - `propeller.twin_hand`: outward (the default: starboard right-handed, port left-handed, the blade tops turning away
    from the centre line) or inward;
  - `propeller.y_over_B`: the starboard shaft's distance out over the waterline beam (0: searched).
  - The Domain & BOI page edits the starboard disk; the port disk is its mirror image, named in the card and drawn in
    the 3-D view.
- **Twin screws placed under the hull, on any stern** (`sternroom.fit`, `features.default_propeller`):
  - the lateral position is searched on 13 positions, from the tips 0.25 D apart to the tips within the waterline beam;
  - the disk must lie **under the hull**: the hull's section straight above it across its width (`Room.covered`);
  - of the lateral positions, the one whose disk is nearest the stern end, and of those within half a diameter of it
    the one farthest out;
  - the disk must fit over a quarter diameter of shaft travel, so a sliver of room that a station happens to hit is
    not taken (and what is found does not depend on the stations tried);
  - **a fine stern with no room under it** (the Wigley, the cruiser stern): the pair behind the hull's aft end, within
    the overhang allowed, as near the centre plane as the spacing allows, and the set-up checks warn: *a twin
    arrangement needs a wide or overhanging stern; consider a single screw*;
  - the requirements: the tip 0.25 D to the hull (ABS, strut sterns, single and twin), the 0.7 R circle the tip
    figure (no propeller post), the base line, the immersion and the stern-wave rule as for a single screw. The
    spacing between the tips, the beam limit and the choice of lateral position are **project choices**, stated as such
    (`sternroom.SOURCES`, `sternroom.sources(n)`): no class or industry rule for them was found.
- **The domain:** a twin pair that allows it runs in a **half domain** with the starboard disk (your choice in the
  plan); a working single screw keeps the full domain; `domain.symmetry: full` still forces a full one.
- **The set-up checks:** *Twin propellers: spacing*, *within the beam*, *under the hull* (measured on the final disks,
  so a typed `y_over_B` or position beside the hull is flagged too) and *arrangement* (mirrored, opposite hands); the
  clearance checks use the twin requirements.
- **The self-propelled run with N disks** (`powering.py`, `propeller.py`):
  - per-disk expressions `T_prop_k`, `Q_prop_k` and sources `prop_src_{c}_k`, their sum assigned to each zone, and a
    `VolumeInt` report per disk and zone; one load scale per disk;
  - each propeller asks for T = (R_sp − F_D)/N_P at one rpm, against the disks' mean V_A;
  - t = (N_P T − (R_T0 − F_D))/(N_P T); P_D per shaft and in total; η_D from the total;
  - a thrust imbalance of more than 5 % between the two disks of a full domain is flagged (`sanity`);
  - `repoint`, `resume`, sweeps and sequences carry `n_propellers`; a state without it reads 1.
- **The ship's powering** (`ship_powering`, ITTC 7.5-02-03-01.4 Rev 05, 2021):
  - the loading K_T/J² = (1/N_P) S C_TS/(2 D²(1 − t)(1 − w_TS)²); T, Q and n of each propeller; P_DS per shaft and in
    total; η_D = P_E/(N_P P_DS);
  - **twin screws on open shafts: w_TS = w_TM**, as the procedure says is common (2.4.4: the scale effect on the wake
    is usually small); `powering.twin_wake_scaling: true` scales it as for a single screw (its advice for a twin skeg).
- **The nominal wake and the views:** the wake of every modelled disk on the plane (the port disk's files suffixed
  `_port` in a full domain; in a half domain the port disk is the mirror image, said so); the views centre their
  propeller window on the disk's y and draw both circles.
- **The design data for N propellers** (`propdesign`):
  - Holtrop and Mennen's **1982 twin-screw** w, t and η_R (`holtrop_propulsion(screws=2)`; C_B in w and t, C_P only in
    η_R, checked against the 1982 page image);
  - Keller's K 0.1 (Holtrop and Mennen: 0 to 0.1 for twin screws), the behind-hull diameter 0.97 of the open-water
    optimum (Carlton, twin screw), no preferred blade number (ABS: none for twin screws on open shafts);
  - each propeller asked for T/N_P (Keller, Burrill, the B-series optimum); the powers in total and per shaft;
  - *Use the recommended propeller* writes the arrangement and y/B too.
- **The words in every report and on the pages:** "2 ×", "each propeller", "per shaft" and "in total"; Holtrop 1982
  (twin) or 1984 by the factors' own method; the Results card and the Tow tank row show the number of propellers.
- **The 3-D view** draws every disk (an actor per disk), the mirrored one of a half model too; the GUI says while it
  places a twin pair and where it put it.
- **`tools/validate_designs.py`: the design matrix.** Every hull × one and two propellers, offline, through the set-up
  as the pipeline runs it with a working disk, then the placement, the boxes, the domain rule, the set-up checks and
  the design data at λ 25. Each cell is asserted, measured independently of the placement code where it can be (rays
  straight up from the disk for "under the hull"), and re-searched with a longer window (0.45 L) and a finer lateral
  grid (25): the answer must not move. Verdicts: pass, *no room under the hull* (the expected warning) or fail.
  `--hull FILE:DRAUGHT:FROUDE` adds any hull, STEP included.

### The design matrix (5 hulls × 2, λ 25, Holtrop's resistance)

| Hull | One propeller | Two propellers |
|---|---|---|
| Wigley (example) | D/T 0.50, behind the pointed stern; B3-40, η_D 0.654 | no room under the hull: behind it, 0.195 B out; 2 × B3-35, η_D 0.729 |
| Transom (example) | 0.58 D ahead of the transom; B5-75, η_D 0.649 | under the hull, 0.263 B out, 0.77 D ahead; 2 × B5-70, η_D 0.615 |
| Cruiser stern (trial) | in the aperture; B5-60, η_D 0.653 | no room under the hull: behind it, 0.125 B out; 2 × B3-40, η_D 0.706 |
| Full cargo (trial) | 2.02 D ahead of the stern end; B3-35, η_D 0.791 | under the hull, 0.238 B out, 2.18 D ahead; 2 × B3-35, η_D 0.708 |
| Fast transom (trial) | 0.28 D behind the transom; none (Burrill fails within the B-series) | under the hull, 0.287 B out, 1.77 D ahead; none (the same) |

All ten cells: no set-up check fails, every clearance asked is met, one refinement cylinder per modelled disk with
unique names, the domain rule held, Holtrop's factors for the right number of screws. The same ten cells for the
resistance-only run (`--model none`: the disk measures the wake, no working disk, no disk cylinder): the same verdicts.
Twin shafts typed at y/B 0.3 (`--only twin --y-over-b 0.3`): every pair at 0.300 B; under the hull on the transom, full
cargo and fast transom (at 0.90 and 0.81 of the asked diameter on the first two: the cover costs diameter at that
position, and the row says so); behind the stern with the warning on the Wigley and the cruiser stern. **The one-propeller cells are
the same numbers as before this version** (positions, diameters, w, t and η_D to the last digit).

### Found by the design matrix and fixed

- **The first twin placement put the propellers where nobody would.** It kept the most forward station across the
  lateral positions, and the most forward station is always the farthest out: every hull's shafts ended at the beam
  limit; on the Wigley and the cruiser stern the disks sat *beside* the hull (no hull above them), 3.5 and 5.7 D ahead
  of its end; on the fast transom (high deadrise, room everywhere) at the forward end of the search, 18 D ahead. The
  matrix then still said "pass", because a minimum-distance clearance does not tell under from beside. Fixed by the
  cover rule, the choice nearest the stern end and the second tier above; the matrix now measures the cover itself and
  fails a result that a search bound decides.
- **A sliver of room taken for a place:** with the cover rule the cruiser stern's twin pair first fitted only at 0.63 of
  the diameter, at the innermost position, over 0.05 D of shaft travel, and a coarser station grid missed it. The
  quarter-diameter travel rule removes it; the pair goes behind the stern at the full diameter.
- **Box names:** on a transom stern with a working single screw the disk's box `boi_propeller_disk` began with the
  transom's `boi_propeller`; Fluent Meshing falls back to matching labels by prefix. The disk box of a single screw is
  now `boi_propdisk` (twin: `boi_propdisk_stbd`, `boi_propdisk_port`); folders of 0.17.0 still read.

### Changed

- **The GUI places the propeller as the hydro stage does, for any stern** (`Project.propeller_arrangement`): before,
  only a transom stern got the automatic placement in the GUI, so on a pointed stern the page and the run disagreed.
- The stern's distance tree holds each hull point once: the same distances, faster (a twin search on the cruiser
  stern from 34 s to 9 s with the other changes: the smallest diameter tried first under the hull, and the stern-wave
  retry skipped when the stern-wave rule did not lower the diameter).
- The design data's out-of-scope note no longer lists twin screws.
- **The GUI places the propeller only for a page that shows it** (Domain & BOI, the wake on Results, the Propeller
  button). A draught or speed edit elsewhere no longer waits for it; the Geometry page's table says the disk is placed
  when that page opens. On the cruiser stern, with the window open, a draught edit on the Waterline page went from 3.6–6 s
  (single) and 7.7 s (twin) to 1.6–3.3 s; on Domain & BOI it is about 1.7 s of placement for a single screw and 6 s for
  a twin pair.

### Fixed after a review

- The GUI's disks lost the polar grid (radial × circumferential) set on the Domain & BOI page: carried through again.
- The GUI's placement was cached on a list of inputs that left some out (the blade number, which sets the 0.7 R
  clearance; the clearance and spacing overrides): now the whole propeller block, so the page and the run agree.
- A new hull kept a twin shaft position typed for the last one: it is cleared (y/B, a ratio, is kept).
- **A typed y/B was ignored** whenever `propeller.y` was 0.0, the configuration's default: the placement searched the
  position while the design data used y/B, so the two disagreed. Found by the matrix's typed-position pass; y 0 now counts
  as not given.
- The 3-D view's disk actors exist from the start (a page that never drew the disk left them undefined).
- The cover test in the placement used the starting diameter's height when the diameter shrank: now the diameter tried.
- The slide's "w / t used" said "the CFD self-propulsion point" when that point had been rejected and Holtrop's factors
  used (the source names the rejected point in brackets); it now names Holtrop. This was in 0.17.0.
- `uv.lock` still named hullres 0.13.0: updated (`uv lock --check` passes; no other package changed).
- `tools/validate_designs.py` takes the trial hulls' folder from `HULLRES_TRIAL_HULLS` only (no personal path in the
  code), and gained `--model none` (the resistance-only run) and `--y-over-b` (a typed twin shaft position).
- The help of the propeller plane said a pointed stern gets the stern end of the waterline: it describes the placement
  for any stern.

### Research (the twin-screw figures, with their sources)

- ITTC 7.5-02-03-01.4 Rev 05 (2021) covers single and twin screws: the loading divided by N_P, T, Q and P_D of each
  propeller, η_D = P_E/(N_P P_DS), w_TS = w_TM commonly assumed for twin screws on open shafts.
- Holtrop and Mennen (1982), ISP 29 p. 169: the twin-screw w, t and η_R as above; Keller's K 0 to 0.1 for twin screws.
- ABS Guidance Notes on Ship Vibration (2023) 3/5.1: single and twin-screw strut sterns, vertical tip clearance not
  less than 25 % of D. DNV (as reproduced by Schneekluth and Bertram) twin screw (0.30 − 0.01 Z) D, the sign
  reconstructed.
- Outward-turning: starboard right-handed, port left-handed (seen from astern, clockwise is right-handed).
- MAN (2023), table 2.02: twin screw, single skeg w 0.10–0.25, t 0.05–0.15; η_R about 0.98.
- **Not found:** any class or industry rule for the spacing of the two propellers, a clearance to a centre skeg, or
  keeping the tips within the beam; the hull's beam rule, the spacing and the choice of lateral position are project
  choices.

### Verified

- The design matrix above (offline). 
- The 0.17.0 live self-propelled run (the cruiser stern) recomputed with this version (`python -m hullres.repoint`, on
  a copy): the same point to the last digit (734.9 rpm, t 0.059, w_T 0.187; ship 149.4 rpm, 2618 kW), the same design
  data (B5-60, D 3.681 m, η_D 0.729).
- Tests: `tests/test_twin_powering.py` (the arrangement, the mirrored body forces, two disks in the mock Fluent session
  in a full and a half domain, the N_P formulas by hand) and `tests/test_design_matrix.py`, 9 tests: Holtrop's twin
  formulas by hand, w_TS = w_TM for twin screws, the transom pair under the hull and unmoved by the search settings, the
  Wigley pair behind with the warning, the single screw placed exactly as in 0.17.0, a typed y/B used, the twin words
  in the reports, the Results card and the Tow tank row, the GUI's polar grid, cache and new-hull reset, one cell of the
  matrix tool.
- A whole HTML report built from a copy of the live cruiser run with twin results in it: "2 × B5-70", "per shaft",
  "(each propeller)", "in total", "Holtrop 1982 (twin)" and "w_TS = w_TM" all in it.
- The GUI at 1536 × 780: the selector, both disks in the 3-D view, the port disk named in the card.
- **The full suite, once:** 375 passed, 1 skipped, 4 failed.
  - Two were this version's: the Domain & BOI card's new *Propellers* row had no help entry, and a GUI test expected the
    old pointed-stern placement in the GUI (it now checks that the GUI's disk is the hydro stage's). Both were fixed and
    their files rerun: 14 passed.
  - Two passed on their own. The scripted GUI run stopped with an access violation in `viewport.renderer_info` as the
    window was made, before any propeller code ran, in the combined run with Qt's offscreen platform set; alone, without
    that setting, it passed. Its cause is not known. A tick-box width test failed alone too under the offscreen
    platform (its font sizes) and passed without it (14 passed).

### Checked live (13 November 2026)

A twin-screw self-propelled run, `hullres_runs\transom_twin_l25`: the transom example (half STEP,
T 0.25 m, 1.452 m/s, Fn 0.232) as a 1:25 model, two B3-45 propellers (P/D 0.863, D 0.1245 m, the pre-run
recommendation) outward-turning, the shafts at y/B 0.285 found by the search, under the hull 2.9 % L ahead of the stern.
Half domain with the starboard disk; time-scale factor 0.05; 1000 bare + 1500 self-propelled iterations; 16 cores.

- **The set-up:** 2.14 M cells (estimated 2.15 M), 2 cell zones, no cell below 0.05 orthogonal quality; 52 set-up checks
  ok, none warned; the twin boxes `boi_propwake_stbd` and `boi_propdisk_stbd` made and matched by their own names. Fluent
  stated "2 propellers on the ship, 1 disk in the half domain: propeller at y +0.1711 m, right-handed".
- **The run:** 7 h 24 min, exit 0, every stage. The bare hull: R_T0 22.35 N (the mean over one whole period of its swing,
  394 iterations), F_D 2.59 N. Each propeller was asked for (R_T0 - F_D)/2 at the start.
- **The point:** settled after 74 updates; the disk's cells carried its load (scale 1.0001). Model: 1047 rpm, T 9.94 N
  each (19.89 N both), P_D 40.7 W both shafts, **t 0.006** (0.006 to 0.053, see below), **w_T 0.064**, eta_D 0.705. Over two whole periods of the
  self-propelled drag (the recompute tool, on a copy): the same. Ship (ITTC-78, w_TS = w_TM for twin screws): 202.3
  rpm, P_DS 2821 kW (1410 kW per shaft). The resistance extrapolated: R_TS 276.6 kN, Holtrop's 272 kN.
- **The design data from the run:** 2 × B3-45, P/D 0.938, 190.5 rpm, eta_D 0.721, P_D 2786 kW (1393 kW per shaft, MCR
  1798 kW per shaft). Before the run, from Holtrop's twin-screw factors (w 0.159, t 0.165): 200.6 rpm, 3099 kW.
- **The reports** (PDF, HTML, deck) say "2 × B3-45", "per shaft", "(each propeller)", "in total" and "w_TS = w_TM".

**How far to trust t and w** (found while writing the report's propulsion chapter, below).
- **F_D was wrong in this run:** 2.59 N instead of 5.12 N (fixed; see "Fixed after the live run"). Each propeller was
  loaded about 15 % above the self-propulsion point at the bare hull's resistance; the model-scale point and the t and
  w_T measured there are at that heavier loading. The ship's powering by ITTC-78 does not use F_D.
- **t is uncertain:** the bare hull's drag was still drifting; its mean over the period the run used (22.35 N) and over
  its last whole period (21.35 N) differ by 4.7 %. With the run's R_T0, t is 0.006; with the last whole period of each
  phase, 0.053. The hull's vertical force changed by 0.4 % with the propellers working.
- **Both t and w are below or at the bottom of the typical range** for twin screws in the code (MAN table 2.02, single
  and twin skeg together: w 0.10–0.35, t 0.05–0.25) and Holtrop's statistics, which include the shafts, brackets and
  rudders that this run does not model (a body-force disk on a bare hull). The nominal wake at the disk is 0.073.
- **For the design:** the CFD basis gives 2786 kW; Holtrop's factors 3164 kW (+13.6 %), the same B3-45 with Burrill
  margins of only 0.2 to 1.5 %. A rerun with the corrected F_D and a longer bare-hull phase would settle t.

### The propulsion chapter of the reports (13 November 2026)

You asked for every detail of the propulsion in the HTML report, the PDF and the deck, and for the decision matrix and
the reasons behind the recommended propeller. One module, `hullres/propulsion_report.py`, now makes a **Propulsion**
chapter from the run folder; the three reports render the same chapter (it replaces their "Self-propulsion point" and
"Propeller design data" sections and slides). Its sections:

- **Summary:** the arrangement, the point, the ship, the recommendation, a note when the run's F_D does not match its
  ITTC-78 parts, and a table that keeps the sets of numbers apart (the tested propeller in the CFD, the prediction before
  the run, the recommendation from the run, the same design on Holtrop's factors).
- **The propellers on the hull:** count, hands and turning, diameter, x, the shafts' y, every clearance measured
  against its requirement with the source (class rule or project choice), the placement rule, and a figure: the hull's
  section at the disk plane looking forward with the disks and their turning, and the stern in profile.
- **How the propeller is modelled:** the body-force disk, Hough and Ordway's load distribution, its thickness and the
  cells across it, the load scale, the open-water curve with the model's and the ship's operating points, and what a
  disk does not model.
- **The self-propulsion procedure:** the two phases, F_D with its parts, the thrust each propeller is asked for, the
  speed of advance, the rpm loop's rule and whether it settled, the period means; the loop's figure.
- **The point at model scale:** each quantity per propeller and in total, with how it is found; the hull's forces with
  and without the propellers; how well t is known (the drifting drag's two whole-period means).
- **The ship's powering (ITTC-78)** step by step, and from P_D to P_B, the service power and the MCR.
- **The propulsion factors in context:** the CFD's, Holtrop's and the typical ranges, with a figure.
- **The propeller recommendation:** the design basis; the procedure as coded; **the decision matrix** (every candidate
  against every criterion: the blade areas from Keller, Burrill and the series, P/D and its edge, rpm, J, K_T, K_Q,
  η_0, η_H × η_R, η_D and its gap to the best, P_D in total and per shaft, MCR, torque, σ, τ_c and the line, the Burrill
  margin, tip speed, blade-rate frequency, the pass marks, the rank and the outcome); **how each blade area was reached**
  (every area tried with its pitch, rpm, η_0 and Burrill margin); **why this propeller** (the feasible set, the
  ranking, what makes the winner lead, why its area, diameter and pitch, whether the tie rule decided, how close the
  choice is and how much the w/t basis matters, the other criteria computed but not in the rule, the tip clearance,
  and what would change the choice); **the same design on Holtrop's factors**; Burrill's chart with each candidate and
  its rejected areas; the power chain; what is not assessed.
- **Symbols.**

The words come from the run's data and the coded rules only. Checked on the live twin run, the 0.17.0 single-screw
cruiser run (its B5-60 won by the tie rule over B6-65, 0.3 % better: the chapter says so), a twin case with no
recommendation, and older resistance-only runs (no design data: no chapter). The PDF pages and the deck's slides
(exported through PowerPoint) were looked at: no overflow. `tests/test_propulsion_report.py` (4 tests).

The design data gained what the chapter needs: each candidate's blade-area steps, the decision record (the feasible
set, the best η_D, the candidates within the tolerance, what decided), Holtrop's typical ranges, and, when the CFD point
was used, the same design on Holtrop's factors (`alternatives.holtrop`, the stern's room reused).

### Fixed after the live run

- **F_D mixed two bases of C_T.** F_D = q S (C_TM - C_TS) took C_TM from the last iteration and C_TS from the
  extrapolation of the period mean (0.17.0's change to period means), and gave the live twin run 2.59 N instead of
  5.12 N. F_D is now taken from its parts, (1+k)(C_FM - C_FS) - ΔC_F - C_A, the same whichever C_T was extrapolated
  (`tests/test_propeller.py`). The 0.17.0 cruiser run had both on one basis and is not affected.
- **The ship's B-series cross-check was one shaft's power** beside the total P_DS: now the total, and per shaft.
- The design note said "single screw" and "Holtrop's 1984 formulas" for every run: one or two propellers, 1984 or 1982.

### Not verified

- **The full-domain path with two disks:** the summed per-disk sources on each zone and the per-disk reports have run
  only in the mock session. The half-domain run above uses one modelled disk, which takes the single-disk expressions
  (at its own position and hand).
- A twin skeg, an asymmetric hull with a twin pair (a full domain with both disks) live, and contra-rotating or
  podded arrangements are not covered.

## 0.17.0 — the run's choice, the propeller to the standards, the propeller design data (12 November 2026)

### Added

- **The run choice** (the Tow tank page, step 3, *The run computes*):
  - **Resistance only:** the towed hull, with the wake at the propeller disk calculated. The disk measures the flow, it
    does not push.
  - **Resistance and self-propulsion:** the bare hull, then the working disk and its self-propulsion point.
  - Both make the propeller design data. One test of a working disk everywhere (`tank.resolve_symmetry`).
  - The choice is stated in the *Ready?* line, the run dialog and the reports' cover (`tank.run_kind_words`).
- **The propeller's particulars as naval architecture states them** (the Tow tank page's *Propeller* group):
  - the placement, D/T, the shaft centre z/T, x/L and the hub ratio;
  - the tip clearance asked for;
  - the 0.7 R section of a curve of your own (the editors 0.16.0 lacked);
  - a *Propeller design data* group: the largest D/T, a shaft speed, the wake used, the cavitation line, the shaft
    efficiency, and the sea and engine margins.
- **The disk fits any stern** (`hullres/sternroom.py`; `features.default_propeller`): the largest disk that keeps the
  class clearances, at the most forward station where it does. The clearances:
  - the tip to the hull 0.25 D (ABS: "accepted as the standard"; DNV (0.24 − 0.01 Z) D);
  - the 0.7 R circle (0.35 − 0.02 Z) D (DNV, to the propeller post);
  - the tip 0.035 D above the base line (DNV); the shaft centre is stated above the base line and from the aft end of
    the waterline;
  - the tip 0.2 D under the still water, and at least half the run's V²/2g, so the stern wave's trough leaves it in the
    water;
  - a quarter of D from a transom plane, and at most half a diameter behind the hull.

  Before this version a pointed stern got the stern end of the waterline: the cruiser-stern trial hull's disk was
  0.013 D from the hull, under the overhang.
- **New set-up checks:**
  - the measured tip and 0.7 R clearances, the baseline clearance, the tip immersion and D/T (against MAN's limits);
  - for a working disk: the B-series' tested range, Keller's blade area and Burrill's margin at the thrust Holtrop's
    resistance asks for.
- **The propeller design data** (`hullres/propdesign.py`, `propdesign_opt.py`; README, *Propeller design data*).
  - **The method:** B-series candidates for Z = 3 to 6 at the largest diameter the stern allows (or at a shaft speed).
    Keller's blade area, the pitch and rpm of the best η_0, Burrill's check at 0.7 R, then η_D, P_D, P_B and the engine
    rating.
  - **The recommendation:** the best η_D that passes. Within 0.5 % of the best, five blades are chosen (ABS).
  - **Where it appears:** post/propeller_design.*, the Results page's new card *Propeller: self-propulsion and design
    data* (with the self-propulsion point the page lacked), a Tow tank results row, the PDF, the HTML report and the
    deck.
  - **Use the recommended propeller** sets it in the project for a self-propelled run.
- **New formulas** (`naval_arch`):
  - `holtrop_propulsion`: Holtrop 1984 single screw, with c₁₁'s cube; Holtrop and Mennen 1982 twin screw;
  - `keller_area_ratio`;
  - `burrill` with Birk's fitted lines.

### Changed

- **The Wigley demo's disk** now follows the general rule: 0.5 T, behind the stern end at the class clearances, in
  place of the stern end of the waterline at 0.6 T. Its resistance set-up is unchanged. `propeller.placement: ratios`
  gives the old position.

### Tests

- **Burrill against the ABS worked example** (Guidance Notes on Ship Vibration 2023, 3/7.1): q_0.7R 399.3 kPa,
  σ 0.35, τ_c 0.16 at A_D/A_0 0.90, and Birk's 5 % and 10 % lines at the chart's readings.
- **Keller by hand.**
- **Holtrop's propulsion formulas:**
  - written out again from the printed form;
  - c₁₁ continuous at T_A/D = 2;
  - MAN's typical ranges;
  - more wake for a U-shaped stern.
  - No published worked example of the propulsion formulas was found to test against.
- **The design chain:**
  - T and V_A from R_T, t and w;
  - P_D two ways;
  - the margins;
  - the blade area in range;
  - the recommendation rule;
  - the shaft-speed mode;
  - the self-propulsion and nominal-wake sources;
  - Holtrop before a run;
  - *Use the recommended propeller*.
- **The placement on the transom and Wigley examples:** every clearance met, the whole disk in the water, and a station
  0.05 D further forward does not fit.
- **The Results card:**
  - *Make the design data* writes them;
  - *Use the recommended propeller* sets them in the project;
  - a folder without results leaves the card empty.
- **A post stage writes the design data**, and `propeller_design.enabled: false` stops it.
- **Rehearsed offline, end to end.** A self-propulsion point from `propeller.powering` and `ship_powering` on the run's
  propeller, then the design data, then the PDF, HTML and deck. The deck's table is one line per row (the full rows are
  in the notes).

### Left out of the plan

- **The run choice in the queue entry.** It is stated on the Tow tank page (step 3, its *In this run* line and the
  *Ready?* line), in the run dialog's heading, on the reports' cover and in the results. The run queue's entry does
  not state it yet.

### Checked live: the first full-domain run (12 November 2026), stopped at its first iteration

The first iterating self-propelled run: the cruiser-stern trial hull (the half file, mirrored) as a 1:25 model of a
100 m ship, Fn 0.26, the recommended B5-60, `hullres_runs\cruiser_selfprop_l25`.

**Every earlier live run was a half domain; this was the first full domain.** Hydro, checks, geometry and mesh ran:
- the mesh had 1 657 847 cells (the check estimated 1.74 M), with a minimum orthogonal quality of 0.109;
- the disk's refinement cylinder was in it at 2.45 mm.

**Fluent then stopped at its first iteration.** Several solver processes ended with a segmentation fault.

**The cause: the mesh had cells inside the hull.**
- The geometry stage subtracted the half hull and its mirror from the fluid blocks one after the other. Their
  centre-plane faces left a sheet inside the hull.
- Fluent Meshing found the hull's inside as a void, then filled it: a third cell zone of 318 k cells, and hull walls
  with fluid on both sides (shadow zones).
- The solver's own checks at rest showed it, but did not stop the run:
  - the wetted area at rest was 5.32 m² against 2.66 m²;
  - the vertical pressure force at rest was 17.7 N against a buoyancy of 2 847 N.
- The half-domain run of the same hull had none of this: 2 cell zones, −0.06 % and +0.37 %.

**Fixed offline:**
- **The two halves are united first.** The half hull and its mirror are made one closed solid before the subtraction
  (`geometry_pygeometry`; a mock test checks the order of the calls).
- **A run with cells inside the hull stops before it iterates** (`solver_pyfluent.hull_inside_meshed`). The signs are
  hull walls with fluid on both sides, and at rest either more than 1.5 times the hydrostatic wetted area or less than
  half the buoyancy. The stop says why. It is tested on this run's numbers and on the good half-domain run's.

**The second attempt (the same day, the halves united) found the real cause.**
- The union worked: no non-manifold node, and one hull body.
- The hull's inside was still filled with cells.
- **The new stop worked live.** The run ended during the set-up, before the first iteration, and gave the reason
  (2.00 times the wetted area at rest, 1 % of the buoyancy).
- **The cause: the meshing stage's description of the geometry.** "Describe Geometry" always said "only fluid regions
  with no voids". That is right for a half domain, where the hull opens onto the centre plane, and it was the only kind
  run live before. In a full domain the hull's inside is a closed void. Fluent Meshing found it ("dead0-ship") and,
  told there were no voids, meshed it.

**Fixed offline after it** (`meshing_pyfluent`, a mock test):
- A full domain is described as "fluid and solid regions and/or voids".
- *Update Regions* never turns a dead region into fluid.
- A half domain keeps the validated description.

**The third attempt (the same day): the full domain is right.**
- **Mesh:** 2 cell zones (water 724 394, air 615 168), 1 339 562 cells, a minimum orthogonal quality of 0.113. The
  hull's inside stayed a void.
- **Walls:** one-sided ('ship', 'ship.1').
- **At rest:** the wetted area was 2.661 m² against 2.663 m² (−0.08 %), and the vertical pressure force 2 856 N against
  a buoyancy of 2 847 N (+0.31 %). These are as close as in the half-domain runs.
- **Cell count:** the plan's ~1.3 M was right. The set-up check's 1.74 M estimate is high for a full domain.
- **Solve:** the solver iterates, at 8.0 s per iteration on 16 cores.

**The third attempt ran to the end: the first iterating self-propelled run.**
- **Timing:** the bare hull ran 1 000 iterations, then the working disk ran 1 500 (74 updates of the rpm loop). The
  solve took 6.0 h, then post-processing, the design data and the three reports. The run ended with exit 0.

| | the run's own point (last windows) | over whole periods of the oscillation | the pre-run prediction (Holtrop) |
|---|---|---|---|
| bare hull R_T (model) | 20.24 N (the last 100 iterations) | 18.77 N (one period) | 16.94 N |
| ship R_TS | 257.7 kN | 232.1 kN | 200.4 kN |
| rpm (model / ship) | 728.7 / 152.1 | 735.7 / 149.5 | — / 147.0 |
| thrust deduction t | −0.072 | 0.059 (0.106 with the thrust the cells applied) | 0.180 |
| wake w_T model (w_TS ship) | 0.184 (0.111) | 0.184 (0.155) | 0.181 |
| η_D ship | 0.798 | 0.723 | 0.653 |
| P_DS | 2 628 kW | 2 615 kW | 2 498 kW |

The B5-60 at the CFD resistance with Holtrop's w and t would turn at 153.2 rpm and need 2 974 kW. Keller and Burrill
still pass there (A_E/A_0 0.60 against a minimum of 0.53).

**What the run found wrong. Each is to be fixed offline before the next run:**
- **The disk was not resolved.**
  - Its cells carried 2.10 times the load set: the ratio of the hull face size (15.4 mm) to the disk's thickness
    (7.4 mm). There was one cell layer across the disk.
  - The refinement cylinder asked for 2.45 mm, but the volume mesh did not get it: the mesh's global minimum size
    limits a refinement box.
  - The load scale went to its limit, 0.5, at every one of the 74 updates. So the cells applied 5 % more thrust than
    the curve's point.
  - The set-up check reported the requested 2.45 mm, not the size the mesh can have.
- **The resistance never settled.** It swung by ±6 to 8 % with a period of about 440 iterations, in both phases. The
  rpm loop followed the swing (723 to 748 rpm) and was never settled.
  - The run's own point compares the bare hull's last 100 iterations (near the top of its swing) with the
    self-propelled hull's last updates (lower in its swing). Hence a negative t.
  - The table's middle column takes means over whole periods instead.
- **The design data took that point as it was.** They used t = −0.072, which gave η_D 0.805. A point that is not
  settled, or whose t or w is outside physical limits, must not be used for the design.

**Fixed offline after the run** (`tests/test_selfprop_live_fixes.py`):
- **The mesh's smallest size follows the smallest refinement box** (`hydrostatics`). It bounds the surface mesh and the
  hexcore's smallest cell, so the disk's box now gets its size. The derivation says when it was lowered.
- **A new check, "Working propeller: cells across the disk".** It counts the cells across the disk's thickness at the
  size the mesh can really have. Below 2.5 it warns; below 1.5 it fails, and says which size limits it. The wave check
  no longer judges the disk's local box.
- **Whole periods** (`powering.drag_period_mean`, `point_over_periods`):
  - The bare hull's resistance is the mean over whole periods of its own oscillation (two, or one), or the window when
    the drag does not oscillate.
  - The rpm loop steers by a window of at least one such period.
  - A loop that has not settled reports its point as the mean over its last whole periods. The results say which
    (`point_basis`, `R_T0_basis`).
  - On a swing like the live run's, the period mean is within 0.05 N of the true mean. The last 100 iterations were
    1 N above it.
- **The load scale's limits widened** from 0.5–2 to 0.2–5. The sanity check says when the cells carry more than 1.25
  times the load set, or less than 0.8 times.
- **The design data refuse a CFD point that cannot be trusted** (`propdesign.cfd_point_unusable`): one not settled
  (unless a period mean), a thrust deduction outside 0 to 0.5, or a wake outside 0 to 0.7. They use Holtrop's
  factors, show the CFD point beside them and say why.

**The fourth attempt (the same evening) checked them live.**
- **Mesh:** 1 831 884 cells. The smallest size followed the disk's box (2.454 mm), and the check counted 3.0 cells
  across the disk. The added cells are the disk's refinement; the curvature refinement added none to speak of.
- **At rest:** −0.07 % and +0.32 %.
- **The period was not found.** The bare hull's drag swung about 18.8 N over about 404 iterations, but the
  autocorrelation (`convergence.dominant_period`) cannot see a period in 1 000 iterations that hold little more than
  two periods behind a start-up transient. So the run again took the last 100 iterations (19.73 N), and its rpm loop
  kept the 100-iteration window.

**Fixed offline after it** (`tests/test_selfprop_live_fixes.py`):
- **`convergence.swing` finds such a swing.** It takes the upward crossings of the mean, with a hysteresis of a tenth
  of the standard deviation, after the start-up: a third of the series, or a quarter or a fifth when that leaves under
  a period.
- **The bare hull's resistance and the post stage's period mean** are taken between the drag's own crossings, so over
  whole periods exactly.
- **On the two live runs' bare hulls:** periods of 438 and 404 iterations, means of 18.77 N and 18.80 N, against the
  last-100 values of 20.24 N and 19.73 N. The two meshes agree to 0.2 %.
- **The limit:** a decaying swing biases a one-period mean towards its larger first half, about 1 % on a test series
  shaped like the run's.

**The fourth attempt ran to the end** (5.6 h of solve, exit 0). The resolved disk carried its load: the scale was
1.000, never at a limit, and the applied thrust was 15.41 N against the curve's 15.40 N. The loop still used the
100-iteration window (the swing fix came after the run started), so its own point was not settled: 742.9 rpm,
t 0.036. The design data refused that point and used Holtrop's factors, saying why.

**Both runs over whole periods** (`period_mean_points.json` in the run folder; computed with the 0.17.0 functions):

| | the third attempt (1 cell across the disk) | the fourth attempt (3 cells) | the pre-run prediction |
|---|---|---|---|
| bare hull R_T, model | 18.77 N (period 438) | 18.80 N (period 404) | 16.94 N (Holtrop) |
| ship R_TS | 232.1 kN | 232.7 kN | 200.4 kN |
| nominal wake w_n | 0.194 | 0.196 | — |
| rpm, model | 735.9 | 734.9 | — |
| thrust from the curve / applied | 15.38 / 16.17 N | 15.40 / 15.41 N | — |
| thrust deduction t | 0.060 | 0.059 | 0.180 (Holtrop) |
| effective wake w_T (ship w_TS) | 0.184 (0.155) | 0.187 (0.157) | 0.181 |
| ship rpm | 149.5 | 149.4 | 147.0 |
| ship P_DS | 2 618 kW | 2 618 kW | 2 498 kW |
| ship η_D | 0.722 | 0.724 | 0.653 |

**What it says:**
- **The two meshes agree to 0.2 % in the resistance and to 0.1 rpm at the ship.** Over whole periods, the disk's
  resolution hardly moves the point.
- **Against the prediction:**
  - the CFD resistance is 16 % above Holtrop's;
  - the wake agrees within 0.006;
  - the thrust deduction is a third of Holtrop's (0.06 against 0.18).
  
  So the CFD η_D is higher, and P_DS lands 4.8 % above the prediction at 1.6 % more rpm.
- **The low t is plausible for this stern, not proven.** The disk sits a quarter of a diameter behind a pointed stern
  without a skeg or a rudder, where the propeller's suction on the hull is small; Holtrop's regression is for
  conventional single-screw sterns. It is a single run, with the drag still swinging ±6 to 8 %.
- **Not yet seen live:** the rpm loop steering by a whole-period window, which needs the swing detector in the run
  itself.

**Recompute a finished run over whole periods** (`hullres/repoint.py`; `python -m hullres.repoint <run folder>`; the
Results card's *Recompute over whole periods*; `tests/test_repoint.py`). Without Fluent, from the run's own record:
- the bare hull's coefficients over whole periods;
- the self-propelled point from the loop's updates over its last whole periods;
- the ship's powering;
- the sanity limits, the design data and the reports.

The run's own point stays in `post/powering_as_run.json`. Applied to the fourth attempt: 734.9 rpm, t 0.059, w_T 0.187,
ship 149.4 rpm and 2 618 kW, as above. The design data now take that point. They recommend the same B5-60 with P/D
1.095 at 148.2 rpm and 2 599 kW, so the tested P/D 1.083 is within 0.7 % of the optimum.

**The ship's resistance from the period mean** (`post_pyfluent.ittc78_from_period_mean`). When the drag swings, the
ITTC-78 extrapolation takes the model's period-mean C_T; the last iteration's is kept as `ittc78_final_iteration`. In
the fourth attempt the last iteration gave 220.6 kN and the period mean 232.7 kN.

### Not verified

- **Not yet seen live:**
  - the rpm loop steering by a whole-period window (the runs above steered by 100 iterations);
  - a continued self-propelled phase;
  - a self-propelled sweep or sequence;
  - the ship's powering from a live point;
  - the propeller design data from a live self-propelled point.

## 0.16.0 — the propeller: the ship's powering, a working disk in every kind of run, the disk alone in uniform flow (12 November 2026)

The items 0.13.0 left out of the self-propelled run, made as accurate as the method allows. You dropped the six-DOF
transient solve and the rotating-frame propeller on 12 November: neither is planned.

### Added

- **The ship's powering, ITTC-78** (procedure 7.5-02-03-01.4, 2021 revision; `propeller.ship_powering`).
  - **Wake and loading.** The model's self-propulsion point gives the full-scale wake (w_R 0.04, at most the model's).
    The open-water curve is corrected for the blade-section drag at 0.7 R, and the ship's loading K_T/J² gives n_S,
    T_S, Q_S, P_DS and η_D.
  - **Where it appears:** in `powering.json` → `ship`, the reports, the deck, the Tow tank card and the study table.
  - **The blade section and test Reynolds number.** The B-series takes them from its own tables at Re 2·10⁶. A curve of
    your own takes them from three new inputs (chord and thickness at 0.7 R, the test's Reynolds number).
  - **A cross-check for the B-series:** the series' own Reynolds correction (Oosterveld and van Oossanen 1975) at the
    ship's Reynolds number gives a second P_DS, 3 to 4 % lower. The two treat the blade's roughness differently.
- **The ship's air resistance** in C_TS: C_AAS = C_DA ρ_A A_VS/(ρ_S S_S), with C_DA 0.8, from
  `post.ittc78_extrapolation.air_transverse_area_m2`. It stays out of F_D. Without the area there is none, and the
  results say so.
- **The form factor as an input** (`post.ittc78_extrapolation.one_plus_k`). Holtrop's regression stays the default; the
  reports say which was used.
- **A working disk in every kind of run.**
  - **Continue:** the self-propelled phase goes on from its saved case, data and loop state.
  - **Speed sweep:** every speed runs bare, then with the disk, in one session.
  - **Mesh sequence:** the coarse meshes run bare; the last mesh runs bare, then with the disk. When the last mesh will
    be solved again, the disk waits for that solve.
- **The disk alone in uniform flow** (plan check L4, `python -m hullres.openwater <run folder>`; `hullres/openwater.py`).
  - **The case:** a structured box mesh written in Fluent's file format (no meshing licence), single-phase water, the
    disk at fixed advance ratios.
  - **What it measures:**
    - the thrust the discrete disk carries against its target;
    - the inflow plane against V_A;
    - the speed of advance each inflow correction recovers, the old one included.
  - **Other modes:** `--probe` sets up without iterating; `--dry-run` writes the mesh only.

### Changed (accuracy)

- **The inflow correction** is now the induction averaged over the annulus, for the disk's own Hough–Ordway loading:
  - rings with momentum theory;
  - a wake of nested vortex cylinders, their ring vortices integrated exactly.

  0.13.0 subtracted the on-axis value of a uniformly loaded disk. Half a diameter upstream that is about 35 % more
  than the annulus mean: 2 to 4 % of V_A, and about 0.02 to 0.03 of the effective wake.
- **The speed of advance is taken to the disk plane.** The bare hull's own difference between the inflow plane and
  the disk plane is applied (`powering.inflow_to_disk`).
- **The self-propulsion point is reported at the thrust balance itself.** Before, it was taken at the last update.
  The balance tolerance is 0.5 % (it was 1 %).
- **Measured thrust.** The induction uses the thrust measured on the disk, and a load scaling that hit its limit marks
  the point to check.
- **The rpm loop's start value** is (R_T0 − F_D)/(1 − 0.15), not R_T0/(1 − 0.15) − F_D (the start only).
- **The open-water check's walls** are 7 diameters out (3 before), so they do not block the flow. At 3 diameters they
  would have biased V_A by about 0.5 to 0.7 %.

### Verified (offline)

- **An independent review** of every propeller function, against the ITTC procedure (2021, 2017, 1999 with its
  Fortran) and derivations.
  - It found no wrong formula.
  - The whole chain reproduces the procedure's own worked example (Tables A3 to A4) within 0.05 rpm and 0.1 % of P_D.
  - The changes above follow its findings.
- **`tests/test_propeller_accuracy.py`** (17 tests):
  - **The induction:**
    - exact on the axis, 1e-9;
    - half the far-wake velocity just ahead of the disk inside it, none outside;
    - the far field of a sink of the wake's volume flux;
    - momentum summing to the thrust;
    - linear at a light load;
    - converged within 0.05 % in its rings and radii.
  - **The B-series Reynolds correction:** a printed program output to every digit (K_T 0.1615, K_Q 0.02205, η_0 0.631),
    and nothing at or below Re 2·10⁶.
  - **ITTC-78:**
    - the curve correction by hand from the procedure's formulas;
    - the full-scale wake and its cap;
    - an exact Froude-scaling identity without scale effects: J_TS = J_TM, n_S = n_M/√λ, P_DS = P_DM λ^3.5;
    - a B-series ship;
    - the air resistance in C_TS and not in F_D;
    - a given form factor through the post stage.
- **`tests/test_disk_modes.py`** (5 tests):
  - a continuation going on where the loop was;
  - a self-propelled sweep;
  - a sequence whose disk waits for the repeated last mesh;
  - the plane-to-disk shift, on and off;
  - the point at the balance.
- **`tests/test_openwater.py`** (4 tests): every face of the written mesh turned as Fluent reads it, every cell's
  volume positive and summing to the box, the probe, the advance-ratio loop.
- A test found that the repeated last mesh of a sequence with a disk started from the initialisation. It now starts
  from its own bare solution.
- The full suite: 342 passed, 1 skipped.

### Checked live: the disk alone in uniform flow (12 November 2026, plan check L4)

`python -m hullres.openwater` in Fluent 2026 R1 on the cruiser-stern trial run's propeller.
- **The case:** D 0.11 m, the B4-55 curve with P/D 1.0, V_A 1.366 m/s, a box of 375 440 cells with three across the
  disk, single-phase water, 16 cores, 240 iterations per point.
- **Convergence:** the residuals fell to 3·10⁻⁸ for continuity and 10⁻¹³ for velocity. A first run, which Fluent's
  residual criterion had stopped after 50 to 110 iterations per point, gave the same numbers to every printed digit.

| J | C_Th | thrust carried / target | inflow plane / V_A | V_A recovered (0.16.0) | V_A recovered (0.13.0, on-axis) |
|---|---|---|---|---|---|
| 0.3 | ≈ 10 | 99.5 % | 1.231 | −1.74 % | −11.75 % |
| 0.5 | ≈ 2.8 | 99.5 % | 1.096 | −0.61 % | −4.54 % |
| 0.7 | ≈ 1.0 | 99.5 % | 1.042 | −0.21 % | −1.81 % |

- **The inflow correction of 0.16.0 is about seven times as accurate as 0.13.0's.** At self-propulsion loadings
  (C_Th 1 to 3) it recovers the speed of advance within 0.2 to 0.6 %.
  - The remaining error is always low, and grows with the load. That is the size and the sign of the wake contraction
    the linear theory leaves out (the independent review estimated 0.6 to 1.2 % at these loadings).
  - 0.13.0's correction would have put the effective wake off by up to about 0.04 at a self-propulsion load.
- **The disk carries 99.5 % of its load** on a mesh resolved around it, against 33 % on the probe's hull mesh without
  the disk's refinement.
- **The probe found the mesh file's faces turned the wrong way for Fluent.**
  - Fluent reported every face left-handed and every cell volume negative, and the disk's thrust read −0.995 N for
    +1 N.
  - Fluent 2026 R1 wants each face's right-hand normal to point into c0, and a boundary face's into the domain: the
    opposite of the documentation as quoted and as the review read it.
  - Every face is turned, the offline test follows Fluent's actual order, and the mesh now checks clean (total volume
    3.130512 m³, exactly the box).
- **Fluent's residual criterion** is switched off for the check, which decides itself when a point has settled.
- **Older run folders.** A run folder of an earlier version takes the program's defaults for the settings it lacks
  (the open-water curve, the powering, the check).

### Not verified

- **Not yet seen live:**
  - an iterating self-propelled run;
  - a continued self-propelled phase;
  - a self-propelled sweep or sequence;
  - the ship's powering from a live point.
- **The ship's powering** has been checked against the procedure's worked example and against identities, not
  against a measured ship.
- **The three-bladed B-series** uses the four-to-seven-bladed chord at 0.7 R. The series' own value is about 1 % larger,
  with a negligible effect.

## 0.15.0 — studies: their own report, the designs in 3-D side by side, several designs at once (12 November 2026)

The items 0.12.0 left out of the study manager.

### Added

- **The study's report** (*Study report* on the Study card; `python -m hullres.study_report <study folder>`;
  `hullres/study_report.py`). It is written into the study folder:
  - **`study_report.html`**, interactive:
    - the design table;
    - the curves: resistance, coefficients, sinkage and trim, the ship's effective power, the self-propulsion point;
    - each design's own reports, linked;
    - the 3-D comparison (below).
  - **`study_report.pdf`**: the table, the curves picture, then a page per design with its numbers and its pressure
    picture.
  - **`study_deck.pptx`**: the same as slides.

  The CSV, Excel and curves of *Export* are written with them. Against the design number, the curves are markers
  without lines.
- **The base and a design in 3-D** (*Compare in 3-D*: the study report opened at its comparison, with the design
  selected in the table).
  - The hull is coloured by its pressure coefficient and the free surface by its elevation, side by side.
  - **One colour scale for every design**: the largest of the designs' own percentiles, the 98th for C_p and the 95th
    for the elevation, taken from the full data before the surfaces are decimated.
  - **The cameras are linked**: turning, panning or zooming one view does the same to the other.
  - A half model is shown mirrored. `#compare-<n>` in the address opens design n beside the base.
- **Several designs at once** (*Designs at once* on the Study card, 1 to 8; `python -m hullres.parallel <study folder>
  --at-once N`; `hullres/parallel.py`).
  - With more than 1, each design runs as a process of the command-line pipeline in its own folder, at most N at a
    time. Each gets the project's solver and mesher cores divided by N, through `job_config.yaml` in its folder; its
    output goes to `run.log`.
  - The queue records each design's state as for a run of the GUI.
  - *Stop…* asks every running design to stop as a single run stops (stage, save or discard). The command line now
    reads such a request from `<work_dir>/stop.request` between its blocks.
  - The window closes only after the running designs have stopped and saved their state.
  - Each running design takes a Fluent licence (and the HPC licences of its cores). A design that finds none free
    fails, and *Run again what failed* starts it later.
  - The default stays 1 (one after the other), since your licence count is not known.

### Verified (offline)

- `tests/test_study_report_parallel.py` (4 tests):
  - the report of a study with two finished designs:
    - its 3-D data: the design without surfaces is left out, one scale for both, a half hull mirrored;
    - the linked-camera code;
    - the PDF;
    - the deck: six slides;
  - three designs two at a time on a stand-in process: the cores shared out, the configuration written, done, failed
    and stopped recorded;
  - a stop reaching every running design through its folder, a stop with the state kept recorded as stopped, and
    Terminate ending the process trees;
  - the Studies page sending the designs to run at once, and writing the report.
- The full suite: 316 passed, 1 skipped.
- **In a browser.** The page was built from three real trial runs (cruiser stern, full cargo, fast transom):
  - `#compare-3` selected design 3;
  - moving either camera moved the other;
  - the shared scales came out as C_p ±0.57 and elevation ±55 mm.

  The first version pooled every design's points for the scale. The full-cargo run's free surface follows the hull's
  side up to the deck (0.1 to 0.3 m, 2.5 % of its points), which put the elevation scale at ±0.26 m and every design's
  waves near the middle colour. Hence the per-design percentiles from the full data.

### Not verified

- **No design has run in a separate process with Fluent.** Not yet seen live:
  - two Fluent sessions at once on your licence;
  - the stop file read by a running solve;
  - the process tree ended by Terminate (`taskkill /T`).
- A design's configuration with a path relative to the project file would be resolved against its own folder by the
  command line. The Studies page writes absolute paths, but a hand-made study might not.

## 0.14.0 — what the earlier versions left out: results, the mesh sequence, the hull check (12 November 2026)

Hull optimisation (the plan's last work package: design of experiments, response surface, optimiser) is no longer
planned: you dropped it on 12 November. This version does the items 0.10.1, 0.11.0, 0.10.0 and 0.12.0 listed under
"Not in this version" or as faults.

### Added — results (left out of 0.10.1)

- **The moving mean in every chart of the drag.**
  - The PDF chart had it already. The interactive report and the GUI's live charts now carry it too: the C_d and C_f
    monitors with their mean over the window of the steady-drag check.
  - The live charts also follow the mesh being solved in a mesh sequence and the working propeller's phase of a
    self-propelled run.
- **The shear and pressure shares of the drag** at every iteration, with their moving means, in the PDF, the HTML
  report and the deck (`post/force_shares.png`).
  - They are the friction coefficient monitor over the drag coefficient monitor. Both have the same density, speed and
    reference area, so no new Fluent report is needed.
  - An iteration whose drag is not positive has no share.
  - The mean over the window is in the results (`force_shares`).
- **The wall time.** The solve writes `solver/wall_time.csv` (the wall time at every printed iteration) after every
  block.
  - A continuation carries on from the time the file holds.
  - After a retry from a blow-up, the iterations it replaced leave the file and are written again as they are computed.
  - The chart (`post/wall_time.png`, interactive in the HTML report) shows the time since the start and the seconds per
    iteration.
  - The total and the median per iteration are in the results (`wall_time`).
- **The numbers behind every picture** (`hullres/scene_data.py`): each picture in `post/views/` gets a CSV with the
  data it was drawn from, in the CFD frame. `views.json` names it.
  - Pictures drawn from the same data share one file. On the cruiser-stern trial run the 16 pictures give 27 MB.
- **Scenes with their charts** (`hullres/layouts.py`, a card on the Results page): a picture of the solution above the
  chart that goes with it, in seven pairs: the free surface and the wave profile, the pressure and the resistance along
  the hull, and so on. Only the pairs the run has a picture for are listed; a missing half says so.

### Added — the mesh sequence (left out of 0.11.0)

- **A coarse mesh also waits for its sinkage and trim** (`sequence.level_attitude_stop: true`), with free sinkage and
  trim.
  - Once its drag has settled, the level goes on until the sinkage and trim its forces give have settled over the same
    window, or until its iteration cap.
  - Their band, from the monitors and the linear hydrostatic response of the post stage, is held against the
    tolerance between two meshes. That tolerance is loosened in the ratio of the level's drag tolerance to the last
    level's.
  - Without the monitors, the drag alone decides.
  - The table says why each mesh stopped.
- **The last mesh is solved again when its sinkage and trim have not settled** (`sequence.repeat_last: 1`).
  - It is solved at the sinkage and trim it pointed to, from its own solution, with the domain built again.
  - The first solve's history and results are kept in `sequence/<k>_level<k>/`.
  - The reports show one more mesh of the same size, marked "(again)".
  - A repeat decided before an interruption is resumed.
- **The Results page has a *Mesh sequence* card**: the meshes, the sentence on the settling, and the picture.
- **The set-up checks** list the meshes the sequence will run, with their sizes and cell estimates. They warn when the
  coarsest mesh would have fewer than 20 000 cells.
- **The wall time per mesh** is in the PDF, HTML, deck, Markdown and GUI tables.

### Added — the hull check (left out of 0.10.0)

- **Faces that cross each other**: an edge of one face that passes through another face it shares no point with
  (`hullcheck.self_intersections`, vectorised, a grid of the faces' boxes).
  - A crossing counts when it lies farther than 1e-4 times the hull's length from the edges. The cruiser-stern trial
    hull's two sides overlap by about a micrometre at the stem: that is a touch, not a fold.
  - The quick check of the GUI leaves the test out above 400 000 faces, or when the faces lie so close that more than
    6 million pairs would be compared, and says so. All the trial hulls are checked or left out in under a second.
  - `python -m hullres.hullcheck <file>` runs the full test without limits.

### Fixed

- **The progress bar of a warm-started speed** (a fault listed in 0.12.0) counted the whole session's iterations, so
  a later speed started part-way along its bar. It now counts that speed's own iterations. A continuation still counts
  the whole solve.

### Verified (offline)

- `tests/test_results_leftovers.py` (8 tests):
  - the moving mean;
  - the shares;
  - the wall-time file of a solve with a retry, and of a continuation;
  - the figures and the HTML charts;
  - the CSV behind the pictures;
  - the layouts;
  - crossing faces (two boxes pushed through each other; a box inside a box and a sphere do not count; the limit of
    the quick check);
  - the warm-speed progress;
  - the sequence row of the set-up checks.
- `tests/test_mesh_sequence.py` (two new tests):
  - a coarse mesh whose drag has settled but whose vertical force still drifts goes on, and stops once it is steady;
  - a last mesh 3 mm away from the mesh before is solved once more from its own solution, and a last mesh that keeps
    moving ends unsettled after one repeat.
- The CSV writer ran on a copy of the cruiser-stern trial run: 16 pictures, 13 files.
- The crossing test ran on the five trial hulls: none crosses; two are too dense for the quick test.
- The full suite: 312 passed, 1 skipped.

### Not verified

- **No Fluent run of 0.14.0.** Not yet seen live:
  - the wall-time file and the share chart of a live solve;
  - a coarse mesh waiting for its attitude;
  - a repeated last mesh with Fluent's interpolation from the same mesh size.
- **The crossing test** has not met a hull that really folds through itself. Its tolerance (1e-4 of the length) is
  chosen, not measured.

## 0.13.0 — the self-propelled run: a body-force propeller disk and the self-propulsion point (11 November 2026)

The fifth step of the approved tow-tank plan. A run can carry a working propeller: a body-force disk loaded from an
open-water curve, and the rate of revolutions at which it carries the hull.

### Added

- **`propeller.model: disk`** (the Tow tank page: *Propulsion*, the hand, the open-water curve, the B-series inputs).
  - **Phase 1:** the bare hull until its drag has settled; its full post-processing stays the run's resistance.
  - **Phase 2:** the disk in the same session.
    - **The disk:** momentum sources with the Hough–Ordway distribution of thrust and torque, as Fluent expressions of
      `Position.x/y/z` and of two named loads that the run updates between blocks.
    - **The speed of advance:** from an inflow plane upstream, less the disk's own induction (actuator-disk momentum
      theory).
    - **The rpm loop:** relaxed, limited steps to T = R_T(SP) − F_D. F_D is from ITTC-78, with the form factor, and
      zero at ship scale.
    - **The load** is scaled to what the cells carry, by a `VolumeInt` report.
    - **The end:** the phase ends on the thrust balance and the steady drag together. It runs without the blow-up retry
      (a rollback would not restore the loads), and writes its state after every update and its own case and data.
- **Results.**
  - n, T, Q, P_D, t, w_T (thrust identity), J_T, η_0, η_H, η_R, η_D, with the loop's history.
  - Where they appear: `post/powering.json`, the *Self-propulsion point* section of the PDF and HTML, a slide in the
    deck, the Tow tank results card, and the rpm and P_D columns of a study's table.
- **Open-water curves** (`hullres/propeller.py`): a table, a CSV file, or the Wageningen B-series
  (`hullres/data/bseries.json`, 39 + 47 coefficients).
  - **Sources.** They were collected from three transcriptions that agree on every term, with two differences settled
    by the majority and a published value.
  - **Checks.** They reproduce the published values of Helma (2020) to every printed digit and those of Ekinci (2011)
    to three figures. The 1975 original was not available. The range of the series is enforced.
- **A refinement cylinder round the working disk** (three cells across its thickness, from the inflow plane to behind
  it).
- **Set-up checks:** tip immersion (failing below a tenth of a diameter, a warning within half the dynamic head), a half
  domain set by hand, an open-water curve that cannot be read, a mesh sequence or sweep with a working disk.
- **The solver's block loop** takes a hook between blocks (it steers the run and decides its end) and a name for the
  final case.
- **`tools/probe_disk.py`:** one short Fluent session reports what it offers for the disk (source terms and options,
  the expressions kept, the applied thrust of a 1 N test load), without iterating.

### Verified (offline)

- **The very expressions sent to Fluent**, evaluated in Python on a grid of cell centres: they carry the thrust and the
  torque (2 to 3 %), with the swirl the right way for both hands. The Hough–Ordway integrals are exact.
- **F_D** equals q S (C_TM − C_TS) of ITTC-78, form factor and allowances included.
- **The rpm loop** reaches the closed-form self-propulsion point on a plant with thrust deduction, a wake and a lag,
  without cycling, and gives t, w_T and η_R = 1 back.
- **The two phases on stand-ins for Fluent:**
  - the end rules, the scaling to what the cells carry, and the saved state;
  - phase 2 in its own folder, with the bare hull's case kept as the run's;
  - a disk that cannot be set, cannot be measured or does not act (the resistance stays and the reason is given);
  - a drag that cannot be read;
  - a re-post that keeps the point, and the sanity items.
- **The hook between blocks** on the mock Fluent session.
- **The set-up checks and refusals**, the inputs of the Tow tank page, the reports and the deck.
- Tests: The full suite (294 passed, 1 skipped) ran before the review fixes. After them, 12 test files ran and 129 tests passed: propeller, powering, page and help, reports, templates, studies, sequence, the fingerprint and stop tests, and the mock Fluent session. After the fixes from the live probe, the powering and propeller tests ran again: 22 passed (tests/test_powering.py now has 14 tests). New: tests/test_propeller.py (7 tests, the B-series against its published values among them) and tests/test_powering.py.

### Fixed after a review (before release)

- **The disk must be seen to act.**
  - Phase 2 does not start without the `VolumeInt` report of the applied thrust.
  - It ends with the reason when that report reads zero or nothing on two updates, or when the drag or the inflow plane
    cannot be read on three updates running. The run then has no self-propulsion point; it does not run on the
    first load.
- **Phase 2 has its own folder** (`solver/selfprop/`: report file, loop state, case and data). Before, it continued in
  `solver/` and its case became the run's, so a later post-processing would have read a self-propelled flow as the
  towed hull's. Now the run's case is the bare hull's.
- **The point stays with the run.** A post-processing of a run with a working disk keeps `post/powering.json`, and an
  earlier run's point is removed when a new one starts.
- **Sanity items** for the point: not settled, the load scaling at its limit, t or w_T outside 0 to 1, not computed.
- **The open-water file:**
  - a *Choose curve…* field on the Tow tank page;
  - a path relative to the project file is resolved;
  - the "table" choice says it lives in the project file.
- **The disk's refinement cylinder** keeps three cells across the disk at every mesh quality (it was scaled with the
  other boxes).
- **The probe** runs Fluent in `<run folder>/probe_disk/`, not in the run's `solver/`.
- **The disk's thickness and inflow plane** are part of the configuration's fingerprint, and the `powering` section is
  among the expert sections a template keeps.
- **The iterations:**
  - phase 2 defaults to `solver.iterations`;
  - the Ready line says "the bare hull at most …, then the working propeller at most …".
- **A stop pressed in phase 2** reaches the run. Save keeps the point reached; Discard keeps the bare hull's result
  and ends the run. Before, the stop went unrecorded and the later stages ran.
- **Phase 2's autosaves** go to `solver/selfprop/`, so `solver/` offers only the bare hull's states.
- **The folders handed to Fluent** are absolute.
- **The stored verdict.** The sanity verdict stored with the results includes the self-propulsion point. A point that
  was not computed keeps its reason through a later post-processing.
- **The fingerprint.** The disk's settings enter the configuration's fingerprint only for a run with a working disk.

### Checked live with the probe (11 November 2026, no iterations)

`tools/probe_disk.py` ran once in Fluent 2026 R1 on a finished half-domain run of the cruiser-stern trial hull (1.28
million cells, a mesh without the disk's refinement cylinder).
- **The source terms.** The momentum sources of the mixture phase take the disk's expressions (x-, y- and
  z-momentum), keep them as set, and switch on. The zone's own sources are inactive in a VOF case, as expected.
- **The expressions.** All five named expressions are kept. Fluent reports no single value for the three
  position-dependent ones, which is normal for an expression that varies in space.
- **The thrust report** (`VolumeInt` of the x-source over a zone) computes and follows the load: 0 N with no load, and
  0.163 N with a 1 N test load. That is 33 % of the half disk's share.
  - **Not explained yet.** The plane cut at the disk has a mesh spacing of about 9.8 mm, 1.8 times the 5.5 mm disk
    thickness. At that ratio the cells whose centres fall in the disk should carry about the full share on average.
    Cell layers that happen to straddle the thin disk could give less.
  - A mesh with the disk's refinement cylinder, and a second probe that also integrates the disk's volume, would
    settle it.
- **The inflow plane** is made and sampled.

**Two faults found, both fixed offline:**
- **The case has two fluid zones** (water and air). The disk was set on the first only, and its thrust was measured
  there only, so a disk reaching into the other zone would have lost that part without a word.
  - Now the sources go on every fluid zone, and the disk stays off if one zone refuses them.
  - The thrust is the sum of one report per zone; the one-zone form is the one checked live.
- **The inflow read 0.69 V, 0.5 D upstream, where the run's nominal wake at the disk plane gives 0.84 V.** The
  likely cause, not confirmed, is the plain mean over the plane's mesh points: it weights the dense cells of the hull's
  boundary layer, where the flow is slow. The hull itself covers only 2.1 % of that annulus. The two figures come from
  different planes, so part of the gap can be real flow.
  - Now the inflow is an area mean: the plane's values go onto the polar grid of the nominal wake, which leaves out
    the cells inside the hull, the cells without a flow sample near, and the cells in air.
  - Each update of the loop records the plain mean and the wetted share beside it. When the plane gives no speed of
    advance, the reason says what of the annulus was left out.
  - Because the effective wake and the rpm follow from this reading, the fault would have biased both.
- **The inflow plane is placed clear of the hull.** It moves towards the disk in steps of 0.05 D (not closer than
  0.2 D) while the hull covers more than 5 % of its annulus; the run records where it was.

### Not verified

- **No iterating Fluent run of 0.13.0.** The probe checked the set-up calls only. Untried live:
  - the sources acting while Fluent iterates;
  - the area-mean inflow and the per-zone reports (changed after the probe);
  - why the disk carried 33 % of its share on the probe's mesh, and how much of the inflow gap the averaging caused;
  - a full domain, and a mesh with the disk's refinement cylinder;
  - the disk in uniform flow against its open-water curve (plan check L4);
  - a self-propelled hull.
- **The inflow correction** is the on-axis induction of an actuator disk, applied to the mean over the annulus. The
  offline test only checks it against the same formula; only a disk in uniform flow in Fluent can test it.
- **The B-series' 1975 original** was not seen: the coefficients come from three later transcriptions, checked against
  published values.
- **What the model cannot give.** The relative rotative efficiency is 1 by construction for a disk loaded from
  open-water curves, w_T depends on the inflow model, and the values are at model scale (no ITTC-78 propulsion
  extrapolation).

### Not in this version

- **A self-propelled run cannot be continued, swept over speeds on one mesh, or solved on a mesh sequence.** It
  refuses these, and a study of speeds runs one self-propelled run per speed.
- **No ship-scale propulsion and no Reynolds correction.** The ITTC-78 propulsion extrapolation to the ship and the
  Reynolds correction of the B-series are not there.
- **No moving-reference-frame or blade-resolved propeller.**

## 0.12.0 — studies: speeds, conditions and hull variants in one table (11 November 2026)

The fourth step of the approved tow-tank plan. A study runs several designs of the project one after the other and
puts what they give side by side.

### Added

- **The Studies page and `hullres/studies.py`.** A study varies speeds, a table of conditions (speed, draught, trim,
  displacement) or hull files.
  - **Base.** The project as it is when the study is made is the base (design 1). Each design changes only what its row
    gives, and clears what its input replaces: a draught replaces the draughts at the perpendiculars, a speed in knots
    replaces one in m/s, and another hull leaves out the base hull's boxes, propeller position, centre of gravity and
    validation case.
  - **Running.** Each design runs in the run queue, in a folder of its own (`<work_dir>_studies/<study>/<nn>_<label>`),
    with one mesh or a mesh sequence. A study of speeds may run all of them on one mesh, as one speed sweep.
  - **States.** A design's state comes from its folder: a result whose configuration fingerprint is the design's own is
    *done*, a row changed since its run says so, and otherwise the queue entry's state is shown. *Run again what failed
    or was stopped* puts those designs back in the queue.
  - **Results.** The design table gives the resistance, C_T, C_F, effective power, sinkage and trim of the free hull,
    the ship's values, the verdict, cells and iterations. Curves draw the resistance, sinkage and trim against speed or
    design.
  - **Compare with the base:** the same picture of design 1 and of the selected design side by side.
  - **Load into the pages** loads a design's configuration (its folder included) into the pages.
  - **Export:** CSV and Excel (folders relative to the study) and a curves picture. XlsxWriter (BSD licence, already
    installed with python-pptx) is now a declared dependency.
- **The run queue** can put an entry into a folder it is given (the designs keep their folders whatever the queue's
  numbering), and has a fourth kind, the mesh sequence.
- **Warm start of a speed sweep** (`sweep.warm_start`, default true). Each speed starts from the solution of the speed
  before; Fluent's iteration count then goes on, and the solve takes it as its starting count. Not with interface
  adaption; each point records its start.

### Verified (offline)

- A study's rules and inputs: what it refuses, what each kind of input replaces, nothing changed in the base.
- The designs on a real run queue:
  - jobs in fixed folders, nothing put in twice;
  - done, failed and waiting states, and the failed design put back after the queue list was cleared and its numbers
    used again;
  - a changed row not shown as done;
  - a study of speeds on one mesh mapped back to its designs by their speeds;
  - the CSV, Excel and curves outputs.
- The warm start on stand-ins for Fluent: the seeds of the iteration count, the cold start without it and with interface
  adaption, and the convergence marks on a count that goes on.
- The Studies page (make, run, load, export, compare); every card's help; the page at 1536 × 780.
- Tests: 280 pass and 1 is skipped (the flow-field test that needs a real case), the scripted GUI run included. The full suite ran once with 279 passed and 1 failed: an older test's stand-in for the speed retargeting did not take the new warm-start argument. It was updated and its file run again, so the real solve loop now also runs a warm-started sweep there. After a
  review, four fixes (below) with their tests; the touched files run again (46 passed). New: tests/test_studies.py (8 tests); the Studies page in the help test.

### Fixed after a review

- **A design run again that then failed showed its old result as done.** A result now counts as a design's own only
  when it is newer than the design's last queueing.
- **The page lost its study once a design was loaded into the pages.** It now keeps showing the study that the loaded
  design belongs to.
- **The base's speed sweep leaked into the designs.** A design is one condition and never runs the base's sweep.
- **A ship-speed study at a scale, on one mesh, found none of its points.** The speeds are now compared as the model's,
  or by Froude number.
- **The table of conditions** has a hull-file column.

### Not verified

- **No Fluent run of 0.12.0.** A warm-started sweep has not run live; every speed sweep now starts warm by default
  (`sweep.warm_start: false` gives the clean start of 0.11.0).
- **The progress bar of a warm-started speed** counts Fluent's iterations of the whole session, so a later speed starts
  part-way along its bar.

### Not in this version (planned for the study manager)

- **Compare view.** It shows pictures side by side, each on its own colour scale. The approved plan asks for 3-D views
  with linked cameras.
- **Parallel designs.** Designs run one at a time (several Fluent sessions at once wait for the licence count).
- **Powering studies, DOE and optimisation:** these come with the propeller and optimisation versions.
- **The study in the reports.** A study has no report or deck of its own yet (each design has its own; the study gives
  CSV, Excel and the curves picture).

## 0.11.0 — the mesh sequence: coarse to fine, with free sinkage and trim (11 November 2026)

The third step of the approved tow-tank plan. A run can be solved on several meshes, coarse to fine, each started from
the one before, with the hull moved between them to the sinkage and trim its forces give, so the last mesh is solved
where a free model floats. Every rule is relative to the hull: steps are limited by its draught, the attitude is
settled against its length and its own sinkage and trim.

### Added

- **Mesh sequence** (`hullres/sequencing.py`, stage `sequence`, `sequence:` in `config.yaml`, *Mesh sequence* on the
  Tow tank page, a queue kind):
  - five meshes by default, size factors 2.52 to 1.0 (the cells about doubling per mesh);
  - each started from the one before through Fluent's interpolation file;
  - the coarse ones stopped by the steady-drag check with a looser tolerance and an iteration cap;
  - the last one is the run's own, in the run folder.
- **Free sinkage and trim between the meshes**:
  - a Newton step on the total vertical force and pitch moment about G against the weight at rest, with the
    hydrostatic stiffness of the pose and the tow force's moment;
  - loads averaged over whole periods of their oscillation (at least the steady-drag window), steps limited to a quarter
    of the draught;
  - the domain built again around the moved hull.
- **What the coefficients are measured against**: the reference values of the hull at rest, and the centre of gravity
  fixed to the ship (`stability.x_body`). The free sinkage and trim are reported against the hull at rest (the pose
  plus the rest of the imbalance), and the hydrostatics and stability in the reports are those at rest.
- **Resume**: an interrupted sequence goes on from its next mesh when run again with the same set-up.
- **Reports**: a *Mesh sequence* section in the PDF and HTML and a slide in the deck (the meshes, where each was solved
  and where its forces pointed, the drag over all meshes with the changes marked); "Solved at" in the hull section; a
  row on the Tow tank results card; a sanity rule when the sinkage and trim have not settled between the last two
  meshes.
- **The blow-up check after an interpolated start**: Fluent scales the residuals by their first iterations, which are
  then those of an already good field, so for such a start the check watches for not-a-number values and a runaway
  drag, not the size of the scaled residuals.

### Verified (offline)

- **Pose round trip.** A pose sunk 12 mm and trimmed 0.5 deg comes back from the hydro stage exactly, and the stern
  keel and the displaced volume are where they should be.
- **Newton step.** With a constant extra force and moment, the poses settle in three steps to where buoyancy and
  weight balance (the residual below 0.1 % of the force).
- **The whole sequence on stand-ins for the geometry service, Fluent Meshing and Fluent** (the hydrostatics real):
  - the interpolation between all meshes, and the coarse stop settings;
  - the hull moved once and then kept, and the last mesh in the run folder;
  - a resume after a crash at the third mesh, a fresh start after a change of set-up, a failed interpolation, the hull
    fixed.
- **Reports, deck and page.** The reports and the deck built from a sequence run; the Tow tank page's switches, run and
  queue; the Run card in the window at 1536 × 780.
- Tests: 272 pass and 1 is skipped (the flow-field test that needs a real case). The full suite did not pass in one go: it ran once with 267 passed and 3 failed. Two failures were tests to bring up to date (the help of the new switches; a fourth kind of queue run), fixed and run again. The third was the scripted GUI run's native abort; it passed three times on a fresh test folder. After a review, the files touched since were run again (95 passed). New: tests/test_mesh_sequence.py (11 tests, two of them the real post stage on a mock Fluent session for a posed hull), and the Tow tank sequence switches in tests/test_quick_queue_mesh.py.

### Fixed after a review

- **Continuing or re-posting a sequence run.** These use the run's own configuration, and they would have put the
  centre of gravity back over the pose's centre of buoyancy and dropped the record of the sequence. The post stage now
  takes the ship-fixed G and the record from the run folder itself; tested with the real post stage on a mock session.
- **The command line.** With `sequence.enabled`, it now runs the sequence by default, as the Tow tank page does.
- **Templates and progress.** Templates carry the `sequence` section, and the progress names the stage.
- **The sinkage and trim handed to the next mesh.** They are averaged over whole periods of their oscillation when it is
  slower than the window. A replay of the stored Wigley history showed the steady-drag check would stop no coarse mesh
  inside the start-up oscillation (it fired at iteration 788 and later; the 600-iteration cap comes first).

### Not in this version (planned for the sequence)

- **Stopping a coarse mesh.** It stops on its drag (or the cap), not also on its sinkage and trim settling.
- **The last mesh.** It is not repeated when the attitude has not settled; the sanity limits say so instead.
- **The Results page and the set-up checks.** The Results page has no card of the sequence (the reports and the Tow tank
  card have it), and the set-up checks do not mention it.
- **The report table** has no wall time per mesh (it is in `sequence_results.json`).

### Not verified

- **No Fluent run of 0.11.0.** Not yet seen live:
  - Fluent's interpolation commands (the settings API of the installed PyFluent, with the fields Fluent offers);
  - the residuals after an interpolated start;
  - the time a sequence saves against one mesh;
  - the free surface after the hull has moved.

  If the interpolation fails, a mesh starts from the flat initialisation and the table says so.
- **The quasi-static attitude** has not been compared with measured sinkage and trim (the Wigley data, or a KCS, would
  do).
- **The scripted GUI run's native heap abort** (known since 0.9.0, at the same driver line) came back 3 times out of 3
  on the test folder as older runs had left it. With that folder moved aside it passed 3 out of 3: fresh, on its own
  results, and with the old folder's configuration file copied in. Which of the old files brings it on was not found. The cause is still unknown; the old folder is kept as `runs/gui_smoke_before_011` for the
  search.

## 0.10.1 — tow-tank results: the PowerPoint deck, the fastest flow, sinkage and trim per iteration (11 November 2026)

The second step of the approved tow-tank plan (its reports, plots and scenes). Every rule is relative to the hull at
hand: the fastest flow is judged against the ship's own speed, the sinkage and trim use the hull's own hydrostatics.

### Added

- **PowerPoint deck** (`hullres/report_pptx.py`, python-pptx 1.0.2, MIT, a new dependency): written at the end of
  every run with the other reports and by *Build reports* (`report.pptx`, default true). A title slide, the conditions,
  the key results with the verdict and the convergence marks, then one picture per slide (hydrostatics, convergence,
  forces, sinkage and trim, every view on the geometry, the free surface over the wave profile, y+, a speed sweep), the
  checks; every caption in the slide notes; the document properties from the report cover. *Open PowerPoint* on the
  Results page, *Open the PowerPoint* on the Tow tank page; a PowerPoint switch beside the PDF and HTML ones.
- **Fastest flow in the domain**: a Fluent report definition (largest velocity magnitude over the fluid zones) monitored
  with the forces; a sanity rule (above 10 times the ship speed: *check*); its own chart in the HTML report; a row in the
  Solve page's live table, the Tow tank results card, the reports and the deck. The blow-up check does not judge it.
- **Sinkage and trim at every iteration** (`stability.attitude_history`): from the vertical force, the pitch moment
  and the resistance the solver monitored, with the linear hydrostatic response of the final estimate (the tow force's
  moment included), ending on it; `post/attitude_history.csv|png`; how much they still moved over the steady-drag
  window (`results.attitude_history`), in the PDF, HTML and deck.
- **Charts**: the moving mean of C_d and C_f over the steady-drag window; the vertical-force and pitch-moment
  coefficients with the fastest flow (`forces_history.png`).
- **Scenes**: the hydrostatics picture of the hydro stage (`hydro/hydrostatics.png`: B, F, M, G, the main values); the
  free surface from above over the wave profile on one x/L axis from the stern (0) to the bow (1), with the centre line
  of the domain ahead of and behind the hull (`free_surface_profile.png`, the profiles as CSV); the wall y+ on the hull
  with its mean printed (`views/hull_yplus.png`, also in the PDF and HTML y+ sections).
- The Tow tank results card shows the mean wall y+ and the fastest flow.

### Fixed

- The Tow tank page's results card failed on a stored run: it read the project entry of the results as a dictionary,
  while the post stage stores the project's name. Found while taking the screenshots of this version; a test reads a
  stored run now.
- The card's report button opened the alphabetically first PDF of the report folder; it opens the newest now.

### Verified (offline)

- The sinkage/trim history against closed-form changes of force, moment and tow moment on a box hull; on the stored
  3000-iteration Wigley run it settles at 5.6 mm and 0.006 deg (the band over the last 200 iterations 0.005 mm).
- The new figures, the PDF (27 pages), the HTML and the deck built from a copy of the stored fast-transom run; the deck
  opened in PowerPoint and exported slide by slide (27 slides); the new captions found in the PDF text and the HTML.
- The two changed cards in the window at 1536 × 780; the scripted GUI run with the deck and its button.
- Tests: 260 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included; new tests/test_tow_tank_reports.py (12) and a results-card test in tests/test_quick_queue_mesh.py; one older test now switches the deck off (it expected the HTML report's message to be the last one).

### Not verified

- No Fluent run of 0.10.1: the fastest-flow report definition (a volume report, maximum of the velocity magnitude)
  has not been created in a live session; if Fluent refuses it, the run goes on without it and says so in the log.
- A deck from a scaled run in sea water (the rows are tested on synthetic results only).

### Not in this version (planned under the same work package)

- The pressure/shear share and wall-time charts; the moving mean in the interactive HTML and the GUI's live charts;
  CSV of every scene's data; scene-and-plot layouts in the GUI.

## 0.10.0 — the Tow tank page: a towing-tank run in four steps (11 November 2026)

Asked for by the user: the workflow of a commercial "virtual tow tank" CFD template, built in this program's own
design on its own pipeline (the first of six steps of the approved plan). Every rule is relative to the hull at hand.

### Added — the Tow tank page (the first page; it replaces Quick start)

- Four steps on one page: **1 Hull** (open, *Check the hull*, the axes), **2 Conditions** (a tree of the inputs: scale
  ratio, half/full model, water type and temperature or own values, floating position as draught and trim / draughts
  at AP and FP / displacement, speed or a resistance curve with the speed given for the model or the ship, the
  propeller plane), **3 Run** (mesh quality, cores, iterations, *Run tow tank*, *Add to the queue*), **4 Results**
  (the main numbers of the last run, the verdict, the way to the Results page and the report).
- Beside the inputs, what they give, updated as you type: the scale used, LOA, B, depth, waterline length, draught,
  trim, displacement, LCB, the water's density and viscosity, the model's (and the ship's) speed, the Froude and
  Reynolds numbers, the domain and why; the Froude number in red above 0.4 with the reason.
- The guide: a "Tow tank" group in the help panel; every input is explained and its link opens the page at that
  input (selected, scrolled to, the cursor in it, marked for a moment).
- The 3-D view on this page shows the hull and its water plane, not the domain.

### Added — the inputs behind it (hullres/tank.py)

- **Water by type and temperature**: the ITTC fresh-water and standard-seawater tables (7.5-02-01-03, 2011), 0.1 to
  50 °C, interpolated; a table of your own (CSV); or own values. Every stage reads the result where it always has.
- **Scale ratio λ**: a ship-size file runs as its model; a speed may be given for the ship (V/√λ on the model, the
  same Froude number); ITTC-78 to the ship with the same λ. Changing λ on the page keeps the ship's condition.
- **Draughts at the perpendiculars**: they give the trim and the waterline, both draughts reproduced exactly.
- **Automatic half or full domain** (`domain.symmetry: auto`, now the default): half only for a symmetric hull in a
  symmetric flow.
- **Froude-number limit** in the set-up checks (warning above 0.4); the checks also say which water and scale the run
  uses.

### Added — hull check (hullres/hullcheck.py) and templates (hullres/templates.py)

- *Check the hull*: holes, non-manifold edges, inconsistent normals, after the clean-up the hydro stage applies;
  zero-area or duplicate faces and a millimetre-sized file as notes; the places marked in the 3-D view; a surface mesh
  repaired into a new file. On the trial hulls it finds the one non-manifold edge of the pointed-stern whole hull that
  stopped its hydro stage live, and passes the other hulls.
- Templates: *New from template…*, *Save as template…*, *Template folder…* in the Project menu; a built-in template.

### Fixed

- Two native crashes of the GUI found while building the page, both reproduced and avoided: changing the page's
  results card inside its own show event made the layout recurse until the process died; refreshing it from the
  pipeline's stage callback brought on the scripted run's heap abort every time. The card now refreshes after the
  event, only when the results file is new and the page is shown.

### Verified (offline)

- The water tables against the procedure's values at whole degrees and between them; the scale round trip on the
  Wigley (length, volume, speed, Froude number); the draughts at both perpendiculars to 1e-9 m; the automatic domain on
  a symmetric and an asymmetric hull, with heel and with a propeller model; the set-up checks of a scaled sea-water run.
- The page in the window at the user's screen size; the scripted GUI run with the page, the hull check, a guide link
  and a saved template (130 checks).
- Tests: 247 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included; new tests/test_tow_tank_inputs.py (23), tests/test_templates.py (5), and the Tow tank page tests in tests/test_quick_queue_mesh.py.

### Not verified

- No Fluent run of 0.10.0: a run at a scale ratio, in sea water or with draughts at the perpendiculars has not been
  computed live (the hydro stage and the checks were run offline).
- Self-intersections of faces that share no edge are not checked.
- The GUI's native heap abort (0.9.0) is avoided, not explained.

## 0.9.2 — a blow-up is retried more gently; an unsettled drag is said on the summary (11 November 2026)

Asked for by the user after a live rerun of the cruiser-stern trial hull. Both changes are general rules for any hull.

### What the live rerun showed

- The cruiser-stern trial hull (half hull, the same mesh of 1 281 405 cells as its first run) was run again with the
  pseudo time-scale factor halved (0.1 -> 0.05) for 200 iterations, the same pseudo-time as the first run's 100. It
  did not blow up: the largest scaled residual stayed below 0.1 (0.086 at the end), where the first run blew up from
  about iteration 85. That blow-up came from the pseudo-time step, not from the mesh.
- After 200 iterations the drag was still falling (C_d 0.0101 at iteration 140, 0.0070 at 200), yet the summary gave
  24.8 N with the verdict 'plausible' and no word that the value had not settled.

### Added — a retry after a blow-up

- **`solver.divergence_retry`** (on by default; `max_retries` 2, `factor` 0.5). While the solve runs, the data of every
  healthy block end (no condition of the divergence rule holds on its own) are saved and the last two are kept in
  `solver/rollback/`. When the divergence check fires, the solve reads the older one back, halves the pseudo
  time-scale factor (read back to confirm it was set) and carries on; the iteration count of the solve stays. The
  replaced iterations leave the live convergence marks, the transcript history and the report-file history, and the
  residual rule starts afresh from the state read back, with its start-up grace. A state that cannot be saved leaves
  the solve alone (no retries then); a state that cannot be read back, a blow-up before the first healthy block end, or
  the retries used up end the solve as before, with the statement and what to do. Not used with interface adaption
  (the mesh changes as the solve runs). The reports' convergence section and the sanity verdict say that it happened.
  On the Solve page: 'after a blow-up, go back to a healthy state and retry with half the time-scale factor'.

### Fixed — an unsettled drag on the summary

- **A 'Steady drag' check.** When the steady-drag check has not held (or there are too few iterations to judge), the
  verdict is 'check' and the summary says by how much the drag still varies and drifts, and that the resistance given
  is not a settled value. The converged Wigley run (3000 iterations) passes ('the drag has settled'); every shorter
  live run is marked.
- The verdict is worked out with the current limits whenever a report is built or the Results page is shown (it was
  the one stored by the post stage, so a rebuilt report kept an older verdict).

### Fixed — histories and the transcript

- A lower iteration number in the transcript, the report file or the live monitor drops only the iterations it
  supersedes; before, the transcript parser kept only the last run and the monitor started again. A re-initialised run
  (from 1) is handled as before.
- The transcript parser reads residual lines with not-a-number or infinite values (`nan`, `-nan(ind)`, `inf`,
  `1.#QNAN`). Such lines were skipped before, so the not-a-number rule of the divergence check could not see them.
- The help page on diverging solves still described the rule of 0.9.0 (above 0.1, a hundred times its low, for twenty
  iterations); it gives the current rule and the retry.

### Verified (offline)

- With a fake Fluent session that keeps an iteration counter, writes data files and reads them back: a blow-up after
  iteration 80 is found at the block end of 100, the solve goes back to 60 with the factor 0.05 and ends at 200 with
  no value of the replaced stretch in any history; retries used up, a state that cannot be saved, a state that cannot
  be read back, a blow-up before the first block end, interface adaption and the switch turned off all end as before.
- Replayed on the recorded live histories: the cruiser-stern blow-up is found at the block end of 100 and the retry
  goes back to iteration 60; every block end of the five other live runs is healthy and none of them retries.
- The verdicts of the eight stored live results; the rebuilt report of the rerun opens with the CHECK box.
- Tests: 218 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included; new tests/test_divergence_retry.py (7 tests) and two new tests in tests/test_live_findings.py.

### Not verified

- The retry has not run live. Saving the data at every healthy block end, reading them back in the same session,
  Fluent's iteration numbering and its residual scaling after that read follow Fluent's documented behaviour but are
  unproven. The first live check: the original cruiser-stern project (time-scale factor 0.1) with the retry on.
- Whether Fluent prints not-a-number residuals at all; it may stop with its own error first, which ends the solve as
  before, without a retry.
- The time that saving the data at every block end costs on large meshes.

## 0.9.1 — what live runs of three new hulls found (11 November 2026)

Asked for by the user: live 100-iteration runs of three new trial hulls (a full-form cargo hull, a cruiser-stern hull
and a fast transom hull, made for the purpose), every stage looked at, and fixes that hold for any hull. Every fix is
a general rule; nothing is tuned to these hulls.

### Fixed — the geometry stage

- **Faces are labelled from their own plane.** The geometry service reports bounding boxes for faces trimmed by
  free-form hull edges that are loose by up to a millimetre or more (0.2 mm across the still-water face and 21 mm
  sideways on the fast transom hull), over the 1e-5 L the labelling allowed. The still-water face fell into `ship`,
  `midplane_finer` was lost, and the mesh stage stopped ("no label 'interface'") — for whole hulls and half hulls
  alike. A planar face is now labelled from a point on it and its normal; the bounding box is the fallback
  (`_axis_plane`, also for the centre-plane imprint).
- **A whole hull is no longer split at the centre plane.** On the full-form hull the split left unequal halves
  (0.8488 / 0.8459 m³) with a sliver face, and the subtraction failed ("empty (complete) subtraction"). The whole hull
  is now subtracted from the half-domain blocks, which cut it at the centre plane themselves. When a whole hull comes
  as several bodies, a body lying on the port side (the port half of a hull in two parts, or an appendage whose
  starboard twin is in the file) is left out, since the half domain holds only the starboard side. It is judged from
  the body's own width, so a thin skeg, fin or rudder on the centre plane is always kept.
- **The geometry service is ended after the stage.** Each run left one `Presentation.ApiServerCoreService` process
  (about 200 MB) running: the close call returns without ending it. It is now ended when it outlives the close.
- **The hull-extent check** compares the CAD hull only with a separate `hull.mesh_file` (5 % of the length): when the
  hydro stage tessellates the CAD itself the two are the same hull, and the loose CAD boxes raised a false warning.
- `config.yaml` carried two duplicate keys (`propeller.placement`, `mesh.hull_prisms.auto`, same values); removed.

### Fixed — divergence and results that cannot be right

- **The divergence check catches a late, fast blow-up.** The cruiser-stern run diverged at iteration 87: the scaled
  residuals jumped from 0.16 to 6.6 and the drag ran from +0.009 to −1.17 within 13 iterations; the old rule (100 x the
  lowest residual for 20 iterations) never fired and a report with R_T = −4127 N was written. New rules: a scaled
  residual above 1 and above 10 x its recent low for 5 iterations, or the drag growing at every one of 5 iterations to
  more than 10 x its typical size. Replayed on the recorded histories: on the cruiser run the rule fires from
  iteration 92 on (not yet at the check of iteration 80), so the check at the end of that block (iteration 100) stops
  the solve and no post-processing or report is made from it; the converged Wigley run (3000 iterations), the transom
  run (300, oscillating transom wake) and the fast transom and full-form trial runs (100) are never flagged.
- **Physical sanity limits** (`hullres/sanity.py`): the resistance must be positive and 0.7-25 x the ITTC-57 friction
  line (above 6 x it, or outside 0.5-2 x the Holtrop-Mennen estimate of the same hull: check), the friction
  0.5-2 x that line, the flow's vertical force below 25 % / 60 % of the buoyancy at Fn < 1, the
  sinkage and trim estimate below 25 % / 60 % of the draught and 3° / 10°, the wetted area 0.8-1.25 x the static one,
  the wake -0.1 to 0.8, no scaled residual above 1 at the end. The verdict (plausible / check / not valid, with the
  reasons) opens both reports and the Results page's bottom line; a sinkage and trim outside the limits is not shown.

### Added — the hull y+

- **The y+ recommended for a hull**, worked out from its own numbers (`yplus.recommend_yplus`): wall functions with
  the target raised for a sweep's lowest speed and for the Reynolds number at full scale, or a wall-resolved first
  cell when the boundary layer is too thin; the other approach as the alternative, with notes for full forms, immersed
  transoms and long parallel bodies. In the set-up checks and on the Mesh page.
- **Custom settings that keep the y+ set**: 'use exactly this target y+' (`mesh.hull_prisms.target_mode: exact`) and
  'Use recommended'. Without them the target is adjusted for the Reynolds number and the mesh quality. An exact target
  still gets the number of prism layers that carries the stack to the hull face size (a wall-resolved y+ 1 gets
  about 34 layers, not the default count).

### Found, not changed

- The cell-count estimate was 36 % low on the fast transom hull and 45 % high on the full-form hull.
- A whole hull with a pointed stern fails the hydro stage's watertight check (one edge of the tessellation shared by
  four triangles at the stern foot); its half hull passes. The trial hulls come with half files.
- PyFluent warns that the solver sets the iteration count through a deprecated setting.
- The meshing log carries long-standing warnings (stair-stepped boundary layers at 14-18 places, the BOI selection
  re-read); they appear in the earlier, stable live runs too.
- Why the cruiser-stern solve blew up is not established: one column of free-surface cells 0.9 m off the side near
  the stern; the still-water mesh there looks regular.

### Verified

- Live, Fluent 2026 R1, 100 iterations each: cruiser stern (half hull, before these fixes): every stage ran, the
  solution diverged at iteration 87 (the case for the new divergence and sanity rules); fast transom (whole hull, with
  the geometry fixes): every stage, 2.85 M cells, results plausible, wall y+ 51 for a target of 50. Full-form cargo hull (whole hull, with the geometry fixes): every stage, 2.87 M cells (the estimate said 5.2 M), 35 min; after 100 iterations C_T 0.038 is still falling from the start-up (8.5 x the Holtrop-Mennen estimate, 12 x the friction line), which the new 'check' limits mark; wall y+ 68 for a target of 50, because this unsettled flow has 1.9 x the friction of the ITTC line the first cell is sized from.
- On the geometry service (no Fluent): every planar domain face of the fast transom and full-form whole hulls (32 and
  31) labelled from its plane, none from its box; a whole hull in two halves with a thin fin on the centre plane: the
  port half left out, the fin kept and labelled `ship`, every label present, no service process left behind.
- The rebuilt reports open with the verdict: a red NOT VALID box for the diverged cruiser-stern run, a CHECK box with
  both reasons for the unsettled full-form run.
- Tests: 209 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included; new tests/test_live_findings.py (24 tests) and tests/test_geometry_labels.py (4).

### Not verified

- No live run after the divergence, sanity and y+ changes: they act after the solve or before the mesh, and were
  checked on the recorded runs.
- An exact y+ target, and a wall-resolved y+ 1 prism stack, have not been meshed live.
- The divergence stop has not yet happened in a live solve, nor in a continued solve (the `continue` stage).
- The rule for a whole hull in several bodies was checked on files made for the purpose (two hull halves; two halves
  and a centreline fin), not on a client's hull.
- The cruiser-stern divergence was not rerun with a smaller time-scale factor.

## 0.9.0 — the flow around the hull: sections, vorticity, streamlines (11 November 2026)

Asked for by the user ("streamlines, vectors and contours, not just along the flow, in different sections of the
hull"), as the first part of the plan in `hullres_gap_analysis_NAPA_STARCCM.md` (post-processing first). Verified
without a Fluent run: the flow is read from the case and data files of the two runs already made (Wigley, 3000
iterations; transom hull, 300 iterations).

### Added — the flow read back from the case and data

- `hullres/flowfield.py` reads `solver/<project>_final.cas.h5` / `.dat.h5` with VTK's Fluent reader, without a
  licence, in a separate process (about 20 s and 1-2 GB for 1.5 million cells), merges the cell zones, takes the
  still-water head off in every cell and samples: nine transverse sections, the centre plane, four depth planes,
  the propeller plane and disk, boundary-layer profiles at four stations (from the cells as Fluent stored them),
  and 3-D streamlines from the bow and the bilge. Kept in `post/flowfield.npz`.
- The post stage does it by itself (`post.flow_field`, default on); for speed-sweep and refinement points only when
  `post.flow_field_studies` is set. `python -m hullres.flowfield <run folder> [--views]` for a folder solved before.
- A flow file read from an earlier solve than the one in the folder is not shown (`flowfield.load_current`).

### Added — views, reports, GUI

- Seven views (`hullres/flow_views.py`): streamlines around the hull (two 3-D renderings), flow through transverse
  sections with the secondary flow, axial vorticity in the sections, the centre plane with u/V and the pressure of
  the flow, four depth planes, the flow into the propeller disk with the wake harmonics at 0.7 R, and the boundary
  layer on the side with δ99 against a flat plate.
- Both reports have a section **Flow around the hull**.
- Results page: card **Flow around the hull** browses the planes (plane, position, colour, arrows; the value under
  the mouse), and *Read the flow field* reads it for the folder; refused while a run is going. Help topic and three
  glossary terms (axial vorticity, boundary-layer thickness, wake harmonics).

### Changed — the GUI opens with no hull

- The window opens empty instead of with the Wigley demo loaded. A hull is loaded at start only when it is asked for:
  `--hull <file>`, `--demo` (the Wigley), or a project file named on the command line. The command-line pipeline's
  `config.yaml` still names the Wigley as its demo. A run cannot be started before a hull is open.

### Fixed on the way

- `vtkCellCenters` puts about a third of the polyhedral cells' centres metres away; the cell centre is now the mean
  of the cell's nodes (the pressure of the flow was speckled with it).

### Not verified

- No new Fluent run. The post-stage hook runs the reading after the surfaces are exported, while the Fluent session
  of the post stage is still open; on a machine short of memory the reading (1-2 GB) may fail, and the views are
  then skipped with the reason. The transom pictures are of a solve that had not converged (300 iterations).
- The vortex views were checked on the Wigley and the transom hull only; a full-form hull with strong bilge
  vortices (KCS-like) has not been looked at.
- The scripted GUI test still ends now and then with a Windows heap-corruption abort a few steps after its dry-run
  pipeline (seen twice with 0.8.0). With the flow card in the window it happened in 5 of 24 runs, without it in 0 of
  10. The damage appears in code 0.9.0 did not change, and the card alone runs clean; the cause is not found.

## 0.8.0 — continue a solve, run queue, quick start, a look at the mesh, report cover (10 November 2026)

Asked for by the user after 0.7.0. Everything here is verified without Ansys (165 tests, the 126 checks of
the GUI driver, which now runs a two-entry queue and draws a mesh); none of it has been run in Fluent. What that
leaves open is listed at the end.

### Added — continue a solve

- **Continue the solve** on the Solve page (card 'Run') adds iterations to the solve saved in the output folder:
  Fluent is started, the case and data are read, and the solver goes on. Nothing is set up or initialised again.
  It starts from the state the solve ended with (finished, stopped with 'keep', or ended by the convergence policy)
  or, when the solve did not end properly, from the last autosave. Command line:
  `--stages continue,post,report --iterations 1000` (`hullres/solver_pyfluent.py`: `find_restart`, `continue_case`).
- The history carries on: the report file of the continuation is merged into `coefficients.out`, the transcripts of
  the two Fluent sessions are read as one history, and the two convergence checks judge the whole run. The progress
  counts on from the saved iteration (iteration 301 of 1300).
- The pseudo time-scale factor of 'Run settings' is applied, so a restless solve can be continued more gently.
- Nothing is lost: the state a continuation started from is set aside until the new case and data are written; a
  continuation that is discarded, fails or diverges leaves the earlier result, its manifest and its report file as
  they were. Only files written after the case was last set up count as a saved state, and continuing is refused
  when the mesh was generated again after the solve.
- The reports say when a solve was continued, and from which iteration.

### Added — run queue

- The Solve page has a card **Run queue**. 'Add this set-up to the queue' stores a complete copy of the set-up with
  its own output folder (`<output folder>_queue/<nn>_<name>`); change the draught, the speed or the hull and add
  again. 'Start the queue' runs the waiting entries one after the other: one run, a speed sweep or the refinement
  study each. An entry that fails is marked and the next one starts; Stop… or Terminate… ends the running entry and
  leaves the rest waiting. The list is kept when the program is closed (`~/.hullres/run_queue.json`); every finished
  entry is in the run database of the Runs page; 'Load into the pages' opens an entry with its results
  (`hullres/runqueue.py`).

### Added — being told when a run ends

- When a run with Fluent stages (or any run longer than a minute) finishes, fails or is stopped, and when the queue
  ends, a Windows notification appears and the taskbar button flashes until the window is looked at; a sound can be
  added. Two tick boxes on the card 'Run', remembered (`hullres_gui/alerts.py`).

### Added — a look at the mesh before the solve

- The Mesh page has a card **Look at the mesh**: after meshing, the surface mesh on the hull and two cuts through
  the volume mesh, the centre plane and the still-water plane, are drawn in the 3-D view with their cell edges; the
  outer boundaries can be added. The face zones are read from Fluent's mesh file without Fluent
  (`hullres/meshview.py`, about one second for the 1.5 million-cell mesh of the live transom run). A run that ends
  with the mesh shows it at once. The card stays usable while a run is going.
- New dependency for this: `h5py` (extra `gui`).

### Added — the Quick start page

- A first page with the five answers a first run needs: hull, draught or displacement, speed (one speed or a
  resistance curve), mesh quality, cores and iterations, and Run or 'Add to the queue'. The line 'Ready?' says what
  is missing. Every value is the value of the detailed page it belongs to; the other pages are unchanged and keep
  their numbers 1 to 10 (`hullres_gui/panels_quick.py`).

### Added — report cover details

- Title, client, project number, revision, prepared by, checked by, approved by, the date and a client logo (PNG or
  JPEG) for the cover of both reports; on the Results page under 'Cover details', in the project file under
  `report:`. Empty entries are left out (`hullres/report_cover.py`).

### Changed — the help texts were reviewed item by item

- All 454 explanations of the '?' of the cards were checked against the code, the reviewed glossary and the help
  strings of the installed PyFluent settings; 56 were corrected (`hullres_gui/help_items.py`). The main ones: the
  wave zone of a sweep is sized for the highest speed, not the lowest; 'Drag force [N]' on the Solve page is the
  force on the half hull in a half domain; the convergence band is the whole range over the window; INSTALL MISSING
  runs `uv sync`, which brings the whole environment in line with the lock file; the advanced Fluent settings now
  say what the program does with each setting where the meaning of a Fluent option could not be confirmed.
- The same wording was corrected in the glossary (cells per wavelength, the y+ rise above Re 10⁷, the C_W estimate)
  and in the rule texts of the mesh sizes (`hullres/autosize.py`), which named the lowest speed.
- 8 new cards have their entries (`hullres_gui/help_items_quick.py`), 11 new topics in the library.

### Changed — the propeller plane in the 3-D view

- The name tag ('propeller plane D …') that 0.7.0 drew on every page is out of the normal picture: the user found
  it out of place. The amber disk is drawn on the Domain & BOI page, where it is set, and coloured by the wake on
  the Results page. 'Propeller' in the action bar and 'Show in the 3-D view' still zoom on it from any page and show
  its name and diameter, until the next Fit, Fit hull or change of page.
- While the mesh is shown, the refinement boxes with their handles and the draggable water plane are hidden too.

### Changed — packaging

- `uv.lock` was regenerated with uv (h5py added, version 0.8.0) and passes `uv lock --check`; the hand edit of the
  version line in 0.7.0 is gone.

### Not verified

- Nothing of 0.8.0 has run in Fluent. For **continue** that means the step where Fluent reads the case and data and
  iterates on: the names of Fluent's autosave files, whether the iteration count goes on from the saved one, and how
  Fluent treats the report file in the new session are handled for the variants that can occur (the tests cover
  them with a mock session), but only a live continuation proves them. The 300-iteration transom run of this morning
  can be continued as that proof.
- The mesh picture was verified on the real mesh file of that run (half domain). A full-domain mesh and a mesh
  written in another working unit were tested with a synthetic file only.
- The Windows notification call was run once for real without an error; whether Windows displayed it was not seen.
- The scripted GUI run aborted twice with a Windows heap error during this work and then ran 32 times without one
  (26 with the heap validated throughout). The cause was not found; the test now keeps the fault's stack.

## 0.7.0 — what the first live session asked for (10 November 2026)

Comments of the user after watching the first live run in the GUI. Everything here is verified without
Ansys (147 tests, the 110 checks of the GUI driver, an offline pass of 46 checks over every change on a 1536 x 780 window); none of it has
been run in Fluent yet. In particular a hull whose faces are grouped (ship_transom, ship_deck) and a mesh made with
the coarse or fine quality have not been meshed or solved live.

### Changed — tables

- Every value starts at the left edge of its cell, next to the name it belongs to (it used to sit at the far right
  of a wide column). The columns of every table and list take the width of their contents, follow the width of the
  page and can be dragged; a column that was dragged keeps its width, a double-click on the line fits it again. A
  long text wraps inside its cell and the row grows. Numbers in the input fields start at the left too.

### Added — a '?' on every card

- Each card (section) of every page has a round '?' in its title bar. It opens the help beside the page on that
  card, starting with *every item on the card*: each label, table row, tick box and button with the full name behind
  its abbreviation (KM_T = height of the transverse metacentre above the keel, TPC = tonnes per centimetre
  immersion, LCG from midship …) and what it means, 454 items on 45 cards (`hullres_gui/help_items.py`). The library
  shows the same items under each topic and the search finds them.

### Added — mesh quality on top, the details folded

- The Mesh page opens with one card: **Coarse / Medium / Fine**, a Level slider that moves the choice inside its
  class, and a table worked out at once for the loaded hull: hull face size, wave-zone cell size with the cells per
  wavelength, first cell at the hull, the wall y+ at the speed the mesh is sized for and at every other speed, and
  the cell estimate. Medium is the mesh derived for the hull (size factor 1.00), coarse 1.41, fine 0.71
  (`mesh.size_factor`, the factor of the refinement study). The first cell at the hull moves with it
  (`mesh.yplus_factor`), so y+ rises on a coarser mesh and falls on a finer one, kept inside 30-300; a wall-resolved
  mesh (y+ < 5) is left alone. The medium mesh is value for value what it was.
- Everything else (sizes, prism-layer calculator, adaption, refinement study, effective sizes) is under 'All mesh
  settings in detail', folded by default.

### Added — hull faces assigned by themselves

- A STEP hull loaded into a project has its faces assigned from their place and direction: a flat face looking aft
  at the stern end is the transom, a face looking up at the top is the deck, the closing face of a half hull is the
  centre plane (not a wall), the rest is the hull surface. Transom and deck become the named selections
  `ship_transom` and `ship_deck`. The list on the Boundaries page says what was found for every face, each group has
  its colour in the 3-D view, and 'Auto-assign hull faces' / 'Clear hull groups' redo or undo it. The demo project
  (`boundaries.auto_groups: false`) and saved projects are left as they are.
- A hull loaded into the demo project gives the project its own name and output folder (the live transom run wrote
  `wigley_demo_*` files).

### Changed — speed sweep

- The mesh of a sweep is sized for its highest speed in every respect: the wave-zone cells and the first cell at the
  free surface now follow the highest speed like the y+ and the band (`sweep.waves_sized_for: top`; `lowest` gives
  the finer mesh that resolves the shortest waves of the sweep too). The set-up checks state the cells per
  wavelength at the lowest speed.
- Before a sweep the program asks which mesh to use: *Remesh for the highest speed* or *Use the current mesh*, with
  the cell count and the speed the current mesh was sized for (now recorded in `mesh_manifest.json`), and it
  recommends remeshing when that speed is below the highest of the sweep.

### Added — the set-up is locked while a run is going

- From the start of a run to its end the Geometry, Waterline, Domain & BOI, Boundaries, Mesh and Validation pages
  show their values and cannot change them (an amber line says so), the water plane and the boxes in the 3-D view
  cannot be dragged, and another hull or project cannot be opened. The Solve and Results pages and the help work on.

### Changed — the mouse wheel

- The wheel scrolls the page. It zooms a graph or changes a number, a choice or a slider only after that graph or
  field was clicked (a selected graph has a dark frame). Scrolling a page no longer zooms every graph it passes, and
  no longer alters settings: during the live run the stop policy shown on the Solve page had been changed that way.
  The filter is installed on those fields and graphs only: a first version filtered every event of the application
  in Python and made the scripted GUI test end in a heap corruption every second run.

### Changed — 3-D view

- The propeller plane is drawn on every page, with a name tag that stays readable through the hull; 'Propeller' in
  the action bar and 'Show in the 3-D view' on its card zoom on it.
- In a narrow column (a small screen with the help open) the view buttons fold into one 'VIEW' menu and the help
  takes its room from the page as well, so the 3-D view is no longer pushed out.

## 0.6.0 — any hull, plain-language run statements, help sidebar (10 November 2026)

Requested after 0.5.0: the set-up, the post-processing and the views must fit any hull without
re-tuning; the run must say in words how converged it is; every item of the GUI needs an
explanation a newcomer can follow; the panels must resize. **Run in Fluent once**: the transom
example went through the whole pipeline live for 300 iterations (see 'Run live' below); that is a
check that everything works on another hull, not a converged resistance. The rest is covered by 139
tests and the GUI driver's 102 checks, all without Ansys; the Wigley demo's parameters are identical
to those of the validated 0.5.0 run, so its results stand. Not run live yet: a converged run of the
transom hull, a speed sweep, the refinement study and the wall-function layers of a full-scale ship.

### Added — the set-up follows the hull

- `hullres/features.py` measures the hull at its waterline in the CFD frame: the waterline ends, the
  draughts, a **transom** (immersion, breadth, immersed area, the transom Froude number and whether
  it will run wet or dry), a **bulbous bow**, the flat-bottom share, a parallel middle body, the
  scale (model or full) and the wavelengths of the speed range. The record is `features` in
  `hull_params.json` and in the results; the Geometry page shows it in the card *What the program
  found on this hull*, and `hydro/hydrostatics.md` lists it with the rule that set every size.
- `hullres/autosize.py` derives the sizes from the hull and the speed range (`mesh.auto_size`, on by
  default; every rule starts from the length-scaled workshop value and is calibrated so that the
  Wigley demo keeps its values exactly):
  - wave-zone cells from the wavelength at the **lowest** speed (33 per wavelength; a floor of 0.4 of
    the length-scaled value, said so when it is hit);
  - hull faces from the draught and the beam as well as the length; the smallest surface size from
    the transom immersion and the bulb;
  - the free-surface first cell and band from V²/2g, the band kept inside the air height and the
    draught;
  - hull prism layers: the target y+ rises above Re 10⁷ (300 at 10⁹: wall functions), and a layer
    count that would end below 0.3 of the face size gives way to an automatic count (28 layers on a
    200 m ship instead of 8);
  - the domain: at least 1.5 wavelengths behind the hull and half a wavelength deep at the highest
    speed, a top above 1.5 V²/2g and clear of the deck, extents measured from the real hull ends;
  - refinement boxes the hull asks for (`mesh.auto_bois`): behind an immersed transom and around a
    propeller disk under the run.
- The propeller disk is placed from the stern (`propeller.placement: auto`): a pointed stern keeps the
  demo's placement; a transom stern gets a disk ahead of the transom under the run, with tip
  clearance, checked to lie in the water. Ratios or absolute values still win.
- Holtrop-Mennen receives the immersed transom area and the bulb found on the hull.
- The GUI uses the same rules (domain box, wave-zone box, propeller disk, the Mesh page's *Effective
  sizes* card with the rule beside each value). A derived box follows the hull, the waterline and the
  speed until it is edited. A different hull starts from its own condition: its own waterline, the
  speed and sweep scaled to keep the Froude number, no validation case, bodies of influence or
  propeller position of the previous hull.

### Added — the post-processing and the views follow the hull

- The wave profile leaves out the water line across a transom (it ended in a false drop); the
  transom's water level and whether it runs wet or dry are reported separately.
- The nominal wake is averaged over the part of the disk that is in the water: cells inside the
  closed hull, without flow samples or in air are masked and their share is stated.
- Coefficients averaged over two whole periods of the drag's own oscillation, with the iterative
  uncertainty (half the range, ITTC 7.5-03-01-01), next to the final-iteration values.
- Views: the computed waterline keeps the full transom breadth; sections in the transom plane are cut
  just ahead of it; wave cuts move outside a beamy hull; the transom's base force is drawn as a bar at
  the stern instead of a spike in dR/dx; the wake plane is blank inside the hull section; lengths and
  forces take the unit that suits the size (`hullres/units.py`).
- Validation is compared only for the hull of the case (L/B, B/T and C_B within 5 %); another hull
  gets *not applicable*, and the workshop reference text is printed for the Wigley only.
- Set-up checks follow the hull: wave resolution at the lowest speed, the transom regime, a suspect
  bow direction, a hull off the centre plane, implausible units, a disk in the transom plane; lengths
  in the unit that suits the size.

### Added — the run says where it stands

- *What the checks say*: a statement under the convergence pills, renewed with every report, logged
  at every tenth of the run, shown in the Stop and Terminate dialogs and printed in the reports. It
  names the check that holds and since when, the one that does not and why with the numbers, the
  residual trend and when it would reach the target, the oscillation period, the iterative
  uncertainty and what the stop policy will do.
- The steady-drag check looks at two periods of the drag's oscillation when that is longer than its
  window, so it no longer passes and fails in turn (on the 3000-iteration Wigley run the drag
  oscillates with a period of about 270 iterations; the check now holds from iteration 2704), and its
  trend is fitted to the one-period moving average. The pills name the criterion that fails.
- The Results page opens with a *bottom line*: the result, the baseline, the convergence, y+, the
  free hull's sinkage and trim, the wake and the transom, in a few sentences.
- A diverging solve is stopped and named (which residual, from what to what, at which iteration) with
  what to change, instead of running on and being post-processed.

### Added — help sidebar, resizable panels

- The **?** button at the right of the action bar (or F1) opens a help sidebar with 125 topics: every
  page, card, input, table and chart, and a glossary of 58 terms (C_T, C_F, Froude and Reynolds
  numbers, y+, GM, GZ, wake fraction, K_T, K_Q, J, GCI …), each with *what it is*, *why it matters*
  and *how to read it*, written for a newcomer. It follows the page that is open and has a search.
- The panels resize: wider splitter handles, an action bar that wraps, long paths that break, form
  rows that put the field under its label on a narrow page. The window's minimum width fell from
  2367 px to 835 px. The header gives the company block's room to the title when its own column is
  narrow (it used to follow the window's width, and clipped the title beside an open help sidebar).

### Added — a second test hull

- `examples/transom` (from `tools/make_transom_hull.py`): a 4 m hull with a flat bottom, a bilge, a
  parallel middle body and an immersed transom, as STL and STEP, with a propeller position under the
  run.

### Run live — the transom example, 300 iterations

- `examples/transom/transom_half.step` at 0.25 m draught and 1.452 m/s (Fn 0.232), started from the GUI
  with nothing edited by hand: Geometry Service, Fluent Meshing (1 522 161 poly-hexcore cells with the
  wave-zone, transom and propeller refinement boxes, under three minutes), 300 iterations at about 9 s
  each on 16 processes, post-processing and both reports, 54 minutes in all. Wall y+ on the wetted
  hull: area-weighted mean 50.7 for a target of 50, 98.7 % of the area inside 25-100.
- 300 iterations are not a converged answer for this hull: the drag coefficient still moves by tens
  of per cent (0.0036 at iteration 150, 0.0078 at 270, 0.0073 at 300) and the continuity residual
  stands at 0.1. The configured 3000 iterations are needed.

### Fixed — the convergence history of a block-wise solve

- Found by that run. With the solve in blocks (`solver.stop_check_every`, 20 iterations) Fluent prints
  the last iteration again at the start of every block. The monitor and the transcript reader took
  the repeated number for a re-initialised run and emptied the history each time: the steady-drag
  check and the divergence detection never saw more than one block, and the report of that run said
  the drag varied by 6.7 % over the last 200 iterations where it varied by 78 %. An iteration number
  that repeats is now the same record; only a number that goes back starts a new history. The run's
  reports were rebuilt from its own files with the corrected reader.

### Fixed — a half hull from CAD

- A half-hull STEP solid mirrors into a closed hull. The centre-plane edge of a sewn solid follows its
  fitted side surface, a few micrometres off y = 0, and slivers along the keel line collapse onto the
  plane; the mirror image then did not join and the page said 'Submerged volume could not be formed'.
  `make_full_hull` now tries the exact join first (an STL and a clean solid are untouched) and, only
  if that is not closed, puts the open centre-plane edge on the plane within 1e-6 … 1e-4 of the length
  and drops the faces that coincide with their own mirror image. `examples/transom/transom_half.step`
  loads with the volume of the full solid to 1e-5.

## 0.5.0 — live progress, convergence marks, stop / terminate, interactive HTML report (9 November 2026)

Requested after the 0.4.0 audit; every item was run live on Ansys 2026 R1 (Fluent solver, 4 and
16 processes) and is covered by tests (`tests/test_progress_convergence.py`,
`tests/test_report_html.py`, the extended GUI smoke test).

### Added — the simulation shows its progress

- **`hullres/progress.py`**: one place where the pipeline reports how far it is (stage, task,
  sweep point / refinement level, iteration and iteration count, rate, ETA, cells created,
  latest residuals and monitors). The Fluent transcript is parsed while the solver iterates
  (`TranscriptParser`, `attach_transcript`): the residual header line and every iteration line
  (`   948  5.8639e-03 … 3:48:13 2052`), with Fluent's ten-character report names mapped back to
  the real ones. The state is written to `<work_dir>/progress.json` (atomically, at most once a
  second) and handed to any sink: the GUI worker (Qt signal) and the command line
  (`[progress]` lines every 5 %, `--quiet-progress` to silence them).
- **GUI**: a real progress bar with its percentage in the bottom bar (whole run: finished
  stages plus the fraction of the current one), the one-line summary (stage · point · iteration
  · s/it · ETA) and the two convergence marks next to it; on the Solve page a *Simulation
  progress* card with a large bar, the stage / task / iteration / elapsed / rate / ETA / Fluent
  remaining-time / cells / residual / monitor table (ticking every second) and a live residual
  plot from the transcript; the pipeline stages report their tasks (meshing task names, case
  set-up, post-processing steps, report writing).

### Added — numerical and engineering convergence marks, auto-stop

- **`hullres/convergence.py`**: *numerical* mark — every scaled residual below
  `solver.convergence.residual_target` (1e-3, Fluent's default; a subset of equations can be
  named); *engineering* mark — the monitored quantity (`cd_drag` by default) stays inside
  `tolerance_pct` of its mean over the last `window` iterations, the two half-window means
  differ by less than half of it and the fitted linear trend across the window is below a
  quarter of it (no drift, no steady ramp); nothing before `min_iterations`. The marks are
  evaluated live from the transcript, shown as pills in the GUI (with the iteration at which
  each was reached), written to `progress.json`, assessed again from the final report file and
  transcript in the post stage (`resistance_results.json["convergence"]`) and printed in the
  Markdown, PDF and HTML reports (dashed lines in the monitor and residual charts).
- **Stop policy** `solver.convergence.stop_on`: `none` (run the full iteration count),
  `numerical`, `engineering`, `either`, `both` — when reached the solve stops, writes case+data
  and goes on to post-processing and the reports; GUI card *Convergence marks and auto-stop*,
  CLI `--stop-on`.

### Added — Stop and Terminate with a save-or-discard question

- The solve now iterates in blocks of `solver.stop_check_every` (20) iterations; between blocks
  the stop request and the convergence policy are checked. **Stop…** (action bar and Solve page)
  asks: *save the current state* (finish the block — Fluent is also asked to interrupt the
  running iteration where the release supports `run_calculation.interrupt` — write case+data,
  post-process, report), *discard the current state* (write nothing more, close Fluent) or *stop
  after the current stage* (the old behaviour). **Terminate…** kills the Fluent session at once
  and asks whether the files on disk are kept or the partial solver outputs deleted (never a
  folder that already holds a final case + data). Sweeps and refinement studies honour both
  (the current point is kept or discarded, earlier points stay, the report is still built); a
  convergence auto-stop ends only the point it applies to. Interrupted blocks are counted from
  the transcript, so `iterations_run` is exact. Closing the window during a run asks the same
  question and closes when the run has ended instead of freezing the GUI.

### Added — where the files go, how many cores

- **Start-up dialog** (unless switched off): choose the folder a project lives in (project file,
  `runs/<project>` outputs and the run database follow it), open a recent project or carry on;
  *New project* asks the same; *Project → Output folder…* changes `work_dir` later.
- **Run dialog** before every Fluent run (unless switched off): solver cores, meshing cores,
  precision, iterations, stop-check block, Fluent window, output folder — written into the
  project so they persist. CLI: `--processors`, `--mesh-processors`, `--work-dir`.

### Added — interactive HTML report with the CFD solution in 3-D, chart export, mesh pictures

- **`hullres/report_html.py`**: `<work_dir>/report/<project>_report.html`, self-contained
  (Plotly.js embedded; `report.html_plotlyjs: cdn` for a small file). Every chart is interactive
  (hover values, zoom, range slider) with PNG / CSV / JSON download buttons; the data behind
  every chart are also written to `report/data/*.csv|json`. The **3-D CFD view** shows the hull
  coloured by wall y+, pressure coefficient, static pressure, wall shear or water fraction
  (dropdown), the free surface coloured by its elevation, the axial velocity on the propeller
  plane and the hull **surface mesh as a wireframe**; the mirrored half is built in the browser.
  Sections: summary, hull, set-up, mesh (statistics + Fluent mesh pictures), results with
  monitor and residual charts, convergence marks, 3-D, wave pattern (interpolated heatmap) and
  profile, y+ histogram, wake (radial + disk), sweep, refinement, validation, checks, files,
  configuration.
- **Post stage**: `export_surfaces_3d` writes `post/surfaces_3d.npz` (hull vertices, triangles,
  wireframe edges, vertex fields; free-surface vertices and triangles from the iso-surface
  connectivity; propeller-plane points with u/V) and `post/hull_fields.vtp` /
  `post/free_surface.vtp` for the GUI; `mesh_pictures` saves Fluent pictures of the hull surface
  mesh and of the volume mesh on the centre plane, the midship section and the still-water plane.
- **GUI**: *Build reports* (PDF and/or HTML, tick boxes), *Open HTML*, *Report folder*; the
  Results page shows the CFD hull fields (C_p, pressure, wall shear, water fraction, y+) and the
  CFD free surface in the 3-D viewport; every pyqtgraph chart has *Export chart data (CSV / JSON)*
  in its right-click menu and the monitors card exports every report-file column.
- The PDF report gained the mesh section (statistics + pictures) and the convergence marks.
- `plotly` is a core dependency; `hullres/rundb.py` records `report_html`.

### Added — CFD results drawn on the geometry

- **`hullres/cfd_views.py`**: the pressure coefficient on the hull with the computed wave profile;
  the local skin friction with limiting streamlines; the longitudinal distribution of the
  resistance (hydrodynamic pressure, friction, total; per metre and accumulated from the bow) over
  the sectional-area curve, whose integrals reproduce Fluent's pressure and viscous forces; the
  wave pattern with the hull at its computed waterline, the Kelvin wedge and the wave-cut lines; the
  longitudinal wave cuts at y/L = 0.1, 0.2, 0.3; the flow at half draught (u/V and streamlines); the
  wake plane with the disk and the free surface; two PyVista 3-D renderings for the PDF, drawn in a
  separate process. PNG in `post/views/` and the PDF, interactive in the HTML report.
- **Post stage**: `surfaces_3d.npz` also holds the face centroids, area vectors, face pressure and
  water fraction and the wall-shear vectors of the hull, the computed waterline (iso-line on the
  hull) and the horizontal plane at half draught (u, v, water fraction). `post.cfd_views` and
  `post.renders_3d` switch the views and the renderings.
- The HTML report's wave section shows the wave pattern with the hull and the Kelvin wedge in place
  of the plain heatmap; contour charts are exported to CSV / JSON like the others.

### Added — centre of gravity, stability and moments

- **`hullres/stability.py`** and the `stability:` section (LCG, KG, TCG, tow height): GM_T, GM_L,
  MCT 1 cm with GM_L, the trim and heel at rest with a warning when they differ from the modelled
  attitude; the righting-arm curve GZ(φ) at fixed trim from the closed hull (KN without a KG),
  its maximum, angle of vanishing stability, areas to 30° and 40° and deck-edge immersion; the
  hydrostatic curves over 35–135 % of the draught; PNG and interactive figures (a heel slider moves
  the heeled midship section with B, G and GZ).
- **Solve stage**: `cm_pitch` about the CG; full domains also monitor the side force and the roll
  and yaw moments about the CG; the solver manifest records the moment centre.
- **Post stage**: forces and moments of the whole ship about the CG (Fluent's moment about the
  origin transferred with the force vector; the buoyancy at rest and the tow force's moment shown
  separately) and the sinkage (midship, LCF, FP, AP) and trim of the free hull from the coupled
  linear heave-pitch response about the LCF with GM_L; the heel for full domains. Report sections
  *Centre of gravity and stability* and *Forces and moments about the centre of gravity*.
- **GUI**: the card *Centre of gravity and stability* on the *Water baseline* page (LCG, KG, TCG,
  tow height; GM, MCT, the attitude at rest and the moment centre live); on the *Results* page the
  cards *Results on the geometry* (view picker with the image and its caption) and *Centre of
  gravity, stability and moments* (values and the righting-arm figure). The Results page no longer
  runs wider than the side panel (long paths wrap, the CFD-field buttons have their own row). A project saved before this
  version opens with the CG unknown rather than the demo's example KG.
- The CG is not in the configuration fingerprint: a new CG needs no new mesh; the post stage
  recomputes the stability values when the CG changed after the hydro stage.

### Fixed — confirmed by the review of the views, stability and moments

- The views on the geometry took the hydrostatics' model-frame bow, stern and sectional-area
  positions as CFD coordinates: wrong for any hull file whose origin is not at midship. They are now
  converted to the CFD frame.
- The moments remove the still-water load integrated over the CFD hull faces instead of rho g V at
  the centre of buoyancy of the STL hydrostatics (another tessellation, 0.1 mm off in LCB), and the
  default LCG is the CFD hull's LCB. On the Wigley this changes the hydrodynamic pitch moment about
  the CG by about 40 %.
- LCG, KG, TCG and the tow height are fixed to the level ship and move with a modelled trim or heel
  (the GM of a trimmed hull no longer uses the trimmed hull's lowest corner as the keel); the
  transverse centre of buoyancy is kept; a run with a modelled heel or drift takes GM, the GZ curve
  and the hydrostatic curves from the trim-only hull.
- Without a KG the moments are taken about the point the solver's monitor uses (the LCG on the still
  waterline) and are labelled so in the reports and the GUI.
- The deck-edge immersion angle follows the sheer line; the areas under the GZ curve are exact; the
  GM check from the slope no longer includes TCG; an open hull gets a warning.
- Full domains keep both sides of the hull in the views; the captions take their flow statements
  from the data; the reports and the GUI show views and 3-D surfaces only when the latest
  post-processing made them; a missing figure no longer stops the PDF.
- A new project or a different hull starts with the CG unknown; the CG card follows the config
  without a hull; the GUI's quick set-up skips the GZ curve (the hydro stage draws it); sweep points
  find the closed hull of their run; outcome markers never label a later run; Terminate during the
  final case+data write handles the partial files.

### Fixed — the completeness critic of the second review

- The advice for a CG off the LCB gives the floating trim together with the loading condition as
  `waterline.displacement_t` as the only waterline condition (`draft`, `volume_m3` and `waterline_z`
  null), or the ship-fixed LCG that puts G above B (at a modelled trim this is not the LCB of the
  trimmed hull): a draft is measured from the lowest point of the trimmed hull, so keeping it at a new
  trim changes the displacement (on the Wigley at its demo draught about 10 % lighter at 0.5° of
  trim, 20 % at 1° and 40 % at 2°). The GUI keeps the displacement when the trim or heel changes and
  when the same hull is reloaded or turned around; a validation case applied to a trimmed project
  levels the hull before the case's draft goes on. The re-float aims at the loading condition the
  user set, not at the previous re-float's result, so the waterline solver's error cannot add up:
  trimming away and back gives exactly the waterline that was set. It starts from the current
  waterline (two or three volume evaluations per spin step), a drift re-floats nothing, and the CG
  card keeps its level-ship waterline for the same displacement.
- The mesh pictures (their cameras and the midship cut) are placed in the CFD frame; before, any
  hull file whose origin is not at midship was framed off the hull.
- When the solver folder holds a later solve than the post-processed results (a re-solve that was
  stopped, discarded or crashed before the post stage), the HTML report shows a note, worded by what
  that solve left, instead of its monitor and residual charts. The post stage records what it read
  (the report file's rows and last values, the transcript); older results are compared by their row
  count and tail means. The reports take the run's outcome from the results, so a later discarded
  solve no longer labels complete results *stopped by the user (state discarded)*.
- Without a KG the GUI's results card calls the curve's maximum KN and names the moment's reference
  point; the KN cross curve gets no angle of vanishing stability. The GUI's labels give the sign
  conventions the reports use (moments bow up +, trims bow down +, sinkage down +).
- A *Save* or *Discard* chosen while Fluent starts or sets up a single solve is reported as what it
  is: nothing was computed and nothing is kept (*STOPPED BEFORE THE FIRST ITERATION · NOTHING KEPT*).
  A stop during the hydro, geometry or mesh stage lets that stage finish and ends the run before the
  solve (*STOPPED BEFORE THE SOLVE STAGE*), and the Stop dialog and the log say so; a stopped sweep or
  refinement study reports how many points or levels it kept and which one it discarded.
- `post.cfd_views: false` also switches off the interactive views of the HTML report.
  `python -m hullres.cfd_views <run folder>` records the views it redraws in the results (the reports
  and the GUI show only the views the results record) and refuses a folder whose latest
  post-processing exported no 3-D surfaces.
- The run database records the loading condition and the free hull's estimate: `trim_modelled_deg`
  and `heel_modelled_deg` (the static attitude the CFD modelled, now also in the results as
  `attitude_modelled`), LCG, KG, `sinkage_free_m` and `trim_free_deg`; the Runs page shows them. The
  sweep CSV has the estimate, LCG and KG, the refinement CSV the estimate. An older database gains
  the columns when it is opened with write access; one that cannot be written, such as an archived
  project's, is still listed.
- *Build reports* runs in a background thread (about 17 s on the Wigley); a run cannot start while
  the reports are being written, closing the window during a build closes it as soon as the reports
  are written, and the builders' notes reach the GUI log.
- Closing the window during a run says that a stop while Fluent starts or sets up keeps nothing of
  that solve, and when the stop kept nothing the window says so before it closes.
- A chart CSV or JSON open in another program keeps its old content, and this build's data go to a
  dated file that the log names (from *Build reports* too).
- Found while verifying these: the set-up check *Hull inside the domain* accepts a deck flush with
  the domain top (the demo: deck at 2 T, air height 1 T), which before passed or failed on the last
  digit of the waterline solver, and a deck that rises above the top says by how much and to raise
  `domain.air_height_T`; a dry run neither shows nor overwrites the outcome of the last real run; the
  Runs page keeps a database error visible.

### Fixed — confirmed by the review of the 0.5.0 additions

- A terminated or crashed re-run no longer leaves `pipeline_state.json` pointing at the previous
  solve's case+data: the solve stage drops those keys once the new set-up exists, and the old final
  case+data are removed before the new pair is written.
- A stop that arrives before the first block (set-up, a sweep point being re-targeted, a refinement
  level being launched) ends the solve with nothing computed and nothing kept, instead of running a
  block and keeping it in the curve or the GCI.
- A report file open in another program (the PDF in Acrobat, a chart CSV in Excel) no longer fails
  the report stage: the other format is still written, a locked PDF or page is written under a
  timestamped name, a locked chart CSV is left as it is (this build's data go to a dated file), and the GUI says *REPORT NOT WRITTEN* instead of
  *PIPELINE FAILED*; *Build reports* is refused while a run is writing to the folder.
- Right-click chart export writes the plotted values, not the log10 display copy of a log-axis chart.
- `hull_fields.vtp` and `hull_yplus.vtp` keep the dry hull as NaN; the GUI draws it grey instead of
  the lowest y+ colour.
- The HTML 3-D view reduces a large free surface with its connectivity and triangulates point
  clouds in Python without the triangles that would bridge the hull's waterplane.
- A user Terminate is recorded as a stop, not a failure, in `progress.json`; Ctrl+C on the command
  line leaves a final state; *delete partial outputs* removes the files the terminated run wrote
  and keeps an older solve's.
- Project names are made valid file names (`:` and the other reserved characters, device names).

### Verified live

- Post stage and both reports on the saved state at iteration 2000 of a 3000-iteration Wigley run
  (C_T 0.00475 and C_F 0.00356 against the workshop's 0.00488 and 0.00371); GUI probes with a real
  solve for *Stop — save the current state* and *Terminate*; the HTML reports opened in a browser.
- The converged 3000-iteration state (final case + data; all scaled residuals below 1e-3 from
  iteration 2252): C_T 0.00475, C_F 0.00356, R_T 6.750 N; post-processed with the views, the
  stability values and the moments about the CG, both reports built. Details in `AUDIT_REPORT.md`
  section 9.

### Changed

- No trace of the assistant / app-container name remains anywhere in the code, documentation or
  the delivered evidence (mirrored `%LOCALAPPDATA%\Packages\…\LocalCache` paths are written
  as the logical paths).
- Version 0.5.0 (package, `pyproject.toml`).

## 0.4.0 — full audit and first live runs on Ansys 2026 R1 (8 November 2026)

Everything below comes from reading the whole code base (about 13 000 lines) and from running
the pipeline on the Wigley demo in Ansys 2026 R1 (Geometry Service, Fluent Meshing, Fluent
solver) with PyFluent 0.42.2 and PyAnsys Geometry 0.18.4 on Windows 11 (24 cores). The audit
report `AUDIT_REPORT.md` lists every finding with its disposition; this file lists what changed.

### Fixed — the run stopped or produced nothing

- **Every text file is written and read as UTF-8.** The post, sweep and refinement stages wrote
  Markdown containing `→`, `−` and `≈` through `Path.write_text()` without an encoding; on a
  Windows machine (cp1252 locale) that raised `UnicodeEncodeError` at the very end of a solve,
  after Fluent had done all the work (two of the shipped tests failed the same way). All 81
  `open()` / `read_text()` / `write_text()` calls carry `encoding="utf-8"`, the launch scripts set
  `PYTHONUTF8=1`, and the command line replaces unprintable characters instead of aborting when
  its console is not UTF-8.
- **Expression report definitions** (`cf_friction`): Fluent 2026 R1 rejected
  `report_definitions.expression[...] = {"define": ...}` with *Unknown calculator button*, which
  aborted the solver stage before the first iteration. The reports are created as
  `single_valued_expression` objects with a `definition` (the 2026 R1 object), falling back to
  the older `expression.define` on earlier releases; the report plot lists only reports that
  exist.
- **The VOF model switched the solver to transient.** Enabling the multiphase model in 2026 R1
  sets `general.solver.time` to `transient`; the pseudo-transient settings
  (`methods.pseudo_time_method`, `controls.pseudo_time_explicit_relaxation_factor`) were then
  *inactive* and raised `InactiveObjectError`, while `run_calculation.transient_controls` became
  active. The steady formulation is re-asserted after the VOF set-up and the stage stops with a
  clear message if Fluent does not accept it. The pseudo-time formulation is set through the
  settings object (`global-time-step`) with the TUI as the fallback.
- **The wetted-area named expression is not accepted by Fluent 2026 R1.** No spelling of a
  phase volume fraction (`VolumeFraction(phase='water')`, `water.VolumeFraction`,
  `VolumeFraction.water`, `Phase=` keyword, …) is valid in the expression language — tested
  live, every candidate is kept by Fluent but marked invalid, and such an expression blocks the
  initialisation (*name 'wetted_area' is not defined*). Named expressions are now validated
  (`get_value.is_active()`) and removed when invalid; the friction-coefficient monitor is
  referenced to the static wetted surface of the hydrostatics, and the dynamic wetted area is
  integrated from the face data (water fraction × face area) after the initialisation (as a
  hydrostatics cross-check) and in the post stage.
- **Pressure / momentum relaxation** of the coupled pseudo-transient solver lives in
  `solution.controls.p_v_controls.explicit_pressure_under_relaxation` /
  `explicit_momentum_under_relaxation` in 2026 R1 (the pseudo-time list only carries density,
  body force, VOF, k, omega, turbulent viscosity, temperature). The workshop values (0.7 / 0.3)
  reach Fluent now; before they were silently dropped.
- **Open-channel outlet**: the "secondary phase" setting is not active for a pressure outlet in
  2026 R1 — Fluent printed *api-set-var: the object is not active* while the log said "ok".
  Settings are applied only when Fluent reports them active, skipped ones are logged. The
  outlet turbulence uses the `backflow_turbulent_*` attributes.
- **Energy equation**: the equation is named `temperature` in `solution.controls.equations`
  (2026 R1), so the "freeze energy" step never matched `energy` and the energy equation was
  solved for 3000 iterations. Both names are matched, a warning is logged if nothing matched.
- **Interface adaption** never switched on: `mesh.adapt.set.dynamic_adaption` is a *command*
  (`dynamic_adaption(enable=True)`), not a setting; the old `setattr(..., "enable", True)` did
  nothing and the manifest claimed adaption that did not run. Switching it off after
  `stop_after_iteration` and re-enabling it for the next sweep speed use the command too.
- **Curvature correction** is a group (`options.curvature_correction.enabled`) in 2025 R1+; the
  bare boolean assignment failed silently.
- **Geometry export** produced a *folder* called `wigley_demo_domain.scdocx` holding
  `wigley_half.scdocx` (PyAnsys Geometry treats the argument as a directory). The export now
  yields the single file `<project>_domain.scdocx` (and `.pmdb`, `.fmd`).
- **Cell count after the solve** was never recorded: `mesh.size_info()` only prints. The count
  comes from the reduction API (`count` over the fluid zones) with the meshing manifest as the
  fallback; the meshing stage also reads the count and the minimum orthogonal quality from the
  Fluent Meshing transcript (`1158422 cells were created`, `minimum Orthogonal Quality of: 0.18`).
- **Report file parser** never recognised Fluent's header (`("Iteration" "cd_drag" …)`), so the
  convergence plot and the tail means used columns named `col1…colN` and the figure of the
  monitored coefficients was empty. Any line of quoted tokens is accepted as the header.
- **Mesh scale check** compared the z-extent of the first inflow zone only; Fluent Meshing
  splits the inflow into a water and an air zone, so the check now spans all inflow zones.
- `launch_fluent(cwd=...)` is given an existing folder (Fluent refuses to start otherwise), and
  every stage hands Fluent absolute output paths (`out_dir.resolve()`), so a relative `work_dir`
  no longer makes Fluent write below its own working directory.

### Fixed — physics and naval architecture

- **Static trim sign**: a positive `trim_deg` lifted the bow although the config, the GUI and
  the docs say "bow-down positive". `attitude_matrix` rotates about +y by −trim now; the legacy
  fallback in the geometry stage uses the same matrix.
- **LCB and LCF** were computed aft-positive but labelled "+ forward" everywhere (hydrostatics
  table, PDF, GUI, Holtrop input). Both are forward-positive now.
- **Coefficients are referenced to the static wetted surface** (ITTC practice, the same area
  Holtrop and the validation data use). The old code divided by the converged dynamic wetted
  area, which is now reported separately (`wetted_area_dynamic_model`).
- **Attitude estimates**: Fluent's pressure force on the captive hull includes the hydrostatic
  buoyancy (verified live: the vertical force at rest equals ρgV of the modelled hull to 0.3 %),
  so the "sinkage" estimate was ρgV/(ρgA_WP) ≈ 12 cm instead of a few millimetres. Buoyancy and
  its moment are removed, the trim uses the moment about the LCF (moment transfer of the net
  vertical force), and the signs are documented: sinkage positive downwards, trim bow-down
  positive. The vertical force at rest is logged and stored in the solver manifest as a check.
- **y+ statistics** are taken on the wetted faces only (water fraction ≥ 0.5); the air-wetted
  part of the hull (the demo hull reaches the top of the air block) biased the verdict to "poor".
- **y+ statistics with non-finite values** mis-aligned face areas and values (`a[:v.size]`);
  the same finite mask is applied to both.
- **Prism design with a fixed first height** recomputed only three fields; the design is rebuilt
  so last height, coverage, transition ratio and the y+ per speed are consistent.
- **Fluent Meshing working unit** is chosen from the smallest size (mm ≤ 10 mm, cm ≤ 10 cm,
  else m) instead of the hull length, keeping the minimum size inside the 0.1–10 range Fluent
  recommends for 10–30 m hulls.
- **ITTC-78 roughness allowance**: the docstring cited the 2017 procedure while the code uses
  the 1978 formula (which already contains the correlation allowance); the docstring says so
  and warns against adding a separate C_A to it.
- Hydrostatics write `source_mesh_units_scale` so the refinement study scales a hull mesh given
  in millimetres the same way as the base run.

### Fixed — pipeline logic

- **Stale `hull_params.json`**: every stage after `hydro` takes speed, reference area, domain
  and mesh sizes from the hydro output, and nothing checked that it still matched the
  configuration. A fingerprint of the hydro-relevant sections is stored in the parameters and
  the stages refuse to run (warn in a dry run) when it differs.
- **Sweep speeds above the sizing speed** (mesh sized for the design speed, sweep enabled later)
  raise instead of running with a prism band and y+ the mesh was never sized for.
- **Partial state is saved** even when a stage fails (`try/finally` around the dispatch), so the
  case and data files written by a solve that failed in the post stage are not lost.
- Licensed Fluent / Fluent Meshing / Geometry Service sessions are closed in `finally` blocks in
  every stage (solve, post, sweep, refinement, meshing, geometry, tessellation).
- Relative paths in a project file (`hull.file`, `hull.mesh_file`, `work_dir`, `database.path`,
  reference CSVs) are resolved against the folder of the project file, so the command line works
  from any directory; the GUI worker uses the same rule; `--setup-only` skips the post stage.
- The geometry stage warns when the CAD hull extent differs from the tessellated hull of the
  hydrostatics by more than 1 % of L (wrong `cad_units_scale` or body filter).
- `hull.cad_units_scale` is applied by the PyAnsys Geometry tessellation too (it was applied by
  the cadquery path and the domain build only).
- cadquery loaders tessellate every solid of a multi-solid STEP (hull + appendages), not the
  first one.

### Fixed — geometry stage (PyAnsys Geometry)

- A half hull is mirrored (full domain) or a full hull split (half domain) **before** the static
  attitude rotation, as the hydrostatics stage does; the mirror image of a heeled or yawed half
  hull is not the other side of the ship.
- `set_shared_topology` failures raise (or defer to Fluent Meshing when
  `mesh.fluent_share_topology` is set) instead of exporting two disconnected fluid blocks.
- Hull face groups picked in the GUI are matched by **bounding-box containment**: the boolean
  subtraction cuts every hull face at the waterline, so the centroid test never matched the
  fragments. Entries carry centroid + bbox (9 values); the old 3-value entries still work by
  nearest centroid. A full domain built from a half hull matches the mirrored faces too.
- The module command line exits with a message when `hull_params.json` is missing.

### Fixed — meshing stage (Fluent Meshing)

- Every workflow task is run through `_execute()`: a task whose `Execute()` returns `False` or
  that reports errors stops the stage (the old code went on to write a mesh that was never
  generated); task warnings are logged.
- The imported labels are validated: `ship`, `interface`, `inflow`, `outflow` (and `midplane`
  in a half domain) must exist, every enabled BOI needs its own label (a single unnamed `boi`
  label of an older geometry is still accepted); the old fallback that sized another BOI's label
  is gone.
- `mesh.fluent_share_topology: true` now executes the *Apply Share Topology* task the Describe
  Geometry step inserts.
- The boundary-type fallback (task state unreadable) no longer fabricates "old type" lists or
  re-types the internal interface.

### Fixed — GUI

- The Fluent transcript reaches the console: the pipeline's stdout writer accepts writes from
  every thread (PyFluent prints the transcript from its streaming thread), with a `[fluent]`
  prefix, under a lock; it no longer crashes under `pythonw` where `sys.__stdout__` is `None`.
- Command-line paths are resolved before the GUI changes to the project folder; a missing
  project or hull file given explicitly is an error instead of a silent fall-back.
- Closing the window during a run asks, stops the run and waits for the stage to finish (the
  Fluent sessions are closed by the stages) instead of abandoning a licensed session.
- A BOI edited with the viewport gizmo marks the project modified.
- Hull face groups are saved with their bounding boxes and **restored when a project is
  reopened** (they were lost on every reopen, and the next save wrote them away).
- Reloading the hull after an axis flip or a units change keeps the user's BOIs and face
  groups; a units change reloads the hull (the scale is applied when the hull is read).
- Opening a project whose hull file is missing clears the previous hull from the viewport.
- Applying a validation case clears absolute propeller values left over from the previous
  project (they would have overridden the case's ratios).
- The set-up checks receive the hull in the CFD frame; the mirrored ghost hull is mirrored
  upright and then put into the attitude.
- The doctor accepts the Python range the project is locked for (3.12–3.13) and finds a
  pip-installed uv; the "Install missing" button uses it too. The Checks page reuses one scratch
  folder instead of leaving a new temporary folder behind on every click.

### Changed

- The cell-count estimate of the set-up checks is calibrated against the measured mesh of the
  workshop case (1.158 M cells for a raw estimate of 0.76 M); the free-surface resolution check
  uses cells per wavelength thresholds of 40 (ok) / 15 (warn).
- The set-up checks warn when the work folder or the database lies in a cloud-synced folder
  (OneDrive, Dropbox, Google Drive, iCloud): Fluent autosaves and the SQLite lock fight the sync
  client.
- `launch.bat` / `launch.sh`: when the project sits in a synced folder the 1 GB environment is
  created in `%LOCALAPPDATA%\hullres\.venv` (`UV_PROJECT_ENVIRONMENT`) instead of being synced;
  a pip-installed `uv` (`python -m uv`) is accepted; the pip fallback installs the project itself
  so `hullres-run` resolves; the batch file pauses when the GUI exits with an error.
- The PDF report prints the Fluent release read from the solver manifest.
- `ansys-fluent-core` stays pinned `<0.43`; the reason is that 0.42.2 is the release validated
  live against Fluent 2026 R1 (the old comment claimed 0.43 needed an unreleased `ansys-units`,
  which is not the case).
- Version strings unified (package, GUI and `pyproject.toml` all 0.4.0); `pytest` gets
  `pythonpath = ["."]`; `make_wheelhouse.bat` exports without the project itself.

### Fixed — second round (remaining confirmed findings of the multi-agent audit)

- Fluent Meshing's *Update Boundaries* applies the new boundary types only when the
  `OldBoundaryLabelList` / `OldBoundaryLabelTypeList` arguments are sent (found in the live
  end-to-end run); the proven table is always sent. The optional *Improve Surface Mesh* task is
  off by default (it degraded the surface mesh in both live runs). `mesh.fluent_share_topology`
  is documented in `config.yaml`.
- Hull face groups (`ship_<group>`) receive the hull face size and the hull prism layers; an
  exact `ship` match had left them at the global sizes.
- The Fluent contour picture is a framed plan view with the wave-elevation colour range
  (Fluent's "top" view looks along y and the default range spanned the domain depth).
- The GUI stop button also ends a speed sweep or a refinement study after the current point
  (`should_stop` is polled between points; the summary records `stopped`).
- `_try()` results are never mistaken for numbers (`True` is the integer 1): the numeric
  consumer rejects booleans. Scheme substitutions by `_pick()` (a scheme the release does not
  offer) are logged with the requested and the applied value, and the applied schemes are
  stored in the solver manifest.
- The hydro stage prints which hull surface it uses and warns when `hull.mesh_file` is missing;
  the geometry stage takes the half/full classification from the hydro stage (bounding boxes are
  the fallback); IGES and other non-STEP CAD say they need the Geometry Service instead of
  "cadquery missing"; `find_waterline` reports a displacement below the lowest usable waterline
  with a clear message; the prism-layer design follows `mesh.size_factor` at refinement levels;
  a `None` y+ statistic prints as `nan` instead of raising in the report and the GUI.
- `config_run.yaml` is written only by real runs (not by `--dry-run` or `--stages report`); the
  dry-run solve summary tolerates a config without `time_scale_factor` / `iterations`.
- GUI: switching the domain symmetry keeps BOIs added or edited in the session; BOI edits, the
  enabled flag, "clear groups" and "reset types" mark the project modified; a BOI moved with the
  affine gizmo is redrawn on release; starting the GUI with a saved project file merges the
  defaults (older project files lack newer keys); saved projects store hull paths relative to the
  project folder when they lie inside it; "Install missing" refuses to run twice at once and
  disables its button while the install runs.
- `launch.bat` writes the "checked" marker only when the quick doctor passes; `numpy>=2.0`
  (the tests use `np.trapezoid`); the stale, unreferenced `examples/wigley/expected_hydro`
  reference was removed; documentation wording (`uv run --no-sync`, Python download condition).

### Tests

- `tests/test_audit_fixes.py`: Fluent-style report-file header, bow-down trim sign, face-group
  rows (3 and 9 values) and bounding-box matching incl. the mirrored full-domain case, y+
  statistics with non-finite values, prism design with a fixed first height and with the
  refinement size factor, waterline solver guards, configuration fingerprint.
- `tests/test_cli_paths.py`: project-relative paths, and the dry run of every stage started
  from another directory on a cp1252 console.
- The solver mock follows the new named-expression design (no VOF expression, static reference
  area) and the steady re-assertion; the geometry mock follows the folder-based export API; the
  meshing mock exercises the task-result checks.
- `tools/validate_api_paths.py` also validates the 2026 R1 report-definition, backflow
  turbulence and pseudo-time paths (111/111 present for 2026 R1 with PyFluent 0.42.2).
- The headless GUI test skips without cadquery (the driver loads a STEP); the GUI driver starts
  from a fresh smoke database.
