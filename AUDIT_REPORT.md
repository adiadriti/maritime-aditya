# Audit report — hull_resistance_pyfluent (hullres) 0.4.0

Date: 8 November 2026. Scope: the complete `hull_resistance_pyfluent.zip` as delivered (77 files,
about 13 000 lines: pipeline, PyAnsys stages, naval-architecture modules, GUI, tests, tools,
documentation). Goal: understand every part, find what is wrong or fragile, fix it, and prove the
pipeline on the installed Ansys 2026 R1 — not with mocks only, but by running Geometry Service,
Fluent Meshing and the Fluent solver on the Wigley demo case.

## 1. Method

1. **Full read-through** of every module, test, script and document, with the Ansys workshop
   ("Free Surface Flow Around a Wigley Hull") as the physical reference.
2. **Multi-agent review** along eight dimensions (Windows I/O and paths, PyFluent solver API,
   PyFluent meshing workflow, PyAnsys Geometry, physics and naval architecture, pipeline logic,
   GUI, tests/packaging/docs) with a completeness critic, each finding checked by two
   independent verifiers against the installed PyFluent 0.42.2 generated classes and, where
   possible, reproduced in a script (209 agents; 101 raw findings, 94 confirmed, 1 rejected,
   the rest duplicates). The confirmed list with the verifiers' notes is in
   `audit_evidence/audit_workflow_confirmed_findings.md`.
3. **Live execution** of the *original* code on this workstation (hydro → check → geometry → mesh
   → solve → post), then four solver probe sessions in Fluent 2026 R1 to find the correct API
   objects for everything the original code got wrong, then the fixed pipeline end to end.
4. **Regression**: 33 unit / mock-session tests, the API-path validator (111 settings paths and
   all meshing arguments against four Fluent releases), the scripted GUI smoke test (60 checks).

## 2. Environment

| Item | Value |
|---|---|
| Machine | Windows 11 Home 10.0.26300, 24 logical cores, 31 GB RAM, locale cp1252 (UTF-8 mode off) |
| Ansys | 2026 R1 (`C:\Program Files\ANSYS Inc\v261`): Fluent, Discovery / SpaceClaim, Geometry Service; licence server `1055@localhost` |
| Python | project venv `%LOCALAPPDATA%\hullres\.venv`, CPython 3.13.15 (the project pins 3.12–3.13; the system Python is 3.14) |
| PyAnsys | ansys-fluent-core 0.42.2, ansys-geometry-core 0.18.4, ansys-fluent-visualization, ansys-units |
| Others | trimesh 5.2.0, pyvista 0.49.2, cadquery 2.8.0, PySide6 6.12.0, reportlab |
| Project location | `C:\Users\Santhan\OneDrive\Desktop\wdb_trial\hull_resistance_pyfluent` (a OneDrive-synced folder — see §7) |

## 3. What the original code did when it was run

| Stage | Result with the shipped code |
|---|---|
| hydro | OK. Wigley hull: LWL 3.014 m, T 0.1884 m, ∇ 0.07603 m³ (75.9 kg), WSA 1.3514 m² (half 0.67571 m², workshop 0.6758), CB 0.444, Fn 0.267, Re 4.91 × 10⁶, Holtrop C_T 0.00468. |
| check | 38 ok, 0 warnings, 0 failures, 2 notes (the cell-count estimate was 0.76 M against 1.16 M measured). |
| geometry | Domain built and shared topology applied, but the export produced a **folder** named `wigley_demo_domain.scdocx` containing `wigley_half.scdocx`. |
| mesh | OK: 1 158 422 poly-hexcore cells, minimum orthogonal quality 0.18, ~2 min on 8 processes; labels inflow/outflow/ship/interface/side/top/bottom/midplane/midplane_finer/boi_wake. Cell count and quality were not written to the manifest. |
| solve | **Failed before the first iteration**: `report_definitions.expression` → *Unknown calculator button*. After patching that: `InactiveObjectError` on the pseudo-time settings (the VOF model had switched the solver to transient). After that: the `wetted_area` named expression (workshop syntax) is invalid in 2026 R1 and blocked the initialisation. The energy equation was never frozen, the pressure/momentum relaxation never applied, interface adaption never switched on. |
| post | Would have crashed with `UnicodeEncodeError` when writing the Markdown report (cp1252); the report-file parser produced unnamed columns; coefficients divided by the dynamic wetted area; the "sinkage" estimate contained the buoyancy (≈ 12 cm); y+ statistics included the dry hull. |
| GUI | Started and passed its smoke test, but the Fluent transcript never reached the console, face groups were lost on reopen, and several edits did not mark the project modified. |

In short: the delivered project could not complete a single resistance run on Fluent 2026 R1,
and several reported numbers would have been wrong even if it had.

## 4. Findings and dispositions

Severity: **H** stops or corrupts a run, **M** wrong results or a silent loss of a feature,
**L** robustness, usability or documentation. Status: ✔ fixed, ✔* fixed and verified live.

### 4.1 Blockers found in the live run (none of these were visible without Fluent)

| # | S | Where | Finding | Status |
|---|---|---|---|---|
| 1 | H | post/sweep/refine | Markdown written without `encoding=`; `→ − ≈` raise `UnicodeEncodeError` on cp1252 after the solve has finished. 81 file operations fixed, `PYTHONUTF8=1` in the launchers, console fallback. | ✔* |
| 2 | H | solver | `report_definitions.expression[...] = {"define": ...}` rejected (*Unknown calculator button*); 2026 R1 wants `single_valued_expression[x].definition`. | ✔* |
| 3 | H | solver | Enabling VOF sets the solver to *transient*; pseudo-time settings become inactive (`InactiveObjectError`). Steady is re-asserted after the VOF set-up and verified. | ✔* |
| 4 | H | solver | The workshop `wetted_area` expression (`Sum(VolumeFraction(phase='water'),…)`) and every other spelling of a phase volume fraction are invalid in 2026 R1; Fluent keeps the object but `get_value` is inactive and the initialisation fails. Expressions are validated and removed when invalid; wetted area from face data. | ✔* |
| 5 | H | solver | Pressure/momentum explicit relaxation (0.7/0.3) were never applied: they live in `controls.p_v_controls` in 2026 R1. | ✔* |
| 6 | M | solver | Energy equation key is `temperature`, not `energy`: the energy equation was solved for 3000 iterations. | ✔* |
| 7 | H | solver | `mesh.adapt.set.dynamic_adaption` is a command; `setattr(..., "enable", True)` never ran — interface adaption was reported but never active. | ✔ |
| 8 | M | solver | `viscous.options.curvature_correction` is a group (`.enabled`); the boolean assignment failed silently. | ✔ |
| 9 | M | solver | Outlet "secondary phase" setting inactive; outlet turbulence attribute names deprecated. Settings applied only when active, skipped ones logged. | ✔* |
| 10 | M | solver | `mesh.size_info()` returns None in PyFluent 0.42 — the cell count was never recorded. Reduction `count` over the fluid zones (1 158 422 live). | ✔* |
| 11 | M | geometry | `export_to_*` treats its argument as a folder; the "file" was a directory. | ✔* |
| 12 | M | post | Report-file header never recognised (`("Iteration" "cd_drag" …)`): columns `col1…colN`, empty convergence figure. Quoted-token parser, verified on a real file. | ✔* |
| 13 | L | post | `SurfaceData.centroid` does not exist (`face_centroids`): the propeller-plane fallback always failed. | ✔* |
| 14 | L | post | `yplus_report` wrote its figure before the folder existed when called on its own. | ✔* |
| 15 | L | solver/mesh | `launch_fluent(cwd=…)` with a non-existent folder raises `NotADirectoryError`. | ✔* |
| 16 | L | solver | Mesh-scale check used the first inflow zone only; Fluent Meshing splits inflow into water and air zones. | ✔* |

### 4.2 Physics and naval architecture

| # | S | Where | Finding | Status |
|---|---|---|---|---|
| 17 | H | hydrostatics | Positive `trim_deg` lifted the bow; config, GUI and docs say bow-down positive. | ✔ |
| 18 | H | hydrostatics | LCB and LCF computed aft-positive but labelled "+ forward" (table, PDF, GUI, Holtrop). | ✔ |
| 19 | M | post | Coefficients referenced to the converged *dynamic* wetted area instead of the static WSA (ITTC, Holtrop, validation data). Static WSA now; dynamic area reported separately. | ✔ |
| 20 | M | post | Fluent's hull force includes the hydrostatic buoyancy (verified: 373.4 N at rest vs ρgV/2 = 372.3 N), so the linear sinkage was ≈ ρgV/(ρgA_WP) = 12 cm and the trim used the moment about midship. Buoyancy and its moment removed, trim about the LCF, signs documented. | ✔* |
| 21 | H | post | y+ statistics over the whole `ship` zone including the air-wetted hull; verdict biased to "poor". Water-fraction mask ≥ 0.5. | ✔ |
| 22 | L | yplus | Non-finite y+ values truncated the area array instead of masking it (wrong area weights). | ✔ |
| 23 | M | hydrostatics | A fixed `hull_prisms.first_height` left last height, coverage, transition ratio and y+-per-speed stale. Design rebuilt with the fixed height. | ✔ |
| 24 | L | hydrostatics | Fluent Meshing working unit chosen by hull length put 10–30 m hulls below Fluent's recommended minimum size range. Unit from the smallest size (mm/cm/m). | ✔ |
| 25 | L | naval_arch | ITTC-78 roughness allowance is the 1978 formula while the docstring cited the 2017 split; adding C_A to it double-counts. Docstring corrected. | ✔ |
| 26 | L | checks | Cell-count estimate 35 % low; cells-per-wavelength thresholds too strict. Calibrated against the measured mesh (×1.5), thresholds 40/15. | ✔ |

### 4.3 Pipeline logic

| # | S | Where | Finding | Status |
|---|---|---|---|---|
| 27 | H | run_hull_resistance | Relative `work_dir` handed to Fluent whose cwd was moved into the output folder — outputs below `<cwd>/runs/…/runs/…`. Paths resolved once; every stage resolves `out_dir`. | ✔* |
| 28 | H | run_hull_resistance | Stages after hydro silently reused a stale `hull_params.json` after config changes. Fingerprint of the hydro-relevant sections, checked by every stage. | ✔ |
| 29 | M | all stages | Fluent / Fluent Meshing / Geometry sessions exited only on the success path (licence leak on any error). `try/finally` everywhere (an orphaned `mpiexec` tree from one such failure was found and killed during the audit). | ✔* |
| 30 | M | run_hull_resistance | Pipeline state lost when a stage failed after writing files. State saved in `finally`. | ✔ |
| 31 | M | solver | Sweep with `stop_after_iteration`: speeds 2…n ran with adaption frozen; report-file retarget failures were only logged. | ✔ |
| 32 | M | run_hull_resistance | Sweep speeds above the sizing speed ran without a warning (prism band / y+ sized for the design speed). Raises (warns in dry run). | ✔ |
| 33 | L | run_hull_resistance | Hull/work paths resolved against the CWD, the database against the package root; GUI used a third rule. One rule: relative to the project file. | ✔ |
| 34 | L | geometry/hydro | `hull.cad_units_scale` ignored by the PyAnsys tessellation (applied by cadquery and the domain build). | ✔ |
| 35 | L | cad_tessellate | cadquery loaders used the first solid of a multi-solid STEP only. | ✔ |
| 36 | L | geometry | CLI crashed with `TypeError` when `hull_params.json` was missing. | ✔ |
| 37 | L | post | `named_expressions.compute()` returns None in 0.42: the expression fallback was dead code. | ✔ |

### 4.4 Geometry and meshing stages

| # | S | Where | Finding | Status |
|---|---|---|---|---|
| 38 | H | geometry | Heel/drift applied **before** the half-hull mirror: a full-domain hull built from a half hull was wrong (the hydro stage mirrors first). Mirror/split now precede the attitude. | ✔ |
| 39 | M | geometry | `set_shared_topology` failure swallowed with a promise ("Fluent will apply it") that nothing kept. Raises, or defers when `mesh.fluent_share_topology` is set. | ✔ |
| 40 | M | geometry | GUI hull face groups never matched the face fragments left by the boolean cut at the waterline (centroid test). Bounding-box containment, 9-value entries, legacy 3-value entries kept. | ✔ |
| 41 | M | meshing | Task `Execute()` / `AddChildAndUpdate()` results and `Errors()` never checked: a failed task was followed by a mesh write. `_execute()` helper. | ✔ |
| 42 | M | meshing | Missing labels not detected; a BOI without a label was sized on another BOI's label. Required labels validated; strict BOI matching with a single-label legacy fallback. | ✔ |
| 43 | L | meshing | `InvokeShareTopology: Yes` inserted an *Apply Share Topology* task that was never executed. | ✔ |
| 44 | L | meshing | Fallback boundary table fabricated "old type" lists and re-typed the internal interface. | ✔ |
| 45 | L | meshing | Mesh quality never captured. Transcript callback reads cell count and minimum orthogonal quality. | ✔* |
| 45a | M | meshing | *Update Boundaries* ignores the new types unless the `Old*` label/type lists are sent (found in the end-to-end run: inflow/side/top stayed walls, the solver re-typed them). The proven table with the old types is always sent. | ✔* |
| 45b | L | meshing/config | The optional *Improve Surface Mesh* task (on by default) made the surface mesh worse in both live runs (max skewness 0.50 → 0.55, Fluent warning). Off by default, documented. | ✔* |
| 45c | L | post | The Fluent contour picture used Fluent's "top" view (looks along y: free surface edge-on) with the global z range as colour range — an unreadable picture. Plan view, wave-elevation range. | ✔* |

### 4.5 GUI

| # | S | Where | Finding | Status |
|---|---|---|---|---|
| 46 | M | workers | Fluent transcript (printed from PyFluent's streaming thread) bypassed the console; `sys.__stdout__` is None under `pythonw`. Thread-safe writer, `[fluent]` prefix. | ✔ |
| 47 | M | state | Hull face groups were discarded on every reopen and the next save wrote them away. Saved with bounding boxes and restored by centroid matching. | ✔ |
| 48 | L | app | `chdir(ROOT)` before resolving `config` / `--hull`; a missing explicit file fell back silently to the defaults. | ✔ |
| 49 | L | app | Closing the window during a run abandoned the licensed session. Asks, stops, waits. | ✔ |
| 50 | L | app/state | Gizmo BOI edits, units edits did not mark the project modified; units edits did not reload the hull; reload/flip lost the user's BOIs and groups; a project with a missing hull kept the previous hull in the viewport; validation cases left absolute propeller values in force; checks received the model-frame hull; the ghost hull was mirrored after the attitude. | ✔ |
| 51 | L | state | A new temporary folder with the hull STL per Checks click. One reusable scratch folder. | ✔ |
| 52 | L | doctor | Python policy and uv detection did not match the project's lock (3.12–3.13, `python -m uv`). | ✔ |

### 4.6 Packaging, launchers, tests, documentation

| # | S | Where | Finding | Status |
|---|---|---|---|---|
| 53 | M | launch.bat/.sh | The 1 GB environment was created inside the OneDrive-synced project; the pip fallback used any Python. `UV_PROJECT_ENVIRONMENT` in `%LOCALAPPDATA%` when synced; pip fallback installs the project; pause on GUI error; `set -u`-safe argument arrays. | ✔* |
| 54 | L | checks | No warning for run outputs / SQLite database inside a synced folder. | ✔ |
| 55 | L | pyproject/docs | The `ansys-fluent-core<0.43` pin was justified with a false claim (0.43 needs an unreleased `ansys-units`; it needs `ansys-units>=0.10,<1.0`, which exists). Reason restated: 0.42.2 is the validated release. | ✔ |
| 56 | L | tests/tools | pytest needed the checkout on the path; the wheelhouse export listed the project itself; the headless GUI test needs cadquery; the GUI driver reused a stale database. Report-definition, backflow and pseudo-time paths added to the validator. | ✔ |
| 57 | L | docs | README/START_HERE/docs described a "verified" state that no live run supported (e.g. "area evaluated from the expression after initialisation"); Reynolds number comment (4.4 × 10⁶ vs 4.9 × 10⁶ with the panel viscosity). Rewritten from the live results. | ✔ |

### 4.7 Second round — remaining confirmed findings of the multi-agent audit

| # | S | Where | Finding | Status |
|---|---|---|---|---|
| 58 | H | solver | `_try()` returns `True` for a `None` result; a numeric consumer would read it as 1.0 (the wetted-area check). Booleans rejected; documented. | ✔ |
| 59 | H | GUI state | Switching the domain symmetry discarded BOIs added or edited in the session. Live BOIs kept. | ✔ |
| 60 | M | GUI panels | BOI value edits, the enabled flag, "clear groups" and "reset types" never marked the project modified. `touch()` everywhere. | ✔ |
| 61 | M | GUI app | Starting the GUI with a saved project file bypassed the defaults merge (KeyError on older files). Merged. | ✔ |
| 62 | M | meshing | Hull face groups `ship_<group>` were excluded from the hull face size (exact `ship` match). All `ship*` labels sized. | ✔ |
| 63 | M | GUI viewport | Affine gizmo release reset the actor matrix without redrawing the BOI. `boiReleased` → redraw. | ✔ |
| 64 | L | sweep/refine | The stop button was honoured only between stages; sweeps and studies could not be stopped. `should_stop` polled between points. | ✔ |
| 65 | L | solver | `_pick()` substituted schemes silently. Requested and applied values logged, applied schemes in the manifest. | ✔ |
| 66 | L | hydro stage | `hull.mesh_file` silently preferred over the CAD, no message when missing. Printed; warning; geometry extents cross-checked (see §4.3). | ✔ |
| 67 | L | geometry | Half/full detection from backend bounding boxes only. Hydro classification used first. | ✔ |
| 68 | L | yplus | Prism design ignored `mesh.size_factor` at refinement levels (transition ratio against the unscaled surface size). | ✔ |
| 69 | L | hydrostatics | `find_waterline` guarded the upper bracket only; tiny displacements gave an opaque `brentq` error. | ✔ |
| 70 | L | cad_tessellate | IGES was reported as "cadquery missing". Distinct message: the Geometry Service reads it. | ✔ |
| 71 | L | post / GUI | `dict.get(key, nan)` did not shield explicit `None` y+ values (TypeError in the report and the GUI). | ✔ |
| 72 | L | pipeline | `config_run.yaml` overwritten by `--dry-run` and `--stages report`; dry-run solve summary KeyError on a trimmed config. | ✔ |
| 73 | L | GUI state | Saved projects stored absolute hull paths. Relative when inside the project folder. | ✔ |
| 74 | L | GUI checks | "Install missing" could run twice at once into the live environment. Guarded. | ✔ |
| 75 | L | launch.bat | The doctor marker was written even when the quick doctor failed. | ✔ |
| 76 | L | packaging | `numpy>=1.26` declared while a test uses `np.trapezoid` (NumPy 2). Floor raised. | ✔ |
| 77 | L | examples | `examples/wigley/expected_hydro` was a stale, unreferenced output of an older schema. Removed. | ✔ |
| 78 | L | docs | `uv run hullres-gui` without `--no-sync`; Python download wording vs `.python-version`. | ✔ |

Findings from the review that were checked and **not** adopted, with the reason: unconditional
scaling of the mesh from the manifest unit (Fluent 2026 R1 auto-scales a mm mesh to metres on
read, so the live extent check with a hard fail is the safer design); the task `State()` gate in
the meshing stage (`Forced-up-to-date` is a legitimate state); replacing the 1978 ITTC roughness
formula with the 2017 pair (kept and documented); counting the dry hull in the cell-count
estimate (the measured calibration factor absorbs it); recording sweep/refinement points in the
run database before the study ends (partial curves are written after every point already);
keeping a displacement-defined waterline as such in saved GUI projects (the GUI's waterline slider
defines a draft by design); re-using the GUI's tessellation settings in the pipeline (both are
fine tessellations of the same STEP); and the mismatch of the hull and free-surface prism stacks
at the waterline, which Fluent resolves by stair-stepping (reported in the transcript, now logged).

## 5. Facts about Fluent 2026 R1 / PyFluent 0.42.2 established live

These are the behaviours that no offline reading could have found; they are now encoded in the
code and in `tools/validate_api_paths.py`:

- Enabling the VOF model sets `setup.general.solver.time` to `transient`.
- No phase volume fraction can be used in a named expression; `Area([...])`,
  `Sum(FaceAreaMagnitude,[...])` and `Sum(WallShearStressVector.x*FaceAreaMagnitude,[...])` are valid.
  An invalid expression exists with `get_value.is_active() == False` and blocks initialisation.
- Expression reports: `single_valued_expression[x].definition`.
- Pseudo-time relaxation keys: density, body-force, mp, k, omega, turb-viscosity, temperature;
  pressure/momentum under `controls.p_v_controls.explicit_*_under_relaxation`; the volume-fraction
  explicit relaxation of `p_v_controls` is inactive.
- `controls.equations` keys: flow, kw, mp, temperature.
- `mesh.adapt.set.dynamic_adaption` is a command; `viscous.options.curvature_correction` a group;
  `mesh.size_info()` and `named_expressions.compute()` return None.
- The pressure force on the hull includes the hydrostatic buoyancy (373.4 N vs 372.3 N at rest).
- Report files start with `"coefficients-rfile"`, a quirky second line and the real header
  `("Iteration" "cd_drag" …)`; `SurfaceData` exposes `vertices, connectivity, face_centroids,
  face_normals`; `LiveFieldData` has no `get_scalar_fields_info()`.
- Fluent auto-scales a mesh written in mm by Fluent Meshing to metres when the solver reads it.
- Fluent Meshing labels for the exported domain: `boi-boi_wake, boi_wake, bottom, fluid_air,
  fluid_water, inflow, interface, midplane, midplane_finer, outflow, ship, side, top`; the solver
  sees `inflow/inflow.1, outflow/outflow.1, ship/ship.1, side/side.1, midplane_finer/midplane_finer.1`.
- 1 158 422 cells; about 9 s per iteration on 16 processes (176 s for 20 iterations).

## 6. Verification of the fixed version

| Check | Result |
|---|---|
| `pytest tests --ignore=tests/test_gui_headless.py` | 43 passed (hydrostatics against the analytical Wigley values, naval architecture, GCI, wake, sweep, validation, checks, run DB, PDF, CLI paths, three mock Ansys sessions, the audit regression tests) |
| `tools/validate_api_paths.py` (PyFluent 0.42.2) | 2026 R1: 111/111 solver paths + all meshing arguments; 2025 R2 / 2025 R1: 110/111 (predefined VOF adaption criterion is a 2026 R1 addition); 2024 R2: 98/111 (no VOF settings in that release's API — the solver stage stops with a message) |
| `tests/gui_driver.py` (scripted GUI, real display) | 60 checks, 0 failures (project new/open/save, hull load, waterline, trim, BOIs incl. gizmo, face groups, boundary types, validation case, checks page 44 ok / 0 fail, run DB, PDF) |
| Live end-to-end run of the fixed pipeline | see §6.1 |

### 6.1 Live end-to-end run (Fluent 2026 R1)

`hullres-run _trial_fixed.yaml --iterations 60` (all stages hydro → check → geometry → mesh → solve →
post → report, 16 solver processes, `work_dir` outside the synced folder). Exit code 0; the whole
chain took 12 minutes. Evidence (logs, JSON, Markdown, figures, PDF) is in `audit_evidence/`.

| Stage | Time | Result |
|---|---|---|
| hydro | 1 s | LWL 3.014 m, T 0.1884 m, ∇ 0.07589 m³, WSA 1.351 m², Fn 0.2670, Re 4.91 × 10⁶; hull prisms sized for y+ 50 (h₁ 1.49 mm, 8 layers) |
| check | 0 s | 37 ok, 1 warning (BOI resolves 34 cells per transverse wavelength, workshop value), 0 failures |
| geometry | 10 s | hull re-oriented, mirrored to +y, shared topology set, 9 named selections, single `wigley_demo_domain.scdocx` file |
| mesh | 145 s | 1 158 422 cells, minimum orthogonal quality 0.18 read from the transcript; Fluent's task warnings surfaced (stair-stepping at 18 locations) |
| solve set-up | ~90 s | solver time **steady** after the VOF set-up; five valid named expressions; `cf_friction` as a single-valued-expression report; pseudo-time global time step; pressure 0.7 / momentum 0.3 relaxation applied through `p_v_controls`; `temperature` equation frozen; initialised wetted area 0.675689 m² vs hydrostatics 0.675713 m² (−0.004 %); vertical pressure force at rest 373.4 N vs ρgV/2 = 372.3 N (+0.32 %) |
| solve | 414 s | 60 iterations (6.9 s per iteration); case + data written; `coefficients.out` with named columns |
| post | in-session | forces from the reduction API; dynamic wetted area 0.6682 m²; y+ on the wetted hull: mean 50.5, p5 37.2, p95 57.3, 99 % inside 25–100 → **good** (target 50 — the prism calculator works); nominal wake w_n 0.185; wave profile crest +0.040 m at the bow; Kelvin pattern visible in the mirrored free-surface contour; validation table vs the Wigley experiment |
| report | 1 s | `wigley_demo_report.pdf` (540 kB) with the figures; run recorded in the SQLite database |

Numbers after 60 iterations (not converged; the workshop needs 3000): C_T 0.00703 (drag report still
falling from 0.0168 at iteration 1; Holtrop 0.00468, experiment 0.00429), C_F 0.00386 (ITTC-57
0.00341), bow crest +0.0396 m (workshop +0.038 m), buoyancy-corrected sinkage 6.0 mm down and
trim −0.18° — orders of magnitude consistent with a captive model, where the original code would
have reported a 12 cm "sinkage". A converged run is started separately (see §7).

Two further corrections came out of this run and are included: the meshing stage must send the
`OldBoundaryLabelList` / `OldBoundaryLabelTypeList` arguments (the task ignores the new types
without them — the solver's zone re-typing caught it, so the run was still correct), and the
optional *Improve Surface Mesh* task degraded the surface mesh in both live runs (maximum skewness
0.50 → 0.55 with Fluent's own "quality has deteriorated" warning), so it is off by default now.
The Fluent contour picture was also fixed on this run: Fluent's "top" view looks along y and showed
the free surface edge-on with the colour range spanning the whole domain depth; the picture now
uses the plan view with the wave-elevation range.

## 7. Residual risks and recommendations

- **Convergence**: the workshop needs about 3000 iterations (≈ 6 h on this machine at 7 s per
  iteration); the verification run above is shorter and demonstrates the pipeline, not the
  converged C_T. A full-length run of the audited pipeline was started at the end of the audit
  (`C:/Users/Santhan/hullres_runs/wigley_demo_full`); it was not waited for. Its iteration-300
  values and the full post-processing of its saved state at iteration 2000 are in section 9.5.
- **Sweep and refinement** were exercised with mock sessions and the retarget logic was reviewed;
  they were not run live within this audit (each is several solver runs).
- **OneDrive**: the project folder is synced. Keep `work_dir` and `database.path` outside the
  synced tree (the set-up checks now warn); the launcher keeps the environment in `%LOCALAPPDATA%`.
- **Fluent 2024 R2 and older** are not supported by the settings-API solver stage (no VOF settings
  objects); 2025 R1+ is required, 2026 R1 is the validated target.
- **cadquery** is needed for licence-free STEP handling in the GUI and the hydro stage; without
  it the hydro stage tessellates through the Geometry Service (licensed).
- **Pictures**: Fluent's hard-copy export in `no_gui` mode prints a `CX_Hardcopy_Window` message
  on the console although the PNG is written correctly (checked twice); if a picture is ever
  missing, `solver.ui_mode: hidden_gui` is the alternative.
- **Not reproduced in this audit**: the full 3000-iteration convergence (iteration 2000 is the most
  converged state post-processed), the speed sweep and the
  refinement study as live Fluent runs (mock-tested and reviewed only), and the full-domain
  (heel/drift) geometry path on the Geometry Service.
- **Runs started from the auditing session** wrote to `%LOCALAPPDATA%\hullres\runs`; that process
  ran inside a packaged (MSIX) app container, so Windows mirrors those files to the container's
  `%LOCALAPPDATA%\Packages\<package>\LocalCache\Local\hullres\runs` folder. The evidence that
  matters is copied into `audit_evidence/` in the project folder, with the logical paths.

## 8. Files changed

`run_hull_resistance.py`; `hullres/solver_pyfluent.py`, `post_pyfluent.py`, `meshing_pyfluent.py`,
`geometry_pygeometry.py`, `hydrostatics.py`, `yplus.py`, `checks.py`, `boundaries.py`, `sweep.py`,
`refine.py`, `cad_tessellate.py`, `naval_arch.py`, `report_pdf.py`, `__init__.py`;
`hullres_gui/app.py`, `state.py`, `workers.py`, `viewport.py`, `panels_setup.py`, `panels_extra.py`,
`doctor.py`, `__init__.py`; `launch.bat`, `launch.sh`, `pyproject.toml`, `requirements.txt`,
`config.yaml`, `tools/validate_api_paths.py`, `tools/make_wheelhouse.bat`;
`tests/test_smoke_mock_sessions.py`, `tests/test_gui_headless.py`, `tests/gui_driver.py`,
`tests/test_cli_paths.py` (new); `README.md`, `START_HERE.md`, `docs/*.md`, `CHANGELOG.md` (new),
`AUDIT_REPORT.md` (this file).

## 9. Version 0.5.0 — additions after the audit (9 November 2026)

Requested after the audit was delivered: live simulation progress in the GUI, numerical and
engineering convergence marks with an auto-stop option, Stop and Terminate with a save-or-discard
question, the number of cores asked at the start of a run, a choice of project and output folders,
an interactive HTML report with the CFD solution in 3-D and hover graphs exportable as CSV/JSON,
mesh pictures, and no trace of the assistant's name anywhere in the delivery.

### 9.1 What was built

| Area | Implementation |
|---|---|
| Progress | `hullres/progress.py`: thread-safe state (stage, task, point, iteration/count, s/it, ETA, cells, residuals, monitors), Fluent transcript parser (header + iteration lines, truncated report names mapped back), `progress.json` writer, sinks (GUI signal, console lines), live-session registry with `interrupt_sessions()` / `terminate_sessions()`. Every stage reports (meshing task names, case set-up, post steps, report writing). |
| Convergence | `hullres/convergence.py`: numerical mark (all scaled residuals below `residual_target`), engineering mark (`cd_drag` within `tolerance_pct` over `window` iterations, half-window drift below half the band, not before `min_iterations`), stop policy `none / numerical / engineering / either / both`, final assessment from the report file and transcript (`resistance_results.json["convergence"]`). |
| Stop / terminate | `run_case` iterates in blocks of `solver.stop_check_every`; between blocks `should_stop()` (GUI) and the convergence policy are checked; `save` writes case+data and post-processes, `discard` writes nothing, `converged` behaves like `save`; Fluent is also asked to `interrupt(interrupt_at="end of iteration")` and interrupted blocks are counted from the transcript. Terminate kills the sessions (`force_exit`) and the GUI keeps or deletes the solver outputs. Sweep and refinement honour both. |
| Dialogs | `hullres_gui/dialogs.py`: StartDialog (project folder / name, recent projects), RunDialog (solver and meshing cores, precision, iterations, stop block, Fluent window, output folder), StopDialog (save / discard / after stage; keep / delete files). |
| GUI | Action-bar Stop… / Terminate…; bottom-bar progress bar with percentage, summary and NUM / ENG marks; Solve page *Convergence marks and auto-stop* card, *Simulation progress* card (bar, pills, table ticking every second, residual plot); Results page *Build reports* (PDF + HTML), CFD hull fields and CFD free surface in the 3-D viewport; chart export (right-click, monitors buttons). |
| Reports | `hullres/report_html.py` (self-contained Plotly report: 3-D CFD scene with field dropdown, whole / half / mesh buttons, interactive charts with PNG / CSV / JSON buttons, `report/data/*.csv|json`, mesh pictures, convergence marks); `report_pdf.py` mesh and convergence sections; `post_pyfluent.export_surfaces_3d` (npz + vtp) and `mesh_pictures` (hull surface, centre plane, midship, still-water plane). |
| CLI | `--processors`, `--mesh-processors`, `--work-dir`, `--stop-on`, `--quiet-progress`. |

### 9.2 Verification

- **Unit tests** (`tests/test_progress_convergence.py`, 15; `tests/test_report_html.py`, 5): the
  parser on real 2026 R1 transcript lines (names, truncated names, malformed lines), rate / ETA /
  fraction / `progress.json`, sink safety, the marks and every stop policy, the drift and ramp
  rules, `assess_from_files`, `run_case` block stops (save / discard / converged / full run /
  adaption freeze, the block total kept), a sweep that carries on after a convergence auto-stop
  and ends on a user stop, the session registry with a late Terminate, the HTML build with every
  figure and the on-disk exports, the CSV/VTP fall-backs, the triangulation helpers,
  `export_surfaces_3d` on the mock session. All 64 tests of the project pass (63 without the GUI
  test, plus the headless GUI test).
- **GUI smoke test** (`tests/gui_driver.py`, 81 checks): HTML report built and labelled, progress
  card and bottom bar fed with synthetic transcript records (bar 13 %, 13 rows, residual curves),
  both convergence pills reached (numerical at iteration 21, engineering at 20), stop / terminate
  / run / project dialogs, stop policy written to the project, chart export CSV + JSON.
- **Live post stage on the finished 60-iteration Wigley case** (Fluent 2026 R1, 4 processes,
  214 s): 3-D export of the hull (30 177 vertices, 15 065 faces, fields y+, C_p, pressure, wall
  shear, water fraction), the free surface (41 354 vertices, 79 212 triangles from the iso-surface
  connectivity) and the propeller plane (7 704 points); the four mesh pictures saved by Fluent
  (the first attempt drew two of them in a near-white automatic colour — the mesh display now sets
  black edges explicitly); the convergence assessment (numerical not reached: continuity 8.7e-2;
  engineering not reached: C_d band 102 % over the available 60 iterations); PDF (1.3 MB) and
  HTML (13.6 MB with Plotly embedded, 27.7 MB before the per-vertex hover texts and the wireframe
  coordinates were replaced by `%{intensity}` hovers and edge indices expanded in the browser).
  The HTML was opened in a browser: sections, tables, interactive monitor charts with range slider
  and download buttons, the convergence table and the 3-D scene (hull, mirrored free surface with
  the Kelvin pattern, two colour bars, field dropdown, whole / half / mesh buttons) render without
  console errors.
- **Live GUI probe with a real solve**: see 9.3.

### 9.3 Live GUI probe (real Fluent solve, 4 processes, stop-and-save request)

A scripted probe (`gui_live_probe.py`, kept with the evidence) drove the real GUI: the Wigley STEP
loaded, hydro → check → solve → post → report started through `MainWindow.run_stages` on a copy of
the finished case (mesh re-used, 60 iterations configured, blocks of 10, 4 Fluent processes, no
dialogs because the probe runs non-interactively), a *stop now and save* request issued through
the worker as soon as the progress state showed iteration 14.

| Observation | Result |
|---|---|
| Progress while iterating | bottom bar 58 %, summary `solve · iteration 18/20 · 21.56 s/it · ETA 0:43`, NUM / ENG marks shown, console streaming the transcript; Solve-page card with 15 rows (the `/20` total was Fluent's block count — a defect found by this probe and fixed: the configured total is kept, with a unit test) |
| Stop request at iteration 14 | the solve ended after **19** iterations (report file 19 rows, transcript 19 iterations): Fluent 2026 R1 honoured `interrupt(interrupt_at="end of iteration")` sent from the GUI thread, one iteration before the block boundary at 20; from the click to the end of the pipeline (case + data written, post-processing, both reports) 193 s |
| State kept | `solver_manifest.json`: `stopped = "save"`, `iterations_run = 19`; `wigley_demo_final.cas.h5/.dat.h5` written; post stage complete (C_T 0.0106 after 19 iterations, 3-D surfaces, four mesh pictures, convergence assessment "not reached" for both marks); PDF 1.9 MB and HTML 13.7 MB written, 18 chart data files |
| GUI afterwards | status `STOPPED (SAVE)`, Stop / Terminate buttons disabled again, run recorded |

The stop therefore acts within a few iterations on this release; on a release that ignores the
interrupt it acts at the end of the current block (`solver.stop_check_every`).

A second probe pressed **Terminate** (keep the files) at iteration 6 of the same case: the
pipeline ended 22 s later, the GUI showed `TERMINATED (FILES KEPT)` with the Stop / Terminate
buttons disabled, no case + data were written, the solver folder kept the set-up case, the report
file and the transcript, and a process listing afterwards showed only the Fluent processes of the
unrelated 3000-iteration run that was still computing on the machine (the probe's session, started
at 07:00, was gone).

### 9.4 Residual risks

- `run_calculation.interrupt` was called from the GUI thread while `iterate()` blocked in the
  worker; whether Fluent honours it before the block ends is release-dependent (see 9.3 for what
  2026 R1 did). The block check (`solver.stop_check_every`, default 20 iterations) is the
  guaranteed path.
- The engineering mark judges one monitored quantity; a run whose drag is steady but whose free
  surface is still moving would pass it. Use `both` or a longer window for validation-grade work.
- The self-contained HTML report is large for a 1 M-cell case (about 10–15 MB); `report.html_plotlyjs:
  cdn` removes 4.7 MB but needs internet access to view.
- Mesh pictures and the 3-D export need `ui_mode: hidden_gui` or `gui` (a graphics-capable Fluent
  session), as the wave-elevation picture already did; with `no_gui` they are skipped with a log line.


### 9.5 The 3000-iteration case: iteration 300 and the saved state at iteration 2000

The full-length run of the Wigley case (1 158 422 cells, 16 processes, started at the end of the
audit) was not waited for. Its report file holds every iteration, so the values at iteration 300
were read directly; its most recent saved state (autosave at iteration 2000 — the autosave keeps
the two newest data files, so 500 and 1000 had already been rotated out) was post-processed in full
with the 0.5.0 code in a separate 4-process session next to the running case
(`audit_evidence/wigley_demo_at2000/`, 207 s: forces, y+, wake, free surface, 3-D surfaces, four
mesh pictures, convergence marks, PDF and HTML report).

| Quantity | Iteration 300 | Iteration 2000 | Workshop / reference |
|---|---|---|---|
| C_T (= Fluent C_d) | 0.00532 (+9.0 %) | 0.00475 (−2.7 %) | 0.00488 |
| C_F | 0.00356 (−4.0 %) | 0.00356 (−4.0 %) | 0.00371 |
| C_P = C_T − C_F | 0.00176 | 0.00119 | 0.00117 |
| R_T full ship [N] | 7.565 | 6.758 | Holtrop-Mennen 6.652 |
| Wave crest / trough on the hull [m] | — | +0.0357 / −0.0180 | +0.038 / −0.019 |
| Wall y+ on the wetted hull | — | 48.3 mean, 99 % in 25–100 | target 50 |
| Numerical mark (residuals < 1e-3) | not reached (continuity 4.6e-2) | not reached (continuity 1.44e-3) | — |
| Engineering mark (C_d within 0.5 % over 200 it.) | not reached (band 32 %) | reached at 1956, not held (band 0.33 %, drift 0.22 %, trend 0.41 % > 0.125 %) | — |

At iteration 2000 the coefficients are within 3–4 % of the workshop values and the Kelvin pattern
is fully developed; the drag coefficient still falls slowly, which the trend criterion of the
engineering mark detects (its band and half-window tests alone would have passed). Against the
Wigley cooperative experiment, transferred to the CFD Reynolds number, C_T is 10.9 % high.

### 9.6 Review of the 0.5.0 additions

A multi-agent review (7 reviewers, 2 independent skeptics per finding, then a completeness critic
whose findings are verified the same way) raised 61 findings on the first version of the additions.
All were addressed in the code before or during verification; the skeptics found the proposed fix
already in place for 52 of them, confirmed 2 (Stop / Terminate doing Fluent I/O on the GUI thread;
closing the window blocking the GUI for the rest of a solve) and split on 1 (an outcome marker that
was never cleared) — all three fixed. The remaining verdicts and the critic's own findings are
summarised in `audit_evidence/review_050.md`.

### 9.7 The converged 3000-iteration state

The full-length run finished after 37 384 s (10.4 h, 16 processes). Its final case + data were
post-processed with the final code (4 processes, 137 s; `audit_evidence/wigley_demo_at3000/`):

| Quantity | Iteration 2000 | Iteration 3000 (final) | Workshop / reference |
|---|---|---|---|
| C_T (= Fluent C_d) | 0.00475 | 0.00475 (−2.7 %) | 0.00488 |
| C_F | 0.00356 | 0.00356 (−4.0 %) | 0.00371 |
| C_P | 0.00119 | 0.00119 | 0.00117 |
| R_T full ship [N] | 6.758 | 6.750 | Holtrop-Mennen 6.652 |
| Wave crest / trough on the hull [m] | +0.0357 / −0.0180 | +0.0357 / −0.0181 | +0.038 / −0.019 |
| Numerical mark (all scaled residuals < 1e-3) | not reached (continuity 1.44e-3) | reached at iteration 2252 (continuity 6.5e-4 at 3000) | — |
| Engineering mark (C_d within 0.5 % over 200 it.) | reached at 1956, not held (trend 0.41 %) | band 0.16 %, drift 0.11 %, trend 0.19 % > 0.125 %: not held | — |
| Sinkage / trim of the free hull (KG 0.100 m, tow through the CG, still-water load of the CFD faces) | 5.61 mm / 0.0049° bow down | 5.62 mm / 0.0057° bow down | — |

Between iterations 2000 and 3000 the resistance fell by 0.12 %: the engineering mark's trend test
still sees that slow drift, its band and drift tests alone would have passed. The coefficients are
3–4 % from the workshop values.

### 9.8 Results on the geometry, centre of gravity, stability and moments

Built after the user asked for graphs superimposed on the geometry, the CG input and stability
values, and moment calculations (section *CFD results on the geometry* and *Centre of gravity,
stability and moments* of the README). Checks:

- **Force integrals**: on the live iteration-2000 and 3000 states the face pressures and wall-shear
  vectors reproduce Fluent's pressure and viscous forces to 1e-7 (ratios 1.0000000); the
  hydrodynamic pressure distribution integrates to 1.69325 N against Fluent's 1.69327 N.
- **Righting arms**: the slope of the Wigley GZ curve at 1° gives KM_T = 0.159091 m against
  0.159088 m from the upright hydrostatics; a box hull reproduces the wall-sided formula
  GZ = sin φ (GM + ½ BM tan²φ) to 2e-5 m and the deck-edge immersion angle of the closed-form
  triangle section (51.34°).
- **Moments and attitude**: given the same inputs (the STL buoyancy, the tow on the still waterline,
  BM_L as the stiffness) the new coupled estimate reproduces the earlier code's numbers exactly
  (sinkage 5.715 mm, trim 0.01582°). The final code removes the still-water load integrated over the
  CFD hull faces (743.89 N, LCB +0.004 mm) instead of the STL's rho g V at its LCB (744.51 N,
  −0.11 mm): the hydrodynamic pitch moment about the CG of the converged state is −0.271 N·m (−0.189
  with the STL buoyancy). With the tow through the CG (KG 0.100 m) the free hull sinks 5.62 mm and
  trims 0.0057° bow down, 0.018° with the tow on the still waterline: the drag acts below the
  waterline, so the trim depends on where the tow force acts; the sinkage does not.
- **Live**: both saved states were re-posted in Fluent with the new extraction: all nine views
  drawn (49 595 points on the half-draught plane, 366 points on the computed waterline), both
  reports built and checked in a browser (heel slider, hover, exports). The final state was
  re-posted again with the final code; the iteration-2000 data file had meanwhile been rotated out
  by the autosave (it keeps the two newest), so that folder's views and reports were rebuilt with
  the final code from its post-stage results (`audit_evidence/rebuild_at2000.log`).
- Tests: `tests/test_stability_views.py` (box hull in closed form, moment transfer and attitude,
  views from a synthetic export with face data, Plotly figures, missing data); 73 tests pass.

### 9.9 The review's critic findings, fixed

The completeness critic of the 0.5.0 review raised eight findings that both skeptics confirmed:
a stale case+data reference after a terminated or crashed re-run; a stop between sweep points or
refinement levels still running a block; a report file open in another program failing the report
stage; the chart export writing log10 values; the dry hull exported as y+ = 0; the HTML 3-D free
surface re-triangulated across the hull's waterplane above 70 000 vertices; a Terminate recorded as
a failure and Ctrl+C leaving progress.json running; project names with reserved characters. All
eight are fixed (CHANGELOG 0.5.0, *Fixed*), with tests where the behaviour is testable without
Fluent.

### 9.10 Review of the views, stability and moments work

A second multi-agent review covered the results on the geometry, the centre of gravity, stability
and moments, and the eight critic fixes: five reviewers (physics and naval architecture;
robustness; pipeline, PyFluent API and state; reports and GUI; tests and claims), two independent
skeptics per finding (one tracing the code and running it, one judging intent and impact), then a
completeness critic verified the same way. Of 47 findings, 40 were confirmed by both skeptics, 5
split and 2 refuted; the 45 confirmed or split findings reduce to about 25 distinct issues, all
fixed (CHANGELOG 0.5.0, *Fixed — confirmed by the review of the views, stability and moments*).
The most consequential:

- the views took the hydrostatics' model-frame bow and stern as CFD coordinates (harmless for the
  Wigley, whose file origin is at midship; wrong for any other hull file);
- the moments removed rho g V of the STL hydrostatics at its centre of buoyancy, while Fluent
  integrates the still-water pressure over its own hull faces: on the converged Wigley the
  difference is 0.62 N in force and 0.086 N·m in pitch moment about the origin, a 40 % change of
  the hydrodynamic pitch moment; the still-water load of the faces is now used;
- KG was measured from the lowest point of the hull as modelled, so a 1° trim moved the keel by
  26 mm and GM_T by half; LCG, KG, TCG and the tow height are now fixed to the level ship.

`tests/test_review_fixes.py` adds physical-sign, closed-form and frame tests for these. The full
review is in `audit_evidence/review_views.md`.

The completeness critic raised ten more findings; the skeptics refuted one (the set-up checks do not
see the CG: its warnings are in the GUI card and the reports) and nine stand, all fixed (CHANGELOG
0.5.0, *Fixed — the completeness critic of the second review*). The two medium ones:

- the advice for a CG off the LCB said to set `waterline.trim_deg`; with the waterline given as a
  draft, which is measured from the lowest point of the trimmed hull, that re-floats the hull lighter
  (on the Wigley about 20 % per degree of trim). The advice now names the floating trim together with
  `waterline.displacement_t`, and the GUI keeps the displacement when the trim or heel changes;
- the mesh pictures still placed their cameras and the midship cut in the model frame (the Wigley's
  origin is at midship, so its pictures were right).

The others: the HTML report no longer draws a later, never post-processed solve's monitors under
older results; the GUI calls the KN cross curve KN; a stop during the set-up is reported as keeping
nothing; `post.cfd_views: false` also applies to the HTML report; sinkage, trim and the CG reach the
sweep and refinement CSVs and the run database; *Build reports* runs off the GUI thread; a locked
chart file is no longer passed off as this build's data.

### 9.11 Verification of the critic fixes

A third review checked these fixes the same way: five reviewers of the round's changes, two
skeptics per finding and a completeness critic, 80 agents (`audit_evidence/review_round3.md`). The
reviewers' findings were confirmed 28 times and split 5 times, about 16 distinct issues; the critic
added one confirmed finding and three split ones. All were fixed. Those that changed numbers or
could lose work:

- a regression of the K1 change itself: applying a validation case to a trimmed project re-floated
  the level hull at the trimmed volume and lost the case's draft (about 20 % of the displacement at
  1° of trim). The case now levels the hull before its draft goes on;
- the constant-displacement re-float aimed at the volume of the previous re-float, so the waterline
  solver's error added up: 80 trim steps out and back made the unchanged demo fail the domain check.
  The loading condition the user sets is now kept as the target, and returning to its attitude
  restores its waterline exactly; a reload or a turn-around of the same hull keeps the displacement;
- the check for a later solve compared only row counts, and the reports took a later, discarded
  solve's outcome from the solver manifest for complete results (*state discarded*). The post stage
  now records what it read (rows, last values, transcript), the reports compare that, and the
  outcome comes from the results;
- the LCG the advice quoted was the LCB of the trimmed hull, not the ship-fixed LCG the input means,
  so at a modelled trim it left a trim; the advice now quotes the ship-fixed value that puts G above B;
- closing the window during *Build reports* blocked the GUI for up to two minutes and could abort
  the process with the report half written; the window now closes itself when the reports are done.

The rest make the outputs say what happened: stops before the solve stage and stops of sweeps and
refinement studies are reported as such; a dry run keeps the last real run's outcome; the builders'
notes, such as a locked chart file, reach the GUI log, and a locked JSON gets a dated copy as the
CSV does; the GUI's labels give the sign conventions; the redraw of the views refuses an npz the
results do not own; a read-only run database is still listed; the new columns are named for what
they hold (`sinkage_free_m`, `trim_free_deg`, and the modelled `trim_modelled_deg`,
`heel_modelled_deg`). The re-float now takes two or three volume evaluations per spin step instead of
ten or more.

`tests/test_critic_fixes.py` covers these (25 tests, among them Project-level GUI tests of the
trim, the validation case, a reload and exact round trips, a pipeline-worker test, the outcome labels
and the deferred close). 110 tests pass (`audit_evidence/pytest_050_round3.log`) and the GUI
driver's 95 checks pass (`audit_evidence/gui_driver_views.log`), among them a threaded report
build that must return within a second and deliver its result on the GUI thread. The reports of the
saved states at iterations 2000 and 3000 were rebuilt with this code
(`audit_evidence/reports_rebuilt_round3.log`); their post-processed results do not change (midship at
x = 0, KG given, no trim warning).

## 10. Version 0.6.0 — any hull, run statements, help (10 November 2026)

Requested after 0.5.0: the set-up, the post-processing and the views must fit any hull without
re-tuning; the run must say in words where it stands; every item of the GUI needs an explanation a
newcomer can follow; the panels must resize. CHANGELOG 0.6.0 lists what was built.

**What was verified, and how.** Without Ansys first (one live run followed, see 10.1):

- the Wigley demo's `hull_params.json` (mesh sizes, domain, prism design, propeller disk, reference
  values, Holtrop-Mennen) is identical, value for value, to that of the validated 0.5.0 run
  (`wigley_demo_at3000`), so the live results of sections 6 and 9 stand for it;
- the hydro stage, the set-up checks and the dry run on a transom-stern hull (`examples/transom`) at
  Fn 0.15, 0.27 and 0.5, with a speed sweep, and scaled to a 200 m ship: sensible sizes with the
  rule that set each, a propeller disk in the water ahead of the transom, no failing check;
- the post-processing functions and the views on synthetic data of the transom hull (the wave
  profile without the transom line, the wake masked by the hull, the transom force apart from
  dR/dx, the waterline with the full transom breadth);
- the convergence statement and the adaptive steady-drag check replayed on the real histories of the
  2000- and 3000-iteration Wigley runs (`audit_evidence/evidence_refreshed_060.log`): the drag
  oscillates with a period of about 270 iterations, the check holds from iteration 2704, the
  period-mean C_T is 0.004749 ± 0.21 %;
- 139 tests (`audit_evidence/pytest_050_round4.log`) and the GUI driver's 102 checks
  (`audit_evidence/gui_driver_round4.log`), among them the help sidebar, the window's minimum width
  and the checks added for a different hull.

**Not verified.** A converged solution of a hull other than the Wigley, a speed sweep and a
refinement study in Fluent, the automatic prism-layer count of a full-scale hull, a dry transom in
the solution, and hull faces grouped into extra named selections in a live solve. The multi-agent
review of this version was stopped before it finished; the map it produced before that
(`map-geometry-generality`) guided the work, and its remaining proposals (per-zone y+ statistics,
twin-screw disk lists in the views, a bottom view for flat-bottomed hulls, CAD healing, a numerical
beach, speed-dependent solver budgets) are not implemented.

### 10.1 Live run of the transom example (10 November 2026)

One live run was asked for and made: `examples/transom/transom_half.step` (4 m, transom immersed
74 mm, C_B 0.69) at 0.25 m draught and 1.452 m/s (Fn 0.232), started from the GUI with the window open,
300 iterations, nothing edited by hand (`audit_evidence/transom_demo_300`, `transom_live_300.log`).

| Stage | Result |
|---|---|
| Hydro, checks | worst check a warning (300 iterations with time-scale factor 0.1) |
| Geometry | domain built by the Geometry Service in about 10 s |
| Mesh | 1 522 161 cells in under 3 minutes, with the wave-zone box and the derived transom and propeller boxes |
| Solve | 300 iterations, about 9 s each on 16 processes, no divergence stop |
| Post | wall y+ on the wetted hull: area-weighted mean 50.7 (target 50), 98.7 % inside 25-100; transom wet, as expected at Fn_T 1.7 |
| Reports | PDF (4.9 MB) and HTML (23 MB) written |

The numbers are not a result: after 300 iterations C_T is 0.00726 at the last iteration and 0.0058
over the last 200, the drag still moves by 78 % within that window, the continuity residual is 0.096.
Holtrop-Mennen gives 0.0062 for this hull.

**What the run found.**

- *Convergence history emptied at every block (fixed).* Fluent reprints the last iteration at the start
  of each block of `solver.stop_check_every` iterations; `ConvergenceMonitor.feed` and
  `progress.parse_transcript_file` read the repeated number as a new run. The live steady-drag check and
  the divergence detection therefore worked on at most 20 iterations, and the report stated a 6.7 % band
  where the 200-iteration band was 78 %. Fixed (an equal iteration number replaces the record), with
  `test_iteration_printed_again_at_a_block_start_is_not_a_restart`; the run's assessment and reports
  were rebuilt offline from its transcript and report file (`transom_live_300_refreshed.log`). The
  3000-iteration Wigley run of section 9 was one iterate call and has no repeated lines.
- *Open.* A hull loaded into a project keeps the project name, so the files of this run are called
  `wigley_demo_*`. On a display of about 1536 x 780 logical pixels the action bar, wrapped in the narrow
  left column next to an open help sidebar, hides the 3-D view.

## 11. Version 0.7.0 — the comments of the first live session (10 November 2026)

After watching the live run the user asked for: values at the left of their table cells and columns that adjust; a
help mark on every section explaining each parameter; the propeller plane in the 3-D view; a simple mesh choice
(coarse / medium / fine with the y+ that follows) above the detailed settings; hull faces assigned automatically; a
sweep meshed for its highest speed with a question whether to remesh; a set-up that cannot change during a run; and
graphs that do not zoom while the page is scrolled. CHANGELOG 0.7.0 lists what was built.

**Verified without Ansys.** 147 tests (`audit_evidence/pytest_050_round4.log`), among them `tests/test_gui_feedback.py`
(tables, the help of every card against the items each card really shows, mesh quality and y+, face assignment on the
transom STEP, the sweep question, the lock, the wheel); the GUI driver, 110 checks (`audit_evidence/gui_driver_round4.log`); and
an offline pass of 46 checks on a 1536 x 780 window with the window active, which is where the wheel and the layout
were seen to work (`audit_evidence/smoke_070.log`). The Wigley demo's `hull_params.json` is unchanged: the medium
quality is the derived mesh, the demo keeps `boundaries.auto_groups: false`, and without a sweep the highest and the
lowest speed are the same.

**Not verified.** Nothing of 0.7.0 has run in Fluent: a mesh of the coarse or fine quality, a hull with the faces
grouped into `ship_transom` and `ship_deck` through meshing, solve and post (the code paths carry every `ship*` zone;
they were audited in 0.4.0 but never solved), a sweep on a mesh sized for the top speed, and the lock during a real
run (it is switched by the same calls that enable the Stop buttons).

## 12. Version 0.8.0 — continue, queue, quick start, mesh picture, report cover (10 November 2026)

Built on the user's request after 0.7.0: continue a solve, a review of the help texts, a run queue with an alert at
the end, a look at the mesh before solving, a Quick start page and report cover details. CHANGELOG 0.8.0 lists what
was built.

**Verified without Ansys.** 165 tests (`audit_evidence/pytest_080.log`), among them `tests/test_continue_run.py`
(what a solve can be continued from, the merged report file, the joined transcripts, and the continuation itself
against a mock Fluent session, including a discarded and a failed one) and `tests/test_quick_queue_mesh.py` (queue,
mesh reader on a file in Fluent's layout, report cover in both reports, the Quick start page, the Solve and Mesh
cards, the alert). The GUI driver, 126 checks (`audit_evidence/gui_driver_080.log`), opens the Quick start page,
draws a mesh, finds a saved solve to continue, and runs a queue of two entries as dry runs to its end. The mesh
reader was also run on the real mesh of the live transom run (1 522 161 cells): 14 face zones, hull surface 24 747
faces, centre plane 56 498, still-water plane 19 146, read in 1.1 s; the same folder is found as "the state the
last solve ended with, iteration 300".

**Help texts.** A separate pass checked all 454 card entries against the code, the glossary and the help strings of
the PyFluent 0.42 settings API (release 261) and corrected 56. For 17 items, mostly the advanced Fluent settings,
the meaning of the Fluent option could not be confirmed from code or help strings; their text now states only what
the program does with the setting.

**Found on the way, not changed.** The tick boxes 'curvature correction' and 'warped-face gradient correction' only
switch the option on, and 'production limiter' only switches it off (`hullres/solver_pyfluent.py`); the Boundaries
page offers velocity-inlet for the inflow, which the solver cannot set up and the checks fail; Export CSV on the Runs
page writes every run whatever the filter shows; INSTALL MISSING is enabled when nothing is missing. The help now
says what each of these does.

**An intermittent fault of the scripted GUI run, not reproduced.** Twice on 10 November (14:44 and 14:50) the
scripted GUI run ended with a Windows heap-corruption abort (0xC0000374), noticed in a VTK array allocation right
after the dry-run pipeline. Both fell in the ten minutes before the session that ran the tests failed itself and was
restarted. After the restart the run was repeated 32 times without a fault, 26 of them with the process heaps
validated at about 210 points per run, and scripts that repeat the page changes, the propeller zoom and the dry-run
pipeline ran clean in 11 processes. The cause is not known. The same abort was seen while 0.7.0 was written, with an
application-wide event filter, and went away when that filter was replaced. The GUI test now runs the driver with
Python's fault handler switched on and every check flushed, so a fault leaves its stack and the last check reached
(`tests/test_gui_headless.py`).

**Not verified.** No Fluent run of 0.8.0. The continuation's last step (Fluent reads case and data and iterates on)
is covered by a mock session only; the autosave file names, the continued iteration count and the report file of
the new session are handled for the variants that can occur but not seen live. The Windows notification was not
looked at. The 0.7.0 list of section 11 still stands.

## 13. Version 0.9.0 — the flow around the hull (11 November 2026)

Built on the user's choice "Post-processing first" from the plan in the gap analysis against NAPA and
STAR-CCM+: streamlines, vectors and contours in sections of the hull, not only along the flow. CHANGELOG 0.9.0
lists what was built.

**How the flow is obtained.** The plan assumed a Fluent session that reads the saved case and data and exports
surfaces. It is not needed: VTK's Fluent reader (`vtkFLUENTCFFReader`) reads `*_final.cas.h5` / `.dat.h5` as files,
without a licence. The reader was proved against the surfaces Fluent exported itself from the same state of the
transom run: v/V on the horizontal plane at half draught within 0.008 rms, the water fraction on Fluent's free
surface 0.50 (median), the nominal wake 0.0444 against 0.0442. The cell zones each carry the full node list and are
merged; the still-water head is taken off in every cell before the interpolation to points.

**Found on the way.** `vtkCellCenters` places about a third of the polyhedral cells' centres metres away (median
1.4 mm, 99.9th percentile 33 m, 335 735 of 1 158 692 cells off by more than 5 mm on the Wigley mesh); the pressure
of the flow drawn with it was speckled. The centre of a cell is now the mean of its nodes. `vtkGradientFilter` on the
polyhedral grid ran for more than ten minutes and was abandoned; the axial vorticity is differenced on the regular
section grids after a blank-aware Gaussian smoothing of about one cell.

**Verified without Ansys.** Of 181 tests, 179 pass, 1 is skipped and one fails: the GUI driver, on the
intermittent abort described below (`audit_evidence/pytest_090.log`). One test added after that run (the mouse wheel
on the flow card) passes with the other flow-field tests. New:
`tests/test_flowfield.py`, 17 tests (one reads a real case and is skipped without it). The extraction is checked on an analytic flow around a box hull: the axial
vorticity of a solid-body rotation (2Ω L/V), the pressure coefficient with the head taken off (both when the field
carries the head-free pressure and when it does not), the tangential velocity on the computed and on the mirrored
half of the propeller disk (equal and opposite), the radial velocity zero, the axial wake, δ99 of a 1/7-power
boundary layer from sampled points and from cell values, and streamlines that end where they leave the water. Also:
the saved state found from the pipeline state or the solver folder, a flow file from an earlier solve refused, the
inputs handed to the reading process, the GUI card on every plane and colour, the mouse wheel on the card (it
scrolls the page until the graph is clicked), and one test that reads the real Wigley case (run with
`HULLRES_FLOW_CASE` set; it passed). The post-stage path was run on a copy of the Wigley run as the post stage calls
it, with its results and parameters handed over, once with and once without a results file on disk: the disk and the
speed reached the reading process and all seven views were drawn both times.

**Looked at.** All seven views drawn for the Wigley (3000 iterations, converged) and the transom hull (300 iterations,
not converged), from the case and data on disk, with the 0.9.0 code (`audit_evidence/flow_090/`). Read and extraction
take 8 + 7 s (Wigley, 1.16 million cells) and 10 + 7 s (transom, 1.52 million cells). The pictures show what the
physics leads one to expect: the flow pushed out and down at the bow and drawn in and up at the stern; a
counter-rotating vortex pair behind the transom; the stagnation pressure at the stem and the low pressure under the
mid-body; δ99 growing from 17 to 70 mm along the Wigley against a flat plate.

**The intermittent abort of the scripted GUI run, again, and more often.** The Windows heap-corruption abort
(0xC0000374) of section 12 came back with 0.9.0: in 5 of 24 runs of the GUI driver with the new flow card, always at
the same place, a VTK array allocation (`wake.disk_polydata`) about twenty driver lines after the dry-run pipeline,
where both faults of 10 November were. An A/B on two copies of the code, alternating, gave 1 abort in 10 runs with the
card and 0 in 10 with the card left out. With the process heaps validated at every check, the heaps were sound at the
check right after the pipeline and damaged within the next twenty lines (a PyVista copy of the hull, a VTK file
written, the wake figure drawn), none of which 0.9.0 changed; the card's own steps (built, shown, every plane and
colour drawn, cleared, closed) ran 20 rounds under heap validation without damage. The cause is not found. What is
known: it predates 0.9.0, it lies in the main window with the 3-D view, and the card makes it more likely
(5 in 24 against 0 in 10 today, 2 in 34 for 0.8.0). The search was stopped at the user's request. Until it is found,
a real session may end the same way; nothing written to the run folder is lost when it does.

**Not verified.** No Fluent run of 0.9.0: the post-stage hook reads the flow while the Fluent session of the post
stage is still open, which was not tried (on a machine short of memory the 1-2 GB of the reading may fail; the views
are then skipped with the reason). The transom run had not converged. A full-form hull with strong bilge vortices
(the KCS of Phase 0) has not been looked at. Vortex iso-surfaces, streamline and vector toggles in the 3-D view and
the CSV of the flow charts are not built.

## 14. Version 0.9.1 — live runs of three new hulls (11 November 2026)

The user asked for live 100-iteration runs of three new trial hulls and for every stage to be looked at, then for
the divergence check, sanity limits and a y+ recommendation, valid for any hull. CHANGELOG 0.9.1 lists the changes.

**What the live runs showed.** The geometry stage labelled the domain faces from loose bounding boxes and failed on
two of three hulls; its whole-hull split failed on the third; every run left a geometry service process behind. The
cruiser-stern solve diverged late and the tool wrote a report with a negative resistance and a sinkage of 3.8 m.

**How the fixes were checked.** The geometry fixes on the Geometry service: the two failed whole hulls and the failed
half hull now get every label; the Wigley and transom demo domains get exactly the labels their earlier live runs
recorded; no service process is left; on the fast transom and full-form whole hulls every planar domain face (32 and
31) was labelled from its plane, none from its box; a whole hull in two halves with a thin centreline fin gets every
label, with the port half left out and the fin kept as `ship` (the first form of the port-side rule, a fixed 1 % of L,
would have dropped such a fin; the rule now uses each body's own width). The divergence rules on the recorded
histories of five live runs: on the cruiser run the rule fires from iteration 92 on, not yet at the block check of
iteration 80, so the block check at 100 stops the solve; the other four are never flagged. The sanity limits on the
results of five live runs (the diverged one not valid, the unsettled full-form one 'check', the fast transom, transom
demo and Wigley runs plausible) and on rebuilt reports of the diverged run (a red NOT VALID box opens the summary) and
of the full-form run (a CHECK box with both reasons). The y+ recommendation on
eight hull and speed cases from a 1 m model to a 320 m ship; the exact target kept with the fine mesh quality and
given enough layers to reach the face size (y+ 1: 34 layers), and reached live (51 for 50). Full-form cargo hull (whole hull, with the geometry fixes): every stage, 2.87 M cells (the estimate said 5.2 M), 35 min; after 100 iterations C_T 0.038 is still falling from the start-up (8.5 x the Holtrop-Mennen estimate, 12 x the friction line), which the new 'check' limits mark; wall y+ 68 for a target of 50, because this unsettled flow has 1.9 x the friction of the ITTC line the first cell is sized from.

**Not verified.** No live run after the divergence, sanity and y+ changes (they act after the solve or before the mesh
and were checked on recorded runs). No exact y+ target or wall-resolved y+ 1 prism stack has been meshed live. The
divergence stop has not yet happened in a live or a continued solve (the `continue` stage). The rule for a whole hull
in several bodies has not met a client's hull (it was checked on two files made for the purpose). The cruiser-stern
divergence was not rerun with a smaller time-scale factor. The intermittent abort of the scripted GUI run (section 13)
is unchanged.

**Tests.** 209 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included
(`audit_evidence/pytest_091.log`).

## 15. Version 0.9.2 — retry after a blow-up; unsettled drag on the summary (11 November 2026)

The user asked for a live rerun of the cruiser-stern trial hull with half the time-scale factor, then for an automatic
retry after a blow-up and for the summary to say when the drag has not settled. CHANGELOG 0.9.2 lists the changes.

**What the live rerun showed.** At time-scale factor 0.05 the hull ran 200 iterations (the pseudo-time of the first
run's 100) on the same mesh without blowing up; the drag was still falling at the end and the summary said nothing of
it. The machine blue-screened once during the run (stop code 0x3B at the start of meshing; ten blue screens with seven
different stop codes are in its log since 17 October 2026), and the run was resumed from the mesh stage.

**How the changes were checked.** A fake Fluent session with an iteration counter, data files and read-back drives the
solve loop through a recovered blow-up and through every way the retry can fail; replay of the six recorded live
histories (the cruiser-stern blow-up rolls back to iteration 60; no false retry elsewhere); the verdicts of the eight
stored live results; the rerun's rebuilt report.

**Not verified.** The retry live (data written every healthy block end, read back in the same session, Fluent's
iteration numbering and residual scaling after the read); not-a-number lines in a real transcript; the cost of the
saves on a large mesh.

**Tests.** 218 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included; new tests/test_divergence_retry.py (7 tests) and two new tests in tests/test_live_findings.py.

## 16. Version 0.10.0 — the Tow tank page (11 November 2026)

The user asked for the workflow of a commercial virtual-tow-tank template (its e-book, figure by figure, and a webinar
transcript), built in this program's own design. The approved plan has six versions; this is the first:
the page, the inputs (water, scale, draughts at the perpendiculars, automatic domain, Froude limit), the hull check and
templates. CHANGELOG 0.10.0 lists the changes.

**Sources.** The water tables were taken from the ITTC procedure itself (7.5-02-01-03, rev. 02, 2011, Appendices A
and B), read from the PDF; the tests compare the program with its printed values, also between whole degrees.

**How it was checked.** Unit tests for every input rule and for templates; the page driven in a test (values, the
guide's links, a template limiting the inputs); the hull check on the example and trial hulls; pictures of the window;
the scripted GUI run. Two native crashes found on the way were reproduced in a script that runs the scripted steps
inside the event loop, and avoided (CHANGELOG).

**Not verified.** No Fluent run of 0.10.0. Face self-intersections are not checked. The heap abort is avoided, not
explained.

**Tests.** 247 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included; new tests/test_tow_tank_inputs.py (23), tests/test_templates.py (5), and the Tow tank page tests in tests/test_quick_queue_mesh.py.

## 17. Version 0.10.1 — tow-tank results and the PowerPoint deck (11 November 2026)

The second step of the approved tow-tank plan: the results a towing-tank report puts in front of people (a deck at
the end of every run, the fastest flow as a robustness check, the sinkage and trim per iteration, the hydrostatics
picture, the free surface over the wave profile, y+ with its mean). python-pptx was added with the user's approval.
CHANGELOG 0.10.1 lists the changes.

**How it was checked.** Closed-form tests of the sinkage/trim history on a box hull; the stored Wigley and
fast-transom runs re-drawn offline (copies, the originals untouched); the PDF and HTML text searched for the new
captions; the deck rendered by PowerPoint slide by slide; the GUI cards photographed at the user's screen size; the
blow-up check read to make sure the fastest flow is not one of the quantities it judges (it reads the residuals and the
one monitored quantity only). A review found the deck carried the blank template's author and date (now the report
cover's), the fastest flow would have shared the coefficient chart of the HTML report (now its own), and the y+ scene
was missing from the PDF and HTML (added).

**Found on the way.** The Tow tank results card of 0.10.0 failed on a stored run (it read the project's name as a
dictionary); fixed and tested.

**Not verified.** No Fluent run: the fastest-flow report definition is unverified live. A deck of a scaled sea-water
run is tested on synthetic results only.

**Delivery note.** The delivery script searches the text of PDFs for the program's forbidden word; a `.pptx` is a zip
of XML, so the search must be extended to decks before the next delivery that includes run outputs.

**Tests.** 260 pass, 1 skipped (the flow-field test that needs a real case), the scripted GUI run included; new tests/test_tow_tank_reports.py (12) and a results-card test in tests/test_quick_queue_mesh.py; one older test now switches the deck off (it expected the HTML report's message to be the last one).

## 18. Version 0.11.0 — the mesh sequence with free sinkage and trim (11 November 2026)

The third step of the approved tow-tank plan: a run solved on meshes from coarse to fine, each started from the one
before, with the hull moved to its sinkage and trim between them (the user chose quasi-static between the meshes over
a six-degree-of-freedom transient solve, and on 12 November dropped the transient solve altogether: it is not planned).
CHANGELOG 0.11.0 lists the changes.

**The physics of a step.** The step is taken against the weight of the hull at rest, not against the buoyancy of the
pose solved at.
- **The imbalance.** Vertical force R_z = F_h,z + ρ g (V_pose − V_rest), up positive. Pitch moment about G
  R_M = M_h,y − (x_B − x_G) ρ g V_pose + M_tow.
  - The hydrodynamic parts are relative to the pose's own still-water load of the CFD faces, so the faces'
    discretisation cancels.
  - The hydrostatic imbalance comes from the hydrostatics of the pose and of the rest.
- **The response.** The linear response with the pose's water-plane area and GM_L gives the rest of the sinkage and
  trim.
- **What the next mesh uses.** It is solved at the window mean of that estimate, with each step limited to a quarter
  of the draught.

**How it was checked.**
- **Design review.** A review of the design before the code changed six points:
  - the free attitude reported against the rest;
  - reference values pinned to the rest;
  - a ship-fixed G everywhere;
  - window-mean loads;
  - no residual blow-up rule after an interpolated start;
  - the sequence made resumable.
- **Hydrostatics.** The pose was tested through the hydro stage on the Wigley, and the Newton step to a closed-form
  equilibrium.
- **The sequence.** It ran on stand-ins for the licensed stages, including a crash and a resume.

**Not verified.** No Fluent run; the interpolation commands, the residuals after an interpolated start and the time
saved are to be seen live (plan check L1/L2, on the user's request). The scripted GUI run's known native heap abort came back on a test folder holding older runs' files and did not on a
fresh one (CHANGELOG).

**Tests.** 272 pass and 1 is skipped (the flow-field test that needs a real case). The full suite did not pass in one go: it ran once with 267 passed and 3 failed. Two failures were tests to bring up to date (the help of the new switches; a fourth kind of queue run), fixed and run again. The third was the scripted GUI run's native abort; it passed three times on a fresh test folder. After a review, the files touched since were run again (95 passed). New: tests/test_mesh_sequence.py (11 tests, two of them the real post stage on a mock Fluent session for a posed hull), and the Tow tank sequence switches in tests/test_quick_queue_mesh.py.

## 19. Version 0.12.0 — studies (11 November 2026)

The fourth step of the approved tow-tank plan: several designs of a project (speeds, conditions, hull files) run one
after the other on the run queue and compared in one table. CHANGELOG 0.12.0 lists the changes.

**Design decisions from a review before the code.**
- **Matching designs to jobs.** Designs are matched to queue entries by their fixed folders, not by the entry numbers,
  which the queue reuses after its list is cleared.
- **States.** A design's state is read from its folder first, with a fingerprint of its configuration, so a changed
  row does not show an old result.
- **Overrides.** An input clears every key it replaces: the draughts at the perpendiculars, a speed in another unit,
  and the base hull's own boxes and centre of gravity.
- **Viewing a design.** A design is viewed by loading it into the pages, not by pointing the Results page at its
  folder (the other pages would still describe the project).
- **Compare view.** It says that each picture keeps its own colour scale.

**A second review** found four faults:
- a failed re-run showed an old result as done;
- the page lost its study after a design was loaded;
- the base's sweep leaked into the designs;
- a ship-speed study at a scale missed its points.

All four were fixed and tested (CHANGELOG).

**Not verified.** No Fluent run. The compare view is 2-D pictures, not the linked 3-D cameras of the plan, and designs
do not run in parallel (CHANGELOG, "Not in this version").

**Tests.** 280 pass and 1 is skipped (the flow-field test that needs a real case), the scripted GUI run included. The full suite ran once with 279 passed and 1 failed: an older test's stand-in for the speed retargeting did not take the new warm-start argument. It was updated and its file run again, so the real solve loop now also runs a warm-started sweep there. New: tests/test_studies.py (8 tests); the Studies page in the help test.

## 26. Version 0.19.0 — the pending items (14 November 2026)

**What changed (offline).** The open items after 0.18.0, in order: the flow in the 3-D view; the girth C_p, a separation
map and a bottom view; five scenes rendered by Fluent in the post stage; the wave profile of each side; the "hull as
understood" figure; healing of hull files; a numerical beach; iteration budgets counted in passes of the water; twin
skegs; and five defects (the scripted GUI run's native abort, the cruiser's divergence at time-scale factor 0.1, the
whole cruiser STEP, three GUI items, a deprecated setting path). The KCS case is not done (its source site would not
serve its files securely). What the live runs found is added below as they finish.

**The native abort of the scripted GUI run, found.** Open since 0.7.0 (sections 12, 15, 18). It now came in most runs.
Heap validation after every driver line passed up to the abort, so the damage was in a freed block that is checked
only when it is handed out again. Sweeping the heap with many small allocations after each line put it in
`post_pyfluent._write_vtp` in 4 runs of 4; a short script then reproduced it without the GUI: with PyVista 0.49 and
VTK 9.6, `pv.PolyData(np.asarray(other.points))`, when `other`'s points wrap a NumPy array, damages the heap (4 aborts
in 4), while holding the view in a variable, copying it or `deep=True` never does (0 in 4 to 0 in 6). Every surface the
program builds now takes its own copy (18 places). The scripted GUI run then passed 6 times in 6 with all 132 checks;
a regression test runs the pattern in a child process and fails without the fix.

**The cruiser's divergence at time-scale factor 0.1.** The live rerun of 11 November had shown it is the pseudo time
step (no blow-up at 0.05). A rule that would predict it for any hull was looked for in the evidence: the Courant number
at the free surface, from Fluent's automatic pseudo time step, for eight past runs. It does not separate the run that
diverged (8.8 on the hull's cells) from those that did not (8.5 for the Wigley, 22 for the fast transom). No automatic
choice of the factor is made; the defence stays the halve-and-retry of 0.9.2, which a live run checks (item 7).

**Healing.** A symmetric whole hull whose sides touch is rebuilt from its starboard half, the path a half file takes;
symmetry is measured first (the mirror image within 5e-4 of the length), so an asymmetric hull is never rebuilt. The
whole cruiser STEP now comes out closed and manifold with twice its half file's volume (to 0.1 %). A STEP of unsewn
faces with a 0.02 mm gap is sewn and closed.

**The numerical beach and the budgets: sources.** The beach's setting names and allowed values are those of PyFluent's
own 2026 R1 settings schema, read from the installed package; it has not yet run in Fluent. The pseudo time step is
Fluent's documented automatic rule, estimated (the length scale from the domain, the smaller of the convective and the
gravitational time); it is used to scale a sweep's budgets and in a check's words, never as a measured value.

**Twin skegs.** Recognised from the sections' bottom (a low point off the centre plane, a tunnel between, at three
stations or more); not found on the five hulls without skegs; found on the twin-skeg trial hull at y = 0.180 m (built
at 0.182 m). The pair goes on the skeg lines behind the skeg ends; in the design matrix (now six hulls, twelve cells) ten
cells pass and the two fine sterns (Wigley, cruiser) give the expected "no room under the hull", as in 0.18.0. The twin-skeg hull's STEP is a
valid solid, but OpenCascade did not mesh it as one shape within ten minutes (each face alone in under a second), so
the trial hull is given as an STL made from the same sections (0.03 % from the STEP's volume).

**The propeller the disk carries (asked for on 14 November).** Until 0.18.0 the disk's open-water curve was an input
and nothing in the pipeline designed it; the twin runs of 13 November had theirs designed by a set-up script from
Holtrop's estimate, which the explanation given to the user first described as the program's own step (corrected, and
the explainer page with it). Now the user chooses: the propeller as given, designed before the run (Holtrop), redesigned
after the bare hull (its CFD resistance; the default), or a second pass (the CFD resistance and the CFD's own w and t).
The mesh is built around the largest disk that fits, and the diameter is chosen up to it by the shaft speed given or,
without one, by the smallest within 1 % of the best eta_D, with the recommended shaft speed given as a note. Checked on
the first twin run's own data: Holtrop's estimate gives B3-45, P/D 0.863 at 3.11 m; the CFD resistance with Holtrop's
w and t gives P/D 0.860; the CFD resistance with the CFD's w and t gives P/D 0.929 at 3.05 m (0.98 of the largest,
within 1 % of the best), at 198 rpm.

**The design matrix found an inconsistency in the new code.** The mesh's disk and the design's "largest that fits" were
two searches started from different diameters (the midship draught against the design draught), and differed by up to
4 % (the fast transom); both now start from the same diameter. With the larger start the fast transom's twin placement
also moved with the search settings: a lateral position 7 mm further inboard than the 13-point grid's let the disk sit
1.5 D further aft. The lateral search is now refined around its candidates (quarter steps either side), and four search
settings give one answer.

**Every hull, every size.** The design matrix (six hulls, one and two propellers) passes in every cell at model scale
(the design at lambda 25) and with every hull enlarged 25 times and designed at its own scale; the Wigley and the
cruiser stern with twin screws give the expected "no room under the hull". The two sizes give the same propeller within
0 to 2.2 % in diameter, 0 to 1.1 % in pitch ratio and 0.4 to 3.5 % in rate of revolutions. The fast transom has no
B-series propeller that passes the cavitation check at either size (Keller asks for more blade area than the series
has), as before; the program says so, and its automatic options then keep the configured propeller with that reason.

**Not verified.** In Fluent: the beach, the five Fluent scenes, the new iteration path, the healed whole cruiser hull
and the twin-skeg placement in a run; the resized disk, the second pass and the new mesh of the propeller choice. Those
come with the live items, the last three only when asked for.

**Tests.** The full suite once, on the staged code: 405 passed and 1 skipped (the flow-field test that needs a real
case), in one go, the scripted GUI run included; with the propeller choice, 413 passed and 1 skipped (four existing tests
brought up to date: the automatic options hide the typed curve and start the placement from the largest disk that fits;
tests/test_propeller_choice.py, 8 tests, new). New: tests/test_hull_figure.py (2), test_heal.py (5),
test_numerical_beach.py (2), test_budget.py (2), test_twin_skeg.py (2), test_vtk_views.py (1), test_fluent_scenes.py,
test_wave_sides.py, and the 3-D flow and hull-map tests in test_flowfield.py and test_stability_views.py.

**Theory and CFD side by side (14 November).** `hullres/theory.py` puts every theoretical result beside its CFD value
(post/theory.json, a report chapter in the three formats, a Results card). Checked on every post-processed run folder
under hullres_runs (11: resistance only, single- and twin-screw self-propelled, the Wigley with its validation case):
no group failed, no NaN. Findings while building it:
- Holtrop's curves outside the set-up (the sweep's per-speed values, the sweep figure, the HTML sweep chart, the GUI's
  Holtrop range) were made without the immersed transom and the bulb: one input now (`naval_arch.holtrop_input`), and
  the sweep reproduces the set-up's R_T at the design speed exactly.
- The residuary comparison uses the 1 + k the run used on both sides. The transom thresholds and the first-cell formula
  are quoted from the code (hullres.features, hullres.yplus), not retyped.
- The wavelength is the best-fitting sine of the centre-line cut, from 0.25 L behind the stern to the numerical beach's
  start. With the beach on, a domain 1 L long behind the stern leaves less than one wavelength of free water, and the
  table says "not measured" with that reason rather than fit the damped water.
- The theory chapter's PDF pages were not viewed (no rasteriser here); the glyphs of all four report fonts were checked
  against every run's tables.

Every hull and size: the design matrix now checks the tables in each of its cells (6 hulls x single/twin x model at
λ 25 and full scale, 24 cells) on a CFD result made equal to the theory; every like-with-like row reads "the same" in
all 24, and the ITTC-78 group appears in the 12 model cells only. The same runs showed that with the beach on, 1.5
wavelengths of free water behind the stern exist only for the full cargo hull (1.7 λ); the others have 0.5 to 1.0 λ,
so their wavelength row says "not measured" and why. A bulb and a ship's correlation allowance, which no matrix cell
has, are tested on their own.

The user then chose to lengthen the domain rather than leave the wavelength unmeasured: with the beach on, the water
behind the stern holds 1.6 wavelengths of undamped waves from 0.25 L behind the stern, then the beach
(`autosize.behind_for_wave_window`, `domain.wave_window_wavelengths`). The set-up's cell estimate on the hull matrix:
+0 % (full cargo, Fn 0.18), +5 % (twin skeg, 0.20), +24 to +30 % (Wigley, transom, cruiser stern, 0.26-0.27), +54 to
+64 % (fast transom, 0.40, 1.5 L -> 3.7 L behind the stern). The matrix's theory check, with each cell's own domain and
beach, then expects the wavelength measured in every cell.

**Live runs of 14-15 November.** Twin propellers in a full domain: settled, 1016 rpm, t -0.004, w_T 0.060, ship
2699 kW against 2780 kW from the half domain (3 %). The mesh sequence: every step works; the attitude did not settle in
1000 iterations per level. Continuing a solve: works. Found and fixed: the beach on the mixture phase; the pathline step
name (`option.step`). Found and not fixable through the settings interface: Fluent 2026 R1 sets the beach length
itself (two of its own wavelengths, 1.19 m on the transom model, from the inflow); the tool now reads the applied
beach from the setup case file (`beach_from_case`) and the theory's wave window uses it. The remaining live checks
(items 4-8) were stopped at the user's request on 15 November.

**Validation removed (14 November, the user's decision).** The validation cases (Wigley cooperative experiment, KCS,
DTMB 5415), their page, card, post-stage comparison, checks, sweep and wave-profile overlays, report sections, run
database columns and configuration block are gone; `hullres/validation.py` is deleted, and the KCS item is dropped.
The tests that exercised them are removed or reduced to what remains (the GUI driver no longer visits the page).

Tests: tests/test_theory.py (12, new). After the validation removal and the longer domain, the full suite: 401 passed, 1 skipped, 23 failed (the theory chapter's introduction lost in the removal, three domain tests that expected 1 L behind the stern, one call with the removed argument); fixed, and those files again: 148 passed. Before them: the full suite 421 passed and 1 skipped. After the
review fixes, the touched suites again: 51 passed.

## 25. Version 0.18.0 — one or two propellers, for any design (13 November 2026)

**What changed.** One module (`hullres/arrangement.py`) holds the propellers: one on the centre line or a mirrored
twin pair. The placement, the checks, the boxes, the domain rule, the self-propelled run, the ship's powering, the
wake, the views, the design data, the words and the GUI ask it for the disks and the number of propellers.

**How it was validated: a design matrix, not one hull.** `tools/validate_designs.py` runs five hulls (the Wigley and
transom examples, the cruiser-stern, full-cargo and fast-transom trial hulls) with one and two propellers through the
set-up as the pipeline runs it, then asserts each cell: the clearances, the pair mirrored and spaced, under the hull
(rays straight up from the disk, independent of the placement code), not decided by a search bound, unmoved by a longer
window and a finer lateral grid, one box per modelled disk with unique names, the domain rule, no failing set-up check,
the design data with the right number of screws. Result: 8 pass, and the 2 fine sterns (Wigley, cruiser) give the
expected *no room under the hull* with the pair behind the stern and a warning.

**What the matrix found.** The first version of the twin placement passed every assertion the matrix then had, and was
wrong on three hulls: the most forward station across lateral positions drove the shafts to the beam limit, beside the
hull on the fine sterns and 18 D forward on the deadrise hull. The fix (the disk under the hull, the position nearest
the stern end, a second tier behind a fine stern, a quarter-diameter travel rule against slivers of room) was checked
against a per-position table before it was coded, and the matrix gained the independent cover test, the bound tests and
the sensitivity re-search. It also found a box-name prefix (`boi_propeller` / `boi_propeller_disk`) on transom sterns
with a working single screw; the disk box is renamed.

**The sources and how sure they are.** ITTC 7.5-02-03-01.4 Rev 05 and Holtrop and Mennen (1982) were read in the
primary text (the 1982 page image: C_B in w and t; the PDF's text layer misreads it as C_P). The ABS vibration guidance
was read; the DNV twin clearance is a reconstruction (its sign); Carlton's 0.97 is cited through a 2018 paper. No class
or industry rule was found for the spacing of the two propellers, a centre-skeg clearance or the beam: these, and the
lateral choice, are labelled project choices in the code and the outputs.

**Back-compatibility.** The single-screw cells of the matrix give the same numbers as before to the last digit. The
0.17.0 live cruiser run recomputes (`repoint`, on a copy) to the same point and the same design data.

**Live.** A twin-screw self-propelled run on the transom example (1:25, half domain, one modelled disk) ran to the end
(7 h 24 min): 2.14 M cells as estimated, all set-up checks ok, the disk resolved (load scale 1.0001), the rpm loop
settled; t 0.006 and w_T 0.064 at model scale, ship 202 rpm and 2821 kW (1410 kW per shaft), R_TS within 2 % of Holtrop.
t and w are below the typical twin-screw ranges: the run models the disks on a bare hull, without shafts, brackets or
rudders (CHANGELOG, "How far to trust t and w").

**After the live run.** Writing the reports' propulsion chapter (one module for the PDF, the HTML report and the deck:
the arrangement, the model, the procedure, the point, the ship, the factors, and the propeller recommendation with
its decision matrix and reasons) exposed two errors and one uncertainty in the live run's numbers. F_D mixed the last
iteration's C_T with a period-mean C_TS (2.59 N instead of 5.12 N; fixed, now from its ITTC-78 parts); the ship's
B-series cross-check was one shaft's power (fixed); and t depends on which whole period of the drifting bare-hull drag
is averaged (0.006 or 0.053), which the chapter now states. A rerun with the fix and a longer bare-hull phase would
settle t.

**Not verified.** The full-domain path with two disks (the summed per-disk sources on each zone, the per-disk reports)
has run in the mock session only. A twin skeg and an asymmetric hull with a twin pair are not covered.

**Tests.** The full suite once: 375 passed, 1 skipped, 4 failed. Two were this version's (a missing help entry, a GUI test
expecting the old pointed-stern placement); fixed, their files rerun, 14 passed. Two passed alone (the scripted GUI run's
known start-up crash in a combined run; a font-width test under Qt's offscreen platform). New: tests/test_design_matrix.py
(9 tests), tests/test_twin_powering.py (6 tests).

**After a second review.** The twin wording had never run: it was then driven through the words, a whole HTML report,
the Results card and the Tow tank row. The review also found the GUI losing the polar grid, a cache that missed inputs, a
typed shaft carried to a new hull, and placements on every edit (now only for a page that shows the disk); all fixed. The
matrix gained a resistance-only pass (the same verdicts) and a typed-position pass, which found that a typed y/B was
ignored whenever y was 0.0 (the default), now fixed.

## 24. Version 0.17.0 — the run choice, the propeller to the standards, the design data (12 November 2026)

**What changed.**
- The Tow tank page asks what the run computes: the resistance only, with the wake at the disk calculated, or with the
  self-propulsion point.
- The propeller's particulars are inputs as naval architecture states them, and the disk is placed by one rule for every
  stern: the largest that keeps the class clearances.
- Every run ends with recommended data for the design of the propeller.

**The sources and how sure they are.**
- **Holtrop 1984 (w, t, η_R).** From an OCR'd scan of the paper, cross-checked against two typeset reproductions.
  - The exponent 0.01762 in t is legible in one of them only.
  - A reference book's square in c₁₁ is wrong: the paper's cube makes c₁₁ continuous.
- **Keller.** Holtrop and Mennen 1982; the pressure is atmospheric plus the shaft's immersion less the vapour pressure,
  computed rather than the paper's OCR value.
- **Burrill.** Birk's 2019 fits of the chart lines. They reproduce the ABS worked example: σ 0.35, τ_c 0.16 at
  A_D/A_0 0.90.
- **The clearances.**
  - ABS 2023: 25 % D at the tip.
  - DNV as Schneekluth and Bertram reproduce it: the signs of the Z terms are reconstructed from the printed Z = 4
    values.
- **The margins.** MAN 2018.

**What the placement found on the four trial sterns.** The disk meets every clearance, its whole area in the water:
- **cruiser:** 0.25 D behind the stern;
- **full-form cargo:** under the run ahead of the transom at D/T 0.5;
- **fast transom:** behind the transom, since the run leaves no room at 0.25 D;
- **transom demo:** under the run.

**The recommendation is robust to noise.** Blade numbers whose η_D lies within 0.5 % of the best count as equal, and five
blades are then chosen (ABS for a conventional single-screw stern). On the cruiser's 100 m ship, Z = 5 and Z = 6
differed in the fourth decimal.

**Checked live (12 to 13 November 2026): the first iterating self-propelled runs.** The cruiser-stern hull at 1:25,
B5-60, a full domain. Four attempts:
1. Cells inside the hull: mirrored halves.
2. Stopped before iterating by the new check. Cause: the meshing description of a full domain.
3. Ran to the end with one cell across the disk.
4. Ran to the end with three cells.

Each defect was fixed offline and is general.

Over whole periods of the drag's swing, the two complete runs agree:
- **Bare-hull resistance:** 18.77 and 18.80 N, against Holtrop's 16.94 N.
- **Ship:** 149.5 and 149.4 rpm, and 2 618 kW both, against the prediction's 147.0 rpm and 2 498 kW.
- **Thrust deduction:** 0.06, against Holtrop's 0.18.
- **Wake:** 0.184 and 0.187, against Holtrop's 0.181.

CHANGELOG 0.17.0 has the table and what is still not seen live.

## 23. Version 0.16.0 — the propeller to the ship, and checked (12 November 2026)

The propeller items 0.13.0 left out, made as accurate as the method allows; CHANGELOG 0.16.0 lists them. You asked for
this version to be very accurate and tested. Every formula therefore has a test against an independent result, and an
independent review checked the physics against the ITTC procedure.

**What the review found.** No wrong formula. The chain reproduces the ITTC 2021 worked example within 0.05 rpm and
0.1 % of P_D. Each finding that cost accuracy was acted on:
- the ship's air resistance was missing from C_TS: 3.5 to 4.2 % of P_DS;
- the point was taken at the last update, not at the balance: about 1 % of P_DS per 1 % of imbalance;
- the inflow was read upstream of the disk, with no shift to the disk plane;
- the induction used the target thrust, not the measured one;
- the open-water check's walls were close enough to bias it by about 0.5 to 0.7 %;
- the labels claimed the 2021 roughness allowance where the 1978 one is used.

**Two levers stay with the user:**
- the form factor (Holtrop's regression unless given): ±0.05 is 3 to 4 % of P_DS;
- η_R, which a disk makes 1.

**The inflow correction.** Replacing the on-axis induction of a uniform disk with the annulus mean of the disk's own
loading moved V_A by 2 to 4 % on the test cases. Its exact limits are tested, and its discretisation has converged to
0.02 %.

**Checked live (L4, 12 November 2026).** The disk alone in uniform flow in Fluent 2026 R1, converged to residuals of
10⁻⁸:
- The new correction recovers the speed of advance within 0.2 to 0.6 % at self-propulsion loadings, and 1.7 % near the
  bollard condition. The old one was off by 1.8 to 11.7 %.
- The residual error has the sign and the size of the wake contraction the linear theory leaves out.
- The disk carries 99.5 % of its load on a resolved mesh.

The first probe found the mesh file's face order reversed against Fluent's actual convention. Every face is now
turned, and the mesh checks clean. CHANGELOG 0.16.0, "Checked live", has the table.

**Not verified.** An iterating self-propelled run, a continued, swept or sequenced one, and the ship's powering from
a live point (CHANGELOG).

**Tests.** The full suite: 342 passed, 1 skipped.

## 22. Version 0.15.0 — studies: report, 3-D comparison, designs at once (12 November 2026)

This version does the study manager's items 0.12.0 left out: a report of the whole study, the base and a design in 3-D
with one colour scale and linked cameras, and several designs at once. CHANGELOG 0.15.0 lists the changes.

**Design decisions.**
- **The 3-D comparison lives in the study's HTML report, not in a second VTK window of the GUI.** It is shareable, it
  needs no licence and no native widget, and it avoids the GUI's history of native crashes with VTK. Plotly's
  `plotly_relayout` events link the cameras.
- **Designs at once are processes of the command-line pipeline, not threads of the GUI.** The progress state and the
  stop handling of the pipeline are per process; a thread pool would have needed them per job. A stop reaches a
  process as a file in its folder, which the command line now polls between blocks.
- **The cores are shared out, not added up.** Each design gets the project's count divided by the number at once, so
  the machine is not overcommitted.
- **One colour scale for every design** is the largest of the designs' own percentiles, from the full data.
  - Pooling the points let one run's free surface on the hull side (up to the deck) set the scale for all.
  - A percentile of the decimated surface is biased towards the curved parts, which decimation keeps.

**Not verified.** No design has run in a separate process with Fluent (CHANGELOG).

**Tests.** The full suite: 316 passed, 1 skipped.

## 21. Version 0.14.0 — what the earlier versions left out (12 November 2026)

Hull optimisation was dropped by the user on 12 November. This version does the items earlier versions left out:
- **Results:** the moving mean in the interactive and live charts, the shear and pressure shares, the wall time, the
  CSV behind every picture, and the scene-and-chart layouts.
- **Mesh sequence:** a coarse mesh waits for its attitude, the last mesh is repeated when its attitude has not
  settled, a Results card, the set-up check, and the wall time per mesh.
- **Hull check:** crossing faces.
- **Fix:** the warm-speed progress bar.

CHANGELOG 0.14.0 lists the changes.

**Design decisions.**
- **The shares need no new Fluent report.** `cf_friction` and `cd_drag` already share the density, speed and
  reference area.
- **The wall time is written by the solve loop**, which sees every printed iteration. It is rolled back with a retry,
  as every other history is.
- **A coarse mesh's attitude stop** uses the same linear response as the post stage. The band test needs only the
  changes of the loads, not the anchor. Its tolerance is the one between meshes, loosened like the drag tolerance.
- **The repeated last mesh** keeps the first solve's report file in `sequence/`, so the sequence history stays whole.
  The last mesh's interpolation file is written only when a repeat is possible, and removed when the sequence ends.
- **The crossing test** has a depth tolerance relative to the hull. The first version found the cruiser-stern
  hull's micrometre overlap at the stem, a touch rather than a fold. It also has limits on faces and pairs, because
  the first version took 40 s on a dense CAD tessellation.

**Not verified.** No Fluent run (CHANGELOG).

**Tests.** The full suite: 312 passed, 1 skipped.

## 20. Version 0.13.0 — the self-propelled run (11 November 2026)

The fifth step of the approved tow-tank plan: a body-force propeller disk loaded from open-water curves and the
self-propulsion point found by an rpm loop between the solver's blocks (the user's choice of the disk over Fluent's
virtual blade model). CHANGELOG 0.13.0 lists the changes.

**Design decisions from a review before the code.**
- **The speed of advance** subtracts the disk's own induction, so a disk in uniform flow can reproduce its curve.
- **The resistance stays the bare hull's** (phase 1 and its post-processing); the self-propelled state has its own
  block and case.
- **F_D** takes the form factor (ITTC-78's C_TM − C_TS).
- **The loop** ends on the thrust balance and the steady drag together, without rollbacks, and its state is saved.
- **The load** is scaled to what the discrete disk carries.
- **Runs that cannot carry a disk refuse it** instead of solving a bare hull.

**The Fluent syntax** came from local sources: `Position.x/y/z` from PyFluent's expression naming, `VolumeInt(expr,
[zones])` from the installed Fluent's reduction service, and the source-term objects from the generated 2026 R1
settings classes. The probe script asks a live session the rest.

**B-series coefficients.** Collected by a separate search from three transcriptions (the 1975 original was not seen);
checked here against the published values (Helma 2020, every printed digit; Ekinci 2011 to three figures) and against physics over the series
range (K_T falling with J, η_0 between 0 and 1). The one exception is the corner of 6–7 blades, area ratio 0.30 and
pitch ratio 1.4, which lies outside the models tested and is noted.

**A review after the code** found that:
- a disk whose sources did not act would have run on its first load;
- phase 2's case became the run's, so a later post-processing would have taken a self-propelled flow for the towed
  hull;
- the disk's refinement cylinder was scaled with the mesh quality;
- the open-water file had no field on the page and no path resolution;
- a stop pressed in phase 2 went unrecorded, and phase 2's autosaves went to `solver/`.

All of these are fixed (CHANGELOG, "Fixed after a review"). The inflow correction's test is a round trip of the same
formula, so it is listed as not verified.

**The live probe** (one Fluent session, no iterations, on the cruiser-stern trial run) confirmed the set-up calls:
the mixture-phase momentum sources with expression values, the kept expressions, and a `VolumeInt` report that
follows the load. It also found two faults, fixed offline:
- the disk was set on one of the case's two fluid zones only;
- the inflow was a plain mean over mesh points, which over-weights the hull's boundary layer; it is now the nominal
  wake's area mean, on a plane placed clear of the hull. The probe read 0.69 V, against the nominal wake's 0.84 V at
  the disk plane. That is a different plane, so how much of the gap the averaging caused is open.

The disk carried 33 % of its share on the probe's mesh. That is not explained: the mesh spacing there was 1.8 times
the disk thickness, which should give about the full share on average.

CHANGELOG 0.13.0, "Checked live with the probe", has the numbers.

**Not verified.** No iterating Fluent run (CHANGELOG).

**Tests.** The full suite (294 passed, 1 skipped) ran before the review fixes. After them, 12 test files ran and 129 tests passed: propeller, powering, page and help, reports, templates, studies, sequence, the fingerprint and stop tests, and the mock Fluent session. After the fixes from the live probe, the powering and propeller tests ran again: 22 passed (tests/test_powering.py now has 14 tests).
