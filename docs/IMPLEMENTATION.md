# 0.45.1 · Project-only workspace

The Windows build exposes Design, Solve, Review and Explorer. During this release, the application omits the reference workspace, its endpoints and the benchmark chapter in generated reports. Project checks, uncertainty warnings, solver recovery and five demos remain active. Newly generated integrated reports and the new project_reports folder coexist with the previous exports.

For a future internal build, change `validationWorkspace` in `hullres_desktop/src/features.json` and rebuild the web bundle, Rust executable and both packages together. The server, help catalog, report generator and packager read the same flag. The current archives omit benchmark data, report attachments and dedicated internal scripts. Editing the setting in a distributed folder cannot restore the workspace.

Use [internal qualification](QUALIFICATION.md) for the numerical changes and [comparisons](INTERNAL_CHECKS_0.45.1.md) measured against the previous baseline.

# 0.45 · Windows qualification, recovery and design exploration

The new [release checklist](QUALIFICATION.md) recomputes pointwise errors, monitors and supporting evidence. The Windows desktop includes an exportable qualification table, checkpoint controls and a global resistance refinement planner. The planner can reserve one conditional additional solve subject to cell and convergence checks.

[Solver recovery](RECOVERY.md) covers verified steady towed-hull checkpoints. [Design exploration](OPTIMISATION.md) documents the six screening studies, secondary limits, Gaussian process, model intervals, and paired BEM and CFD search. Live jobs require an explicit launch. The current release decision is **HOLD**.

# 0.44 structured blade and stationary duct verification

**Engineering preview. Production qualification is on hold.** See the [new grid studies, full error tables and field checks](STRUCTURED_VALIDATION.md). All 15 Ka 4-70 static metric comparisons on the 1,920-iteration grids were inside 5%. DTMB P4119 passed the 5% load and efficiency checks at J = 0.500 and 0.833. Fine-grid light-load thrust at J = 1.100 remained 15.25% low at 1,800 iterations. Apparent order and changes within load variation prevent a reliable uncertainty estimate. The reports separate individual metric results, numerical screens and release status.

The mesh generators produce related levels for the blade and stationary nozzle and retain common model dimensions. The audit checks sector scaling, pressure, shear, quadrilateral moment arms, mass flow, blade radial and nozzle axial loads, and angular momentum transport. Checkpoint hashes and counter continuity are required for comparisons across restarts. A system crash interrupted one heavy-load solve. The fresh replacement and its two associated source histories are verified separately. The crash cause remains unknown.

The Windows Fluent 2026 R1 GPU runs completed. All solver sessions closed. The final Studio selection passed 240 tests with two skips and one warning. The separate broader offline selection passed 516 tests with two skips and six warnings earlier in this revision, before the final restart and evidence changes. The selections overlap. TypeScript, Vite and the release-mode Tauri build completed. The frontend bundle generated a chunk-size warning and the linker reported missing optional runtime debug symbols.

The native executable opened the Wigley project without downloads using an existing offline environment. The local API returned 12 comparisons for P4119 and 16 for Ka, in addition to the originals. The desktop workflow used a simulated file picker with a real STEP model, exercised draft changes, resistance comparison, CSV, DOE, all six stage views and validation history including five grid tables. The [37-page report](../benchmarks/validation_report.pdf) and [HTML version](../benchmarks/validation_report.html) retain 31 datasets. The first extracted offline installation created its standalone environment but did not reach the health endpoint within the original 120-second limit. A subsequent start reached it in 5.9 seconds. The launcher now provides progress every 15 seconds and a bounded six-minute startup period after provisioning. Ordinary startup retains the earlier two-minute limit. The updated release executable ran against the extracted offline tree with a second empty cache and environment, downloads disabled and the bundled Python 3.12.13. The API was ready after 77 seconds and served the Wigley model and both propeller histories. This machine had already loaded the same libraries. The longer timeout path has not been forced. No clean-machine certification, code signature or live 2027 R1 validation is claimed.

# 0.43 engineering verification

See the [three-grid study and bollard investigation](GRID_STUDY.md), [P4119 dimensions](P4119_PHYSICS.md) and [19A nozzle evidence](NOZZLE_19A.md). The desktop and both printable reports now show mesh changes alongside measured error and the load stability screen. A single grid, failed experiment or provisional fit cannot establish production qualification.

The 0.43 Studio suite passed 190 tests, with two skips. The broad offline selection passed 516 tests with two skips before the final transition option and towing-continuation report changes. The final Studio run includes checks of the new histories, field integrals, continuation provenance and invalid comparisons.

The rebuilt native Windows desktop started with uv offline, an existing local environment and downloads disabled. It served the Wigley project and both updated comparison histories. The headless desktop workflow imported a real STEP file through a simulated picker, changed draft, compared two resistance results, exported CSV and exercised DOE, the validation grid table and all six stage views. The solver runs used the licensed 2026 R1 native GPU solver. Live 2027 R1 compatibility and a signed installer remain unverified.

# 0.42 engineering verification history

See [Propeller verification](PROPELLER_VALIDATION.md) and the [two-grid panel calculations](P4119_BEM.md) for the current findings. The notes below document the preceding baseline.

The final broad regression selection passed 516 tests, with two unavailable fixtures skipped. An earlier run during source edits failed an inspection test which read the wrong function from the updated file. The isolated test and the complete rerun passed. The Studio selection, including reference, grid and solver integrity tests, passed 161 tests with two optional fixtures skipped. Both counts apply to the stage tested.

The live 2026 R1 verification covered the three P4119 conditions on two grids and the two Ka conditions with a separate bollard starting-field check. The detailed report lists all measured errors. The screens apply to those results only. Refer to the [PDF overview](../benchmarks/validation_report.pdf) for the worst metric on each run. Neither a check in a table nor an updated reference confers production qualification.

The rebuilt Windows program served API health at 6.54 s and completed a project-state read at 8.42 s on one warm start. The desktop smoke test passed with a real STEP import, two resistance calculations, CSV, DOE, prediction, both audited propeller comparisons, preserved failures, two themes and six stages. The native picker was simulated. A separate native offline launch used an empty Python environment and package cache with downloads disabled. The new environment reached a project-state read in 139.75 s with Fluent running concurrently. The existing WebView2 and Visual C++ installations were used. The executable and ZIPs are unsigned. Startup time and deployment on customer hardware remain unqualified.

The 0.42 session restores the saved Wigley demo draft of 0.16511507 m directly. An earlier duplicate load could retain a default draft and select a different resistance source. Existing evidence without a matching fingerprint remains unverified. Solver reports marked ineligible or unconverged cannot qualify a new calibrated prediction.

---

# Maritime Studio 0.41 · Implementation record

This is an unsigned Windows engineering preview. The original 0.40 client pack is unchanged. The development tree contains tests and build scripts. The two local ZIPs contain the runtime, Python application code, compiled frontend and demonstration assets for their deployment profile.

## What changed

| Area | Implemented | Remaining work before production qualification |
| --- | --- | --- |
| Engineering evidence | Pointwise archive checks, signed error and worst absolute discrepancy. Missing measurements and model limits are explicit. | Independent test data, grid and time refinement studies and uncertainty budgets for every claimed use case. |
| Desktop engine | Loopback and origin restrictions, restricted document opening, archive checks, content-based provenance, active-job ownership, terminal status and restart handling. | Qt-backed project state remains. Jobs do not survive all process failures. Further isolation and independent security review are needed for untrusted projects. |
| Geometry and loading | Offline OCCT IGES reader, hashed CAD face cache, guarded repair, explicit weight schedules and free-surface correction. Unknown KG suppresses unsupported stability conclusions. | Validate complex assemblies, nonstandard units, downflooding and damaged compartments. The Explorer affine form option is a screening calculation, without committing a new CAD body. |
| Resistance and Fluent | Separate empirical and licensed actions, saved run comparison, setup checks, mesh preview, stale result indication, correct continuation state and explicit unsupported solver errors. | Complete fresh hull meshing, convergence and self-propulsion studies on each supported solver version. Six-degree-of-freedom overset remains unavailable. |
| Propulsion | Separate design from rating. Preserve measured tables, per-shaft loading, RPM and thrust matching, fix BEM collocation and area normalization, remove forced stock savings. | Resolve off-design pressure sensitivity. Validate wake transfer, structural, cavitation and acoustic models independently. Full fluid–structure interaction and independent fatigue qualification remain open. |
| Dynamics | Use compatible speed points for drag fitting, distinguish requested and effective seakeeping method, remove assumed positive stability from measured claims. | Effective frequency-domain analysis remains 2.5D. Neither a complete 3D diffraction solver nor a full nonlinear Cummins time-domain solver has been delivered. |
| Experiments | Six study families, factorial, Latin hypercube, Sobol designs, Morris and Jansen estimates, Pareto screening, adaptive expected improvement using a Matérn GP, stored studies and bounded interpolation. | Two inputs and two objectives per study. This is local model-assisted screening. A cross-vessel training registry, calibrated uncertainty, broad constrained multi-fidelity optimization and a model trained on independent experiments are future work. |
| Interface | New desktop shell with project browser, Design, Solve, Review, Explorer, Validation, live 3D, synchronized draft preview, resizable panes, checks, job history, comparison, CSV and themes. | Advanced discipline tools reuse existing panels. Some historical terminology and illustrative values remain in legacy reports and demos. Broader accessibility, performance and high-DPI qualification are pending. |

## Verification on the development workstation

- A broad offline selection initially returned 498 passed, 13 failed and two skipped. The failures led to fixes or updates to contradictory expectations, including translated symmetry, static bollard J and report rendering. A grouped follow-up covering the 13 failing cases and adjacent tests passed 113 and skipped one missing optional sample. The full original selection was not repeated end to end. Other focused runs overlap with these counts.
- A separate Studio and propulsor selection passed 49 and skipped two unavailable fixtures. Tests cover measured-curve preservation, archive round trips, BEM refinement, hull geometry, stability, queued work and mocked dispatch. The case-level results and limitations are described in [Engineering evidence](ENGINEERING_EVIDENCE.md).
- The production frontend was typechecked and bundled. The automated Edge workflow substitutes only the native file dialog, imports the real Wigley STEP file, edits draft to 0.16 m and 0.17 m, selects fine mesh, retrieves a mesh preview, overlays two resistance estimates and verifies a 43-line CSV. It also executes and reopens a 24-trial adaptive study, exercises GP interpolation, checks the three benchmark entries, visits the six stages and switches themes at 1160 × 720. A 1440 × 900 viewport was used for the primary path.
- The desktop executable installed a fresh isolated Python environment from the supplied wheelhouse with uv offline and a separate cache. WebView2 and VC++ were present. A cold isolated install plus project readiness took roughly 120 seconds under concurrent test load. A repeat native start took approximately 13 seconds including a project-state read. These are single workstation observations. The 3.5-second target and 60 fps on customer hardware are unverified.
- The live Ansys Fluent 2026 R1 smoke used one CPU, one iteration and a private copy of a saved open-water case. The [transcript excerpt](fluent-26.1-smoke.json) shows iterations 440 and 441. The first harness read a batch-size variable incorrectly. The saved transcript was rechecked offline with the corrected parser. The restart raised the continuity residual and suggested warped-face gradient correction. No convergence claim follows from this test.
- 2027 R1 selection and the installed 27.1 client schema were exercised offline. No 2027 R1 executable was available for a live run. Do not advertise full compatibility until its installation passes the same launch, mesh, solve, reporting and numerical checks.
- Two archived propeller comparisons exceed the studio error limits. Improved BEM results do not replace the old Fluent checkpoints. Historical archived HTML, images and plots are preserved for context. Use the active Validation workspace for current verdicts.

## Developer entry points

From the development checkout, use the intended Python environment with the project on its import path. Keep test workspaces separate from customer projects.

- `python tools/offline_regression.py` runs the broad offline selection. Add `--studio` for the Studio selection.
- `python -m pytest tests/test_studio_cad_cache.py tests/test_studio_exploration.py tests/test_studio_backend_integrity.py tests/test_assessment_evidence.py tests/blade/test_fixed_client_rating.py` runs focused tests.
- `python -m hullres_api.server --host 127.0.0.1 --port 18765` serves the built app. In `hullres_desktop`, run `npm ci` and `npm run test:desktop` against a disposable session. It changes the active project.
- `powershell -File tools/build_studio.ps1` builds the TypeScript UI and embeds it in the Windows executable using Cargo. `python tools/package_studio.py both` creates the preview archives, verifies CRCs and writes SHA-256 files.
- `python tools/verify_fluent.py --version 26.1` starts a licensed solver. Run it only when authorized on a machine with the matching installation. Supply `27.1` for a separate future qualification.

## Release priorities

1. Resolve the P4119 and Ka 4-70 discrepancies with reference geometry, force decomposition and mesh/time-step studies. Retain all unsuccessful points.
2. Re-run the entire offline selection after fixes, then test clean installations on additional workstations. Exercise end-to-end licensed hull and self-propulsion pipelines on both supported targets.
3. Complete the remaining physics and model-validation work in the table. Refresh legacy documentation and remove outdated illustrative output before any customer release.
4. Benchmark startup, viewport frame times and memory on representative CAD and CFD cases. Harden process restart, package signing, update policy and deployment controls.
