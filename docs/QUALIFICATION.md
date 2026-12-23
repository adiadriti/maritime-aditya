# Maritime Studio 0.45.1 · Internal qualification and deployment

**Release decision — HOLD.** This is an unsigned engineering preview. Individual checks are scoped to the evidence below. The engineering release decision also requires a trusted installer, stable target hardware and independent sign-off.

## Where to look

This engineering function stays in the development checkout. Run `python tools/qualify_studio.py --report internal.md --check` to recompute the decision without opening the application or acquiring a Fluent license. The [internal report](INTERNAL_CHECKS_0.45.1.md) identifies the executable, checks, time histories, averaging-window sensitivity and device records. The [benchmark report](../benchmarks/validation_report.pdf) retains the full field studies. Both reports are omitted from the Windows distribution.

The 0.45.1 numerical changes use the positive-order spacing limit for unequal grids and handle root-finder roundoff at second order. A comparison to 0.45.0 reproduced all 25 rows across five studies, including the coefficient values, error, trend, order, iteration screen and grid convergence index. No solver was rerun for this revision.

The trailing four-sample average was evaluated at nine overlapping endpoints. All nine failed the P4119 fine-grid light-load thrust limit. The Ka coarse nozzle met 5% at five endpoints, including the preselected last one. Its remaining margin is only 0.075 percentage points. Retain the original reference and repeat the Ka coarse grid from its saved field with an independently specified stop before relying on this result.

The [P4119 momentum audit](CONTROL_VOLUME.md) compares the three stored 1,800-iteration fields. The fine-grid axial difference was 0.00864 N against a 4.4588 N blade thrust deficit at the last sample. The partial angular balance still differs by −0.20991 N m. First resolve missing boundary transport contributions. Compare spanwise pressure and friction separately at fixed geometry, operating point and mesh before adopting a different transition model. Retain the independent design and heavy-load controls.

| Evidence | Outcome | Limitation |
| --- | --- | --- |
| Wigley at Fn 0.267 | Peak absolute coefficient error 2.379% | Includes correlated resistance components. Wave elevation is excluded. |
| DTMB P4119 at J 0.500 and 0.833 | Peak errors 2.009% and 1.208% | Extended heavy-load and independent design-point records |
| DTMB P4119 at J 1.100 | Worst 18.733%, fine-grid thrust 15.251% low | Fails the 5% limit even after the extended solves |
| Ka 4-70 in 19A at bollard | 15 of 15 metrics within 5%, worst 4.925% | Three meshes at one static operating point |
| Spatial uncertainty | No supported GCI for the 3 light-load or 5 static metrics | Model and experimental uncertainty are additional sources of error |
| Fluent 2026 R1 on this host | Largest CPU/GPU load difference 0.2162% | Five paired steps, one checkpoint and one rank on each device |
| Fluent 2027 R1 | Native Python interface detected, solver absent | No live result or compatibility certification |
| Windows distribution | Signing and independent clean-machine evidence missing | A same-host setup exercise cannot qualify a clean OS |

The propeller checks reuse archived field studies. See the [method, grid identifiers and full results](STRUCTURED_VALIDATION.md). No new physical calibration or threshold changes were used. If a required field, load or mesh identity is missing, restore the original evidence and repeat the assessment. Sorting or filtering the display cannot change the decision.

## Resistance mesh refinement

In **Solve → Mesh refinement** choose a per-grid cell ceiling, fine-grid GCI target in percent and whether to reserve a fourth grid. Preview the levels and their estimated sizes. Apply stores the plan in the active project. Save the project to persist it. Run the **refinement** stage explicitly. Applying the plan starts no solver.

The medium grid uses the current spacing when possible. The planner increases spacing if needed to stay within budget and reserves the optional level up front. Global spacing changes by a factor of 1.30 and the prism settings are held fixed. This is a global resistance study. The generator does not remesh blade tips or independently refine a wake. Estimated cells are checked before meshing and measured cells before solving. Mesh generation itself can exceed the estimate.

The decision requires populated positive coefficients, independent numerical and drag convergence, and increasing measured cell counts. Effective spacing ratios must reach 1.10. Non-monotonic convergence, stops, missing values and unsupported trends require review. A supported fine-grid GCI may meet the target. A high estimate or questionable apparent order can trigger one additional grid if enabled and within the remaining budget. The last three levels are used after extension. The decision concerns discretisation of total resistance only. Review modelling error, wall treatment, free-surface resolution and experimental comparisons separately.

See [recovery scope and restart procedure](RECOVERY.md) and [adaptive exploration and blade optimisation](OPTIMISATION.md). A model interval measures interpolation error for the sampled model. Confirm shortlisted designs at the actual duty and at independent off-design points.

## Reproducible checks

Run from the development checkout using its Python environment. The regression tools and test modules are in the development checkout.

```powershell
python tools/offline_regression.py --studio
python tools/device_check.py --version 26.1 --output docs/device-261.json
python tools/qualify_studio.py --report qualification.md --check
```

The last command exits with code 1 for HOLD. Missing evidence, unresolved uncertainty and failed checks all block approval. A report can still be saved. For an engineering audit, retain the raw records alongside the report and compare the artifact digests against the approved build. Local JSON records are operator evidence and require independent review.

### Device verification

The [2026 R1 record](device-261.json) covers the archived naval open-water case with 575,332 cells in double precision. The two processes started at iteration 440. Each ran through 445. For dimensional thrust and torque, the comparison is 100 times the absolute CPU/GPU difference divided by the absolute CPU value at each matching iteration. The starting values must agree within 0.01%. The **1%** screen on the subsequent five steps is a provisional engineering tolerance for this short restart only. It does not measure experimental error, convergence, hardware stability, or performance.

The live command below consumes a license. Use an approved workstation, the full offline archive, an installed matching solver and a supported GPU. The [PyFluent launcher](https://fluent.docs.pyansys.com/version/stable/api/launcher/launcher.html) needs the native release interface. A discovered Python interface alone cannot satisfy the check. Use a new output filename for every repeat. Review the raw version, hardware, source hashes and iteration records before accepting a new result. The reader expects a reviewed record under docs/device-271.json for 2027 R1.

```powershell
python tools/device_check.py --version 27.1 --live --output device-271-trial.json
```

Before production use, exercise a licensed interruption and continuation against an uninterrupted baseline and verify the paired blade search at held-out geometries and operating points on each supported release. Measure workload, stability and resulting loads. Retain any failures. Do not use a short single-case restart to approve the new orchestration.

## Windows setup and clean-machine procedure

Keep one Setup executable beside the **matching unchanged ZIP**. Check both SHA-256 sidecars against trusted values. Double-click Setup. A per-user, versioned folder under LocalAppData/Adriti/Studio avoids overwriting earlier projects. The Start menu shortcut is optional. To remove the preview, first archive projects, result folders and any solver checkpoints, then remove the version's shortcut and installation directory. A failed installation can leave an incomplete staging directory with a random suffix. Preserve the original archive.

- The offline archive includes local Python and wheels. Install the x64 Visual C++ and WebView2 prerequisites before disconnecting. The online profile requires network access on first use. A solver is unnecessary for the demo.
- For QA automation, `Setup.exe --verify` checks the matching ZIP digest and structure. `Setup.exe --install-test <unused absolute folder>` uses the same extraction path without a shortcut or launch. Use the full profile-specific executable name. Wait for the process exit code. Zero means success, 2 denotes bad arguments, 3 invalid content, and 4 a setup or filesystem error.
- On an independent fresh Windows image with no Studio environment or cache, disconnect the network for the offline test. Install, start, open the Wigley demo, solve two empirical resistance conditions, compare and export CSV. Check both conditions and units in the file. Close and restart, then verify the same demo can be opened. Capture the image identity, build hashes and operator evidence. Recheck the online package separately with network access.
- Only after that test, the reviewer can place a local `docs/clean-machine.json` receipt alongside the application. Record the release string in `version`, lowercase application SHA-256 in `exe_sha256`, the reviewer in `operator`, and observed booleans for `fresh_machine`, `empty_cache`, `offline`, `demo_open`, `csv_export` and `restart`. Never ship a fabricated or inherited receipt. The qualification tool checks the build identity and all six observations.

## Build and publisher controls

The source checkout contains `tools/build_installer.py`, `tools/WindowsSetup.cs` and `tools/sign_studio.ps1`. A preview build runs `python tools/package_studio.py both` followed by `python tools/build_installer.py both`. Packaging validates the dossier, assets and archives. The compiler embeds the exact ZIP digest in each matching Setup. The build tests rejection of a changed payload.

For a controlled signed candidate, a publisher must first sign the app using the company certificate and timestamp service. Rebuild both archives from the signed binary, rebuild both Setup programs, then sign and verify both installers. Rerunning the preview build replaces the matching candidate files. Keep signed releases in separate controlled storage. Example for a build host with an approved certificate and timestamp URL already selected in PowerShell.

```powershell
.\tools\sign_studio.ps1 -Stage App -Thumbprint $publisher -TimestampServer $tsa
python tools/package_studio.py both
python tools/build_installer.py both
.\tools\sign_studio.ps1 -Stage Setup -Thumbprint $publisher -TimestampServer $tsa
.\tools\sign_studio.ps1 -Stage Verify -Thumbprint $publisher
python tools/qualify_studio.py --report qualification.md --check
```

Stop on any failed command. The signing stages use Microsoft's [Set-AuthenticodeSignature](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.security/set-authenticodesignature?view=powershell-7.5) and [Get-AuthenticodeSignature](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.security/get-authenticodesignature?view=powershell-7.5). The independent verification step also checks that each archive contains the signed desktop binary and matches its Setup. Windows publisher verification and engineering acceptance are separate requirements.
