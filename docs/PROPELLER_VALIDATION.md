# Propeller verification · Maritime Studio 0.42

For the subsequent three-grid comparison, pressure integration and ducted-propeller tests see [the 0.43 study](GRID_STUDY.md).

**Production qualification remains on hold.** The original CFD results remain available. The reference audit recalculates the coefficients from the dimensional monitor histories, compares them against the cited sources and keeps the same 5% and 10% limits. A small error for a single mesh is insufficient for release.

## What the archives show

| Rig | Condition | Highest original error | Highest error using the audited reference | Controlling quantity |
|---|---|---:|---:|---|
| DTMB 4119 | J = 0.50 | 3.99% | 2.60% | Torque in the audit |
| DTMB 4119 | J = 0.833 | 3.12% | 3.12% | Torque |
| DTMB 4119 | J = 1.10 | 28.29% | 28.29% | Blade thrust |
| Ka 4-70 / 19A | J = 0 | 20.93% | 2.36% | Nozzle thrust |
| Ka 4-70 / 19A | J = 0.40 | 9.06% | 1.77% | Efficiency in the audit |

The audit uses 998.2 kg/m³ as inferred from the archived dimensional loads and coefficients. It averages the last four saved thrust and torque samples before calculating the ratios. The largest peak-to-peak spans in those samples were 0.012% at the light-load point and 0.087% at bollard. Increasing the steady-state iteration count alone has little support as a remedy. This check cannot bound discretization, model or experimental uncertainty.

### DTMB 4119

[Koyama, Appendix A](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=69) reproduces the open-water measurements in Table 1.3.1. The light-load values KT = 0.034 and 10KQ = 0.106 agree with the archive. The original solver returned about 0.02438 and 0.08622. In dimensional terms the thrust shortfall is about 8.3 N. A small reference thrust amplifies relative error, but the torque discrepancy is also substantial. All reported percentages use the original limits.

The printed experimental efficiencies differ from those calculated with the rounded published coefficients. The audit retains the printed values. It separates the design loads from the measured data. It excludes hub drag from the blade measurement and treats the reaction moment opposite to the rotation axis as positive input torque.

The supplied hydrodynamic STEP has a trailing edge about 0.15 mm thick at 0.7R. The [published offsets](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=62) specify 0.508 mm there. The profile implementation uses the original radial stations, finite edge and a rounded tip with zero limiting chord. The [hub drawing](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=71) gives a cylindrical middle and 2:1 ellipsoidal ends. These are concrete differences. Their individual contribution to the force error would require controlled variants on comparable grids.

The [panel solver study](P4119_BEM.md) is independent of the Fluent comparison. The two numerical methods have different assumptions and cannot replace one another in the validation table.

### Ka 4-70 in nozzle 19A

[Oosterveld, figures 19–20 and tables 3–4](https://repository.tudelft.nl/file/File_cbc42650-631d-40f7-aa29-89a0674e4059?preview=1#page=34) gives test-series fits for total thrust, nozzle thrust and shaft torque. The archive’s reference split is inconsistent with those fits. At P/D = 1 and J = 0 they give 0.525678 total and 0.268818 nozzle, hence 0.256860 rotor. The archive used 0.499, 0.217 and 0.282. The original calculation’s total thrust appeared close in part because opposite component errors cancelled.

The [later total-thrust polynomial](https://teses.usp.br/teses/disponiveis/3/3152/tde-17072019-112230/publico/RodrigoDomingosBarreraCorr19.pdf#page=51) includes A₂₂ = 0.285076. It contributes at J = 0.40 and vanishes at bollard. The results are comparisons to published series regressions. Raw tank readings and their uncertainties are unavailable. At J = 0 the displayed merit equals (KT / π)^(3/2) / (2 KQ). Open-water efficiency at zero vessel speed is zero.

The saved 240 mm model had a 1.92 mm radial gap and a 1.632 mm nozzle trailing edge. The reference reconstruction uses 1 mm clearance and a 4.8 mm nozzle trailing edge, following the [19A offsets](https://aaltodoc.aalto.fi/server/api/core/bitstreams/b686af84-158f-4552-a244-f16b673da5ad/content#page=88). The tip chord uses the sum of the two published arm lengths, which disagree with the printed total. The section from 0.20R to the 0.167R hub is extrapolated. The hub end profile is an assumption, with no fillet. Treat the result as a reconstruction.

## Live results and release decision

A run status applies to the data in that run. The [comparison PDF](../benchmarks/validation_report.pdf), [HTML report](../benchmarks/validation_report.html) and [JSON summary](../benchmarks/validation_summary.json) preserve the original archive and the new measurements. The following values use four-sample means. KT is thrust divided by ρn²D⁴. The torque column is ten times the torque divided by ρn²D⁵.

### DTMB 4119

| Run | J | KT | 10KQ | Efficiency | Largest absolute error | Load span | Peak residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · Poly-hexcore | 0.500 | 0.294874 | 0.480059 | 0.488802 | 3.46% | 0.038% | 0.00118 |
| 1 · Poly-hexcore | 0.833 | 0.149645 | 0.286237 | 0.693109 | 2.50% | 0.289% | 0.000504 |
| 1 · Poly-hexcore | 1.100 | 0.030150 | 0.101811 | 0.518446 | **11.32%** | 0.268% | 0.000680 |
| 2 · Prism/tet | 0.500 | 0.285059 | 0.458507 | 0.494743 | 3.88% | 0.213% | 0.00133 |
| 2 · Prism/tet | 0.833 | 0.144853 | 0.270805 | 0.709145 | 3.28% | 0.367% | 0.00183 |
| 2 · Prism/tet | 1.100 | 0.026206 | 0.086879 | 0.528082 | **22.92%** | 0.745% | 0.00154 |

**Decision · Fail at light load.** Both new calculations underpredict thrust at J = 1.10. The two predictions differ by about 11.6% of the measured KT. Both lower J conditions met the 5% coefficient limit on each grid. The first grid was run in decreasing J order and the second in increasing J order. Changes to the surface, boundary layers, core mesh and starting field are confounded. Choosing the closer answer would hide the numerical sensitivity.

On the second grid at J = 1.10 the inlet speed was 3.3528 m/s, the area-weighted blade y+ was 0.515 and its maximum was 4.02. Pressure contributed +24.925 N and viscous shear −2.346 N. Their sum agreed with the final instantaneous Fluent force report of 22.579 N. Independent integration also gave 2.28032 N m of input torque. The reference thrust is about 29.29 N. The error therefore persists with a checked load partition, confirmed speed and low first-cell y+. There is no support for correcting this by adding hub force or scaling KT. The pressure and shear check rules out a reporting error for this checkpoint. It does not establish why the computed pressure field differs from the physical one.

### Ka 4-70 / 19A

| Run | J | KT blade | KT nozzle | KT total | 10KQ | Merit or efficiency | Peak error | Load span | Peak residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Initial | 0 | 0.358667 | 0.223172 | 0.581839 | 0.569462 | 0.699817 | 39.64% | 15.603% | 0.00140 |
| 1 · Initial | 0.4 | 0.220626 | 0.080927 | 0.301553 | 0.386733 | 0.496401 | 6.95% | 4.065% | 0.00130 |
| 2 · Inherited flow | 0 | 0.230692 | 0.092545 | 0.323237 | 0.401125 | 0.411384 | 65.57% | 0.756% | 0.00103 |
| 2 · Continued tow | 0.4 | 0.224371 | 0.084450 | 0.308821 | 0.392561 | 0.500819 | 2.90% | 0.142% | 0.00121 |
| 3 · From rest | 0 | 0.261607 | 0.245561 | 0.507168 | 0.444929 | 0.728925 | **8.65%** | 0.232% | 0.00117 |
| 3 · Tow | 0.4 | 0.223977 | 0.083715 | 0.307692 | 0.391688 | 0.500098 | 3.74% | 0.272% | 0.00120 |

**Decision · Review.** With the flow reset, 760 iterations at bollard gave a rotor thrust error of +1.85%, nozzle thrust −8.65%, total thrust −3.52%, torque +0.56% and merit −5.77%. In tow, all five quantities were within 3.74%. Peak residuals at both conditions exceeded the numerical screening limit.

The last bollard inlet speed averaged 0.00579 m/s (0.00161 nD). Reverse flow covered 1,728 inlet and 6,677 outlet faces out of 7,840 each. The inlet and outlet net flows were 26.152 and 26.229 kg/s in magnitude, with an imbalance of 0.293% of the larger net flux. Individual reverse fluxes of roughly 250 and 261 kg/s are large relative to those net values. Bulk velocity near zero is consistent with the intended condition. Recirculation makes the result sensitive to the location and type of the outer boundaries. Mean blade y+ was 0.550 and maximum y+ was 3.64. The independent pressure and shear integral reproduced the final 194.900 N blade load.

The first Ka run stopped before the loads became steady. Rerun 2 began from the saved 1.44 m/s towing solution. Changing to a zero-total-pressure inlet left 1.3433 m/s of net mean axial velocity after another 560 iterations. This is 0.3731 nD. The 0.756% load span would have met a 1% force-only screen while representing the wrong operating state. The 65.57% nozzle discrepancy is retained as a failed starting-field test. The benchmark driver now reinitializes on entry to bollard unless the diagnostic carry-over flag is deliberately set. The normal desktop schedule sorts a requested static point first.

The nozzle and blade comparisons are separate. Opposing errors can cancel in the total. At bollard the merit column is derived from thrust and torque. There are no independent measured efficiencies at zero speed.

### What remains before release

1. Repeat P4119 at J = 1.10 with identical starting conditions, a common surface and controlled refinement on at least three systematically related grids. Resolve the leading-edge curvature and finite trailing edge, keep layers continuous at the tip and inspect wall-normal spacing through the boundary layer. Examine blade-by-blade loading and wake diffusion. Repeat the other loads on the accepted settings.
2. Repeat Ka at bollard with varied axial and radial boundaries to quantify recirculation and induced velocity. Check nozzle reference offsets, the gap and the hub fairing against the test model, refine tip-gap and wake cells and test dependence on starting field. If the steady loads continue to fluctuate, compare time-step-refined unsteady runs over multiple revolutions.
3. Establish spatial, iterative, time and experimental uncertainties before qualifying the operating envelope. Record water properties, model Reynolds number and tunnel conditions. If transition data are available, compare fully turbulent SST with a transition calculation. Preserve unsuccessful cases. Keep all diagnostic and extrapolated results out of design calibration.
4. Run the same physical checks on each target solver installation and qualify the signed Windows build on separate customer-like machines. The software and the numerical method have distinct acceptance criteria.

## Numerical verification on 18 December 2026

All live calculations below used Fluent 2026 R1 in double precision with the native GPU solver, one compute rank and an RTX 5070 Laptop GPU. No 2027 R1 solver was installed. The 27.1 checks are limited to client schema and version selection. A run here checks a reference rig. It cannot qualify different propellers, behind-hull wake interaction, cavitation, structural stress or a full hull simulation.

The full annulus uses a single rotating frame, uniform axial inflow and an axisymmetric slip boundary at 5D radius. The axial limits are −4D and +8D. The frame rotates around −X. The nozzle is stationary in the absolute frame. The blade and hub are stationary in the rotating frame. At bollard the inlet has zero gauge total pressure to allow induced inflow. Nonzero J sets the absolute axial speed to JnD. The outlet has zero gauge static pressure with absolute backflow. The steady SST calculation assumes a fully turbulent flow, inlet turbulence intensity of 1%, viscosity ratio of 1 and water viscosity of 0.001003 Pa s. Test speeds are 10 rps for P4119 and 15 rps for Ka. The program records signed blade thrust along −X and shaft reaction torque about +X. Hub loads remain separate. No performance factors were fitted to the reference values.

The solver samples every 20 iterations. Early stopping requires at least 200 iterations, five consecutive samples with all six scaled residuals below 0.001 and peak-to-peak load spans no higher than 0.5% of the mean. The comparison averages the last four dimensional samples, then calculates coefficients. It flags a span over 1% or any of the four residual samples at or above 0.001. Passing these checks is evidence about iterative convergence only. The 5% and 10% error limits remain unchanged. A diagnostic grid is always subject to review even when its coefficients meet the tighter limit.

### P4119 mesh check

The first mesh used the Fluent watertight workflow. The importer sets both length and mesh units to metres, checks the outer geometry and verifies the resulting scale. A point contact created an isolated one-triangle zone which could be removed only after confirming closed edge connectivity on the retained surfaces. The workflow generated 695,325 cells including 50,650 solid cells. The solver removed the solid and checked the 644,675-cell water region. The blade and hub were identified by their radii. A generated blade name containing the outer label had previously triggered an incorrect symmetry classification during setup. The production classifier also protects compound rotor names.

Nine layers with a first height of 4.5 μm were requested. Minimum orthogonal quality was 0.00410. There were 6,966 cells below 0.05. The 0.762 mm minimum surface sizing exceeded the blade trailing-edge thickness at 0.7R. At the last saved condition J = 0.50, the area-weighted blade y+ averaged 5.55 and peaked at 320.9. About 2.79% of the area exceeded 30, unevenly distributed across the three sectors (1.09%, 4.07%, 3.23%). The global mass imbalance was 0.00000682%. Adequate mass conservation did not prevent local loss of wall resolution. This checkpoint is specific to J = 0.50.

### Diagnostic grid construction

The native Ka proximity mesh exceeded the local meshing memory budget. The diagnostic meshes use surface re-projection, four explicitly extruded prism layers of 4.5 μm first height at a growth factor of 1.23, then tetrahedra. The near-wall stack is only 25.2 μm thick. Each mesh was checked for a single connected water region and positive cell volumes. The Ka mesh has 925,591 cells. Maximum sampled changes to the reconstruction were about 36 μm on the rotor and 26 μm on the duct. The alternate P4119 mesh has 861,991 cells and a maximum sampled surface change of about 69 μm. Mesh family, surface resolution and layer construction vary together. The comparison cannot isolate the contribution of a single change or provide a grid convergence index.

## Reproduction and evidence

Use a new local directory with ample memory and disk space. Use the checkout and its Python environment. The commands that mesh or solve occupy a Fluent license. The domain generator and checkpoint inspection run offline. The initial P4119 workflow resumed a saved surface with two meshing ranks. A new run can use the same settings from the start. Mesh hashes should be recorded separately for each trial.

```powershell
$py = "$env:LOCALAPPDATA\hullres\.venv\Scripts\python.exe"
& $py tools/propeller_check.py p4119 all C:\MarineChecks\p4119 --gpu --ranks 2 --layers 9 --size 1 --iterations 300 --until-steady --j 1.1 0.833 0.5
& $py tools/propeller_check.py p4119 inspect C:\MarineChecks\p4119
```

The optional development tool `tools/tet_check.py` documents the separate TetGen and PyMeshLab wheels. Use a new tag to avoid overwriting earlier meshes. It is a development dependency outside the distributed runtime. For the diagnostic checks, run the following from the source checkout after setting up those wheels.

```powershell
foreach ($rig in "p4119","ka470") {
    & $py tools/tet_check.py $rig --stl --tag repeat1
    & $py tools/tet_check.py $rig --layers --tag repeat1
}
$base = "$env:LOCALAPPDATA\hullres\validation42\fallback\repeat1"
$ka = "$base\ka470-layers"
& $py tools/propeller_check.py ka470 solve $ka --gpu --diagnostic-tet --iterations 200 --j 0 0.4
& $py tools/propeller_check.py ka470 inspect $ka --label verification
& $py tools/propeller_check.py ka470 solve $ka --gpu --diagnostic-tet --restart verification --label continuation --iterations 560 --until-steady --j 0.4 0 --carry-inflow
& $py tools/propeller_check.py p4119 solve "$base\p4119-layers" --gpu --diagnostic-tet --iterations 300 --until-steady --j 0.5 0.833 1.1
& $py tools/propeller_check.py ka470 solve $ka --gpu --diagnostic-tet --restart verification --label cold --iterations 260 --bollard-iterations 760 --until-steady --j 0.4 0
& $py tools/propeller_check.py p4119 inspect "$base\p4119-layers"
foreach ($label in "continuation","cold") {
    & $py tools/propeller_check.py ka470 inspect $ka --label $label
}
```

Keep raw monitor records, transcripts, mesh, case and data files together. The `inspect` command uses the saved single-partition Fluent face fields `SV_WALL_YPLUS_UTAU` and `SV_FLUX`. Wall statistics are area weighted. The imbalance is the absolute sum of signed inlet and outlet flows divided by the larger absolute net flow. The final checkpoint covers only the last operating point. A new starting field or residual normalization resets the numerical history. Do not concatenate loads across resets.

To publish a reviewed run locally, copy its `<label>.json` and `<label>.walls` without editing into `benchmarks/verification/<rig>/` as a matching `run-NN.json`, `run-NN.walls` pair. The walls file is JSON with SHA-256 hashes of the case, data and history. A mismatched monitor file or endpoint invalidates the attachment. Regenerate the dossier with `python -m hullres.validation_suite`. The application recalculates references and all reported force coefficients from dimensional loads. The original archive, reference audit and every rerun are separately labelled.
