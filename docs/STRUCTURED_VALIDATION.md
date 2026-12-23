# P4119 blade and Ka 4-70 duct verification

**Maritime Studio 0.44 · 18 December 2026 · Engineering preview**

**Production qualification is on hold.** Ka 4-70 met the 5% target for every bollard metric on each structured grid at the fixed 1,920-iteration endpoint. P4119 met the target for thrust, torque and efficiency at J = 0.500 and 0.833. It missed all three at J = 1.100, including a 15.25% fine-grid thrust deficit after 1,800 iterations. The narrowest Ka margin is the coarse-grid nozzle, 4.925% low. Neither structured family supports a reliable numerical uncertainty bound.

Read the [validation PDF](../benchmarks/validation_report.pdf), [offline HTML](../benchmarks/validation_report.html) or [numerical record](../benchmarks/validation_summary.json). In Studio, select Validation, the propeller and the grid family. Single-condition runs show the metrics relevant to that condition. The original archive, reference audits and independent reruns retain separate scores. The [0.43 study](GRID_STUDY.md) describes the previous controls.

## Decision rule and numerical method

The requested target is an absolute relative error of **5% or less for each metric** against its own reference. A positive sign means overprediction. All comparisons use unrounded values. The historical REVIEW and FAIL bands mark errors above 5% and 10% respectively. Both miss the target. Meeting the numerical target on one grid cannot establish production qualification.

The new cases used licensed Fluent 2026 R1 on Windows, the native GPU solver in double precision, a steady rotating frame, absolute inlet conditions and periodic sectors. Models and schemes include SST with the default algebraic transition correlation and Kato–Launder production, pressure–velocity coupling and second-order spatial schemes. The liquid density is 998.2 kg/m³ and dynamic viscosity 0.001003 Pa s. The inlet turbulence intensity is 1% and viscosity ratio is 1. The turbulence reaching the blade can differ. See [Fluent rotating-frame guidance](https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/flu_ug/flu_th_sec_srf_fjk.html) and [GPU model support](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/flu_ug/flu_ug_sec_gpu_solver_supported_features.html).

- Average the last four **dimensional** samples, 20 iterations apart, then form coefficients. Scale each sector to the whole propeller once. Exclude the hub from blade loads. Divide thrust by ρn²D⁴ and torque by ρn²D⁵ with shaft speed n in revolutions per second. Display 10KQ.
- Screen the maximum peak-to-peak load range divided by the absolute mean against 1%. The six sampled residuals must be below 0.001. The 12-reading check measures sensitivity to averaging. The four-reading rule still determines the score. Solver iterations are correlated.
- Reintegrate pressure, shear and torque from each saved field and compare with its **last** monitor. These checks and the four-reading averages have different time bases.
- Use the cube root of sector fluid volume per cell as effective grid spacing. Fit the observed order using unequal spacing ratios. Withhold the fine-grid convergence index (GCI) for unresolved or non-monotonic changes, excessive order or a failed iteration screen. A reported index uses a 1.25 safety factor. Grid spacing summarizes a nonuniform mesh. No index includes model or experimental uncertainty.

## DTMB P4119

[Koyama, Table 1.3.1](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=69) reports KT 0.034, 10KQ 0.106 and η₀ 0.575 at J = 1.100. The printed loads imply η₀ 0.56155. The scores retain the published efficiency and both original loads independently. Diameter 0.3048 m, 10 rps, three blades, 0.2 hub ratio and the finite trailing edge remain unchanged. See the [section and geometry audit](P4119_PHYSICS.md).

### Blade-fitted meshes

Each 120° sector contains three closed O-grid blocks. Wedges connect the blocks, tip and hub. Pyramids and tetrahedra connect to the outer fluid. All levels use the same analytic blade sections, centered outer boundary and 1.8 mm nominal wall region tapering to 0.275 mm near the hub. Coverage refers to wetted blade area.

| Grid | Cells | Hexahedra | Coverage | First layer | Minimum scaled corner Jacobian | Geometric cosines below 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| Coarse | 459,931 | 140,010 | 97.94% | 2.15 µm | 0.0729 | 84 |
| Medium | 688,136 | 221,270 | 98.26% | 1.87 µm | 0.0797 | 76 |
| Fine | 988,541 | 337,728 | 98.53% | 1.63 µm | 0.0681 | 31 |

All levels passed signed volume, connected water region, corner orientation and periodic pairing checks. Low geometric cosines remain in the hybrid mesh. This measure differs from Fluent orthogonal quality. The scaled corner Jacobian applies to the hexahedra.

### Light load at J = 1.100

Runs 06–08 in the [P4119 evidence](../benchmarks/verification/p4119/) started independently and ran 720 iterations. The previous 0.43 fine-grid deficit of 31.88% used a different grid, model and run length. A change between releases includes all three effects.

| Grid | Sector cells | KT | 10KQ | η₀ | Load span | Peak residual | KT error over 12 readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 459,931 | 0.027580 (-18.883%) | 0.096186 (-9.259%) | 0.501987 (-12.698%) | 0.284% | 0.00021 | -18.959% |
| Medium | 688,136 | 0.028615 (-15.838%) | 0.098519 (-7.058%) | 0.508497 (-11.566%) | 0.104% | 0.000262 | -16.085% |
| Fine | 988,541 | 0.028700 (-15.588%) | 0.098942 (-6.658%) | 0.507823 (-11.683%) | 1.143% | 9.62e-05 | -15.545% |

Fine-grid GCI available for 0 of 3 metrics. KT within load variation · 10KQ within load variation · eta_0 oscillatory.

The fine grid exceeded the load variation screen. Each sector continued from its saved 720-iteration J = 1.100 field for another 1,080 iterations. Runs 09–11 use the same physical inputs and numerical methods as their parents. The fine run restarts from the original light-load checkpoint taken before the other speeds. All three histories must match their parent hashes and the full 20–1,800 sequence.

| Grid | Sector cells | KT | 10KQ | η₀ | Load span | Peak residual | KT error over 12 readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 459,931 | 0.027631 (-18.733%) | 0.096216 (-9.230%) | 0.502753 (-12.565%) | 0.186% | 0.000154 | -18.761% |
| Medium | 688,136 | 0.028567 (-15.978%) | 0.098453 (-7.120%) | 0.507992 (-11.654%) | 0.116% | 0.000445 | -15.944% |
| Fine | 988,541 | 0.028815 (-15.251%) | 0.099179 (-6.435%) | 0.508637 (-11.541%) | 0.211% | 6.64e-05 | -15.227% |

Fine-grid GCI available for 0 of 3 metrics. KT high apparent order · 10KQ high apparent order · eta_0 within load variation. The fine-grid error over the last 12 KT readings ranges from -15.371% to -15.132%. 0 of those 12 readings fall within 5%.

All three extended points pass the iteration checks. The fine-grid KT is 0.028815 against 0.034, below the 0.0323 lower limit. At this shaft speed the target is 29.292 N and its 5% lower limit is 27.828 N. In the last saved fine field, pressure contributes 27.059 N and shear removes 2.226 N. Even the pressure term by itself is 7.62% below the reference. A change to the friction term alone at fixed pressure cannot recover the required thrust while friction opposes propulsion. A new flow model could affect both forces.

The fine-grid monitor range is small compared with the discrepancy. From medium to fine the thrust error improves by only 0.727 percentage points. The final fine field has maximum blade y+ of 1.346 and mass imbalance of 6.98 × 10⁻⁸%. No calibration, coefficient substitution, change of effective advance ratio or extrapolated value enters the pass decision.

### Operating range on the fine mesh

The J = 0.833 and J = 0.500 cases each use 440 iterations from a fresh inlet initialization. Only J = 1.100 has three levels in this family. The table retains the original 720-iteration light-load values so that the effect of the continuation is visible.

| J | Metric | Reference | Computed | Error | 5% target |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.500 | KT | 0.285000 | 0.287727 | +0.957% | Inside |
| 0.500 | 10KQ | 0.477000 | 0.468144 | -1.857% | Inside |
| 0.500 | eta_0 | 0.489000 | 0.489093 | +0.019% | Inside |
| 0.833 | KT | 0.146000 | 0.146267 | +0.183% | Inside |
| 0.833 | 10KQ | 0.280000 | 0.276879 | -1.114% | Inside |
| 0.833 | eta_0 | 0.692000 | 0.700361 | +1.208% | Inside |
| 1.100 | KT | 0.034000 | 0.028700 | -15.588% | Outside |
| 1.100 | 10KQ | 0.106000 | 0.098942 | -6.658% | Outside |
| 1.100 | eta_0 | 0.575000 | 0.507823 | -11.683% | Outside |

| J | Final iteration | Maximum blade y+ | Mass imbalance | Maximum load span | Peak residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.500 | 440.0 | 1.474 | 3.72e-05% | 0.251% | 0.00101 |
| 0.833 | 440.0 | 0.872 | 1.59e-06% | 0.058% | 0.000313 |
| 1.100 | 720.0 | 1.346 | 8e-07% | 1.143% | 9.62e-05 |

Windows recorded an unexpected reboot during the initial J = 0.500 calculation. The incomplete history contributes no readings. Run 08 combines the two completed fields with the independent, fresh J = 0.500 replacement. The [two original monitor files](../benchmarks/verification/p4119/segments/) retain their start times and SHA-256 identities. The bundle checks identical physics, grid and numerical settings and a complete iteration schedule at every speed. Windows bugcheck 0x50 was recorded. The specific cause could not be established.

The J = 0.500 history at 440 iterations includes one residual of 0.0010114, just above the 0.001 screen. A [separate continuation](../benchmarks/verification/p4119/sensitivity/p-heavy-720.json) from that field to iteration 720 gives KT 0.287212 (+0.776%), 10KQ 0.467417 (−2.009%) and η₀ 0.488976 (−0.005%). The final load span is 0.072% and peak sampled residual is 0.000481. Its three metrics and both iteration checks pass.

### Blade loading at 720 iterations

From coarse to medium the final integrated thrust rose 0.879 N, almost entirely from pressure. The 0.50–0.90R interval accounts for about 86% of the increase. The outermost 5% lost about 0.032 N. At J = 1.100 each table entry is the force in its radial band across all three blades. Band widths differ.

| r/R | Coarse thrust N | Medium thrust N | Fine thrust N | Fine pressure N | Fine shear N |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.200–0.300 | 0.6798 | 0.7405 | 0.6286 | 0.8098 | -0.1812 |
| 0.300–0.400 | 1.3102 | 1.3064 | 1.2537 | 1.4252 | -0.1715 |
| 0.400–0.500 | 2.2385 | 2.2797 | 2.3496 | 2.5542 | -0.2046 |
| 0.500–0.600 | 3.3237 | 3.4892 | 3.6602 | 3.8755 | -0.2153 |
| 0.600–0.700 | 4.3894 | 4.6749 | 4.7231 | 4.9618 | -0.2387 |
| 0.700–0.800 | 5.1611 | 5.3573 | 5.3564 | 5.7660 | -0.4096 |
| 0.800–0.900 | 4.8848 | 4.9966 | 4.9789 | 5.4259 | -0.4470 |
| 0.900–0.950 | 1.5644 | 1.6177 | 1.5847 | 1.7931 | -0.2084 |
| 0.950–0.975 | 0.2326 | 0.2293 | 0.2206 | 0.3142 | -0.0936 |
| 0.975–0.990 | -0.0126 | -0.0364 | -0.0539 | -0.0115 | -0.0424 |
| 0.990–1.000 | 0.0096 | 0.0053 | -0.0024 | 0.0130 | -0.0154 |

The independent field check uses triangle areas about the vertex mean to compute the moment arm for each quadrilateral. Radial cuts apportion the face traction by area using linear radius interpolation within each triangle. Traction is assumed uniform per face. This check cannot reveal sub-face variation.

### Far-field transport

| Grid | Iterations | Blade pressure N | Blade shear N | Blade torque N m | Outer swirl m/s | Net convective flux N m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 720 | 25.922 | -2.141 | 2.5283 | 0.047788 | 1171.895 |
| Medium | 720 | 26.803 | -2.142 | 2.5866 | 0.042805 | 1051.153 |
| Fine | 720 | 26.927 | -2.228 | 2.5948 | 0.038285 | 939.691 |
| Coarse | 1800 | 25.932 | -2.124 | 2.5261 | 0.000108 | 5.138 |
| Medium | 1800 | 26.745 | -2.144 | 2.5843 | 0.000040 | 3.746 |
| Fine | 1800 | 27.059 | -2.226 | 2.6049 | 0.000010 | 2.825 |

Signed outward mass flux times z·v − y·w gives axial convective angular momentum flux about the −X shaft on both axial planes. The outer annulus begins at r/D = 2. The boundaries lie at −4D and +8D and extend to radius 5D. Even a small tangential speed can contribute a large flux over this area. This diagnostic excludes storage, diffusion, pressure and wall moments. It cannot establish a complete torque balance or supply a force correction.

Outer swirl fell by more than 99% at each resolution. The fine-grid convective flux fell from 939.69 to 2.83 N m, while the four-sample thrust deficit changed by just 0.34 percentage points. The initially unsettled far wake is unlikely to explain most of the missing thrust. The difference between convective flux and rotor torque still warrants a full momentum budget.

## MARIN Ka 4-70 with nozzle 19A

[Oosterveld, Table 4](https://repository.tudelft.nl/file/File_cbc42650-631d-40f7-aa29-89a0674e4059#page=35) and the corrected total-thrust term give KT rotor 0.256860, nozzle 0.268818, total 0.525678 and 10KQ 0.442440 at J = 0 and pitch ratio 1. Static merit equals (KT/π)^(3/2)/(2 KQ). Open-water efficiency at rest is zero. The target is a series fit without a supplied pointwise uncertainty here. The [19A geometry audit](NOZZLE_19A.md) and [Negrato model comparison](https://repository.tudelft.nl/file/File_45964533-a6e0-4937-96c8-659cd4fbc466#page=50) distinguish related test models. This case retains the 240 mm diameter, 15 rps, four blades, 0.167 hub ratio and 1 mm nominal clearance.

Each 90° sector starts from rest with zero gauge total pressure at the inlet, zero gauge static pressure at the outlet and a symmetry boundary at the outer radius. The nozzle is stationary in the absolute frame. The duct surface, circumferential resolution, wall layers, rotor and tetrahedral core refine together. These coupled grid studies cannot isolate duct spacing alone.

### Triangular duct control

The [manifest](../benchmarks/verification/ka470/duct-study.json) links runs 07 and 08 to the existing 0.43 fine solution. Regenerating the fine grid reproduced its SHA-256. The matched cold fine solution is reused once. All three ran 960 iterations. The nozzle deficit reverses direction with refinement. All three totals meet the target even though every nozzle load misses.

| Grid | Sector cells | Rotor KT | Nozzle KT | Total KT | 10KQ | Static merit | Load span | Peak residual | Nozzle error over 12 readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 364,254 | 0.271212 (+5.587%) | 0.251190 (-6.558%) | 0.522402 (-0.623%) | 0.455384 (+2.926%) | 0.744517 (-3.749%) | 0.437% | 0.000797 | -6.698% |
| Medium | 650,246 | 0.270509 (+5.314%) | 0.253092 (-5.850%) | 0.523602 (-0.395%) | 0.453904 (+2.591%) | 0.749519 (-3.103%) | 0.477% | 0.000194 | -5.874% |
| Fine | 1,209,269 | 0.265266 (+3.273%) | 0.251044 (-6.612%) | 0.516310 (-1.782%) | 0.447964 (+1.248%) | 0.743650 (-3.861%) | 0.589% | 0.000595 | -6.663% |

Fine-grid GCI available for 0 of 5 metrics. KT_rotor diverging · KT_nozzle reversing, growing · KT_total reversing, growing · 10KQ diverging · eta_BP reversing, growing.

### Structured stationary nozzle

The new duct wall has centered quadrilaterals and a hexahedral layer stack. The blade retains prisms. All grids retain 0.34 mm nominal height on each side of the gap and a positive water core.

| Grid | Cells | Duct stations | Quads | Hexahedra | Layers including transition | First layer | Clearance lower bound | Minimum scaled Jacobian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coarse | 367,121 | 108 | 6,372 | 70,092 | 12 | 3.36 µm | 0.9893 mm | 0.9899 |
| Medium | 631,731 | 139 | 10,425 | 145,950 | 15 | 2.66 µm | 0.9934 mm | 0.9943 |
| Fine | 1,135,266 | 176 | 16,720 | 300,960 | 19 | 2.10 µm | 0.9959 mm | 0.9975 |

The coarse hybrid grid has one geometric cosine below 0.01. Medium and fine have none. On the fine duct, the peak normal component of rigid frame velocity falls from 0.0529 m/s to less than 10⁻⁷ m/s and the area-weighted RMS falls from 0.0366 m/s to roundoff. This geometric check is independent of water mass flux. The changed wall topology also remeshes the surrounding core.

### Bollard loads at 960 iterations

| Grid | Sector cells | Rotor KT | Nozzle KT | Total KT | 10KQ | Static merit | Load span | Peak residual | Nozzle error over 12 readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 367,121 | 0.271208 (+5.586%) | 0.251881 (-6.301%) | 0.523089 (-0.493%) | 0.456217 (+3.114%) | 0.744625 (-3.735%) | 0.632% | 0.000729 | -6.486% |
| Medium | 631,731 | 0.271627 (+5.749%) | 0.258797 (-3.728%) | 0.530424 (+0.903%) | 0.453512 (+2.502%) | 0.764876 (-1.117%) | 0.666% | 0.000704 | -3.799% |
| Fine | 1,135,266 | 0.267420 (+4.111%) | 0.255320 (-5.021%) | 0.522741 (-0.559%) | 0.450448 (+1.810%) | 0.753407 (-2.600%) | 0.475% | 0.000646 | -5.436% |

The fine-grid nozzle KT of 0.255320 falls just below the 0.2553771 minimum. Its unrounded absolute error is 5.021126%. The threshold is unchanged.

### Matched continuations at 1,920 iterations

The [cold starts and continuations](../benchmarks/verification/ka470/) pair coarse 10 → 12, medium 11 → 13 and fine 09 → 14. Each restart verifies original case and data hashes, grid, solver settings and parent history. The samples run from 20 to 960, then 980 through 1,920. The endpoint was fixed for all grids before the first extension.

| Grid | Sector cells | Rotor KT | Nozzle KT | Total KT | 10KQ | Static merit | Load span | Peak residual | Nozzle error over 12 readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 367,121 | 0.268978 (+4.718%) | 0.255579 (-4.925%) | 0.524557 (-0.213%) | 0.454239 (+2.667%) | 0.751018 (-2.909%) | 0.045% | 0.000699 | -4.995% |
| Medium | 631,731 | 0.266665 (+3.817%) | 0.261336 (-2.783%) | 0.528002 (+0.442%) | 0.447647 (+1.177%) | 0.769595 (-0.507%) | 0.084% | 0.000597 | -2.898% |
| Fine | 1,135,266 | 0.264992 (+3.166%) | 0.262593 (-2.316%) | 0.527585 (+0.363%) | 0.446584 (+0.937%) | 0.770515 (-0.388%) | 0.153% | 0.000545 | -2.411% |

Fine-grid GCI available for 0 of 5 metrics. KT_rotor high apparent order · KT_nozzle high apparent order · KT_total oscillatory · 10KQ high apparent order · eta_BP high apparent order. The fine-grid error over the last 12 KT_nozzle readings ranges from -2.521% to -2.276%. 12 of those 12 readings fall within 5%.

All 15 metric comparisons pass at the fixed endpoint, including rotor and nozzle separately. The coarse 12-reading mean error of −4.995% has minimal margin, with six of its individual nozzle readings inside 5%. The medium and fine nozzle errors remain inside the band across all 12 readings. On the fine grid the combined thrust error is +0.363%, with the rotor +3.166% and nozzle −2.316%.

The extended fine-grid case still shows reverse flow at 50 of 570 inlet faces and none at the outlet. Mass balance is tight, but boundary sensitivity remains a separate concern. Confirm the static pressure boundaries at a second domain size before relying on this case for design decisions.

### Nozzle pressure and friction

The [triangular fine field](../benchmarks/verification/ka470/sensitivity/transition.bands) at 960 iterations gives +187.352 N pressure thrust and −0.347 N shear. The first fifth of the duct carries 175.99 N. The following values are the final integrated loads for each structured field. Axial bands are assigned by face center.

| Grid | Iterations | Duct pressure N | Shear N | Inlet 20% N | Total duct N | Nozzle y+ P95 | Mass imbalance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coarse | 960 | 188.279 | -0.456 | 178.329 | 187.823 | 0.316 | 0.01078% |
| Medium | 960 | 193.303 | -0.383 | 181.723 | 192.920 | 0.261 | 0.04131% |
| Fine | 960 | 190.908 | -0.285 | 179.426 | 190.622 | 0.200 | 0.00139% |
| Coarse | 1920 | 190.924 | -0.432 | 180.141 | 190.492 | 0.317 | 0.002773% |
| Medium | 1920 | 195.112 | -0.295 | 182.696 | 194.818 | 0.260 | 0.003516% |
| Fine | 1920 | 195.886 | -0.134 | 183.513 | 195.752 | 0.197 | 0.0003163% |

These Ka comparisons cover static conditions. The [previous J = 0.400 assessment](GRID_STUDY.md) used another mesh and remains separate.

## Reproduction

The [verification directory](../benchmarks/verification/) includes histories and small field records with case and data hashes. The new full Fluent fields remain in `%LOCALAPPDATA%\hullres\validation44` on the test machine. The offline package's 50 HDF5 files belong to the demos.

From the development checkout use the optional mesh packages specified in [tet_check.py](../tools/tet_check.py) and [refine_mesh.py](../tools/refine_mesh.py). Use a clean output location. The generators refuse to overwrite grids. Append `--check` to validate geometry without writing it.

```powershell
$qa = "$env:LOCALAPPDATA\hullres\validation44"
$py = "$env:LOCALAPPDATA\hullres\.venv\Scripts\python.exe"
foreach ($level in @("coarse","medium","fine")) {
    & $py tools/structured_blade.py $level
    & $py tools/refine_mesh.py "ka470-$level" --quad
    & $py tools/duct_mesh.py $level
}
```

The following examples acquire a Fluent license. For a clean run on the fine P grid, use all three speeds and inspect the saved first point before its same-point restart. The coarse and medium P grids use only `--j 1.1` with restart label `structured`. The triangular 19A control uses `k-$level` and stops at 960. New labels and an independent 440-iteration J = 0.500 calculation reproduce the interrupted case recovery.

```powershell
$level = "fine"
$P = "$qa\p-structured-$level"
$K = "$qa\duct-$level"
& $py tools/propeller_check.py p4119 solve $P --gpu --diagnostic-tet --independent --algebraic-transition --iterations 440 --light-load-iterations 720 --j 1.1 0.833 0.5 --label structured
& $py tools/propeller_check.py p4119 inspect $P --label structured
& $py tools/propeller_check.py p4119 inspect $P --label structured-J1100
& $py tools/propeller_check.py p4119 solve $P --gpu --diagnostic-tet --restart structured-J1100 --continue-point --iterations 1080 --j 1.1 --label transport
& $py tools/propeller_check.py p4119 inspect $P --label transport
& $py tools/propeller_check.py ka470 solve $K --gpu --diagnostic-tet --independent --algebraic-transition --iterations 960 --j 0 --label gridcheck
& $py tools/propeller_check.py ka470 inspect $K --label gridcheck
& $py tools/propeller_check.py ka470 solve $K --gpu --diagnostic-tet --restart gridcheck --continue-point --iterations 960 --j 0 --label extended
& $py tools/propeller_check.py ka470 inspect $K --label extended
```

To reproduce the separate J = 0.500 check on the fine grid, start with the clean independent run below. Preserve the original labels when repeating a study by choosing a new output folder.

```powershell
& $py tools/propeller_check.py p4119 solve $P --gpu --diagnostic-tet --independent --algebraic-transition --iterations 440 --j 0.5 --label heavy
& $py tools/propeller_check.py p4119 inspect $P --label heavy
& $py tools/propeller_check.py p4119 solve $P --gpu --diagnostic-tet --restart heavy --continue-point --iterations 280 --j 0.5 --label heavy720
& $py tools/propeller_check.py p4119 inspect $P --label heavy720
```

## Release disposition

P4119 high-advance prediction remains the principal blocker. A repeat of the same iteration extension is unlikely to address the remaining gap. The most informative next comparison is measured blade pressure or sectional wake data at matched Reynolds number, surface preparation and local inflow turbulence. Retain the current diameter, pitch and reference points unless independent experimental evidence supports a change. Resolve the low-quality transition cells and test the pressure distribution with independently refined wall and wake regions. A model trained on these acceptance points would require fresh holdout data.

Ka 4-70 now passes the requested pointwise static error test. A wider spacing range, domain sensitivity check and independent data for the same duct and rotor are still needed to establish uncertainty. Keep this case labeled diagnostic until those checks and a repeatable workstation test are complete.

Both Windows packages remain unsigned previews. The model-scale assessment applies only to the tested geometries, conditions and solver release. Live 2027 R1 operation is unverified.
