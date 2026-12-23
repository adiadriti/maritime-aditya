# P4119 grid study and Ka 4-70 bollard investigation

**Release decision · Engineering preview.** Use the diagnostic cases to assess model sensitivity. An error above 5% requires review and above 10% fails the comparison. These are existing Studio screens. They cannot establish a contractual prediction uncertainty. No coefficient was rescaled to agree with a measured curve. The [0.42 history](PROPELLER_VALIDATION.md) retains every earlier comparison.

## How to read the results

Open the [complete report](../benchmarks/validation_report.pdf) or the [offline tables](../benchmarks/validation_report.html). The [numeric record](../benchmarks/validation_summary.json) separates the original assessment from its reference audit, reruns and refinement study. Each numbered run consists of a JSON monitor history and a matching `.walls` file under `benchmarks/verification`. The latter gives SHA-256 hashes of the history, grid and Fluent files. For independently initialized cases, `earlier_points` contains the other field checks. Full-annulus loads represent all blades on the model propeller. No extrapolation to ship scale is made.

- For each point, average the last four **dimensional** monitor samples, 20 solver iterations apart, before forming the ratios. The one-percent screen tests the maximum peak-to-peak range of thrust or torque divided by the absolute mean, including nozzle thrust on Ka. The peak of six residuals across the same samples must be below 0.001. Those tests can miss slow drift.
- Divide axial thrust by ρn²D⁴ and torque by ρn²D⁵, with shaft rate n in revolutions per second. Display torque as 10KQ. Blade thrust excludes the hub. Ka total thrust adds the stationary nozzle. At zero tow speed the useful open-water efficiency is zero. The static merit coefficient reported separately is (KT/π)^(3/2) / (2 KQ).
- Every new sector field has an independent force check. Sum the signed pressure and shear contributions on each wet face, integrate the blade moment about the shaft and compare to Fluent's **last** monitor. Expand once by the number of sectors. The wall and flux checks concern that saved iteration. They need not equal the four-sample averages.
- The matched solves used Windows Fluent 2026 R1, native GPU, double precision, single rotating frame, absolute velocity formulation, steady SST, coupled pressure and velocity, second-order pressure and second-order upwind momentum, k and ω. Water density is 998.2 kg/m³, dynamic viscosity 0.001003 Pa s. The numerical investigation concerns these settings. Live compatibility with Fluent 2027 R1 remains unverified.

## DTMB P4119

The [workshop measurements](https://www.nmri.go.jp/service/repository_data/PNM19150001-00.pdf#page=69) give KT = 0.034, 10KQ = 0.106 at J = 1.100. The printed efficiency 0.575 differs from 0.56155 obtained from those rounded coefficients. These are separate quantities in the evidence. See the [geometry audit](P4119_PHYSICS.md) and [independent steady panel refinement](P4119_BEM.md).

The three grids represent 120° of the 0.3048 m rotor at 10 rev/s. The domain extends from −4D to +8D and to 5D radially. Both meridians have matching topology. Each grid re-evaluates the blade offsets, including the 0.50834 mm trailing edge at 0.7R. All three grids have a nominal 128 µm prism stack. The same 360-iteration protocol started each speed from its own absolute inlet field. The two older full-annulus runs use different discretizations and are excluded from the fitted order.

| Grid | Sector cells | Blade faces | Layers | First layer | Effective h |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coarse | 270,581 | 7,809 | 13 | 2.54 µm | 32.031 mm |
| Medium | 513,239 | 12,179 | 17 | 2.02 µm | 25.877 mm |
| Fine | 947,166 | 18,827 | 21 | 1.62 µm | 21.097 mm |

The spacing h is the cube root of total fluid volume divided by cell count. It is a whole-domain measure, unrelated to the first layer height. Ratios of 1.238 and 1.227 are modest. Following the [ITTC verification framework](https://www.ittc.info/media/11950/75-03-01-01.pdf) and [numerical-accuracy reporting procedure](https://www.asme.org/wwwasmeorg/media/resourcefiles/shop/journals/jfenumaccuracy.pdf), the code fits a constant plus A·h^p using the actual unequal ratios. The nominal fine-grid convergence index uses 1.25 times the relative Richardson correction. Studio withholds the index for reversing, growing or unresolved changes, a missed iteration screen, or apparent order above the nominal second order. Formal fits, where calculable, remain in the JSON for review. The summed absolute ranges at adjacent grids are a screening heuristic for noise. They are not a statistical uncertainty estimate.

| J | Quantity | Coarse | Medium | Fine | Reference | Fine error | Grid check |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0.500 | KT | 0.279146 | 0.284358 | 0.286258 | 0.285 | +0.44% | High apparent order, p = 4.61 |
| 0.500 | 10KQ | 0.458787 | 0.463139 | 0.466301 | 0.477 | -2.24% | GCI 2.74%, p = 1.32 |
| 0.500 | η₀ | 0.484184 | 0.488590 | 0.488519 | 0.489 | -0.10% | Oscillatory |
| 0.833 | KT | 0.137522 | 0.142427 | 0.143028 | 0.146 | -2.04% | Within load variation |
| 0.833 | 10KQ | 0.267256 | 0.274258 | 0.275870 | 0.280 | -1.47% | High apparent order, p = 6.79 |
| 0.833 | η₀ | 0.682196 | 0.688491 | 0.687355 | 0.692 | -0.67% | Oscillatory |
| 1.100 | KT | 0.017133 | 0.022639 | 0.023162 | 0.034 | -31.88% | High apparent order, p = 10.98 |
| 1.100 | 10KQ | 0.080136 | 0.087637 | 0.088716 | 0.106 | -16.31% | High apparent order, p = 9.02 |
| 1.100 | η₀ | 0.374288 | 0.452259 | 0.457079 | 0.575 | -20.51% | High apparent order, p = 13.01 |

At J = 1.100 the last-four thrust spans were 7.79%, 1.10% and 0.43% respectively. The small change from medium to fine yields a fitted order near 11. Because the first two loads still drift and the order exceeds two, the corresponding nominal grid index cannot be used to claim a sub-percent uncertainty. The fine thrust is 31.88% below the experiment. Neither a corrected target nor a fitted multiplier has been applied.

The saved fields distinguish numerical load loss from a reporting error. Inlet flow gives the requested J to roundoff. Independently integrated thrust and torque agree with all nine final monitors to within 0.000001 N and 0.000001 N m. The final blade pressure contributions at J = 1.100 are 18.05, 22.46 and 22.95 N respectively. Viscous contributions are −2.94, −2.96 and −3.02 N. At this operating point pressure accounts for most of the change, while friction opposes thrust on each grid. The maximum blade y+ on these three fields decreases from 2.09 to 1.86 and 1.43. A low y+ says little about the spacing jump past the last prism.

### Light-load controls

The following cases isolate additional numerical changes at J = 1.100 using the same medium-grid first layer and 360-iteration settings. The tetrahedral core is regenerated when a boundary changes, so differences also include local changes in its connectivity. These are separate, single-speed diagnostics. See the [monitor histories and field checks](../benchmarks/verification/p4119/sensitivity/).

| Variant | Sector cells | KT | KT error | 10KQ | η₀ | Load span | Residual peak | Final pressure | Final shear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium baseline | 513,239 | 0.022639 | -33.41% | 0.087637 | 0.452259 | 1.103% | 0.000436 | 22.458 N | -2.957 N |
| Centered outer faces | 525,248 | 0.020503 | -39.70% | 0.085280 | 0.420898 | 0.922% | 0.000574 | 20.700 N | -2.961 N |
| Deeper prisms | 700,032 | 0.016822 | -50.52% | 0.088597 | 0.332406 | 3.087% | 0.000343 | 18.789 N | -4.482 N |
| Finer nose and deeper prisms | 786,094 | 0.017179 | -49.47% | 0.087660 | 0.343091 | 0.841% | 0.000119 | 19.285 N | -4.480 N |
| Algebraic transition on the same mesh | 786,094 | 0.022470 | -33.91% | 0.084870 | 0.463518 | 3.117% | 0.000204 | 22.896 N | -3.182 N |

Centering the outer faces reduces the maximum normal component of grid motion from 0.655 m/s to below 5 × 10⁻⁹ m/s. The outer pressure range falls from about 96.5 kPa to 29 Pa. The computed KT falls, showing that removing the spurious outer pressure variation does not close the experimental gap.

The next case increases nominal prism depth from 0.128 to 1.8 mm, tapering to 0.5 mm at the hub. The median ratio of tet-centroid to prism-centroid distances from their interface drops from 52.1 to 3.30. More friction opposes thrust, and the 3.09% monitor range exceeds the screen. The last geometry resolves the leading edge with added spanwise stations and approximately 30° maximum central turn through 99.63% radius. The two tip stations relax to about 90° and 150° where the chord collapses, avoiding folded prisms. There are still 231 cells below 0.01 in the geometric cosine check. That measure differs from Fluent orthogonal quality. The improved nose reduces load drift but fails to recover the experimental thrust.

Fluent read back `gamma-algebraic` with the default correlation and automatically enabled Kato–Launder production. That [transition option](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/flu_ug/flu_ug_int_trans_setup.html) is [supported with native GPU SST](https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/flu_ug/flu_ug_sec_gpu_solver_supported_features.html). At the same 1% inlet turbulence intensity and viscosity ratio 1, the combined change increases pressure thrust and reduces opposing friction. The result remains 33.91% low with 3.12% load variation. It is not admissible as a replacement for the baseline.

The field and monitor checks agree on sector scaling, advance speed, load sign and the pressure contribution. The large mismatch survives all four controlled variants. The steady boundary element study approaches from the opposite direction at high resolution, about 6.6% high on thrust with evidence of cancellation. There is no validated correction across loadings. Before qualification, resolve the remaining leading-edge and tip cell quality problems with a related grid family, extend any unsettled points and compare section pressures and wake velocities against measurements under matched surface preparation and turbulence conditions. A numerical fit to the same three target points cannot serve as independent verification.

## Ka 4-70 in nozzle 19A

The geometry and assumptions are in the [19A construction record](NOZZLE_19A.md). The [Oosterveld series](https://repository.tudelft.nl/file/File_cbc42650-631d-40f7-aa29-89a0674e4059?preview=1#page=32) is an experimental regression. Rotor thrust in that comparison is total minus nozzle. It is not a separately measured third thrust for this exact CAD model.

- The earlier cold run had KT_nozzle = 0.24527 at its last iteration and a 0.293% mass imbalance. Rerun 4 continued the same case with a radial ambient pressure opening for 400 iterations. Its mean nozzle coefficient was 0.24463, still about 9.0% low. The triangular radial facets showed large opposing moving-frame mass fluxes. That isolated sensitivity test lacks a towing point. The comparison records the missing point.
- Rerun 5 used a new 90° periodic duct sector with 1,209,269 cells, a 0.24 m rotor at 15 rev/s, 1 mm nominal tip clearance, a stationary rounded nozzle and an outer radius of 7.5D. The inlet is at −10D, the outlet at +15D. Both sides of the gap have 19 layers, 2.10 µm first height and 340 µm total depth. Mesh faceting leaves a calculated minimum gap of 0.99586 mm before the prism stacks. Centered quadrilaterals reduce the peak geometric frame velocity through the outer facets to 2.75 × 10⁻⁹ m/s. The outer boundary is symmetry.
- Towing started with 1.44 m/s. Bollard started independently from rest using zero gauge total inlet pressure and zero gauge static outlet pressure. The nozzle is stationary in absolute coordinates. The static initialization discards the earlier towing current.
- At iteration 960, net mass imbalance is 0.0278% versus 0.293% previously. The mean inlet speed of 0.00369 m/s is consistent with a small induced flow. There is still localized reverse flow on 123 of 570 inlet faces and 39 of 570 outlet faces. The last four samples span 0.479% and have peak residual 0.000401. The final nozzle pressure force is +184.061 N, shear is −0.453 N and the sum is 183.608 N, matching Fluent to within 0.000001 N. The discrepancy is in pressure loading. A different sign convention for friction cannot close it.

| Bollard quantity | Series | Computed mean | Error | Screen |
| --- | ---: | ---: | ---: | --- |
| Rotor KT | 0.256860 | 0.260358 | +1.36% | Pass |
| Nozzle KT | 0.268818 | 0.246557 | −8.28% | Review |
| Total KT | 0.525678 | 0.506915 | −3.57% | Pass |
| 10KQ | 0.442440 | 0.455594 | +2.97% | Pass |
| Static merit | 0.773518 | 0.711327 | −8.04% | Review |

Both nozzle thrust and merit remain outside the 5% screen. Total thrust alone hides an imbalance in the rotor and nozzle shares. A second related duct grid and independent pressure stations on the exact model are needed to distinguish duct shape, clearance-flow resolution and model-form effects. The change from the full-annulus calculation also includes domain and discretization changes, so improvement cannot be attributed to the rounded edge alone.

At J = 0.400 the first 360 iterations left a 22.88% load range despite a residual peak below 0.001. Rerun 6 continued that exact towing field for 320 additional iterations. It met the pre-existing five-block early-stop rule without using experimental error as a stopping criterion. The last four samples span 0.387% with peak residual 0.000538. The linked comparison uses only the verified cold static result of Rerun 5 and the extended towing history of Rerun 6. It refuses pairing if the parent checksum, solver counters, grid, model or numerical settings differ.

| Towing quantity | Series | Computed mean | Error |
| --- | ---: | ---: | ---: |
| Rotor KT | 0.219850 | 0.212851 | −3.18% |
| Nozzle KT | 0.086971 | 0.084912 | −2.37% |
| Total KT | 0.306821 | 0.297764 | −2.95% |
| 10KQ | 0.384415 | 0.390204 | +1.51% |
| η₀ | 0.508118 | 0.485803 | −4.39% |

### Bollard transition check

A separate [cold-start run](../benchmarks/verification/ka470/sensitivity/k-transition.json) kept the same mesh, zero tow speed, operating conditions and 960 iterations. As for P4119, the only requested model change was algebraic transition. Fluent enabled Kato–Launder production with it. The [final wall audit](../benchmarks/verification/ka470/sensitivity/k-transition.walls) gives 187.35 N pressure and −0.35 N shear on the nozzle, 0.0206% mass imbalance and blade y+ no higher than 1.65. The monitor span was 0.589%, and residual peak was 0.000595.

| Quantity | Baseline SST error | Algebraic transition | Transition error |
| --- | ---: | ---: | ---: |
| Rotor KT | +1.36% | 0.265266 | +3.27% |
| Nozzle KT | −8.28% | 0.251044 | −6.61% |
| Total KT | −3.57% | 0.516310 | −1.78% |
| 10KQ | +2.97% | 0.447964 | +1.25% |
| Static merit | −8.04% | 0.743650 | −3.86% |

Nozzle error falls by 1.67 percentage points. Rotor error increases. At zero advance the inlet turbulence specification and surface transition state remain assumptions. There is no independent towing check for this closure. Keep this case as a single-point model comparison. The published two-speed assessment remains the matched SST result.

### Release boundary

The present evidence does not establish production accuracy for light-load P4119 or Ka nozzle thrust at bollard. Do not use these cases as approved calibration data for optimization or machine learning. To qualify either regime, obtain matching experimental conditions and uncertainty, resolve the remaining grid sensitivity on a related family and test any proposed model across independent loading points. The Windows preview remains unsigned. Only Fluent 2026 R1 was run.

## Reproduce the checks

Use the development environment in a fresh validation directory. The standalone meshing tools need the isolated optional binary wheels described in `tools/tet_check.py` and `tools/refine_mesh.py`. The packaged offline demo does not include these optional meshing wheels or a Fluent license. The mesher refuses to overwrite grids. Verify filenames in the receipt before a solve. Large case/data files stay under the current Windows account, outside the application folder.

```powershell
$py = "$env:LOCALAPPDATA\hullres\.venv\Scripts\python.exe"
$base = "$env:LOCALAPPDATA\hullres\validation43"
foreach ($level in "coarse","medium","fine") {
    & $py tools/refine_mesh.py $level
    & $py tools/propeller_check.py p4119 solve "$base\p-$level" --gpu --diagnostic-tet --independent --iterations 360 --j 1.1 0.833 0.5 --label gridcheck
    & $py tools/propeller_check.py p4119 inspect "$base\p-$level" --label gridcheck
}
foreach ($level in "medium","layer","le") {
    & $py tools/refine_mesh.py $level --quad
    & $py tools/propeller_check.py p4119 solve "$base\p-$level-quad" --gpu --diagnostic-tet --independent --iterations 360 --j 1.1 --label probe
    & $py tools/propeller_check.py p4119 inspect "$base\p-$level-quad" --label probe
}
& $py tools/propeller_check.py p4119 solve "$base\p-le-quad" --gpu --diagnostic-tet --independent --iterations 360 --j 1.1 --algebraic-transition --label transition
& $py tools/propeller_check.py p4119 inspect "$base\p-le-quad" --label transition
& $py tools/refine_mesh.py ka470-deep --quad
$duct = "$base\k-deep-quad"
& $py tools/propeller_check.py ka470 solve $duct --gpu --diagnostic-tet --independent --iterations 360 --bollard-iterations 960 --j 0.4 0 --label refined
& $py tools/propeller_check.py ka470 inspect $duct --label refined
& $py tools/propeller_check.py ka470 inspect $duct --label refined-J0400
& $py tools/propeller_check.py ka470 solve $duct --gpu --diagnostic-tet --restart refined-J0400 --continue-point --until-steady --iterations 960 --j 0.4 --label towing
& $py tools/propeller_check.py ka470 inspect $duct --label towing
& $py tools/propeller_check.py ka470 solve $duct --gpu --diagnostic-tet --independent --iterations 960 --j 0 --algebraic-transition --label transition
& $py tools/propeller_check.py ka470 inspect $duct --label transition
```
