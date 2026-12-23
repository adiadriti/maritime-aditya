For 0.42, see [Propeller verification](PROPELLER_VALIDATION.md) and [P4119 panel results](P4119_BEM.md). The following baseline describes 0.41.

# Maritime Studio engineering evidence

## What the current results support

Use Studio to inspect geometry, calculate hydrostatics, explore alternatives and prepare cases for analysis. Before using an output to make a design decision, identify its source, operating condition, scale and assumptions. A green check applies to the displayed measure at that condition. Class approval, regulatory compliance and predictions for different vessels require separate evidence.

This review covers the Python calculations, API snapshots and report generation in this tree. The benchmark values below were **recomputed from existing result files**. No new CFD calculation, physical experiment or independent verification of the archived reference measurements forms part of this comparison. A successful solver installation check or a one-iteration case check would establish that the solver can run. Neither establishes numerical accuracy.

### Benchmark findings

The read-only entry point is `hullres.validation_suite.validation_results(root)`. It prefers individual case results and can read `benchmarks/validation_summary.json` when the original files are absent. The assessment recalculates each signed difference as 100 × (CFD − reference) / |reference|. Values are dimensionless here. Rounding in the archived coefficients can change the last digit relative to an original solver printout.

| Archive and comparison | Conditions and metrics | Largest absolute discrepancy | Studio screen |
| --- | --- | --- | --- |
| [Wigley hull](../benchmarks/wigley_fn0267_vof/post/resistance_results.json) | Fn 0.267, three resistance coefficients | Friction coefficient 0.003406 against 0.003489, −2.38% | PASS |
| [DTMB 4119 propeller](../benchmarks/dtmb_p4119_rans/p4119_validation_results.json) | J 0.500, 0.833 and 1.100, nine comparisons | Thrust coefficient 0.02438 against 0.03400 at J 1.100, −28.29% | FAIL |
| [Ka 4-70 with Kort 19A](../benchmarks/marin_ka470_kort19a_rans/ka470_19a_validation_results.json) | J 0.00 and 0.40, ten comparisons | Nozzle thrust coefficient 0.26242 against 0.21700 at bollard, +20.93% | FAIL |

Studio uses a local screening convention. Absolute errors up to 5% pass. Errors above 5% through 10% require review. Larger errors fail. Missing or ambiguous conditions and zero references prevent a pass. The most severe measured failure takes precedence over incomplete coverage. These thresholds have no regulatory standing. The [ITTC uncertainty procedure](https://www.ittc.info/media/11950/75-03-01-01.pdf) calls for separate evaluation of numerical and validation uncertainty. The archive does not establish those uncertainties for this comparison.

- Wigley total resistance differs by +0.34%. Its reference combines the ITTC-57 friction line with a stored residuary coefficient, so the three comparisons share inputs. The wave profile has a reported RMSE/L of about 0.00342 and the mid-aft crest has the wrong sign. Wave shape falls outside this resistance screen.
- DTMB 4119 thrust differs by −1.74% at J 0.833. At J 1.100, torque differs by −18.66% and efficiency by −11.84%. For small reference thrust, inspect absolute differences as well as percentages. Repeat the lightly loaded point before extending the design range.
- The ducted case gives +4.24% total thrust at bollard despite a rotor error of −8.60% and a nozzle error of +20.93%. Separate rotor and duct forces in the verification plan. Check definitions of force integration surfaces and thrust sign before adjusting turbulence or grid settings. Bollard figure of merit and transit efficiency represent different quantities.

The [local HTML report](../benchmarks/validation_report.html) and [PDF report](../benchmarks/validation_report.pdf) contain all 22 comparisons. Reference names are supplied by the archive. Recover the original measurement tables, uncertainty estimates, facility corrections and model geometry before treating them as independently authenticated data.

## Six-stage review

### 1. Hull, loading and stability

The mesh path supports displacement and waterplane integration, initial metacentric heights and righting arms from inclined buoyancy. The loading schedule in [stability.py](../hullres/stability.py) uses positive masses in tonnes, distances in metres and transverse free-surface moments in tonne-metres, all at the **current model scale**. It needs every weight including lightship.

```yaml
stability:
  loading_items:
    - {name: Lightship, mass_t: 6.0, kg_m: 1.0, lcg_m: 1.0}
    - {name: Liquid, mass_t: 4.0, kg_m: 2.0, lcg_m: -1.5, free_surface_moment_tm: 2.0}
```

In the Hull inspector, open the loading section and choose Direct CG or Weight schedule. Review the total, then select Apply loading. The fixed-trim preview integrates the closed hull at constant displacement when KG and a matching loading condition are available.

For this arithmetic example, displacement is 10 t, KG is 1.4 m and LCG is 0 m. The initial transverse GM reduction is 2 t·m / 10 t = 0.2 m. LCG is positive forward of midships and TCG positive to starboard. Alternatively supply `stability.free_surface_moment_tm` once for the vessel. A supplied complete schedule determines the centres. Specifying both an aggregate and individual nonzero moments raises an error.

The correction leaves the physical moment reference unchanged. Large-angle GZ currently applies a constant virtual rise of G. A schedule differing from the displaced mass by more than 0.5% triggers a warning and withholds the criteria assessment. That tolerance is a software consistency check. The program does not find a new draft from the weight schedule. Without KG the stability calculation can report KN and withholds GM and GZ. A submerged body needs the actual relative positions of buoyancy and gravity.

**Next evidence.** Check a closed box and an independent lines plan over multiple drafts, trims and heel angles. Include negative GM, nonzero TCG and off-centre tanks. Add tank geometry, liquid transfer at heel, downflooding openings and a coupled displacement/trim solution. Evaluate applicable weather and damage cases separately. Consult the [IMO 2008 Intact Stability Code](https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.267%2885%29.pdf) and [MCA stability guidance on free surfaces](https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/1151745/MSIS43_Intact_Stability_R05.23.pdf#page=103).

### 2. Resistance, attitude and wake

Holtrop–Mennen provides a fast reference. The commercial calculation bounds some geometric inputs, which can change the effective hull represented by that estimate. Its reference is a regression, with no observed peer fleet behind it. The CFD workflow can provide hull forces, attitude and wake samples. Small total-drag error alone leaves local pressure and stern inflow uncertain.

**Next evidence.** Compare a fixed-attitude free-surface RANS run against free sinkage and trim at the same conditions. Use double-body calculations to study viscous contributions where appropriate. Keep water properties, reference area and symmetry consistent. For each selected speed, save force histories, averaging intervals, integrated mass balance, near-wall distributions and wake components at the physical propeller plane. Run systematic spatial and temporal refinement studies with independent stopping checks. Match resistance, sinkage, trim and wake profiles to independent towing-tank data. The [ITTC resistance CFD guidelines](https://www.ittc.info/media/11960/75-03-02-04.pdf) and [performance prediction method](https://ittc.info/media/11796/75-02-03-014.pdf) provide starting procedures.

### 3. Propulsor design and customer rating

Design explores alternatives. [Customer rating](../hullres/blade/client_propeller.py) evaluates a supplied geometry with a prescribed shaft speed or seeks shaft speed for a per-shaft thrust target. A measured open-water curve supplies integral performance within its domain. It cannot uniquely reconstruct blade sections, stress, cavitation or radiated noise. Preserve imported offsets, geometry changes, shaft count and the source of every coefficient. A customer comparison assumes comparable operating conditions. An unavailable B-series reference, pressure pulse, erosion indicator or safety factor remains unreported.

**Next evidence.** Freeze a known rotor and compare measured and computed thrust and torque at equal J, Reynolds number and immersion. Repeat for a second rotor outside the development set. Use rotating-frame RANS for mean performance and a time-resolved sliding mesh for periodic loading where appropriate. Check sectional pressures and nozzle clearance separately. Validate structural stresses against independent load and support cases with mesh refinement. Correlate pressure pulses and noise with separate measurements. Relevant procedures include [ITTC open-water testing](https://www.ittc.info/media/11808/75-02-03-021.pdf) and [model-scale pressure fluctuations](https://ittc.info/media/11818/75-02-03-033.pdf).

### 4. Coupled self-propulsion and power

The design spiral can revisit the propeller after changes in wake and thrust demand. Treat a converged design iteration as an internal balance. Check whether the final run used an estimated inflow, a disk or resolved blades. A settled thrust residual does not test the correctness of wake fraction, thrust deduction, relative rotative efficiency or engine limits. At zero vessel speed, fuel per nautical mile is undefined.

**Next evidence.** Assemble a matched resistance, open-water and self-propulsion triplet. Compare shaft RPM, power, thrust, torque, thrust deduction and effective wake against an independent self-propulsion test. Compare an actuator-disk result with resolved propeller flow at the same operating point. Preserve hull, shaft and propeller reference frames, model scale, the friction correction and all sign conventions. Re-rate fixed geometry without changing it before comparing a redesigned candidate. See [ITTC self-propulsion CFD guidance](https://ittc.info/media/11964/75-03-03-01.pdf).

### 5. Maneuvering and seakeeping

[Fossen dynamics](../hullres/fossen.py) separates a speed-sweep fit, a speed study, a single-point anchor on a regression curve and empirical fallback. Three distinct positive speeds are required for a multi-speed fit. CFD support for surge does not validate the remaining derivatives. The dynamics preview records assumed KG when needed and stops when linear response lacks positive restoring stiffness. Its roll polynomial is approximate.

[Seakeeping](../hullres/seakeeping.py) reports the effective frequency-domain close-fit strip method separately from the requested solver. The Cummins kernel is a diagnostic preview. A selected Capytaine or nonlinear time-domain option does not execute that solver. Heading envelopes depend on the specified sea state, response assumptions and chosen limits. They cannot establish safe operational or flight-deck limits by themselves.

**Next evidence.** Fit captive maneuvering data, retain independent turning circles, zig-zags and stopping runs for prediction, and compare full time histories. Check directional motion response, roll decay, accelerations and encounter frequencies against wave-basin data. A candidate higher-fidelity path uses [Capytaine radiation and diffraction problems](https://capytaine.org/v2.1/user_manual/problem_setup.html) within their documented assumptions, followed by a separately verified time-domain radiation-memory model. Compare methods in overlapping regimes before selecting one. Follow [ITTC maneuvering model validation](https://www.ittc.info/media/11868/75-02-06-03.pdf) and [seakeeping experiments](https://www.ittc.info/media/11888/75-02-07-021.pdf).

### 6. Reports, mission assumptions and release

The commercial service estimate assumes constant brake power, specific fuel consumption, operating days and fuel carbon factor. CPP operating modes and autopilot tracks answer different engineering questions. A reference duty profile is insufficient to establish the annual fuel use of a particular ship. The [commercial assessment](../hullres_api/commercial_benchmarks.py) leaves EEDI and CII unassessed. The [IMO CII calculation guidance](https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MEPCDocuments/MEPC.352%2878%29.pdf) uses annual operating data. Applicability, reporting year, ship type, fuel factors, capacity, distance and applicable corrections need review before assigning a rating.

The [unified report](../hullres_api/unified_report.py) reproduces the point comparisons and distinguishes reported checks from missing evidence. Older exported project dossiers can retain historical claims. Regenerate them before review. Preserve the input snapshot, software build, active geometry and loading, solver settings, result provenance and supporting files alongside the report.

**Next evidence.** Add a route and duty-cycle model with per-leg time, loading, sea state, engine maps, hotel loads and fuel type. Compare predictions with independent operating logs. Reconcile every reported number against machine-readable results and run missing-data, stale-result and unit-conversion tests for each export format.

## Verification performed for this assessment

The following focused checks passed in the local Python environment. They cover software behavior and selected analytical relationships. They do not constitute a complete regression run or a vessel validation campaign.

| Checks | What they exercised |
| --- | --- |
| [14 new evidence tests](../tests/test_assessment_evidence.py) | Archive scoring, missing data, schedule arithmetic, CG preservation, commercial estimates, source isolation in surge fitting, effective solver identity, cache invalidation and stress-limit rendering |
| [10 stability and view tests](../tests/test_stability_views.py) | Analytical box relationships, GZ, moments and rendering from local fixtures |
| Five selected cases from [naval architecture](../tests/test_naval_arch_propulsion_upgrades.py), [hydrostatics](../tests/test_swarm_hydro_cfd_audit.py), [submerged hulls](../tests/test_swarm_universal_hull_regimes.py) and [dynamics](../tests/test_swarm_dynamics_seakeep_audit.py) | Free trim, downflooding and negative GZ, submerged pendulum stability, long-wave response, kernel and force hooks |
| One [commercial regression test](../tests/test_swarm_closed_loop_autopilot_api.py) | Preserves failing and zero noise margins and failing structural safety factors |
| Report smoke check | Generated unified HTML and PDF from a local Studio session. Compiled the three archived result files in an isolated directory and confirmed no project archives were rewritten. |

For the first release review, prioritize the DTMB off-design error, the ducted thrust split and the Wigley wave-profile discrepancy. Follow with independent coupled power and maneuvering trials. Record acceptable error and uncertainty for each intended use **before** fitting coefficients. Keep calibration cases separate from the cases used to judge prediction quality.
