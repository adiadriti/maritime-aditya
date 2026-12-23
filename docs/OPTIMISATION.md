# Phase 5 · Design exploration and blade search

## Choosing a study

Use Design Explorer to compare screening calculations. Set the range of both inputs, a budget and any limits on the second response. A minimum thrust is particularly important when comparing torque or power at different operating points. Without a duty constraint, low-load candidates can look attractive simply because they do less work.

| Study | Inputs | Ranking objective | Secondary response |
| --- | --- | --- | --- |
| Resistance | Speed and draft | Minimise total resistance | Displacement in tonnes |
| Hull form | Length and beam factors | Minimise effective power | Transverse metacentre height in metres |
| Propeller design | Pitch and area ratios | Maximise open-water efficiency | Thrust coefficient KT |
| Propeller rating | Advance speed and rpm | Minimise torque | Thrust in newtons |
| Coupling | Wake fraction and thrust deduction | Minimise delivered power | Shaft rpm |
| Waves | Significant height and peak period | Minimise surface elevation RMS | Zero-crossing period in seconds |

The hull form transformation preserves submerged volume about the active waterplane. Design uses the specified systematic series and advance coefficient. Rating and coupling can use a project open-water curve. Coupling solves the thrust balance per screw. These calculations run on a project snapshot without launching CFD. Wave, speed and operating-condition sweeps describe scenarios. Their ranking alone cannot determine a desirable sea state or vessel design.

### Running and reproducing an experiment

`POST /api/studio/explore` accepts an experiment. The following example screens propeller designs above a minimum KT.

```json
{
  "kind": "design",
  "method": "adaptive",
  "lower": [0.8, 0.5],
  "upper": [1.2, 0.9],
  "budget": 60,
  "seed": 18,
  "secondary_min": 0.16,
  "settings": {"advance": 0.65, "blades": 4}
}
```

Both `secondary_min` and `secondary_max` are optional and inclusive, in the units above. The minimum cannot exceed the maximum. Budgets range from 8 to 128, with a 32-point maximum for resistance and hull form. Factorial and Sobol designs round down to a complete grid or power of two. Morris and paired sensitivity runs use complete groups.

Adaptive sampling starts with a seeded Latin hypercube containing two thirds of the budget, rounded down with at least six initial points. Each remaining evaluation is selected from 512 seeded candidates in normalised coordinates. Candidates within 0.025 of an existing site are removed. A Matérn 5/2 Gaussian process estimates expected improvement in the primary objective. A separate GP estimates the probability of satisfying the secondary limits. The product assumes independent predictive errors. If improvement is negligible, the search favours separated sites and, where supported, greater feasibility. The stored acquisition reason records which rule selected each point.

The report retains failed trials and physics validity warnings. These rows cannot be recommended, contribute to a Pareto front or train an interpolation model. A valid row outside the secondary limits can still help model the boundary. `advice.best_index` is a zero-based reference to the best eligible observation, or null. `advice.next` is an unevaluated location. Neither a proposal nor a prediction changes the project.

Use `GET /api/studio/studies/{name}` to reopen a study and `GET /api/studio/studies/{name}/prediction?a=1&b=0.7` to interpolate its primary response. The archive filename incorporates a content digest. The fingerprint identifies the project inputs, including the hull and curve where used. A saved study describes that snapshot even after the project changes.

### Interpreting model checks

- Fit, calibration and holdout roles are assigned to initial sites before acquisition. Adaptive observations join the fit set. Neither holdout nor calibration responses guide acquisition. All eligible observations can be ranked after the experiment.
- At least ten initial sites are needed to reserve the larger of three or one fifth of the initial sample for holdout. Morris and paired sensitivity runs report sensitivity indices instead of fitting a prediction model.
- At least 30 initial sites, or 45 total adaptive evaluations, reserve a separate calibration sample of at least nine points. For each, the absolute prediction error is divided by the posterior standard deviation with a numerical floor. The interval half-width multiplies local standard deviation by the larger of 1.64485 and the ordered score at one-based rank `ceil(0.90 × (n_cal + 1))`. Smaller studies use the nominal Gaussian interval.
- Reported coverage is the observed fraction of held-out **screening calculations** inside these intervals. Space-filling and adaptive samples are dependent. Empirical coverage gives no guarantee for future points, another hull or physical measurements.
- Prediction uses only the original fit rows. It is disabled for incomplete or warned studies, missing split records, constant responses and holdout RMSE above 10% of the fit response range. Queries must stay inside the convex hull of the fit set. A local half-width above 1.64485 times 10% of the fit range also blocks prediction. These are screening heuristics, separate from the benchmark qualification target.

## Multi-fidelity blade synthesis

The search is limited to open fixed-pitch propellers in transit without energy-saving devices. Disable automatic architecture selection and automatic MRF. Desktop synthesis bounds the Sobol sample count to 4–64 (default 28), uses four initial paired evaluations and allows 1–8 additional paired evaluations (default 8). The BEM count includes the baseline, Sobol budget and one additional BEM calculation per infill. Automatic transfer to self-propulsion and subsequent automatic cavitation mitigation are disabled for this search.

The combined model uses autoregressive co-kriging on paired blade parameters. Separate surrogates estimate delivered power, pressure pulse and cavitation. The acquisition function combines power improvement with the estimated probabilities of satisfying the pulse and cavitation limits. If no feasible incumbent exists, feasibility takes priority. A depleted acquisition score triggers exploration at a distinct site. Selection requires an evaluated candidate with thrust error at most 3%, the requested pressure and cavitation limits, geometry limits and passing scantlings. An empty feasible set stops the search.

| Source | What was evaluated |
| --- | --- |
| Offline viscous BEM estimate | An empirical correction to BEM, with a bounded pitch correction. Any residual thrust error after the bounded correction remains visible. This is the default. |
| Live Fluent MRF | A separate full-rotor, single-phase open-water solve at each paired site. Pulse and cavitation remain quasi-steady estimates. |
| External callback | An explicit Python extension for externally supplied or synthetic responses. Its provenance must be established separately. |

A desktop live launch requires `opt_mode="multifidelity_cokriging"` and `mf_hf_mode="live_fluent"` in the current request plus explicit confirmation on that launch. The query flag `confirm_live_mf` is never read from project data. Programmatic synthesis requires a separate runtime `live_mf_config`. A saved specification alone cannot authorise a solver launch.

Live execution uses the requested Fluent version and compares the advance ratio to the disk-mean wake. Each trial has a unique directory. A failed or ineligible solve stops the study. The checks require explicit convergence, calibration eligibility, physically plausible loads and consistency between thrust, torque, KT, 10KQ, efficiency and power. The report records SHA-256 digests of the rotor STEP and solver JSON. Delivered power includes the specified relative rotative efficiency.

The initial paired evaluations have no forecast. Every infill stores the prior power forecast and nominal 90% interval before evaluation. Forecast RMSE and coverage describe only these adaptively selected sites. Conditional leave-one-out statistics reuse fitted parameters. Neither measure establishes independent CFD accuracy. A reported power change compares two observations at the primary duty. Verify the final geometry and operating envelope independently before use.

### Offline checks

Run `python -m pytest tests/test_optimisation.py tests/test_studio_exploration.py` with the project environment. These tests exercise split isolation, calibration ranks, eligibility, the study archive, one-shot authorization, failure handling, load identities, bounded pitch and sequential forecasts. The live CFD boundary uses test doubles. The numerical co-kriging benchmarks in `tests/blade/test_bd14_multifidelity_cokriging.py` can also be run offline. Only a separately authorised live study can demonstrate solver compatibility and measured throughput.
