# Internal P4119 momentum diagnostics

At J = 1.100, the fine-grid blade thrust in the saved field is **4.4588 N below** the reference of 29.2925 N. The axial forces from the saved wall and boundary fields exceed the axial convective transport by only **0.00864 N**. This check gives little support to a simple axial force bookkeeping explanation for the thrust discrepancy. A biased pressure field could still conserve momentum.

The torque comparison has a larger unresolved difference. The angular momentum transported out of the fine mesh exceeds the applied moment in the evaluated terms by 0.20991 N m, about 8% of the blade plus hub input. Quantify the open-boundary diffusive fluxes and the iterative and spatial errors before using any difference as evidence of a physical mechanism. No correction has been applied to thrust, torque, efficiency, advance ratio or the 5% acceptance target.

## Evidence

The calculations use the last saved field at iteration 1,800 of each [structured blade run](STRUCTURED_VALIDATION.md). Qualification continues to average the last four load samples. The [archived surface terms](control-volume.json) identify each source by grid, history, case and data SHA-256. All figures below use three copies of one periodic sector. The axial direction is +X into the wake. The positive shaft direction is −X.

| Grid | Blade thrust N | Hub contribution N | External pressure N | Net axial convection N | Axial difference N |
|---|---:|---:|---:|---:|---:|
| Coarse | 23.8084 | −1.9971 | −21.6750 | 0.11164 | +0.02471 |
| Medium | 24.6013 | −1.8361 | −22.5476 | 0.16881 | +0.04880 |
| Fine | 24.8337 | −2.0038 | −22.6776 | 0.14368 | +0.00864 |

| Grid | Blade and hub torque N m | Net angular convection N m | Angular difference N m |
|---|---:|---:|---:|
| Coarse | 2.53627 | 5.13831 | −2.60205 |
| Medium | 2.59355 | 3.74644 | −1.15289 |
| Fine | 2.61483 | 2.82474 | −0.20991 |

## Interpretation and checks

- Multiply the inward face area vector by the stored pressure. Add the stored wall shear force exactly once. The integrated blade and hub forces and moments each agree with their separate final monitors. The hub belongs in the fluid momentum budget and is excluded from the blade-only experimental comparison.
- Sum the exterior pressure forces on the two axial planes, the outer slip surface and both periodic faces. The signed moment of any force **F** at the face center is z F_y − y F_z. The exterior pressure moment is below 4 × 10⁻¹² N m. A constant pressure cancels in axial force. The maximum torque sensitivity to a pressure offset is about 1.11 × 10⁻⁸ N m/Pa because warped faces use a single area-weighted center.
- Use the integrated outward mass flow `SV_FLUX` with the stored absolute velocity. Axial convection uses u and angular convection uses z v − y w. The axial difference is applied force minus convection. Replacing u by u − Uᵢₙ in the flux changes the reported axial balance by less than 0.00006 N. The corresponding continuity contribution is recorded separately.
- The periodic shadow has zero-filled flux in these files. Rotate the master centers by 120° about −X, establish one-to-one face pairing and check opposing normals, pressure, axial velocity and angular momentum per unit mass. Use the opposite master flux for each paired shadow. The maximum center mismatch across these meshes is below 4 × 10⁻¹² m. This check depends on the periodic assumption.
- The archive contains surface sums from nominally steady fields. It excludes unresolved diffusion on open boundaries and cannot separate solver residuals from spatial truncation or post-processing quadrature. No combined uncertainty estimate or convergence order is inferred from these three differences.

## Offline reproduction

From the development checkout run `python tools/control_volume.py` to verify the archive and review the signed differences. To reproduce the integrations on the workstation with the original field files, use the command below.

```powershell
python tools/control_volume.py --saved "$env:LOCALAPPDATA\hullres\validation44"
```

The original directory contains `p-structured-coarse`, `p-structured-medium` and `p-structured-fine`, each with `transport.json`, `transport.cas.h5` and `transport.dat.h5`. The command checks the checkpoint identities against [runs 09–11](../benchmarks/verification/p4119/) and compares the recomputed sums with the archived values. Add `--output` with a new JSON path to save the result. This workflow uses no solver license.

The most useful next measurement is a pressure-side and suction-side chordwise comparison at matched advance ratio, Reynolds number and surface condition. Retain independent points for checking any future change to the physical model.
