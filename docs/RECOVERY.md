# Recovering a Studio resistance solve

## After an interruption

1. Open the saved project in its original run folder. Open **Jobs** below the viewport and choose **Check recovery**. Studio checks the files without starting Fluent.
2. Check the job, status, checkpoint kind, timestamp and iteration. A checkpoint proves that Studio could read a saved field and verify its identity. Convergence and engineering accuracy require a separate review.
3. Enter **additional** iterations, from 1 to 100,000. For example, adding 200 iterations to a checkpoint at 500 requests a solve through iteration 700. The configured convergence and stop policies still apply.
4. Confirm the continuation only when ready to use a Fluent license and compute resources. Studio runs the setup checks, reads a private copy, advances the existing solution and updates the current resistance post-processing results. The original saved case and data remain separate. Regenerate any formal reports for the new result.

Studio never starts a continuation automatically on reopen. If another Studio process is running a job in that workspace, wait for it to finish. After a crash, check for an orphaned solver or occupied license before starting again. This feature does not terminate detached processes.

## Coverage and storage

- The direct **steady towed-hull** solver in Studio writes restartable fields. A passive propeller sampling plane with model `none` is supported. Powered disk and MRF solves have separate continuation controls and loop state. Transient motion, sweep points, mesh sequences, refinement studies, queue entries, offline demos and legacy command-line saves do not become verified resistance checkpoints.
- The journal records the latest direct Studio pipeline that can replace the solution or its inputs. A new such job supersedes the previous selection. Planning runs leave the selection alone. A stopped job with discard cannot offer that job's field.
- `solver.autosave_every` sets the supplemental checkpoint interval, default 500 iterations. Studio writes at the next completed solver block after the interval is reached. Zero suppresses periodic snapshots. A normal or save-and-stop finish still attempts a final snapshot. The original Fluent autosave policy remains in place.
- Leave room for multiple full case and data pairs. A new checkpoint is written and checked before Studio retires the preceding snapshot from that same job. A failed publication retains the last committed snapshot. Files from earlier jobs and interrupted writes may remain on disk. Archive any results you need before cleaning a workspace.
- The local journal is `.studio-recovery/latest.json` under the run folder. Each committed snapshot has its own directory containing `field.cas.h5`, `field.dat.h5`, `coefficients.out` and `restart.json`. Continuations use a fresh `solver/recovered-<job prefix>` folder. The run's `pipeline_state.json` and `post/` represent the current result. Recovery is local to this workspace and is not a portable backup.

## What Studio checks

The process holds an exclusive operating-system file lock during the managed run. A recorded running job with no remaining writer is reported as interrupted. A complete checkpoint is announced by atomically replacing the journal. File names, timestamps and unpaired native autosaves cannot select a field.

Before continuing, Studio checks the active project, run directory, job and checkpoint identifiers, solver input fingerprint, hull bytes, mesh, hull parameters, saved monitor report and case/data hashes. It reads the HDF5 cell counts, pressure and velocity, available turbulence, density and volume-fraction fields, and the continuity iteration counter. Non-finite values, inconsistent counts or a counter mismatch block the checkpoint. Studio repeats the checks under the worker lock and verifies its private copies. It checks the running Fluent version against the version recorded with the field before loading the case.

The verified convergence history is replayed and new coefficient rows are merged after the selected iteration. A divergence rollback invalidates a checkpoint beyond the retained iteration. A continuation that resets its iteration counter fails verification before a new result is published. If a second interruption occurs before the next verified checkpoint, refresh recovery to check the original field again.

If verification fails, read the displayed reason and solver log. Reopen the original unchanged project if available. Otherwise start a fresh solve, regenerating the mesh when its inputs changed. Never edit the journal, rename an autosave into place or mix files from different runs.

## Verification scope

The offline tests in `tests/test_recovery.py` cover process death, concurrent writers, stale selections, missing or corrupt files, failed publication, reset counters, repeated interruption, discard, rollback and a full mocked Studio continuation through post-processing and telemetry. The HDF5 reader was also checked read-only against the archived 989,797-cell naval demonstration at iteration 450. No live Fluent continuation was run for this change. Before release, exercise a short licensed steady run, interruption, continuation and result comparison on each supported Fluent build. A version change requires a fresh solve.
