"""Crash-safe, explicit checkpointing of steady Studio resistance jobs.

The atomic journal is the only commit marker. No archive or unpaired Fluent
autosave discovered by looking at a file name becomes an eligible checkpoint.
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4

from . import progress, run_provenance

_CURRENT = ContextVar("studio_recovery", default=None)
_TOKEN = re.compile(r"[a-f0-9]{32}")
_ROOT = ".studio-recovery"
_FILES = ("field.cas.h5", "field.dat.h5", "coefficients.out", "restart.json")
_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RuntimeError, AttributeError)


class RecoveryError(ValueError):
    """An incomplete checkpoint or changed input must never start Fluent."""


class WorkspaceBusy(RecoveryError):
    """A writer still owns the checkpoint and its inputs."""


def _hash(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise RecoveryError(f"Missing or linked recovery file {path.name}.")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _local(parent, name):
    child = parent / name
    if child.is_symlink() or child.resolve() != child or child.parent != parent:
        raise RecoveryError("Recovery folder contains an unexpected link or path.")
    return child


def _token(value):
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise RecoveryError("Invalid recovery identifier.")
    return value


@contextmanager
def _lease(root):
    """OS releases the exclusive writer lease on process death."""
    with _local(root, "writer.lock").open("a+b") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b"1")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise WorkspaceBusy("Another Studio process is using this run directory.") from exc
        yield


def _identity(cfg, work, state):
    source = run_provenance.input_digest(cfg, work)
    if not source:
        raise RecoveryError("The original hull or another solver input is unavailable.")
    if not state.get("mesh_file") or not state.get("hull_params"):
        raise RecoveryError("The original mesh and hull parameters are required.")
    # Windows permits overwriting a file and restoring its timestamp. Re-read the
    # hull even when the general run fingerprint hit its file metadata cache.
    hull = (work / cfg["hull"]["file"]).resolve()
    files = {"hull": [str(hull), _hash(hull)]}
    for key in ("mesh_file", "hull_params"):
        path = (work / state[key]).resolve()
        if not path.is_relative_to(work):
            raise RecoveryError("The mesh and hull parameters must be in the original workspace.")
        files[key] = [str(path), _hash(path)]
    return {"project": str(cfg.get("project_name", "hull")), "inputs": source, "assets": files}


def _inspect_fields(case, data, iteration):
    """Read actual HDF5 geometry, primary fields and iteration counter."""
    import h5py
    import numpy as np

    if type(iteration) is not int or iteration < 1:
        raise RecoveryError("Invalid checkpoint counter.")
    with h5py.File(case, "r") as model, h5py.File(data, "r") as result:
        topo = model["meshes/1/cells/zoneTopology"]
        count = int(max(topo["maxId"][:]))
        phases = result["results/1"]
        primary = phases["phase-1/cells"]
        required = ("SV_P", "SV_U", "SV_V", "SV_W")
        groups = [primary[key] for key in required]
        groups.extend(
            phase["cells"][key]
            for phase in phases.values()
            for key in ("SV_K", "SV_O", "SV_DENSITY", "SV_VOF")
            if "cells" in phase and key in phase["cells"]
        )
        for group in groups:
            if count < 1 or sum(v.shape[0] for v in group.values()) != count:
                raise RecoveryError("Checkpoint cell counts disagree.")
            for field in group.values():
                for start in range(0, len(field), 262144):
                    if not np.isfinite(field[start : start + 262144]).all():
                        raise RecoveryError(f"Non-finite values in checkpoint field {group.name}.")
        counters = result["results/residuals/phase-1/continuity/iterations"]
        if not len(counters) or counters[-1] != iteration:
            raise RecoveryError("Checkpoint and monitor iterations disagree.")
    return count


def _read(work):
    path = _local(_local(work, _ROOT), "latest.json")
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf8"))
    if (
        record["schema"] != 1
        or record["workspace"] != str(work)
        or record["status"] not in ("running", "completed", "failed", "stopped")
    ):
        raise RecoveryError("This journal does not belong to the current workspace.")
    _token(record["job_id"])
    return record


def _source(record):
    # A second crash before the first checkpoint of a continuation must
    # leave the explicitly selected source available for another attempt.
    if record and not record.get("checkpoint") and record.get("parent"):
        parent = record["parent"]
        if parent["workspace"] != record["workspace"] or not parent.get("checkpoint"):
            raise RecoveryError("Checkpoint parent is invalid.")
        return dict(parent, status=record["status"], note="The continuation did not publish a newer field.")
    return record


def _verify(cfg, work, state, record, request):
    if record is None or record["job_id"] != _token(request["job_id"]):
        raise RecoveryError("The selected job has changed. Refresh recovery.")
    cp = record.get("checkpoint")
    if not cp or cp["id"] != _token(request["checkpoint_id"]):
        raise RecoveryError("The selected checkpoint is no longer current. Refresh recovery.")
    root = _local(_local(work, _ROOT), cp["id"])
    if _hash(_local(root, "restart.json")) != cp["digest"]:
        raise RecoveryError("The checkpoint record has changed.")
    data = json.loads((root / "restart.json").read_text(encoding="utf8"))
    if (
        data["job_id"] != record["job_id"]
        or any(data[k] != cp[k] for k in ("id", "kind", "iteration", "created_at"))
        or data["workspace"] != str(work)
        or data["kind"] not in ("periodic", "final")
    ):
        raise RecoveryError("The checkpoint does not match the selected job.")
    if _identity(cfg, work, state) != data["identity"]:
        raise RecoveryError("The hull, solver settings, parameters or mesh changed. Start a fresh solve.")
    for name in _FILES[:-1]:
        if _hash(_local(root, name)) != data["files"][name]:
            raise RecoveryError(f"Checkpoint file {name} changed or was truncated.")
    if _inspect_fields(root / _FILES[0], root / _FILES[1], cp["iteration"]) != data["cell_count"]:
        raise RecoveryError("The checkpoint mesh changed.")
    return data


def _state(work):
    p = work / "pipeline_state.json"
    if not p.is_file():
        raise RecoveryError("The original pipeline state is missing.")
    return json.loads(p.read_text(encoding="utf8"))


def inspect(cfg, work):
    """Return only safe display fields. Never accept paths from a client."""
    work = Path(work).resolve()
    try:
        if not _local(work, _ROOT).is_dir():
            return dict(status="none", can_resume=False, message="No Studio job has been recorded here.")
        with _lease(_local(work, _ROOT)):
            rec = _source(_read(work))
        if not rec:
            return dict(status="none", can_resume=False, message="No Studio job has been recorded here.")
        result = {k: rec[k] for k in ("job_id", "title", "stage", "started_at", "updated_at", "status")}
        if rec["status"] == "running":
            result["status"] = "interrupted"
        result.update(
            can_resume=False, message=rec.get("note") or "No complete resistance checkpoint is available."
        )
        if not rec.get("checkpoint"):
            return result
        cp = rec["checkpoint"]
        try:
            _verify(cfg, work, _state(work), rec, dict(job_id=rec["job_id"], checkpoint_id=cp["id"]))
        except _ERRORS as exc:
            result["message"] = (
                str(exc)
                if isinstance(exc, RecoveryError)
                else "Checkpoint verification failed. Start a fresh solve."
            )
            return result
        with _lease(_local(work, _ROOT)):
            if _source(_read(work)) != rec:
                raise RecoveryError("The selected job changed during verification.")
        result["checkpoint"] = {k: cp[k] for k in ("id", "iteration", "kind", "created_at")}
        result.update(
            can_resume=True,
            message="Verified resistance checkpoint. Continuing starts Fluent and preserves the source field.",
        )
        if rec.get("note"):
            result["message"] += " " + rec["note"]
        return result
    except _ERRORS as exc:
        if isinstance(exc, WorkspaceBusy):
            return dict(status="running", can_resume=False, message=str(exc))
        return dict(
            status="unavailable",
            can_resume=False,
            message="Unreadable recovery journal or workspace. Start a fresh solve.",
        )


def check_request(cfg, work, request):
    """Reject stale clicks before reserving a job. The worker repeats the check under its lease."""
    work = Path(work).resolve()
    try:
        if not _local(work, _ROOT).is_dir():
            raise RecoveryError("No verified checkpoint exists for this project.")
        with _lease(_local(work, _ROOT)):
            _verify(cfg, work, _state(work), _source(_read(work)), request)
    except RecoveryError:
        raise
    except _ERRORS as exc:
        raise RecoveryError("The checkpoint cannot be verified. Refresh recovery.") from exc


def _history(conv, iteration):
    size = sum(1 for n in conv.iterations if n <= iteration)

    def numbers(values):
        return [float(x) if math.isfinite(x) else None for x in values[:size]]

    return {
        "iteration": conv.iterations[:size],
        "residuals": {k: numbers(v) for k, v in conv.residuals.items()},
        "monitors": {conv.quantity_name: numbers(conv.quantity)} if conv.quantity_name else {},
    }


def _report(manifest, source, dest, iteration, continued_from):
    """Keep committed rows through the selected iteration, excluding a later abandoned tail."""
    from .solver_pyfluent import merge_report_part

    files = [Path(manifest.get("report_file") or source / "coefficients.out")]
    if continued_from:
        files.append(source / f"coefficients_from_{continued_from}.out")
    files.extend(Path(r["part"]) for r in manifest.get("_report_parts", []) if r.get("part"))
    dest.touch(exist_ok=False)
    for path in files:
        if path.is_file() and path.resolve().parent == source:
            merge_report_part(dest, path)
    clipped = []
    for line in dest.read_text(encoding="utf8").splitlines():
        try:
            if float(line.split()[0]) > iteration:
                continue
        except (ValueError, IndexError):
            pass
        clipped.append(line)
    dest.write_text("\n".join(clipped) + "\n", encoding="utf8")


def _retire(folder):
    # Only a prior verified snapshot created by this writer. Never walk a tree.
    for name in _FILES:
        _local(folder, name).unlink(missing_ok=True)
    folder.rmdir()


class Journal:
    def __init__(self, cfg, work, job):
        self.cfg = cfg
        self.work = work
        self.root = _local(work, _ROOT)
        self.folder = work / "solver"
        self.record = dict(
            schema=1,
            workspace=str(work),
            job_id=_token(job["id"]),
            title=job["title"],
            started_at=job["started_at"],
            stage="starting",
            status="running",
        )
        self.identity = None
        self.parent_data = None
        self.interval = int((cfg.get("solver") or {}).get("autosave_every", 500) or 0)
        self.due = self.interval

    def commit(self, **updates):
        record = dict(self.record, updated_at=time.time(), **updates)
        progress.atomic_write_text(_local(self.root, "latest.json"), json.dumps(record, allow_nan=False))
        self.record = record

    def stage(self, name):
        if name in ("solve", "continue"):
            if name == "continue" and self.parent_data:
                self.identity = self.parent_data["identity"]
            elif _powered(self.cfg):
                self.record["note"] = "Self-propulsion uses its separate continuation controls."
            elif name == "solve":
                try:
                    self.identity = _identity(self.cfg, self.work, _state(self.work))
                except _ERRORS:
                    self.record["note"] = (
                        "Mesh or hull identity unavailable. Verified continuation is disabled."
                    )
        self.commit(stage=name)

    def clear(self, **updates):
        old = self.record.get("checkpoint")
        self.commit(checkpoint=None, **updates)
        if old:
            with suppress(OSError, RecoveryError):
                _retire(_local(self.root, _token(old["id"])))

    def rollback(self, iteration):
        if (self.record.get("checkpoint") or {}).get("iteration", 0) > iteration:
            self.clear(note="Divergence rollback superseded the last saved field.")
            self.due = iteration + self.interval

    def publish(self, manifest, iteration, conv, log, final=None):
        if (
            not self.identity
            or manifest.get("transient")
            or (not final and (self.interval <= 0 or iteration < self.due))
        ):
            return
        if final and self.parent_data:
            # A continuation that reset its solver counter must not promote the
            # requested iteration count or create provenance for a wrong field.
            try:
                _inspect_fields(final, final.with_name(final.name[:-7] + ".dat.h5"), iteration)
            except _ERRORS as exc:
                raise RecoveryError("Recovered case, data and iteration could not be verified.") from exc
        self.due = iteration + self.interval
        token = uuid4().hex
        folder = _local(self.root, token)
        old = self.record.get("checkpoint")
        created = False
        try:
            folder.mkdir()
            created = True
            solver = manifest["_solver"]
            version = str(solver.get_fluent_version())
            if not version or version == "None":
                raise RecoveryError("Fluent did not report its version.")
            case = folder / _FILES[0]
            data = folder / _FILES[1]
            if final:
                shutil.copyfile(final, case)
                shutil.copyfile(final.with_name(final.name[:-7] + ".dat.h5"), data)
            else:
                solver.settings.file.write(file_type="case-data", file_name=str(case))
            cells = _inspect_fields(case, data, iteration)
            before = (self.parent_data or {}).get("iteration")
            _report(manifest, self.folder, folder / _FILES[2], iteration, before)
            cp = dict(
                id=token, iteration=iteration, kind="final" if final else "periodic", created_at=time.time()
            )
            clean = {
                k: v
                for k, v in manifest.items()
                if not k.startswith("_")
                and k
                not in (
                    "case_data_final",
                    "report_file",
                    "case_setup",
                    "transcript_dir",
                    "stopped",
                    "continued_from",
                    "convergence",
                )
            }
            payload = dict(
                **cp,
                workspace=str(self.work),
                job_id=self.record["job_id"],
                identity=self.identity,
                files={name: _hash(folder / name) for name in _FILES[:-1]},
                cell_count=cells,
                version=version,
                manifest=clean,
                history=_history(conv, iteration),
            )
            progress.atomic_write_text(
                folder / _FILES[3], json.dumps(payload, default=float, allow_nan=False)
            )
            cp["digest"] = _hash(folder / _FILES[3])
            self.commit(checkpoint=cp, note=None, parent=None)
        except Exception as exc:
            if created:
                with suppress(OSError, RecoveryError):
                    _retire(folder)
            log(f"Checkpoint unavailable at iteration {iteration}: {exc}")
            with suppress(OSError, RecoveryError):
                self.commit(
                    note=f"Checkpoint at iteration {iteration} could not be verified. Check storage and the solver log."
                )
            return
        log(f"Verified {cp['kind']} checkpoint at iteration {iteration}.")
        if old:
            with suppress(OSError, RecoveryError):
                _retire(_local(self.root, _token(old["id"])))

    def resume_pair(self, state):
        """Prepare a private continuation directory. The caller never writes to the original solve."""
        parent = self.parent_data
        if not parent:
            raise RecoveryError(
                "Choose a verified checkpoint in Recovery before continuing a resistance job."
            )
        original = _local(self.root, _token(parent["id"]))
        if _identity(self.cfg, self.work, state) != parent["identity"]:
            raise RecoveryError("The solver inputs changed after recovery was requested.")
        solver_dir = _local(self.work, "solver")
        self.folder = _local(solver_dir, "recovered-" + self.record["job_id"][:12])
        self.folder.mkdir(parents=True, exist_ok=False)
        for name in _FILES[:-1]:
            # Fresh local copies isolate Fluent writes and prevent a change during launch.
            shutil.copyfile(_local(original, name), self.folder / name)
            if _hash(self.folder / name) != parent["files"][name]:
                raise RecoveryError("The checkpoint changed while it was being read.")
        manifest = dict(
            parent["manifest"],
            iterations_total=parent["iteration"],
            report_file=str(self.folder / _FILES[2]),
            transcript_dir=str(self.folder),
        )
        progress.atomic_write_text(self.folder / "solver_manifest.json", json.dumps(manifest))
        return self.folder, dict(
            kind="final",
            iteration=parent["iteration"],
            case=str(self.folder / _FILES[0]),
            data=str(self.folder / _FILES[1]),
            label=f"verified checkpoint at iteration {parent['iteration']}",
            verified_version=parent["version"],
            verified_history=parent["history"],
        )


def result_dir(work, report_file=None):
    """Follow only the isolated solver directory of a committed continuation."""
    base = Path(work) / "solver"
    try:
        if report_file is None:
            state = _state(Path(work))
            report_file = state.get("report_file")
            if (
                not report_file
                or Path(state.get("case_data_final") or "")
                != Path(report_file).parent / "recovered_final.cas.h5"
            ):
                return base
        parent = Path(report_file).parent
        if (
            Path(report_file).name == "coefficients.out"
            and re.fullmatch(r"recovered-[a-f0-9]{12}", parent.name)
            and parent.parent == base
            and _local(base.resolve(), parent.name).is_dir()
        ):
            return parent
    except _ERRORS:
        pass
    return base


def current():
    return _CURRENT.get()


def _powered(cfg):
    # The default towed hull has an enabled passive sampling disk (model=none).
    from .powering import disk_model

    return disk_model(cfg)


def writer_for(folder, cfg, manifest):
    journal = current()
    if (
        not journal
        or journal.record["stage"] not in ("solve", "continue")
        or journal.folder != folder
        or manifest.get("transient")
        or _powered(cfg)
    ):
        return None
    if journal.identity and run_provenance.input_digest(cfg, journal.work) != journal.identity["inputs"]:
        journal.commit(note="Solver settings changed during execution. The earlier checkpoint is retained.")
        return None
    return journal


@contextmanager
def track(cfg, work, state, job, request, stop):
    """Scope journal, ownership and the solver callback to the specific Studio worker."""
    stages = job["stages"]
    if job.get("dry_run") or not set(stages).intersection(
        ("geometry", "hydro", "mesh", "solve", "continue", "sweep", "sequence", "refine")
    ):
        yield None
        return
    work = Path(work).resolve()
    journal = Journal(cfg, work, job)
    journal.root.mkdir(exist_ok=True)
    with _lease(journal.root):
        if request:
            parent = _source(_read(work))
            journal.parent_data = _verify(cfg, work, state, parent, request)
            journal.record["parent"] = parent
            journal.due = journal.parent_data["iteration"] + journal.interval
        elif "continue" in stages and not _powered(cfg):
            raise RecoveryError(
                "Select a verified checkpoint in Recovery before continuing a resistance job."
            )
        journal.commit()
        token = _CURRENT.set(journal)
        outcome = "failed"
        mode = None
        try:
            yield journal
            outcome = "completed"
        except progress.StoppedByUser as exc:
            mode = str(exc)
            outcome = "stopped"
            raise
        finally:
            _CURRENT.reset(token)
            mode = stop() or mode
            if mode:
                outcome = "stopped"
            if mode in ("discard", "terminate_discard"):
                journal.clear(status=outcome, parent=None, note="The job was stopped with discard.")
            else:
                journal.commit(status=outcome)
