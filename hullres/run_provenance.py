"""Portable CFD input and result fingerprints. A match does not prove convergence."""
from __future__ import annotations

import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from . import progress, tank


@lru_cache(maxsize=128)
def _digest(path: Path, stat_key: tuple) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def file_digest(path: Path) -> str:
    try:
        meta = path.stat()
        return _digest(path, (meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns))
    except OSError:
        return "unavailable"


def input_digest(cfg: dict, base: Path) -> str | None:
    """Use physical inputs and asset bytes, independent of the project directory."""
    data = copy.deepcopy({k: v for k, v in cfg.items() if k not in {
        "project_name", "work_dir", "database", "report", "blade_studio",
        "validation", "commercial", "studies", "notes",
    }})
    tank.apply(data)
    hull = data.get("hull") or {}
    if not hull.get("file"):
        return None
    for section in (hull, (data.get("propeller") or {}).get("open_water") or {},
                    (data.get("fluids") or {}).get("water") or {}):
        for k in ("file", "csv_file", "mesh_file", "table_file"):
            if not section.get(k):
                continue
            digest = file_digest(base / str(section[k]))
            if digest == "unavailable":
                return None
            section[k] = digest
    raw = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _outputs(work: Path) -> dict:
    post = work / "post"
    return {name: file_digest(post / name) for name in ("resistance_results.json", "powering.json")
            if (post / name).is_file()}


def write_evidence(work: Path, inputs: str, stages: list, iterations: int | None) -> None:
    record = {"schema": 1, "inputs": inputs, "outputs": _outputs(work),
              "stages": stages, "iterations_override": iterations}
    progress.atomic_write_text(work / "post" / "run_evidence.json", json.dumps(record, indent=2))


def evidence_status(work: Path, cfg: dict, base: Path) -> str:
    try:
        record = json.loads((work / "post" / "run_evidence.json").read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("schema") != 1:
            return "unverified"
        if not record.get("inputs") or record["inputs"] != input_digest(cfg, base):
            return "inputs_changed"
        outputs = _outputs(work)
        if (not outputs.get("resistance_results.json") or "unavailable" in outputs.values()
                or outputs != record.get("outputs")):
            return "results_changed"
        return "matched"
    except (OSError, ValueError, TypeError, KeyError):
        return "unverified"
