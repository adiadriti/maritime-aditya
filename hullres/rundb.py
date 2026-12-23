"""
rundb.py — the run database: every finished run in one SQLite file.

A WDB engineer runs the same hull at several drafts, speeds and meshes over a
project; the database (``database.path`` in the config, default
``runs/index.sqlite``) keeps the headline numbers of every run so the Runs page
can list, filter, compare and re-open them without digging through folders.
Only the standard library is used; the full results stay in the run folders
(``work_dir`` column) and the configuration that produced a run is stored as
YAML text, so any run can be reproduced.

Kinds: ``single`` (one speed), ``sweep`` (resistance curve), ``refine`` (mesh
study), ``sweep-point`` / ``refine-level`` (the members of the two above).
"""

from __future__ import annotations

import csv
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

COLUMNS = [
    ("id", "INTEGER PRIMARY KEY AUTOINCREMENT"), ("created", "TEXT"), ("project", "TEXT"), ("kind", "TEXT"), ("status", "TEXT"),
    ("hull_file", "TEXT"), ("work_dir", "TEXT"), ("symmetry", "TEXT"),
    ("L", "REAL"), ("T", "REAL"), ("displacement_t", "REAL"), ("WSA", "REAL"), ("CB", "REAL"),
    ("V_ms", "REAL"), ("Fn", "REAL"), ("Re", "REAL"),
    ("C_T", "REAL"), ("C_F", "REAL"), ("C_P", "REAL"), ("C_R", "REAL"), ("R_T_N", "REAL"), ("P_E_W", "REAL"),
    ("holtrop_C_T", "REAL"), ("holtrop_R_T_N", "REAL"), ("cells", "INTEGER"), ("iterations", "INTEGER"),
    ("yplus_mean", "REAL"), ("yplus_in_band", "REAL"), ("w_nominal", "REAL"),
    ("mesh_factor", "REAL"), ("n_points", "INTEGER"), ("elapsed_s", "REAL"),
    ("sinkage_free_m", "REAL"), ("trim_free_deg", "REAL"), ("trim_modelled_deg", "REAL"), ("heel_modelled_deg", "REAL"),
    ("lcg", "REAL"), ("kg", "REAL"),
    ("report_pdf", "TEXT"), ("report_html", "TEXT"), ("report_pptx", "TEXT"), ("results_json", "TEXT"), ("config_yaml", "TEXT"), ("notes", "TEXT"), ("parent_id", "INTEGER"),
]
NAMES = [c for c, _ in COLUMNS]


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return ("locked" in msg or "busy" in msg) and "readonly" not in msg


def _with_write_retry(fn, attempts: int = 8):
    tries = max(1, int(attempts))
    for attempt in range(tries):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if not _is_lock_error(exc) or attempt + 1 >= tries:
                raise
            time.sleep(0.04 * (attempt + 1))


def connect(path: str | Path, write: bool = True) -> Optional[sqlite3.Connection]:
    """The run database; an older one gains the missing columns when opened for writing.
    ``write=False`` (listing / reading) returns ``None`` if the file does not exist and opens a
    read connection without running DDL or committing (missing columns read as ``None``)."""
    path = Path(path)
    if not write:
        if not path.exists():
            return None
        con = sqlite3.connect(str(path), timeout=30.0)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA busy_timeout=30000;")
        except sqlite3.OperationalError:
            pass
        return con
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA busy_timeout=30000;")
        try:
            con.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.OperationalError:
            pass

        def _migrate():
            con.execute("CREATE TABLE IF NOT EXISTS runs (" + ", ".join(f"{c} {t}" for c, t in COLUMNS) + ")")
            existing = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
            for c, t in COLUMNS:                           # older databases: add the columns that are missing
                if c not in existing:
                    con.execute(f"ALTER TABLE runs ADD COLUMN {c} {t}")
            con.commit()

        _with_write_retry(_migrate)
    except BaseException:
        con.close()
        raise
    return con


def _row_dict(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    for c in NAMES:
        d.setdefault(c, None)
    return d


def record(path: str | Path, **fields) -> int:
    """Insert a run; unknown keys are ignored, dicts/lists are stored as JSON.  Returns the row id."""
    fields.setdefault("created", time.strftime("%Y-%m-%d %H:%M:%S"))
    fields.setdefault("status", "finished")
    row = {}
    for k, v in fields.items():
        if k not in NAMES or k == "id":
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, default=float)
        elif isinstance(v, Path):
            v = str(v)
        row[k] = v

    def _op() -> int:
        con = connect(path, write=True)
        assert con is not None
        try:
            with con:
                cur = con.execute(f"INSERT INTO runs ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})", list(row.values()))
                return int(cur.lastrowid)
        finally:
            con.close()

    return _with_write_retry(_op)


def update(path: str | Path, run_id: int, **fields) -> None:
    row = {k: (json.dumps(v, default=float) if isinstance(v, (dict, list)) else (str(v) if isinstance(v, Path) else v))
           for k, v in fields.items() if k in NAMES and k != "id"}
    if not row:
        return

    def _op() -> None:
        con = connect(path, write=True)
        assert con is not None
        try:
            with con:
                con.execute("UPDATE runs SET " + ", ".join(f"{k} = ?" for k in row) + " WHERE id = ?", list(row.values()) + [run_id])
        finally:
            con.close()

    _with_write_retry(_op)


def list_runs(path: str | Path, kind: Optional[str] = None, project: Optional[str] = None, limit: int = 500) -> List[Dict[str, Any]]:
    con = connect(path, write=False)
    if con is None:
        return []
    try:
        q, args = "SELECT * FROM runs", []
        where = []
        if kind:
            where.append("kind = ?")
            args.append(kind)
        if project:
            where.append("project = ?")
            args.append(project)
        if where:
            q += " WHERE " + " AND ".join(where)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        try:
            return [_row_dict(r) for r in con.execute(q, args)]
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return []
            raise
    finally:
        con.close()


def get_run(path: str | Path, run_id: int) -> Optional[Dict[str, Any]]:
    con = connect(path, write=False)
    if con is None:
        return None
    try:
        try:
            r = con.execute("SELECT * FROM runs WHERE id = ?", (int(run_id),)).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return None
            raise
        return _row_dict(r) if r else None
    finally:
        con.close()


def delete_run(path: str | Path, run_id: int) -> None:
    def _op() -> None:
        con = connect(path, write=True)
        assert con is not None
        try:
            with con:
                con.execute("DELETE FROM runs WHERE id = ? OR parent_id = ?", (int(run_id), int(run_id)))
        finally:
            con.close()

    _with_write_retry(_op)


def export_csv(path: str | Path, out_csv: str | Path, **filters) -> Path:
    rows = list_runs(path, **filters)
    out_csv = Path(out_csv)
    cols = [c for c in NAMES if c not in ("config_yaml",)]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return out_csv


# --------------------------------------------------------------------------------------
# helpers that map pipeline outputs onto a row
# --------------------------------------------------------------------------------------
def row_from_results(cfg: dict, results: dict, work_dir: Path, kind: str = "single", **extra) -> Dict[str, Any]:
    import yaml

    fs, hm, h, sp = results.get("full_ship", {}), results.get("holtrop_mennen", {}), results.get("hydrostatics", {}), results.get("speed", {})
    yp = (results.get("yplus") or {}).get("stats") or {}
    wk = results.get("nominal_wake") or {}
    row = {
        "project": cfg.get("project_name"), "kind": kind, "hull_file": (cfg.get("hull", {}) or {}).get("file"), "work_dir": str(work_dir),
        "symmetry": (results.get("symmetry") or {}).get("domain"),
        "L": h.get("LWL"), "T": h.get("T"), "displacement_t": (h.get("DISP") or 0.0) / 1000.0 if h.get("DISP") is not None else None,
        "WSA": h.get("WSA"), "CB": h.get("CB"),
        "V_ms": sp.get("V"), "Fn": sp.get("Fn"), "Re": sp.get("Re"),
        "C_T": fs.get("C_T"), "C_F": fs.get("C_F"), "C_P": fs.get("C_P"), "C_R": fs.get("C_R"), "R_T_N": fs.get("R_total"), "P_E_W": fs.get("P_E"),
        "holtrop_C_T": hm.get("C_T"), "holtrop_R_T_N": hm.get("R_T"),
        "cells": (results.get("mesh") or {}).get("cell_count"), "iterations": results.get("iterations"),
        "yplus_mean": yp.get("area_weighted_mean"), "yplus_in_band": yp.get("fraction_in_band"), "w_nominal": wk.get("w_nominal"),
        # the free hull's estimate (sinkage down +, trim bow down +) and the static attitude the CFD modelled
        "sinkage_free_m": (results.get("attitude_estimate") or {}).get("sinkage_m"),
        "trim_free_deg": (results.get("attitude_estimate") or {}).get("trim_deg"),
        "trim_modelled_deg": (results.get("attitude_modelled") or {}).get("trim_deg", (cfg.get("waterline") or {}).get("trim_deg")),
        "heel_modelled_deg": (results.get("attitude_modelled") or {}).get("heel_deg", (cfg.get("hull") or {}).get("heel_deg")),
        "lcg": ((results.get("stability") or {}).get("cg") or {}).get("lcg"), "kg": ((results.get("stability") or {}).get("cg") or {}).get("kg"),
        "mesh_factor": (results.get("mesh_sizes") or {}).get("size_factor", 1.0),
        "results_json": str(work_dir / "post" / "resistance_results.json"),
        "config_yaml": yaml.safe_dump(cfg, sort_keys=False),
    }
    row.update(extra)
    return row
