"""The command line resolves project-file paths relative to the project file, works from any
folder, and never aborts on a non-UTF-8 console (Windows cp1252)."""

import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_hull_resistance as pipe  # noqa: E402


def test_resolve_config_paths(tmp_path):
    cfg = {"hull": {"file": "examples/wigley/wigley_half.step", "mesh_file": "examples/wigley/wigley_half.stl"},
           "work_dir": "runs/x", "database": {"path": "runs/index.sqlite"}}
    out = pipe.resolve_config_paths(cfg, ROOT)
    assert Path(out["hull"]["file"]) == ROOT / "examples" / "wigley" / "wigley_half.step"
    assert Path(out["hull"]["mesh_file"]) == ROOT / "examples" / "wigley" / "wigley_half.stl"
    assert Path(out["work_dir"]) == ROOT / "runs" / "x" and Path(out["database"]["path"]) == ROOT / "runs" / "index.sqlite"
    absolute = {"hull": {"file": str(tmp_path / "h.step")}, "work_dir": str(tmp_path)}
    assert pipe.resolve_config_paths(dict(absolute), ROOT) == absolute


def test_dry_run_from_another_directory_on_a_cp1252_console(tmp_path):
    """hydro + check for real, every Ansys stage as a dry run, started from a folder that is not the
    project root, with the console forced to the Windows code page (the historic crash)."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["work_dir"] = str(tmp_path / "runs" / "cli")
    cfg["database"]["path"] = str(tmp_path / "runs" / "index.sqlite")
    cfg_file = ROOT / "_test_cli_config.yaml"                 # next to config.yaml: relative example paths stay valid
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0", PYTHONLEGACYWINDOWSSTDIO="1")
    try:
        res = subprocess.run([sys.executable, str(ROOT / "run_hull_resistance.py"), str(cfg_file), "--dry-run",
                              "--stages", "hydro,check,geometry,mesh,solve,post,report"],
                             cwd=tmp_path, capture_output=True, text=True, encoding="cp1252", errors="replace", env=env, timeout=600)
    finally:
        cfg_file.unlink(missing_ok=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert (tmp_path / "runs" / "cli" / "hydro" / "hull_params.json").exists()
    assert (tmp_path / "runs" / "cli" / "checks" / "setup_checks.md").read_text(encoding="utf-8").startswith("# Set-up checks")
    assert "[check]" in res.stdout and "all stages finished" in res.stdout


def test_the_default_run_follows_the_configuration():
    """16 November: with sweep.enabled the command line ran one self-propelled point, not the sweep."""
    assert pipe.default_stages({}) == pipe.ALL_STAGES
    assert pipe.default_stages({"sweep": {"enabled": True}}) == pipe.SWEEP_STAGES
    assert pipe.default_stages({"sweep": {"enabled": True}, "sequence": {"enabled": True}}) == pipe.SEQUENCE_STAGES
    assert pipe.default_stages({"sweep": {"enabled": True}}, setup_only=True) == pipe.ALL_STAGES     # writes the case, no live sweep
