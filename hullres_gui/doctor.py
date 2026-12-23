"""
doctor.py — preflight checks ("is everything installed and connected?").

    python -m hullres_gui.doctor            # text report
    python -m hullres_gui.doctor --fix      # install what is missing (uv sync, or pip)

The GUI shows the same report in its Doctor page with an "Install missing" button.
Nothing is ever re-installed: present packages are only listed with their versions.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]

# (distribution name, import name, group)
PACKAGES = [
    ("numpy", "numpy", "core"), ("scipy", "scipy", "core"), ("trimesh", "trimesh", "core"), ("shapely", "shapely", "core"),
    ("rtree", "rtree", "core"), ("manifold3d", "manifold3d", "core"), ("networkx", "networkx", "core"),
    ("mapbox-earcut", "mapbox_earcut", "core"), ("PyYAML", "yaml", "core"), ("matplotlib", "matplotlib", "core"),
    ("reportlab", "reportlab", "core"), ("pillow", "PIL", "core"), ("plotly", "plotly", "core"),
    ("python-pptx", "pptx", "core"), ("XlsxWriter", "xlsxwriter", "core"), ("h5py", "h5py", "core"),
    ("PySide6", "PySide6", "gui"), ("QtPy", "qtpy", "gui"), ("pyvista", "pyvista", "gui"), ("pyvistaqt", "pyvistaqt", "gui"),
    ("pyqtgraph", "pyqtgraph", "gui"), ("vtk", "vtk", "gui"),
    ("ansys-fluent-core", "ansys.fluent.core", "ansys"), ("ansys-geometry-core", "ansys.geometry.core", "ansys"),
    ("ansys-fluent-visualization", "ansys.fluent.visualization", "ansys"), ("ansys-units", "ansys.units", "ansys"),
    ("cadquery", "cadquery", "optional"),
]


@dataclass
class Check:
    name: str
    status: str          # ok | warn | fail | info
    detail: str = ""
    group: str = ""
    fix: Optional[str] = None


@dataclass
class Report:
    checks: List[Check] = field(default_factory=list)
    missing_packages: List[str] = field(default_factory=list)

    def by_group(self, g: str) -> List[Check]:
        return [c for c in self.checks if c.group == g]

    @property
    def worst(self) -> str:
        order = {"ok": 0, "info": 0, "warn": 1, "fail": 2}
        return max((c.status for c in self.checks), key=lambda s: order[s], default="ok")

    def text(self) -> str:
        icon = {"ok": "[ok]  ", "warn": "[warn]", "fail": "[FAIL]", "info": "[i]   "}
        lines = [f"{icon[c.status]} {c.name}: {c.detail}" + (f"   -> {c.fix}" if c.fix else "") for c in self.checks]
        if self.missing_packages:
            lines.append("")
            lines.append("missing packages: " + " ".join(self.missing_packages))
        return "\n".join(lines)


def _uv_module() -> Optional[str]:
    """'python -m uv' when uv is installed as a Python package rather than a standalone binary."""
    try:
        import importlib.util

        return f"{sys.executable} -m uv" if importlib.util.find_spec("uv") else None
    except Exception:
        return None


def _pkg_version(dist: str, mod: str) -> Optional[str]:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        try:
            m = importlib.import_module(mod)
            return getattr(m, "__version__", "present")
        except Exception:
            return None


def run_checks(renderer: Optional[str] = None, work_dir: Optional[Path] = None, quick: bool = False) -> Report:
    rep = Report()
    # ---- python / tooling --------------------------------------------------------------
    py = sys.version.split()[0]
    supported = (3, 12) <= sys.version_info[:2] < (3, 14)          # pyproject: requires-python >=3.12,<3.14
    rep.checks.append(Check("Python", "ok" if supported else ("warn" if sys.version_info >= (3, 10) else "fail"), f"{py} ({sys.executable})", "env",
                            None if supported else "the project is locked for Python 3.12/3.13; launch.bat installs one through uv (uv python install 3.12)"))
    uv = shutil.which("uv") or _uv_module()
    rep.checks.append(Check("uv (environment manager)", "ok" if uv else "warn", uv or "not on PATH (and no 'uv' Python package)", "env",
                            None if uv else "install from https://docs.astral.sh/uv/ (one command); launch.bat does it"))
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    rep.checks.append(Check("Virtual environment", "ok" if in_venv else "warn", sys.prefix, "env",
                            None if in_venv else "run through launch.bat / uv run so packages do not touch the system Python"))
    # ---- packages -------------------------------------------------------------------------
    for dist, mod, group in PACKAGES:
        v = _pkg_version(dist, mod)
        if v:
            rep.checks.append(Check(dist, "ok", v, "pkg:" + group))
        else:
            status = "fail" if group in ("core", "gui") else ("warn" if group == "ansys" else "info")
            rep.checks.append(Check(dist, status, "missing", "pkg:" + group, f"uv sync --all-extras  (or pip install {dist})"))
            if group != "optional":
                rep.missing_packages.append(dist)
    # ---- Ansys installation (supports 2024 R2, 2025 R1/R2, 2026 R1/R2, 2027 R1+ via ansys_compat) ----
    from hullres import ansys_compat

    insts = ansys_compat.discover_ansys_installations()
    if insts:
        newest = insts[0]
        rep.checks.append(Check(
            "Ansys installation",
            "ok" if newest.fluent_ok else "warn",
            f"{newest.spec.label} ({newest.spec.env_var} = {newest.root_path})"
            + ("" if newest.fluent_ok else " (fluent launcher not found)"),
            "ansys",
            None if newest.fluent_ok else "check the Ansys install; PyFluent launches <AWP_ROOT>/fluent/...",
        ))
        rep.checks.append(Check(
            "Ansys releases seen",
            "info",
            ", ".join(f"{i.spec.label} [v{i.spec.code_str}]" for i in insts),
            "ansys",
        ))
    else:
        rep.checks.append(Check(
            "Ansys installation",
            "fail",
            "no Ansys installation found (checked AWP_ROOT*, PYFLUENT_FLUENT_ROOT, and standard install folders)",
            "ansys",
            "install Ansys Fluent (2024 R2 / 2025 / 2026 / 2027+) or set PYFLUENT_FLUENT_ROOT",
        ))
    lic = os.environ.get("ANSYSLMD_LICENSE_FILE") or os.environ.get("ANSYSLI_SERVERS")
    if lic:
        host_port = lic.split(";")[0]
        reach = None
        if "@" in host_port:
            port, host = host_port.split("@", 1)
            try:
                with socket.create_connection((host, int(port)), timeout=1.5):
                    reach = True
            except Exception:
                reach = False
        rep.checks.append(Check("Licence server", "ok" if reach else ("warn" if reach is None else "fail"),
                                f"{lic}" + ("" if reach is None else (" (reachable)" if reach else " (not reachable)")), "ansys",
                                None if reach else "start the Ansys licence manager / check ANSYSLMD_LICENSE_FILE (e.g. 1055@localhost)"))
    else:
        rep.checks.append(Check("Licence server", "warn", "ANSYSLMD_LICENSE_FILE not set (Ansys uses its own licensing config)", "ansys"))
    # PyFluent launch string without launching anything
    if os.environ.get("HULLRES_SKIP_FLUENT_PROBE"):
        rep.checks.append(Check("PyFluent launch command", "info", "not probed (HULLRES_SKIP_FLUENT_PROBE is set)", "ansys"))
    elif not quick and _pkg_version("ansys-fluent-core", "ansys.fluent.core"):
        try:
            import ansys.fluent.core as pyfluent
            with contextlib.redirect_stdout(io.StringIO()):
                cmd = ansys_compat.launch_fluent_compatible(
                    pyfluent,
                    mode="solver",
                    precision="double",
                    processor_count=1,
                    ui_mode="no_gui",
                    dry_run=True,
                )
            if isinstance(cmd, (tuple, list)) and cmd:
                cmd = cmd[0]
            rep.checks.append(Check("PyFluent launch command", "ok", str(cmd).strip()[:160], "ansys"))
        except Exception as exc:
            rep.checks.append(Check("PyFluent launch command", "warn", f"dry-run failed: {exc}", "ansys",
                                    "set PYFLUENT_FLUENT_ROOT or AWP_ROOT<version> to the Ansys install"))
    # ---- graphics / disk --------------------------------------------------------------------
    if renderer:
        soft = any(s in renderer.lower() for s in ("llvmpipe", "software", "swiftshader", "mesa"))
        rep.checks.append(Check("OpenGL renderer", "warn" if soft else "ok", renderer, "env",
                                "software rendering: install the graphics driver of the workstation GPU" if soft else None))
    wd = Path(work_dir) if work_dir else ROOT
    try:
        free_gb = shutil.disk_usage(wd).free / 1e9
        rep.checks.append(Check("Free disk (work dir)", "ok" if free_gb > 20 else "warn", f"{free_gb:.0f} GB at {wd}", "env",
                                None if free_gb > 20 else "a converged VOF case + data is 1-5 GB; free some space"))
    except Exception:
        pass
    rep.checks.append(Check("Platform", "info", f"{platform.system()} {platform.release()} ({platform.machine()}), {os.cpu_count()} CPUs", "env"))
    return rep


def fix_command(rep: Report) -> List[str]:
    """The command that installs what is missing; [] when nothing is."""
    if not rep.missing_packages:
        return []
    uv = shutil.which("uv")
    if uv and (ROOT / "pyproject.toml").exists():
        return [uv, "sync", "--all-extras", "--directory", str(ROOT)]
    if _uv_module() and (ROOT / "pyproject.toml").exists():
        return [sys.executable, "-m", "uv", "sync", "--all-extras", "--directory", str(ROOT)]
    if rep.missing_packages:
        return [sys.executable, "-m", "pip", "install", *rep.missing_packages]
    return []


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="hullres environment doctor")
    ap.add_argument("--fix", action="store_true", help="install missing packages (uv sync or pip)")
    ap.add_argument("--quick", action="store_true", help="skip the PyFluent dry-run")
    a = ap.parse_args()
    rep = run_checks(quick=a.quick)
    print(rep.text())
    if a.fix:
        cmd = fix_command(rep)
        if not cmd:
            print("nothing to install")
            return 0
        print("running:", " ".join(cmd))
        return subprocess.call(cmd)
    return 0 if rep.worst != "fail" else 1


if __name__ == "__main__":
    sys.exit(main())
