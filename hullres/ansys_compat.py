"""
ansys_compat.py — Universal Ansys Release Discovery & Forward-Compatibility Bridge
(Ansys 2024 R2, 2025 R1/R2, 2026 R1/R2, 2027 R1/R2, 2028+ across Windows & Linux).

Ensures that:
1. Any installed Ansys release is discovered automatically from ``AWP_ROOT*`` environment
   variables, ``PYFLUENT_FLUENT_ROOT``, or standard disk installation folders
   (e.g. ``C:\\Program Files\\ANSYS Inc\\v262``, ``v271``, ``/ansys_inc/v271``), even before
   a workstation reboot exports new ``AWP_ROOT`` variables.
2. Version strings in ``config.yaml`` or UI selectors (``"auto"``, ``261``, ``"26.2"``,
   ``"27.1"``, ``"2026 R2"``, ``"2027 R1"``, ``"v271"``, ``"AWP_ROOT271"``) are normalized
   uniformly for both PyFluent (``"27.1"``) and PyAnsys Geometry (``271``).
3. If a future Ansys release (e.g. 2026 R2 or 2027 R1) is installed on a machine whose
   ``ansys-fluent-core`` Python package predates that release's ``FluentVersion`` enum,
   ``prepare_fluent_launch`` bridges the launch cleanly using the newest gRPC API schema
   in ``ansys-fluent-core`` pointed at the newer Fluent installation root.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import platform
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


@dataclass(frozen=True)
class AnsysVersionSpec:
    code: int                  # e.g. 261, 262, 271
    code_str: str              # e.g. "261", "262", "271"
    dotted: str                # e.g. "26.1", "26.2", "27.1"
    full_dotted: str           # e.g. "26.1.0", "26.2.0", "27.1.0"
    year: int                  # e.g. 2026, 2027
    release: int               # e.g. 1, 2
    label: str                 # e.g. "Ansys 2026 R1", "Ansys 2027 R1"
    fluent_label: str          # e.g. "Ansys Fluent 2026 R1"
    env_var: str               # e.g. "AWP_ROOT261", "AWP_ROOT271"


@dataclass
class AnsysInstallation:
    spec: AnsysVersionSpec
    root_path: str
    source: str                # "env" | "fluent_root" | "disk_scan"
    fluent_exe: Optional[str]
    fluent_ok: bool
    discovery_exe: Optional[str]
    spaceclaim_exe: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["code"] = self.spec.code
        d["dotted"] = self.spec.dotted
        d["label"] = self.spec.label
        d["fluent_label"] = self.spec.fluent_label
        d["env_var"] = self.spec.env_var
        return d


_AWP_RX = re.compile(r"^AWP_ROOT(\d{3,4})$", re.IGNORECASE)
_VDIR_RX = re.compile(r"^v(\d{3,4})$", re.IGNORECASE)
_YEAR_REL_RX = re.compile(r"^(?:ansys\s*)?(?:fluent\s*)?(20\d{2})\s*[rR.\-_ ]?\s*([1-9])$", re.IGNORECASE)
_DOTTED_RX = re.compile(r"^v?(\d{2})\.(\d)(?:\.\d+)?$", re.IGNORECASE)
_CODE_RX = re.compile(r"^(?:awp_root|v)?(\d{3})$", re.IGNORECASE)


def spec_from_code(code: int) -> AnsysVersionSpec:
    c = int(code)
    yy = c // 10
    rel = c % 10
    year = 2000 + yy if yy < 100 else yy
    dotted = f"{yy}.{rel}"
    return AnsysVersionSpec(
        code=c,
        code_str=f"{c:03d}",
        dotted=dotted,
        full_dotted=f"{dotted}.0",
        year=year,
        release=rel,
        label=f"Ansys {year} R{rel}",
        fluent_label=f"Ansys Fluent {year} R{rel}",
        env_var=f"AWP_ROOT{c:03d}",
    )


def parse_version_spec(raw: Any) -> Optional[AnsysVersionSpec]:
    """Parse any version representation into ``AnsysVersionSpec``, or ``None`` for ``auto``/empty."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, AnsysVersionSpec):
        return raw
    if isinstance(raw, int):
        if 200 <= raw <= 999:
            return spec_from_code(raw)
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("auto", "latest", "newest", "default", "none", "null"):
        return None

    m = _CODE_RX.match(s)
    if m:
        return spec_from_code(int(m.group(1)))

    m = _DOTTED_RX.match(s)
    if m:
        return spec_from_code(int(m.group(1)) * 10 + int(m.group(2)))

    m = _YEAR_REL_RX.match(s)
    if m:
        yr = int(m.group(1))
        rel = int(m.group(2))
        return spec_from_code((yr - 2000) * 10 + rel)

    # Handle enum-like strings such as "FluentVersion.v262" or "26.2.0"
    m_sub = re.search(r"(?:v|AWP_ROOT)(\d{3})\b", s, re.IGNORECASE)
    if m_sub:
        return spec_from_code(int(m_sub.group(1)))
    m_dot = re.search(r"\b(\d{2})\.(\d)(?:\.\d+)?\b", s)
    if m_dot:
        return spec_from_code(int(m_dot.group(1)) * 10 + int(m_dot.group(2)))
    return None


def _fluent_binary_for_root(root: Path) -> Path:
    if platform.system() == "Windows":
        return root / "fluent" / "ntbin" / "win64" / "fluent.exe"
    return root / "fluent" / "bin" / "fluent"


def _probe_root(code: int, root: Path, source: str) -> AnsysInstallation:
    spec = spec_from_code(code)
    f_exe = _fluent_binary_for_root(root)
    disc = (
        root / "Discovery" / ("Discovery.exe" if platform.system() == "Windows" else "Discovery")
    )
    scdm = (
        root / "scdm" / ("SpaceClaim.exe" if platform.system() == "Windows" else "SpaceClaim")
    )
    return AnsysInstallation(
        spec=spec,
        root_path=str(root),
        source=source,
        fluent_exe=str(f_exe) if f_exe.exists() else None,
        fluent_ok=f_exe.exists(),
        discovery_exe=str(disc) if disc.exists() else None,
        spaceclaim_exe=str(scdm) if scdm.exists() else None,
    )


def _standard_ansys_parent_dirs() -> List[Path]:
    dirs: List[Path] = []
    if platform.system() == "Windows":
        for env_k in ("ProgramFiles", "ProgramW6432"):
            base = os.environ.get(env_k)
            if base:
                dirs.append(Path(base) / "ANSYS Inc")
                dirs.append(Path(base) / "ANSYS Inc" / "ANSYS Student")
        for drv in ("C:", "D:", "E:"):
            dirs.append(Path(f"{drv}/Program Files/ANSYS Inc"))
            dirs.append(Path(f"{drv}/ANSYS Inc"))
    else:
        for p in ("/usr/ansys_inc", "/opt/ansys_inc", "/ansys_inc", str(Path.home() / "ansys_inc")):
            dirs.append(Path(p))
    seen = set()
    unique: List[Path] = []
    for d in dirs:
        key = str(d).lower() if platform.system() == "Windows" else str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def discover_ansys_installations(*, scan_disk: bool = True) -> List[AnsysInstallation]:
    """Return all Ansys installations sorted from newest to oldest (e.g. 2027 R1, 2026 R2, 2026 R1...)."""
    by_code: Dict[int, AnsysInstallation] = {}

    # 1. Explicit AWP_ROOT<NNN> environment variables
    for k, v in os.environ.items():
        if not v:
            continue
        m = _AWP_RX.match(k)
        if not m:
            continue
        code = int(m.group(1))
        if 200 <= code <= 999:
            by_code[code] = _probe_root(code, Path(v), "env")

    # 2. Explicit PYFLUENT_FLUENT_ROOT (may point to <vNNN>/fluent or <vNNN>)
    pf_root = os.environ.get("PYFLUENT_FLUENT_ROOT")
    if pf_root:
        p = Path(pf_root)
        cand_v = p.parent if p.name.lower() == "fluent" else p
        m = _VDIR_RX.match(cand_v.name)
        code = int(m.group(1)) if m else 999
        inst = _probe_root(code if 200 <= code <= 998 else 261, cand_v, "fluent_root")
        if not inst.fluent_ok:
            # Direct fluent directory check
            f_direct = p / ("ntbin/win64/fluent.exe" if platform.system() == "Windows" else "bin/fluent")
            if f_direct.exists():
                inst.fluent_exe = str(f_direct)
                inst.fluent_ok = True
        if inst.spec.code not in by_code or (inst.fluent_ok and not by_code[inst.spec.code].fluent_ok):
            by_code[inst.spec.code] = inst

    # 3. Standard disk scan (catches newly installed 2026 R2 / 2027 R1 before reboot/env refresh)
    if scan_disk:
        for parent in _standard_ansys_parent_dirs():
            try:
                if not parent.is_dir():
                    continue
                for child in parent.iterdir():
                    m = _VDIR_RX.match(child.name)
                    if not m or not child.is_dir():
                        continue
                    code = int(m.group(1))
                    if not (200 <= code <= 999):
                        continue
                    if code not in by_code:
                        inst = _probe_root(code, child, "disk_scan")
                        if inst.fluent_ok or inst.discovery_exe or inst.spaceclaim_exe:
                            by_code[code] = inst
            except OSError:
                continue

    return sorted(by_code.values(), key=lambda x: (x.fluent_ok, x.spec.code), reverse=True)


def select_ansys_installation(
    requested_version: Any = None,
    *,
    installations: Optional[List[AnsysInstallation]] = None,
) -> Tuple[Optional[AnsysInstallation], Optional[AnsysVersionSpec]]:
    """Select the best matching ``AnsysInstallation`` and ``AnsysVersionSpec``."""
    insts = installations if installations is not None else discover_ansys_installations()
    req_spec = parse_version_spec(requested_version)

    if req_spec is not None:
        for inst in insts:
            if inst.spec.code == req_spec.code:
                return inst, req_spec
        return None, req_spec

    for inst in insts:
        if inst.fluent_ok:
            return inst, inst.spec
    if insts:
        return insts[0], insts[0].spec
    return None, None


def active_fluent_label(cfg: Optional[dict] = None) -> str:
    """Human-readable label for the active or requested Ansys Fluent release (never hardcoded to 2026 R1)."""
    req = ((cfg or {}).get("solver") or {}).get("product_version")
    inst, spec = select_ansys_installation(req)
    if inst is not None:
        return inst.spec.fluent_label
    if spec is not None:
        return spec.fluent_label
    return "Ansys Fluent"


def pyfluent_supported_codes(pyfluent_mod: Any = None) -> List[int]:
    """Return sorted integer version codes (e.g. ``[222, ..., 252, 261]``) supported by the installed ``ansys-fluent-core``."""
    if pyfluent_mod is None:
        # Fast <1 ms static parse of fluent_version.py without importing heavy grpc/docker/pandas runtime
        try:
            import importlib.util

            spec = importlib.util.find_spec("ansys.fluent.core")
            if spec and spec.origin:
                fv_file = Path(spec.origin).resolve().parent / "utils" / "fluent_version.py"
                if fv_file.is_file():
                    raw = fv_file.read_text(encoding="utf-8", errors="ignore")
                    fast_codes = [
                        int(m.group(1))
                        for m in re.finditer(r"\bv(\d{3})\s*=", raw)
                        if 200 <= int(m.group(1)) <= 999
                    ]
                    if fast_codes:
                        return sorted(set(fast_codes))
        except Exception:
            pass
        try:
            import ansys.fluent.core as pyfluent_mod  # type: ignore[no-redef]
        except Exception:
            return []
    codes: List[int] = []
    fv = getattr(pyfluent_mod, "FluentVersion", None)
    if fv is not None:
        for member in fv:
            sp = parse_version_spec(getattr(member, "value", None) or getattr(member, "name", ""))
            if sp is not None:
                codes.append(sp.code)
    return sorted(set(codes))


def require_native_fluent(requested_version: Any = None) -> AnsysInstallation:
    """Require a local executable and the same Fluent schema for a Studio job.

    This is a capability check. It does not start Fluent or consume a licence.
    """
    if (str(requested_version or "").lower() not in ("", "auto", "latest")
            and parse_version_spec(requested_version) is None):
        raise ValueError(f"Invalid Fluent product version: {requested_version}")
    inst, spec = select_ansys_installation(requested_version)
    if not inst or not inst.fluent_ok:
        label = spec.fluent_label if spec else "Ansys Fluent"
        raise ValueError(f"{label} executable not found. Check the installation or choose another version.")
    if inst.spec.code not in pyfluent_supported_codes():
        raise ValueError(f"Installed PyFluent lacks a native {inst.spec.fluent_label} schema.")
    return inst


@contextlib.contextmanager
def fluent_launch_context(
    pyfluent_mod: Any,
    base_kwargs: Dict[str, Any],
    *,
    requested_version: Any = None,
    log: Optional[Callable[[str], None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Prepare ``launch_fluent`` kwargs & temporary environment variables so any past or future
    Ansys Fluent release (2024 R2 .. 2026 R2, 2027 R1+) launches cleanly.
    """
    kw = dict(base_kwargs)
    raw_ver = requested_version if requested_version is not None else kw.pop("product_version", None)
    kw.pop("product_version", None)

    inst, req_spec = select_ansys_installation(raw_ver)
    target_spec = inst.spec if inst is not None else req_spec
    wheel_codes = pyfluent_supported_codes(pyfluent_mod)

    saved_env: Dict[str, Optional[str]] = {}

    def _set_temp_env(k: str, v: str) -> None:
        if k not in saved_env:
            saved_env[k] = os.environ.get(k)
        os.environ[k] = v

    try:
        # Ensure disk-scanned installation has its AWP_ROOT<NNN> exported for child processes
        if inst is not None and not os.environ.get(inst.spec.env_var):
            _set_temp_env(inst.spec.env_var, inst.root_path)

        if target_spec is not None:
            if not wheel_codes or target_spec.code in wheel_codes:
                # Native support in installed ansys-fluent-core wheel
                if raw_ver is not None or (inst is not None and inst.source == "disk_scan"):
                    kw["product_version"] = target_spec.dotted
            else:
                # Forward-compatibility bridge: e.g. Ansys 2026 R2 (262) or 2027 R1 (271)
                # running with an older ansys-fluent-core wheel whose max schema is 261!
                bridge_code = max(wheel_codes)
                bridge_spec = spec_from_code(bridge_code)
                kw["product_version"] = bridge_spec.dotted

                if inst is not None:
                    fluent_dir = str(Path(inst.root_path) / "fluent")
                    sig_params = {}
                    try:
                        sig_params = inspect.signature(pyfluent_mod.launch_fluent).parameters
                    except Exception:
                        sig_params = {}

                    if "fluent_path" in sig_params and inst.fluent_exe:
                        kw["fluent_path"] = inst.fluent_exe
                    else:
                        _set_temp_env("PYFLUENT_FLUENT_ROOT", fluent_dir)
                        _set_temp_env(bridge_spec.env_var, inst.root_path)

                    if log is not None:
                        log(
                            f"[ansys-compat] Forward-compatibility bridge active: launching {inst.spec.fluent_label} "
                            f"({inst.root_path}) using PyFluent {bridge_spec.dotted} gRPC schema."
                        )
        yield kw
    finally:
        for k, old_val in saved_env.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val


def launch_fluent_compatible(
    pyfluent_mod: Any,
    *,
    requested_version: Any = None,
    log: Optional[Callable[[str], None]] = None,
    **kwargs: Any,
) -> Any:
    """Drop-in wrapper around ``pyfluent.launch_fluent(**kwargs)`` with full forward-version compatibility."""
    with fluent_launch_context(
        pyfluent_mod,
        kwargs,
        requested_version=requested_version,
        log=log,
    ) as compat_kw:
        return pyfluent_mod.launch_fluent(**compat_kw)


def prepare_geometry_launch_kwargs(gcfg: Optional[dict] = None) -> Dict[str, Any]:
    """Normalize ``geometry.product_version`` for ``ansys-geometry-core`` across current & future Ansys releases."""
    raw = (gcfg or {}).get("product_version")
    inst, spec = select_ansys_installation(raw)
    target = inst.spec if inst is not None else spec
    if target is None or raw is None or str(raw).strip().lower() in ("", "auto", "latest"):
        return {}
    # Verify ansys.geometry.core accepts this integer version; if a future 271 is not yet in
    # Geometry's ProductInstance enum, omit version= so Geometry auto-discovers the newest binary!
    try:
        from ansys.geometry.core.connection.product_instance import (  # type: ignore[import-not-found]
            ProductInstance,
        )

        known_str = str(getattr(ProductInstance, "__dict__", ""))
        if str(target.code) not in known_str and hasattr(ProductInstance, "_value2member_map_"):
            if target.code not in ProductInstance._value2member_map_ and str(target.code) not in ProductInstance._value2member_map_:
                return {}
    except Exception:
        pass
    return {"version": int(target.code)}
