"""
conftest.py — session-wide pytest configuration:
  1. Silences VTK 9.6's internal NumPy 2.5 DeprecationWarning flood in vtkmodules.util.numpy_support.
  2. Transparently caches STEP tessellation (cad_tessellate.tessellate_with_cadquery) and mesh loading
     (trimesh.load, returning isolated .copy() instances) across tests so identical STEP/STL hulls are
     tessellated and parsed once per session rather than dozens of times.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import tempfile
import threading
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Tuple


def pytest_configure(config) -> None:
    warnings.filterwarnings(
        "ignore",
        message=r"Setting the shape on a NumPy array has been deprecated.*",
        category=DeprecationWarning,
        module=r"vtkmodules\.util\.numpy_support.*",
    )
    config.addinivalue_line(
        "filterwarnings",
        "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning:vtkmodules.util.numpy_support",
    )
    _install_cad_tessellation_cache()
    _install_trimesh_load_cache()


def _install_cad_tessellation_cache(maxsize: int = 32) -> None:
    try:
        from hullres import cad_tessellate
    except Exception:
        return
    if getattr(cad_tessellate.tessellate_with_cadquery, "_hullres_cached", False):
        return
    orig = cad_tessellate.tessellate_with_cadquery
    cache: "OrderedDict[Tuple[Any, ...], Tuple[bytes, str]]" = OrderedDict()
    disk_dir = Path(tempfile.gettempdir()) / "hullres_pytest_tess_v1"

    def _cached_tessellate(cad_file: str | Path, stl_out: str | Path, cad_units_scale: float = 1.0,
                           tolerance: float = 5e-5, angular_tolerance: float = 0.03) -> Path:
        p = Path(cad_file)
        if p.suffix.lower() not in (".step", ".stp") or not p.is_file():
            return orig(cad_file, stl_out, cad_units_scale, tolerance, angular_tolerance)
        try:
            st = p.stat()
            if st.st_size <= 32 * 1024 * 1024:
                digest = hashlib.blake2b(p.read_bytes(), digest_size=16).hexdigest()
            else:
                digest = f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            return orig(cad_file, stl_out, cad_units_scale, tolerance, angular_tolerance)
        key = (digest, float(cad_units_scale), float(tolerance), float(angular_tolerance))
        disk_key = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=16).hexdigest()
        out = Path(stl_out)
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            stl_bytes, log_txt = hit
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(stl_bytes)
            if log_txt:
                print(log_txt, end="")
            return out
        disk_stl = disk_dir / f"{disk_key}.stl"
        disk_log = disk_dir / f"{disk_key}.log"
        if disk_stl.is_file():
            try:
                stl_bytes = disk_stl.read_bytes()
                log_txt = disk_log.read_text(encoding="utf-8") if disk_log.is_file() else ""
                if stl_bytes:
                    cache[key] = (stl_bytes, log_txt)
                    while len(cache) > maxsize:
                        cache.popitem(last=False)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(stl_bytes)
                    if log_txt:
                        print(log_txt, end="")
                    return out
            except OSError:
                pass
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = orig(cad_file, out, cad_units_scale, tolerance, angular_tolerance)
        log_txt = buf.getvalue()
        if log_txt:
            print(log_txt, end="")
        try:
            data = Path(res).read_bytes()
            cache[key] = (data, log_txt)
            while len(cache) > maxsize:
                cache.popitem(last=False)
            disk_dir.mkdir(parents=True, exist_ok=True)
            tmp_s = disk_dir / f".{disk_key}.{os.getpid()}.{threading.get_ident()}.stl.tmp"
            tmp_l = disk_dir / f".{disk_key}.{os.getpid()}.{threading.get_ident()}.log.tmp"
            tmp_s.write_bytes(data)
            tmp_l.write_text(log_txt, encoding="utf-8")
            os.replace(tmp_s, disk_stl)
            os.replace(tmp_l, disk_log)
        except OSError:
            pass
        return res

    _cached_tessellate._hullres_cached = True  # type: ignore[attr-defined]
    cad_tessellate.tessellate_with_cadquery = _cached_tessellate


def _install_trimesh_load_cache(maxsize: int = 64) -> None:
    try:
        import trimesh
    except Exception:
        return
    if getattr(trimesh.load, "_hullres_cached", False):
        return
    orig_load = trimesh.load
    cache: "OrderedDict[Tuple[Any, ...], Any]" = OrderedDict()

    def _cached_load(file_obj: Any, file_type: Any = None, resolver: Any = None, force: Any = None, **kwargs: Any) -> Any:
        if not isinstance(file_obj, (str, os.PathLike)) or resolver is not None:
            return orig_load(file_obj, file_type=file_type, resolver=resolver, force=force, **kwargs)
        try:
            kw_key = tuple(sorted(kwargs.items()))
            hash(kw_key)
        except TypeError:
            return orig_load(file_obj, file_type=file_type, resolver=resolver, force=force, **kwargs)
        p = Path(file_obj)
        if not p.is_file():
            return orig_load(file_obj, file_type=file_type, resolver=resolver, force=force, **kwargs)
        try:
            st = p.stat()
            if st.st_size > 32 * 1024 * 1024 or st.st_size == 0:
                return orig_load(file_obj, file_type=file_type, resolver=resolver, force=force, **kwargs)
            digest = hashlib.blake2b(p.read_bytes(), digest_size=16).hexdigest()
        except OSError:
            return orig_load(file_obj, file_type=file_type, resolver=resolver, force=force, **kwargs)
        key = (digest, p.suffix.lower(), file_type, force, kw_key)
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit.copy()
        loaded = orig_load(file_obj, file_type=file_type, resolver=resolver, force=force, **kwargs)
        if isinstance(loaded, trimesh.Trimesh):
            cache[key] = loaded.copy()
            while len(cache) > maxsize:
                cache.popitem(last=False)
            return loaded.copy()
        return loaded

    _cached_load._hullres_cached = True  # type: ignore[attr-defined]
    trimesh.load = _cached_load
