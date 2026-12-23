"""Per-user CAD tessellations. Never cache or deserialize Python objects."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def _key(path, config, tolerance, angle):
    from hullres import tank

    versions = []
    for package in ("cadquery", "cadquery-ocp", "trimesh", "numpy"):
        try:
            versions.append(version(package))
        except PackageNotFoundError:
            versions.append(None)
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256")
    # Include CAD implementation changes as well as the file content, axis,
    # units and tolerances. A path change by itself has no physical meaning.
    digest.update(
        json.dumps(
            [2, path.suffix.lower(), config, tolerance, angle, versions], sort_keys=True, default=str
        ).encode()
    )
    for source in (
        "hullres_gui/cad.py",
        "hullres/cad_tessellate.py",
        "hullres/hullcheck.py",
        "hullres/hydrostatics.py",
        "hullres/tank.py",
    ):
        digest.update((Path(tank.__file__).parent.parent / source).read_bytes())
    return digest.hexdigest()


def _read(cache, path):
    import trimesh

    from .cad import HullFace, HullModel

    with np.load(cache, allow_pickle=False) as data:
        vertices, faces = data["vertices"], data["triangles"]
        if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("Invalid tessellation")
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        header = json.loads(data["header"].item())
        points, indices = data["points"], data["indices"]
        parts = []
        for index, (name, p0, p1, i0, i1, area, centroid) in enumerate(header["parts"]):
            tri = indices[i0:i1]
            if tri.min() < 0 or tri.max() >= p1 - p0 or not np.isfinite(points[p0:p1]).all():
                raise ValueError("Invalid CAD face")
            parts.append(HullFace(index, name, points[p0:p1], tri, area, np.array(centroid)))
        return HullModel(path, header["kind"], mesh, parts, header["notes"])


def _save(cache, result):
    meta = dict(kind=result.kind, notes=result.notes, parts=[])
    p = i = 0
    for face in result.faces:
        meta["parts"].append(
            [
                face.name,
                p,
                p + len(face.points),
                i,
                i + len(face.triangles),
                float(face.area),
                face.centroid.tolist(),
            ]
        )
        p += len(face.points)
        i += len(face.triangles)
    if not p or p > 3_000_000:
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".tmp", delete=False) as fh:
        tmp = Path(fh.name)
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                header=json.dumps(meta),
                vertices=np.asarray(result.mesh.vertices),
                triangles=np.asarray(result.mesh.faces),
                points=np.vstack([f.points for f in result.faces]),
                indices=np.vstack([f.triangles for f in result.faces]),
            )
        os.replace(tmp, cache)
        total = 0
        for f in sorted(cache.parent.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True):
            total += f.stat().st_size
            if total > 512 * 1024**2 and f != cache:
                f.unlink(missing_ok=True)
    finally:
        tmp.unlink(missing_ok=True)


def load_cad(loader, path, config, tolerance, angle):
    root = os.environ.get("LOCALAPPDATA")
    if not root or os.environ.get("HULLRES_NO_CAD_CACHE") == "1":
        return loader(path, config, tolerance, angle)
    try:
        key = _key(path, config, tolerance, angle)
    except (ValueError, TypeError, OSError):
        return loader(path, config, tolerance, angle)
    cache = Path(root) / "hullres" / "cad-cache-v1" / (key + ".npz")
    if cache.is_file():
        try:
            model = _read(cache, path)
            os.utime(cache, None)
            return model
        except (BadZipFile, ValueError, KeyError, EOFError, IndexError, TypeError, OSError):
            pass
    model = loader(path, config, tolerance, angle)
    try:
        if _key(path, config, tolerance, angle) == key:
            _save(cache, model)
    except (ValueError, TypeError, OSError):
        pass
    return model
