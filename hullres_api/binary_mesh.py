"""
binary_mesh.py — Zero-Copy 4-Byte-Aligned Binary 3D Scene Bundle (``HRBS``) Encoder.

Wire format (little-endian):
    bytes [0..4)    : ASCII magic ``b"HRBS"``
    bytes [4..8)    : uint32 version = ``1``
    bytes [8..12)   : uint32 ``header_len`` (always padded with ASCII spaces ``0x20`` to a multiple of 4)
    bytes [12..12+header_len) : UTF-8 JSON metadata + ``buffers`` directory ``{name: {dtype, shape, byteOffset, byteLength}}``
    bytes [12+header_len..)   : Contiguous 4-byte-aligned ``float32`` / ``uint32`` raw arrays

Because every ``byteOffset`` from the start of the response ``ArrayBuffer`` is guaranteed to be a
multiple of 4, Three.js / React-Three-Fiber constructs ``new Float32Array(arrayBuffer, offset, len)``
and ``new Uint32Array(arrayBuffer, offset, len)`` in < 1 ms with zero JSON parsing overhead.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MAGIC = b"HRBS"
VERSION = 1


def _sanitize_meta(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return _sanitize_meta(obj.item())
    if isinstance(obj, np.ndarray):
        return _sanitize_meta(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {
            str(k): _sanitize_meta(v)
            for k, v in obj.items()
            if not str(k).startswith("_") and type(v).__name__ not in ("Trimesh", "PolyData")
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_meta(x) for x in obj if type(x).__name__ not in ("Trimesh", "PolyData")]
    return str(obj)


def pack_binary_bundle(meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> bytes:
    """Pack ``meta`` JSON + named ``float32`` / ``uint32`` numpy arrays into a 4-byte-aligned ``HRBS`` payload."""
    chunks: List[bytes] = []
    buf_dir: Dict[str, Dict[str, Any]] = {}
    rel_offset = 0

    for name, arr in arrays.items():
        if arr is None or arr.size == 0:
            continue
        if np.issubdtype(arr.dtype, np.integer):
            a = np.ascontiguousarray(arr, dtype="<u4")
            dtype_str = "uint32"
        else:
            a = np.ascontiguousarray(arr, dtype="<f4")
            if not np.all(np.isfinite(a)):
                a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype("<f4", copy=False)
            dtype_str = "float32"
        raw = a.tobytes()
        # Both float32 and uint32 are multiples of 4 bytes automatically
        buf_dir[name] = {
            "dtype": dtype_str,
            "shape": list(a.shape),
            "length": int(a.size),
            "relByteOffset": rel_offset,
            "byteLength": len(raw),
        }
        chunks.append(raw)
        rel_offset += len(raw)

    envelope = {
        "meta": _sanitize_meta(meta),
        "buffers": buf_dir,
    }
    header_raw = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (4 - (len(header_raw) % 4)) % 4
    if pad:
        header_raw = header_raw + (b" " * pad)

    prefix = struct.pack("<4sII", MAGIC, VERSION, len(header_raw))
    return b"".join([prefix, header_raw, *chunks])


def unpack_binary_bundle(payload: bytes) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Decode an ``HRBS`` payload (used by automated API tests & diagnostics)."""
    if len(payload) < 12 or payload[:4] != MAGIC:
        raise ValueError("Invalid HRBS binary mesh bundle header")
    _magic, ver, hlen = struct.unpack("<4sII", payload[:12])
    if ver != VERSION:
        raise ValueError(f"Unsupported HRBS version {ver}")
    header = json.loads(payload[12 : 12 + hlen].decode("utf-8"))
    data_start = 12 + hlen
    out_arrays: Dict[str, np.ndarray] = {}
    for name, info in (header.get("buffers") or {}).items():
        off = data_start + int(info["relByteOffset"])
        blen = int(info["byteLength"])
        dt = np.dtype("<u4") if info["dtype"] == "uint32" else np.dtype("<f4")
        arr = np.frombuffer(payload, dtype=dt, count=blen // 4, offset=off).reshape(info["shape"])
        out_arrays[name] = arr.copy()
    return header.get("meta") or {}, out_arrays


def _compute_vertex_normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Fast vectorized area-weighted smooth vertex normals for ``(N, 3)`` points and ``(M, 3)`` triangles."""
    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    normals = np.zeros_like(pts, dtype=np.float64)
    if len(pts) == 0 or len(tris) == 0:
        return normals.astype(np.float32)
    v0 = pts[tris[:, 0]]
    v1 = pts[tris[:, 1]]
    v2 = pts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lens > 1e-12, lens, 1.0)
    normals = np.where(lens > 1e-12, normals / safe, np.array([0.0, 0.0, 1.0]))
    return normals.astype(np.float32)


def _compute_crease_split_mesh(
    points: np.ndarray,
    triangles: np.ndarray,
    crease_deg: float = 28.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split vertices only along sharp feature edges (``angle > crease_deg``) so curved hull flanks & airfoil
    surfaces render glass-smooth while deck, transom, chine, and cutaway endcap knuckles stay razor-sharp.
    """
    pts = np.asarray(points, dtype=np.float32)
    tris = np.asarray(triangles, dtype=np.int64)
    if len(pts) < 3 or len(tris) == 0:
        return pts, _compute_vertex_normals(pts, tris), tris.astype(np.uint32)

    pts64 = pts.astype(np.float64)
    v0, v1, v2 = pts64[tris[:, 0]], pts64[tris[:, 1]], pts64[tris[:, 2]]
    fn_area = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn_area, axis=1, keepdims=True)
    fn_unit = np.where(fn_len > 1e-15, fn_area / np.where(fn_len > 1e-15, fn_len, 1.0), np.array([0.0, 0.0, 1.0]))

    # Vectorized undirected edge table across all M triangles: 3*M half-edges
    m = len(tris)
    e_a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    e_b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    e_f = np.concatenate([np.arange(m), np.arange(m), np.arange(m)])
    u_min = np.minimum(e_a, e_b)
    u_max = np.maximum(e_a, e_b)
    n_pts = max(len(pts), 1)
    edge_key = u_min.astype(np.int64) * n_pts + u_max.astype(np.int64)

    order = np.argsort(edge_key, kind="mergesort")
    ek_s = edge_key[order]
    ef_s = e_f[order]
    u0_s = u_min[order]
    u1_s = u_max[order]

    same = ek_s[:-1] == ek_s[1:]
    if not np.any(same):
        return pts, _compute_vertex_normals(pts, tris), tris.astype(np.uint32)

    f_left = ef_s[:-1][same]
    f_right = ef_s[1:][same]
    cos_thresh = float(np.cos(np.radians(crease_deg)))
    dots = np.einsum("ij,ij->i", fn_unit[f_left], fn_unit[f_right])
    sharp_mask = dots < cos_thresh
    if not np.any(sharp_mask):
        return pts, _compute_vertex_normals(pts, tris), tris.astype(np.uint32)

    # Smooth interior vertices (~97% of hull vertices) share one smooth normal; only vertices touching sharp edges split!
    sharp_verts = np.zeros(len(pts), dtype=bool)
    sharp_verts[u0_s[:-1][same][sharp_mask]] = True
    sharp_verts[u1_s[:-1][same][sharp_mask]] = True

    smooth_nrm = _compute_vertex_normals(pts, tris)
    corner_sharp = sharp_verts[tris]  # (M, 3)
    if not np.any(corner_sharp):
        return pts, smooth_nrm, tris.astype(np.uint32)

    # Group sharp-vertex corners by quantized face-normal bucket (~10 deg bins) + union of smooth-adjacent faces
    # Fast exact local clustering per sharp vertex (only ~2-4% of vertices!)
    vert_to_corners: Dict[int, List[Tuple[int, int]]] = {}
    cs_f, cs_c = np.nonzero(corner_sharp)
    for fi, ci in zip(cs_f.tolist(), cs_c.tolist()):
        vid = int(tris[fi, ci])
        vert_to_corners.setdefault(vid, []).append((fi, ci))

    extra_pts: List[np.ndarray] = []
    extra_nrms: List[np.ndarray] = []
    tris_out = tris.copy()
    next_vid = len(pts)

    for vid, corners in vert_to_corners.items():
        groups: List[List[Tuple[int, int]]] = []
        group_dirs: List[np.ndarray] = []
        for fi, ci in corners:
            nf = fn_unit[fi]
            placed = False
            for gi, gd in enumerate(group_dirs):
                if float(np.dot(nf, gd)) >= cos_thresh:
                    groups[gi].append((fi, ci))
                    # Update running normalized mean direction
                    s_vec = gd * len(groups[gi]) + nf
                    n_s = float(np.linalg.norm(s_vec))
                    if n_s > 1e-12:
                        group_dirs[gi] = s_vec / n_s
                    placed = True
                    break
            if not placed:
                groups.append([(fi, ci)])
                group_dirs.append(nf.copy())

        for gi, grp in enumerate(groups):
            n_sum = np.zeros(3, dtype=np.float64)
            for fi, _ci in grp:
                n_sum += fn_area[fi]
            nl = float(np.linalg.norm(n_sum))
            n_vec = (n_sum / nl).astype(np.float32) if nl > 1e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if gi == 0:
                smooth_nrm[vid] = n_vec
            else:
                new_id = next_vid
                next_vid += 1
                extra_pts.append(pts[vid])
                extra_nrms.append(n_vec)
                for fi, ci in grp:
                    tris_out[fi, ci] = new_id

    if extra_pts:
        pts_final = np.vstack([pts, np.asarray(extra_pts, dtype=np.float32)])
        nrm_final = np.vstack([smooth_nrm, np.asarray(extra_nrms, dtype=np.float32)])
    else:
        pts_final = pts
        nrm_final = smooth_nrm
    return pts_final, nrm_final, tris_out.astype(np.uint32)


def _polydata_to_arrays(
    poly: Any,
    prefix: str,
    arrays_out: Dict[str, np.ndarray],
    scalar_map: Optional[Dict[str, str]] = None,
    *,
    crease_deg: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Triangulate a ``pyvista.PolyData`` mesh and store positions, normals, indices, and optional point scalars."""
    if poly is None or getattr(poly, "n_points", 0) < 3 or getattr(poly, "n_cells", 0) < 1:
        return None
    tri_poly = poly.triangulate()
    if tri_poly.n_points < 3:
        return None
    pts = np.asarray(tri_poly.points, dtype=np.float32)
    raw_faces = np.asarray(tri_poly.faces, dtype=np.int64)
    if raw_faces.size == 0:
        # Lines / tubes fallback
        return None
    tris = raw_faces.reshape(-1, 4)[:, 1:4].astype(np.uint32)
    if crease_deg is not None and scalar_map is None:
        pts, nrm, tris = _compute_crease_split_mesh(pts, tris, crease_deg=float(crease_deg))
    else:
        nrm = _compute_vertex_normals(pts, tris)

    arrays_out[f"{prefix}_positions"] = pts
    arrays_out[f"{prefix}_normals"] = nrm
    arrays_out[f"{prefix}_indices"] = tris

    avail_scalars: Dict[str, Dict[str, float]] = {}
    if scalar_map:
        pdata = getattr(tri_poly, "point_data", {})
        for pv_key, buf_suffix in scalar_map.items():
            if pv_key in pdata:
                s_arr = np.asarray(pdata[pv_key], dtype=np.float32).ravel()
                if len(s_arr) == len(pts):
                    arrays_out[f"{prefix}_{buf_suffix}"] = s_arr
                    finite = s_arr[np.isfinite(s_arr)]
                    raw_min = float(np.min(finite)) if finite.size else 0.0
                    raw_max = float(np.max(finite)) if finite.size else 1.0
                    if finite.size >= 16:
                        p2 = float(np.percentile(finite, 2.0))
                        p98 = float(np.percentile(finite, 98.0))
                        if buf_suffix == "surface_cp":
                            disp_min = max(p2, -5.5)
                            disp_max = min(max(p98, 0.35), 1.25)
                        elif (raw_max - raw_min) > 2.5 * max(p98 - p2, 1e-6) and p98 > p2:
                            disp_min, disp_max = p2, p98
                        else:
                            disp_min, disp_max = raw_min, raw_max
                    else:
                        disp_min, disp_max = raw_min, raw_max
                    avail_scalars[buf_suffix] = {
                        "label": pv_key,
                        "min": raw_min,
                        "max": raw_max,
                        "display_min": disp_min,
                        "display_max": disp_max,
                    }

    return {
        "vertexCount": int(len(pts)),
        "triangleCount": int(len(tris)),
        "bounds": [pts.min(axis=0).tolist(), pts.max(axis=0).tolist()],
        "scalars": avail_scalars,
    }


def encode_hull_scene(prj: Any) -> bytes:
    """Encode the loaded hull (full attitude-adjusted hull + pickable B-Rep faces + domain + BOIs + disks) as ``HRBS``."""
    arrays: Dict[str, np.ndarray] = {}
    if prj.hull is None or prj.full is None:
        return pack_binary_bundle({"loaded": False}, arrays)

    # 1. Full attitude-adjusted hull with 28° crease-split normals (glass-smooth flanks + sharp deck/transom knuckles)
    raw_v = np.asarray(prj.full.vertices, dtype=np.float32)
    raw_t = np.asarray(prj.full.faces, dtype=np.uint32)
    full_v, full_n, full_t = _compute_crease_split_mesh(raw_v, raw_t, crease_deg=28.0)
    arrays["full_positions"] = full_v
    arrays["full_normals"] = full_n
    arrays["full_indices"] = full_t

    # 2. Pickable CAD faces (transformed by attitude matrix M)
    M = prj.trim_matrix()
    R = M[:3, :3]
    t_vec = M[:3, 3]
    face_meta: List[Dict[str, Any]] = []
    v_parts: List[np.ndarray] = []
    n_parts: List[np.ndarray] = []
    i_parts: List[np.ndarray] = []
    tri_face_ids: List[np.ndarray] = []
    v_off = 0
    t_off = 0

    roles = prj.detect_face_roles()
    for f in prj.hull.faces:
        pts_f = ((R @ np.asarray(f.points, dtype=np.float64).T).T + t_vec).astype(np.float32)
        tris_f = np.asarray(f.triangles, dtype=np.uint32)
        if len(pts_f) < 3 or len(tris_f) == 0:
            continue
        nrm_f = _compute_vertex_normals(pts_f, tris_f)
        cen_f = ((R @ np.asarray(f.centroid, dtype=np.float64)) + t_vec).tolist()
        grp = prj.face_group(f.index)
        role = roles.get(f.index, "ship")

        face_meta.append({
            "index": int(f.index),
            "name": str(f.name),
            "area_m2": float(f.area),
            "centroid": [float(x) for x in cen_f],
            "role": role,
            "group": grp,
            "triStart": int(t_off),
            "triCount": int(len(tris_f)),
        })
        v_parts.append(pts_f)
        n_parts.append(nrm_f)
        i_parts.append(tris_f + np.uint32(v_off))
        tri_face_ids.append(np.full(len(tris_f), f.index, dtype=np.uint32))
        v_off += len(pts_f)
        t_off += len(tris_f)

    if v_parts:
        arrays["cad_positions"] = np.vstack(v_parts)
        arrays["cad_normals"] = np.vstack(n_parts)
        arrays["cad_indices"] = np.vstack(i_parts)
        arrays["cad_tri_face_ids"] = np.concatenate(tri_face_ids)

    # 3. Domain, BOIs (both CFD and model frame), and Propeller Disks
    off = prj.offset.tolist()
    dom_model = prj.domain_model()
    dom_cfd = prj.domain_cfd()

    bois_out: List[Dict[str, Any]] = []
    for b in prj.bois:
        bd = b.to_dict()
        if bd.get("center") is not None:
            c = bd["center"]
            bd["center_model"] = [float(c[0] + off[0]), float(c[1] + off[1]), float(c[2] + off[2])]
        if bd.get("apex") is not None:
            ap = bd["apex"]
            bd["apex_model"] = [float(ap[0] + off[0]), float(ap[1] + off[1])]
        if bd.get("z_range") is not None:
            zr = bd["z_range"]
            bd["z_range_model"] = [float(zr[0] + off[2]), float(zr[1] + off[2])]
        bois_out.append(bd)

    disks_out: List[Dict[str, Any]] = []
    x_stern_cfd = float(prj.hyd.x_stern - prj.x_mid) if prj.hyd is not None else 0.5 * float(prj.L)
    try:
        for d in prj.propeller_disks(compute=True):
            dx = float(d.x)
            # On sharp vertical-stern hulls without an aperture (e.g. Wigley where x_disk == x_stern),
            # shift the display pose slightly aft by 0.28 * D so 3D hub bossings & Kort nozzles clear the sternpost cleanly.
            if dx >= x_stern_cfd - 0.02 * float(d.diameter):
                dx = x_stern_cfd + 0.28 * float(d.diameter)
            disks_out.append({
                "name": str(d.name),
                "cfd": [dx, float(d.y), float(d.z)],
                "model": [float(dx + off[0]), float(d.y + off[1]), float(d.z + off[2])],
                "diameter": float(d.diameter),
                "hub_diameter": float(d.hub_diameter),
            })
    except Exception:
        pass

    bounds_min = full_v.min(axis=0).tolist()
    bounds_max = full_v.max(axis=0).tolist()
    meta = {
        "loaded": True,
        "hull_path": str(prj.hull.path),
        "hull_name": Path(prj.hull.path).name,
        "hull_kind": str(prj.hull.kind),
        "n_faces": len(face_meta),
        "n_triangles": int(len(full_t)),
        "watertight": bool(prj.hull.mesh.is_watertight),
        "symmetry": prj.symmetry,
        "symmetry_mode": prj.symmetry_mode,
        "symmetry_is_half": not bool(prj.full_domain),
        "y_sym_model": float(off[1]),
        "z_wl": float(prj.z_wl),
        "keel_z": float(prj.keel_z),
        "top_z": float(prj.top_z),
        "draft": float(prj.draft),
        "trim_deg": float(prj.trim_deg),
        "heel_deg": float(prj.heel_deg),
        "drift_deg": float(prj.drift_deg),
        "offset": [float(x) for x in off],
        "bounds": [bounds_min, bounds_max],
        "domain_model": dom_model,
        "domain_cfd": {k: v for k, v in dom_cfd.items() if k != "derivation"},
        "bois": bois_out,
        "boi_selected": prj.boi_selected,
        "propeller_disks": disks_out,
        "faces": face_meta,
    }
    return pack_binary_bundle(meta, arrays)


def encode_rotor_scene(
    geom: Any,
    *,
    offset_cfd_to_model: np.ndarray = np.zeros(3),
    pitch_preview_deg: float = 0.0,
    view_scale: float = 1.0,
    model_disk_cfd: Optional[np.ndarray] = None,
    cavitation_urn: Optional[Dict[str, Any]] = None,
    bem_steady: Optional[Dict[str, Any]] = None,
    station_cp: Optional[np.ndarray] = None,
    station_vm_mpa: Optional[np.ndarray] = None,
    station_disp_mm: Optional[np.ndarray] = None,
    nozzle_spec: Any = None,
    esd_spec: Any = None,
    rudder_spec: Any = None,
    helm_preview_deg: float = 0.0,
    show_cavity_3d: bool = True,
    show_vortices_3d: bool = True,
    show_nozzle_esd_3d: bool = True,
    twin_mirror_port: bool = False,
) -> bytes:
    """Encode 3D propeller blades + hub + sheet-cavity vapor + helical tip/hub vortices + Kort nozzle/ESDs/Rudder as ``HRBS``."""
    arrays: Dict[str, np.ndarray] = {}
    if geom is None or len(getattr(geom, "stations", ())) < 2:
        return pack_binary_bundle({"loaded": False}, arrays)

    from hullres_gui.scene.blade_actors import (
        _make_to_view_fn,
        build_blade_physics_overlays,
        build_rotor_polydata,
    )

    rotor = build_rotor_polydata(
        geom,
        offset_cfd_to_model=offset_cfd_to_model,
        pitch_preview_deg=pitch_preview_deg,
        station_cp=station_cp,
        station_vm_mpa=station_vm_mpa,
        station_disp_mm=station_disp_mm,
        view_scale=view_scale,
        model_disk_cfd=model_disk_cfd,
    )
    overlays = build_blade_physics_overlays(
        geom,
        offset_cfd_to_model=offset_cfd_to_model,
        pitch_preview_deg=pitch_preview_deg,
        view_scale=view_scale,
        model_disk_cfd=model_disk_cfd,
        cavitation_urn=cavitation_urn,
        bem_steady=bem_steady,
        station_cp=station_cp,
        nozzle_spec=nozzle_spec,
        esd_spec=esd_spec,
        rudder_spec=rudder_spec,
        helm_preview_deg=helm_preview_deg,
        show_cavity_3d=show_cavity_3d,
        show_vortices_3d=show_vortices_3d,
        show_nozzle_esd_3d=show_nozzle_esd_3d,
    )

    parts_meta: Dict[str, Any] = {}
    blade_scalars = {
        "r / R": "r_over_R",
        "Thickness [mm]": "thickness_mm",
        "Surface Cp": "surface_cp",
        "von Mises [MPa]": "von_mises_mpa",
        "Elastic disp [mm]": "elastic_disp_mm",
    }
    b_info = _polydata_to_arrays(rotor.get("blades"), "blades", arrays, blade_scalars)
    if b_info:
        parts_meta["blades"] = b_info

    h_info = _polydata_to_arrays(rotor.get("hub"), "hub", arrays, blade_scalars)
    if h_info:
        parts_meta["hub"] = h_info

    # Attach PropForge analytical JAX curvatures (H, K), surface-normal sensitivity (n . dS/dp_k), and semantic CFD zones
    if "blades_positions" in arrays and "blades" in parts_meta:
        try:
            from scipy.spatial import cKDTree

            from hullres.blade.radial_nurbs import fit_geometry_to_radial_nurbs
            from propforge.math_kernel.jit_session import get_cached_jit_radial_nurbs_session

            nurbs_fit = fit_geometry_to_radial_nurbs(geom)
            jit_s = get_cached_jit_radial_nurbs_session(
                Z=int(geom.Z),
                hand=str(geom.hand),
                kaplan_duct=bool(nurbs_fit.kaplan_duct),
            )
            sp_obj = getattr(geom, "spindle", None)
            jit_ev = jit_s.evaluate_interactive(
                nurbs_fit,
                active_law="pitch",
                active_cp_idx=2,
                pitch_preview_deg=float(pitch_preview_deg),
                x_spindle_m=float(getattr(sp_obj, "x_spindle_m", 0.0) or 0.0),
                tilt_deg=float(getattr(sp_obj, "tilt_deg", 0.0) or 0.0),
                disk_center_cfd_m=tuple(float(v) for v in geom.disk_center_cfd_m),
            )
            _to_v_j, _, _ = _make_to_view_fn(geom, offset_cfd_to_model, view_scale, model_disk_cfd)
            j_pts_view = _to_v_j(np.asarray(jit_ev["blades_positions_cfd"], dtype=np.float64)).astype(np.float32)
            _, nn_i = cKDTree(j_pts_view).query(arrays["blades_positions"], k=1)
            arrays["blades_mean_H"] = np.asarray(jit_ev["blades_mean_H"], dtype=np.float32)[nn_i]
            arrays["blades_gaussian_K"] = np.asarray(jit_ev["blades_gaussian_K"], dtype=np.float32)[nn_i]
            arrays["blades_jax_sensitivity"] = np.asarray(jit_ev["blades_jax_sensitivity"], dtype=np.float32)[nn_i]
            arrays["blades_patch_id"] = np.asarray(jit_ev["blades_patch_id"], dtype=np.float32)[nn_i]
            sc_b = parts_meta["blades"].setdefault("scalars", {})
            sc_b["mean_H"] = _scalar_bounds_dict(arrays["blades_mean_H"], "Mean Curvature H [1/m]", "mean_H")
            sc_b["gaussian_K"] = _scalar_bounds_dict(arrays["blades_gaussian_K"], "Gaussian Curvature K [1/m²]", "gaussian_K")
            sc_b["jax_sensitivity"] = _scalar_bounds_dict(arrays["blades_jax_sensitivity"], "n · ∂S/∂p_k", "jax_sensitivity")
            sc_b["patch_id"] = {"label": "Semantic CFD Zone", "min": 0.0, "max": 8.0, "display_min": 0.0, "display_max": 8.0}
        except Exception:
            pass
    if "hub_positions" in arrays and "hub" in parts_meta:
        n_hp = int(len(arrays["hub_positions"]))
        arrays["hub_patch_id"] = np.full(n_hp, 6.0, dtype=np.float32)
        parts_meta["hub"].setdefault("scalars", {})["patch_id"] = {
            "label": "Semantic CFD Zone",
            "min": 0.0,
            "max": 8.0,
            "display_min": 0.0,
            "display_max": 8.0,
        }

    cav_info = _polydata_to_arrays(
        overlays.get("cavity"),
        "cavity",
        arrays,
        {"Cavity Thickness [mm]": "cavity_thickness_mm"},
    )
    if cav_info:
        parts_meta["cavity"] = cav_info

    for ov_name in (
        "tip_vortices", "hub_vortex", "nozzle", "nozzle_cutaway", "nozzle_throat",
        "nozzle_throat_cutaway", "nozzle_struts", "pbcf", "pss", "rudder", "rudder_stock",
    ):
        cr_deg = 26.0 if (ov_name.startswith("nozzle") or ov_name.startswith("rudder")) else None
        ov_info = _polydata_to_arrays(overlays.get(ov_name), ov_name, arrays, crease_deg=cr_deg)
        if ov_info:
            parts_meta[ov_name] = ov_info

    _to_view, s_view, _c_mod = _make_to_view_fn(geom, offset_cfd_to_model, view_scale, model_disk_cfd)
    c_ship = np.asarray(geom.disk_center_cfd_m, dtype=float).reshape(1, 3)
    spin_origin = _to_view(c_ship)[0].tolist()
    spin_fwd = _to_view(c_ship + np.array([[-1.0, 0.0, 0.0]]))[0] - np.asarray(spin_origin)
    norm_ax = float(np.linalg.norm(spin_fwd)) or 1.0
    spin_axis = (spin_fwd / norm_ax).tolist()

    rud_mode = str(getattr(rudder_spec, "mode", "none") or "none").strip().lower() if rudder_spec is not None else "none"
    meta = {
        "loaded": bool(parts_meta),
        "kind": str(getattr(geom, "kind", "fpp") or "fpp").lower(),
        "is_cpp": str(getattr(geom, "kind", "fpp") or "fpp").lower() == "cpp",
        "pitch_preview_deg": float(pitch_preview_deg),
        "Z": int(geom.Z),
        "D_ship_m": float(geom.D_m),
        "D_view_m": float(geom.D_m) / max(float(s_view), 1e-9),
        "hand": str(geom.hand),
        "hub_ratio": float(geom.hub_ratio),
        "AE_A0": float(geom.expanded_area_ratio),
        "P_D_07R": float(geom.pitch_07_over_D),
        "skew_tip_deg": float(geom.skew_tip_deg),
        "has_rudder": bool("rudder" in parts_meta or rud_mode == "steerable_nozzle"),
        "rudder_mode": rud_mode,
        "helm_deg": float(helm_preview_deg),
        "spin_origin": [float(x) for x in spin_origin],
        "spin_axis": [float(x) for x in spin_axis],
        "twin_mirror_port": bool(twin_mirror_port and abs(float(spin_origin[1])) > 1e-5),
        "parts": parts_meta,
    }
    return pack_binary_bundle(meta, arrays)


def _build_fast_axisymmetric_hub_buffers(
    hub_x_m: np.ndarray,
    hub_r_m: np.ndarray,
    disk_center_cfd_m: Sequence[float],
    *,
    n_theta: int = 44,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-0.2ms pure NumPy closed axisymmetric hub revolution mesh (zero PyVista/VTK overhead)."""
    hx = np.asarray(hub_x_m, dtype=np.float64).ravel()
    hr = np.maximum(np.asarray(hub_r_m, dtype=np.float64).ravel(), 1.0e-5)
    nx = len(hx)
    nt = int(n_theta)
    th = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)
    st = np.sin(th)
    ct = np.cos(th)
    cx, cy, cz = float(disk_center_cfd_m[0]), float(disk_center_cfd_m[1]), float(disk_center_cfd_m[2])

    xx = cx + np.repeat(hx[:, None], nt, axis=1)
    yy = cy + hr[:, None] * st[None, :]
    zz = cz + hr[:, None] * ct[None, :]
    ring_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    cap_fwd = np.array([[cx + float(hx[0]), cy, cz]], dtype=np.float64)
    cap_aft = np.array([[cx + float(hx[-1]), cy, cz]], dtype=np.float64)
    pts = np.vstack([ring_pts, cap_fwd, cap_aft]).astype(np.float32)

    ii = np.arange(nx - 1)[:, None]
    jj = np.arange(nt)[None, :]
    jj_next = (jj + 1) % nt
    a = ii * nt + jj
    b = ii * nt + jj_next
    c = (ii + 1) * nt + jj_next
    d = (ii + 1) * nt + jj
    t1 = np.stack([a, c, b], axis=-1).reshape(-1, 3)
    t2 = np.stack([a, d, c], axis=-1).reshape(-1, 3)

    id_fwd = nx * nt
    id_aft = nx * nt + 1
    j_arr = np.arange(nt)
    jn_arr = (j_arr + 1) % nt
    cap_f_tris = np.column_stack([np.full(nt, id_fwd), j_arr, jn_arr])
    base_last = (nx - 1) * nt
    cap_a_tris = np.column_stack([np.full(nt, id_aft), base_last + jn_arr, base_last + j_arr])

    tris = np.vstack([t1, t2, cap_f_tris, cap_a_tris]).astype(np.uint32)
    nrm = _compute_vertex_normals(pts, tris)
    return pts, nrm, tris


def encode_jit_drag_rotor_scene(
    jit_out: Dict[str, Any],
    nurbs_params: Any,
    *,
    hub_x_m: Optional[np.ndarray] = None,
    hub_r_m: Optional[np.ndarray] = None,
    disk_center_cfd_m: Sequence[float] = (0.0, 0.0, 0.0),
    offset_cfd_to_model: np.ndarray = np.zeros(3),
    view_scale: float = 1.0,
    model_disk_cfd: Optional[np.ndarray] = None,
    kind: str = "fpp",
    pitch_preview_deg: float = 0.0,
    twin_mirror_port: bool = False,
    total_server_ms: Optional[float] = None,
) -> bytes:
    """Zero-PyVista sub-2ms `HRBS` v1 binary encoder for `< 50 ms` persistent `@jax.jit` live dragging."""
    p_dict = nurbs_params.as_dict() if hasattr(nurbs_params, "as_dict") else dict(nurbs_params)
    D_m = float(p_dict.get("D_m", 3.6))
    xh = float(p_dict.get("hub_ratio", 0.18))
    Z = int(p_dict.get("Z", 5))

    off = np.asarray(offset_cfd_to_model, dtype=np.float32).reshape(1, 3)
    s_view = max(float(view_scale or 1.0), 1.0e-9)
    c_ship = np.asarray(disk_center_cfd_m, dtype=np.float32).reshape(1, 3)
    c_mod = (
        np.asarray(model_disk_cfd, dtype=np.float32).reshape(1, 3)
        if model_disk_cfd is not None
        else (c_ship / np.float32(s_view))
    )
    shift_view = c_mod + off

    b_pts_cfd = np.asarray(jit_out["blades_positions_cfd"], dtype=np.float32)
    b_pts = (b_pts_cfd - c_ship) / np.float32(s_view) + shift_view
    b_nrm = np.asarray(jit_out["blades_normals_cfd"], dtype=np.float32)
    b_idx = np.asarray(jit_out["blades_indices"], dtype=np.uint32)

    if hub_x_m is None or hub_r_m is None or len(hub_x_m) < 2:
        r_h = 0.5 * D_m * xh
        hx = np.linspace(-0.42 * D_m * xh * 2.2, 0.52 * D_m * xh * 2.4, 24)
        u_h = (hx - hx[0]) / max(hx[-1] - hx[0], 1e-6)
        hr = r_h * np.where(u_h > 0.72, np.sqrt(np.maximum(1.0 - ((u_h - 0.72) / 0.285) ** 2, 0.02)), 1.0 - 0.08 * (1.0 - u_h) ** 2)
    else:
        hx = np.asarray(hub_x_m, dtype=np.float64)
        hr = np.asarray(hub_r_m, dtype=np.float64)

    h_pts_cfd, h_nrm, h_idx = _build_fast_axisymmetric_hub_buffers(hx, hr, disk_center_cfd_m)
    h_pts = (h_pts_cfd - c_ship) / np.float32(s_view) + shift_view

    arrays: Dict[str, np.ndarray] = {
        "blades_positions": b_pts,
        "blades_normals": b_nrm,
        "blades_indices": b_idx,
        "blades_mean_H": np.asarray(jit_out["blades_mean_H"], dtype=np.float32),
        "blades_gaussian_K": np.asarray(jit_out["blades_gaussian_K"], dtype=np.float32),
        "blades_jax_sensitivity": np.asarray(jit_out["blades_jax_sensitivity"], dtype=np.float32),
        "blades_patch_id": np.asarray(jit_out["blades_patch_id"], dtype=np.float32),
        "blades_r_over_R": np.asarray(jit_out["blades_r_over_R"], dtype=np.float32),
        "blades_thickness_mm": np.asarray(jit_out["blades_thickness_mm"], dtype=np.float32),
        "hub_positions": h_pts,
        "hub_normals": h_nrm,
        "hub_indices": h_idx,
        "hub_patch_id": np.full(len(h_pts), 6.0, dtype=np.float32),
    }

    scalars_meta = {
        "r_over_R": _scalar_bounds_dict(arrays["blades_r_over_R"], "r / R", "r_over_R"),
        "thickness_mm": _scalar_bounds_dict(arrays["blades_thickness_mm"], "Thickness [mm]", "thickness_mm"),
        "mean_H": _scalar_bounds_dict(arrays["blades_mean_H"], "Mean Curvature H [1/m]", "mean_H"),
        "gaussian_K": _scalar_bounds_dict(arrays["blades_gaussian_K"], "Gaussian Curvature K [1/m²]", "gaussian_K"),
        "jax_sensitivity": _scalar_bounds_dict(arrays["blades_jax_sensitivity"], "n · ∂S/∂p_k", "jax_sensitivity"),
        "patch_id": {"label": "Semantic CFD Zone", "min": 0.0, "max": 8.0, "display_min": 0.0, "display_max": 8.0},
    }

    spin_origin = shift_view[0].tolist()
    meta = {
        "loaded": True,
        "jit_drag": True,
        "eval_time_ms": round(float(jit_out["eval_time_ms"]), 3),
        "total_server_ms": round(float(total_server_ms if total_server_ms is not None else jit_out["eval_time_ms"]), 3),
        "active_param_idx": int(jit_out["active_param_idx"]),
        "kind": str(kind or "fpp").lower(),
        "is_cpp": str(kind or "fpp").lower() == "cpp",
        "pitch_preview_deg": float(pitch_preview_deg),
        "Z": Z,
        "D_ship_m": D_m,
        "D_view_m": D_m / s_view,
        "hand": str(p_dict.get("hand", "right")),
        "hub_ratio": xh,
        "AE_A0": float(p_dict.get("ae_a0", 0.62)),
        "P_D_07R": float(p_dict.get("pd_07", 1.02)),
        "skew_tip_deg": float((p_dict.get("skew_ctrl_deg") or [0.0])[-1]),
        "spin_origin": [float(x) for x in spin_origin],
        "spin_axis": [-1.0, 0.0, 0.0],
        "twin_mirror_port": bool(twin_mirror_port and abs(float(spin_origin[1])) > 1e-5),
        "nurbs": {
            "params": p_dict,
            "greville_u": jit_out["greville_u"],
            "greville_r_over_R": jit_out["greville_r_over_R"],
            "curves": jit_out["curves"],
            "fairness_energy": round(float(jit_out["fairness_energy"]), 5),
        },
        "parts": {
            "blades": {
                "vertexCount": int(len(b_pts)),
                "triangleCount": int(len(b_idx)),
                "bounds": [b_pts.min(axis=0).tolist(), b_pts.max(axis=0).tolist()],
                "scalars": scalars_meta,
            },
            "hub": {
                "vertexCount": int(len(h_pts)),
                "triangleCount": int(len(h_idx)),
                "bounds": [h_pts.min(axis=0).tolist(), h_pts.max(axis=0).tolist()],
                "scalars": {},
            },
        },
    }
    return pack_binary_bundle(meta, arrays)


def _scalar_bounds_dict(arr_s: np.ndarray, label: str, key_name: str = "") -> Dict[str, Any]:
    fin = arr_s[np.isfinite(arr_s)]
    if fin.size == 0:
        return {"label": label, "min": 0.0, "max": 1.0, "display_min": 0.0, "display_max": 1.0}
    rmin = float(np.min(fin))
    rmax = float(np.max(fin))
    if fin.size >= 20:
        p2 = float(np.percentile(fin, 2.0))
        p98 = float(np.percentile(fin, 98.0))
        if "cp" in key_name:
            dmin = max(p2, -1.5)
            dmax = min(max(p98, 0.25), 1.05)
        elif p98 > p2 and (rmax - rmin) > 2.2 * (p98 - p2):
            dmin, dmax = p2, p98
        else:
            dmin, dmax = rmin, rmax
    else:
        dmin, dmax = rmin, rmax
    return {"label": label, "min": rmin, "max": rmax, "display_min": dmin, "display_max": dmax}


def encode_cfd_post_scene(work_dir: Path, offset_cfd_to_model: np.ndarray) -> bytes:
    """Encode post-processed 3D CFD free-surface elevation, hull Cp/y+/Pressure/WallShear/VOF maps,
    and Fluent polyhedral hull surface edges from ``post/surfaces_3d.npz`` (with ``.vtp`` fallback).
    """
    arrays: Dict[str, np.ndarray] = {}
    post_dir = Path(work_dir) / "post"
    npz_path = post_dir / "surfaces_3d.npz"
    off = np.asarray(offset_cfd_to_model, dtype=np.float32).reshape(1, 3)

    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as d:
            keys = set(d.files)
            meta: Dict[str, Any] = {
                "available": False,
                "y_sym_model": float(off[0, 1]),
                "is_half_domain_cfd": False,
                "layers": {},
            }

            fs_tri_key = "fs_triangles" if "fs_triangles" in keys else ("fs_faces" if "fs_faces" in keys else None)
            if "fs_vertices" in keys and fs_tri_key is not None:
                fsv_cfd = np.asarray(d["fs_vertices"], dtype=np.float32)
                fsv = fsv_cfd + off
                fsf = np.asarray(d[fs_tri_key], dtype=np.uint32)
                if len(fsv) >= 3 and len(fsf) >= 1:
                    elev = fsv_cfd[:, 2].copy()
                    arrays["fs_positions"] = fsv
                    arrays["fs_normals"] = _compute_vertex_normals(fsv, fsf)
                    arrays["fs_indices"] = fsf
                    arrays["fs_elevation_m"] = elev
                    eb = _scalar_bounds_dict(elev, "Wave Elevation ζ [m]", "elev")
                    if float(np.min(fsv_cfd[:, 1])) >= -1.0e-3 * max(float(np.ptp(fsv_cfd[:, 0])), 1.0):
                        meta["is_half_domain_cfd"] = True
                    meta["layers"]["free_surface"] = {
                        "vertexCount": int(len(fsv)),
                        "triangleCount": int(len(fsf)),
                        **eb,
                    }

            hull_tri_key = "hull_triangles" if "hull_triangles" in keys else ("hull_faces" if "hull_faces" in keys else None)
            if "hull_vertices" in keys and hull_tri_key is not None:
                hv_cfd = np.asarray(d["hull_vertices"], dtype=np.float32)
                hv = hv_cfd + off
                hf = np.asarray(d[hull_tri_key], dtype=np.uint32)
                if len(hv) >= 3 and len(hf) >= 1:
                    arrays["cfd_hull_positions"] = hv
                    arrays["cfd_hull_normals"] = _compute_vertex_normals(hv, hf)
                    arrays["cfd_hull_indices"] = hf
                    if float(np.min(hv_cfd[:, 1])) >= -1.0e-3 * max(float(np.ptp(hv_cfd[:, 0])), 1.0):
                        meta["is_half_domain_cfd"] = True

                    edge_count = 0
                    if "hull_edges" in keys:
                        he = np.asarray(d["hull_edges"], dtype=np.int64)
                        if he.ndim == 2 and he.shape[1] == 2 and len(he) > 0:
                            arrays["cfd_hull_edges"] = hv[he.ravel()].astype(np.float32)
                            edge_count = int(len(he))

                    h_scalars: Dict[str, Any] = {}
                    scalar_defs = (
                        ("hull_cp", "Surface Cp"),
                        ("hull_yplus", "Wall y+"),
                        ("hull_pressure", "Dynamic Pressure [Pa]"),
                        ("hull_wall_shear", "Wall Shear τ_w [Pa]"),
                        ("hull_vof", "Water Fraction α_w"),
                    )
                    for k_npz, label in scalar_defs:
                        if k_npz in keys and len(d[k_npz]) == len(hv):
                            arr_s = np.asarray(d[k_npz], dtype=np.float32).ravel()
                            arrays[f"cfd_{k_npz}"] = arr_s
                            h_scalars[k_npz] = _scalar_bounds_dict(arr_s, label, k_npz)

                    meta["layers"]["cfd_hull"] = {
                        "vertexCount": int(len(hv)),
                        "triangleCount": int(len(hf)),
                        "edgeCount": edge_count,
                        "scalars": h_scalars,
                    }

            if "waterline_vertices" in keys:
                wlv = np.asarray(d["waterline_vertices"], dtype=np.float32)
                if wlv.ndim == 2 and wlv.shape[1] == 3 and len(wlv) >= 2:
                    arrays["cfd_waterline_positions"] = wlv + off
                    meta["layers"]["waterline"] = {"pointCount": int(len(wlv))}

            meta["available"] = bool(meta["layers"])
            return pack_binary_bundle(meta, arrays)

    # Fallback: read PyVista/VTK .vtp files directly when surfaces_3d.npz was not written
    fs_vtp = post_dir / "free_surface.vtp"
    hf_vtp = post_dir / "hull_fields.vtp"
    if not fs_vtp.is_file() and not hf_vtp.is_file():
        return pack_binary_bundle({"available": False}, arrays)

    try:
        import pyvista as pv

        meta_vtp: Dict[str, Any] = {
            "available": False,
            "y_sym_model": float(off[0, 1]),
            "is_half_domain_cfd": False,
            "layers": {},
        }
        if fs_vtp.is_file():
            m_fs = pv.read(str(fs_vtp)).triangulate()
            if m_fs.n_points >= 3 and m_fs.n_cells >= 1:
                fsv_cfd = np.asarray(m_fs.points, dtype=np.float32)
                fsv = fsv_cfd + off
                fsf = np.asarray(m_fs.faces, dtype=np.int64).reshape(-1, 4)[:, 1:4].astype(np.uint32)
                elev = fsv_cfd[:, 2].copy()
                arrays["fs_positions"] = fsv
                arrays["fs_normals"] = _compute_vertex_normals(fsv, fsf)
                arrays["fs_indices"] = fsf
                arrays["fs_elevation_m"] = elev
                if float(np.min(fsv_cfd[:, 1])) >= -1.0e-3 * max(float(np.ptp(fsv_cfd[:, 0])), 1.0):
                    meta_vtp["is_half_domain_cfd"] = True
                meta_vtp["layers"]["free_surface"] = {
                    "vertexCount": int(len(fsv)),
                    "triangleCount": int(len(fsf)),
                    **_scalar_bounds_dict(elev, "Wave Elevation ζ [m]", "elev"),
                }
        if hf_vtp.is_file():
            m_hf = pv.read(str(hf_vtp))
            pts_cfd = np.asarray(m_hf.points, dtype=np.float32)
            pts_h = pts_cfd + off
            tris_h, segs_h = _vtk_polys_to_tris_and_edges(pts_h, np.asarray(m_hf.faces, dtype=np.int64))
            if len(tris_h) >= 1:
                arrays["cfd_hull_positions"] = pts_h
                arrays["cfd_hull_normals"] = _compute_vertex_normals(pts_h, tris_h)
                arrays["cfd_hull_indices"] = tris_h
                arrays["cfd_hull_edges"] = segs_h
                if float(np.min(pts_cfd[:, 1])) >= -1.0e-3 * max(float(np.ptp(pts_cfd[:, 0])), 1.0):
                    meta_vtp["is_half_domain_cfd"] = True
                h_scalars_v: Dict[str, Any] = {}
                pdata = m_hf.point_data
                for pv_k, out_k, lbl in (
                    ("Cp", "hull_cp", "Surface Cp"),
                    ("yplus", "hull_yplus", "Wall y+"),
                    ("pressure", "hull_pressure", "Dynamic Pressure [Pa]"),
                    ("wall_shear", "hull_wall_shear", "Wall Shear τ_w [Pa]"),
                    ("vof", "hull_vof", "Water Fraction α_w"),
                ):
                    for cand_k in (pv_k, out_k, pv_k.lower()):
                        if cand_k in pdata and len(pdata[cand_k]) == len(pts_h):
                            arr_s = np.asarray(pdata[cand_k], dtype=np.float32).ravel()
                            arrays[f"cfd_{out_k}"] = arr_s
                            h_scalars_v[out_k] = _scalar_bounds_dict(arr_s, lbl, out_k)
                            break
                meta_vtp["layers"]["cfd_hull"] = {
                    "vertexCount": int(len(pts_h)),
                    "triangleCount": int(len(tris_h)),
                    "edgeCount": int(len(segs_h) // 2),
                    "scalars": h_scalars_v,
                }
        meta_vtp["available"] = bool(meta_vtp["layers"])
        return pack_binary_bundle(meta_vtp, arrays)
    except Exception:
        return pack_binary_bundle({"available": False}, arrays)


def _vtk_polys_to_tris_and_edges(
    pts: np.ndarray,
    poly_flat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a flat VTK polygon list ``[n0, i0, i1, ..., n1, j0, j1, ...]`` into fan triangles ``(T, 3)``
    and true polygon boundary line segments ``(E, 2, 3)`` (without internal fan diagonals!).
    """
    raw = np.asarray(poly_flat, dtype=np.int64).ravel()
    if len(raw) == 0 or len(pts) < 3:
        return np.empty((0, 3), dtype=np.uint32), np.empty((0, 3), dtype=np.float32)

    # Fast path if all polygons have identical vertex count (e.g. all triangles 3 or all quads 4)
    c0 = int(raw[0])
    if c0 in (3, 4) and len(raw) % (c0 + 1) == 0:
        grid = raw.reshape(-1, c0 + 1)
        if np.all(grid[:, 0] == c0):
            idx = grid[:, 1:]
            if c0 == 3:
                tris = idx.astype(np.uint32)
                ea = np.concatenate([idx[:, 0], idx[:, 1], idx[:, 2]])
                eb = np.concatenate([idx[:, 1], idx[:, 2], idx[:, 0]])
            else:
                tris = np.vstack([idx[:, [0, 1, 2]], idx[:, [0, 2, 3]]]).astype(np.uint32)
                ea = np.concatenate([idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]])
                eb = np.concatenate([idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 0]])
            u0, u1 = np.minimum(ea, eb), np.maximum(ea, eb)
            ek = u0 * max(len(pts), 1) + u1
            _, uniq = np.unique(ek, return_index=True)
            seg_pts = np.empty((2 * len(uniq), 3), dtype=np.float32)
            seg_pts[0::2] = pts[u0[uniq]]
            seg_pts[1::2] = pts[u1[uniq]]
            return tris, seg_pts

    # General mixed polyhedral/prism face loop (Fluent Mosaic poly-hexcore meshes!)
    tris_list: List[List[int]] = []
    edges_a: List[int] = []
    edges_b: List[int] = []
    pos = 0
    n_raw = len(raw)
    while pos < n_raw:
        cnt = int(raw[pos])
        if cnt < 3 or pos + 1 + cnt > n_raw:
            pos += max(cnt + 1, 1)
            continue
        cyc = raw[pos + 1 : pos + 1 + cnt]
        v0 = int(cyc[0])
        for k in range(1, cnt - 1):
            tris_list.append([v0, int(cyc[k]), int(cyc[k + 1])])
        for k in range(cnt):
            edges_a.append(int(cyc[k]))
            edges_b.append(int(cyc[(k + 1) % cnt]))
        pos += 1 + cnt

    if not tris_list:
        return np.empty((0, 3), dtype=np.uint32), np.empty((0, 3), dtype=np.float32)
    tris_arr = np.asarray(tris_list, dtype=np.uint32)
    ea_arr = np.asarray(edges_a, dtype=np.int64)
    eb_arr = np.asarray(edges_b, dtype=np.int64)
    u0, u1 = np.minimum(ea_arr, eb_arr), np.maximum(ea_arr, eb_arr)
    ek = u0 * max(len(pts), 1) + u1
    _, uniq = np.unique(ek, return_index=True)
    seg_pts = np.empty((2 * len(uniq), 3), dtype=np.float32)
    seg_pts[0::2] = pts[u0[uniq]]
    seg_pts[1::2] = pts[u1[uniq]]
    return tris_arr, seg_pts


def _build_graded_1d(lo: float, hi: float, focus_lo: float, focus_hi: float, dx_fine: float, dx_far: float, max_n: int = 72) -> np.ndarray:
    """Construct a smooth 1D graded coordinate vector refined across ``[focus_lo, focus_hi]`` with ``dx_fine``."""
    f0 = max(lo, min(hi, focus_lo))
    f1 = max(f0, min(hi, focus_hi))
    n_mid = int(np.clip(round((f1 - f0) / max(dx_fine, 1e-4)), 6, max_n // 2))
    mid = np.linspace(f0, f1, n_mid + 1)
    parts = [mid]
    if f0 > lo + 1e-6:
        n_l = int(np.clip(round((f0 - lo) / max(0.5 * (dx_fine + dx_far), 1e-4)), 4, max_n // 4))
        u = np.linspace(0.0, 1.0, n_l + 1)[:-1]
        parts.insert(0, f0 - (f0 - lo) * ((1.0 - u) ** 1.45))
    if hi > f1 + 1e-6:
        n_r = int(np.clip(round((hi - f1) / max(0.5 * (dx_fine + dx_far), 1e-4)), 5, max_n // 3))
        u = np.linspace(0.0, 1.0, n_r + 1)[1:]
        parts.append(f1 + (hi - f1) * (u ** 1.45))
    return np.unique(np.round(np.concatenate(parts), 7))


ALL_MESH_CUT_GROUPS = (
    "hull",
    "centre",
    "water",
    "station_x",
    "stations_rake",
    "boi_zones",
    "prop_disk",
    "outer",
)


def _points_inside_2d_loops(pts_uv: np.ndarray, segs_uv: np.ndarray) -> np.ndarray:
    """Vectorized Jordan even-odd point-in-polygon mask for ``(Q, 2)`` points vs ``(M, 2, 2)`` closed 2D segments."""
    if len(pts_uv) == 0 or len(segs_uv) < 3:
        return np.zeros(len(pts_uv), dtype=bool)
    u_q = pts_uv[:, 0:1]
    v_q = pts_uv[:, 1:2]
    u0 = segs_uv[:, 0, 0][None, :]
    v0 = segs_uv[:, 0, 1][None, :]
    u1 = segs_uv[:, 1, 0][None, :]
    v1 = segs_uv[:, 1, 1][None, :]
    dv = v1 - v0
    cond_v = (v0 > v_q) != (v1 > v_q)
    safe_dv = np.where(np.abs(dv) > 1e-12, dv, 1e-12)
    u_int = u0 + (v_q - v0) * (u1 - u0) / safe_dv
    crossings = np.sum(cond_v & (u_q < u_int), axis=1)
    return (crossings % 2) == 1


def _build_polar_disk_wireframe_cfd(
    cx: float,
    cy: float,
    cz: float,
    diameter: float,
    hub_diameter: float,
    n_radial: int = 8,
    n_circ: int = 36,
) -> np.ndarray:
    """Build crisp ``(2 * E, 3)`` float32 polar actuator-disk rings + radial spokes in CFD frame [m]."""
    r_out = max(0.5 * float(diameter), 0.005)
    r_in = float(np.clip(0.5 * float(hub_diameter), 0.08 * r_out, 0.75 * r_out))
    nr = int(np.clip(n_radial, 4, 18))
    nc = int(np.clip(n_circ, 16, 72))
    radii = np.linspace(r_in, r_out, nr + 1)
    thetas = np.linspace(0.0, 2.0 * np.pi, nc + 1)
    ct, st = np.cos(thetas), np.sin(thetas)
    segs: List[np.ndarray] = []
    # Concentric radial rings
    for r in radii:
        ys_r = cy + r * ct
        zs_r = cz + r * st
        xs_r = np.full_like(ys_r, cx)
        p_a = np.column_stack([xs_r[:-1], ys_r[:-1], zs_r[:-1]])
        p_b = np.column_stack([xs_r[1:], ys_r[1:], zs_r[1:]])
        ring_s = np.empty((2 * nc, 3), dtype=np.float32)
        ring_s[0::2] = p_a
        ring_s[1::2] = p_b
        segs.append(ring_s)
    # Azimuthal spokes (every 2nd or 3rd division if dense so disk stays crisp)
    spoke_step = 2 if nc >= 48 else 1
    th_sp = thetas[:-1:spoke_step]
    cs, ss = np.cos(th_sp), np.sin(th_sp)
    sp_a = np.column_stack([np.full_like(cs, cx), cy + r_in * cs, cz + r_in * ss])
    sp_b = np.column_stack([np.full_like(cs, cx), cy + r_out * cs, cz + r_out * ss])
    spoke_s = np.empty((2 * len(cs), 3), dtype=np.float32)
    spoke_s[0::2] = sp_a
    spoke_s[1::2] = sp_b
    segs.append(spoke_s)
    return np.vstack(segs).astype(np.float32)


def _compute_cut_bounds_and_presets(
    prj: Any,
    dom_cfd_bounds: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], Dict[str, Any]]:
    """Compute CFD-frame [m] cut slider bounds, 1-click naval station presets, and stern disk reference."""
    L = float(prj.L) if (prj is not None and getattr(prj, "hull", None) is not None) else 3.0
    T = float(prj.T) if (prj is not None and getattr(prj, "hull", None) is not None) else 0.16
    B = float(getattr(prj.hyd, "BWL", 0.0) or (0.12 * L)) if prj is not None else 0.36
    is_half = not bool(getattr(prj, "full_domain", True)) if prj is not None else False

    if dom_cfd_bounds is not None and len(dom_cfd_bounds) == 6:
        cb = {
            "x_min": round(float(dom_cfd_bounds[0]), 4),
            "x_max": round(float(dom_cfd_bounds[1]), 4),
            "y_min": round(float(dom_cfd_bounds[2]), 4),
            "y_max": round(float(dom_cfd_bounds[3]), 4),
            "z_min": round(float(dom_cfd_bounds[4]), 4),
            "z_max": round(float(dom_cfd_bounds[5]), 4),
        }
    elif prj is not None and getattr(prj, "hull", None) is not None:
        dm = prj.domain_model()
        off_c = np.asarray(prj.offset, dtype=float)
        cb = {
            "x_min": round(float(dm["x_min"] - off_c[0]), 4),
            "x_max": round(float(dm["x_max"] - off_c[0]), 4),
            "y_min": round(float(dm["y_min"] - off_c[1]), 4),
            "y_max": round(float(dm["y_max"] - off_c[1]), 4),
            "z_min": round(float(dm["z_min"] - off_c[2]), 4),
            "z_max": round(float(dm["z_max"] - off_c[2]), 4),
        }
    else:
        cb = {"x_min": -4.5, "x_max": 7.5, "y_min": -4.5, "y_max": 4.5, "z_min": -3.0, "z_max": 1.5}

    if prj is not None and getattr(prj, "hyd", None) is not None:
        x_bow = float(prj.hyd.x_bow - prj.x_mid)
        x_stern = float(prj.hyd.x_stern - prj.x_mid)
    else:
        x_bow = -0.5 * L
        x_stern = 0.5 * L

    disks_cfd: List[Dict[str, float]] = []
    if prj is not None and getattr(prj, "hull", None) is not None:
        with contextlib.suppress(Exception):
            for d in (prj.propeller_disks(compute=True) or []):
                disks_cfd.append({
                    "x": float(d.x),
                    "y": float(d.y),
                    "z": float(d.z),
                    "diameter": float(d.diameter),
                    "hub_diameter": float(d.hub_diameter),
                })
    if not disks_cfd:
        d_est = max(0.5 * T, 0.04)
        disks_cfd.append({
            "x": float(x_stern + 0.02 * L),
            "y": 0.0,
            "z": float(-0.62 * T),
            "diameter": d_est,
            "hub_diameter": 0.18 * d_est,
        })

    d0 = disks_cfd[0]
    x_prop = float(np.clip(d0["x"], cb["x_min"] + 0.01, cb["x_max"] - 0.01))
    y_prop = float(np.clip(abs(d0["y"]), cb["y_min"], cb["y_max"]))
    z_prop = float(np.clip(d0["z"], cb["z_min"] + 0.005, cb["z_max"] - 0.005))

    presets: List[Dict[str, Any]] = [
        {"axis": "x", "label": "Bow FP", "value": round(float(np.clip(x_bow + 0.04 * L, cb["x_min"], cb["x_max"])), 4)},
        {"axis": "x", "label": "Fwd Shldr", "value": round(float(np.clip(-0.25 * L, cb["x_min"], cb["x_max"])), 4)},
        {"axis": "x", "label": "Midship", "value": 0.0},
        {"axis": "x", "label": "Aft Shldr", "value": round(float(np.clip(0.28 * L, cb["x_min"], cb["x_max"])), 4)},
        {"axis": "x", "label": "Stern", "value": round(float(np.clip(x_stern - 0.02 * L, cb["x_min"], cb["x_max"])), 4)},
        {"axis": "x", "label": "Prop Plane", "value": round(x_prop, 4)},
        {"axis": "x", "label": "Near Wake", "value": round(float(np.clip(x_stern + 0.35 * L, cb["x_min"], cb["x_max"])), 4)},
        {"axis": "y", "label": "Center y=0", "value": 0.0},
        {"axis": "y", "label": "1/4 Beam", "value": round(float(np.clip(0.25 * B, cb["y_min"], cb["y_max"])), 4)},
        {"axis": "z", "label": "WL z=0", "value": 0.0},
        {"axis": "z", "label": "Shaft z", "value": round(z_prop, 4)},
        {"axis": "z", "label": "Keel -T", "value": round(float(np.clip(-0.98 * T, cb["z_min"], cb["z_max"])), 4)},
    ]
    if abs(y_prop) > 1e-3:
        presets.append({"axis": "y", "label": "Shaft y", "value": round(y_prop, 4)})

    ref_info = {
        "L": L,
        "T": T,
        "B": B,
        "is_half": is_half,
        "x_bow": x_bow,
        "x_stern": x_stern,
        "disks_cfd": disks_cfd,
    }
    return cb, presets, ref_info


def _plane_tint_quad_arrays(
    axis: str,
    coord_model: float,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a lightweight 2-triangle translucent plane quad in model frame for visual slice orientation."""
    if axis == "x":
        pts = np.array(
            [
                [coord_model, u_lo, v_lo],
                [coord_model, u_hi, v_lo],
                [coord_model, u_hi, v_hi],
                [coord_model, u_lo, v_hi],
            ],
            dtype=np.float32,
        )
    elif axis == "y":
        pts = np.array(
            [
                [u_lo, coord_model, v_lo],
                [u_hi, coord_model, v_lo],
                [u_hi, coord_model, v_hi],
                [u_lo, coord_model, v_hi],
            ],
            dtype=np.float32,
        )
    else:
        pts = np.array(
            [
                [u_lo, v_lo, coord_model],
                [u_hi, v_lo, coord_model],
                [u_hi, v_hi, coord_model],
                [u_lo, v_hi, coord_model],
            ],
            dtype=np.float32,
        )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    nrms = _compute_vertex_normals(pts, tris)
    return pts, nrms, tris


_PREMESH_HULL_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
_PREMESH_HULL_CACHE_LOCK = threading.Lock()


def _premesh_hull_geometry_key(mesh: Any) -> Tuple[Any, ...]:
    verts = np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float32))
    faces = np.ascontiguousarray(np.asarray(mesh.faces, dtype=np.int32))
    raw_bounds = getattr(mesh, "bounds", None)
    bnds = (
        tuple(np.round(np.asarray(raw_bounds, dtype=np.float64).ravel(), 6).tolist())
        if raw_bounds is not None
        else ()
    )
    digest = hashlib.blake2b(digest_size=16)
    digest.update(verts.tobytes())
    digest.update(faces.tobytes())
    return (verts.shape, faces.shape, bnds, digest.hexdigest())


def _adaptive_hexcore_plane_with_prisms(
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    plane: str,
    const_val: float,
    *,
    off_vec: np.ndarray,
    b_hull: np.ndarray,
    bois_list: List[Dict[str, Any]],
    disks_cfd: List[Dict[str, float]],
    face_sz: float,
    boi_sz: float,
    dx_far: float,
    z_wl: float,
    h1_fs: float,
    n_fs: int,
    gr_fs: float,
    segs_hull_2d: np.ndarray,
    extra_bl_3d: np.ndarray,
    bl_collar_thick: float = 0.0,
    max_cells: int = 8500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build a genuine 2:1 Mosaic octree/hexcore 2D cut-plane mesh refined inside active BOIs
    (Box, Cylinder, Kelvin Wedge), near the hull, across the VOF free-surface band, and around
    stern propeller disks, with hull interior + BL collar cutout and conformal prism rings."""
    span_u = max(u_hi - u_lo, 1e-4)
    span_v = max(v_hi - v_lo, 1e-4)
    base_h = max(min(dx_far, 0.22 * max(span_u, span_v)), 0.02 * max(span_u, span_v))
    nu0 = int(np.clip(round(span_u / base_h), 6, 36))
    nv0 = int(np.clip(round(span_v / base_h), 5, 28))
    u_edges = np.linspace(u_lo, u_hi, nu0 + 1)
    v_edges = np.linspace(v_lo, v_hi, nv0 + 1)
    U0, V0 = np.meshgrid(u_edges[:-1], v_edges[:-1], indexing="ij")
    U1, V1 = np.meshgrid(u_edges[1:], v_edges[1:], indexing="ij")
    rects = np.column_stack([U0.ravel(), U1.ravel(), V0.ravel(), V1.ravel()]).astype(np.float64)

    n_vis_fs = min(max(n_fs, 4), 14)
    dz_band = np.cumsum(max(h1_fs, 1e-4) * (gr_fs ** np.arange(n_vis_fs)))
    vof_half_band = float(dz_band[-1])

    # Pre-parse enabled BOIs in CFD coordinates
    parsed_bois: List[Dict[str, Any]] = []
    for bd in bois_list:
        sh = str(bd.get("shape") or "box")
        bsz = max(float(bd.get("size_mesh") or boi_sz), 0.25 * face_sz)
        if sh == "box" and bd.get("center") and bd.get("size"):
            yaw_r = np.radians(float(bd.get("yaw_deg") or 0.0))
            parsed_bois.append({
                "shape": "box",
                "c": np.asarray(bd["center"], dtype=np.float64),
                "h": 0.5 * np.asarray(bd["size"], dtype=np.float64),
                "cy": float(np.cos(-yaw_r)),
                "sy": float(np.sin(-yaw_r)),
                "sz": bsz,
            })
        elif sh == "cylinder" and bd.get("center"):
            parsed_bois.append({
                "shape": "cylinder",
                "c": np.asarray(bd["center"], dtype=np.float64),
                "r": float(bd.get("radius") or 0.25),
                "hh": 0.5 * float(bd.get("height") or 0.5),
                "ax": str(bd.get("axis") or "z").lower(),
                "sz": bsz,
            })
        elif sh == "wedge" and bd.get("apex"):
            zr = bd.get("z_range") or [-0.3, 0.2]
            parsed_bois.append({
                "shape": "wedge",
                "ap": [float(bd["apex"][0]), float(bd["apex"][1])],
                "len": float(bd.get("length") or 4.0),
                "tana": float(np.tan(np.radians(float(bd.get("half_angle_deg") or 19.47)))),
                "zlo": float(zr[0]),
                "zhi": float(zr[1]),
                "sz": bsz,
            })

    # Up to 4 levels of 2:1 quadtree hexcore refinement
    for _lvl in range(4):
        if len(rects) >= max_cells:
            break
        uc = 0.5 * (rects[:, 0] + rects[:, 1])
        vc = 0.5 * (rects[:, 2] + rects[:, 3])
        du = rects[:, 1] - rects[:, 0]
        dv = rects[:, 3] - rects[:, 2]
        cell_sz = np.maximum(du, dv)

        if plane == "xz":
            pts_m = np.column_stack([uc, np.full_like(uc, const_val), vc])
        elif plane == "yz":
            pts_m = np.column_stack([np.full_like(uc, const_val), uc, vc])
        else:
            pts_m = np.column_stack([uc, vc, np.full_like(uc, const_val)])
        pts_c = pts_m - off_vec.reshape(1, 3)

        h_tgt = np.full(len(rects), dx_far, dtype=np.float64)

        # Near-hull growth sizing (model frame bbox distance)
        dx_h = np.maximum(0.0, np.maximum(b_hull[0, 0] - pts_m[:, 0], pts_m[:, 0] - b_hull[1, 0]))
        dy_h = np.maximum(0.0, np.maximum(b_hull[0, 1] - pts_m[:, 1], pts_m[:, 1] - b_hull[1, 1]))
        dz_h = np.maximum(0.0, np.maximum(b_hull[0, 2] - pts_m[:, 2], pts_m[:, 2] - b_hull[1, 2]))
        d_hull = np.sqrt(dx_h * dx_h + dy_h * dy_h + dz_h * dz_h)
        h_tgt = np.minimum(h_tgt, max(face_sz * 2.2, 0.012 * span_u) + 0.24 * d_hull)

        # BOI volumetric sizing (CFD frame)
        for pb in parsed_bois:
            if pb["shape"] == "box":
                rel = pts_c - pb["c"]
                rx = rel[:, 0] * pb["cy"] - rel[:, 1] * pb["sy"]
                ry = rel[:, 0] * pb["sy"] + rel[:, 1] * pb["cy"]
                rz = rel[:, 2]
                in_b = (np.abs(rx) <= pb["h"][0]) & (np.abs(ry) <= pb["h"][1]) & (np.abs(rz) <= pb["h"][2])
                h_tgt = np.where(in_b, np.minimum(h_tgt, max(pb["sz"] * 1.15, 0.008 * span_u)), h_tgt)
            elif pb["shape"] == "cylinder":
                rel = pts_c - pb["c"]
                if pb["ax"] == "x":
                    in_c = (np.abs(rel[:, 0]) <= pb["hh"]) & (np.hypot(rel[:, 1], rel[:, 2]) <= pb["r"])
                elif pb["ax"] == "y":
                    in_c = (np.abs(rel[:, 1]) <= pb["hh"]) & (np.hypot(rel[:, 0], rel[:, 2]) <= pb["r"])
                else:
                    in_c = (np.abs(rel[:, 2]) <= pb["hh"]) & (np.hypot(rel[:, 0], rel[:, 1]) <= pb["r"])
                h_tgt = np.where(in_c, np.minimum(h_tgt, max(pb["sz"] * 1.15, 0.008 * span_u)), h_tgt)
            elif pb["shape"] == "wedge":
                dx_w = pts_c[:, 0] - pb["ap"][0]
                dy_w = np.abs(pts_c[:, 1] - pb["ap"][1])
                in_w = (
                    (dx_w >= 0.0)
                    & (dx_w <= pb["len"])
                    & (dy_w <= dx_w * pb["tana"] + 1e-4)
                    & (pts_c[:, 2] >= pb["zlo"])
                    & (pts_c[:, 2] <= pb["zhi"])
                )
                h_tgt = np.where(in_w, np.minimum(h_tgt, max(pb["sz"] * 1.15, 0.009 * span_u)), h_tgt)

        # Stern propeller disk local refinement
        for dk in disks_cfd:
            d_dk = np.sqrt(
                (pts_c[:, 0] - dk["x"]) ** 2 + (pts_c[:, 1] - dk["y"]) ** 2 + (pts_c[:, 2] - dk["z"]) ** 2
            )
            in_dk = d_dk <= 1.35 * dk["diameter"]
            h_tgt = np.where(in_dk, np.minimum(h_tgt, max(0.18 * dk["diameter"], 0.005 * span_u)), h_tgt)

        # VOF free-surface band refinement on vertical planes
        if plane in ("xz", "yz"):
            in_vof = np.abs(pts_m[:, 2] - z_wl) <= 1.35 * vof_half_band
            h_tgt = np.where(in_vof, np.minimum(h_tgt, max(boi_sz * 1.1, 0.012 * span_u)), h_tgt)

        need_split = cell_sz > 1.35 * h_tgt
        n_split = int(np.sum(need_split))
        if n_split == 0:
            break
        if len(rects) + 3 * n_split > max_cells:
            budget = max(0, (max_cells - len(rects)) // 3)
            if budget <= 0:
                break
            ratio = cell_sz / np.maximum(h_tgt, 1e-6)
            top_idx = np.argsort(-ratio)[:budget]
            need_split = np.zeros(len(rects), dtype=bool)
            need_split[top_idx] = True

        keep_r = rects[~need_split]
        sp = rects[need_split]
        um = 0.5 * (sp[:, 0] + sp[:, 1])
        vm = 0.5 * (sp[:, 2] + sp[:, 3])
        children = np.vstack([
            np.column_stack([sp[:, 0], um, sp[:, 2], vm]),
            np.column_stack([um, sp[:, 1], sp[:, 2], vm]),
            np.column_stack([sp[:, 0], um, vm, sp[:, 3]]),
            np.column_stack([um, sp[:, 1], vm, sp[:, 3]]),
        ])
        rects = np.vstack([keep_r, children]) if len(keep_r) else children

    # Carve out hull interior + conformal BL prism collar so hexcore cells meet outer prism ring cleanly
    if len(segs_hull_2d) >= 3 and len(rects) > 0:
        uc = 0.5 * (rects[:, 0] + rects[:, 1])
        vc = 0.5 * (rects[:, 2] + rects[:, 3])
        c_uv = np.column_stack([uc, vc])
        inside = _points_inside_2d_loops(c_uv, segs_hull_2d)
        if bl_collar_thick > 1e-6:
            # Distance from cell center to hull contour midpoints
            h_mids = 0.5 * (segs_hull_2d[:, 0, :] + segs_hull_2d[:, 1, :])
            if len(h_mids) > 180:
                h_mids = h_mids[:: max(1, len(h_mids) // 180)]
            d2 = np.min(
                (c_uv[:, None, 0] - h_mids[None, :, 0]) ** 2 + (c_uv[:, None, 1] - h_mids[None, :, 1]) ** 2,
                axis=1,
            )
            in_collar = d2 < (0.82 * bl_collar_thick) ** 2
            inside = inside | in_collar
        rects = rects[~inside]

    extra_vof_lines: List[np.ndarray] = []
    if plane in ("xz", "yz"):
        # Overlay crisp horizontal VOF free-surface prism lines at z_wl ± dz_band (outside hull!)
        z_lines = np.concatenate([z_wl - dz_band[::-1], [z_wl], z_wl + dz_band])
        z_lines = z_lines[(z_lines > v_lo + 1e-5) & (z_lines < v_hi - 1e-5)]
        n_samp = 96
        u_s = np.linspace(u_lo, u_hi, n_samp)
        for zl in z_lines:
            if len(segs_hull_2d) >= 3:
                mid_u = 0.5 * (u_s[:-1] + u_s[1:])
                in_h = _points_inside_2d_loops(np.column_stack([mid_u, np.full_like(mid_u, zl)]), segs_hull_2d)
            else:
                in_h = np.zeros(n_samp - 1, dtype=bool)
            ok_seg = ~in_h
            if np.any(ok_seg):
                ua, ub = u_s[:-1][ok_seg], u_s[1:][ok_seg]
                seg_v = np.empty((2 * len(ua), 3), dtype=np.float32)
                if plane == "xz":
                    seg_v[0::2] = np.column_stack([ua, np.full_like(ua, const_val), np.full_like(ua, zl)])
                    seg_v[1::2] = np.column_stack([ub, np.full_like(ub, const_val), np.full_like(ub, zl)])
                else:
                    seg_v[0::2] = np.column_stack([np.full_like(ua, const_val), ua, np.full_like(ua, zl)])
                    seg_v[1::2] = np.column_stack([np.full_like(ub, const_val), ub, np.full_like(ub, zl)])
                extra_vof_lines.append(seg_v)

    if len(rects) == 0:
        all_ex = [a for a in ([extra_bl_3d] if len(extra_bl_3d) else []) + extra_vof_lines if len(a)]
        ex_cat = np.vstack(all_ex) if all_ex else np.empty((0, 3), dtype=np.float32)
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), ex_cat, len(ex_cat) // 2

    nr = len(rects)
    u0, u1, v0, v1 = rects[:, 0], rects[:, 1], rects[:, 2], rects[:, 3]
    if plane == "xz":
        c_arr = np.full(nr, const_val)
        quad_pts = np.stack([
            np.column_stack([u0, c_arr, v0]),
            np.column_stack([u1, c_arr, v0]),
            np.column_stack([u1, c_arr, v1]),
            np.column_stack([u0, c_arr, v1]),
        ], axis=1).reshape(-1, 3).astype(np.float32)
    elif plane == "yz":
        c_arr = np.full(nr, const_val)
        quad_pts = np.stack([
            np.column_stack([c_arr, u0, v0]),
            np.column_stack([c_arr, u1, v0]),
            np.column_stack([c_arr, u1, v1]),
            np.column_stack([c_arr, u0, v1]),
        ], axis=1).reshape(-1, 3).astype(np.float32)
    else:
        c_arr = np.full(nr, const_val)
        quad_pts = np.stack([
            np.column_stack([u0, v0, c_arr]),
            np.column_stack([u1, v0, c_arr]),
            np.column_stack([u1, v1, c_arr]),
            np.column_stack([u0, v1, c_arr]),
        ], axis=1).reshape(-1, 3).astype(np.float32)

    base = (np.arange(nr, dtype=np.uint32) * 4)[:, None]
    tris_g = np.vstack([
        np.column_stack([base[:, 0], base[:, 0] + 1, base[:, 0] + 2]),
        np.column_stack([base[:, 0], base[:, 0] + 2, base[:, 0] + 3]),
    ]).astype(np.uint32)

    # Deduplicate shared axis-aligned edges via quantized endpoint keys
    e_a = np.vstack([quad_pts[0::4], quad_pts[1::4], quad_pts[2::4], quad_pts[3::4]])
    e_b = np.vstack([quad_pts[1::4], quad_pts[2::4], quad_pts[3::4], quad_pts[0::4]])
    segs_raw = np.empty((2 * len(e_a), 3), dtype=np.float32)
    segs_raw[0::2] = e_a
    segs_raw[1::2] = e_b

    parts_seg = [segs_raw]
    if len(extra_bl_3d) > 0:
        parts_seg.append(extra_bl_3d)
    if extra_vof_lines:
        parts_seg.extend(extra_vof_lines)
    return quad_pts, tris_g, np.vstack(parts_seg), int(nr)


def encode_fluent_mesh_preview(
    prj: Any,
    work_dir: Path,
    groups: Sequence[str] = ("hull", "centre", "water"),
    *,
    cut_x: Optional[float] = None,
    cut_y: Optional[float] = None,
    cut_z: Optional[float] = None,
    source_mode: str = "auto",
) -> bytes:
    """Encode 3D mesh inspection surfaces, arbitrary X/Y/Z volume cross-section cuts, 5-station frame rakes,
    BOI/Kelvin wake cuts, and stern propeller actuator-disk cuts as ``HRBS``:
    - ``source_mode='pre_mesh'``: ALWAYS synthesizes a live pre-solve Mosaic Poly-Hexcore + BOI + y+ BL Prism + VOF
      preview directly from current ``prj`` settings (< 80 ms, zero license, before creating a mesh!).
    - ``source_mode='fluent_h5'`` / ``'auto'``: Reads & slices exact Fluent HDF5 ``.msh.h5`` when present, falling
      back automatically to live ``pre_mesh`` preview when no ``.msh.h5`` exists yet!
    """
    from hullres import checks as checks_mod
    from hullres import meshview

    arrays: Dict[str, np.ndarray] = {}
    wanted = [g for g in ALL_MESH_CUT_GROUPS if g in set(groups)]
    off_vec = np.asarray(prj.offset, dtype=np.float32) if (prj is not None and getattr(prj, "hull", None) is not None) else np.zeros(3, dtype=np.float32)
    off = off_vec.reshape(1, 3)

    req_mode = str(source_mode or "auto").lower()
    ow_mrf_h5 = Path(work_dir) / "blade_design" / "rans_openwater" / "openwater_propeller.msh.h5"
    has_ow_mrf_h5 = ow_mrf_h5.is_file()
    bh_mrf_info = meshview.mesh_file_of(Path(work_dir) / "mrf_selfprop") if (Path(work_dir) / "mrf_selfprop").is_dir() else None
    has_bh_mrf_h5 = bool(bh_mrf_info and Path(bh_mrf_info["file"]).is_file())

    p_model_cur = str((((prj.cfg.get("propeller") or {}).get("model")) if prj is not None else "") or "").lower()
    active_h5_mode = "fluent_h5"
    if req_mode == "openwater_mrf" and has_ow_mrf_h5:
        ow_cc = None
        rep_ow_p = Path(work_dir) / "blade_design" / "rans_signoff_report.json"
        if rep_ow_p.is_file():
            with contextlib.suppress(Exception):
                ow_cc = json.loads(rep_ow_p.read_text(encoding="utf-8")).get("mesh_cells")
        m_info = {"file": ow_mrf_h5, "unit": "m", "cells": ow_cc, "manifest": {}}
        active_h5_mode = "openwater_mrf"
    elif has_bh_mrf_h5 and (req_mode == "behind_mrf" or (req_mode in ("auto", "fluent_h5") and p_model_cur in ("mrf_blade", "mrf", "blade_mrf"))):
        m_info = bh_mrf_info
        active_h5_mode = "behind_mrf"
    else:
        gw_info = meshview.mesh_file_of(work_dir)
        if gw_info:
            m_info = gw_info
            active_h5_mode = "behind_mrf" if p_model_cur in ("mrf_blade", "mrf", "blade_mrf") else "fluent_h5"
        elif bh_mrf_info:
            m_info = bh_mrf_info
            active_h5_mode = "behind_mrf"
        else:
            m_info = None
    has_saved_h5 = bool(m_info and Path(m_info["file"]).is_file())
    saved_h5_name = Path(m_info["file"]).name if has_saved_h5 and m_info else None

    # In 'auto' mode, verify that any saved .msh.h5 matches live domain symmetry, quality size_factor, and hull scale;
    # otherwise fall through to live Pre-Mesh preview so symmetry/refinement/scale changes reflect immediately!
    h5_matches_live_setup = True
    if has_saved_h5 and req_mode == "auto" and active_h5_mode == "fluent_h5" and prj is not None:
        man_d = (m_info.get("manifest") or {}) if isinstance(m_info, dict) else {}
        sym_live = str(getattr(prj, "symmetry_mode", "half") or "half").lower()
        sf_live = float(((prj.cfg.get("mesh") or {}).get("size_factor")) or 1.0)
        man_sym = str(man_d.get("symmetry") or "").lower()
        if man_sym in ("half", "full") and man_sym != sym_live:
            h5_matches_live_setup = False
        man_sf = man_d.get("size_factor")
        if man_sf is not None and abs(float(man_sf) - sf_live) > 0.12:
            h5_matches_live_setup = False
        if abs(float(getattr(prj, "trim_deg", 0.0) or 0.0)) > 0.12 or abs(float(getattr(prj, "heel_deg", 0.0) or 0.0)) > 0.12:
            h5_matches_live_setup = False
        hp_json = Path(work_dir) / "hydro" / "hull_params.json"
        if h5_matches_live_setup and hp_json.is_file() and getattr(prj, "hyd", None) is not None:
            with contextlib.suppress(Exception):
                hp_d = (json.loads(hp_json.read_text(encoding="utf-8")).get("hydrostatics") or {})
                l_hp = float(hp_d.get("LWL") or hp_d.get("L") or 0.0)
                t_hp = float(hp_d.get("T") or hp_d.get("draft") or 0.0)
                if l_hp > 1e-4 and abs(l_hp - float(prj.L)) / max(float(prj.L), 1e-4) > 0.06:
                    h5_matches_live_setup = False
                if t_hp > 1e-4 and abs(t_hp - float(prj.T)) / max(float(prj.T), 1e-4) > 0.06:
                    h5_matches_live_setup = False

    # 1. Check for real Fluent HDF5 .msh.h5 volume mesh in work_dir/mesh/ (unless explicitly in 'pre_mesh' preview mode!)
    if has_saved_h5 and req_mode != "pre_mesh" and (req_mode != "auto" or h5_matches_live_setup):
        m_path = Path(m_info["file"])
        unit = str(m_info.get("unit") or "m")
        try:
            bndry_wanted = [g for g in ("hull", "centre", "water", "outer") if g in wanted]
            # Only use boundary face zone for centre/water when cut_y / cut_z is at default 0.0!
            if "centre" in bndry_wanted and cut_y is not None and abs(float(cut_y)) > 1.0e-4:
                bndry_wanted.remove("centre")
            if "water" in bndry_wanted and cut_z is not None and abs(float(cut_z)) > 1.0e-4:
                bndry_wanted.remove("water")

            # Warm the single-slot HDF5 volume cache first so read_surfaces + all slice_volume_plane calls share 1 HDF5 read!
            factor_u = float(meshview.UNIT_FACTOR.get(str(unit).lower(), 1.0))
            meshview._load_or_cache_volume_tables(m_path, factor_u)
            surf = meshview.read_surfaces(m_path, groups=bndry_wanted, unit=unit)
            dom_bnds = surf.get("domain_bounds") or surf.get("bounds")
            cb, presets, ref = _compute_cut_bounds_and_presets(prj, dom_bnds)
            if active_h5_mode == "openwater_mrf":
                d_ow = ref["disks_cfd"][0]
                def_x = float(d_ow["x"]) if (cb["x_min"] <= float(d_ow["x"]) <= cb["x_max"]) else 0.35 * cb["x_min"] + 0.65 * cb["x_max"]
                def_y = float(d_ow["y"]) if (cb["y_min"] <= float(d_ow["y"]) <= cb["y_max"]) else 0.5 * (cb["y_min"] + cb["y_max"])
                def_z = float(d_ow["z"]) if (cb["z_min"] <= float(d_ow["z"]) <= cb["z_max"]) else 0.5 * (cb["z_min"] + cb["z_max"])
            elif active_h5_mode == "behind_mrf":
                d_bh = ref["disks_cfd"][0]
                def_x = float(d_bh["x"]) if (cb["x_min"] <= float(d_bh["x"]) <= cb["x_max"]) else 0.0
                def_y = 0.0
                def_z = 0.0
            else:
                def_x, def_y, def_z = 0.0, 0.0, 0.0
            eff_x = float(np.clip(def_x if cut_x is None else float(cut_x), cb["x_min"], cb["x_max"]))
            eff_y = float(np.clip(def_y if cut_y is None else float(cut_y), cb["y_min"], cb["y_max"]))
            eff_z = float(np.clip(def_z if cut_z is None else float(cut_z), cb["z_min"], cb["z_max"]))

            grp_meta: Dict[str, Any] = {}
            desc_groups: Dict[str, Any] = {}

            for key, g in (surf.get("groups") or {}).items():
                pts = np.asarray(g["points"], dtype=np.float32) + off
                tris, segs = _vtk_polys_to_tris_and_edges(pts, g["faces"])
                if len(tris) == 0 and len(segs) == 0:
                    continue
                if len(tris) > 0:
                    arrays[f"{key}_positions"] = pts
                    arrays[f"{key}_normals"] = _compute_vertex_normals(pts, tris)
                    arrays[f"{key}_indices"] = tris
                arrays[f"{key}_edges"] = segs
                grp_meta[key] = {
                    "label": g["label"],
                    "n_faces": int(g["n_faces"]),
                    "mean_size_mm": round(1000.0 * float(g.get("mean_size") or 0.0), 3),
                }
                desc_groups[key] = {
                    "label": g["label"],
                    "n_faces": int(g["n_faces"]),
                    "mean_size": float(g.get("mean_size") or 0.0),
                    "count_label": "faces",
                }

            def _add_h5_volume_slice(
                g_key: str,
                axis_s: str,
                c_cfd: float,
                label_s: str,
                clip_b: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
                add_tint_quad: bool = True,
            ) -> None:
                sl = meshview.slice_volume_plane(m_path, axis_s, c_cfd, unit=unit, clip_box=clip_b)
                segs_cfd = np.asarray(sl["edges"], dtype=np.float32)
                if len(segs_cfd) < 2:
                    return
                segs_mod = segs_cfd + off
                arrays[f"{g_key}_edges"] = segs_mod
                if add_tint_quad:
                    b0 = clip_b[0] if clip_b is not None else [cb["x_min"], cb["y_min"], cb["z_min"]]
                    b1 = clip_b[1] if clip_b is not None else [cb["x_max"], cb["y_max"], cb["z_max"]]
                    if axis_s == "x":
                        qp, qn, qt = _plane_tint_quad_arrays(
                            "x", c_cfd + float(off_vec[0]), b0[1] + float(off_vec[1]), b1[1] + float(off_vec[1]), b0[2] + float(off_vec[2]), b1[2] + float(off_vec[2])
                        )
                    elif axis_s == "y":
                        qp, qn, qt = _plane_tint_quad_arrays(
                            "y", c_cfd + float(off_vec[1]), b0[0] + float(off_vec[0]), b1[0] + float(off_vec[0]), b0[2] + float(off_vec[2]), b1[2] + float(off_vec[2])
                        )
                    else:
                        qp, qn, qt = _plane_tint_quad_arrays(
                            "z", c_cfd + float(off_vec[2]), b0[0] + float(off_vec[0]), b1[0] + float(off_vec[0]), b0[1] + float(off_vec[1]), b1[1] + float(off_vec[1])
                        )
                    arrays[f"{g_key}_positions"] = qp
                    arrays[f"{g_key}_normals"] = qn
                    arrays[f"{g_key}_indices"] = qt
                grp_meta[g_key] = {
                    "label": label_s,
                    "n_faces": int(sl["n_segments"]),
                    "mean_size_mm": round(1000.0 * float(sl["mean_size"]), 3),
                }
                desc_groups[g_key] = {
                    "label": label_s,
                    "n_faces": int(sl["n_segments"]),
                    "mean_size": float(sl["mean_size"]),
                    "count_label": "edges",
                }

            # Full-Domain centre plane (no 'midplane' boundary zone!) OR custom buttock offset cut_y != 0
            if "centre" in wanted and "centre" not in grp_meta:
                _add_h5_volume_slice("centre", "y", eff_y, f"Y-Buttock Volume Cut (y = {eff_y:+.3f} m)")

            # Custom depth Z-cut OR missing 'interface' zone
            if "water" in wanted and "water" not in grp_meta:
                _add_h5_volume_slice("water", "z", eff_z, f"Z-Depth Volume Cut (z = {eff_z:+.3f} m)")

            # Transverse X-Station volume slice (Hull BL Prisms + VOF Prisms + BOI Hexcore)
            if "station_x" in wanted:
                _add_h5_volume_slice("station_x", "x", eff_x, f"Transverse X-Station Cut (x = {eff_x:+.3f} m)")

            # 5-Frame Transverse Naval Station Rake along Hull + Stern Propeller Plane
            if "stations_rake" in wanted:
                L_r, T_r, B_r = ref["L"], ref["T"], ref["B"]
                x_prop_r = float(ref["disks_cfd"][0]["x"])
                rake_xs = [
                    float(np.clip(ref["x_bow"] + 0.08 * L_r, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
                    float(np.clip(-0.24 * L_r, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
                    0.0,
                    float(np.clip(0.26 * L_r, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
                    float(np.clip(x_prop_r, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
                ]
                y_half_win = max(2.2 * B_r, 0.30 * L_r)
                clip_rake = (
                    [cb["x_min"], max(cb["y_min"], -y_half_win), max(cb["z_min"], -2.4 * T_r)],
                    [cb["x_max"], min(cb["y_max"], y_half_win), min(cb["z_max"], 1.5 * T_r)],
                )
                rake_segs: List[np.ndarray] = []
                rake_szs: List[float] = []
                for rx in rake_xs:
                    sl_r = meshview.slice_volume_plane(m_path, "x", rx, unit=unit, clip_box=clip_rake)
                    if len(sl_r["edges"]) >= 2:
                        rake_segs.append(np.asarray(sl_r["edges"], dtype=np.float32) + off)
                        if sl_r["mean_size"] > 0:
                            rake_szs.append(float(sl_r["mean_size"]))
                if rake_segs:
                    all_rk = np.vstack(rake_segs)
                    arrays["stations_rake_edges"] = all_rk
                    ms_rk = float(np.median(rake_szs)) if rake_szs else 0.0
                    grp_meta["stations_rake"] = {
                        "label": "5-Frame Transverse Station Rake",
                        "n_faces": int(len(all_rk) // 2),
                        "mean_size_mm": round(1000.0 * ms_rk, 3),
                    }
                    desc_groups["stations_rake"] = {
                        "label": "5-Frame Rake",
                        "n_faces": int(len(all_rk) // 2),
                        "mean_size": ms_rk,
                        "count_label": "edges",
                    }

            # BOI & Kelvin Wake Mesh Cut (clipped strictly to active BOI envelopes)
            if "boi_zones" in wanted:
                bois_active = [b.to_dict() for b in getattr(prj, "bois", []) if getattr(b, "enabled", True)] if prj is not None else []
                bx0, bx1 = ref["x_bow"] - 0.15 * ref["L"], ref["x_stern"] + 1.5 * ref["L"]
                by1 = max(1.8 * ref["B"], 0.45 * ref["L"])
                bz0, bz1 = -1.4 * ref["T"], 1.1 * ref["T"]
                for bd in bois_active:
                    sh = str(bd.get("shape") or "box")
                    if sh == "box" and bd.get("center") and bd.get("size"):
                        c_b, s_b = bd["center"], bd["size"]
                        bx0 = min(bx0, float(c_b[0]) - 0.5 * float(s_b[0]))
                        bx1 = max(bx1, float(c_b[0]) + 0.5 * float(s_b[0]))
                        by1 = max(by1, abs(float(c_b[1])) + 0.5 * float(s_b[1]))
                        bz0 = min(bz0, float(c_b[2]) - 0.5 * float(s_b[2]))
                        bz1 = max(bz1, float(c_b[2]) + 0.5 * float(s_b[2]))
                    elif sh == "wedge" and bd.get("apex"):
                        ap = bd["apex"]
                        w_len = float(bd.get("length") or (2.0 * ref["L"]))
                        ha = np.radians(float(bd.get("half_angle_deg") or 19.47))
                        bx0 = min(bx0, float(ap[0]))
                        bx1 = max(bx1, float(ap[0]) + w_len)
                        by1 = max(by1, abs(float(ap[1])) + w_len * float(np.tan(ha)))
                        zr = bd.get("z_range") or [-ref["T"], ref["T"]]
                        bz0, bz1 = min(bz0, float(zr[0])), max(bz1, float(zr[1]))
                clip_boi = (
                    [max(cb["x_min"], bx0), max(cb["y_min"], -by1), max(cb["z_min"], bz0)],
                    [min(cb["x_max"], bx1), min(cb["y_max"], by1), min(cb["z_max"], bz1)],
                )
                sl_bz = meshview.slice_volume_plane(m_path, "z", eff_z, unit=unit, clip_box=clip_boi)
                sl_by = meshview.slice_volume_plane(m_path, "y", eff_y, unit=unit, clip_box=clip_boi)
                boi_parts = [np.asarray(s["edges"], dtype=np.float32) + off for s in (sl_bz, sl_by) if len(s["edges"]) >= 2]
                if boi_parts:
                    all_boi = np.vstack(boi_parts)
                    arrays["boi_zones_edges"] = all_boi
                    ms_boi = float(sl_bz["mean_size"] or sl_by["mean_size"] or 0.0)
                    grp_meta["boi_zones"] = {
                        "label": "BOI & Kelvin Wake Volume Cut",
                        "n_faces": int(len(all_boi) // 2),
                        "mean_size_mm": round(1000.0 * ms_boi, 3),
                    }
                    desc_groups["boi_zones"] = {
                        "label": "BOI cut",
                        "n_faces": int(len(all_boi) // 2),
                        "mean_size": ms_boi,
                        "count_label": "edges",
                    }

            # Stern Propeller Actuator Disk & Aperture Cut (Transverse x=x_prop + Horizontal z=z_prop + Polar Disk)
            if "prop_disk" in wanted:
                p_cfg = prj.propeller_cfg() if (prj is not None and hasattr(prj, "propeller_cfg")) else {}
                nr_d = int(p_cfg.get("n_radial") or 10)
                nc_d = int(p_cfg.get("n_circ") or 48)
                pd_parts: List[np.ndarray] = []
                pd_szs: List[float] = []
                for dk in ref["disks_cfd"]:
                    dx, dy, dz, dd, dh = dk["x"], dk["y"], dk["z"], dk["diameter"], dk["hub_diameter"]
                    win = max(1.65 * dd, 0.06 * ref["L"])
                    clip_dk = (
                        [max(cb["x_min"], dx - 1.2 * dd), max(cb["y_min"], dy - win), max(cb["z_min"], dz - win)],
                        [min(cb["x_max"], dx + 1.8 * dd), min(cb["y_max"], dy + win), min(cb["z_max"], min(0.25 * ref["T"], dz + win))],
                    )
                    sl_px = meshview.slice_volume_plane(m_path, "x", dx, unit=unit, clip_box=clip_dk)
                    sl_pz = meshview.slice_volume_plane(m_path, "z", dz, unit=unit, clip_box=clip_dk)
                    for sl_p in (sl_px, sl_pz):
                        if len(sl_p["edges"]) >= 2:
                            pd_parts.append(np.asarray(sl_p["edges"], dtype=np.float32) + off)
                            if sl_p["mean_size"] > 0:
                                pd_szs.append(float(sl_p["mean_size"]))
                    pd_parts.append(_build_polar_disk_wireframe_cfd(dx, dy, dz, dd, dh, nr_d, nc_d) + off)
                if pd_parts:
                    all_pd = np.vstack(pd_parts)
                    arrays["prop_disk_edges"] = all_pd
                    ms_pd = float(np.min(pd_szs)) if pd_szs else (0.05 * ref["disks_cfd"][0]["diameter"])
                    grp_meta["prop_disk"] = {
                        "label": "Propeller Disk & Stern Aperture Cut",
                        "n_faces": int(len(all_pd) // 2),
                        "mean_size_mm": round(1000.0 * ms_pd, 3),
                    }
                    desc_groups["prop_disk"] = {
                        "label": "prop disk cut",
                        "n_faces": int(len(all_pd) // 2),
                        "mean_size": ms_pd,
                        "count_label": "edges",
                    }

            surf_desc = {"cell_count": int(surf.get("cell_count") or 0), "groups": desc_groups}
            return pack_binary_bundle(
                {
                    "available": bool(grp_meta),
                    "source": "fluent_h5",
                    "source_mode": active_h5_mode,
                    "has_saved_h5": True,
                    "has_openwater_mrf_h5": has_ow_mrf_h5,
                    "has_behind_mrf_h5": has_bh_mrf_h5,
                    "saved_h5_file": m_path.name,
                    "mesh_file": m_path.name,
                    "cell_count": int(surf.get("cell_count") or 0),
                    "description": meshview.describe(surf_desc),
                    "groups": grp_meta,
                    "cut_bounds": cb,
                    "active_cuts": {"x": round(eff_x, 4), "y": round(eff_y, 4), "z": round(eff_z, 4)},
                    "cut_presets": presets,
                },
                arrays,
            )
        except Exception:
            pass

    # 2. Live Parametric Pre-Solve Sizing, Hull BL Prism & VOF Prism-Band Preview (instantaneous before Fluent!)
    if prj is None or prj.hull is None or prj.full is None:
        return pack_binary_bundle({"available": False, "source": "none"}, arrays)

    import trimesh

    cb, presets, ref = _compute_cut_bounds_and_presets(prj)
    eff_x = float(np.clip(0.0 if cut_x is None else float(cut_x), cb["x_min"], cb["x_max"]))
    eff_y = float(np.clip(0.0 if cut_y is None else float(cut_y), cb["y_min"], cb["y_max"]))
    eff_z = float(np.clip(0.0 if cut_z is None else float(cut_z), cb["z_min"], cb["z_max"]))

    mcfg = prj.cfg.get("mesh") or {}
    L, T, B = float(prj.L), float(prj.T), float(ref["B"])
    sf = float(mcfg.get("size_factor", 1.0) or 1.0)
    f_scale = (L / float(mcfg.get("reference_length", 3.014))) if mcfg.get("scale_with_length", True) else 1.0
    face_sz = float(mcfg.get("face_size_ship", 0.01)) * f_scale * sf
    boi_sz = max(float(mcfg.get("boi_size", 0.04)) * f_scale * sf, face_sz)
    h1_fs = float(mcfg.get("prism_first_height", 0.001)) * f_scale * sf
    n_fs = int(mcfg.get("prism_layers", 20) or 20)
    gr_fs = float(mcfg.get("prism_growth", 1.18) or 1.18)

    pd_hull = prj.prism_design()
    h1_hull = float(pd_hull.first_height) if pd_hull is not None else max(0.0012 * f_scale, 0.12 * face_sz)
    n_hull_bl = int(pd_hull.n_layers) if pd_hull is not None else 10
    gr_hull_bl = float(pd_hull.growth) if pd_hull is not None else 1.2

    dom = prj.domain_model()
    z_wl = float(prj.z_wl)
    y_sym = float(prj.offset[1])
    is_half = not bool(prj.full_domain)
    b_hull = prj.full.bounds
    grp_meta = {}
    used_solved_hull = False

    # 2a. Hull surface triangles + crisp wireframe cell edges
    if "hull" in wanted:
        npz_hull = Path(work_dir) / "post" / "surfaces_3d.npz"
        if (
            req_mode != "pre_mesh"
            and npz_hull.is_file()
            and 0.88 <= sf <= 1.12
            and abs(float(prj.trim_deg)) < 0.08
            and abs(float(prj.heel_deg)) < 0.08
        ):
            try:
                with np.load(npz_hull, allow_pickle=False) as d_npz:
                    if "hull_vertices" in d_npz.files and "hull_triangles" in d_npz.files:
                        hv_c = np.asarray(d_npz["hull_vertices"], dtype=np.float32)
                        l_npz = float(np.ptp(hv_c[:, 0]))
                        if abs(l_npz - L) <= 0.08 * max(L, 1e-4):
                            ht_c = np.asarray(d_npz["hull_triangles"], dtype=np.uint32)
                            he_c = np.asarray(d_npz["hull_edges"], dtype=np.int64) if "hull_edges" in d_npz.files else None
                            npz_is_half = float(np.min(hv_c[:, 1])) >= -1.0e-3 * max(l_npz, 1.0)
                            if is_half and not npz_is_half:
                                raise ValueError("Full-domain surfaces_3d.npz skipped when half-domain preview requested")
                            hv_m = hv_c + off
                            if not is_half and npz_is_half:
                                hv_port = hv_c.copy()
                                hv_port[:, 1] = -hv_port[:, 1]
                                hv_port = hv_port + off
                                n0 = len(hv_m)
                                hv_m = np.vstack([hv_m, hv_port])
                                ht_port = ht_c[:, [0, 2, 1]] + np.uint32(n0)
                                ht_c = np.vstack([ht_c, ht_port])
                                if he_c is not None and len(he_c) > 0:
                                    he_c = np.vstack([he_c, he_c + n0])
                            if he_c is not None and len(he_c) > 0:
                                segs_h = hv_m[he_c.ravel()].astype(np.float32)
                            else:
                                poly_h = np.column_stack([np.full(len(ht_c), 3, dtype=np.int64), ht_c]).ravel()
                                _, segs_h = _vtk_polys_to_tris_and_edges(hv_m, poly_h)
                            arrays["hull_positions"] = hv_m
                            arrays["hull_normals"] = _compute_vertex_normals(hv_m, ht_c)
                            arrays["hull_indices"] = ht_c
                            arrays["hull_edges"] = segs_h
                            grp_meta["hull"] = {
                                "label": "Fluent Polyhedral Hull Surface",
                                "n_faces": int(len(ht_c)),
                                "mean_size_mm": round(1000.0 * face_sz, 2),
                            }
                            used_solved_hull = True
            except Exception:
                used_solved_hull = False

        if not used_solved_hull:
            target_edge = float(np.clip(face_sz * 2.2, L * 0.006, L * 0.065))
            h_cache_key = (_premesh_hull_geometry_key(prj.full), bool(is_half), round(y_sym, 5), round(target_edge, 6))
            with _PREMESH_HULL_CACHE_LOCK:
                cached_h = _PREMESH_HULL_CACHE.get(h_cache_key)
                if cached_h is not None:
                    _PREMESH_HULL_CACHE.move_to_end(h_cache_key)
            if cached_h is not None:
                hv, hn_c, tris_h, segs_h = cached_h
            else:
                base_mesh = prj.full
                if is_half:
                    with contextlib.suppress(Exception):
                        sliced = trimesh.intersections.slice_mesh_plane(
                            base_mesh,
                            plane_normal=[0.0, 1.0, 0.0],
                            plane_origin=[0.0, y_sym - 1.0e-5, 0.0],
                            cap=False,
                        )
                        if sliced is not None and len(sliced.faces) >= 4:
                            base_mesh = sliced

                hv64 = np.asarray(base_mesh.vertices, dtype=np.float64)
                ht64 = np.asarray(base_mesh.faces, dtype=np.int64)
                with contextlib.suppress(Exception):
                    hv64, ht64 = trimesh.remesh.subdivide_to_size(hv64, ht64, max_edge=target_edge, max_iter=10)
                    if len(ht64) > 42000:
                        hv64 = np.asarray(base_mesh.vertices, dtype=np.float64)
                        ht64 = np.asarray(base_mesh.faces, dtype=np.int64)
                        hv64, ht64 = trimesh.remesh.subdivide_to_size(
                            hv64, ht64, max_edge=max(target_edge * 1.5, L * 0.011), max_iter=10
                        )

                hv = hv64.astype(np.float32)
                ht = ht64.astype(np.uint32)
                poly_h = np.column_stack([np.full(len(ht), 3, dtype=np.int64), ht]).ravel()
                tris_h, segs_h = _vtk_polys_to_tris_and_edges(hv, poly_h)
                hn_c = _compute_vertex_normals(hv, tris_h)
                with _PREMESH_HULL_CACHE_LOCK:
                    _PREMESH_HULL_CACHE[h_cache_key] = (hv, hn_c, tris_h, segs_h)
                    _PREMESH_HULL_CACHE.move_to_end(h_cache_key)
                    while len(_PREMESH_HULL_CACHE) > 8:
                        _PREMESH_HULL_CACHE.popitem(last=False)

            arrays["hull_positions"] = hv
            arrays["hull_normals"] = hn_c
            arrays["hull_indices"] = tris_h
            arrays["hull_edges"] = segs_h
            grp_meta["hull"] = {
                "label": f"Hull Surface Mesh ({'Half y≥0' if is_half else 'Full'})",
                "n_faces": int(len(tris_h)),
                "mean_size_mm": round(1000.0 * face_sz, 2),
            }

    # Graded x, y, z coordinates honoring Kelvin wake BOI & VOF free-surface prism band
    dx_vis = max(boi_sz * 1.25, 0.022 * L)
    dx_far = max(float(mcfg.get("max_size", 0.08)) * f_scale * sf * 2.1, 0.13 * L)
    xs = _build_graded_1d(dom["x_min"], dom["x_max"], float(b_hull[0, 0]) - 0.15 * L, float(b_hull[1, 0]) + 1.15 * L, dx_vis, dx_far, max_n=70)

    n_vis_fs = min(n_fs, 14)
    dz_band = np.cumsum(max(h1_fs, 0.0018 * T) * (gr_fs ** np.arange(n_vis_fs)))
    band_top = min(z_wl + float(dz_band[-1]), dom["z_max"] - 0.02 * T)
    band_bot = max(z_wl - float(dz_band[-1]), dom["z_min"] + 0.02 * T)
    z_fs_pts = np.concatenate([z_wl - dz_band[::-1], [z_wl], z_wl + dz_band])
    z_below = _build_graded_1d(dom["z_min"], band_bot, float(b_hull[0, 2]) - 0.5 * T, band_bot, dx_vis * 0.95, dx_far, max_n=20)[:-1]
    z_above = _build_graded_1d(band_top, dom["z_max"], band_top, band_top + 0.25 * T, dx_vis * 1.25, dx_far, max_n=14)[1:]
    zs = np.unique(np.round(np.concatenate([z_below, z_fs_pts, z_above]), 7))
    ys = _build_graded_1d(dom["y_min"], dom["y_max"], max(dom["y_min"], y_sym - 0.35 * L), y_sym + 0.35 * L, dx_vis * 0.85, dx_far, max_n=48)

    def _hull_section_and_prisms(plane_kind: str, const_model: float, add_prisms: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Slice ``prj.full`` on ``plane_kind`` ('yz', 'xz', 'xy') at ``const_model``; return ``(segs_2d, extra_3d_edges)``."""
        if plane_kind == "yz":
            p_nrm, p_org, uv_idx = [1.0, 0.0, 0.0], [const_model, 0.0, 0.0], (1, 2)
        elif plane_kind == "xz":
            p_nrm, p_org, uv_idx = [0.0, 1.0, 0.0], [0.0, const_model, 0.0], (0, 2)
        else:
            p_nrm, p_org, uv_idx = [0.0, 0.0, 1.0], [0.0, 0.0, const_model], (0, 1)

        raw_lines = None
        with contextlib.suppress(Exception):
            raw_lines = trimesh.intersections.mesh_plane(prj.full, plane_normal=p_nrm, plane_origin=p_org)
        if raw_lines is None or len(raw_lines) == 0:
            return np.empty((0, 2, 2), dtype=np.float64), np.empty((0, 3), dtype=np.float32)

        lines64 = np.asarray(raw_lines, dtype=np.float64)
        segs_uv = lines64[:, :, list(uv_idx)]  # (M, 2, 2)

        # Clip visible contour to y >= y_sym when in half-domain mode (keep full segs_uv for closed Jordan interior test!)
        vis_lines = lines64
        if is_half and plane_kind != "xz":
            mids_y = 0.5 * (lines64[:, 0, 1] + lines64[:, 1, 1])
            vis_lines = lines64[mids_y >= y_sym - 1e-5]
        if len(vis_lines) == 0:
            return segs_uv, np.empty((0, 3), dtype=np.float32)

        extra_parts: List[np.ndarray] = [vis_lines.reshape(-1, 3).astype(np.float32)]

        # Build conformal boundary-layer prism rings outward into the fluid!
        if add_prisms and len(vis_lines) >= 2:
            v_uv = vis_lines[:, :, list(uv_idx)]  # (Mv, 2, 2)
            tang = v_uv[:, 1, :] - v_uv[:, 0, :]
            t_len = np.linalg.norm(tang, axis=1, keepdims=True)
            valid = (t_len[:, 0] > 1e-7)
            if np.any(valid):
                v_uv = v_uv[valid]
                tang = tang[valid] / t_len[valid]
                n_perp = np.column_stack([-tang[:, 1], tang[:, 0]])
                mids_uv = 0.5 * (v_uv[:, 0, :] + v_uv[:, 1, :])
                probe_eps = max(0.004 * B, 2.0 * h1_hull, 1e-4)
                in_pos = _points_inside_2d_loops(mids_uv + probe_eps * n_perp, segs_uv)
                n_perp[in_pos] *= -1.0

                n_ring = min(max(n_hull_bl, 4), 8)
                bl_steps = np.cumsum(max(h1_hull, 0.0025 * T) * (gr_hull_bl ** np.arange(n_ring)))
                prev_a = v_uv[:, 0, :]
                for r_idx, dist_r in enumerate(bl_steps):
                    off_uv = dist_r * n_perp
                    ra = v_uv[:, 0, :] + off_uv
                    rb = v_uv[:, 1, :] + off_uv
                    ring_3d = np.empty((2 * len(ra), 3), dtype=np.float32)
                    if plane_kind == "yz":
                        ring_3d[0::2] = np.column_stack([np.full(len(ra), const_model), ra[:, 0], ra[:, 1]])
                        ring_3d[1::2] = np.column_stack([np.full(len(rb), const_model), rb[:, 0], rb[:, 1]])
                    elif plane_kind == "xz":
                        ring_3d[0::2] = np.column_stack([ra[:, 0], np.full(len(ra), const_model), ra[:, 1]])
                        ring_3d[1::2] = np.column_stack([rb[:, 0], np.full(len(rb), const_model), rb[:, 1]])
                    else:
                        ring_3d[0::2] = np.column_stack([ra[:, 0], ra[:, 1], np.full(len(ra), const_model)])
                        ring_3d[1::2] = np.column_stack([rb[:, 0], rb[:, 1], np.full(len(rb), const_model)])
                    extra_parts.append(ring_3d)

                    if r_idx == n_ring - 1:
                        # Wall-normal prism layer spokes from hull skin to outer BL edge
                        sp_step = max(1, len(ra) // 36)
                        sa, sb = v_uv[::sp_step, 0, :], ra[::sp_step]
                        sp_3d = np.empty((2 * len(sa), 3), dtype=np.float32)
                        if plane_kind == "yz":
                            sp_3d[0::2] = np.column_stack([np.full(len(sa), const_model), sa[:, 0], sa[:, 1]])
                            sp_3d[1::2] = np.column_stack([np.full(len(sb), const_model), sb[:, 0], sb[:, 1]])
                        elif plane_kind == "xz":
                            sp_3d[0::2] = np.column_stack([sa[:, 0], np.full(len(sa), const_model), sa[:, 1]])
                            sp_3d[1::2] = np.column_stack([sb[:, 0], np.full(len(sb), const_model), sb[:, 1]])
                        else:
                            sp_3d[0::2] = np.column_stack([sa[:, 0], sa[:, 1], np.full(len(sa), const_model)])
                            sp_3d[1::2] = np.column_stack([sb[:, 0], sb[:, 1], np.full(len(sb), const_model)])
                        extra_parts.append(sp_3d)
                    prev_a = ra
                _ = prev_a

        return segs_uv, np.vstack(extra_parts)

    def _rect_grid_with_hull_cutout(
        u_arr: np.ndarray,
        v_arr: np.ndarray,
        plane: str,
        const_val: float,
        carve_hull: bool = True,
        add_bl_rings: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        nu, nv = len(u_arr), len(v_arr)
        UU, VV = np.meshgrid(u_arr, v_arr, indexing="ij")
        if plane == "xz":
            pts_g = np.stack([UU, np.full_like(UU, const_val), VV], axis=-1).reshape(-1, 3).astype(np.float32)
            uv_idx = (0, 2)
        elif plane == "yz":
            pts_g = np.stack([np.full_like(UU, const_val), UU, VV], axis=-1).reshape(-1, 3).astype(np.float32)
            uv_idx = (1, 2)
        else:
            pts_g = np.stack([UU, VV, np.full_like(UU, const_val)], axis=-1).reshape(-1, 3).astype(np.float32)
            uv_idx = (0, 1)
        iu, iv = np.meshgrid(np.arange(nu - 1, dtype=np.int64), np.arange(nv - 1, dtype=np.int64), indexing="ij")
        p00 = (iu * nv + iv).ravel()

        segs_hull_2d = np.empty((0, 2, 2), dtype=np.float64)
        extra_bl_3d = np.empty((0, 3), dtype=np.float32)
        if carve_hull:
            segs_hull_2d, extra_bl_3d = _hull_section_and_prisms(plane, const_val, add_prisms=add_bl_rings)
            if len(segs_hull_2d) >= 3:
                c_mid_3d = 0.25 * (pts_g[p00] + pts_g[p00 + 1] + pts_g[p00 + nv + 1] + pts_g[p00 + nv])
                c_mid_uv = c_mid_3d[:, list(uv_idx)].astype(np.float64)
                inside_q = _points_inside_2d_loops(c_mid_uv, segs_hull_2d)
                p00 = p00[~inside_q]

        if len(p00) == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint32), extra_bl_3d, len(extra_bl_3d) // 2

        quads = np.column_stack([np.full_like(p00, 4), p00, p00 + 1, p00 + nv + 1, p00 + nv]).ravel()
        tris_g, segs_g = _vtk_polys_to_tris_and_edges(pts_g, quads)
        if len(extra_bl_3d) > 0:
            segs_g = np.vstack([segs_g, extra_bl_3d])
        return pts_g, tris_g, segs_g, int(len(p00))

    enabled_bois_dicts = [b.to_dict() for b in getattr(prj, "bois", []) if getattr(b, "enabled", True)]
    n_ring_bl = min(max(n_hull_bl, 4), 8)
    bl_total_collar = float(np.sum(max(h1_hull, 0.0025 * T) * (gr_hull_bl ** np.arange(n_ring_bl))))

    # 2b. Y-Buttock / Centerline Adaptive Mosaic Hexcore + VOF + BL Cut (y = y_sym + eff_y)
    if "centre" in wanted:
        y_cut_m = float(np.clip(y_sym + eff_y, dom["y_min"], dom["y_max"]))
        nudge_y = y_cut_m + (1.0e-4 * B if abs(eff_y) < 1e-5 else 0.0)
        s_hull_y, ex_bl_y = _hull_section_and_prisms("xz", nudge_y, add_prisms=True)
        cp_pts, cp_tris, cp_segs, cp_nf = _adaptive_hexcore_plane_with_prisms(
            dom["x_min"],
            dom["x_max"],
            dom["z_min"],
            dom["z_max"],
            "xz",
            nudge_y,
            off_vec=off_vec,
            b_hull=b_hull,
            bois_list=enabled_bois_dicts,
            disks_cfd=ref["disks_cfd"],
            face_sz=face_sz,
            boi_sz=boi_sz,
            dx_far=dx_far,
            z_wl=z_wl,
            h1_fs=h1_fs,
            n_fs=n_fs,
            gr_fs=gr_fs,
            segs_hull_2d=s_hull_y,
            extra_bl_3d=ex_bl_y,
            bl_collar_thick=bl_total_collar,
        )
        if len(cp_tris) > 0:
            arrays["centre_positions"] = cp_pts
            arrays["centre_normals"] = _compute_vertex_normals(cp_pts, cp_tris)
            arrays["centre_indices"] = cp_tris
        if len(cp_segs) > 0:
            arrays["centre_edges"] = cp_segs
            grp_meta["centre"] = {
                "label": f"Y-Buttock Cut (y = {eff_y:+.3f} m · Hexcore + VOF + BL)",
                "n_faces": cp_nf,
                "mean_size_mm": round(1000.0 * h1_fs, 3),
            }

    # 2c. Z-Waterplane / Depth Adaptive Mosaic Hexcore + Kelvin BOI + BL Cut (z = z_wl + eff_z)
    if "water" in wanted:
        z_cut_m = float(np.clip(z_wl + eff_z, dom["z_min"], dom["z_max"]))
        s_hull_z, ex_bl_z = _hull_section_and_prisms("xy", z_cut_m, add_prisms=True)
        wp_pts, wp_tris, wp_segs, wp_nf = _adaptive_hexcore_plane_with_prisms(
            dom["x_min"],
            dom["x_max"],
            dom["y_min"],
            dom["y_max"],
            "xy",
            z_cut_m,
            off_vec=off_vec,
            b_hull=b_hull,
            bois_list=enabled_bois_dicts,
            disks_cfd=ref["disks_cfd"],
            face_sz=face_sz,
            boi_sz=boi_sz,
            dx_far=dx_far,
            z_wl=z_wl,
            h1_fs=h1_fs,
            n_fs=n_fs,
            gr_fs=gr_fs,
            segs_hull_2d=s_hull_z,
            extra_bl_3d=ex_bl_z,
            bl_collar_thick=bl_total_collar,
        )
        if len(wp_tris) > 0:
            arrays["water_positions"] = wp_pts
            arrays["water_normals"] = _compute_vertex_normals(wp_pts, wp_tris)
            arrays["water_indices"] = wp_tris
        if len(wp_segs) > 0:
            arrays["water_edges"] = wp_segs
            grp_meta["water"] = {
                "label": f"Z-Waterplane Cut (z = {eff_z:+.3f} m · Kelvin BOI + BL)",
                "n_faces": wp_nf,
                "mean_size_mm": round(1000.0 * boi_sz, 2),
            }

    # 2d. Transverse X-Station Adaptive Mosaic Hexcore + y+ BL Prisms + VOF Cut (x = off_x + eff_x)
    if "station_x" in wanted:
        x_cut_m = float(np.clip(float(off_vec[0]) + eff_x, dom["x_min"], dom["x_max"]))
        s_hull_x, ex_bl_x = _hull_section_and_prisms("yz", x_cut_m, add_prisms=True)
        sx_pts, sx_tris, sx_segs, sx_nf = _adaptive_hexcore_plane_with_prisms(
            dom["y_min"],
            dom["y_max"],
            dom["z_min"],
            dom["z_max"],
            "yz",
            x_cut_m,
            off_vec=off_vec,
            b_hull=b_hull,
            bois_list=enabled_bois_dicts,
            disks_cfd=ref["disks_cfd"],
            face_sz=face_sz,
            boi_sz=boi_sz,
            dx_far=dx_far,
            z_wl=z_wl,
            h1_fs=h1_fs,
            n_fs=n_fs,
            gr_fs=gr_fs,
            segs_hull_2d=s_hull_x,
            extra_bl_3d=ex_bl_x,
            bl_collar_thick=bl_total_collar,
        )
        # Overlay stern actuator disk polar rings if station_x is near the propeller plane
        for dk in ref["disks_cfd"]:
            if abs(eff_x - dk["x"]) <= max(0.08 * L, 0.65 * dk["diameter"]):
                pol = _build_polar_disk_wireframe_cfd(eff_x, dk["y"], dk["z"], dk["diameter"], dk["hub_diameter"]) + off
                sx_segs = np.vstack([sx_segs, pol]) if len(sx_segs) else pol
        if len(sx_tris) > 0:
            arrays["station_x_positions"] = sx_pts
            arrays["station_x_normals"] = _compute_vertex_normals(sx_pts, sx_tris)
            arrays["station_x_indices"] = sx_tris
        if len(sx_segs) > 0:
            arrays["station_x_edges"] = sx_segs
            grp_meta["station_x"] = {
                "label": f"Transverse X-Station Cut (x = {eff_x:+.3f} m)",
                "n_faces": sx_nf,
                "mean_size_mm": round(1000.0 * h1_hull, 3),
            }

    # 2e. 5-Frame Transverse Naval Station Rake (Bow, Fwd Shoulder, Midship, Aft Shoulder, Stern/Prop Plane)
    if "stations_rake" in wanted:
        x_prop_r = float(ref["disks_cfd"][0]["x"])
        rake_cfd_xs = [
            float(np.clip(ref["x_bow"] + 0.08 * L, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
            float(np.clip(-0.24 * L, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
            0.0,
            float(np.clip(0.26 * L, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
            float(np.clip(x_prop_r, cb["x_min"] + 0.01, cb["x_max"] - 0.01)),
        ]
        y_win = max(2.0 * B, 0.26 * L)
        ys_rk = _build_graded_1d(
            max(dom["y_min"], y_sym - y_win),
            min(dom["y_max"], y_sym + y_win),
            max(dom["y_min"], y_sym - 0.85 * B),
            min(dom["y_max"], y_sym + 0.85 * B),
            max(face_sz * 1.5, 0.09 * B),
            boi_sz * 1.6,
            max_n=32,
        )
        zs_rk = zs[(zs >= max(dom["z_min"], z_wl - 2.1 * T)) & (zs <= min(dom["z_max"], z_wl + 1.35 * T))]
        if len(zs_rk) < 6:
            zs_rk = zs
        rk_segs_list: List[np.ndarray] = []
        rk_nf = 0
        for rcx in rake_cfd_xs:
            rx_m = float(off_vec[0]) + rcx
            _rp, _rt, r_seg, r_q = _rect_grid_with_hull_cutout(ys_rk, zs_rk, "yz", rx_m, carve_hull=True, add_bl_rings=True)
            if len(r_seg) > 0:
                rk_segs_list.append(r_seg)
                rk_nf += r_q
        if rk_segs_list:
            all_rk = np.vstack(rk_segs_list)
            arrays["stations_rake_edges"] = all_rk
            grp_meta["stations_rake"] = {
                "label": "5-Frame Transverse Station Rake",
                "n_faces": rk_nf,
                "mean_size_mm": round(1000.0 * face_sz, 2),
            }

    # 2f. BOI & Kelvin Wake Mesh Cut (Fine local refinement grids inside each enabled Box / Kelvin Wedge BOI)
    if "boi_zones" in wanted:
        boi_segs_all: List[np.ndarray] = []
        boi_faces_cnt = 0
        for b_obj in getattr(prj, "bois", []):
            if not getattr(b_obj, "enabled", True):
                continue
            bd = b_obj.to_dict()
            sh = str(bd.get("shape") or "box")
            bsz = max(float(bd.get("size_mesh") or boi_sz) * sf, 0.012 * L)
            if sh == "box" and bd.get("center") and bd.get("size"):
                c_m = np.asarray(bd["center"], dtype=float) + off_vec
                s_m = np.asarray(bd["size"], dtype=float)
                ux = np.linspace(c_m[0] - 0.5 * s_m[0], c_m[0] + 0.5 * s_m[0], int(np.clip(round(s_m[0] / bsz), 8, 48)) + 1)
                uy_lo = max(dom["y_min"], c_m[1] - 0.5 * s_m[1])
                uy_hi = min(dom["y_max"], c_m[1] + 0.5 * s_m[1])
                if uy_hi > uy_lo + 1e-5:
                    uy = np.linspace(uy_lo, uy_hi, int(np.clip(round((uy_hi - uy_lo) / bsz), 6, 32)) + 1)
                    _bp, _bt, b_seg, b_nf = _rect_grid_with_hull_cutout(ux, uy, "xy", z_wl, carve_hull=True, add_bl_rings=False)
                    if len(b_seg) > 0:
                        boi_segs_all.append(b_seg)
                        boi_faces_cnt += b_nf
            elif sh == "wedge" and bd.get("apex"):
                ap_m = [float(bd["apex"][0]) + float(off_vec[0]), float(bd["apex"][1]) + float(off_vec[1])]
                w_len = float(bd.get("length") or (2.0 * L))
                tan_a = float(np.tan(np.radians(float(bd.get("half_angle_deg") or 19.47))))
                n_wx = int(np.clip(round(w_len / max(bsz * 1.4, 0.03 * L)), 12, 44))
                wx_vals = np.linspace(ap_m[0], min(dom["x_max"], ap_m[0] + w_len), n_wx + 1)
                n_wy = 16
                s_param = np.linspace(0.0 if is_half else -1.0, 1.0, n_wy + 1)
                # Transverse & diverging Kelvin rays at z = z_wl
                w_lines: List[np.ndarray] = []
                for x_v in wx_vals:
                    hw = max((x_v - ap_m[0]) * tan_a, 0.02 * B)
                    y0_w = max(dom["y_min"], ap_m[1] + s_param[0] * hw)
                    y1_w = min(dom["y_max"], ap_m[1] + s_param[-1] * hw)
                    if y1_w > y0_w + 1e-5:
                        w_lines.append(np.array([[x_v, y0_w, z_wl], [x_v, y1_w, z_wl]], dtype=np.float32))
                for sp in s_param:
                    pts_ray = []
                    for x_v in wx_vals:
                        hw = max((x_v - ap_m[0]) * tan_a, 0.02 * B)
                        yv = float(np.clip(ap_m[1] + sp * hw, dom["y_min"], dom["y_max"]))
                        pts_ray.append([x_v, yv, z_wl])
                    arr_r = np.asarray(pts_ray, dtype=np.float32)
                    seg_r = np.empty((2 * (len(arr_r) - 1), 3), dtype=np.float32)
                    seg_r[0::2] = arr_r[:-1]
                    seg_r[1::2] = arr_r[1:]
                    w_lines.append(seg_r)
                if w_lines:
                    boi_segs_all.append(np.vstack(w_lines))
                    boi_faces_cnt += n_wx * n_wy
        if boi_segs_all:
            arrays["boi_zones_edges"] = np.vstack(boi_segs_all)
            grp_meta["boi_zones"] = {
                "label": "BOI & Kelvin 19.5° Wake Mesh Cut",
                "n_faces": boi_faces_cnt,
                "mean_size_mm": round(1000.0 * boi_sz, 2),
            }

    # 2g. Stern Propeller Actuator Disk & Aperture Cut (Polar Disk + Axial/Transverse Fine Stern Window)
    if "prop_disk" in wanted:
        p_cfg = prj.propeller_cfg() if hasattr(prj, "propeller_cfg") else {}
        nr_d = int(p_cfg.get("n_radial") or 12)
        nc_d = int(p_cfg.get("n_circ") or 48)
        pd_segs_list: List[np.ndarray] = []
        pd_nf = 0
        for dk in ref["disks_cfd"]:
            dx, dy, dz, dd, dh = dk["x"], dk["y"], dk["z"], dk["diameter"], dk["hub_diameter"]
            pd_segs_list.append(_build_polar_disk_wireframe_cfd(dx, dy, dz, dd, dh, nr_d, nc_d) + off)
            # Fine axial stern slipstream cut on z = dz_model and y = dy_model around disk
            dx_m, dy_m, dz_m = dx + float(off_vec[0]), dy + float(off_vec[1]), dz + float(off_vec[2])
            ux_p = np.linspace(dx_m - 0.9 * dd, min(dom["x_max"], dx_m + 1.8 * dd), 21)
            uy_p = np.linspace(max(dom["y_min"], dy_m - 1.2 * dd), min(dom["y_max"], dy_m + 1.2 * dd), 17)
            uz_p = np.linspace(max(dom["z_min"], dz_m - 1.2 * dd), min(z_wl, dz_m + 1.1 * dd), 17)
            if len(uy_p) >= 2 and uy_p[-1] > uy_p[0] + 1e-5:
                _pp, _pt, p_seg_z, p_q1 = _rect_grid_with_hull_cutout(ux_p, uy_p, "xy", dz_m, carve_hull=True, add_bl_rings=False)
                if len(p_seg_z) > 0:
                    pd_segs_list.append(p_seg_z)
                    pd_nf += p_q1
            if len(uz_p) >= 2 and uz_p[-1] > uz_p[0] + 1e-5:
                _pp2, _pt2, p_seg_y, p_q2 = _rect_grid_with_hull_cutout(ux_p, uz_p, "xz", dy_m, carve_hull=True, add_bl_rings=False)
                if len(p_seg_y) > 0:
                    pd_segs_list.append(p_seg_y)
                    pd_nf += p_q2
            pd_nf += nr_d * nc_d
        if pd_segs_list:
            arrays["prop_disk_edges"] = np.vstack(pd_segs_list)
            grp_meta["prop_disk"] = {
                "label": "Propeller Actuator Disk & Slipstream Cut",
                "n_faces": pd_nf,
                "mean_size_mm": round(1000.0 * (0.04 * ref["disks_cfd"][0]["diameter"]), 2),
            }

    # 2h. Outer Domain Far-Field Boundary Grid
    if "outer" in wanted:
        xs_c = xs[::2] if len(xs) > 24 else xs
        ys_c = ys[::2] if len(ys) > 18 else ys
        zs_c = zs[::2] if len(zs) > 20 else zs
        out_p_list, out_t_list, out_e_list = [], [], []
        v_acc = 0
        panels = [
            (ys_c, zs_c, "yz", dom["x_min"]),
            (ys_c, zs_c, "yz", dom["x_max"]),
            (xs_c, zs_c, "xz", dom["y_max"]),
            (xs_c, ys_c, "xy", dom["z_min"]),
        ]
        if not is_half:
            panels.append((xs_c, zs_c, "xz", dom["y_min"]))
        for ua, va, pl_k, cv in panels:
            pp, tt, ee, _nf_o = _rect_grid_with_hull_cutout(ua, va, pl_k, cv, carve_hull=False, add_bl_rings=False)
            if len(tt) > 0:
                out_p_list.append(pp)
                out_t_list.append(tt + np.uint32(v_acc))
                out_e_list.append(ee)
                v_acc += len(pp)
        if out_p_list:
            op_all = np.vstack(out_p_list)
            ot_all = np.vstack(out_t_list)
            oe_all = np.vstack(out_e_list)
            arrays["outer_positions"] = op_all
            arrays["outer_normals"] = _compute_vertex_normals(op_all, ot_all)
            arrays["outer_indices"] = ot_all
            arrays["outer_edges"] = oe_all
            grp_meta["outer"] = {
                "label": "Outer Tow-Tank Far-Field Boundaries",
                "n_faces": int(len(ot_all) // 2),
                "mean_size_mm": round(1000.0 * dx_far, 1),
            }

    est_cells_total = 0
    pre_mesh_budget: Optional[Dict[str, Any]] = None
    with contextlib.suppress(Exception):
        from .session import _fast_cell_count_params

        raw_est = checks_mod.estimate_cell_count(_fast_cell_count_params(prj))
        cal_total = int(raw_est.get("total") or 0)
        est_cells_total = cal_total
        pre_mesh_budget = {
            "est_cells": cal_total,
            "ram_gb": round(float(raw_est.get("memory_gb") or max(1.2, 2.35 * (cal_total / 1.0e6))), 2),
            "vram_dp_gb": round(3.8 * (cal_total / 1.0e6), 2),
            "quality": str(mcfg.get("quality", "medium")),
            "size_factor": round(sf, 3),
            "hull_face_mm": round(face_sz * 1e3, 2),
            "boi_mm": round(boi_sz * 1e3, 2),
            "y1_mm": round(h1_hull * 1e3, 3),
            "n_bl_layers": int(n_hull_bl),
            "target_yplus": round(float((mcfg.get("hull_prisms") or {}).get("target_yplus") or 50.0), 1),
            "vof_h1_mm": round(h1_fs * 1e3, 3),
            "n_vof_layers": int(n_fs),
        }

    src_lbl = "fluent_post_surfaces" if used_solved_hull else "parametric_sizing_preview"
    est_str = f"~{est_cells_total:,} est. cells · " if est_cells_total > 0 else ""
    desc = (
        f"{'Fluent Polyhedral Hull + ' if used_solved_hull else 'Pre-Mesh Poly-Hexcore '}Preview "
        f"({mcfg.get('quality', 'medium')}, sf={sf:.2f}, {'Half y≥0' if is_half else 'Full'}) · "
        f"{est_str}Hull {face_sz*1e3:.1f} mm · BL y₁={h1_hull*1e3:.2f} mm ({n_hull_bl}L) · VOF h₁={h1_fs*1e3:.2f} mm ({n_fs}L)"
    )
    return pack_binary_bundle(
        {
            "available": bool(grp_meta),
            "source": src_lbl,
            "source_mode": "pre_mesh",
            "has_saved_h5": has_saved_h5,
            "has_openwater_mrf_h5": has_ow_mrf_h5,
            "has_behind_mrf_h5": has_bh_mrf_h5,
            "saved_h5_file": saved_h5_name,
            "mesh_file": "surfaces_3d.npz" if used_solved_hull else None,
            "cell_count": est_cells_total,
            "pre_mesh_budget": pre_mesh_budget,
            "description": desc,
            "groups": grp_meta,
            "cut_bounds": cb,
            "active_cuts": {"x": round(eff_x, 4), "y": round(eff_y, 4), "z": round(eff_z, 4)},
            "cut_presets": presets,
        },
        arrays,
    )


# --------------------------------------------------------------------------------------
# Interactive 3D CFD Flow-Field Planes, Stern Wake Disk & Volumetric Streamlines (HRBS)
# --------------------------------------------------------------------------------------
def _sym_scalar_bounds_dict(arr_s: np.ndarray, label: str, floor: float = 0.05) -> Dict[str, Any]:
    fin = arr_s[np.isfinite(arr_s)]
    if fin.size == 0:
        return {"label": label, "min": -floor, "max": floor, "display_min": -floor, "display_max": floor, "diverging": True}
    rmin = float(np.min(fin))
    rmax = float(np.max(fin))
    lim = max(float(np.percentile(np.abs(fin), 98.0)) if fin.size >= 16 else max(abs(rmin), abs(rmax)), floor)
    return {"label": label, "min": rmin, "max": rmax, "display_min": -lim, "display_max": lim, "diverging": True}


def _triangulate_masked_2d_grid(
    pos_grid: np.ndarray,
    valid_mask: np.ndarray,
    plane_normal: Tuple[float, float, float],
    scalars_2d: Dict[str, np.ndarray],
    *,
    periodic_col: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Triangulate valid quads of a ``(nr, nc, 3)`` grid, compacting out invalid/air/hull vertices
    and extracting boundary + hull-cutout contour segments ``(2*E, 3)``."""
    nr, nc, _ = pos_grid.shape
    if nr < 2 or nc < 2:
        empty_f = np.empty((0, 3), dtype=np.float32)
        empty_i = np.empty((0, 3), dtype=np.uint32)
        return empty_f, empty_f, empty_i, empty_f, {k: np.empty(0, dtype=np.float32) for k in scalars_2d}

    c_next = (np.arange(nc) + 1) % nc if periodic_col else np.arange(1, nc)
    c_curr = np.arange(nc) if periodic_col else np.arange(nc - 1)

    v00 = valid_mask[:-1][:, c_curr]
    v01 = valid_mask[:-1][:, c_next]
    v10 = valid_mask[1:][:, c_curr]
    v11 = valid_mask[1:][:, c_next]
    q_ok = v00 & v01 & v10 & v11
    if not np.any(q_ok):
        empty_f = np.empty((0, 3), dtype=np.float32)
        empty_i = np.empty((0, 3), dtype=np.uint32)
        return empty_f, empty_f, empty_i, empty_f, {k: np.empty(0, dtype=np.float32) for k in scalars_2d}

    rr, cc_idx = np.nonzero(q_ok)
    c0 = c_curr[cc_idx]
    c1 = c_next[cc_idx]
    i00 = rr * nc + c0
    i01 = rr * nc + c1
    i10 = (rr + 1) * nc + c0
    i11 = (rr + 1) * nc + c1

    tris_raw = np.vstack([
        np.column_stack([i00, i01, i11]),
        np.column_stack([i00, i11, i10]),
    ])

    used_mask = np.zeros(nr * nc, dtype=bool)
    used_mask[tris_raw.ravel()] = True
    remap = np.full(nr * nc, -1, dtype=np.int64)
    used_idx = np.flatnonzero(used_mask)
    remap[used_idx] = np.arange(len(used_idx), dtype=np.int64)

    pos_out = pos_grid.reshape(-1, 3)[used_idx].astype(np.float32)
    tris_out = remap[tris_raw].astype(np.uint32)
    nrm_vec = np.asarray(plane_normal, dtype=np.float32).reshape(1, 3)
    nrm_out = np.repeat(nrm_vec, len(pos_out), axis=0)

    # Boundary & cutout contour edges: quad edges belonging to exactly 1 valid quad
    e_a = np.concatenate([i00, i01, i11, i10])
    e_b = np.concatenate([i01, i11, i10, i00])
    u0, u1 = np.minimum(e_a, e_b), np.maximum(e_a, e_b)
    ek = u0.astype(np.int64) * int(nr * nc + 1) + u1.astype(np.int64)
    _, first_idx, counts = np.unique(ek, return_index=True, return_counts=True)
    bnd = first_idx[counts == 1]
    if len(bnd) > 0:
        p_flat = pos_grid.reshape(-1, 3).astype(np.float32)
        seg_out = np.empty((2 * len(bnd), 3), dtype=np.float32)
        seg_out[0::2] = p_flat[u0[bnd]]
        seg_out[1::2] = p_flat[u1[bnd]]
    else:
        seg_out = np.empty((0, 3), dtype=np.float32)

    scalars_out: Dict[str, np.ndarray] = {}
    for k, arr2d in scalars_2d.items():
        flat_s = np.asarray(arr2d, dtype=np.float32).ravel()[used_idx]
        fin_s = flat_s[np.isfinite(flat_s)]
        fill_v = float(np.median(fin_s)) if fin_s.size > 0 and "vort" not in k else 0.0
        scalars_out[k] = np.nan_to_num(flat_s, nan=fill_v, posinf=fill_v, neginf=fill_v).astype(np.float32)

    return pos_out, nrm_out, tris_out, seg_out, scalars_out


def _build_yz_quiver_segments(
    x_val: float,
    y_1d: np.ndarray,
    z_1d: np.ndarray,
    vy_2d: np.ndarray,
    vz_2d: np.ndarray,
    valid_2d: np.ndarray,
    off: np.ndarray,
    *,
    max_ny: int = 22,
    max_nz: int = 16,
    arrow_span_frac: float = 0.065,
) -> np.ndarray:
    """Build 3D shaft + arrowhead line segments ``(2*M, 3)`` in a ``x = const`` plane."""
    ny, nz = len(y_1d), len(z_1d)
    sy = max(1, ny // max_ny)
    sz = max(1, nz // max_nz)
    ys = y_1d[::sy]
    zs = z_1d[::sz]
    vv = np.where(valid_2d, vy_2d, np.nan)[::sz, ::sy]
    ww = np.where(valid_2d, vz_2d, np.nan)[::sz, ::sy]
    mag = np.hypot(vv, ww)
    ok = np.isfinite(mag) & (mag > 1.0e-3)
    if not np.any(ok):
        return np.empty((0, 3), dtype=np.float32)

    ref = max(float(np.percentile(mag[ok], 95.0)), 0.03)
    span = max(float(y_1d[-1] - y_1d[0]), float(z_1d[-1] - z_1d[0]), 1e-3)
    scale = (arrow_span_frac * span) / ref

    YY, ZZ = np.meshgrid(ys, zs)
    y0 = YY[ok].ravel()
    z0 = ZZ[ok].ravel()
    dy = np.clip(vv[ok].ravel() * scale, -0.11 * span, 0.11 * span)
    dz = np.clip(ww[ok].ravel() * scale, -0.11 * span, 0.11 * span)
    alen = np.hypot(dy, dz)
    keep = alen > 0.0025 * span
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float32)
    y0, z0, dy, dz = y0[keep], z0[keep], dy[keep], dz[keep]
    y1, z1 = y0 + dy, z0 + dz

    # Arrowhead barbs (25 deg back from tip, 28% of shaft length)
    px, pz = -dz, dy
    b1y = y1 - 0.28 * dy + 0.15 * px
    b1z = z1 - 0.28 * dz + 0.15 * pz
    b2y = y1 - 0.28 * dy - 0.15 * px
    b2z = z1 - 0.28 * dz - 0.15 * pz

    n = len(y0)
    segs = np.empty((6 * n, 3), dtype=np.float32)
    segs[:, 0] = float(x_val)
    segs[0::6, 1], segs[0::6, 2] = y0, z0
    segs[1::6, 1], segs[1::6, 2] = y1, z1
    segs[2::6, 1], segs[2::6, 2] = y1, z1
    segs[3::6, 1], segs[3::6, 2] = b1y, b1z
    segs[4::6, 1], segs[4::6, 2] = y1, z1
    segs[5::6, 1], segs[5::6, 2] = b2y, b2z
    return (segs + off).astype(np.float32)


def _extrude_streamline_tubes(
    sl_points: np.ndarray,
    sl_offsets: np.ndarray,
    sl_u: np.ndarray,
    off: np.ndarray,
    *,
    radius: float,
    pulse_wavelength: float,
    mirror_half: bool = False,
    n_sides: int = 6,
    max_pts_per_line: int = 140,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Vectorized parallel-transport extrusion of 3D streamlines into shaded polygonal tubes
    with per-vertex ``u/V`` and normalized ``phase`` for 60fps Lagrangian pulse animation."""
    pts_all = np.asarray(sl_points, dtype=np.float64)
    offs = np.asarray(sl_offsets, dtype=np.int64)
    u_all = np.asarray(sl_u, dtype=np.float64)
    if len(offs) < 2 or len(pts_all) < 2:
        ef = np.empty((0, 3), dtype=np.float32)
        ei = np.empty((0, 3), dtype=np.uint32)
        es = np.empty(0, dtype=np.float32)
        return ef, ef, ei, es, es, 0

    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    ca = np.cos(angles)[None, :, None]  # (1, S, 1)
    sa = np.sin(angles)[None, :, None]  # (1, S, 1)

    pos_chunks: List[np.ndarray] = []
    nrm_chunks: List[np.ndarray] = []
    idx_chunks: List[np.ndarray] = []
    u_chunks: List[np.ndarray] = []
    ph_chunks: List[np.ndarray] = []
    v_base = 0
    line_count = 0

    sgns = (1.0, -1.0) if mirror_half else (1.0,)
    for k in range(len(offs) - 1):
        i0, i1 = int(offs[k]), int(offs[k + 1])
        if i1 - i0 < 3:
            continue
        seg0 = pts_all[i0:i1]
        uu0 = u_all[i0:i1]
        ok = np.isfinite(seg0).all(axis=1) & np.isfinite(uu0)
        seg0, uu0 = seg0[ok], uu0[ok]
        if len(seg0) < 3:
            continue
        if len(seg0) > max_pts_per_line:
            pick = np.unique(np.linspace(0, len(seg0) - 1, max_pts_per_line).round().astype(int))
            seg0, uu0 = seg0[pick], uu0[pick]

        for sgn in sgns:
            seg = seg0 * np.array([1.0, sgn, 1.0])
            n_p = len(seg)
            dseg = np.diff(seg, axis=0)
            ds = np.linalg.norm(dseg, axis=1)
            arc = np.concatenate([[0.0], np.cumsum(ds)])
            if arc[-1] < 4.0 * radius:
                continue

            tang = np.empty_like(seg)
            tang[1:-1] = seg[2:] - seg[:-2]
            tang[0] = seg[1] - seg[0]
            tang[-1] = seg[-1] - seg[-2]
            tnorm = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
            T = tang / tnorm

            # Smooth normal frame via cross with world Z (fallback Y where nearly vertical)
            up = np.broadcast_to(np.array([0.0, 0.0, 1.0]), T.shape).copy()
            vert = np.abs(T[:, 2]) > 0.92
            up[vert] = np.array([0.0, 1.0, 0.0])
            N = np.cross(T, up)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            B = np.cross(T, N)

            # Ring normals & positions: (n_p, S, 3)
            ring_nrm = ca * N[:, None, :] + sa * B[:, None, :]
            # Slight taper at seed & tail for clean hydrodynamic tips
            taper = np.ones(n_p, dtype=np.float64)
            taper[0], taper[-1] = 0.35, 0.35
            ring_pos = seg[:, None, :] + (radius * taper[:, None, None]) * ring_nrm + off.reshape(1, 1, 3)

            r_idx = np.arange(n_p - 1)[:, None]
            s_idx = np.arange(n_sides)[None, :]
            s_nxt = (s_idx + 1) % n_sides
            a00 = v_base + r_idx * n_sides + s_idx
            a01 = v_base + r_idx * n_sides + s_nxt
            a10 = v_base + (r_idx + 1) * n_sides + s_idx
            a11 = v_base + (r_idx + 1) * n_sides + s_nxt
            tris = np.vstack([
                np.column_stack([a00.ravel(), a01.ravel(), a11.ravel()]),
                np.column_stack([a00.ravel(), a11.ravel(), a10.ravel()]),
            ]).astype(np.uint32)

            phase_offset = (line_count * 0.61803398875) % 1.0
            phase_1d = arc / max(pulse_wavelength, 1e-4) + phase_offset

            pos_chunks.append(ring_pos.reshape(-1, 3).astype(np.float32))
            nrm_chunks.append(ring_nrm.reshape(-1, 3).astype(np.float32))
            idx_chunks.append(tris)
            u_chunks.append(np.repeat(uu0.astype(np.float32), n_sides))
            ph_chunks.append(np.repeat(phase_1d.astype(np.float32), n_sides))
            v_base += n_p * n_sides
            line_count += 1

    if not pos_chunks:
        ef = np.empty((0, 3), dtype=np.float32)
        ei = np.empty((0, 3), dtype=np.uint32)
        es = np.empty(0, dtype=np.float32)
        return ef, ef, ei, es, es, 0

    return (
        np.vstack(pos_chunks),
        np.vstack(nrm_chunks),
        np.vstack(idx_chunks),
        np.concatenate(u_chunks),
        np.concatenate(ph_chunks),
        line_count,
    )


def _upsample_polar_disk_2d(
    r_in: np.ndarray,
    th_in: np.ndarray,
    arr_in: np.ndarray,
    nr_out: int = 25,
    nth_out: int = 96,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic-theta bilinear upsampling of a ``(nr, nth)`` polar disk array for silky 3D contours."""
    r_out = np.linspace(float(r_in[0]), float(r_in[-1]), nr_out)
    th_out = np.linspace(0.0, 2.0 * np.pi, nth_out, endpoint=False)

    # Periodic pad in theta
    th_pad = np.append(th_in, float(th_in[0]) + 2.0 * np.pi)
    arr_pad = np.concatenate([arr_in, arr_in[:, :1]], axis=1)

    # Fill any stray NaNs along theta/r before bilinear interp, preserving full-air ring mask separately
    ok = np.isfinite(arr_pad)
    med = float(np.nanmedian(arr_pad)) if np.any(ok) else 0.0
    clean = np.where(ok, arr_pad, med)

    # Interpolate along theta first
    tmp = np.empty((len(r_in), nth_out), dtype=np.float64)
    ok_th = np.empty((len(r_in), nth_out), dtype=np.float64)
    for ir in range(len(r_in)):
        tmp[ir] = np.interp(th_out, th_pad, clean[ir])
        ok_th[ir] = np.interp(th_out, th_pad, ok[ir].astype(np.float64))

    out = np.empty((nr_out, nth_out), dtype=np.float64)
    ok_out = np.empty((nr_out, nth_out), dtype=np.float64)
    for it in range(nth_out):
        out[:, it] = np.interp(r_out, r_in, tmp[:, it])
        ok_out[:, it] = np.interp(r_out, r_in, ok_th[:, it])

    out = np.where(ok_out >= 0.5, out, np.nan)
    return r_out, th_out, out


_FLOWFIELD_MEM_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _load_flowfield_cached(work_dir: Path, filename: str) -> Optional[Dict[str, Any]]:
    from hullres import flowfield as ff_mod

    p = Path(work_dir) / "post" / filename
    if not p.is_file():
        return None
    mt = p.stat().st_mtime
    key = str(p.resolve())
    hit = _FLOWFIELD_MEM_CACHE.get(key)
    if hit is not None and abs(hit[0] - mt) < 1e-6:
        return hit[1]
    data = ff_mod.load(work_dir, filename)
    if data is not None:
        if len(_FLOWFIELD_MEM_CACHE) >= 6:
            _FLOWFIELD_MEM_CACHE.clear()
        _FLOWFIELD_MEM_CACHE[key] = (mt, data)
    return data


def _prepare_cached_vtk_volume(ff: Dict[str, Any], L: float, mirror_half: bool) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Build (and cache in ``ff``) a ``vtkImageData`` + percentile range summary for 3D vortex & suction iso-surfaces."""
    if not all(k in ff for k in ("vol_x", "vol_y", "vol_z", "vol_q", "vol_neg_l2", "vol_neg_cp")):
        return None
    cache = ff.setdefault("_vtk_vol_cache", {})
    m_key = bool(mirror_half)
    if m_key in cache:
        return cache[m_key]

    try:
        import vtk
        from vtk.util import numpy_support as ns
    except Exception:
        return None

    vx = np.asarray(ff["vol_x"], dtype=np.float64)
    vy = np.asarray(ff["vol_y"], dtype=np.float64)
    vz = np.asarray(ff["vol_z"], dtype=np.float64)
    if len(vx) < 3 or len(vy) < 3 or len(vz) < 3:
        return None

    fields_3d: Dict[str, np.ndarray] = {
        "vol_q": np.asarray(ff["vol_q"], dtype=np.float32),
        "vol_neg_l2": np.asarray(ff["vol_neg_l2"], dtype=np.float32),
        "vol_neg_cp": np.asarray(ff["vol_neg_cp"], dtype=np.float32),
        "vol_cp": np.asarray(ff.get("vol_cp", -ff["vol_neg_cp"]), dtype=np.float32),
        "vol_u": np.asarray(ff.get("vol_u", np.ones_like(ff["vol_q"])), dtype=np.float32),
        "vol_wx": np.asarray(ff.get("vol_wx", np.zeros_like(ff["vol_q"])), dtype=np.float32),
        "vol_hn": np.asarray(ff.get("vol_hn", np.zeros_like(ff["vol_q"])), dtype=np.float32),
    }

    # Mirror half-domain volume across y = 0 so centerline skeg / bow vortices & suction pockets close seamlessly
    if mirror_half and float(vy[0]) >= -1.0e-5 * max(L, 1.0) and len(vy) >= 2:
        vy = np.r_[-vy[::-1][:-1], vy]
        odd_keys = {"vol_wx", "vol_hn"}
        for fk, arr in list(fields_3d.items()):
            sgn = -1.0 if fk in odd_keys else 1.0
            fields_3d[fk] = np.concatenate([sgn * arr[:, ::-1, :][:, :-1, :], arr], axis=1)

    nx, ny, nz = len(vx), len(vy), len(vz)
    dx = float((vx[-1] - vx[0]) / max(nx - 1, 1))
    dy = float((vy[-1] - vy[0]) / max(ny - 1, 1))
    dz = float((vz[-1] - vz[0]) / max(nz - 1, 1))

    img = vtk.vtkImageData()
    img.SetDimensions(int(nx), int(ny), int(nz))
    img.SetOrigin(float(vx[0]), float(vy[0]), float(vz[0]))
    img.SetSpacing(max(dx, 1e-7), max(dy, 1e-7), max(dz, 1e-7))
    pd = img.GetPointData()

    for fk, arr in fields_3d.items():
        # VTK vtkImageData point ordering is x-fastest, then y, then z -> transpose(2, 1, 0).ravel()
        flat = np.ascontiguousarray(np.nan_to_num(arr, nan=0.0).transpose(2, 1, 0), dtype=np.float32).ravel()
        va = ns.numpy_to_vtk(flat, deep=True)
        va.SetName(fk)
        pd.AddArray(va)

    def _stats_pos(arr: np.ndarray, p_def: float, floor_min: float) -> Dict[str, Any]:
        pos = arr[np.isfinite(arr) & (arr > 1.0e-5)]
        if len(pos) < 8:
            return {"available": False, "min": floor_min, "max": floor_min * 10.0, "default": floor_min * 2.0, "p90": floor_min, "p97": floor_min * 2.0, "p99": floor_min * 4.0}
        p80, p90, p96, p97, p99, p996 = [float(x) for x in np.percentile(pos, [80.0, 90.0, p_def, 97.0, 99.0, 99.6])]
        vmax = float(np.max(pos))
        lo = max(floor_min, round(p80, 5))
        hi = max(lo * 1.5, round(min(vmax * 0.85, max(p996 * 2.5, p99 * 1.4)), 4))
        df = float(np.clip(p96, lo, hi))
        return {
            "available": True,
            "min": round(lo, 5),
            "max": round(hi, 4),
            "peak": round(vmax, 4),
            "default": round(df, 4),
            "p90": round(p90, 4),
            "p97": round(p97, 4),
            "p99": round(p99, 4),
        }

    stats = {
        "q": _stats_pos(fields_3d["vol_q"], p_def=96.5, floor_min=0.25),
        "lambda2": _stats_pos(fields_3d["vol_neg_l2"], p_def=96.5, floor_min=0.25),
        "suction": _stats_pos(fields_3d["vol_neg_cp"], p_def=95.0, floor_min=0.015),
        "grid_shape": [int(nx), int(ny), int(nz)],
    }
    cache[m_key] = (img, stats)
    return img, stats


def _extract_vtk_isosurface_mesh(
    img_vtk: Any,
    scalar_name: str,
    level: float,
    off: np.ndarray,
    aux_names: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Run multithreaded ``vtkFlyingEdges3D`` + gentle ``vtkWindowedSincPolyDataFilter`` smoothing on ``img_vtk``."""
    import vtk
    from vtk.util import numpy_support as ns

    empty_sc = {k: np.empty((0,), dtype=np.float32) for k in aux_names}
    if level <= 0.0 or not np.isfinite(level):
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint32),
            empty_sc,
        )

    img_vtk.GetPointData().SetActiveScalars(scalar_name)
    if hasattr(vtk, "vtkFlyingEdges3D"):
        fe = vtk.vtkFlyingEdges3D()
        fe.SetInputData(img_vtk)
        fe.SetValue(0, float(level))
        fe.ComputeNormalsOff()
        fe.ComputeGradientsOff()
        fe.ComputeScalarsOn()
        fe.InterpolateAttributesOn()
        fe.Update()
        poly = fe.GetOutput()
    else:
        cf = vtk.vtkContourFilter()
        cf.SetInputData(img_vtk)
        cf.SetValue(0, float(level))
        cf.ComputeNormalsOff()
        cf.ComputeScalarsOn()
        cf.Update()
        poly = cf.GetOutput()

    if poly is None or poly.GetNumberOfPoints() < 3 or poly.GetNumberOfPolys() < 1:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint32),
            empty_sc,
        )

    # Smooth voxel staircase facets into organic vortex tubes & suction bulbs while preserving volume
    if poly.GetNumberOfPolys() <= 140000 and hasattr(vtk, "vtkWindowedSincPolyDataFilter"):
        sm = vtk.vtkWindowedSincPolyDataFilter()
        sm.SetInputData(poly)
        sm.SetNumberOfIterations(7)
        sm.SetPassBand(0.14)
        sm.BoundarySmoothingOff()
        sm.FeatureEdgeSmoothingOff()
        sm.NonManifoldSmoothingOn()
        sm.NormalizeCoordinatesOn()
        sm.Update()
        if sm.GetOutput() is not None and sm.GetOutput().GetNumberOfPoints() >= 3:
            poly = sm.GetOutput()

    pts = (ns.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32) + off).astype(np.float32)
    cells = poly.GetPolys()
    conn = ns.vtk_to_numpy(cells.GetConnectivityArray())
    offs_c = ns.vtk_to_numpy(cells.GetOffsetsArray())
    if len(offs_c) >= 2 and np.all(np.diff(offs_c) == 3):
        tris = conn.reshape(-1, 3).astype(np.uint32)
    else:
        tf = vtk.vtkTriangleFilter()
        tf.SetInputData(poly)
        tf.Update()
        poly = tf.GetOutput()
        pts = (ns.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32) + off).astype(np.float32)
        conn2 = ns.vtk_to_numpy(poly.GetPolys().GetConnectivityArray())
        tris = conn2.reshape(-1, 3).astype(np.uint32) if len(conn2) >= 3 else np.empty((0, 3), dtype=np.uint32)

    if len(tris) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint32),
            empty_sc,
        )

    nrms = _compute_vertex_normals(pts, tris)
    pd_out = poly.GetPointData()
    out_sc: Dict[str, np.ndarray] = {}
    for ak in aux_names:
        va = pd_out.GetArray(ak)
        if va is not None:
            out_sc[ak] = np.nan_to_num(ns.vtk_to_numpy(va).astype(np.float32).ravel(), nan=0.0)
        else:
            out_sc[ak] = np.zeros(len(pts), dtype=np.float32)
    return pts, nrms, tris, out_sc


def encode_cfd_flowfield_scene(
    work_dir: Path,
    offset_cfd_to_model: np.ndarray,
    *,
    mode: str = "auto",
    section_pos: Optional[float] = None,
    depth_idx: int = 1,
    mirror_half: bool = True,
    only: str = "all",
    vortex_criterion: str = "q",
    vortex_level: Optional[float] = None,
    suction_level: Optional[float] = None,
) -> bytes:
    """Encode interactive 3D CFD flow-field planes (Transverse X-section, Centre y=0, Depth z-plane),
    3D Stern Nominal/Effective Wake Disk + swirl vectors, 3D Volumetric Streamline Tubes, and
    3D Vortex-Core (Q-Criterion / -lambda_2) & Suction-Pocket (-Cp) Iso-Surfaces into HRBS.
    Supports live switching between ``bare`` (Nominal Wake) and ``selfprop`` (Working Propeller Disk) solves,
    plus ``only='section'`` / ``only='depth'`` / ``only='isosurface'`` partial updates (< 10 ms from RAM cache)!
    """
    post_dir = Path(work_dir) / "post"
    off = np.asarray(offset_cfd_to_model, dtype=np.float32).reshape(1, 3)
    arrays: Dict[str, np.ndarray] = {}
    only_k = str(only or "all").lower()
    want_sec = only_k in ("all", "section")
    want_cen = only_k == "all"
    want_dep = only_k in ("all", "depth")
    want_dsk = only_k == "all"
    want_sl = only_k == "all"
    want_iso = only_k in ("all", "isosurface", "vortex", "suction")

    has_bare = (post_dir / "flowfield.npz").is_file()
    has_sp = (post_dir / "flowfield_selfprop.npz").is_file()
    available_modes: List[str] = []
    if has_bare:
        available_modes.append("bare")
    if has_sp:
        available_modes.append("selfprop")

    req_mode = str(mode or "auto").lower()
    if req_mode == "selfprop" and has_sp:
        active_mode = "selfprop"
        ff = _load_flowfield_cached(work_dir, "flowfield_selfprop.npz")
    elif req_mode == "bare" and has_bare:
        active_mode = "bare"
        ff = _load_flowfield_cached(work_dir, "flowfield.npz")
    elif has_sp:
        active_mode = "selfprop"
        ff = _load_flowfield_cached(work_dir, "flowfield_selfprop.npz")
    elif has_bare:
        active_mode = "bare"
        ff = _load_flowfield_cached(work_dir, "flowfield.npz")
    else:
        active_mode = "bare"
        ff = None

    meta: Dict[str, Any] = {
        "available": False,
        "source": None,
        "active_mode": active_mode,
        "available_modes": available_modes,
        "y_sym_model": float(off[0, 1]),
        "layers": {},
        "sections": [],
        "section_pos": 0.75,
        "section_x_cfd": 0.0,
        "section_x_model": 0.0,
        "section_label": "",
        "depths": [],
        "depth_idx": int(depth_idx),
        "wake_polar_2d": None,
    }

    if ff is not None:
        fmeta = ff.get("meta") or {}
        L = max(float(fmeta.get("L") or 3.0), 1e-3)
        T = max(float(fmeta.get("T") or 0.15), 1e-4)
        V_ship = max(float(fmeta.get("V") or 1.0), 1e-4)
        is_half_ff = bool(fmeta.get("half", False))
        meta["source"] = "flowfield_selfprop.npz" if active_mode == "selfprop" else "flowfield.npz"
        meta["V_ship_ms"] = V_ship
        meta["L_m"] = L
        meta["T_m"] = T

        meta["only"] = only_k

        # 1. Transverse X-Section Plane (interpolated smoothly across sec_x)
        if want_sec and "sec_x" in ff and "sec_y" in ff and "sec_z" in ff and "sec_u" in ff:
            sec_x = np.asarray(ff["sec_x"], dtype=np.float64)
            sec_y = np.asarray(ff["sec_y"], dtype=np.float64)
            sec_z = np.asarray(ff["sec_z"], dtype=np.float64)
            sec_labels = list(fmeta.get("section_labels") or [f"Station {i+1}" for i in range(len(sec_x))])
            x_min_s, x_max_s = float(sec_x[0]), float(sec_x[-1])
            x_span_s = max(x_max_s - x_min_s, 1e-6)

            meta["sections"] = [
                {
                    "idx": int(i),
                    "x_cfd": round(float(xv), 4),
                    "x_model": round(float(xv + off[0, 0]), 4),
                    "pos": round((float(xv) - x_min_s) / x_span_s, 4),
                    "label": str(sec_labels[i] if i < len(sec_labels) else f"x={xv:+.2f} m"),
                }
                for i, xv in enumerate(sec_x)
            ]

            default_idx = min(6, len(sec_x) - 1)  # 0.05 L behind stern by default
            default_pos = (float(sec_x[default_idx]) - x_min_s) / x_span_s if len(sec_x) > 1 else 0.0
            s_pos = float(np.clip(default_pos if section_pos is None else section_pos, 0.0, 1.0))
            x_cur = x_min_s + s_pos * x_span_s

            idx_hi = int(np.searchsorted(sec_x, x_cur, side="right"))
            idx_lo = max(0, min(len(sec_x) - 1, idx_hi - 1))
            idx_hi = max(0, min(len(sec_x) - 1, idx_hi))
            denom = float(sec_x[idx_hi] - sec_x[idx_lo])
            alpha = float(np.clip((x_cur - float(sec_x[idx_lo])) / denom, 0.0, 1.0)) if denom > 1e-9 else 0.0

            def _lerp_sec(key: str) -> np.ndarray:
                arr = np.asarray(ff[key], dtype=np.float64)
                a0, a1 = arr[idx_lo], arr[idx_hi]
                if alpha <= 1e-6 or idx_lo == idx_hi:
                    return a0.copy()
                if alpha >= 1.0 - 1e-6:
                    return a1.copy()
                both = np.isfinite(a0) & np.isfinite(a1)
                res = np.where(both, (1.0 - alpha) * a0 + alpha * a1, np.where(alpha < 0.5, a0, a1))
                return res

            u_s = _lerp_sec("sec_u")
            v_s = _lerp_sec("sec_v")
            w_s = _lerp_sec("sec_w")
            k_s = _lerp_sec("sec_k") if "sec_k" in ff else np.zeros_like(u_s)
            f_s = _lerp_sec("sec_vof")
            wx_s = _lerp_sec("sec_wx") if "sec_wx" in ff else np.zeros_like(u_s)

            # Physically mirror half-domain (or legacy y >= 0) across y = 0 with odd sign on v and wx!
            if mirror_half and float(sec_y[0]) >= -1.0e-5 * L and len(sec_y) >= 2:
                y_full = np.r_[-sec_y[::-1][:-1], sec_y]
                u_s = np.concatenate([u_s[:, ::-1][:, :-1], u_s], axis=1)
                v_s = np.concatenate([-v_s[:, ::-1][:, :-1], v_s], axis=1)
                w_s = np.concatenate([w_s[:, ::-1][:, :-1], w_s], axis=1)
                k_s = np.concatenate([k_s[:, ::-1][:, :-1], k_s], axis=1)
                f_s = np.concatenate([f_s[:, ::-1][:, :-1], f_s], axis=1)
                wx_s = np.concatenate([-wx_s[:, ::-1][:, :-1], wx_s], axis=1)
                sec_y_use = y_full
            else:
                sec_y_use = sec_y

            nearest_i = int(np.argmin(np.abs(sec_x - x_cur)))
            lbl_near = sec_labels[nearest_i] if abs(float(sec_x[nearest_i]) - x_cur) < 0.015 * L else f"Interpolated section"
            meta["section_pos"] = round(s_pos, 4)
            meta["section_x_cfd"] = round(x_cur, 4)
            meta["section_x_model"] = round(float(x_cur + off[0, 0]), 4)
            meta["section_label"] = f"{lbl_near} (x = {x_cur:+.3f} m)"

            YY_s, ZZ_s = np.meshgrid(sec_y_use, sec_z)  # (nz, ny)
            pos_s_grid = np.stack([np.full_like(YY_s, x_cur), YY_s, ZZ_s], axis=-1) + off.reshape(1, 1, 3)
            wat_s = (np.nan_to_num(f_s, nan=0.0) >= 0.5) & np.isfinite(u_s)
            cross_s = np.hypot(v_s, w_s)
            wake_s = 1.0 - u_s

            sp_pos, sp_nrm, sp_tri, sp_edg, sp_sc = _triangulate_masked_2d_grid(
                pos_s_grid,
                wat_s,
                (1.0, 0.0, 0.0),
                {
                    "sec_u": u_s,
                    "sec_wake": wake_s,
                    "sec_vort_x": wx_s,
                    "sec_cross": cross_s,
                    "sec_tke": k_s,
                },
            )
            if len(sp_tri) > 0:
                arrays["sec_positions"] = sp_pos
                arrays["sec_normals"] = sp_nrm
                arrays["sec_indices"] = sp_tri
                arrays["sec_edges"] = sp_edg
                for sk, sv in sp_sc.items():
                    arrays[sk] = sv
                quiv_s = _build_yz_quiver_segments(x_cur + 0.0012 * L, sec_y_use, sec_z, v_s, w_s, wat_s, off)
                if len(quiv_s) > 0:
                    arrays["sec_quiver"] = quiv_s
                meta["layers"]["section_plane"] = {
                    "vertexCount": int(len(sp_pos)),
                    "triangleCount": int(len(sp_tri)),
                    "quiverSegments": int(len(quiv_s) // 2),
                    "scalars": {
                        "sec_u": _scalar_bounds_dict(np.where(wat_s, u_s, np.nan), "Axial Velocity u/V", "u"),
                        "sec_wake": _scalar_bounds_dict(np.where(wat_s, wake_s, np.nan), "Wake Deficit w = 1 − u/V", "wake"),
                        "sec_vort_x": _sym_scalar_bounds_dict(np.where(wat_s, wx_s, np.nan), "Axial Vorticity ω_x L/V", floor=0.5),
                        "sec_cross": _scalar_bounds_dict(np.where(wat_s, cross_s, np.nan), "Cross-Flow |V_yz|/V", "cross"),
                        "sec_tke": _scalar_bounds_dict(np.where(wat_s, k_s, np.nan), "Turbulent TKE k/V²", "tke"),
                    },
                }

        # 2. Longitudinal Centre-Plane (y = 0)
        if want_cen and "cen_x" in ff and "cen_z" in ff and "cen_u" in ff:
            st_cx = max(1, len(ff["cen_x"]) // 210)
            cen_x = np.asarray(ff["cen_x"][::st_cx], dtype=np.float64)
            cen_z = np.asarray(ff["cen_z"], dtype=np.float64)
            cu = np.asarray(ff["cen_u"][:, ::st_cx], dtype=np.float64)
            cw = np.asarray(ff["cen_w"][:, ::st_cx], dtype=np.float64) if "cen_w" in ff else np.zeros_like(cu)
            cf = np.asarray(ff["cen_vof"][:, ::st_cx], dtype=np.float64)
            ccp = np.asarray(ff["cen_cp"][:, ::st_cx], dtype=np.float64) if "cen_cp" in ff else np.zeros_like(cu)

            XX_c, ZZ_c = np.meshgrid(cen_x, cen_z)  # (nz, nx)
            pos_c_grid = np.stack([XX_c, np.zeros_like(XX_c), ZZ_c], axis=-1) + off.reshape(1, 1, 3)
            wat_c = (np.nan_to_num(cf, nan=0.0) >= 0.5) & np.isfinite(cu)
            cp_pos, cp_nrm, cp_tri, cp_edg, cp_sc = _triangulate_masked_2d_grid(
                pos_c_grid,
                wat_c,
                (0.0, 1.0, 0.0),
                {"cen_u": cu, "cen_w": cw, "cen_cp": ccp},
            )
            if len(cp_tri) > 0:
                arrays["cen_positions"] = cp_pos
                arrays["cen_normals"] = cp_nrm
                arrays["cen_indices"] = cp_tri
                arrays["cen_edges"] = cp_edg
                for sk, sv in cp_sc.items():
                    arrays[sk] = sv
                meta["layers"]["centre_plane"] = {
                    "vertexCount": int(len(cp_pos)),
                    "triangleCount": int(len(cp_tri)),
                    "scalars": {
                        "cen_u": _scalar_bounds_dict(np.where(wat_c, cu, np.nan), "Axial Velocity u/V", "u"),
                        "cen_w": _sym_scalar_bounds_dict(np.where(wat_c, cw, np.nan), "Vertical Velocity w_z/V", floor=0.04),
                        "cen_cp": _sym_scalar_bounds_dict(np.where(wat_c, ccp, np.nan), "Dynamic Pressure Cp", floor=0.05),
                    },
                }

        # 3. Horizontal Depth Plane (z = dep_z[depth_idx])
        if want_dep and "dep_z" in ff and "dep_x" in ff and "dep_y" in ff and "dep_u" in ff:
            dep_z = np.asarray(ff["dep_z"], dtype=np.float64)
            dep_frac = np.asarray(ff.get("dep_frac", [0.25, 0.5, 0.75, 0.95]), dtype=np.float64)
            st_dx = max(1, len(ff["dep_x"]) // 180)
            st_dy = max(1, len(ff["dep_y"]) // 95)
            dep_x = np.asarray(ff["dep_x"][::st_dx], dtype=np.float64)
            dep_y = np.asarray(ff["dep_y"][::st_dy], dtype=np.float64)
            meta["depths"] = [
                {
                    "idx": int(i),
                    "frac": round(float(dep_frac[i]) if i < len(dep_frac) else 0.5, 2),
                    "z_cfd": round(float(zv), 4),
                    "z_model": round(float(zv + off[0, 2]), 4),
                    "label": f"{100.0 * (float(dep_frac[i]) if i < len(dep_frac) else 0.5):.0f}% Draft (z = {zv:+.3f} m)",
                }
                for i, zv in enumerate(dep_z)
            ]
            d_i = int(np.clip(depth_idx, 0, len(dep_z) - 1))
            meta["depth_idx"] = d_i
            du = np.asarray(ff["dep_u"][d_i][::st_dy, ::st_dx], dtype=np.float64)
            dv = np.asarray(ff["dep_v"][d_i][::st_dy, ::st_dx], dtype=np.float64) if "dep_v" in ff else np.zeros_like(du)
            df = np.asarray(ff["dep_vof"][d_i][::st_dy, ::st_dx], dtype=np.float64)
            dcp = np.asarray(ff["dep_cp"][d_i][::st_dy, ::st_dx], dtype=np.float64) if "dep_cp" in ff else np.zeros_like(du)

            if mirror_half and float(dep_y[0]) >= -1.0e-5 * L and len(dep_y) >= 2:
                dep_y_use = np.r_[-dep_y[::-1][:-1], dep_y]
                du = np.concatenate([du[::-1][:-1], du], axis=0)
                dv = np.concatenate([-dv[::-1][:-1], dv], axis=0)
                df = np.concatenate([df[::-1][:-1], df], axis=0)
                dcp = np.concatenate([dcp[::-1][:-1], dcp], axis=0)
            else:
                dep_y_use = dep_y

            XX_d, YY_d = np.meshgrid(dep_x, dep_y_use)  # (ny, nx)
            z_cur = float(dep_z[d_i])
            pos_d_grid = np.stack([XX_d, YY_d, np.full_like(XX_d, z_cur)], axis=-1) + off.reshape(1, 1, 3)
            wat_d = (np.nan_to_num(df, nan=0.0) >= 0.5) & np.isfinite(du)
            dwake = 1.0 - du
            dp_pos, dp_nrm, dp_tri, dp_edg, dp_sc = _triangulate_masked_2d_grid(
                pos_d_grid,
                wat_d,
                (0.0, 0.0, 1.0),
                {"dep_u": du, "dep_wake": dwake, "dep_v": dv, "dep_cp": dcp},
            )
            if len(dp_tri) > 0:
                arrays["dep_positions"] = dp_pos
                arrays["dep_normals"] = dp_nrm
                arrays["dep_indices"] = dp_tri
                arrays["dep_edges"] = dp_edg
                for sk, sv in dp_sc.items():
                    arrays[sk] = sv
                meta["layers"]["depth_plane"] = {
                    "vertexCount": int(len(dp_pos)),
                    "triangleCount": int(len(dp_tri)),
                    "z_cfd": round(z_cur, 4),
                    "frac": round(float(dep_frac[d_i]) if d_i < len(dep_frac) else 0.5, 2),
                    "scalars": {
                        "dep_u": _scalar_bounds_dict(np.where(wat_d, du, np.nan), "Axial Velocity u/V", "u"),
                        "dep_wake": _scalar_bounds_dict(np.where(wat_d, dwake, np.nan), "Wake Deficit 1 − u/V", "wake"),
                        "dep_v": _sym_scalar_bounds_dict(np.where(wat_d, dv, np.nan), "Transverse Velocity v/V", floor=0.04),
                        "dep_cp": _sym_scalar_bounds_dict(np.where(wat_d, dcp, np.nan), "Dynamic Pressure Cp", floor=0.05),
                    },
                }

        # 4. Stern Propeller Wake Disk (3D Polar Annulus + Swirl Quiver + 2D Polar JSON)
        if want_dsk and "pd_r" in ff and "pd_theta" in ff and "pd_ua" in ff:
            dk = fmeta.get("disk") or {}
            pd_r = np.asarray(ff["pd_r"], dtype=np.float64)
            pd_th = np.asarray(ff["pd_theta"], dtype=np.float64)
            pd_ua = np.asarray(ff["pd_ua"], dtype=np.float64)
            pd_ur = np.asarray(ff["pd_ur"], dtype=np.float64) if "pd_ur" in ff else np.zeros_like(pd_ua)
            pd_ut = np.asarray(ff["pd_ut"], dtype=np.float64) if "pd_ut" in ff else np.zeros_like(pd_ua)

            R_disk = float(fmeta.get("propeller_R") or (0.5 * float(dk.get("D") or 0.1)) or pd_r[-1])
            D_disk = 2.0 * R_disk
            xd = float(dk.get("x") or fmeta.get("x_stern", 0.5 * L))
            yd = float(dk.get("y") or 0.0)
            zd = float(dk.get("z") or -0.5 * T)

            r_up, th_up, ua_up = _upsample_polar_disk_2d(pd_r, pd_th, pd_ua, nr_out=26, nth_out=96)
            _, _, ur_up = _upsample_polar_disk_2d(pd_r, pd_th, pd_ur, nr_out=26, nth_out=96)
            _, _, ut_up = _upsample_polar_disk_2d(pd_r, pd_th, pd_ut, nr_out=26, nth_out=96)
            wake_up = 1.0 - ua_up

            RR, TT = np.meshgrid(r_up, th_up, indexing="ij")
            pos_dk_grid = np.stack([
                np.full_like(RR, xd),
                yd + RR * np.sin(TT),
                zd + RR * np.cos(TT),
            ], axis=-1) + off.reshape(1, 1, 3)
            valid_dk = np.isfinite(ua_up)

            dk_pos, dk_nrm, dk_tri, dk_edg, dk_sc = _triangulate_masked_2d_grid(
                pos_dk_grid,
                valid_dk,
                (1.0, 0.0, 0.0),
                {"disk_wake": wake_up, "disk_ua": ua_up, "disk_ut": ut_up, "disk_ur": ur_up},
                periodic_col=True,
            )
            if len(dk_tri) > 0:
                arrays["disk_positions"] = dk_pos
                arrays["disk_normals"] = dk_nrm
                arrays["disk_indices"] = dk_tri
                for sk, sv in dk_sc.items():
                    arrays[sk] = sv

                # Reference circles: hub, 0.7R, outer rim R + 12 o'clock TDC tick
                th_ring = np.linspace(0.0, 2.0 * np.pi, 97)
                ring_segs: List[np.ndarray] = []
                for rad_c in (float(r_up[0]), 0.7 * R_disk, R_disk):
                    pts_c = np.column_stack([
                        np.full_like(th_ring, xd + 0.0015 * D_disk),
                        yd + rad_c * np.sin(th_ring),
                        zd + rad_c * np.cos(th_ring),
                    ]) + off.reshape(1, 3)
                    seg_c = np.empty((2 * (len(pts_c) - 1), 3), dtype=np.float32)
                    seg_c[0::2] = pts_c[:-1]
                    seg_c[1::2] = pts_c[1:]
                    ring_segs.append(seg_c)
                # 12 o'clock TDC spoke
                tdc = np.array([
                    [xd + 0.0015 * D_disk, yd, zd + float(r_up[0])],
                    [xd + 0.0015 * D_disk, yd, zd + 1.08 * R_disk],
                ], dtype=np.float32) + off
                ring_segs.append(tdc)
                arrays["disk_rings"] = np.vstack(ring_segs).astype(np.float32)

                # In-plane tangential + radial velocity arrows on the 3D wake disk
                r_sel = np.unique(np.linspace(2, len(pd_r) - 2, 4).round().astype(int))
                th_sel = np.arange(0, len(pd_th), max(1, len(pd_th) // 24))
                RR_q, TT_q = np.meshgrid(pd_r[r_sel], pd_th[th_sel], indexing="ij")
                ur_q = pd_ur[np.ix_(r_sel, th_sel)]
                ut_q = pd_ut[np.ix_(r_sel, th_sel)]
                vy_q = ur_q * np.sin(TT_q) + ut_q * np.cos(TT_q)
                vz_q = ur_q * np.cos(TT_q) - ut_q * np.sin(TT_q)
                mag_q = np.hypot(vy_q, vz_q)
                ok_q = np.isfinite(mag_q) & (mag_q > 1.0e-3)
                quiv_dk = np.empty((0, 3), dtype=np.float32)
                if np.any(ok_q):
                    ref_q = max(float(np.percentile(mag_q[ok_q], 95.0)), 0.04)
                    sc_q = (0.16 * R_disk) / ref_q
                    yq0 = (yd + RR_q * np.sin(TT_q))[ok_q].ravel()
                    zq0 = (zd + RR_q * np.cos(TT_q))[ok_q].ravel()
                    dyq = np.clip(vy_q[ok_q].ravel() * sc_q, -0.24 * R_disk, 0.24 * R_disk)
                    dzq = np.clip(vz_q[ok_q].ravel() * sc_q, -0.24 * R_disk, 0.24 * R_disk)
                    yq1, zq1 = yq0 + dyq, zq0 + dzq
                    px_q, pz_q = -dzq, dyq
                    nq = len(yq0)
                    quiv_dk = np.empty((6 * nq, 3), dtype=np.float32)
                    quiv_dk[:, 0] = float(xd + 0.0025 * D_disk)
                    quiv_dk[0::6, 1], quiv_dk[0::6, 2] = yq0, zq0
                    quiv_dk[1::6, 1], quiv_dk[1::6, 2] = yq1, zq1
                    quiv_dk[2::6, 1], quiv_dk[2::6, 2] = yq1, zq1
                    quiv_dk[3::6, 1], quiv_dk[3::6, 2] = yq1 - 0.30 * dyq + 0.16 * px_q, zq1 - 0.30 * dzq + 0.16 * pz_q
                    quiv_dk[4::6, 1], quiv_dk[4::6, 2] = yq1, zq1
                    quiv_dk[5::6, 1], quiv_dk[5::6, 2] = yq1 - 0.30 * dyq - 0.16 * px_q, zq1 - 0.30 * dzq - 0.16 * pz_q
                    quiv_dk = (quiv_dk + off).astype(np.float32)
                    arrays["disk_quiver"] = quiv_dk

                # 2D Polar & Circumferential/Radial analytics summary for Studio 2 Right Dock
                r_norm = pd_r / max(R_disk, 1e-9)
                th_deg = np.degrees(pd_th)
                w_2d = 1.0 - pd_ua
                # Area-weighted mean wake over annulus
                dr_w = r_norm[:, None] * np.ones_like(pd_ua)
                fin_dk = np.isfinite(pd_ua)
                ua_mean = float(np.sum(np.where(fin_dk, pd_ua * dr_w, 0.0)) / max(np.sum(np.where(fin_dk, dr_w, 0.0)), 1e-12))
                w_mean = 1.0 - ua_mean
                ut_rms = float(np.sqrt(np.nanmean(pd_ut ** 2))) if np.isfinite(pd_ut).any() else 0.0
                i_07 = int(np.argmin(np.abs(r_norm - 0.7)))
                w_07 = np.nan_to_num(w_2d[i_07], nan=w_mean)
                ut_07 = np.nan_to_num(pd_ut[i_07], nan=0.0)
                c_fft = np.fft.rfft(w_07) / max(len(w_07), 1)
                harmonics = [round(float(2.0 * abs(c_fft[h])), 4) for h in range(1, min(6, len(c_fft)))]
                rad_w = [round(float(np.nanmean(w_2d[ir])) if np.isfinite(w_2d[ir]).any() else w_mean, 4) for ir in range(len(r_norm))]
                rad_ut = [round(float(np.nanmean(np.abs(pd_ut[ir]))) if np.isfinite(pd_ut[ir]).any() else 0.0, 4) for ir in range(len(r_norm))]

                meta["wake_polar_2d"] = {
                    "mode": active_mode,
                    "D_m": round(D_disk, 5),
                    "R_m": round(R_disk, 5),
                    "hub_ratio": round(float(r_norm[0]), 4),
                    "center_cfd": [round(xd, 4), round(yd, 4), round(zd, 4)],
                    "center_model": [round(float(xd + off[0, 0]), 4), round(float(yd + off[0, 1]), 4), round(float(zd + off[0, 2]), 4)],
                    "w_mean": round(w_mean, 4),
                    "ua_mean": round(ua_mean, 4),
                    "ut_rms": round(ut_rms, 4),
                    "ut_max": round(float(np.nanmax(np.abs(pd_ut))) if np.isfinite(pd_ut).any() else 0.0, 4),
                    "harmonics_07R": harmonics,
                    "r_over_R": [round(float(x), 4) for x in r_norm],
                    "theta_deg": [round(float(x), 1) for x in th_deg],
                    "radial_w": rad_w,
                    "radial_abs_ut": rad_ut,
                    "circ_07R_w": [round(float(x), 4) for x in w_07],
                    "circ_07R_ut": [round(float(x), 4) for x in ut_07],
                    "grid_ua": [[round(float(v), 4) if np.isfinite(v) else None for v in row] for row in pd_ua],
                    "grid_ut": [[round(float(v), 4) if np.isfinite(v) else None for v in row] for row in pd_ut],
                    "grid_ur": [[round(float(v), 4) if np.isfinite(v) else None for v in row] for row in pd_ur],
                }

                meta["layers"]["wake_disk"] = {
                    "vertexCount": int(len(dk_pos)),
                    "triangleCount": int(len(dk_tri)),
                    "quiverSegments": int(len(quiv_dk) // 2),
                    "D_m": round(D_disk, 5),
                    "w_mean": round(w_mean, 4),
                    "ua_mean": round(ua_mean, 4),
                    "scalars": {
                        "disk_wake": (
                            _sym_scalar_bounds_dict(np.where(valid_dk, wake_up, np.nan), "Effective Wake / Jet 1 − u_a/V", floor=0.15)
                            if active_mode == "selfprop"
                            else _scalar_bounds_dict(np.where(valid_dk, wake_up, np.nan), "Nominal Wake w = 1 − u_a/V", "wake")
                        ),
                        "disk_ua": _scalar_bounds_dict(np.where(valid_dk, ua_up, np.nan), "Axial Velocity u_a/V", "u"),
                        "disk_ut": _sym_scalar_bounds_dict(np.where(valid_dk, ut_up, np.nan), "Tangential Swirl u_t/V", floor=0.05),
                        "disk_ur": _sym_scalar_bounds_dict(np.where(valid_dk, ur_up, np.nan), "Radial Velocity u_r/V", floor=0.04),
                    },
                }

        # 5. Volumetric 3D Streamline Tubes + Animated Phase
        if want_sl and "sl_points" in ff and "sl_offsets" in ff and "sl_u" in ff:
            sl_p, sl_n, sl_t, sl_u_v, sl_ph, n_lines = _extrude_streamline_tubes(
                ff["sl_points"],
                ff["sl_offsets"],
                ff["sl_u"],
                off,
                radius=0.00085 * L,
                pulse_wavelength=0.16 * L,
                mirror_half=bool(is_half_ff and mirror_half),
                n_sides=5,
                max_pts_per_line=96,
            )
            if len(sl_t) > 0:
                arrays["sl_positions"] = sl_p
                arrays["sl_normals"] = sl_n
                arrays["sl_indices"] = sl_t
                arrays["sl_u"] = sl_u_v
                arrays["sl_phase"] = sl_ph
                meta["layers"]["streamlines"] = {
                    "vertexCount": int(len(sl_p)),
                    "triangleCount": int(len(sl_t)),
                    "lineCount": int(n_lines),
                    "scalars": {
                        "sl_u": _scalar_bounds_dict(sl_u_v, "Streamline Speed u/V", "u"),
                    },
                }

        # 6. Volumetric 3D Vortex-Core (Q-Criterion / -lambda_2) & Suction-Pocket (-Cp) Iso-Surfaces
        vol_prep = _prepare_cached_vtk_volume(ff, L, mirror_half=bool(mirror_half))
        if vol_prep is not None:
            img_vtk, vol_stats = vol_prep
            crit_key = "lambda2" if str(vortex_criterion or "q").lower() in ("lambda2", "l2", "neg_l2") else "q"
            crit_arr_name = "vol_neg_l2" if crit_key == "lambda2" else "vol_q"
            c_stat = vol_stats[crit_key]
            s_stat = vol_stats["suction"]
            eff_vort_lvl = float(c_stat["default"] if vortex_level is None else max(float(vortex_level), 1.0e-5))
            eff_suct_lvl = float(s_stat["default"] if suction_level is None else max(float(suction_level), 1.0e-5))
            meta["isosurface_ranges"] = vol_stats
            meta["vortex_criterion"] = crit_key
            meta["vortex_level"] = round(eff_vort_lvl, 5)
            meta["suction_level"] = round(eff_suct_lvl, 5)

            if want_iso and only_k in ("all", "isosurface", "vortex") and c_stat.get("available"):
                vp_p, vp_n, vp_t, vp_sc = _extract_vtk_isosurface_mesh(
                    img_vtk,
                    crit_arr_name,
                    eff_vort_lvl,
                    off,
                    ("vol_u", "vol_hn", "vol_wx", "vol_cp"),
                )
                if len(vp_t) > 0:
                    arrays["vort_positions"] = vp_p
                    arrays["vort_normals"] = vp_n
                    arrays["vort_indices"] = vp_t
                    arrays["vort_u"] = vp_sc["vol_u"]
                    arrays["vort_hn"] = vp_sc["vol_hn"]
                    arrays["vort_wx"] = vp_sc["vol_wx"]
                    arrays["vort_cp"] = vp_sc["vol_cp"]
                meta["layers"]["vortex_isosurface"] = {
                    "criterion": crit_key,
                    "criterionLabel": "−λ₂ L²/V²" if crit_key == "lambda2" else "Q* = Q L²/V²",
                    "level": round(eff_vort_lvl, 5),
                    "vertexCount": int(len(vp_p)),
                    "triangleCount": int(len(vp_t)),
                    "scalars": {
                        "vort_hn": {
                            "label": "Normalized Helicity H_n = (u·ω)/(|u||ω|)",
                            "min": -1.0,
                            "max": 1.0,
                            "mean": round(float(np.mean(vp_sc["vol_hn"])) if len(vp_p) else 0.0, 4),
                            "diverging": True,
                        },
                        "vort_u": _scalar_bounds_dict(vp_sc["vol_u"] if len(vp_p) else np.array([0.6, 1.2]), "Axial Velocity u/V", "u"),
                        "vort_wx": _sym_scalar_bounds_dict(vp_sc["vol_wx"] if len(vp_p) else np.array([-2.0, 2.0]), "Axial Vorticity ω_x L/V", floor=0.8),
                        "vort_cp": _sym_scalar_bounds_dict(vp_sc["vol_cp"] if len(vp_p) else np.array([-0.2, 0.2]), "Dynamic Pressure Cp", floor=0.06),
                    },
                }

            if want_iso and only_k in ("all", "isosurface", "suction") and s_stat.get("available"):
                sp2_p, sp2_n, sp2_t, sp2_sc = _extract_vtk_isosurface_mesh(
                    img_vtk,
                    "vol_neg_cp",
                    eff_suct_lvl,
                    off,
                    ("vol_cp", "vol_u"),
                )
                if len(sp2_t) > 0:
                    arrays["suct_positions"] = sp2_p
                    arrays["suct_normals"] = sp2_n
                    arrays["suct_indices"] = sp2_t
                    arrays["suct_cp"] = sp2_sc["vol_cp"]
                    arrays["suct_u"] = sp2_sc["vol_u"]
                meta["layers"]["suction_isosurface"] = {
                    "level": round(eff_suct_lvl, 5),
                    "cpThreshold": round(-eff_suct_lvl, 5),
                    "vertexCount": int(len(sp2_p)),
                    "triangleCount": int(len(sp2_t)),
                    "scalars": {
                        "suct_cp": _sym_scalar_bounds_dict(sp2_sc["vol_cp"] if len(sp2_p) else np.array([-0.25, 0.0]), "Dynamic Suction Cp", floor=0.06),
                        "suct_u": _scalar_bounds_dict(sp2_sc["vol_u"] if len(sp2_p) else np.array([0.8, 1.2]), "Local Speed u/V", "u"),
                    },
                }

        meta["available"] = bool(meta["layers"])
        return pack_binary_bundle(meta, arrays)

    # Fallback when flowfield.npz is absent: check surfaces_3d.npz for hplane_* / plane_*
    s3d_path = post_dir / "surfaces_3d.npz"
    if s3d_path.is_file():
        with np.load(s3d_path, allow_pickle=False) as d3:
            k3 = set(d3.files)
            meta["source"] = "surfaces_3d.npz"
            meta["available_modes"] = ["bare"]
            if "hplane_vertices" in k3 and "hplane_triangles" in k3 and "hplane_u_over_V" in k3:
                hp_v = np.asarray(d3["hplane_vertices"], dtype=np.float32) + off
                hp_t = np.asarray(d3["hplane_triangles"], dtype=np.uint32)
                hp_u = np.asarray(d3["hplane_u_over_V"], dtype=np.float32).ravel()
                if len(hp_t) > 0:
                    arrays["dep_positions"] = hp_v
                    arrays["dep_normals"] = _compute_vertex_normals(hp_v, hp_t)
                    arrays["dep_indices"] = hp_t
                    arrays["dep_u"] = np.nan_to_num(hp_u, nan=1.0)
                    arrays["dep_wake"] = np.nan_to_num(1.0 - hp_u, nan=0.0)
                    meta["layers"]["depth_plane"] = {
                        "vertexCount": int(len(hp_v)),
                        "triangleCount": int(len(hp_t)),
                        "scalars": {
                            "dep_u": _scalar_bounds_dict(hp_u, "Axial Velocity u/V", "u"),
                            "dep_wake": _scalar_bounds_dict(1.0 - hp_u, "Wake Deficit 1 − u/V", "wake"),
                        },
                    }
            if "plane_vertices" in k3 and "plane_triangles" in k3 and "plane_wake" in k3:
                pl_v = np.asarray(d3["plane_vertices"], dtype=np.float32) + off
                pl_t = np.asarray(d3["plane_triangles"], dtype=np.uint32)
                pl_w = np.asarray(d3["plane_wake"], dtype=np.float32).ravel()
                if len(pl_t) > 0:
                    arrays["disk_positions"] = pl_v
                    arrays["disk_normals"] = _compute_vertex_normals(pl_v, pl_t)
                    arrays["disk_indices"] = pl_t
                    arrays["disk_wake"] = np.nan_to_num(pl_w, nan=0.0)
                    arrays["disk_ua"] = np.nan_to_num(1.0 - pl_w, nan=1.0)
                    meta["layers"]["wake_disk"] = {
                        "vertexCount": int(len(pl_v)),
                        "triangleCount": int(len(pl_t)),
                        "quiverSegments": 0,
                        "scalars": {
                            "disk_wake": _scalar_bounds_dict(pl_w, "Nominal Wake w = 1 − u_a/V", "wake"),
                            "disk_ua": _scalar_bounds_dict(1.0 - pl_w, "Axial Velocity u_a/V", "u"),
                        },
                    }
            meta["available"] = bool(meta["layers"])
    return pack_binary_bundle(meta, arrays)
