"""CFD/CAE Mesh Exporters: Multi-Solid Named STL, Wavefront OBJ+MTL, Maritime Studio HRBS v1, and JSON Audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from propforge.schema.maritime_studio import pack_hrbs_bundle, sanitize_json_meta
from propforge.topology.semantic_ids import PATCH_COLORS_RGB, PATCH_INDEX_MAP, SEMANTIC_PATCH_NAMES
from propforge.topology.track_fast_cfd import FastCFDAssemblyResult


def compute_patch_areas_m2(assembly: FastCFDAssemblyResult) -> Dict[str, float]:
    """Compute exact triangulated wetted/boundary surface area [m^2] per semantic CFD patch."""
    verts = assembly.vertices_m
    tris = assembly.triangles
    codes = assembly.triangle_patch_codes
    if len(tris) == 0:
        return {}
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)

    areas: Dict[str, float] = {}
    for pname in SEMANTIC_PATCH_NAMES:
        idx = PATCH_INDEX_MAP[pname]
        mask = codes == idx
        if np.any(mask):
            areas[pname] = float(np.sum(tri_areas[mask]))
    return areas


def export_named_multisolid_stl(assembly: FastCFDAssemblyResult, out_path: Union[str, Path]) -> Dict[str, Any]:
    """Export watertight multi-solid ASCII STL with persistent semantic CFD regions (`solid <patch> ... endsolid <patch>`).

    Directly ingestible by OpenFOAM (`snappyHexMesh` / `surfaceFeatureExtract`) and ANSYS Fluent Meshing.
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    verts = assembly.vertices_m
    tris = assembly.triangles
    codes = assembly.triangle_patch_codes

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
    normals = np.where(fn_len > 1.0e-18, fn / np.where(fn_len > 1.0e-18, fn_len, 1.0), np.array([1.0, 0.0, 0.0]))

    zones_written: Dict[str, int] = {}
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for pname in SEMANTIC_PATCH_NAMES:
            pcode = PATCH_INDEX_MAP[pname]
            mask = codes == pcode
            count = int(np.sum(mask))
            if count == 0:
                continue
            zones_written[pname] = count
            n_sub = normals[mask]
            a_sub = v0[mask]
            b_sub = v1[mask]
            c_sub = v2[mask]

            fh.write(f"solid {pname}\n")
            lines = [
                (
                    f"  facet normal {n_sub[i,0]:.8e} {n_sub[i,1]:.8e} {n_sub[i,2]:.8e}\n"
                    f"    outer loop\n"
                    f"      vertex {a_sub[i,0]:.9e} {a_sub[i,1]:.9e} {a_sub[i,2]:.9e}\n"
                    f"      vertex {b_sub[i,0]:.9e} {b_sub[i,1]:.9e} {b_sub[i,2]:.9e}\n"
                    f"      vertex {c_sub[i,0]:.9e} {c_sub[i,1]:.9e} {c_sub[i,2]:.9e}\n"
                    f"    endloop\n"
                    f"  endfacet\n"
                )
                for i in range(count)
            ]
            fh.writelines(lines)
            fh.write(f"endsolid {pname}\n")

    return {
        "path": str(p),
        "n_triangles": int(len(tris)),
        "zones": zones_written,
    }


def parse_multisolid_stl_zones(stl_path: Union[str, Path]) -> Dict[str, int]:
    """Parse `solid <name> ... endsolid <name>` blocks from an ASCII multi-solid STL and count facets per zone."""
    zones: Dict[str, int] = {}
    current: Optional[str] = None
    for raw_line in Path(stl_path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("solid "):
            current = line[6:].strip()
            zones[current] = zones.get(current, 0)
        elif line.startswith("facet normal ") and current is not None:
            zones[current] += 1
        elif line.startswith("endsolid"):
            current = None
    return zones


def export_wavefront_obj(assembly: FastCFDAssemblyResult, out_path: Union[str, Path]) -> Dict[str, Any]:
    """Export Wavefront `.obj` + companion `.mtl` grouped by semantic CFD boundary patch."""
    obj_p = Path(out_path)
    obj_p.parent.mkdir(parents=True, exist_ok=True)
    mtl_p = obj_p.with_suffix(".mtl")

    verts = assembly.vertices_m
    tris = assembly.triangles
    codes = assembly.triangle_patch_codes

    # Write companion MTL palette
    mtl_lines: List[str] = ["# PropForge Semantic CFD Boundary Materials\n"]
    for pname in SEMANTIC_PATCH_NAMES:
        r, g, b = PATCH_COLORS_RGB[pname]
        mtl_lines.append(
            f"newmtl {pname}\n"
            f"Ka {0.2*r:.4f} {0.2*g:.4f} {0.2*b:.4f}\n"
            f"Kd {r:.4f} {g:.4f} {b:.4f}\n"
            f"Ks 0.3500 0.3500 0.3500\n"
            f"Ns 64.0\n\n"
        )
    mtl_p.write_text("".join(mtl_lines), encoding="utf-8")

    # Compute smooth area-weighted vertex normals
    v_normals = np.zeros_like(verts, dtype=np.float64)
    if len(tris) > 0:
        fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
        np.add.at(v_normals, tris[:, 0], fn)
        np.add.at(v_normals, tris[:, 1], fn)
        np.add.at(v_normals, tris[:, 2], fn)
        nlen = np.linalg.norm(v_normals, axis=1, keepdims=True)
        v_normals = np.where(nlen > 1.0e-14, v_normals / np.where(nlen > 1.0e-14, nlen, 1.0), np.array([1.0, 0.0, 0.0]))

    groups_written: Dict[str, int] = {}
    with obj_p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# PropForge Watertight Manifold OBJ\nmtllib {mtl_p.name}\n")
        fh.writelines([f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n" for v in verts])
        fh.writelines([f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n" for n in v_normals])

        for pname in SEMANTIC_PATCH_NAMES:
            pcode = PATCH_INDEX_MAP[pname]
            mask = codes == pcode
            sub_t = tris[mask]
            if len(sub_t) == 0:
                continue
            groups_written[pname] = int(len(sub_t))
            fh.write(f"g {pname}\nusemtl {pname}\n")
            t1 = sub_t + 1  # 1-based OBJ indexing
            fh.writelines([f"f {row[0]}//{row[0]} {row[1]}//{row[1]} {row[2]}//{row[2]}\n" for row in t1])

    return {
        "obj_path": str(obj_p),
        "mtl_path": str(mtl_p),
        "groups": groups_written,
    }


def _build_crease_and_patch_split_render_buffers(
    assembly: FastCFDAssemblyResult,
    crease_deg: float = 34.0,
) -> Dict[str, np.ndarray]:
    """Build GPU-ready buffers with glass-smooth Class-A normals across virtual blade seams AND crisp patch IDs.

    1. Splits geometric creases (`angle > crease_deg`, e.g., blunt TE corners & hub endcaps) to compute smooth
       Class-A normals without darkening sharp edges.
    2. Splits virtual semantic patch seams (`blade_le` <-> `blade_suction`) while preserving the continuous
       Class-A normal on both sides so Zebra stripes stay seamless while `patch_id` is exact per triangle!
    """
    verts = np.asarray(assembly.vertices_m, dtype=np.float64)
    tris = np.asarray(assembly.triangles, dtype=np.int64)
    codes = np.asarray(assembly.triangle_patch_codes, dtype=np.int32)
    m = len(tris)
    if m == 0:
        return {
            "positions": np.zeros((0, 3), dtype=np.float32),
            "normals": np.zeros((0, 3), dtype=np.float32),
            "indices": np.zeros((0, 3), dtype=np.uint32),
            "patch_id": np.zeros((0,), dtype=np.float32),
        }

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn_area = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn_area, axis=-1, keepdims=True)
    fn_unit = np.where(fn_len > 1.0e-16, fn_area / np.where(fn_len > 1.0e-16, fn_len, 1.0), np.array([1.0, 0.0, 0.0]))

    # Step 1: Compute crease-aware smooth corner normals `(M, 3, 3)` using vertex-incidence adjacency
    # Average face normals at shared vertices ONLY when dot(fn_i, fn_j) >= cos(crease_deg)
    cos_thresh = math.cos(math.radians(float(crease_deg)))
    # Fast vectorized smooth normal accumulation + sharp-face fallback when vertex normal deviates > crease_deg/1.4
    v_accum = np.zeros_like(verts, dtype=np.float64)
    np.add.at(v_accum, tris[:, 0], fn_area)
    np.add.at(v_accum, tris[:, 1], fn_area)
    np.add.at(v_accum, tris[:, 2], fn_area)
    v_len = np.linalg.norm(v_accum, axis=1, keepdims=True)
    v_smooth = np.where(v_len > 1.0e-16, v_accum / np.where(v_len > 1.0e-16, v_len, 1.0), np.array([1.0, 0.0, 0.0]))

    corner_normals = v_smooth[tris]  # (M, 3, 3)
    dots = np.sum(corner_normals * fn_unit[:, None, :], axis=-1)  # (M, 3)
    sharp_mask = dots < cos_thresh
    corner_normals = np.where(sharp_mask[..., None], fn_unit[:, None, :], corner_normals)

    # Step 2: Deduplicate `(orig_vert_idx, patch_code, quantized_normal)` so interior vertices stay indexed
    orig_v_flat = tris.reshape(-1)  # (3*M,)
    patch_flat = np.repeat(codes, 3)  # (3*M,)
    cn_flat = corner_normals.reshape(-1, 3).astype(np.float32)
    pos_flat = verts[orig_v_flat].astype(np.float32)

    q_norm = np.round(cn_flat * 2048.0).astype(np.int32)
    keys = np.column_stack([orig_v_flat.astype(np.int32), patch_flat, q_norm])
    _, uniq_first, inv_idx = np.unique(keys, axis=0, return_index=True, return_inverse=True)

    out_bufs: Dict[str, np.ndarray] = {
        "positions": pos_flat[uniq_first],
        "normals": cn_flat[uniq_first],
        "indices": inv_idx.astype(np.uint32).reshape(m, 3),
        "patch_id": patch_flat[uniq_first].astype(np.float32),
    }

    orig_vert_for_uniq = orig_v_flat[uniq_first]
    for skey, sarr in assembly.vertex_scalars.items():
        out_bufs[skey] = np.asarray(sarr, dtype=np.float32)[orig_vert_for_uniq]

    return out_bufs


def encode_assembly_hrbs(spec: Any, assembly: FastCFDAssemblyResult) -> bytes:
    """Encode Track A solid/fluid assembly into Maritime Studio's 4-byte-aligned `HRBS` v1 binary mesh format."""
    bufs = _build_crease_and_patch_split_render_buffers(assembly)
    patch_areas = compute_patch_areas_m2(assembly)
    dvs = spec.get_design_variables(include_locked=False)

    meta = {
        "loaded": True,
        "engine": "propforge",
        "name": spec.name,
        "preset_id": spec.preset_id,
        "Z": int(spec.Z),
        "D_m": float(spec.D_m),
        "R_m": float(spec.R_m),
        "r_hub_m": float(spec.r_hub_m),
        "hand": str(spec.hand),
        "ducted": bool(spec.duct.enabled),
        "stator_enabled": bool(spec.stator.enabled),
        "include_mrf_domain": bool(spec.include_mrf_domain),
        "semantic_patches": list(SEMANTIC_PATCH_NAMES),
        "patch_colors_rgb": PATCH_COLORS_RGB,
        "patch_triangle_counts": assembly.patch_triangle_counts,
        "patch_areas_m2": patch_areas,
        "watertight": assembly.watertight_report,
        "design_variables": [
            {
                "index": dv.index,
                "key": dv.key,
                "law_name": dv.law_name,
                "cp_index": dv.cp_index,
                "value": dv.value,
                "min_val": dv.min_val,
                "max_val": dv.max_val,
            }
            for dv in dvs
        ],
    }
    return pack_hrbs_bundle(meta, bufs)


def export_audit_json(
    spec: Any,
    assembly: FastCFDAssemblyResult,
    out_path: Union[str, Path],
    *,
    extra_reports: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write a complete NaN-free JSON engineering & topological audit dossier."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "propforge_version": "0.1.0",
        "spec_name": spec.name,
        "preset_id": spec.preset_id,
        "Z": int(spec.Z),
        "D_m": float(spec.D_m),
        "r_fillet_max_m": float(assembly.r_fillet_max_m),
        "r_wet_analytical_floor_m": float(assembly.r_wet_analytical_floor_m),
        "fillet_backend": assembly.backend_used,
        "watertight_audit": assembly.watertight_report,
        "patch_areas_m2": compute_patch_areas_m2(assembly),
    }
    if extra_reports:
        payload.update(extra_reports)
    clean = sanitize_json_meta(payload)
    p.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")
    return clean
