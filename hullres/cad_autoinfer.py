"""
cad_autoinfer.py — Universal CAD Normalizer & Operating-Envelope Inference Engine.

Inspects any arbitrary hull mesh or CAD file (STL, OBJ, PLY, STEP, IGES, BREP, or
``trimesh.Trimesh``) and deterministically infers:
  1. Unit scale (``mm``, ``cm``, ``in``, ``ft``, ``m``) + model-vs-ship scale ambiguity,
  2. Vertical ``up_axis`` (``±z``, ``±y``, ``±x``) and longitudinal ``length_axis`` (bow -> ``-x``),
  3. Bilateral symmetry plane ``y_symmetry_plane_m`` so off-centerline full monohulls center cleanly
     via ``dy = -y_symmetry_plane_m`` and are never misclassified as half-hulls,
  4. Vessel topology (``monohull``, ``catamaran``, ``trimaran``, ``swath``, ``barge``, ``planing``, ``submerged``),
     per-demihull lateral offsets ``±y_demi``, and demihull vs overall beams,
  5. Realistic design draft ``T_design_m`` (ignoring superstructures, masts, and deckhouses) and
     regime-appropriate service Froude number / speed ``V_service_ms``,
  6. Recommended propulsor shaft count (``1..4``), propulsor family, solver motion mode, and appendages.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

G_STD = 9.81
KNOT_TO_MS = 0.5144444444444445

UNIT_SCALES: Dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "mm": 1.0e-3,
    "millimeter": 1.0e-3,
    "millimeters": 1.0e-3,
    "millimetre": 1.0e-3,
    "millimetres": 1.0e-3,
    "cm": 1.0e-2,
    "centimeter": 1.0e-2,
    "centimeters": 1.0e-2,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
    "km": 1000.0,
}

AXIS_VEC: Dict[str, np.ndarray] = {
    "+x": np.array([1.0, 0.0, 0.0]),
    "-x": np.array([-1.0, 0.0, 0.0]),
    "+y": np.array([0.0, 1.0, 0.0]),
    "-y": np.array([0.0, -1.0, 0.0]),
    "+z": np.array([0.0, 0.0, 1.0]),
    "-z": np.array([0.0, 0.0, -1.0]),
}


def _frame_rot(length_axis: str, up_axis: str) -> np.ndarray:
    e_len = AXIS_VEC[length_axis.strip().lower()]
    e_up = AXIS_VEC[up_axis.strip().lower()]
    if abs(float(np.dot(e_len, e_up))) > 1e-6:
        raise ValueError(f"Non-orthogonal axes: length_axis={length_axis!r}, up_axis={up_axis!r}")
    x_cfd = -e_len
    z_cfd = e_up
    y_cfd = np.cross(z_cfd, x_cfd)
    return np.vstack([x_cfd, y_cfd, z_cfd])


def _sniff_file_unit(path: Path) -> Optional[Tuple[str, float]]:
    """Inspect CAD/mesh header bytes for explicit unit metadata."""
    try:
        raw = path.read_bytes()[:65536]
    except Exception:
        return None
    ext = path.suffix.lower()
    txt = raw.decode("latin-1", errors="ignore")
    if ext in (".step", ".stp"):
        # Note: cad_tessellate converts OCCT output to metres already, so file header unit is informational
        if re.search(r"SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.\s*\)", txt, re.I):
            return ("mm", 1.0)
        if re.search(r"CONVERSION_BASED_UNIT\s*\(\s*'INCH'", txt, re.I):
            return ("in", 1.0)
        if re.search(r"CONVERSION_BASED_UNIT\s*\(\s*'FOOT'", txt, re.I):
            return ("ft", 1.0)
        if re.search(r"SI_UNIT\s*\(\s*\x24\s*,\s*\.METRE\.\s*\)", txt, re.I):
            return ("m", 1.0)
        return None
    # STL / OBJ / PLY header comments (80-byte binary STL header or ASCII comments)
    hdr = txt[:4096]
    patterns = [
        (r"\bunits?\s*[=:]\s*(mm|millimet(?:er|re)s?)\b", "mm", 1.0e-3),
        (r"\bunits?\s*[=:]\s*(cm|centimet(?:er|re)s?)\b", "cm", 1.0e-2),
        (r"\bunits?\s*[=:]\s*(in|inch|inches)\b", "in", 0.0254),
        (r"\bunits?\s*[=:]\s*(ft|foot|feet)\b", "ft", 0.3048),
        (r"\bunits?\s*[=:]\s*(m|met(?:er|re)s?)\b", "m", 1.0),
    ]
    for pat, uname, uscale in patterns:
        if re.search(pat, hdr, re.I):
            return (uname, uscale)
    return None


def _load_mesh_for_inference(mesh_or_path: Any) -> Tuple[Any, str, Optional[Path], bool]:
    """Return ``(trimesh_obj, source_format, path_or_none, pre_scaled_cad)``."""
    import trimesh

    if hasattr(mesh_or_path, "vertices") and hasattr(mesh_or_path, "faces"):
        return mesh_or_path.copy(), "trimesh", None, False

    p = Path(mesh_or_path)
    ext = p.suffix.lower().lstrip(".")
    if p.suffix.lower() in (".step", ".stp", ".iges", ".igs", ".brep"):
        from .cad_tessellate import tessellate_cad_to_stl
        import tempfile

        tmp_stl = Path(tempfile.gettempdir()) / f"hullres_autoinfer_{p.stem}.stl"
        tessellate_cad_to_stl(p, tmp_stl, cad_units_scale=1.0)
        m = trimesh.load_mesh(str(tmp_stl), process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        return m, ext or "step", p, True

    m = trimesh.load_mesh(str(p), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    m = m.copy()
    m.merge_vertices()
    return m, ext or "stl", p, False


def _infer_units(
    L_raw: float,
    *,
    units_hint: Optional[str | float] = None,
    file_path: Optional[Path] = None,
    pre_scaled_cad: bool = False,
) -> Tuple[str, float, str]:
    """Return ``(units_detected, units_scale, confidence)``."""
    if units_hint is not None:
        if isinstance(units_hint, str):
            uh = units_hint.strip().lower()
            if uh not in ("", "auto"):
                if uh in UNIT_SCALES:
                    return (uh if len(uh) <= 2 else "m", float(UNIT_SCALES[uh]), "explicit")
                try:
                    val = float(uh)
                    if val > 0.0:
                        inv = {1.0: "m", 1e-3: "mm", 1e-2: "cm", 0.0254: "in", 0.3048: "ft"}
                        lbl = min(inv.keys(), key=lambda k: abs(math.log10(val / k)))
                        return (inv[lbl] if abs(val - lbl) / lbl < 0.02 else "m", val, "explicit")
                except ValueError:
                    pass
        elif isinstance(units_hint, (int, float)) and float(units_hint) > 0.0:
            val = float(units_hint)
            inv = {1.0: "m", 1e-3: "mm", 1e-2: "cm", 0.0254: "in", 0.3048: "ft"}
            lbl = min(inv.keys(), key=lambda k: abs(math.log10(val / k)))
            return (inv[lbl] if abs(val - lbl) / lbl < 0.02 else "m", val, "explicit")

    if file_path is not None:
        sniff = _sniff_file_unit(file_path)
        if sniff is not None:
            uname, uscale = sniff
            if pre_scaled_cad:
                # STEP/IGES tessellator already converted to metres; verify bbox sanity
                if 0.2 <= L_raw <= 500.0:
                    return (uname, 1.0, "high")
            else:
                if 0.15 <= L_raw * uscale <= 500.0:
                    return (uname, uscale, "high")

    # Pure geometric bounding-box magnitude inference (longest ship ever built ~458 m)
    if L_raw > 500.0:
        if L_raw > 6.0e5:
            # Micrometres or double-multiplied CAD
            return ("mm", 1.0e-6, "medium")
        return ("mm", 1.0e-3, "high" if L_raw >= 1500.0 else "medium")
    if 0.0 < L_raw < 0.045:
        # Exported in km or double-divided mm -> m -> mm
        return ("km", 1000.0, "high")
    return ("m", 1.0, "high" if L_raw > 10.0 else "medium")


def _mirror_asymmetry_along_axis(verts: np.ndarray, axis: int, n_sample: int = 800) -> Tuple[float, float]:
    """Measure normalized bilateral mirror asymmetry along ``axis`` about both ``0.0`` and ``mid``.
    Returns ``(best_gap_over_span, y_sym_coord)``.
    """
    if len(verts) == 0:
        return 0.0, 0.0
    lo, hi = float(verts[:, axis].min()), float(verts[:, axis].max())
    span = max(hi - lo, 1e-9)
    mid = 0.5 * (lo + hi)
    idx = np.linspace(0, len(verts) - 1, min(n_sample, len(verts))).astype(int)
    pts = verts[idx]

    # Fast KD-tree nearest neighbour check
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(verts)
        best_gap = float("inf")
        best_c = mid
        cands = [mid]
        if abs(lo) <= 0.03 * span or abs(hi) <= 0.03 * span:
            # Half-hull candidate: if one bound sits on 0, check whether open/flat plane is at 0
            pass
        for c in cands:
            mir = pts.copy()
            mir[:, axis] = 2.0 * c - mir[:, axis]
            d, _ = tree.query(mir, k=1)
            gap = float(np.percentile(d, 95)) / span
            if gap < best_gap:
                best_gap = gap
                best_c = c
        return best_gap, best_c
    except Exception:
        return 1.0, mid


def _has_symmetry_cap_or_open_loop_at(mesh, axis: int, coord: float, tol: float) -> bool:
    """True when ``mesh`` has either a large flat planar cap or an open boundary edge loop on ``coord``."""
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    if len(faces) == 0:
        return False
    tri = verts[faces]
    # 1. Flat planar cap check on coord (>= 1 face, e.g. 2-triangle box centreplane cap)
    on_plane = np.all(np.abs(tri[:, :, axis] - coord) <= tol, axis=1)
    if int(np.sum(on_plane)) >= 1:
        areas = np.asarray(mesh.area_faces, dtype=float)
        if float(np.sum(areas[on_plane])) > 0.015 * float(np.sum(areas)):
            return True
    # 2. Open boundary edges lying on coord
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    open_e = uniq[counts == 1]
    if len(open_e) >= 4:
        ev = verts[open_e]
        near = np.all(np.abs(ev[:, :, axis] - coord) <= tol, axis=1)
        if int(np.sum(near)) >= max(4, int(0.25 * len(open_e))):
            return True
    return False


def _slice_spans_along_axis(
    verts: np.ndarray,
    faces: np.ndarray,
    l_idx: int,
    b_idx: int,
    u_idx: int,
    u_lo: Optional[float] = None,
    u_hi: Optional[float] = None,
    n_slices: int = 48,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact edge-plane cross-section spans ``(u_grid, L_u, B_u)`` along ``u_idx``.
    Immune to coarse 2-triangle CAD box walls and non-manifold multi-solid concatenations."""
    lo = float(verts[:, u_idx].min()) if u_lo is None else float(u_lo)
    hi = float(verts[:, u_idx].max()) if u_hi is None else float(u_hi)
    span = max(hi - lo, 1e-9)
    uq = np.linspace(lo + 0.012 * span, hi - 0.012 * span, n_slices)
    L_u = np.zeros(n_slices, dtype=float)
    B_u = np.zeros(n_slices, dtype=float)
    if len(faces) == 0:
        return uq, L_u, B_u

    e_raw = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(e_raw, axis=1), axis=0)
    p0 = verts[edges[:, 0]]
    p1 = verts[edges[:, 1]]
    swap = p0[:, u_idx] > p1[:, u_idx]
    if np.any(swap):
        p0_s = np.where(swap[:, None], p1, p0)
        p1_s = np.where(swap[:, None], p0, p1)
        p0, p1 = p0_s, p1_s
    u0 = p0[:, u_idx]
    u1 = p1[:, u_idx]
    du = u1 - u0

    for k, q in enumerate(uq):
        cross = (u0 <= q) & (u1 >= q)
        if int(np.sum(cross)) < 2:
            continue
        du_c = du[cross]
        t = np.where(du_c > 1e-12, (q - u0[cross]) / np.maximum(du_c, 1e-12), 0.5)
        l_pts = p0[cross, l_idx] + t * (p1[cross, l_idx] - p0[cross, l_idx])
        b_pts = p0[cross, b_idx] + t * (p1[cross, b_idx] - p0[cross, b_idx])
        L_u[k] = float(l_pts.max() - l_pts.min())
        B_u[k] = float(b_pts.max() - b_pts.min())
    return uq, L_u, B_u


def _main_hull_band_along_axis(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    fcen: np.ndarray,
    l_idx: int,
    b_idx: int,
    u_idx: int,
) -> Tuple[float, float]:
    """Identify ``(u_body_lo, u_body_hi)`` of the main hull body along ``u_idx``,
    excluding narrow or short deckhouses, superstructures, masts, and fin appendages."""
    u_lo, u_hi = float(verts[:, u_idx].min()), float(verts[:, u_idx].max())
    u_span = max(u_hi - u_lo, 1e-9)
    uq, L_u, B_u = _slice_spans_along_axis(verts, faces, l_idx, b_idx, u_idx, u_lo, u_hi, n_slices=48)
    L_max = max(float(np.max(L_u)) if len(L_u) else 0.0, float(verts[:, l_idx].max() - verts[:, l_idx].min()), 1e-9)
    B_max = max(float(np.max(B_u)) if len(B_u) else 0.0, float(verts[:, b_idx].max() - verts[:, b_idx].min()), 1e-9)

    core = np.where((L_u >= 0.45 * L_max) & (B_u >= 0.68 * B_max))[0]
    if len(core) == 0:
        core = np.where((L_u >= 0.35 * L_max) & (B_u >= 0.50 * B_max))[0]
    if len(core) == 0:
        return u_lo, u_hi

    i_lo, i_hi = int(core[0]), int(core[-1])
    du_q = float(uq[1] - uq[0]) if len(uq) > 1 else 0.02 * u_span

    # Extend outward only across smooth full-length keel/V-bottom tapers (never past a flat horizontal weather step-deck)
    step_lo_area = float(
        np.sum(areas[(np.abs(fcen[:, u_idx] - uq[i_lo]) <= 1.25 * du_q) & (np.abs(normals[:, u_idx]) > 0.975)])
    )
    if step_lo_area < 0.06 * L_max * B_max:
        k = i_lo - 1
        while k >= 0 and L_u[k] >= 0.42 * L_max and B_u[k] <= B_u[k + 1] + 0.04 * B_max:
            i_lo = k
            k -= 1

    step_hi_area = float(
        np.sum(areas[(np.abs(fcen[:, u_idx] - uq[i_hi]) <= 1.25 * du_q) & (np.abs(normals[:, u_idx]) > 0.975)])
    )
    if step_hi_area < 0.06 * L_max * B_max:
        k = i_hi + 1
        while k < len(uq) and L_u[k] >= 0.42 * L_max and B_u[k] <= B_u[k - 1] + 0.04 * B_max:
            i_hi = k
            k += 1

    # Refine transition brackets at i_lo / i_hi to snap cleanly to the weather deck / keel
    if i_lo == 0 or (uq[i_lo] - u_lo) <= 0.045 * u_span:
        u_body_lo = u_lo
    else:
        uq_f, L_f, B_f = _slice_spans_along_axis(
            verts, faces, l_idx, b_idx, u_idx, float(uq[i_lo - 1]), float(uq[i_lo]), n_slices=10
        )
        ok_f = np.where((L_f >= 0.42 * L_max) & (B_f >= 0.65 * B_max))[0]
        u_body_lo = float(uq_f[int(ok_f[0])]) if len(ok_f) else float(uq[i_lo])

    if i_hi == len(uq) - 1 or (u_hi - uq[i_hi]) <= 0.045 * u_span:
        u_body_hi = u_hi
    else:
        uq_f, L_f, B_f = _slice_spans_along_axis(
            verts, faces, l_idx, b_idx, u_idx, float(uq[i_hi]), float(uq[i_hi + 1]), n_slices=10
        )
        ok_f = np.where((L_f >= 0.42 * L_max) & (B_f >= 0.65 * B_max))[0]
        u_body_hi = float(uq_f[int(ok_f[-1])]) if len(ok_f) else float(uq[i_hi])

    if u_body_hi - u_body_lo < 0.12 * u_span:
        return u_lo, u_hi
    return u_body_lo, u_body_hi


def _infer_axes(
    mesh,
    *,
    length_axis_hint: Optional[str] = None,
    up_axis_hint: Optional[str] = None,
) -> Tuple[str, str, List[str]]:
    """Infer ``(length_axis, up_axis, notes)`` so ``_frame_rot`` places bow at ``-x``, up at ``+z``."""
    notes: List[str] = []
    verts = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    if len(verts) < 4 or len(faces) < 2:
        return (length_axis_hint or "+x", up_axis_hint or "+z", notes)

    ext = verts.max(axis=0) - verts.min(axis=0)
    names = ["x", "y", "z"]

    explicit_len = length_axis_hint.strip().lower() if (length_axis_hint and str(length_axis_hint).strip().lower() not in ("", "auto")) else None
    explicit_up = up_axis_hint.strip().lower() if (up_axis_hint and str(up_axis_hint).strip().lower() not in ("", "auto")) else None

    if explicit_len and explicit_up:
        return explicit_len, explicit_up, notes

    # 1. Identify longitudinal axis index (largest span)
    if explicit_len:
        l_idx = names.index(explicit_len.lstrip("+-"))
    else:
        cand_l = [i for i in range(3) if (explicit_up is None or names[i] != explicit_up.lstrip("+-"))]
        l_idx = int(max(cand_l, key=lambda i: float(ext[i])))

    rem = [i for i in range(3) if i != l_idx]

    # 2. Distinguish vertical (up) axis vs transverse (beam) axis
    if explicit_up:
        u_idx = names.index(explicit_up.lstrip("+-"))
        u_sign = "-" if explicit_up.startswith("-") else "+"
    else:
        a0, a1 = rem[0], rem[1]
        gap0, _ = _mirror_asymmetry_along_axis(verts, a0)
        gap1, _ = _mirror_asymmetry_along_axis(verts, a1)
        tol0 = max(1e-4 * float(ext[l_idx]), 1e-6)
        straddles0 = float(verts[:, a0].min()) < -5.0 * tol0 and float(verts[:, a0].max()) > 5.0 * tol0
        straddles1 = float(verts[:, a1].min()) < -5.0 * tol0 and float(verts[:, a1].max()) > 5.0 * tol0
        # If one axis already straddles 0 with bilateral symmetry (e.g. y in [-B/2, +B/2] while keel rests on z = 0),
        # that symmetric straddling axis is unambiguously the full-hull beam axis (never treat keel z = 0 as a half-hull plane!)
        if straddles0 and gap0 < 0.035 and not (straddles1 and gap1 < gap0 - 0.01):
            b_idx, u_idx = a0, a1
        elif straddles1 and gap1 < 0.035 and not (straddles0 and gap0 < gap1 - 0.01):
            b_idx, u_idx = a1, a0
        else:
            half0 = (abs(float(verts[:, a0].min())) <= tol0 or abs(float(verts[:, a0].max())) <= tol0) and _has_symmetry_cap_or_open_loop_at(
                mesh, a0, 0.0, 5.0 * tol0
            )
            half1 = (abs(float(verts[:, a1].min())) <= tol0 or abs(float(verts[:, a1].max())) <= tol0) and _has_symmetry_cap_or_open_loop_at(
                mesh, a1, 0.0, 5.0 * tol0
            )
            if half0 and not half1:
                b_idx, u_idx = a0, a1
            elif half1 and not half0:
                b_idx, u_idx = a1, a0
            elif abs(gap0 - gap1) > 0.025:
                b_idx = a0 if gap0 < gap1 else a1
                u_idx = a1 if b_idx == a0 else a0
            else:
                if 2 in (a0, a1):
                    u_idx = 2
                    b_idx = a0 if u_idx == a1 else a1
                else:
                    u_idx = a0 if ext[a0] <= ext[a1] else a1
                    b_idx = a1 if u_idx == a0 else a0

        # Determine +u vs -u on the main hull body band (excluding narrow superstructures, deckhouses, and masts)
        normals = np.asarray(mesh.face_normals, dtype=float)
        areas = np.asarray(mesh.area_faces, dtype=float)
        fcen = np.asarray(mesh.triangles_center, dtype=float)
        u_vals = verts[:, u_idx]
        b_vals = verts[:, b_idx]
        u_lo, u_hi = float(u_vals.min()), float(u_vals.max())
        u_span = max(u_hi - u_lo, 1e-9)

        u_body_lo, u_body_hi = _main_hull_band_along_axis(
            verts, faces, normals, areas, fcen, l_idx, b_idx, u_idx
        )
        h_band = max(u_body_hi - u_body_lo, 0.12 * u_span)

        # Width flare in upper vs lower quarter of the main hull body (measured via exact cross-section spans)
        uq_b, _, B_b = _slice_spans_along_axis(
            verts, faces, l_idx, b_idx, u_idx, u_body_lo, u_body_hi, n_slices=16
        )
        w_bot = float(np.mean(B_b[:4])) if len(B_b) >= 4 and np.any(B_b[:4] > 0.0) else 0.0
        w_top = float(np.mean(B_b[-4:])) if len(B_b) >= 4 and np.any(B_b[-4:] > 0.0) else 0.0
        if w_bot <= 0.0 or w_top <= 0.0:
            m_top = (u_vals >= u_body_hi - 0.25 * h_band) & (u_vals <= u_body_hi + 0.05 * h_band)
            m_bot = (u_vals >= u_body_lo - 0.05 * h_band) & (u_vals <= u_body_lo + 0.25 * h_band)
            w_top = float(np.ptp(b_vals[m_top])) if np.sum(m_top) >= 3 else 0.0
            w_bot = float(np.ptp(b_vals[m_bot])) if np.sum(m_bot) >= 3 else 0.0

        # Outward-normal orientation via Gauss divergence theorem (integral (x - x0).n dA = 3 V > 0)
        fcen_c = np.average(fcen, axis=0, weights=np.maximum(areas, 1e-12)) if len(fcen) else np.zeros(3)
        div_flux = float(np.sum(areas * np.sum((fcen - fcen_c) * normals, axis=1))) if len(fcen) else 1.0
        n_out_u = normals[:, u_idx] * (1.0 if div_flux >= 0.0 else -1.0)

        body_face_mask = (fcen[:, u_idx] >= u_body_lo - 0.05 * h_band) & (fcen[:, u_idx] <= u_body_hi + 0.05 * h_band)
        body_a = max(float(np.sum(areas[body_face_mask])), 1e-9)

        # Upward horizontal weather-deck / superstructure roof area vs downward flat keel area
        u_mid_body = 0.5 * (u_body_lo + u_body_hi)
        L_body = max(float(verts[:, l_idx].max() - verts[:, l_idx].min()), 1e-9)
        B_body = max(float(verts[:, b_idx].max() - verts[:, b_idx].min()), 1e-9)
        plan_cap = L_body * B_body
        top_deck_area = min(
            float(np.sum(areas[(fcen[:, u_idx] >= u_mid_body) & (n_out_u > 0.88)])),
            plan_cap,
        )
        bot_flat_area = min(
            float(np.sum(areas[(fcen[:, u_idx] <= u_mid_body) & (n_out_u < -0.88)])),
            plan_cap,
        )

        # Superstructure / mast protrusion tail beyond main hull body (+u has tall mast/deckhouse above u_body_hi)
        tail_score = ((u_hi - u_body_hi) - (u_body_lo - u_lo)) / u_span

        # Open boundary rim check (open-top hull)
        edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        uniq, counts = np.unique(edges, axis=0, return_counts=True)
        open_e = uniq[counts == 1]
        open_score = 0.0
        if len(open_e) >= 4:
            z_open_mean = float(np.mean(verts[open_e][:, :, u_idx]))
            open_score = (z_open_mean - u_mid_body) / max(h_band, 1e-9)

        up_score = (
            1.5 * ((w_top - w_bot) / max(w_top + w_bot, 1e-9))
            + 1.0 * ((top_deck_area - bot_flat_area) / body_a * 4.0)
            + 0.9 * tail_score
            + 2.0 * open_score
        )
        u_sign = "-" if up_score < -0.06 else "+"

    up_axis = f"{u_sign}{names[u_idx]}"

    # 3. Determine bow direction (+l vs -l) along l_idx
    if explicit_len:
        length_axis = explicit_len
    else:
        b_idx = [i for i in range(3) if i not in (l_idx, u_idx)][0]
        normals = np.asarray(mesh.face_normals, dtype=float)
        areas = np.asarray(mesh.area_faces, dtype=float)
        fcen = np.asarray(mesh.triangles_center, dtype=float)
        u_sign_f = -1.0 if up_axis.startswith("-") else 1.0
        verts_u_signed = verts.copy()
        verts_u_signed[:, u_idx] *= u_sign_f
        fcen_u_signed = fcen.copy()
        fcen_u_signed[:, u_idx] *= u_sign_f
        normals_u_signed = normals.copy()
        normals_u_signed[:, u_idx] *= u_sign_f

        ub_lo, ub_hi = _main_hull_band_along_axis(
            verts_u_signed, faces, normals_u_signed, areas, fcen_u_signed, l_idx, b_idx, u_idx
        )
        H = max(ub_hi - ub_lo, 1e-9)
        l_vals = verts[:, l_idx]
        b_vals = verts[:, b_idx]
        u_vals = verts_u_signed[:, u_idx]
        l_lo, l_hi = float(l_vals.min()), float(l_vals.max())
        L = max(l_hi - l_lo, 1e-9)
        body_v = (u_vals >= ub_lo - 0.03 * H) & (u_vals <= ub_hi + 0.03 * H)
        body_f = (fcen_u_signed[:, u_idx] >= ub_lo - 0.03 * H) & (fcen_u_signed[:, u_idx] <= ub_hi + 0.03 * H)

        # Check if closed body of revolution (submarine/UUV) vs surface hull
        # On a submarine, both nose and tail taper vertically to mid-height of the main hull body
        end_lo_m = body_v & (l_vals <= l_lo + 0.06 * L)
        end_hi_m = body_v & (l_vals >= l_hi - 0.06 * L)
        h_lo_end = float(np.ptp(u_vals[end_lo_m])) if np.sum(end_lo_m) >= 3 else H
        h_hi_end = float(np.ptp(u_vals[end_hi_m])) if np.sum(end_hi_m) >= 3 else H
        zmax_lo = float(u_vals[end_lo_m].max()) if np.sum(end_lo_m) >= 3 else ub_hi
        zmax_hi = float(u_vals[end_hi_m].max()) if np.sum(end_hi_m) >= 3 else ub_hi
        mid_m = body_v & (np.abs(l_vals - 0.5 * (l_lo + l_hi)) <= 0.15 * L)
        zmax_mid = float(u_vals[mid_m].max()) if np.sum(mid_m) >= 3 else ub_hi
        is_sub_like = (
            bool(getattr(mesh, "is_watertight", False))
            and (zmax_lo < zmax_mid - 0.20 * H)
            and (zmax_hi < zmax_mid - 0.20 * H)
            and (h_lo_end < 0.65 * H)
            and (h_hi_end < 0.65 * H)
        )

        if is_sub_like:
            # Submarine/torpedo: nose is blunter ellipsoid (larger cross-section at 6% from end) while tail tapers to a point
            w_lo = float(np.ptp(b_vals[end_lo_m])) * h_lo_end
            w_hi = float(np.ptp(b_vals[end_hi_m])) * h_hi_end
            # Positive bow_plus_score means +l is bow
            bow_plus_score = (w_hi - w_lo) / max(w_hi + w_lo, 1e-9)
        else:
            # Surface ship: stern has flat transom face, wider aft beam in lower hull, and rising stern keel overhang
            tr_lo = float(np.sum(areas[body_f & (fcen[:, l_idx] <= l_lo + 0.03 * L) & (np.abs(normals[:, l_idx]) > 0.86)]))
            tr_hi = float(np.sum(areas[body_f & (fcen[:, l_idx] >= l_hi - 0.03 * L) & (np.abs(normals[:, l_idx]) > 0.86)]))
            tot_a = max(float(np.sum(areas[body_f])), 1e-9)

            # Beam at 4% from each end in lower 65% of main hull body
            low_m = body_v & (u_vals <= ub_lo + 0.65 * H)
            s_lo = low_m & (l_vals <= l_lo + 0.06 * L)
            s_hi = low_m & (l_vals >= l_hi - 0.06 * L)
            b_lo = float(np.ptp(b_vals[s_lo])) if np.sum(s_lo) >= 3 else 0.0
            b_hi = float(np.ptp(b_vals[s_hi])) if np.sum(s_hi) >= 3 else 0.0

            # Keel elevation at 6% from each end (stern overhang is higher above keel than bow forefoot/bulb)
            k_lo_m = body_v & (l_vals <= l_lo + 0.08 * L)
            k_hi_m = body_v & (l_vals >= l_hi - 0.08 * L)
            k_lo = float(np.percentile(u_vals[k_lo_m], 5)) if np.any(k_lo_m) else ub_lo
            k_hi = float(np.percentile(u_vals[k_hi_m], 5)) if np.any(k_hi_m) else ub_lo

            # If +l is BOW: stern is at -l (tr_lo > tr_hi, b_lo > b_hi, k_lo > k_hi)
            bow_plus_score = (
                2.5 * ((tr_lo - tr_hi) / max(tr_lo + tr_hi, 0.004 * tot_a))
                + 1.2 * ((b_lo - b_hi) / max(b_lo + b_hi, 1e-9))
                + 0.8 * ((k_lo - k_hi) / H)
            )

        l_sign = "-" if bow_plus_score < -0.12 else "+"
        length_axis = f"{l_sign}{names[l_idx]}"

    if (length_axis, up_axis) != ("+x", "+z"):
        notes.append(f"Auto-oriented CAD axes: bow along {length_axis}, vertical up along {up_axis}.")
    return length_axis, up_axis, notes


def classify_symmetry_and_centerline(
    mesh_rot,
    *,
    symmetry_hint: Optional[str] = None,
) -> Tuple[str, float, List[str]]:
    """Determine ``(symmetry_kind, y_symmetry_plane_m, notes)`` on a scaled, frame-rotated mesh.

    ``symmetry_kind`` is ``"full"``, ``"half_starboard"``, or ``"half_port"``.
    Prevents off-centerline full monohulls (e.g. ``y in [3.0, 15.0] m``) from being misclassified
    as half-hulls and mirrored into accidental catamarans.
    """
    notes: List[str] = []
    verts = np.asarray(mesh_rot.vertices, dtype=float)
    if len(verts) == 0:
        return "full", 0.0, notes

    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    L = max(float(verts[:, 0].max() - verts[:, 0].min()), 1e-6)
    B_span = max(y_max - y_min, 1e-9)
    y_mid = 0.5 * (y_min + y_max)
    tol = max(1e-4 * L, 1e-5)

    sh = (symmetry_hint or "auto").strip().lower()
    if sh in ("full",):
        return "full", y_mid if abs(y_mid) > tol else 0.0, notes
    if sh in ("port", "half_port"):
        return "half_port", 0.0, notes
    if sh in ("starboard", "half", "half_starboard"):
        return "half_starboard", 0.0, notes

    # Case 1: Straddles y = 0 cleanly
    if y_min < -tol and y_max > tol:
        if abs(y_mid) > 2.0 * tol:
            gap_mid, _ = _mirror_asymmetry_along_axis(verts, 1)
            if gap_mid < 0.04:
                notes.append(f"Centered transverse symmetry plane from y = {y_mid:+.4f} m to y = 0.")
                return "full", y_mid, notes
        return "full", 0.0, notes

    # Case 2: Lies entirely on y >= -tol (or y <= +tol)
    tol_sym = max(1.2e-3 * L, 6.0 * tol)
    near_zero = (abs(y_min) <= tol_sym) or (abs(y_max) <= tol_sym)
    has_cap_0 = near_zero and _has_symmetry_cap_or_open_loop_at(mesh_rot, 1, 0.0, tol_sym)
    if has_cap_0:
        kind = "half_starboard" if y_max > abs(y_min) else "half_port"
        notes.append(f"Detected {kind.replace('_', ' ')} mesh on y = 0 symmetry plane; mirrored to full hull.")
        return kind, 0.0, notes

    # Check if mesh is bilaterally symmetric about its own mid-plane y_mid!
    gap_mid, _ = _mirror_asymmetry_along_axis(verts, 1)
    if gap_mid < 0.045:
        notes.append(
            f"Detected full hull offset off-centerline (y in [{y_min:+.3f}, {y_max:+.3f}] m); "
            f"shifted transverse centerline by dy = {-y_mid:+.4f} m."
        )
        return "full", y_mid, notes

    has_cap_edge = _has_symmetry_cap_or_open_loop_at(
        mesh_rot, 1, y_min if abs(y_min) < abs(y_max) else y_max, 5.0 * tol
    )
    if not has_cap_edge and B_span / L >= 0.08:
        notes.append(
            f"Detected full hull offset off-centerline (y in [{y_min:+.3f}, {y_max:+.3f}] m); "
            f"shifted transverse centerline by dy = {-y_mid:+.4f} m."
        )
        return "full", y_mid, notes

    # Genuine half-hull exported cleanly on one side of y = 0
    kind = "half_starboard" if y_max > abs(y_min) else "half_port"
    notes.append(f"Detected {kind.replace('_', ' ')} mesh; mirroring across y = 0.")
    return kind, 0.0, notes


def _detect_submerged_envelope(mesh_full) -> bool:
    """True when ``mesh_full`` is a closed submerged vehicle (submarine, UUV, AUV, torpedo)
    whose nose and tail both converge vertically toward a central axis rather than maintaining a flat sheer deck."""
    if not bool(getattr(mesh_full, "is_watertight", False)):
        return False
    verts = np.asarray(mesh_full.vertices, dtype=float)
    if len(verts) < 20:
        return False
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    x_lo, x_hi = float(x.min()), float(x.max())
    z_lo, z_hi = float(z.min()), float(z.max())
    L = max(x_hi - x_lo, 1e-6)
    B = max(float(y.max() - y.min()), 1e-6)
    H = max(z_hi - z_lo, 1e-6)
    if L / max(B, H) < 3.2:
        return False

    # Nose (-x) and tail (+x) 6% stations must both drop well below peak mid-body z_max
    m_bow = x <= x_lo + 0.06 * L
    m_aft = x >= x_hi - 0.06 * L
    m_mid = np.abs(x - 0.5 * (x_lo + x_hi)) <= 0.20 * L
    if np.sum(m_bow) < 3 or np.sum(m_aft) < 3 or np.sum(m_mid) < 6:
        return False

    # Exclude dorsal sail spike by checking 85th percentile of mid-body top or main hull cylinder
    z_top_bow = float(z[m_bow].max())
    z_bot_bow = float(z[m_bow].min())
    z_top_aft = float(z[m_aft].max())
    z_bot_aft = float(z[m_aft].min())

    # Estimate main body top (excluding narrow sail at |y| < 0.18 B)
    outboard = np.abs(y) >= 0.22 * B
    z_body_hi = float(z[m_mid & outboard].max()) if np.sum(m_mid & outboard) >= 4 else z_hi
    H_body = max(z_body_hi - z_lo, 1e-6)

    bow_tapers_both = (z_top_bow < z_body_hi - 0.18 * H_body) and (z_bot_bow > z_lo + 0.15 * H_body)
    aft_tapers_both = (z_top_aft < z_body_hi - 0.18 * H_body) and (z_bot_aft > z_lo + 0.15 * H_body)
    if not (bow_tapers_both and aft_tapers_both):
        return False

    # Verify absence of wide flat horizontal weather deck near z_body_hi
    normals = np.asarray(mesh_full.face_normals, dtype=float)
    areas = np.asarray(mesh_full.area_faces, dtype=float)
    fcen = np.asarray(mesh_full.triangles_center, dtype=float)
    deck_mask = (fcen[:, 2] >= z_body_hi - 0.08 * H_body) & (normals[:, 2] > 0.92) & (np.abs(fcen[:, 1]) >= 0.15 * B)
    deck_frac = float(np.sum(areas[deck_mask])) / max(float(np.sum(areas)), 1e-9)
    return deck_frac < 0.045


def _estimate_main_hull_depth(mesh_full) -> Tuple[float, float, float]:
    """Return ``(keel_z, z_deck_main, D_main)`` ignoring narrow or short superstructures,
    deckhouses, wheelhouses, and masts via exact cross-section span profiling."""
    verts = np.asarray(mesh_full.vertices, dtype=float)
    faces = np.asarray(mesh_full.faces, dtype=int)
    normals = np.asarray(mesh_full.face_normals, dtype=float)
    areas = np.asarray(mesh_full.area_faces, dtype=float)
    fcen = np.asarray(mesh_full.triangles_center, dtype=float)
    z_lo, z_hi = float(verts[:, 2].min()), float(verts[:, 2].max())
    H_tot = max(z_hi - z_lo, 1e-6)
    _, z_body_hi = _main_hull_band_along_axis(verts, faces, normals, areas, fcen, 0, 1, 2)
    D_main = max(z_body_hi - z_lo, 0.05 * H_tot)
    return z_lo, z_lo + D_main, D_main


def analyze_waterplane_demihulls(mesh_full, z_wl: float) -> Dict[str, Any]:
    """Extract connected demihull intervals at waterline ``z_wl`` (catamaran, trimaran, SWATH, monohull)."""
    verts = np.asarray(mesh_full.vertices, dtype=float)
    z_lo, z_hi = float(verts[:, 2].min()), float(verts[:, 2].max())
    B_oa = max(float(verts[:, 1].max() - verts[:, 1].min()), 1e-6)

    if z_wl >= z_hi - 1e-6 * max(z_hi - z_lo, 1.0):
        return {
            "n_hulls": 1,
            "demihull_y_offsets_m": [0.0],
            "B_OA_m": B_oa,
            "B_WL_total_m": 0.0,
            "B_WL_demi_m": 0.0,
            "is_swath": False,
        }

    def _y_intervals_at_z(zc: float) -> List[Tuple[float, float]]:
        try:
            sec_z = mesh_full.section(plane_origin=[0.0, 0.0, float(zc)], plane_normal=[0.0, 0.0, 1.0])
            loops_z = [np.asarray(d, dtype=float)[:, :2] for d in (sec_z.discrete if sec_z is not None else []) if len(d) >= 3]
        except Exception:
            loops_z = []
        ivs: List[Tuple[float, float]] = []
        for lp in loops_z:
            y0, y1 = float(lp[:, 1].min()), float(lp[:, 1].max())
            if y1 - y0 > 0.015 * B_oa:
                ivs.append((y0, y1))
        if not ivs:
            return []
        ivs.sort(key=lambda t: t[0])
        merged: List[Tuple[float, float]] = [ivs[0]]
        for a, b in ivs[1:]:
            if a <= merged[-1][1] + 0.03 * B_oa:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    wl_ivs = _y_intervals_at_z(z_wl)
    if not wl_ivs:
        return {
            "n_hulls": 1,
            "demihull_y_offsets_m": [0.0],
            "B_OA_m": B_oa,
            "B_WL_total_m": B_oa,
            "B_WL_demi_m": B_oa,
            "is_swath": False,
        }

    n_hulls = min(max(len(wl_ivs), 1), 3)
    centers = [round(0.5 * (a + b), 5) for a, b in wl_ivs[:n_hulls]]
    widths = [max(b - a, 1e-6) for a, b in wl_ivs[:n_hulls]]
    b_wl_tot = float(sum(widths))
    b_wl_demi = float(np.mean(widths))
    b_oa_wl = float(wl_ivs[-1][1] - wl_ivs[0][0])

    is_swath = False
    if n_hulls == 2:
        T_cur = max(z_wl - z_lo, 1e-6)
        low_ivs = _y_intervals_at_z(z_lo + 0.35 * T_cur)
        if len(low_ivs) == 2:
            mean_sub_w = float(np.mean([b - a for a, b in low_ivs]))
            if b_wl_demi < 0.58 * mean_sub_w:
                is_swath = True

    return {
        "n_hulls": n_hulls,
        "demihull_y_offsets_m": centers if n_hulls > 1 else [0.0],
        "B_OA_m": max(b_oa_wl, b_wl_tot),
        "B_WL_total_m": b_wl_tot,
        "B_WL_demi_m": b_wl_demi,
        "is_swath": is_swath,
    }


def _estimate_midship_deadrise_deg(mesh_full, z_lo: float, T_est: float) -> float:
    """Estimate midship deadrise angle beta [deg] from keel to chine/turn-of-bilge via exact cross-section slice."""
    verts = np.asarray(mesh_full.vertices, dtype=float)
    L = max(float(verts[:, 0].max() - verts[:, 0].min()), 1e-6)
    H = max(float(verts[:, 2].max() - verts[:, 2].min()), 1e-6)
    x_mid = 0.5 * (float(verts[:, 0].min()) + float(verts[:, 0].max())) + 1.3e-3 * L
    try:
        sec = mesh_full.section(plane_origin=[x_mid, 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
        loops = [np.asarray(d, dtype=float)[:, 1:3] for d in (sec.discrete if sec is not None else []) if len(d) >= 3]
        if loops:
            lp = max(loops, key=lambda p: float(np.ptp(p[:, 0])))
            stbd = lp[(lp[:, 0] >= -1e-5) & (lp[:, 1] <= z_lo + 0.70 * H)]
            if len(stbd) >= 2:
                y_max = float(stbd[:, 0].max())
                if y_max > 1e-5:
                    i_keel = int(np.argmin(stbd[:, 0] + 0.1 * (stbd[:, 1] - z_lo)))
                    y0, z0 = float(stbd[i_keel, 0]), float(stbd[i_keel, 1])
                    outb = stbd[stbd[:, 0] >= 0.55 * y_max]
                    if len(outb) >= 1:
                        i_ch = int(np.argmin(outb[:, 1]))
                        y1, z1 = float(outb[i_ch, 0]), float(outb[i_ch, 1])
                        if y1 > y0 + 1e-5:
                            return float(np.clip(math.degrees(math.atan2(max(z1 - z0, 0.0), y1 - y0)), 0.0, 45.0))
    except Exception:
        pass
    return 0.0


def infer_hull_cad_and_envelope(
    mesh_or_path: Any,
    *,
    units_hint: Optional[str | float] = None,
    length_axis_hint: Optional[str] = None,
    up_axis_hint: Optional[str] = None,
    symmetry_hint: Optional[str] = None,
    topology_hint: Optional[str] = None,
    draft_hint_m: Optional[float] = None,
    displacement_hint_t: Optional[float] = None,
    speed_hint_ms: Optional[float] = None,
    froude_hint: Optional[float] = None,
    submerged_depth_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Deterministically normalize any hull CAD/mesh and infer its operating envelope."""
    import trimesh

    raw_mesh, src_fmt, file_path, pre_scaled_cad = _load_mesh_for_inference(mesh_or_path)
    notes: List[str] = []

    raw_bounds = np.asarray(raw_mesh.bounds, dtype=float)
    raw_spans = raw_bounds[1] - raw_bounds[0]
    L_raw = float(np.max(raw_spans)) if len(raw_spans) else 1.0

    # 1. Units inference
    units_detected, units_scale, units_conf = _infer_units(
        L_raw,
        units_hint=units_hint,
        file_path=file_path,
        pre_scaled_cad=pre_scaled_cad,
    )
    mesh_scaled = raw_mesh.copy()
    if abs(units_scale - 1.0) > 1e-12:
        mesh_scaled.apply_scale(units_scale)
        notes.append(f"Auto-scaled CAD from {units_detected} to metres (factor {units_scale:g}).")

    # 2. Axes inference (bow -> -x, up -> +z)
    length_axis, up_axis, ax_notes = _infer_axes(
        mesh_scaled,
        length_axis_hint=length_axis_hint,
        up_axis_hint=up_axis_hint,
    )
    notes.extend(ax_notes)
    axes_changed = (length_axis, up_axis) != ("+x", "+z")

    R = _frame_rot(length_axis, up_axis)
    T4 = np.eye(4)
    T4[:3, :3] = R
    mesh_rot = mesh_scaled.copy()
    mesh_rot.apply_transform(T4)

    # 3. Transverse symmetry & off-centerline monohull protection
    sym_kind, y_sym_m, sym_notes = classify_symmetry_and_centerline(mesh_rot, symmetry_hint=symmetry_hint)
    notes.extend(sym_notes)
    dy = -float(y_sym_m)
    if abs(dy) > 1e-12:
        mesh_rot.apply_translation([0.0, dy, 0.0])

    if sym_kind.startswith("half"):
        mir = mesh_rot.copy()
        mir.vertices = mir.vertices * np.array([1.0, -1.0, 1.0])
        mir.faces = mir.faces[:, ::-1]
        mesh_full = trimesh.util.concatenate([mesh_rot, mir])
        mesh_full.merge_vertices()
    else:
        mesh_full = mesh_rot.copy()

    b_full = np.asarray(mesh_full.bounds, dtype=float)
    x_lo, y_lo, z_lo = float(b_full[0, 0]), float(b_full[0, 1]), float(b_full[0, 2])
    x_hi, y_hi, z_hi = float(b_full[1, 0]), float(b_full[1, 1]), float(b_full[1, 2])
    L_hull = max(x_hi - x_lo, 1e-6)
    B_oa_hull = max(y_hi - y_lo, 1e-6)
    H_hull = max(z_hi - z_lo, 1e-6)

    # 4. Submerged vs surface hull & design draft inference
    top_hint = (topology_hint or "").strip().lower()
    is_submerged = (
        top_hint in ("submerged", "submarine", "uuv", "auv")
        or (submerged_depth_m is not None and float(submerged_depth_m) > 0.0)
        or (not top_hint and draft_hint_m is None and _detect_submerged_envelope(mesh_full))
    )

    _, z_deck_main, D_main = _estimate_main_hull_depth(mesh_full)

    # Scale ambiguity check: hulls in [0.5 m, 10.0 m] could be 1:1 small craft/UUV or 1:lambda tow-tank model
    scale_ambiguous = bool(0.5 <= L_hull <= 10.0 and units_conf != "explicit")
    if L_hull > 10.0:
        sim_scale_mode = "full_scale"
        lam_suggest = 1.0
        water_type = "seawater"
        rho_ref = 1025.9
    else:
        lam_suggest = round(min(max(110.0 / max(L_hull, 0.8), 10.0), 50.0), 1)
        sim_scale_mode = "full_scale" if is_submerged else "model"
        water_type = "seawater" if sim_scale_mode == "full_scale" else "fresh"
        rho_ref = 1025.9 if water_type == "seawater" else 998.2
        if scale_ambiguous:
            notes.append(
                f"Hull length L = {L_hull:.3f} m lies in [0.5, 10.0] m: confirm 1:1 small craft/UUV vs 1:{lam_suggest:g} tow-tank model."
            )

    if is_submerged:
        sub_clear = float(submerged_depth_m) if (submerged_depth_m is not None and float(submerged_depth_m) >= 0.0) else 3.0 * H_hull
        z_wl_cad = z_hi + sub_clear
        T_design = H_hull
        freeboard_est = -sub_clear
        single_phase_rec = bool((z_wl_cad - z_hi) > 2.0 * H_hull)
        topology = "submerged"
        n_hulls = 1
        demi_offsets = [0.0]
        B_wl_tot = B_oa_hull
        B_wl_demi = B_oa_hull
        LWL_est = L_hull
        vol_est = abs(float(mesh_full.volume)) if getattr(mesh_full, "is_watertight", False) else (0.52 * L_hull * B_oa_hull * H_hull)
        cb_est = float(np.clip(vol_est / max(L_hull * B_oa_hull * H_hull, 1e-9), 0.35, 0.85))
        cb_demi = cb_est
        beta_deg = 0.0
        notes.append(
            f"Classified as submerged vehicle (L={L_hull:.2f} m, D_eq={0.5*(B_oa_hull+H_hull):.2f} m); "
            f"{'single-phase RANS' if single_phase_rec else 'near-surface VOF'} recommended."
        )
    else:
        # Initial probe waterline at 44% of main hull depth to inspect multihull / SWATH / deadrise
        T_probe = float(draft_hint_m) if (draft_hint_m is not None and float(draft_hint_m) > 0.0) else 0.44 * D_main
        T_probe = float(np.clip(T_probe, 0.08 * H_hull, 0.92 * H_hull))
        wp_probe = analyze_waterplane_demihulls(mesh_full, z_lo + T_probe)
        n_hulls = int(wp_probe["n_hulls"])
        beta_deg = _estimate_midship_deadrise_deg(mesh_full, z_lo, T_probe)

        if draft_hint_m is not None and float(draft_hint_m) > 0.0:
            T_design = float(np.clip(float(draft_hint_m), 0.02 * H_hull, 0.96 * H_hull))
        elif displacement_hint_t is not None and float(displacement_hint_t) > 0.0:
            # Estimate draft from displacement target using probe waterplane
            vol_target = float(displacement_hint_t) * 1000.0 / rho_ref
            awp_est = max(0.72 * L_hull * wp_probe["B_WL_total_m"], 1e-6)
            T_design = float(np.clip(vol_target / (0.78 * awp_est), 0.08 * D_main, 0.90 * D_main))
        else:
            if wp_probe["is_swath"]:
                T_design = 0.58 * D_main
            elif n_hulls >= 2:
                T_design = float(np.clip(0.42 * D_main, 0.25 * wp_probe["B_WL_demi_m"], 0.68 * D_main))
            elif beta_deg >= 12.0 and L_hull / B_oa_hull <= 6.2:
                z_ch_rise = 0.5 * B_oa_hull * math.tan(math.radians(beta_deg))
                T_design = float(np.clip(max(z_ch_rise + 0.06 * D_main, 0.38 * D_main), 0.25 * D_main, 0.65 * D_main))
            else:
                T_design = float(np.clip(0.45 * D_main, 0.18 * B_oa_hull, 0.65 * D_main))

        z_wl_cad = z_lo + T_design
        freeboard_est = max(z_deck_main - z_wl_cad, 0.0)
        single_phase_rec = False

        wp = analyze_waterplane_demihulls(mesh_full, z_wl_cad)
        n_hulls = int(wp["n_hulls"])
        demi_offsets = list(wp["demihull_y_offsets_m"])
        B_oa_hull = float(max(B_oa_hull, wp["B_OA_m"]))
        B_wl_tot = float(max(wp["B_WL_total_m"], 0.05 * B_oa_hull))
        B_wl_demi = float(max(wp["B_WL_demi_m"], 0.05 * B_oa_hull))

        # Estimate submerged volume & LWL at z_wl_cad via exact waterplane slice (immune to coarse faceting)
        try:
            sec_wl = mesh_full.section(plane_origin=[0.0, 0.0, float(z_wl_cad)], plane_normal=[0.0, 0.0, 1.0])
            wl_v = np.asarray(sec_wl.vertices, dtype=float) if (sec_wl is not None and len(sec_wl.vertices) >= 3) else None
        except Exception:
            wl_v = None
        if wl_v is not None:
            LWL_est = max(float(np.ptp(wl_v[:, 0])), 0.50 * L_hull)
            aft_wl = wl_v[wl_v[:, 0] >= float(wl_v[:, 0].max()) - 0.08 * LWL_est]
            b_transom = float(np.ptp(aft_wl[:, 1])) if len(aft_wl) >= 2 else 0.0
        else:
            verts_f = np.asarray(mesh_full.vertices, dtype=float)
            sub_v = verts_f[verts_f[:, 2] <= z_wl_cad + 0.02 * T_design]
            LWL_est = max(float(np.ptp(sub_v[:, 0])) if len(sub_v) >= 4 else 0.96 * L_hull, 0.50 * L_hull)
            aft_sub = sub_v[sub_v[:, 0] >= float(sub_v[:, 0].max()) - 0.06 * LWL_est] if len(sub_v) >= 6 else sub_v
            b_transom = float(np.ptp(aft_sub[:, 1])) if len(aft_sub) >= 3 else 0.0
        try:
            from .stability import _fast_inclined_buoyancy

            vol_est, _ = _fast_inclined_buoyancy(mesh_full, np.array([0.0, 0.0, 1.0]), z_wl_cad)
            if vol_est <= 1e-12:
                vol_est = 0.62 * LWL_est * B_wl_tot * T_design
        except Exception:
            vol_est = 0.62 * LWL_est * B_wl_tot * T_design

        cb_oa = float(np.clip(vol_est / max(LWL_est * B_oa_hull * T_design, 1e-9), 0.08, 0.96))
        cb_demi = float(np.clip(vol_est / max(LWL_est * B_wl_tot * T_design, 1e-9), 0.25, 0.96))
        cb_est = cb_oa if n_hulls == 1 else cb_demi

        if top_hint in ("monohull", "catamaran", "trimaran", "swath", "barge", "planing"):
            topology = top_hint
        elif wp["is_swath"]:
            topology = "swath"
        elif n_hulls == 3:
            topology = "trimaran"
        elif n_hulls == 2:
            topology = "catamaran"
        elif cb_demi >= 0.84 and (LWL_est / B_wl_tot <= 4.6 or beta_deg < 4.0):
            topology = "barge"
        elif beta_deg >= 11.5 and b_transom >= 0.62 * B_wl_tot and LWL_est / B_wl_tot <= 6.2 and cb_demi <= 0.58:
            topology = "planing"
        else:
            topology = "monohull"

    x_mid_wl = 0.5 * (x_lo + x_hi)
    dx = -x_mid_wl
    dz = -z_wl_cad

    # 5. Archetype & Service Speed / Froude inference
    L_ship_equiv = LWL_est * (lam_suggest if sim_scale_mode == "model" else 1.0)
    lb_ratio = LWL_est / max(B_wl_tot if n_hulls == 1 else B_oa_hull, 1e-6)

    if topology == "submerged":
        archetype = "submarine_uuv"
        fn_default = (2.0 if L_hull < 10.0 else 8.0) / math.sqrt(G_STD * max(LWL_est, 0.5))
    elif topology in ("catamaran", "trimaran", "swath"):
        archetype = "catamaran_ferry"
        fn_default = 0.34 if topology == "swath" else 0.42
    elif topology == "planing":
        archetype = "patrol_planing"
        fn_default = 0.85
    elif topology == "barge":
        archetype = "barge_pontoon"
        fn_default = 0.14
    else:
        if L_ship_equiv < 48.0 and lb_ratio < 4.3 and 0.50 <= cb_demi <= 0.78:
            archetype = "tug_workboat"
            fn_default = 0.27
        elif cb_demi >= 0.78:
            archetype = "tanker_bulker"
            fn_default = 0.165
        elif cb_demi < 0.56 and lb_ratio >= 6.0:
            archetype = "naval_combatant"
            fn_default = 0.30
        elif cb_demi < 0.68 and lb_ratio >= 5.8:
            archetype = "container_ship"
            fn_default = 0.255
        else:
            archetype = "general_cargo"
            fn_default = 0.21

    bollard_mode = False
    if (speed_hint_ms is not None and abs(float(speed_hint_ms)) <= 1e-9) or (
        froude_hint is not None and abs(float(froude_hint)) <= 1e-9
    ):
        bollard_mode = True
        V_service_ms = 0.0
        Fn_target = 0.0
        notes.append("Static bollard condition (V = 0 kn) active; slipstream velocity scaling enabled.")
    elif speed_hint_ms is not None and float(speed_hint_ms) > 0.0:
        V_service_ms = float(speed_hint_ms)
        Fn_target = V_service_ms / math.sqrt(G_STD * max(LWL_est, 1e-6))
    elif froude_hint is not None and float(froude_hint) > 0.0:
        Fn_target = float(froude_hint)
        V_service_ms = Fn_target * math.sqrt(G_STD * max(LWL_est, 1e-6))
    else:
        Fn_target = float(fn_default)
        V_service_ms = Fn_target * math.sqrt(G_STD * max(LWL_est, 1e-6))
        notes.append(
            f"Inferred {topology} envelope: T = {T_design:.3f} m, service Fn = {Fn_target:.3f} "
            f"({V_service_ms / KNOT_TO_MS:.2f} kn)."
        )

    # Re-upgrade monohull -> planing if explicit high-speed hint drives Fn > 0.60
    if topology == "monohull" and Fn_target > 0.60 and top_hint == "":
        topology = "planing"
        archetype = "patrol_planing"

    # 6. Propulsor, Motion Mode & Appendage Recommendations
    if topology in ("catamaran", "swath"):
        rec_n_prop = 2
    elif topology == "trimaran":
        rec_n_prop = 3 if L_ship_equiv > 60.0 else 2
    elif archetype in ("naval_combatant", "patrol_planing", "tug_workboat", "barge_pontoon"):
        rec_n_prop = 2
    else:
        rec_n_prop = 1

    arr_map = {1: "single", 2: "twin", 3: "triple", 4: "quad"}
    rec_arr = arr_map.get(rec_n_prop, "twin")

    if bollard_mode or archetype in ("tug_workboat", "barge_pontoon"):
        rec_prop_fam = "ducted_kort_19a"
    elif topology == "submerged":
        rec_prop_fam = "pumpjet"
    elif topology == "planing" and (Fn_target > 0.75 or (V_service_ms / KNOT_TO_MS) > 36.0):
        rec_prop_fam = "waterjet"
    else:
        rec_prop_fam = "open_screw"

    if topology == "submerged" and single_phase_rec:
        rec_motion = "single_phase_captive"
    elif Fn_target >= 0.45:
        rec_motion = "dfbi_2dof"
    elif Fn_target >= 0.25 and not bollard_mode:
        rec_motion = "quasi_static_fs"
    else:
        rec_motion = "captive"

    app_rec = {
        "enabled": topology not in ("barge",),
        "rudder": rec_prop_fam not in ("waterjet",),
        "twin_rudders": rec_n_prop >= 2 and rec_prop_fam not in ("waterjet",),
        "shaft_brackets": rec_n_prop >= 2 and topology not in ("submerged", "barge") and rec_prop_fam != "waterjet",
        "skeg": rec_n_prop == 1 and topology == "monohull",
        "bilge_keels": topology == "monohull" and archetype in ("naval_combatant", "container_ship", "general_cargo", "tanker_bulker"),
    }

    config_patch: Dict[str, Any] = {
        "hull": {
            "units_scale": units_scale,
            "length_axis": length_axis,
            "up_axis": up_axis,
            "symmetry": "port" if sym_kind == "half_port" else ("starboard" if sym_kind == "half_starboard" else "full"),
            "topology": topology,
        },
        "waterline": {
            "draft": None if is_submerged else round(T_design, 5),
            "waterline_z": round(z_wl_cad, 5) if is_submerged else None,
            "submerged": bool(is_submerged),
        },
        "speed": {
            "speed_ms": round(V_service_ms, 5),
            "speed_knots": None,
            "froude": None,
            "at_scale": "ship" if sim_scale_mode == "full_scale" else "model",
        },
        "fluids": {
            "water": {
                "type": water_type,
                "rho": rho_ref,
                "mu": 1.188e-3 if water_type == "seawater" else 1.0016e-3,
            }
        },
        "propeller": {
            "arrangement": rec_arr,
            "n_propellers": rec_n_prop,
            "family": rec_prop_fam,
        },
        "solver": {
            "motion": "captive" if rec_motion == "single_phase_captive" else rec_motion,
            "single_phase_submerged": bool(single_phase_rec),
        },
        "commercial": {
            "simulation_scale_mode": sim_scale_mode,
            "design_scale_ratio": lam_suggest if sim_scale_mode == "model" else 1.0,
            "vessel_archetype": archetype,
        },
    }

    return {
        "ok": True,
        "source_format": src_fmt,
        "units_detected": units_detected,
        "units_scale": float(units_scale),
        "units_confidence": units_conf,
        "scale_ambiguous_model_vs_ship": scale_ambiguous,
        "suggested_simulation_scale_mode": sim_scale_mode,
        "model_scale_lambda": float(lam_suggest),
        "water_type": water_type,
        "up_axis": up_axis,
        "length_axis": length_axis,
        "axes_changed_from_default": axes_changed,
        "symmetry": sym_kind,
        "y_symmetry_plane_m": round(float(y_sym_m), 6),
        "center_translation_m": [round(dx, 6), round(dy, 6), round(dz, 6)],
        "topology": topology,
        "archetype": archetype,
        "n_hulls": int(n_hulls),
        "demihull_y_offsets_m": [round(float(v), 5) for v in demi_offsets],
        "B_OA_m": round(float(B_oa_hull), 5),
        "B_WL_total_m": round(float(B_wl_tot), 5),
        "B_WL_demi_m": round(float(B_wl_demi), 5),
        "L_hull_m": round(float(L_hull), 5),
        "H_hull_m": round(float(H_hull), 5),
        "LWL_est_m": round(float(LWL_est), 5),
        "T_design_m": round(float(T_design), 5),
        "z_wl_cad_m": round(float(z_wl_cad), 5),
        "freeboard_est_m": round(float(freeboard_est), 5),
        "submerged_mode": bool(is_submerged),
        "single_phase_cfd_recommended": bool(single_phase_rec),
        "CB_est": round(float(cb_est), 4),
        "CB_demi_est": round(float(cb_demi), 4),
        "deadrise_mid_deg": round(float(beta_deg), 2),
        "Fn_target": round(float(Fn_target), 4),
        "V_service_ms": round(float(V_service_ms), 5),
        "V_service_knots": round(float(V_service_ms / KNOT_TO_MS), 4),
        "bollard_mode": bool(bollard_mode),
        "recommended_n_propellers": int(rec_n_prop),
        "recommended_arrangement": rec_arr,
        "recommended_propulsor_family": rec_prop_fam,
        "recommended_motion_mode": rec_motion,
        "appendages_recommended": app_rec,
        "notes": notes,
        "config_patch": config_patch,
    }
