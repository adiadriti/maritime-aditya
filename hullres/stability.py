"""
stability.py — centre of gravity, static stability, and the moments about the CG.

The hull's hydrostatics (hydrostatics.py) give the centre of buoyancy and the metacentric radii.
With the centre of gravity this module adds:

    GM_T, GM_L          metacentric heights KM - KG; MCT 1 cm with GM_L
    static trim, heel   the attitude the given CG takes at rest: a check that the CFD models the hull
                        where it floats
    GZ(phi)             the righting-arm curve at fixed trim, from the closed hull (the cross curve
                        KN(phi) when KG is not given): maximum, angle of vanishing stability, area
                        under the curve to 30 and 40 deg, deck-edge immersion angle
    hydrostatic curves  displacement, KB, KM_T, BM_L, A_WP, LCB, LCF, TPC, MCT over a range of draughts

and, in the post stage, from the forces on the captive hull:

    the forces and moments about the CG with the hydrostatic part at rest removed, and the sinkage
    and trim the hull would take if free to heave and pitch (linear hydrostatic response, heave and
    pitch coupled, the tow or thrust force horizontal at a given height); in a full domain also the
    heel from the roll moment

Conventions (the hydrostatics report and the config use the same):
    LCG, LCB, LCF   m from midship (the middle of the waterline length), positive forward
    KG, KB          m above the keel (the lowest point of the hull as it floats)
    TCG             m from the centre plane, positive to starboard (+y)
    trim bow down positive, heel starboard down positive, sinkage down positive
CFD frame: bow at -x, flow towards +x, still water at z = 0, midship at x = 0, starboard +y.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

NAVY, AMBER, RED, INK, GREY, LIGHT, WATER = "#1B365D", "#B45309", "#B91C1C", "#1F2937", "#6B7280", "#D1D5DB", "#BFD7EA"


# --------------------------------------------------------------------------------------
# inputs and the centre of gravity
# --------------------------------------------------------------------------------------
def _finite(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def loading_condition(st: dict) -> dict:
    """Resolve one complete loading condition at model scale (m, t, t·m).

    A weight schedule includes lightship. Each centre uses the hull frame, with
    LCG forward from midships, TCG to starboard and KG above keel. A transverse
    free-surface moment can be given for each weight OR for the entire vessel.
    """
    rows = st.get("loading_items")
    total_fsm = _finite(st.get("free_surface_moment_tm") or 0, "free_surface_moment_tm")
    if total_fsm < 0:
        raise ValueError("free_surface_moment_tm cannot be negative")
    if rows is None or rows == []:
        return {"free_surface_moment_tm": total_fsm}
    if not isinstance(rows, list):
        raise ValueError("stability.loading_items must be a list of weights")
    weights = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Loading item {i} must be an object")
        weight = {k: _finite(row.get(k), f"Loading item {i} {k}") for k in ("mass_t", "kg_m", "lcg_m")}
        for k in ("tcg_m", "free_surface_moment_tm"):
            weight[k] = _finite(row.get(k, 0), f"Loading item {i} {k}")
        if weight["mass_t"] <= 0 or weight["free_surface_moment_tm"] < 0:
            raise ValueError(f"Loading item {i} requires positive mass and a nonnegative free-surface moment")
        weights.append(weight)
    mass = math.fsum(w["mass_t"] for w in weights)
    fsm = math.fsum(w["free_surface_moment_tm"] for w in weights)
    if fsm and total_fsm:
        raise ValueError("Supply either individual or total free-surface moments to avoid double counting")
    centres = {axis: math.fsum(w["mass_t"] * w[axis + "_m"] for w in weights) / mass
               for axis in ("kg", "lcg", "tcg")}
    return dict(centres, loading_mass_t=mass, loading_count=len(weights), free_surface_moment_tm=fsm or total_fsm)


def free_surface_correction(inp: dict, displacement_t: float) -> float:
    """Initial transverse GM correction, in metres (MCA MSIS 43, free surface effects)."""
    fsm = inp.get("free_surface_moment_tm") or 0
    if not fsm:
        return 0.0
    if not math.isfinite(displacement_t) or displacement_t <= 0:
        raise ValueError("A positive displacement is required for a free-surface correction")
    return fsm / displacement_t


def inputs(cfg: Optional[dict]) -> Dict[str, Any]:
    """The stability section of a config, with defaults."""
    st = (cfg or {}).get("stability") or {}

    def num(key: str) -> Optional[float]:
        v = st.get(key)
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "auto")):
            return None
        return _finite(v, "stability." + key)

    # x_body: the ship-fixed x of G in the upright hull's own frame (the frame of level_mid_x); set by the mesh
    # sequence so that G stays on the ship while its waterline, and so its midship, moves with the free hull
    out = {"lcg": num("lcg"), "kg": num("kg"), "tcg": num("tcg") or 0.0, "tow_height": num("tow_height"), "x_body": num("x_body"),
           "gz_max_deg": float(st.get("gz_max_deg", 90.0) or 90.0), "gz_step_deg": float(st.get("gz_step_deg", 5.0) or 5.0),
           "hydrostatic_curves": bool(st.get("hydrostatic_curves", True)), "free_trim": bool(st.get("free_trim", False))}
    out.update(loading_condition(st))
    if not out.get("loading_count") and (st.get("kg_unknown") or st.get("kg_estimated")):
        out["kg"] = None
    df = num("downflooding_deg")
    if df is not None:
        out["downflooding_deg"] = df
    return out


def centre_of_gravity(inp: Dict[str, Any], hyd: dict, adj: Optional[dict] = None, lcb: Optional[float] = None) -> Dict[str, Any]:
    """The CG in the report convention and in the CFD frame.

    LCG, KG, TCG and the tow height are fixed to the ship: LCG from the midship of the level hull,
    KG above its keel.  With the hydro stage's attitude (``adj`` = params["baseline_adjustment"]
    holding ``level_keel_z`` and ``level_mid_x``) the point moves with the hull:
    G_cfd = R (G_level - pivot) + pivot + translate.  Without an attitude, or for an older run
    folder, the hull is level: x = -LCG, z = KG - T.  ``lcb`` (+ forward, e.g. the LCB of the CFD
    hull) replaces the hydrostatics' LCB for the default LCG.  Without a KG the moment reference
    sits on the still waterline (z = 0), as the solver's monitor does."""
    T = float(hyd["T"])
    lcb_f = float(lcb) if lcb is not None else float(hyd["LCB"])
    kg, tcg = inp.get("kg"), float(inp.get("tcg") or 0.0)
    tow = inp["tow_height"] if inp.get("tow_height") is not None else kg
    R = None
    if adj and adj.get("level_keel_z") is not None and adj.get("attitude_matrix_3x3") is not None:
        R = np.asarray(adj["attitude_matrix_3x3"], dtype=float)
        if np.allclose(R, np.eye(3)):
            R = None
    if R is None:
        lcg = inp["lcg"] if inp.get("lcg") is not None else lcb_f
        if inp.get("x_body") is not None:           # ship-fixed G: from the waterline's middle as the hull floats now
            lcg = float(hyd.get("x_mid", 0.0) or 0.0) - float(inp["x_body"])
        lcg_b = lcb_f                               # the LCG that puts G above B
        x_cfd, y_cfd = -lcg, tcg
        z_cfd = (kg - T) if kg is not None else None
        z_tow = (tow - T) if tow is not None else 0.0
    else:
        piv = np.asarray(adj.get("pivot_rotated_model_frame") or [0.0, 0.0, 0.0], dtype=float)
        tr = np.asarray(adj.get("translate") or [0.0, 0.0, 0.0], dtype=float)
        keel0, mid0 = float(adj["level_keel_z"]), float(adj["level_mid_x"])

        def to_cfd(q):
            return R @ (np.asarray(q, dtype=float) - piv) + piv + tr

        zl = keel0 + (kg if kg is not None else T)
        # the ship-fixed position on the vertical through B as the hull floats (without a KG: G on the waterline)
        xl_b = (-lcb_f - tr[0] - piv[0] - R[0, 1] * (tcg - piv[1]) - R[0, 2] * (zl - piv[2])) / R[0, 0] + piv[0]
        xl = (float(inp["x_body"]) if inp.get("x_body") is not None
              else (mid0 - float(inp["lcg"]) if inp.get("lcg") is not None else xl_b))
        lcg = mid0 - xl
        lcg_b = mid0 - xl_b
        gq = to_cfd([xl, tcg, zl])
        x_cfd, y_cfd = float(gq[0]), float(gq[1])
        z_cfd = float(gq[2]) if kg is not None else None
        z_tow = float(to_cfd([xl, tcg, keel0 + tow])[2]) if tow is not None else 0.0
    src = ("ship-fixed, from the hull at rest (mesh sequence)" if inp.get("x_body") is not None else
           "input" if inp.get("lcg") is not None else ("at the LCB of the CFD hull (floats level)" if lcb is not None else "at the LCB (floats level)"))
    t_keel_ref = T if bool(hyd.get("submerged")) else float(hyd.get("T_extreme") if hyd.get("T_extreme") is not None else T)
    displacement_t = float(hyd.get("DISP") or 0.0) / 1000
    loading_mass = inp.get("loading_mass_t")
    loading_matches = loading_mass is None or math.isclose(loading_mass, displacement_t, rel_tol=0.005)
    return {
        "loading_mass_t": loading_mass,
        "loading_matches_displacement": loading_matches,
        "free_surface_moment_tm": inp.get("free_surface_moment_tm", 0.0),
        "free_surface_correction_m": free_surface_correction(inp, displacement_t),
        "lcg": float(lcg), "lcg_source": src, "lcg_on_lcb": float(lcg_b),
        "kg": kg, "kg_source": "weight schedule" if loading_mass else ("input" if kg is not None else "not given"),
        "tcg": tcg,
        "x_cfd": float(x_cfd), "y_cfd": float(y_cfd), "z_cfd": z_cfd,
        "kg_eff": (z_cfd + t_keel_ref) if z_cfd is not None else None,       # above the lowest point of the hull as modelled
        "lcg_eff": -float(x_cfd), "tcg_eff": float(y_cfd),           # from the modelled waterline's midship, + forward
        "tow_height": tow, "z_tow_cfd": float(z_tow),
        "tow_source": "input" if inp.get("tow_height") is not None else ("at the height of the CG" if kg is not None else "on the still waterline"),
        "frame": "ship frame moved with the modelled attitude" if R is not None else "level hull",
    }


def moment_centre(cg: Dict[str, Any]) -> List[float]:
    """The point the solver's pitch-moment monitor uses: the CG, or (LCG, TCG, waterline) without KG."""
    return [float(cg["x_cfd"]), float(cg["y_cfd"]), float(cg["z_cfd"]) if cg.get("z_cfd") is not None else 0.0]


def static_stability(hyd: dict, cg: Dict[str, Any], trim_deg_modelled: float = 0.0, heel_deg_modelled: float = 0.0) -> Dict[str, Any]:
    """GM, MCT and the attitude the CG takes at rest, with warnings for an attitude the CFD does not
    model.  Heights are taken in the frame of the hull as modelled (KG_eff above its lowest point).
    For submerged vehicles (AWP == 0), BM_T = BM_L = 0 and pendulum stability requires BG = KB - KG > 0."""
    kg = cg.get("kg")
    kg_eff = cg.get("kg_eff", kg)
    is_sub = bool(hyd.get("submerged")) or float(hyd.get("AWP") or 0.0) <= 1e-9
    kb = float(hyd["VCB"])
    bmt = 0.0 if is_sub else float(hyd["BMT"])
    bml = 0.0 if is_sub else float(hyd["BML"])
    kmt = kb + bmt
    kml = kb + bml
    out: Dict[str, Any] = {"KB": kb, "BM_T": bmt, "BM_L": bml,
                           "KM_T": kmt, "KM_L": kml, "KG": kg, "submerged_pendulum": is_sub}
    correction = cg.get("free_surface_correction_m") or 0.0
    out["free_surface_correction_m"] = correction
    out["GM_T_uncorrected"] = kmt - kg_eff if kg_eff is not None else None
    gmt = kmt - kg_eff - correction if kg_eff is not None else None
    gml = kml - kg_eff if kg_eff is not None else None
    if is_sub:
        out["BG"] = out["GM_T_uncorrected"]
    out["GM_T"], out["GM_L"] = gmt, gml
    gml_eff = gml if gml is not None else bml
    out["MCT1cm"] = (float(hyd["DISP"]) / 1000.0) * max(gml_eff, 0.0) / (100.0 * max(float(hyd["LWL"]), 1e-9))     # t·m/cm
    out["MCT1cm_note"] = "submerged pendulum BG" if is_sub else ("with GM_L" if gml is not None else "with BM_L (KG not given)")
    lever = float(cg.get("lcg_eff", cg["lcg"])) - float(hyd["LCB"])                     # + forward: G ahead of B -> bow down
    trim = math.degrees(math.atan2(lever, gml_eff)) if gml_eff > 0 else (0.0 if is_sub and abs(lever) < 1e-9 else float("nan"))
    out["lcg_minus_lcb"] = lever
    out["static_trim_deg"] = trim
    out["static_trim_m"] = float(hyd["LWL"]) * math.tan(math.radians(trim)) if math.isfinite(trim) else float("nan")
    tlever = float(cg.get("tcg_eff", cg.get("tcg") or 0.0)) - float(hyd.get("TCB", 0.0) or 0.0)
    heel = math.degrees(math.atan2(tlever, gmt)) if gmt is not None and gmt > 0 else None
    out["static_heel_deg"] = heel
    warn: List[str] = []
    if kg_eff is None:
        warn.append("KG is unknown. Enter KG or a complete loading schedule to assess stability.")
    if not cg.get("loading_matches_displacement", True):
        warn.append(f"Weight schedule ({cg['loading_mass_t']:.5g} t) differs from displaced mass "
                    f"({hyd['DISP']/1000:.5g} t) by more than 0.5%. Resolve the waterline before assessment.")
    if correction:
        warn.append(f"Transverse free-surface correction of {correction:.5g} m applied. "
                    "The GZ estimate assumes a constant virtual rise of G at all heel angles.")
    if gmt is not None and gmt <= 0:
        if is_sub:
            warn.append(f"Corrected submerged transverse margin is {gmt:.4g} m. Positive margin is required.")
        else:
            warn.append(f"GM_T = {gmt:.4g} m: with KG = {kg:.4g} m the hull is not stable upright")
    posed = str(cg.get("lcg_source", "")).startswith("ship-fixed")      # a level of a mesh sequence: the hull is posed on purpose
    if math.isfinite(trim) and abs(trim) > 0.05 and not posed:
        warn.append(f"the CG lies {abs(lever):.4g} m {'forward' if lever > 0 else 'aft'} of the LCB, so at rest the hull trims a further "
                    f"{trim:+.3g} deg (bow down +) from the attitude the CFD models (trim {trim_deg_modelled:+.3g} deg): set waterline.trim_deg to "
                    f"{trim_deg_modelled + trim:.3g} with the loading condition as waterline.displacement_t = {float(hyd['DISP']) / 1000.0:.5g} t "
                    "as the only waterline condition (draft, volume_m3 and waterline_z: null; a draft is measured from the lowest point of the "
                    "trimmed hull, so a fixed draft changes the displacement), " + _lcg_advice(cg, hyd))
    if heel is not None and abs(heel) > 0.05:
        warn.append(f"the CG lies {abs(tlever):.4g} m off the centre of buoyancy athwartships: at rest the hull heels a further {heel:+.3g} deg "
                    f"(starboard down +) from the attitude the CFD models (heel {heel_deg_modelled:+.3g} deg)")
    out["warnings"] = warn
    return out


def _lcg_advice(cg: Dict[str, Any], hyd: dict) -> str:
    """The LCG that removes the trim, as the input means it (ship-fixed, from the level hull's midship)."""
    lb = cg.get("lcg_on_lcb")
    if lb is None:                                   # a CG from an older run folder
        return f"or move the LCG to the LCB ({float(hyd['LCB']):+.4g} m)"
    tilted = str(cg.get("frame", "")).startswith("ship frame")
    return (f"or set stability.lcg to {float(lb):+.4g} m (from the level hull's midship, + forward: G above B as the hull floats"
            + ("; with G taken on the still waterline, as KG is not given" if tilted and cg.get("kg") is None else "")
            + "; stability.lcg: null does the same)")


# --------------------------------------------------------------------------------------
# heeled hydrostatics: the righting-arm curve
# --------------------------------------------------------------------------------------
def _inclined_tris_cache(mesh):
    cache = getattr(mesh, "_fast_inclined_tris_cache", None)
    v_ptr = int(mesh.vertices.__array_interface__["data"][0]) if len(mesh.vertices) else 0
    key = (len(mesh.vertices), len(mesh.faces), v_ptr)
    if cache is not None and cache[0] == key:
        return cache[1]
    V = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(mesh.faces)]
    if len(V):
        e1 = V[:, 1] - V[:, 0]
        e2 = V[:, 2] - V[:, 0]
        N = np.cross(e1, e2) / 6.0
        v0_dot_n6 = np.einsum("ij,ij->i", V[:, 0], N)
        qsum = 0.25 * (V[:, 0] + V[:, 1] + V[:, 2])
    else:
        N = np.empty((0, 3), dtype=np.float64)
        v0_dot_n6 = np.empty(0, dtype=np.float64)
        qsum = np.empty((0, 3), dtype=np.float64)
    data = (V, N, v0_dot_n6, qsum)
    try:
        mesh._fast_inclined_tris_cache = (key, data)
    except Exception:
        pass
    return data


def _fast_inclined_buoyancy(mesh, n: np.ndarray, h: float) -> Tuple[float, np.ndarray]:
    """Exact 3D Divergence-Theorem submerged volume and centre of buoyancy below plane ``n . r = h``
    on a closed watertight triangle mesh (tetrahedra with apex at ``h * n`` so the waterplane cap contributes zero)."""
    V, N6, v0_dot_n6, qsum = _inclined_tris_cache(mesh)
    if len(V) == 0:
        return 0.0, np.zeros(3, dtype=np.float64)
    n_vec = np.asarray(n, dtype=np.float64)
    d = V @ n_vec - float(h)
    dspan = max(float(d.max() - d.min()), 1e-9)
    h_eff = float(h)
    if np.any(d == 0.0):
        dh = -1.37e-11 * dspan if float(d.max()) < 1e-6 * dspan else 1.37e-11 * dspan
        h_eff += dh
        d = d - dh
        if np.any(d == 0.0):
            h_eff += 1.73 * dh
            d = d - 1.73 * dh

    b0, b1, b2 = d[:, 0] < 0.0, d[:, 1] < 0.0, d[:, 2] < 0.0
    cnt = b0.astype(np.int8) + b1.astype(np.int8) + b2.astype(np.int8)
    apex = h_eff * n_vec

    m3 = cnt == 3
    if np.any(m3):
        vtet3 = v0_dot_n6[m3] - h_eff * (N6[m3] @ n_vec)
        vol_signed = float(np.sum(vtet3))
        mom3 = np.sum(vtet3[:, None] * qsum[m3], axis=0) + (0.25 * vol_signed) * apex
    else:
        vol_signed = 0.0
        mom3 = np.zeros(3, dtype=np.float64)

    strad: List[np.ndarray] = []
    m1 = cnt == 1
    if np.any(m1):
        T1 = V[m1]
        D1 = d[m1]
        r1 = np.where(b0[m1], 0, np.where(b1[m1], 1, 2))
        idx = np.arange(len(T1))[:, None]
        cols = (np.arange(3)[None, :] + r1[:, None]) % 3
        T1 = T1[idx, cols]
        D1 = D1[idx, cols]
        v0, v1, v2 = T1[:, 0], T1[:, 1], T1[:, 2]
        t01 = (-D1[:, 0:1]) / (D1[:, 1:2] - D1[:, 0:1])
        t02 = (-D1[:, 0:1]) / (D1[:, 2:3] - D1[:, 0:1])
        p01 = v0 + t01 * (v1 - v0)
        p02 = v0 + t02 * (v2 - v0)
        strad.append(np.stack([v0, p01, p02], axis=1))

    m2 = cnt == 2
    if np.any(m2):
        T2 = V[m2]
        D2 = d[m2]
        r2 = np.where(~b0[m2], 0, np.where(~b1[m2], 1, 2))
        idx = np.arange(len(T2))[:, None]
        cols = (np.arange(3)[None, :] + r2[:, None]) % 3
        T2 = T2[idx, cols]
        D2 = D2[idx, cols]
        v0, v1, v2 = T2[:, 0], T2[:, 1], T2[:, 2]
        t01 = (-D2[:, 0:1]) / (D2[:, 1:2] - D2[:, 0:1])
        t02 = (-D2[:, 0:1]) / (D2[:, 2:3] - D2[:, 0:1])
        p01 = v0 + t01 * (v1 - v0)
        p02 = v0 + t02 * (v2 - v0)
        strad.append(np.stack([p01, v1, v2], axis=1))
        strad.append(np.stack([p01, v2, p02], axis=1))

    if strad:
        S = np.vstack(strad)
        SN6 = np.cross(S[:, 1] - S[:, 0], S[:, 2] - S[:, 0]) / 6.0
        svtet = np.einsum("ij,ij->i", S[:, 0] - apex[None, :], SN6)
        sv_sum = float(np.sum(svtet))
        vol_signed += sv_sum
        mom3 += np.sum(svtet[:, None] * (0.25 * (S[:, 0] + S[:, 1] + S[:, 2])), axis=0) + (0.25 * sv_sum) * apex

    vol = abs(vol_signed)
    if vol <= 1e-18:
        return 0.0, np.zeros(3, dtype=np.float64)
    return vol, mom3 / vol_signed


def _below(mesh, n: np.ndarray, h: float):
    """The part of the closed hull below the plane n·r = h, capped."""
    import trimesh

    return trimesh.intersections.slice_mesh_plane(mesh, plane_normal=-n, plane_origin=h * n, cap=True)


def _volume_below(mesh, n: np.ndarray, h: float) -> float:
    if getattr(mesh, "is_watertight", False):
        return _fast_inclined_buoyancy(mesh, n, h)[0]
    sub = _below(mesh, n, h)
    return float(abs(sub.volume)) if sub is not None and len(sub.faces) else 0.0


def _cob_below(mesh, n: np.ndarray, h: float) -> np.ndarray:
    if getattr(mesh, "is_watertight", False):
        vol, cob = _fast_inclined_buoyancy(mesh, n, h)
        if vol > 1e-18:
            return cob
    sub = _below(mesh, n, h)
    if sub is None or len(sub.faces) == 0:
        raise RuntimeError("Submerged volume could not be formed at this heel")
    return np.asarray(sub.center_mass, dtype=float)


def heeled_buoyancy(mesh, phi_deg: float, volume: float) -> Tuple[float, np.ndarray, np.ndarray]:
    """Waterplane n·r = h of the hull heeled phi (starboard down +) at fixed trim that displaces
    `volume`, and the centre of buoyancy (CFD frame).  Returns (h, B, n)."""
    from scipy.optimize import brentq

    phi = math.radians(phi_deg)
    n = np.array([0.0, -math.sin(phi), math.cos(phi)])
    proj = np.asarray(mesh.vertices) @ n
    lo, hi = float(proj.min()), float(proj.max())
    span = hi - lo
    h = brentq(lambda hh: _volume_below(mesh, n, hh) - volume, lo + 1e-9 * span, hi - 1e-9 * span, xtol=1e-7 * span, maxiter=80)
    return float(h), _cob_below(mesh, n, h), n


def heeled_buoyancy_free_trim(
    mesh,
    phi_deg: float,
    volume: float,
    r_g: Sequence[float],
    heel_sign: float = 1.0,
    theta0_rad: float = 0.0,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """2D free-to-trim equilibrium on (h, trim) at heel ``phi_deg`` (in direction ``heel_sign``: +1 starboard, -1 port)
    aligning the centre of buoyancy longitudinally with ``r_g`` in the inclined waterplane.
    Returns ``(h, B, n, trim_deg)`` with bow-down trim positive."""
    from scipy.optimize import brentq

    phi = math.radians(phi_deg)
    s = 1.0 if heel_sign >= 0.0 else -1.0
    G_pt = np.asarray(r_g, dtype=float)
    verts = np.asarray(mesh.vertices, dtype=float)
    cache: Dict[float, Tuple[float, np.ndarray, np.ndarray, float]] = {}

    def eval_theta(theta: float) -> Tuple[float, np.ndarray, np.ndarray, float]:
        key = round(float(theta), 12)
        if key in cache:
            return cache[key]
        ct, st = math.cos(theta), math.sin(theta)
        cp, sp = math.cos(phi), math.sin(phi)
        n = np.array([st, -s * ct * sp, ct * cp])
        e_xi = np.array([ct, s * st * sp, -st * cp])
        proj = verts @ n
        lo, hi = float(proj.min()), float(proj.max())
        span = hi - lo
        h = brentq(lambda hh: _volume_below(mesh, n, hh) - volume, lo + 1e-9 * span, hi - 1e-9 * span, xtol=1e-6 * span, maxiter=70)
        B = _cob_below(mesh, n, h)
        lever_xi = float((B - G_pt) @ e_xi)
        res = (float(h), B, n, lever_xi)
        cache[key] = res
        return res

    # Warm-start local bracket around previous equilibrium trim, widening if needed
    theta_lim = math.radians(28.0)
    t_center = min(max(float(theta0_rad), -0.35), 0.35)
    f0 = eval_theta(t_center)[3]
    if abs(f0) < 1e-8:
        h, B, n, _ = eval_theta(t_center)
        return h, B, n, math.degrees(t_center)

    bracket = None
    for half_w in (math.radians(3.0), math.radians(10.0), theta_lim):
        a = max(-theta_lim, t_center - half_w)
        b = min(theta_lim, t_center + half_w)
        if b <= a + 1e-9:
            continue
        fa = eval_theta(a)[3]
        fb = eval_theta(b)[3]
        if fa * fb <= 0.0:
            bracket = (a, b)
            break
    if bracket is not None:
        theta_eq = float(brentq(lambda th: eval_theta(th)[3], bracket[0], bracket[1], xtol=1e-6, maxiter=40))
    else:
        # Fallback: pick minimum |lever_xi| across coarse samples
        samples = np.linspace(-theta_lim, theta_lim, 15)
        theta_eq = float(min(samples, key=lambda th: abs(eval_theta(float(th))[3])))
    h, B, n, _ = eval_theta(theta_eq)
    return h, B, n, math.degrees(theta_eq)


def midship_section(mesh, x: float = 0.0) -> Optional[np.ndarray]:
    """(y, z) outline of the hull section at x (the largest closed loop)."""
    try:
        sec = mesh.section(plane_origin=[x, 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
        loops = [np.asarray(d)[:, 1:3] for d in sec.discrete] if sec is not None else []
    except Exception:
        return None
    loops = [lp for lp in loops if len(lp) > 3]
    if not loops:
        return None
    return max(loops, key=lambda lp: float(np.ptp(lp[:, 0]) * np.ptp(lp[:, 1])))


def deck_edge_points(V: np.ndarray, nbins: int = 120) -> np.ndarray:
    """The deck edge (sheer line) of a closed hull: at each station and on each side the outermost
    of the points within 1 % of the depth of that station's highest point, so sheer and trim are
    followed instead of only the hull's highest point."""
    V = np.asarray(V, dtype=float)
    if not len(V):
        return np.zeros((0, 3))
    x = V[:, 0]
    edges = np.linspace(float(x.min()), float(x.max()), nbins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    depth = float(np.ptp(V[:, 2])) or 1.0
    out = []
    for i in range(nbins):
        P = V[idx == i]
        if not len(P):
            continue
        for side in (P[:, 1] >= 0.0, P[:, 1] <= 0.0):
            Q = P[side]
            if not len(Q):
                continue
            top = Q[Q[:, 2] >= Q[:, 2].max() - 0.01 * depth]
            out.append(top[int(np.argmax(np.abs(top[:, 1])))])
    return np.asarray(out) if out else np.zeros((0, 3))


def gz_curve(
    mesh,
    hyd: dict,
    cg: Dict[str, Any],
    max_deg: float = 90.0,
    step_deg: float = 5.0,
    free_trim: bool = False,
    downflooding_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Righting arms GZ(phi) for heels 0..max_deg, from the closed hull in the CFD frame.
    By default ``free_trim=False`` holds trim fixed (exact closed-form parity for prismatic hulls);
    ``free_trim=True`` solves the 2D (sinkage, trim) equilibrium at each heel so x_B aligns with x_G.
    When ``tcg < -1e-9``, evaluates port heel (the worse stability direction)."""
    volume = float(hyd["VOLM"])
    keel = float(np.asarray(mesh.bounds)[0, 2])
    V = np.asarray(mesh.vertices, dtype=float)
    sheer = deck_edge_points(V)
    angles = np.arange(0.0, max_deg + 0.5 * step_deg, step_deg)
    kg = cg.get("kg_eff", cg.get("kg"))
    tcg = float(cg.get("tcg_eff", cg.get("tcg") or 0.0) or 0.0)
    heel_sign = -1.0 if tcg < -1e-9 else 1.0
    x_g = float(cg.get("x_cfd", -float(hyd.get("LCB", 0.0))))
    z_g = (keel + float(kg)) if kg is not None else (float(hyd.get("VCB", 0.0)) - float(hyd.get("T_extreme") or hyd.get("T", 0.0)))
    r_g = np.array([x_g, tcg, z_g], dtype=float)
    # Keep the moment centre physical and apply a constant virtual rise only to roll.
    if kg is not None:
        kg += cg.get("free_surface_correction_m") or 0.0
    rows = []
    theta_prev = 0.0
    is_sub = bool(hyd.get("submerged")) or float(hyd.get("AWP") or 0.0) <= 1e-9
    if is_sub:
        # Submerged vehicle: COB is invariant in body coordinates (volume = full enclosed hull)
        B_sub = np.array([-float(hyd.get("LCB", 0.0)), float(hyd.get("TCB", 0.0) or 0.0), keel + float(hyd["VCB"])], dtype=float)
        for a in angles:
            phi = math.radians(a)
            kn = heel_sign * float(B_sub[1]) * math.cos(phi) + float(B_sub[2] - keel) * math.sin(phi)
            gz = (kn - kg * math.sin(phi) - heel_sign * tcg * math.cos(phi)) if kg is not None else None
            rows.append({"phi": float(a), "h": float("inf"), "y_B": float(B_sub[1]), "z_B": float(B_sub[2]),
                         "x_B": float(B_sub[0]), "KN": kn, "GZ": gz, "deck_margin": float("nan")})
    else:
        for a in angles:
            phi = math.radians(a)
            try:
                if free_trim:
                    h, B, n, trim_eq = heeled_buoyancy_free_trim(mesh, float(a), volume, r_g, heel_sign=heel_sign, theta0_rad=theta_prev)
                    theta_prev = math.radians(trim_eq)
                else:
                    h, B, n = heeled_buoyancy(mesh, heel_sign * float(a), volume)
                    trim_eq = 0.0
            except Exception as exc:                                           # e.g. the deck goes under and the hull is open
                rows.append({"phi": float(a), "error": str(exc)})
                continue
            kn = heel_sign * B[1] * math.cos(phi) + (B[2] - keel) * math.sin(phi)
            gz = (kn - kg * math.sin(phi) - heel_sign * tcg * math.cos(phi)) if kg is not None else None
            margin = float((sheer @ n).min() - h) if len(sheer) else float("nan")    # < 0: part of the deck edge is under water
            row = {"phi": float(a), "h": h, "y_B": float(B[1]), "z_B": float(B[2]), "x_B": float(B[0]), "KN": kn, "GZ": gz, "deck_margin": margin}
            if free_trim:
                row["trim_deg"] = trim_eq
            rows.append(row)
    ok = [r for r in rows if "error" not in r]
    out: Dict[str, Any] = {
        "angles_deg": [r["phi"] for r in ok],
        "KN": [r["KN"] for r in ok],
        "rows": rows,
        "fixed_trim": not bool(free_trim),
        "free_trim": bool(free_trim),
        "heel_direction": "port" if heel_sign < 0 else "starboard",
        "uses": "GZ" if kg is not None else "KN",
        "keel_z": keel,
    }
    if downflooding_deg is not None:
        out["downflooding_deg"] = float(downflooding_deg)
    if not getattr(mesh, "is_watertight", True):
        out["warning"] = "the hull mesh is not closed: the righting arms are not reliable once the deck edge is under water"
    if kg is not None:
        out["GZ"] = [r["GZ"] for r in ok]
    out["deck_edge_immersion_deg"] = None
    for r0, r1 in zip(ok[:-1], ok[1:]):
        if r0["deck_margin"] >= 0 > r1["deck_margin"]:
            t = r0["deck_margin"] / (r0["deck_margin"] - r1["deck_margin"])
            out["deck_edge_immersion_deg"] = r0["phi"] + t * (r1["phi"] - r0["phi"])
            break
    arm = np.asarray(out["GZ"] if kg is not None else out["KN"], dtype=float)
    ang = np.asarray(out["angles_deg"], dtype=float)
    if len(ang) >= 3:
        # Cubic spline through the samples for 4th-order zero-crossings (loll & vanishing) and exact area integrals
        try:
            from scipy.interpolate import CubicSpline
            from scipy.optimize import brentq as _brentq_z

            spline = CubicSpline(np.radians(ang), arm)
            spline_deg = CubicSpline(ang, arm)
        except Exception:
            spline = None
            spline_deg = None

        def _zero_crossing(j_idx: int) -> float:
            a_lo, a_hi = float(ang[j_idx]), float(ang[j_idx + 1])
            y_lo, y_hi = float(arm[j_idx]), float(arm[j_idx + 1])
            if spline_deg is not None and y_lo * y_hi <= 0.0:
                try:
                    return float(_brentq_z(lambda x: float(spline_deg(x)), a_lo, a_hi, xtol=1e-9, maxiter=60))
                except Exception:
                    pass
            return float(a_lo + abs(y_lo) / max(abs(y_lo - y_hi), 1e-18) * (a_hi - a_lo))

        # Detect angle of loll (negative -> positive crossing) and primary angle of vanishing stability (positive -> non-positive)
        loll = None
        vanish = None
        if kg is not None:
            for j in range(len(ang) - 1):
                if arm[j] < -1e-12 and arm[j + 1] >= 0.0:
                    loll = _zero_crossing(j)
                    break
            if np.all(arm <= 0.0) or (len(arm) > 1 and np.all(arm[1:] <= 0.0)):
                vanish = 0.0
            else:
                pos_indices = np.flatnonzero(arm > 1e-12)
                if len(pos_indices):
                    for j in range(int(pos_indices[0]), len(ang) - 1):
                        if arm[j] > 0.0 >= arm[j + 1]:
                            vanish = _zero_crossing(j)
                            break
        out["loll_angle_deg"] = loll if kg is not None else None
        out["vanishing_angle_deg"] = vanish if kg is not None else None     # KN has no vanishing angle

        # Evaluate primary GZ_max within the primary positive range (before vanishing, so post-capsize lobes never spoof GZ_max)
        if vanish is not None and vanish > 0.0:
            valid_peak = np.flatnonzero(ang <= vanish + 1e-9)
            i = int(valid_peak[np.argmax(arm[valid_peak])]) if len(valid_peak) else int(np.argmax(arm))
        else:
            i = int(np.argmax(arm))
        amax, gmax = float(ang[i]), float(arm[i])
        if 0 < i < len(ang) - 1:                                           # non-uniform 3-point parabola through the top three points
            x0, x1, x2 = float(ang[i - 1]), float(ang[i]), float(ang[i + 1])
            y0, y1, y2 = float(arm[i - 1]), float(arm[i]), float(arm[i + 1])
            denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
            if abs(denom) > 1e-15:
                a_p = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
                b_p = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
                if a_p < -1e-15:
                    xv = -0.5 * b_p / a_p
                    if x0 <= xv <= x2 and (vanish is None or xv <= vanish + 1e-9):
                        yv = y1 + a_p * ((xv - x1) ** 2) + (b_p + 2.0 * a_p * x1) * (xv - x1)
                        amax, gmax = float(xv), float(max(yv, y1))
        out["max"] = {"value": gmax, "angle_deg": amax, "at_end": i == len(ang) - 1}   # at_end: still rising at the last angle
        if kg is not None:
            cap_deg = float(ang[-1])
            if vanish is not None:
                cap_deg = min(cap_deg, float(vanish))
            if downflooding_deg is not None:
                cap_deg = min(cap_deg, float(downflooding_deg))

            def area(a0: float, a1: float) -> Optional[float]:
                eff_hi = min(a1, cap_deg)
                # If curve was truncated before a1 and stability has not vanished or flooded, area to a1 is unknown
                if a1 > ang[-1] + 1e-9 and (vanish is None or vanish > ang[-1]) and (downflooding_deg is None or float(downflooding_deg) > ang[-1]):
                    return None
                if eff_hi <= a0 + 1e-12:
                    return 0.0
                if spline is not None:
                    val = float(spline.integrate(math.radians(a0), math.radians(eff_hi)))
                else:
                    ph = np.linspace(a0, eff_hi, 241)                      # the interval itself, end points included
                    gzv = np.interp(ph, ang, arm)
                    rad = np.radians(ph)
                    val = float(np.trapezoid(gzv, rad)) if hasattr(np, "trapezoid") else float(np.trapz(gzv, rad))
                return max(val, 0.0) if (vanish is not None and vanish <= a1) or a0 >= 30.0 - 1e-9 else val

            out["area_0_30"] = area(0.0, 30.0)
            out["area_0_40"] = area(0.0, 40.0)
            out["area_30_40"] = area(30.0, 40.0)
    # initial slope: KN at a small heel gives KM_T back; minus KG it checks GM_T (subtracting upright TCB*cos(1 deg) for asymmetric hulls)
    try:
        if free_trim:
            _h0, B0, _n0, _tr0 = heeled_buoyancy_free_trim(mesh, 0.0, volume, r_g, heel_sign=1.0, theta0_rad=0.0)
            _h1, B1, _n1, _tr1 = heeled_buoyancy_free_trim(mesh, 1.0, volume, r_g, heel_sign=1.0, theta0_rad=math.radians(_tr0))
        else:
            _h0, B0, _n0 = heeled_buoyancy(mesh, 0.0, volume)
            _h1, B1, _n1 = heeled_buoyancy(mesh, 1.0, volume)
        c1, s1 = math.cos(math.radians(1.0)), math.sin(math.radians(1.0))
        kn1 = (B1[1] - B0[1]) * c1 + (B1[2] - keel) * s1
        out["KM_T_from_curve"] = kn1 / s1
        if kg is not None:
            out["GM_T_from_curve"] = out["KM_T_from_curve"] - kg
    except Exception:
        pass
    sec = midship_section(mesh, 0.0)
    out["midship_section"] = sec.tolist() if sec is not None else None
    return out


def imo_is_code_2008(
    gz: dict,
    static: dict,
    scale: float = 1.0,
    downflooding_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate all 6 IMO MSC.267(85) (2008 IS Code) Part A §2.2 general intact stability criteria at ship scale (x lambda)."""
    lam = float(scale) if scale and float(scale) > 0.0 else 1.0
    df_deg = float(downflooding_deg) if downflooding_deg is not None else gz.get("downflooding_deg")
    df_deg = float(df_deg) if df_deg is not None else None

    ang = np.asarray(gz.get("angles_deg") or [], dtype=float)
    arm = np.asarray(gz.get("GZ") or [], dtype=float)
    vanish = gz.get("vanishing_angle_deg")

    def _area_on(a0: float, a1: float) -> Optional[float]:
        if len(ang) < 2 or len(arm) != len(ang):
            return None
        cap = float(ang[-1])
        if vanish is not None:
            cap = min(cap, float(vanish))
        if df_deg is not None:
            cap = min(cap, df_deg)
        if np.all(arm <= 0.0):
            return 0.0
        hi = min(a1, cap)
        if a1 > ang[-1] + 1e-9 and (vanish is None or vanish > ang[-1]) and (df_deg is None or df_deg > ang[-1]):
            return None
        if hi <= a0 + 1e-12:
            return 0.0
        try:
            from scipy.interpolate import CubicSpline

            val = float(CubicSpline(np.radians(ang), arm).integrate(math.radians(a0), math.radians(hi)))
        except Exception:
            ph = np.linspace(a0, hi, 241)
            gzv = np.interp(ph, ang, arm)
            rad = np.radians(ph)
            val = float(np.trapezoid(gzv, rad)) if hasattr(np, "trapezoid") else float(np.trapz(gzv, rad))
        return max(val, 0.0)

    a0_30 = _area_on(0.0, 30.0) if (df_deg is not None and df_deg != gz.get("downflooding_deg")) else gz.get("area_0_30")
    a0_40 = _area_on(0.0, 40.0) if (df_deg is not None and df_deg != gz.get("downflooding_deg")) else gz.get("area_0_40")
    a30_40 = _area_on(30.0, 40.0) if (df_deg is not None and df_deg != gz.get("downflooding_deg")) else gz.get("area_30_40")
    if a0_30 is None:
        a0_30 = _area_on(0.0, 30.0)
    if a0_40 is None:
        a0_40 = _area_on(0.0, 40.0)
    if a30_40 is None:
        a30_40 = _area_on(30.0, 40.0)

    gz_30_model: Optional[float] = None
    intact_cap = float(ang[-1]) if len(ang) else 0.0
    if vanish is not None:
        intact_cap = min(intact_cap, float(vanish))
    if df_deg is not None:
        intact_cap = min(intact_cap, df_deg)

    if len(ang) >= 2 and len(arm) == len(ang) and float(ang[-1]) >= 30.0 - 1e-9:
        hi_search = intact_cap
        if hi_search < 30.0 - 1e-9:
            gz_30_model = 0.0
        else:
            ph = np.linspace(30.0, hi_search, 121)
            try:
                from scipy.interpolate import CubicSpline

                vals = CubicSpline(ang, arm)(ph)
            except Exception:
                vals = np.interp(ph, ang, arm)
            gz_30_model = float(np.max(vals))
            mx = gz.get("max") or {}
            if mx.get("angle_deg") is not None and 30.0 <= float(mx["angle_deg"]) <= hi_search:
                gz_30_model = max(gz_30_model, float(mx["value"]))

    mx = gz.get("max") or {}
    phi_max: Optional[float] = None
    gz_max_model: Optional[float] = None
    if len(ang) >= 2 and len(arm) == len(ang) and intact_cap > 1e-9:
        ph_all = np.linspace(0.0, intact_cap, 241)
        try:
            from scipy.interpolate import CubicSpline

            vals_all = CubicSpline(ang, arm)(ph_all)
        except Exception:
            vals_all = np.interp(ph_all, ang, arm)
        k_pk = int(np.argmax(vals_all))
        gz_max_model = float(vals_all[k_pk])
        phi_max = float(ph_all[k_pk])
        if mx.get("angle_deg") is not None and float(mx["angle_deg"]) <= intact_cap + 1e-9 and mx.get("value") is not None:
            if float(mx["value"]) >= gz_max_model - 1e-6:
                gz_max_model = float(mx["value"])
                phi_max = float(mx["angle_deg"])
    elif mx.get("angle_deg") is not None:
        phi_max = float(mx["angle_deg"])
        gz_max_model = float(mx["value"]) if mx.get("value") is not None else None

    gm0_model = static.get("GM_T")

    def _crit(val: Optional[float], req: float, unit: str, label: str, *, extra_ok: bool = True) -> Dict[str, Any]:
        ok_c = bool(extra_ok and val is not None and math.isfinite(val) and val >= req - 1e-12)
        return {"value": val, "required": req, "unit": unit, "passed": ok_c, "label": label}

    has_positive_gz = bool(gz_max_model is not None and gz_max_model > 0.0)
    criteria = {
        "area_0_30": _crit(lam * float(a0_30) if a0_30 is not None else None, 0.055, "m·rad", "Area under GZ 0–30°"),
        "area_0_40": _crit(lam * float(a0_40) if a0_40 is not None else None, 0.090, "m·rad", "Area under GZ 0–40° (or θ_f)"),
        "area_30_40": _crit(lam * float(a30_40) if a30_40 is not None else None, 0.030, "m·rad", "Area under GZ 30–40° (or θ_f)"),
        "gz_30_plus": _crit(lam * float(gz_30_model) if gz_30_model is not None else None, 0.20, "m", "Maximum GZ at φ ≥ 30°"),
        "angle_max_gz": _crit(phi_max, 25.0, "deg", "Angle of maximum GZ", extra_ok=has_positive_gz),
        "gm0": _crit(lam * float(gm0_model) if gm0_model is not None else None, 0.15, "m", "Initial metacentric height GM_0"),
    }
    failed = [k for k, v in criteria.items() if not v["passed"]]
    return {
        "code": "IMO MSC.267(85) Part A 2.2 (2008 IS Code) / A.749(18)",
        "scale": lam,
        "downflooding_deg": df_deg,
        "vanishing_angle_deg": float(vanish) if vanish is not None else None,
        "gz_max_m": (lam * float(gz_max_model)) if gz_max_model is not None else None,
        "assessment": "Preliminary intact stability criteria only. Vessel applicability and approval require review.",
        "imo_a749_compliant": len(failed) == 0,
        "passed": len(failed) == 0,
        "criteria": criteria,
        "failed": failed,
    }


def hydrostatic_curves(mesh, hyd: dict, rho: float, g: float, n: int = 9) -> List[Dict[str, float]]:
    """Hydrostatics at n draughts from 35 % to 135 % of the design draught (CFD frame, midship of the
    design waterline at x = 0; LCB and LCF from that midship, positive forward)."""
    from . import hydrostatics as hydro

    keel = float(np.asarray(mesh.bounds)[0, 2])
    top = float(np.asarray(mesh.bounds)[1, 2])
    T0 = float(hyd["T"])
    hi = min(1.35 * T0, 0.97 * (top - keel))
    drafts = np.unique(np.r_[np.linspace(0.35 * T0, hi, n), T0])
    rows = []
    for t in drafts:
        try:
            h = hydro.hydrostatics_at(mesh, keel + float(t), rho, g)
        except Exception:
            continue
        rows.append({"T": float(t), "LWL": h.LWL, "VOLM": h.VOLM, "DISP_t": h.DISP / 1000.0, "KB": h.VCB, "BMT": h.BMT, "KMT": h.KMT, "BML": h.BML,
                     "KML": h.KML, "AWP": h.AWP, "WSA": h.WSA, "TPC": h.TPC, "MCT1cm": h.MCT1cm, "CB": h.CB,
                     "LCB": h.LCB - h.x_mid, "LCF": h.LCF - h.x_mid, "design": abs(float(t) - T0) < 1e-9 * max(T0, 1.0)})
    return rows


def compute(cfg: dict, hyd: dict, mesh_cfd=None, rho: float = 998.2, g: float = 9.81, log=print, adj: Optional[dict] = None) -> Dict[str, Any]:
    """Everything the hydro stage stores under params["stability"] (mesh_cfd: the closed hull in the
    CFD frame; adj: the attitude of that hull, params["baseline_adjustment"]; without the mesh only the
    values that need no geometry)."""
    inp = inputs(cfg)
    cg = centre_of_gravity(inp, hyd, adj)
    wl = (cfg or {}).get("waterline") or {}
    hl = (cfg or {}).get("hull") or {}
    st = static_stability(hyd, cg, float(wl.get("trim_deg", 0.0) or 0.0), float(hl.get("heel_deg", 0.0) or 0.0))
    out: Dict[str, Any] = {"inputs": inp, "cg": cg, "static": st, "moment_centre_cfd": moment_centre(cg)}
    for w in st["warnings"]:
        log(f"WARN : {w}")
    if mesh_cfd is not None:
        try:
            out["gz"] = gz_curve(
                mesh_cfd,
                hyd,
                cg,
                inp["gz_max_deg"],
                inp["gz_step_deg"],
                free_trim=bool(inp.get("free_trim", False)),
                downflooding_deg=inp.get("downflooding_deg"),
            )
            if out["gz"].get("warning"):
                log(f"WARN : {out['gz']['warning']}")
        except Exception as exc:
            out["gz"] = {"error": f"{type(exc).__name__}: {exc}"}
            log(f"righting-arm curve not computed: {exc}")
        if inp["hydrostatic_curves"] and not bool(hyd.get("submerged")):
            try:
                out["curves"] = hydrostatic_curves(mesh_cfd, hyd, rho, g)
            except Exception as exc:
                log(f"hydrostatic curves not computed: {exc}")
    if (cg.get("kg") is not None and cg["loading_matches_displacement"] and not st["submerged_pendulum"]
            and "GZ" in out.get("gz", {}) and not out["gz"].get("warning")
            and not any("error" in row for row in out["gz"]["rows"])):
        from . import tank

        lam = tank.scale_ratio(cfg or {})
        out["imo_criteria"] = imo_is_code_2008(out["gz"], st, scale=lam, downflooding_deg=inp.get("downflooding_deg"))
    return out


def _find_upwards(work: Path, rel: str, levels: int = 4) -> Optional[Path]:
    """``work/rel``, or the same path in a parent folder (a sweep point or a refinement level lives
    below the run folder that holds the hydro stage)."""
    d = Path(work)
    for _ in range(levels):
        cand = d / rel
        if cand.is_file():
            return cand
        if d.parent == d:
            break
        d = d.parent
    return None


def current(cfg: dict, params: dict, work: Optional[Path] = None, log=print) -> Dict[str, Any]:
    """The stability block for the config as it is now: the hydro stage's block when its inputs are
    the config's (the CG is not part of the config fingerprint, so it can change without a re-mesh),
    else recomputed with the closed hull the hydro stage wrote (hydro/hull_stability_frame.stl for a
    run with a modelled heel or drift, else hydro/hull_cfd_frame_full.stl, looked up from a sweep
    point's or a refinement level's folder as well)."""
    have = params.get("stability") or {}
    inp = inputs(cfg)
    if have and have.get("inputs") == inp and have.get("gz") is not None:
        return have
    frame = have.get("frame") or {}
    hyd = frame.get("hydrostatics") or params["hydrostatics"]
    adj = frame.get("adjustment") or params.get("baseline_adjustment")
    mesh = None
    if work is not None:
        stl = (_find_upwards(work, "hydro/hull_stability_frame.stl") if frame else None) or _find_upwards(work, "hydro/hull_cfd_frame_full.stl")
        if stl is not None:
            try:
                import trimesh

                mesh = trimesh.load(str(stl), force="mesh")
            except Exception as exc:
                log(f"closed hull not read ({exc}); stability without the righting-arm curve")
        else:
            log("closed hull (hydro/hull_cfd_frame_full.stl) not found; stability without the righting-arm curve")
    rho = float(params["fluids"]["water"]["rho"])
    g = float(params.get("gravity", 9.81))
    log("stability: " + ("the CG inputs changed since the hydro stage; recomputing" if have else "computing for this run"))
    out = compute(cfg, hyd, mesh, rho, g, log, adj=adj)
    if frame:
        out["frame"] = frame
    return out


# --------------------------------------------------------------------------------------
# moments about the CG and the attitude of the free hull (post stage)
# --------------------------------------------------------------------------------------
def attitude_history(hist: Dict[str, Any], att: Dict[str, Any], hyd: dict, cg: Dict[str, Any], static: Dict[str, Any],
                     rho: float, g: float, ref: Dict[str, Any], force_factor: float) -> Optional[Dict[str, Any]]:
    """The sinkage (at midship, down +) and trim (bow down +) of the free hull at every iteration of the solve, from the
    vertical force, the pitch moment about the CG and the resistance the solver monitored (cz_vertical, cm_pitch,
    rt_drag_force), with the same linear hydrostatic response as :func:`cfd_moments` and anchored on its final values:
    each iteration differs from the last one by the change of its loads. ``ref``: Fluent's reference values (area,
    density, velocity, length); ``force_factor``: 2 for a half domain."""
    it, cz, cm = hist.get("iteration"), hist.get("cz_vertical"), hist.get("cm_pitch")
    if it is None or cz is None or cm is None or len(cz) < 2 or att.get("sinkage_m") is None:
        return None
    cz, cm = np.asarray(cz, dtype=float), np.asarray(cm, dtype=float)
    q = 0.5 * float(ref["density"]) * float(ref["velocity"]) ** 2
    A, Lr, ff = float(ref["area"]), float(ref["length"]), float(force_factor)
    dFz = (cz - cz[-1]) * q * A * ff
    dMy = (cm - cm[-1]) * q * A * Lr * ff
    rt = hist.get("rt_drag_force")
    dR = (np.asarray(rt, dtype=float) - float(rt[-1])) * ff if rt is not None else np.zeros_like(dFz)
    zg = float(cg["z_cfd"]) if cg.get("z_cfd") is not None else 0.0
    dMext = dMy - (float(cg.get("z_tow_cfd", 0.0)) - zg) * dR        # the tow force's moment changes with the resistance
    vol, awp = float(hyd["VOLM"]), float(hyd["AWP"])
    is_sub = bool(hyd.get("submerged")) or awp <= 1e-9
    gm_l = static.get("GM_L") if static.get("GM_L") is not None else float(hyd["BML"])
    x_f, xg = -float(hyd["LCF"]), float(cg["x_cfd"])
    d_zeta = np.zeros_like(dFz) if is_sub else (dFz / (rho * g * awp))
    c_pitch = rho * g * vol * gm_l
    d_th = ((dMext if is_sub else (dMext + (x_f - xg) * dFz)) / c_pitch) if abs(c_pitch) > 1e-9 else np.zeros_like(dMy)
    sink = float(att["sinkage_m"]) + (-d_zeta + (0.0 - x_f) * d_th)
    trim = float(att["trim_deg"]) - np.degrees(d_th)
    return {"iteration": np.asarray(it, dtype=float), "sinkage_m": sink, "trim_deg": trim}


def settled(series: Sequence[float], window: int) -> Dict[str, Any]:
    """How much a history still moves over its last ``window`` samples: the band and the drift between the two halves."""
    a = np.asarray(series, dtype=float)
    w = a[-int(window):] if len(a) >= 2 else a
    if len(w) < 4:
        return {"band": None, "drift": None, "samples": int(len(w))}
    h = len(w) // 2
    return {"band": float(w.max() - w.min()), "drift": float(abs(np.mean(w[h:]) - np.mean(w[:h]))), "samples": int(len(w))}


def cfd_moments(F_full: Sequence[float], M_origin_full: Sequence[float], hyd: dict, cg: Dict[str, Any], static: Dict[str, Any],
                rho: float, g: float, V: float, S_ref: float, full_domain: bool, still_water: Optional[dict] = None) -> Dict[str, Any]:
    """Forces and moments of the whole ship about the CG (about the LCG on the still waterline when no
    KG is given, the point the solver's monitor uses), the still-water load removed, and the sinkage,
    trim (and in a full domain heel) of the hull if it were free.

    F_full, M_origin_full: force [N] and moment about the CFD origin [N·m] of the whole ship as Fluent
    computes them on the captive hull (pressure + viscous; the pressure includes the hydrostatic head).
    ``still_water`` = {"F": force, "M_origin": moment} of the still-water pressure on the same CFD hull
    faces; without it the buoyancy rho g V of the hydrostatics acts at their centre of buoyancy.  The
    tow or thrust force balances the resistance horizontally at the tow height."""
    F = np.asarray(F_full, dtype=float)
    M0 = np.asarray(M_origin_full, dtype=float)
    L, T = float(hyd["LWL"]), float(hyd["T"])
    vol, awp = float(hyd["VOLM"]), float(hyd["AWP"])
    xg, yg = float(cg["x_cfd"]), float(cg["y_cfd"])
    has_kg = cg.get("z_cfd") is not None
    zg = float(cg["z_cfd"]) if has_kg else 0.0                           # no KG: the still waterline, as the solver's monitor
    rG = np.array([xg, yg, zg])
    MG = M0 - np.cross(rG, F)                                              # transfer to the reference point
    if still_water and still_water.get("F") is not None and still_water.get("M_origin") is not None:
        FB = np.asarray(still_water["F"], dtype=float)
        MB = np.asarray(still_water["M_origin"], dtype=float) - np.cross(rG, FB)
        b_src = "the still-water pressure integrated over the CFD hull faces"
    else:
        rB = np.array([-float(hyd["LCB"]), float(hyd.get("TCB", 0.0) or 0.0), float(hyd["VCB"]) - T])
        FB = np.array([0.0, 0.0, rho * g * vol])
        MB = np.cross(rB - rG, FB)
        b_src = "rho g V of the hydrostatics at their centre of buoyancy"
    Fh, Mh = F - FB, MG - MB                                               # hydrodynamic: the change from the floating equilibrium
    R = float(F[0])                                                        # resistance (drag on the hull, +x)
    z_tow = float(cg.get("z_tow_cfd", 0.0))
    M_tow = np.array([0.0, -(z_tow - zg) * R + 0.0, 0.0])                  # tow force (-R, 0, 0) at (x_G, y_G, z_tow); + 0.0: no -0
    Mext = Mh + M_tow
    q = 0.5 * rho * V * V
    ref_name = "the CG" if has_kg else "the LCG on the still waterline (KG not given)"
    out: Dict[str, Any] = {
        "reference_point_cfd": rG.tolist(), "reference": ref_name, "about_cg": has_kg,
        "F_total": F.tolist(), "M_total_about_cg": MG.tolist(), "buoyancy_at_rest": float(FB[2]), "still_water_source": b_src,
        "M_buoyancy_about_cg": MB.tolist(),
        "F_hydrodynamic": Fh.tolist(), "M_hydrodynamic_about_cg": Mh.tolist(),
        "tow_height_above_keel": cg.get("tow_height"), "tow_source": cg.get("tow_source"), "M_tow_about_cg": M_tow.tolist(),
        "M_trim_about_cg": float(Mext[1]),
        "C_M_pitch_cg": float(Mh[1] / (q * S_ref * L)) if q * S_ref * L else None,
        "C_Z_hydrodynamic": float(Fh[2] / (q * S_ref)) if q * S_ref else None,
    }
    # linear hydrostatic response; heave of the LCF and pitch decouple when the moment is taken about the LCF
    gm_l = static.get("GM_L") if static.get("GM_L") is not None else float(hyd["BML"])
    x_f = -float(hyd["LCF"])
    is_sub = bool(hyd.get("submerged")) or awp <= 1e-9
    zeta_f = 0.0 if is_sub else (Fh[2] / (rho * g * awp) if awp else float("nan"))
    M_f = Mext[1] if is_sub else (Mext[1] + (x_f - xg) * Fh[2])
    th_up = M_f / (rho * g * vol * gm_l) if vol * gm_l else (0.0 if is_sub else float("nan"))

    def sink(x: float) -> float:
        return float(-zeta_f + (x - x_f) * th_up)                          # down +

    x_fp, x_ap = float(hyd["x_bow"]) - float(hyd["x_mid"]), float(hyd["x_stern"]) - float(hyd["x_mid"])
    att = {"sinkage_m": sink(0.0), "sinkage_lcf_m": sink(x_f), "sinkage_fp_m": sink(x_fp), "sinkage_ap_m": sink(x_ap),
           "sinkage_cg_m": sink(xg), "trim_deg": -math.degrees(th_up), "trim_m": sink(x_fp) - sink(x_ap),
           "sinkage_over_L": sink(0.0) / L, "M_trim_about_lcf": float(M_f),
           "stiffness": "GM_L" if static.get("GM_L") is not None else "BM_L (KG not given)"}
    if full_domain and static.get("GM_T") is not None and static["GM_T"] > 0:
        att["heel_deg"] = -math.degrees(Mext[0] / (rho * g * vol * static["GM_T"]))   # + starboard down
    elif full_domain:
        att["heel_note"] = "heel not estimated: " + ("KG not given" if static.get("GM_T") is None else "GM_T <= 0, the hull is not stable upright")
    st_trim = static.get("static_trim_deg")
    if st_trim is not None and math.isfinite(st_trim):
        att["static_trim_deg"] = st_trim
        att["total_trim_deg"] = att["trim_deg"] + st_trim
    tow_txt = cg.get("tow_source") or "at the reference height"
    att["note"] = (f"linear hydrostatic response of the free hull to the hydrodynamic force and moment of the captive run ({b_src} removed): "
                   "the LCF sinks by the vertical force over rho g A_WP and the hull trims by the moment about the LCF over rho g V "
                   f"{'GM_L' if static.get('GM_L') is not None else 'BM_L (KG not given)'}; heave and pitch are coupled through the moment "
                   f"reference ({ref_name}); the tow or thrust force acts horizontally {tow_txt}. Sinkage down +, trim bow down +.")
    out["attitude"] = att
    return out


# --------------------------------------------------------------------------------------
# report text and figures
# --------------------------------------------------------------------------------------
def _f(v, nd: int = 4, unit: str = "") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, (int, float)) and abs(v) < 1e-12:
        v = 0.0                                     # round-off of a symmetric hull (LCF -2e-16 m) prints as 0
    return f"{v:.{nd}g}{unit}"


def rows_particulars(hyd: dict, stab: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Hydrostatic particulars and stability values as (quantity, value) rows for the reports."""
    cg, st = stab["cg"], stab["static"]
    rows = [("Length on the waterline LWL", _f(hyd["LWL"], 5, " m")), ("Beam on the waterline BWL", _f(hyd["BWL"], 5, " m")),
            ("Draught T", _f(hyd["T"], 5, " m")), ("Displacement volume", _f(hyd["VOLM"], 5, " m³")),
            ("Displacement mass", _f(hyd["DISP"] / 1000.0, 5, " t") if float(hyd["DISP"]) >= 10_000.0 else _f(hyd["DISP"], 5, " kg")),
            ("Wetted surface at rest", _f(hyd["WSA"], 5, " m²")),
            ("Waterplane area A_WP", _f(hyd["AWP"], 5, " m²")), ("Block coefficient C_B", _f(hyd["CB"], 4)),
            ("Prismatic C_P / midship C_M / waterplane C_WP", f"{_f(hyd['CP'], 4)} / {_f(hyd['CM'], 4)} / {_f(hyd['CWP'], 4)}"),
            ("LCB from midship (+ fwd)", _f(hyd["LCB"], 4, " m")), ("KB (centre of buoyancy above keel)", _f(hyd["VCB"], 4, " m")),
            ("LCF from midship (+ fwd)", _f(hyd["LCF"], 4, " m")), ("BM_T / BM_L", f"{_f(hyd['BMT'], 4)} / {_f(hyd['BML'], 4)} m"),
            ("KM_T / KM_L", f"{_f(hyd['KMT'], 4)} / {_f(hyd['KML'], 4)} m"),
            ("LCG from midship (+ fwd)", f"{_f(cg['lcg'], 4, ' m')} ({cg['lcg_source']})"),
            ("KG (centre of gravity above keel)", f"{_f(cg['kg'], 4, ' m')} ({cg['kg_source']})" if cg["kg"] is not None else "not given"),
            ("TCG (+ starboard)", _f(cg["tcg"], 4, " m"))]
    if cg.get("loading_mass_t") is not None:
        rows.append(("Loading schedule mass", _f(cg["loading_mass_t"], 5, " t")))
    if st.get("free_surface_correction_m"):
        rows += [("Free-surface moment", _f(cg.get("free_surface_moment_tm"), 5, " t·m")),
                 ("Transverse GM before correction", _f(st.get("GM_T_uncorrected"), 5, " m")),
                 ("Free-surface correction", _f(st["free_surface_correction_m"], 5, " m"))]
    if st.get("GM_T") is not None:
        rows += [("GM_T (transverse metacentric height)", _f(st["GM_T"], 4, " m")), ("GM_L (longitudinal)", _f(st["GM_L"], 4, " m"))]
    rows += [("TPC (mass per cm immersion)", _f(hyd["TPC"], 4, " t/cm") if float(hyd["DISP"]) >= 10_000.0 else _f(hyd["TPC"] * 1000.0, 4, " kg/cm")),
             ("MCT 1 cm", (f"{_f(st['MCT1cm'], 4)} t·m/cm ({st['MCT1cm_note']})" if float(hyd["DISP"]) >= 10_000.0
                           else f"{_f(st['MCT1cm'] * 1000.0, 4)} kg·m/cm ({st['MCT1cm_note']})")),
             ("Trim at rest from LCG − LCB (bow down +)", _f(st.get("static_trim_deg"), 3, " deg"))]
    if st.get("static_heel_deg") is not None:
        rows.append(("Heel at rest from TCG (starboard down +)", _f(st["static_heel_deg"], 3, " deg")))
    gz = stab.get("gz") or {}
    if gz.get("angles_deg"):
        lab = "GZ" if gz.get("uses") == "GZ" else "KN"
        mx = gz.get("max") or {}
        if mx.get("at_end"):
            rows.append((f"Largest {lab} computed", f"{_f(mx.get('value'), 4, ' m')} at {_f(mx.get('angle_deg'), 3, ' deg')} (still rising: the end of the range)"))
        else:
            rows.append((f"Maximum {lab} / at heel", f"{_f(mx.get('value'), 4, ' m')} / {_f(mx.get('angle_deg'), 3, ' deg')}"))
        if gz.get("vanishing_angle_deg") is not None:
            rows.append(("Angle of vanishing stability", _f(gz["vanishing_angle_deg"], 3, " deg")))
        if gz.get("deck_edge_immersion_deg") is not None:
            rows.append(("Deck-edge immersion", _f(gz["deck_edge_immersion_deg"], 3, " deg")))
        if gz.get("area_0_30") is not None:
            rows.append(("Area under GZ 0–30° / 0–40° / 30–40°",
                         f"{_f(gz['area_0_30'], 4)} / {_f(gz.get('area_0_40'), 4)} / {_f(gz.get('area_30_40'), 4)} m·rad"))
        if gz.get("GM_T_from_curve") is not None:
            rows.append(("GM_T from the slope of the curve (check)", _f(gz["GM_T_from_curve"], 4, " m")))
        if gz.get("warning"):
            rows.append(("Note", gz["warning"]))
    if (stab.get("frame") or {}).get("note"):
        rows.append(("Hull for the stability values", stab["frame"]["note"]))
    imo = stab.get("imo_criteria")
    if imo and isinstance(imo, dict) and imo.get("criteria"):
        verdict = "PASS" if imo.get("passed") else f"FAIL ({', '.join(imo.get('failed') or [])})"
        rows.append(("IMO 2008 IS Code (Part A §2.2)", verdict))
    return rows


def markdown(hyd: dict, stab: Dict[str, Any]) -> str:
    out = ["## Centre of gravity and stability", "", "| Quantity | Value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in rows_particulars(hyd, stab)]
    for w in (stab.get("static") or {}).get("warnings") or []:
        out.append(f"\n- WARNING: {w}")
    gz = stab.get("gz") or {}
    if gz.get("angles_deg"):
        lab = "GZ" if gz.get("uses") == "GZ" else "KN"
        out += ["", f"Righting-arm curve at fixed trim ({lab} in m; starboard down):", "", "| heel [deg] | KN [m] |" + (" GZ [m] |" if lab == "GZ" else ""),
                "|---|---|" + ("---|" if lab == "GZ" else "")]
        for i, a in enumerate(gz["angles_deg"]):
            out.append(f"| {a:g} | {gz['KN'][i]:.5f} |" + (f" {gz['GZ'][i]:.5f} |" if lab == "GZ" else ""))
    return "\n".join(out) + "\n"


def _clip_below(poly: np.ndarray) -> np.ndarray:
    """The part of a closed polygon with eta2 <= 0 (Sutherland-Hodgman against one edge)."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ia, ib = a[1] <= 0.0, b[1] <= 0.0
        if ia:
            out.append(a)
        if ia != ib:
            t = a[1] / (a[1] - b[1])
            out.append(a + t * (b - a))
    return np.asarray(out) if out else np.zeros((0, 2))


def heeled_view(stab: Dict[str, Any], phi_deg: float) -> Optional[Dict[str, Any]]:
    """The midship section heeled phi with the water horizontal: outline, submerged part, B, G, Z
    (earth frame: eta horizontal, starboard to the right; zeta up, the waterline at 0)."""
    gz = stab.get("gz") or {}
    sec = gz.get("midship_section")
    rows = [r for r in gz.get("rows") or [] if "error" not in r]
    if not sec or not rows:
        return None
    r = min(rows, key=lambda q: abs(q["phi"] - phi_deg))
    phi = math.radians(r["phi"])
    t = np.array([math.cos(phi), math.sin(phi)])
    n = np.array([-math.sin(phi), math.cos(phi)])
    P = np.asarray(sec, dtype=float)

    def to_earth(yz: np.ndarray) -> np.ndarray:
        yz = np.atleast_2d(yz)
        return np.column_stack([yz @ t, yz @ n - r["h"]])

    out = {"phi": r["phi"], "outline": to_earth(P), "B": to_earth(np.array([r["y_B"], r["z_B"]]))[0]}
    out["wet"] = _clip_below(out["outline"])
    cg = stab["cg"]
    if cg.get("z_cfd") is not None:
        out["G"] = to_earth(np.array([cg["y_cfd"], cg["z_cfd"]]))[0]
        out["GZ"] = float(out["B"][0] - out["G"][0])
    return out


def plot_gz(stab: Dict[str, Any], hyd: dict, path: Path, show_deg: float = 30.0) -> Optional[str]:
    """Righting-arm curve with the heeled midship section beside it (PNG)."""
    gz = stab.get("gz") or {}
    if not gz.get("angles_deg"):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    use_gz = gz.get("uses") == "GZ"
    ang = np.asarray(gz["angles_deg"])
    arm = np.asarray(gz["GZ"] if use_gz else gz["KN"])
    show = float(min(show_deg, ang[-1]))
    hv = heeled_view(stab, show)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"width_ratios": [1.0, 1.55], "wspace": 0.22})
    if hv is not None:
        o, w = hv["outline"], hv["wet"]
        ax0.fill(o[:, 0], o[:, 1], color="#EEF1F5", ec=INK, lw=1.0, zorder=1)
        if len(w):
            ax0.fill(w[:, 0], w[:, 1], color=WATER, ec="none", zorder=2)
        span = float(np.ptp(o[:, 0]))
        ax0.axhline(0.0, color=NAVY, lw=1.2, zorder=3)
        ax0.text(o[:, 0].max() + 0.05 * span, 0.0, " WL", color=NAVY, va="center", fontsize=8)
        bx, bz = hv["B"]
        ax0.plot([bx], [bz], "o", color=NAVY, ms=6, zorder=5)
        ax0.annotate("B", (bx, bz), xytext=(7, -4), textcoords="offset points", color=NAVY, fontsize=9, fontweight="bold")
        ax0.plot([bx, bx], [bz, bz + 0.9 * span], color=NAVY, lw=0.8, ls="--", zorder=4)
        if "G" in hv:
            gx, gz_ = hv["G"]
            ax0.plot([gx], [gz_], "o", color=RED, ms=6, zorder=5)
            ax0.annotate("G", (gx, gz_), xytext=(-12, -4), textcoords="offset points", color=RED, fontsize=9, fontweight="bold")
            ax0.plot([gx, gx], [gz_ - 0.6 * span, gz_ + 0.2 * span], color=RED, lw=0.8, ls="--", zorder=4)
            ax0.plot([gx, bx], [gz_, gz_], color=INK, lw=2.0, zorder=6, solid_capstyle="butt")
            ax0.plot([bx], [gz_], marker="o", color=INK, ms=3, zorder=6)
            ax0.annotate("Z", (bx, gz_), xytext=(4, -11), textcoords="offset points", color=INK, fontsize=8)
        ax0.set_aspect("equal")
        ax0.set_title(f"Midship section heeled {hv['phi']:g}° (starboard down)" + (f": GZ = {1e3 * hv['GZ']:.1f} mm" if "GZ" in hv else ""),
                      color=NAVY, fontsize=10, loc="left")
        ax0.set_xlabel("horizontal [m]  (starboard →)")
        ax0.set_ylabel("height above the waterline [m]")
        for s in ("top", "right"):
            ax0.spines[s].set_visible(False)
    else:
        ax0.axis("off")
    ax1.plot(ang, arm, color=NAVY, lw=2.0, marker="o", ms=3.5, label="GZ" if use_gz else "KN (cross curve)")
    ax1.axhline(0.0, color=GREY, lw=0.8)
    st = stab["static"]
    if use_gz and st.get("GM_T") is not None:
        ax1.plot([0.0, 57.3], [0.0, st["GM_T"]], color=GREY, lw=1.0, ls="--", label=f"GM_T = {1e3 * st['GM_T']:.1f} mm at 1 rad")
        if ang[-1] >= 30.0 - 1e-9:
            a30 = (ang >= 0) & (ang <= 30.0 + 1e-9)
            ax1.fill_between(ang[a30], 0, arm[a30], color=WATER, alpha=0.5, lw=0, label="area to 30°")
        if ang[-1] >= 40.0 - 1e-9:
            a40 = (ang >= 30.0 - 1e-9) & (ang <= 40.0 + 1e-9)
            ax1.fill_between(ang[a40], 0, arm[a40], color="#F2D9B8", alpha=0.6, lw=0, label="area 30–40°")
    mx = gz.get("max") or {}
    if mx and not mx.get("at_end"):
        ax1.plot([mx["angle_deg"]], [mx["value"]], marker="^", color=RED, ms=8, ls="none", label=f"max {1e3 * mx['value']:.1f} mm at {mx['angle_deg']:.1f}°")
    elif mx:
        ax1.annotate(f"still rising at {mx['angle_deg']:.0f}°", (mx["angle_deg"], mx["value"]), xytext=(-8, -16), textcoords="offset points",
                     ha="right", fontsize=8, color=INK)
    if gz.get("deck_edge_immersion_deg") is not None:
        ax1.axvline(gz["deck_edge_immersion_deg"], color=AMBER, lw=1.0, ls=":", label=f"deck edge immersed {gz['deck_edge_immersion_deg']:.1f}°")
    if gz.get("vanishing_angle_deg") is not None:
        ax1.plot([gz["vanishing_angle_deg"]], [0.0], marker="x", color=RED, ms=8, ls="none", label=f"vanishing {gz['vanishing_angle_deg']:.1f}°")
    if hv is not None:
        ax1.axvline(hv["phi"], color=INK, lw=0.6, ls="-", alpha=0.35)
    trim_lbl = "free to trim" if not gz.get("fixed_trim", True) else "fixed trim"
    ax1.set_xlabel(f"heel φ [deg]  ({trim_lbl})")
    ax1.set_ylabel("righting arm GZ [m]" if use_gz else "KN [m]  (GZ = KN − KG·sin φ)")
    ax1.set_title("Righting-arm curve" if use_gz else "Cross curve KN (KG not given)", color=NAVY, fontsize=10, loc="left")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.5, frameon=False, loc="best")
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def _lwl(rows: List[Dict[str, float]]) -> float:
    return float(max((r.get("LWL") or 0.0) for r in rows) or 1.0)


def _disp_units(rows: List[Dict[str, float]]) -> Tuple[str, float, str, str, str]:
    """Scale-aware mass/immersion units: tonnes when max displacement >= 10,000 kg (10 t), else kg."""
    max_kg = max((float(r["DISP_t"]) * 1000.0 for r in rows), default=0.0)
    if max_kg >= 10_000.0:
        return "displacement [t]", 1.0, "TPC [t/cm]", "MCT 1 cm [t·m/cm]", "t/cm · t·m/cm"
    return "displacement [kg]", 1000.0, "TPC [kg/cm]", "MCT 1 cm [kg·m/cm]", "kg/cm · kg·m/cm"


def plot_curves(stab: Dict[str, Any], kg: Optional[float], path: Path) -> Optional[str]:
    """Hydrostatic curves against draught (PNG)."""
    rows = stab.get("curves") or []
    if len(rows) < 3:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = np.array([r["T"] for r in rows])
    T0 = next((r["T"] for r in rows if r.get("design")), None)
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 7.2), sharey=True, gridspec_kw={"hspace": 0.32, "wspace": 0.12})

    def panel(ax, series, xlabel, title):
        for key, lab, col, scale in series:
            ax.plot([r[key] * scale for r in rows], T, color=col, lw=1.8, label=lab)
        if T0 is not None:
            ax.axhline(T0, color=GREY, lw=0.8, ls="--")
        ax.set_xlabel(xlabel)
        ax.set_title(title, color=NAVY, fontsize=10, loc="left")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    disp_lab, disp_sc, tpc_lab, mct_lab, imm_xlab = _disp_units(rows)
    panel(axs[0, 0], [("DISP_t", disp_lab, NAVY, disp_sc)], disp_lab, "Displacement")
    panel(axs[0, 1], [("KB", "KB", NAVY, 1.0), ("KMT", "KM_T", RED, 1.0)], "height above the keel [m]", "Centre of buoyancy and transverse metacentre")
    if kg is not None:
        axs[0, 1].axvline(kg, color=AMBER, lw=1.2, ls=":", label=f"KG = {kg:g} m")
        axs[0, 1].legend(fontsize=8, frameon=False)
    panel(axs[1, 0], [("LCB", "LCB", NAVY, 1.0), ("LCF", "LCF", RED, 1.0)], "from midship, + forward [m]", "Longitudinal centres")
    lx = [r[k] for r in rows for k in ("LCB", "LCF")]
    half = max(0.5 * (max(lx) - min(lx)), 0.002 * _lwl(rows))           # at least ±0.2 % L: mesh noise stays flat
    mid = 0.5 * (max(lx) + min(lx))
    axs[1, 0].set_xlim(mid - 1.15 * half, mid + 1.15 * half)
    panel(axs[1, 1], [("TPC", tpc_lab, NAVY, disp_sc), ("MCT1cm", mct_lab, RED, disp_sc)], imm_xlab, "Immersion and trimming moment")
    for ax in axs[:, 0]:
        ax.set_ylabel("draught T [m]")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def figures(stab: Dict[str, Any], hyd: dict, out_dir: Path) -> Dict[str, str]:
    out = {}
    p = plot_gz(stab, hyd, Path(out_dir) / "stability_gz.png")
    if p:
        out["gz"] = p
    p = plot_curves(stab, stab["cg"].get("kg"), Path(out_dir) / "hydrostatic_curves.png")
    if p:
        out["curves"] = p
    return out


# --------------------------------------------------------------------------------------
# interactive versions (HTML report)
# --------------------------------------------------------------------------------------
def _r(a, nd: int = 5) -> list:
    out = []
    for x in np.asarray(a, dtype=float).ravel().tolist():
        out.append(None if not math.isfinite(x) else float(f"{x:.{nd}g}"))
    return out


def plotly_gz(stab: Dict[str, Any], layout) -> Optional[dict]:
    """GZ curve and the heeled section side by side, with a heel slider moving both."""
    gz = stab.get("gz") or {}
    if not gz.get("angles_deg") or not gz.get("midship_section"):
        return None
    use_gz = gz.get("uses") == "GZ"
    ang = list(gz["angles_deg"])
    arm = list(gz["GZ"] if use_gz else gz["KN"])
    views = [heeled_view(stab, a) for a in ang]
    if any(v is None for v in views):
        return None
    i0 = int(np.argmin(np.abs(np.asarray(ang) - 30.0)))
    lab = "GZ" if use_gz else "KN"

    def section_traces(v):
        o = np.vstack([v["outline"], v["outline"][:1]])
        w = np.vstack([v["wet"], v["wet"][:1]]) if len(v["wet"]) else np.zeros((0, 2))
        span = float(np.ptp(v["outline"][:, 0]))
        tr = [{"x": _r(o[:, 0]), "y": _r(o[:, 1])}, {"x": _r(w[:, 0]), "y": _r(w[:, 1])},
              {"x": _r([o[:, 0].min() - 0.15 * span, o[:, 0].max() + 0.15 * span]), "y": [0.0, 0.0]},
              {"x": _r([v["B"][0]]), "y": _r([v["B"][1]])}]
        if "G" in v:
            tr.append({"x": _r([v["G"][0]]), "y": _r([v["G"][1]])})
            tr.append({"x": _r([v["G"][0], v["B"][0]]), "y": _r([v["G"][1], v["G"][1]])})
        return tr

    first = section_traces(views[i0])
    data = [
        {"type": "scatter", "mode": "lines", "name": "midship section", "x": first[0]["x"], "y": first[0]["y"], "fill": "toself",
         "fillcolor": "#EEF1F5", "line": {"color": INK, "width": 1.2}, "hoverinfo": "skip", "xaxis": "x", "yaxis": "y"},
        {"type": "scatter", "mode": "lines", "name": "submerged", "x": first[1]["x"], "y": first[1]["y"], "fill": "toself",
         "fillcolor": WATER, "line": {"width": 0}, "hoverinfo": "skip", "xaxis": "x", "yaxis": "y"},
        {"type": "scatter", "mode": "lines", "name": "waterline", "x": first[2]["x"], "y": first[2]["y"], "line": {"color": NAVY, "width": 1.6},
         "hoverinfo": "skip", "xaxis": "x", "yaxis": "y"},
        {"type": "scatter", "mode": "markers+text", "name": "B (centre of buoyancy)", "x": first[3]["x"], "y": first[3]["y"], "text": ["B"],
         "textposition": "bottom right", "marker": {"color": NAVY, "size": 9}, "hovertemplate": "B<br>%{x:.4f}, %{y:.4f} m<extra></extra>",
         "xaxis": "x", "yaxis": "y"},
    ]
    n_sec = 4
    if len(first) > 4:
        data += [{"type": "scatter", "mode": "markers+text", "name": "G (centre of gravity)", "x": first[4]["x"], "y": first[4]["y"], "text": ["G"],
                  "textposition": "top left", "marker": {"color": RED, "size": 9}, "hovertemplate": "G<br>%{x:.4f}, %{y:.4f} m<extra></extra>",
                  "xaxis": "x", "yaxis": "y"},
                 {"type": "scatter", "mode": "lines", "name": "GZ arm", "x": first[5]["x"], "y": first[5]["y"], "line": {"color": INK, "width": 2.4},
                  "hoverinfo": "skip", "xaxis": "x", "yaxis": "y"}]
        n_sec = 6
    data.append({"type": "scatter", "mode": "lines+markers", "name": f"{lab} curve", "x": _r(ang), "y": _r(arm), "line": {"color": NAVY, "width": 2.2},
                 "marker": {"size": 5}, "hovertemplate": f"heel %{{x:g}}°<br>{lab} %{{y:.4f}} m<extra></extra>", "xaxis": "x2", "yaxis": "y2"})
    st = stab["static"]
    if use_gz and st.get("GM_T") is not None:
        data.append({"type": "scatter", "mode": "lines", "name": "GM_T at 1 rad", "x": [0.0, 57.3], "y": _r([0.0, st["GM_T"]]),
                     "line": {"color": GREY, "width": 1, "dash": "dash"}, "hoverinfo": "skip", "xaxis": "x2", "yaxis": "y2"})
    data.append({"type": "scatter", "mode": "markers", "name": "current heel", "x": [ang[i0]], "y": _r([arm[i0]]),
                 "marker": {"color": RED, "size": 12, "symbol": "circle-open", "line": {"width": 2.5}}, "hoverinfo": "skip",
                 "xaxis": "x2", "yaxis": "y2", "showlegend": False})
    i_marker = len(data) - 1
    steps = []
    for a, v, g_ in zip(ang, views, arm):
        tr = section_traces(v)
        xs = [t_["x"] for t_ in tr[:n_sec]] + [[a]]
        ys = [t_["y"] for t_ in tr[:n_sec]] + [_r([g_])]
        steps.append({"label": f"{a:g}°", "method": "restyle", "args": [{"x": xs, "y": ys}, list(range(n_sec)) + [i_marker]]})
    allx = np.concatenate([v["outline"][:, 0] for v in views])
    ally = np.concatenate([v["outline"][:, 1] for v in views])
    pad = 0.08 * float(np.ptp(allx))
    lay = layout("Righting-arm curve with the heeled midship section" if use_gz else "Cross curve KN with the heeled midship section",
                 "horizontal [m] (starboard →)", "height above the waterline [m]", 520, hovermode="closest",
                 legend={"orientation": "h", "y": -0.32, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    lay["xaxis"].update({"domain": [0.0, 0.40], "range": [float(allx.min() - pad), float(allx.max() + pad)]})
    lay["yaxis"].update({"scaleanchor": "x", "scaleratio": 1, "range": [float(ally.min() - pad), float(ally.max() + pad)]})
    trim_lbl = "free to trim" if not gz.get("fixed_trim", True) else "fixed trim"
    lay["xaxis2"] = {"domain": [0.50, 1.0], "anchor": "y2", "title": {"text": f"heel φ [deg] ({trim_lbl})"}, "gridcolor": "#E5E7EB", "zerolinecolor": "#D1D5DB"}
    lay["yaxis2"] = {"anchor": "x2", "title": {"text": f"{lab} [m]"}, "gridcolor": "#E5E7EB", "zerolinecolor": "#9CA3AF"}
    lay["sliders"] = [{"active": i0, "currentvalue": {"prefix": "heel "}, "pad": {"t": 50}, "steps": steps}]
    lay["showlegend"] = False                         # B and G carry their labels; a legend would sit on the slider
    if use_gz and st.get("GM_T") is not None:
        lay["annotations"] = [{"xref": "x2", "yref": "y2", "x": 57.3, "y": st["GM_T"], "text": f"GM_T = {1e3 * st['GM_T']:.1f} mm at 1 rad",
                               "showarrow": False, "xanchor": "left", "yanchor": "middle", "font": {"size": 11, "color": GREY}}]
    cap = (f"Move the slider to heel the hull: the left panel shows the midship section with the water level, the centre of buoyancy B"
           + (" and the centre of gravity G; the horizontal distance between them is the righting arm GZ." if use_gz else
              "; set stability.kg for G and the righting arm GZ."))
    return {"id": "fig_stability_gz", "key": "stability_gz", "title": "Righting-arm curve", "data": data, "layout": lay, "caption": cap}


def plotly_curves(stab: Dict[str, Any], layout) -> Optional[dict]:
    rows = stab.get("curves") or []
    if len(rows) < 3:
        return None
    T = [r["T"] for r in rows]
    disp_lab, disp_sc, tpc_lab, mct_lab, imm_xlab = _disp_units(rows)
    series = [("DISP_t", disp_lab, disp_sc, "x", NAVY), ("KB", "KB [m]", 1.0, "x2", NAVY), ("KMT", "KM_T [m]", 1.0, "x2", RED),
              ("LCB", "LCB [m, + fwd]", 1.0, "x3", NAVY), ("LCF", "LCF [m, + fwd]", 1.0, "x3", RED),
              ("TPC", tpc_lab, disp_sc, "x4", NAVY), ("MCT1cm", mct_lab, disp_sc, "x4", RED)]
    data = []
    for key, lab, sc, xa, col in series:
        data.append({"type": "scatter", "mode": "lines+markers", "name": lab, "x": _r([r[key] * sc for r in rows]), "y": _r(T),
                     "line": {"color": col, "width": 1.8}, "marker": {"size": 4}, "xaxis": xa, "yaxis": "y",
                     "hovertemplate": f"T %{{y:.4f}} m<br>{lab} %{{x:.5g}}<extra></extra>"})
    lay = layout("Hydrostatic curves", disp_lab, "draught T [m]", 480, hovermode="closest",
                 legend={"orientation": "h", "y": -0.2, "x": 0.0, "xanchor": "left", "yanchor": "top"})
    lay["xaxis"]["domain"] = [0.0, 0.22]
    for i, (dom, title) in enumerate((([0.26, 0.48], "KB, KM_T [m]"), ([0.52, 0.74], "LCB, LCF [m]"), ([0.78, 1.0], f"TPC, MCT [{imm_xlab}]")), start=2):
        lay[f"xaxis{i}"] = {"domain": dom, "anchor": "y", "title": {"text": title}, "gridcolor": "#E5E7EB", "zerolinecolor": "#D1D5DB"}
    lx = [r[k] for r in rows for k in ("LCB", "LCF")]
    half = max(0.5 * (max(lx) - min(lx)), 0.002 * _lwl(rows))           # at least ±0.2 % L: mesh noise stays flat
    mid = 0.5 * (max(lx) + min(lx))
    lay["xaxis3"]["range"] = [mid - 1.15 * half, mid + 1.15 * half]
    T0 = next((r["T"] for r in rows if r.get("design")), None)
    if T0 is not None:
        lay["shapes"] = [{"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": T0, "y1": T0,
                          "line": {"color": GREY, "width": 1, "dash": "dash"}}]
    return {"id": "fig_hydrostatic_curves", "key": "hydrostatic_curves", "title": "Hydrostatic curves", "data": data, "layout": lay,
            "caption": "Hover for the values at each draught; the dashed line is the design draught."}
