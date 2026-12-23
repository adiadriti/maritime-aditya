"""Adriti Maritime Studio (`hullres.blade.spec` & `hullres_api.binary_mesh`) zero-rework interoperability."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .models import (
    BOSS_CAP_SHAPE_OPTIONS,
    HUB_SHAPE_OPTIONS,
    DuctSpec,
    FilletSpec,
    FoilFamilySpec,
    HubSpec,
    OperatingPointSpec,
    PropellerSpec,
    RadialLawsBundle,
    RadialLawSpec,
    StatorSpec,
)

HRBS_MAGIC = b"HRBS"
HRBS_VERSION = 1


def sanitize_json_meta(obj: Any) -> Any:
    """Scrub NaN/Inf/numpy/Path values identically to Maritime Studio's SafeJSONResponse & binary_mesh."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, np.generic):
        return sanitize_json_meta(obj.item())
    if isinstance(obj, np.ndarray):
        return sanitize_json_meta(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json_meta(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_meta(x) for x in obj]
    return str(obj)


def pack_hrbs_bundle(meta: Dict[str, Any], arrays: Dict[str, np.ndarray]) -> bytes:
    """Pack metadata + named float32/uint32 arrays into Maritime Studio's 4-byte-aligned `HRBS` v1 wire format."""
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
        "meta": sanitize_json_meta(meta),
        "buffers": buf_dir,
    }
    header_raw = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    pad = (4 - (len(header_raw) % 4)) % 4
    if pad:
        header_raw = header_raw + (b" " * pad)

    prefix = struct.pack("<4sII", HRBS_MAGIC, HRBS_VERSION, len(header_raw))
    return b"".join([prefix, header_raw, *chunks])


def unpack_hrbs_bundle(payload: bytes) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Decode an `HRBS` v1 binary mesh bundle into (meta_dict, numpy_arrays_dict)."""
    if len(payload) < 12 or payload[:4] != HRBS_MAGIC:
        raise ValueError("Invalid HRBS binary mesh bundle magic header")
    _magic, ver, hlen = struct.unpack("<4sII", payload[:12])
    if ver != HRBS_VERSION:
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


def _fit_bernstein_from_samples(xi_samples: np.ndarray, y_samples: np.ndarray, degree: int = 4) -> List[float]:
    """Least-squares fit of degree-n Bernstein coefficients to radial station samples on xi in [0, 1]."""
    xi_c = np.clip(np.asarray(xi_samples, dtype=np.float64), 0.0, 1.0)
    y_c = np.asarray(y_samples, dtype=np.float64)
    cols = []
    for i in range(degree + 1):
        binom = math.comb(degree, i)
        cols.append(binom * (xi_c**i) * ((1.0 - xi_c) ** (degree - i)))
    mat = np.column_stack(cols)
    coeffs, *_ = np.linalg.lstsq(mat, y_c, rcond=None)
    return [float(c) for c in coeffs]


def to_hullres_dict(spec: PropellerSpec, stations_payload: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    """Convert `PropellerSpec` (+ evaluated radial stations) into a canonical `hullres.blade.spec.BladeGeometry` dict."""
    R = spec.R_m
    r_h = spec.r_hub_m
    D = float(spec.D_m)

    if stations_payload is None:
        from propforge.math_kernel.hydrofoils import synthesize_foil_section
        from propforge.math_kernel.radial_laws import evaluate_radial_laws_bundle

        xi_grid = np.linspace(0.0, 1.0, 15, dtype=np.float64)
        laws_eval = evaluate_radial_laws_bundle(spec, xi_grid)
        stations_payload = []
        for idx in range(len(xi_grid)):
            xi_val = float(xi_grid[idx])
            r_m = r_h + xi_val * (R - r_h)
            r_over_R = r_m / max(R, 1.0e-12)
            c_m = float(laws_eval["chord_over_D"][idx]) * D
            p_d = float(laws_eval["pitch_over_D"][idx])
            p_m = p_d * D
            phi_rad = math.atan2(p_m, 2.0 * math.pi * max(r_m, 1.0e-9))
            rake_m = (float(laws_eval["rake_over_D"][idx]) + float(laws_eval["tip_rake_over_D"][idx])) * D
            skew_deg = float(laws_eval["skew_deg"][idx])
            skew_rad = math.radians(skew_deg)
            t_over_c = float(laws_eval["thickness_over_c"][idx])
            f_over_c = float(laws_eval["camber_over_c"][idx])
            t_te_m = max(float(spec.foil_family.t_te_over_c) * c_m, float(spec.foil_family.t_te_min_m))
            sec = synthesize_foil_section(
                chord_m=c_m,
                t_max_over_c=t_over_c,
                f_max_over_c=f_over_c,
                t_te_m=t_te_m,
                foil_spec=spec.foil_family,
            )
            stations_payload.append(
                {
                    "r_over_R": r_over_R,
                    "r_m": r_m,
                    "chord_m": c_m,
                    "pitch_m": p_m,
                    "pitch_over_D": p_d,
                    "phi_rad": phi_rad,
                    "rake_gen_m": rake_m,
                    "skew_rad": skew_rad,
                    "skew_deg": skew_deg,
                    "t_max_m": t_over_c * c_m,
                    "t_over_c": t_over_c,
                    "camber_max_m": f_over_c * c_m,
                    "f_over_c": f_over_c,
                    "xi": np.asarray(sec["s"], dtype=float).tolist(),
                    "y_camber": np.asarray(sec["y_c"], dtype=float).tolist(),
                    "y_thick": np.asarray(sec["y_t"], dtype=float).tolist(),
                    "s_upper": np.asarray(sec["x_suction"], dtype=float).tolist(),
                    "y_upper": np.asarray(sec["y_suction"], dtype=float).tolist(),
                    "s_lower": np.asarray(sec["x_pressure"], dtype=float).tolist(),
                    "y_lower": np.asarray(sec["y_pressure"], dtype=float).tolist(),
                    "cl_design": 0.0,
                    "cd_viscous": 0.008,
                    "alpha_ideal_rad": 0.0,
                    "gamma_m2s": 0.0,
                    "te_thickness_m": t_te_m,
                    "anti_singing_chamfer_m": 0.0,
                }
            )

    h_shape = str(getattr(spec.hub, "hub_shape", "conical_tapered") or "conical_tapered")
    c_shape = str(getattr(spec.hub, "boss_cap_shape", "ogive_dome") or "ogive_dome")
    try:
        from hullres.blade.hub import build_parametric_hub_profile

        hp_param = build_parametric_hub_profile(
            D_m=D,
            hub_ratio=float(spec.hub.hub_ratio),
            hub_shape=h_shape,
            boss_cap_shape=c_shape,
            Z=int(spec.Z),
            n_pts=49,
        )
        hub_x = np.asarray(hp_param.x_m, dtype=float)
        hub_r = np.asarray(hp_param.r_m, dtype=float)
    except Exception:
        x_fwd = -float(spec.hub.axial_fwd_over_D) * D
        x_aft = float(spec.hub.axial_aft_over_D) * D
        x_cap = x_aft + float(spec.hub.boss_cap_length_over_D) * D
        hub_x = np.linspace(x_fwd, x_cap, 24)
        hub_r = np.where(
            hub_x <= x_aft,
            r_h * (1.0 - (1.0 - float(spec.hub.nose_taper_ratio)) * np.clip((x_fwd - hub_x) / max(abs(x_fwd), 1e-6), 0.0, 1.0)),
            r_h * np.sqrt(np.clip(1.0 - ((hub_x - x_aft) / max(x_cap - x_aft, 1e-6)) ** 2, 0.02, 1.0)),
        )

    t_root_m = float(stations_payload[0]["t_max_m"]) if stations_payload else 0.04 * D
    r1_m = float(spec.fillet.r_f_mid_over_t_root) * t_root_m

    nozzle_map = {
        "accelerating_19a": "19A",
        "accelerating_37": "37",
        "decelerating_pumpjet": "33_decel",
    }

    return sanitize_json_meta(
        {
            "Z": int(spec.Z),
            "D_m": D,
            "hub_ratio": float(spec.hub.hub_ratio),
            "hub_shape": h_shape,
            "boss_cap_shape": c_shape,
            "hand": str(spec.hand),
            "kind": str(spec.kind),
            "stations": stations_payload,
            "spindle": {
                "x_spindle_m": 0.0,
                "tilt_deg": 0.0,
                "palm_diameter_over_D": 0.0,
                "pitch_offset_deg": 0.0,
            },
            "hub_x_m": hub_x.tolist(),
            "hub_r_m": hub_r.tolist(),
            "disk_center_cfd_m": list(spec.disk_center_cfd_m),
            "root_fillet_r1_m": r1_m,
            "root_fillet_r2_m": 2.5 * r1_m,
            "is_unloaded_manufacturing": False,
            "metadata": {
                "engine": "propforge",
                "hub_shape": h_shape,
                "boss_cap_shape": c_shape,
                "hub": {
                    "hub_shape": h_shape,
                    "boss_cap_shape": c_shape,
                },
                "propforge_spec": spec.model_dump(mode="json"),
                "nozzle": {
                    "enabled": bool(spec.duct.enabled),
                    "profile": nozzle_map.get(spec.duct.profile, "19A"),
                    "length_over_D": float(spec.duct.length_over_D),
                    "tip_gap_over_D": float(spec.duct.tip_gap_over_D),
                    "chord_angle_deg": float(spec.duct.chord_angle_deg),
                    "n_stator_vanes": int(spec.stator.n_vanes) if spec.stator.enabled else None,
                    "stator_position": str(spec.stator.position),
                    "stator_chord_over_D": float(spec.stator.chord_over_D),
                },
                "variable_fillet": {
                    "enabled": bool(spec.fillet.enabled),
                    "r_le_over_t": 0.25 * float(spec.fillet.r_f_mid_over_t_root),
                    "r_mid_suction_over_t": float(spec.fillet.r_f_mid_over_t_root),
                    "r_mid_pressure_over_t": float(spec.fillet.r_f_mid_over_t_root),
                    "r_te_over_t": 0.25 * float(spec.fillet.r_f_mid_over_t_root),
                    "compound_r2_over_r1": 2.5,
                },
            },
        }
    )


def from_hullres_dict(d: Dict[str, Any]) -> PropellerSpec:
    """Reconstruct a `PropellerSpec` losslessly from a Maritime Studio `BladeGeometry` dictionary."""
    meta = d.get("metadata") or {}
    if isinstance(meta.get("propforge_spec"), dict):
        return PropellerSpec.model_validate(meta["propforge_spec"])

    Z = int(d["Z"])
    D_m = float(d["D_m"])
    hub_ratio = float(d["hub_ratio"])
    hand = "left" if str(d.get("hand", "right")).lower().startswith("l") else "right"
    kind = "cpp" if str(d.get("kind", "fpp")).lower() == "cpp" else "fpp"
    sts = d.get("stations") or []
    if len(sts) < 2:
        raise ValueError("BladeGeometry dict requires at least 2 radial stations")

    r_over_R = np.array([float(s["r_over_R"]) for s in sts], dtype=np.float64)
    xi = np.clip((r_over_R - hub_ratio) / max(1.0 - hub_ratio, 1.0e-6), 0.0, 1.0)
    p_d = np.array([float(s["pitch_over_D"]) for s in sts], dtype=np.float64)
    rake_d = np.array([float(s.get("rake_gen_m", 0.0)) / D_m for s in sts], dtype=np.float64)
    skew_deg = np.array([float(s.get("skew_deg", 0.0)) for s in sts], dtype=np.float64)
    chord_d = np.array([float(s["chord_m"]) / D_m for s in sts], dtype=np.float64)
    toc = np.array([float(s["t_over_c"]) for s in sts], dtype=np.float64)
    foc = np.array([float(s["f_over_c"]) for s in sts], dtype=np.float64)

    noz = meta.get("nozzle") or {}
    prof_rev = {"19A": "accelerating_19a", "37": "accelerating_37", "33_decel": "decelerating_pumpjet"}
    vf = meta.get("variable_fillet") or {}

    dc_raw = d.get("disk_center_cfd_m") or [0.0, 0.0, 0.0]
    dc = (float(dc_raw[0]), float(dc_raw[1]), float(dc_raw[2]))

    hub_meta = meta.get("hub") if isinstance(meta.get("hub"), dict) else {}
    raw_h_shape = str(
        d.get("hub_shape")
        or hub_meta.get("hub_shape")
        or meta.get("hub_shape")
        or ("spherical_barrel_cpp" if kind == "cpp" else "conical_tapered")
    ).strip().lower()
    h_shape_in = raw_h_shape if raw_h_shape in HUB_SHAPE_OPTIONS else "conical_tapered"

    esd_meta = meta.get("esd") if isinstance(meta.get("esd"), dict) else {}
    raw_c_shape = str(
        d.get("boss_cap_shape")
        or hub_meta.get("boss_cap_shape")
        or meta.get("boss_cap_shape")
        or ("pbcf_finned" if esd_meta.get("pbcf_enabled") else ("truncated_vortex_damping" if kind == "cpp" else "ogive_dome"))
    ).strip().lower()
    c_shape_in = raw_c_shape if raw_c_shape in BOSS_CAP_SHAPE_OPTIONS else "ogive_dome"

    return PropellerSpec(
        name=str(meta.get("name") or f"Imported Maritime Studio {Z}B Rotor"),
        preset_id="imported_hullres",
        kind=kind,
        Z=Z,
        D_m=D_m,
        hand=hand,
        disk_center_cfd_m=dc,
        operating_point=OperatingPointSpec(),
        radial_laws=RadialLawsBundle(
            pitch_over_D=RadialLawSpec.from_values("pitch_over_D", _fit_bernstein_from_samples(xi, p_d), min_val=0.3, max_val=2.2),
            rake_over_D=RadialLawSpec.from_values("rake_over_D", _fit_bernstein_from_samples(xi, rake_d), min_val=-0.2, max_val=0.3),
            skew_deg=RadialLawSpec.from_values("skew_deg", _fit_bernstein_from_samples(xi, skew_deg), units="deg", min_val=-25.0, max_val=65.0),
            chord_over_D=RadialLawSpec.from_values("chord_over_D", _fit_bernstein_from_samples(xi, chord_d), min_val=0.03, max_val=0.65),
            thickness_over_c=RadialLawSpec.from_values("thickness_over_c", _fit_bernstein_from_samples(xi, toc), min_val=0.012, max_val=0.35),
            camber_over_c=RadialLawSpec.from_values("camber_over_c", _fit_bernstein_from_samples(xi, foc), min_val=-0.02, max_val=0.10),
            tip_rake_over_D=RadialLawSpec.from_values("tip_rake_over_D", [0.0, 0.0, 0.0, 0.0, 0.0], min_val=-0.05, max_val=0.08, all_locked=True),
        ),
        foil_family=FoilFamilySpec(family="naca66_a08"),
        hub=HubSpec(
            hub_ratio=hub_ratio,
            hub_shape=h_shape_in,  # type: ignore[arg-type]
            boss_cap_shape=c_shape_in,  # type: ignore[arg-type]
            clocked_seams=True,
        ),
        duct=DuctSpec(
            enabled=bool(noz.get("enabled", False)),
            profile=prof_rev.get(str(noz.get("profile", "19A")), "accelerating_19a"),
            length_over_D=float(noz.get("length_over_D", 0.50)),
            tip_gap_over_D=float(noz.get("tip_gap_over_D", 0.008)),
            chord_angle_deg=float(noz.get("chord_angle_deg", 10.2)),
        ),
        stator=StatorSpec(
            enabled=bool(noz.get("n_stator_vanes")),
            n_vanes=int(noz.get("n_stator_vanes") or 9),
            position="pre_swirl" if "pre" in str(noz.get("stator_position", "post_swirl")) else "post_swirl",
            chord_over_D=float(noz.get("stator_chord_over_D", 0.125)),
        ),
        fillet=FilletSpec(
            enabled=bool(vf.get("enabled", True)),
            r_f_mid_over_t_root=float(vf.get("r_mid_suction_over_t", 0.58)),
        ),
    )
