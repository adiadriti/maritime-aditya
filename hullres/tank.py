"""
tank.py — the inputs of a tow-tank run, in the one form the rest of the pipeline reads.

* Water properties by type (fresh, sea) and temperature, from the ITTC tables, or a table of your own.
* The scale ratio λ between the ship and the model that is run: the hull is read at 1/λ of its size, a speed may be
  given at ship scale (Froude similarity: V_model = V_ship / √λ), and the post stage extrapolates to the ship with the
  same λ (ITTC-78).
* The half or full domain chosen from the hull itself ("auto"): a half domain only for a hull that is symmetric about
  its centre plane, upright and without drift.
* The Froude-number limit of a displacement-speed run.

Every rule here is relative to the hull and the run at hand; nothing is tuned to a particular hull.

Water: ITTC Recommended Procedure 7.5-02-01-03, revision 02 (2011), "Fresh Water and Seawater Properties", Appendix A
(fresh water) and Appendix B (standard seawater, absolute salinity 35.16504 g/kg), at 0.101325 MPa. The rows below are
those appendices at whole degrees and at 0.1 °C (density in kg/m³, kinematic viscosity in m²/s); between them the
properties are interpolated linearly, which reproduces the appendices' 0.1 °C rows to about 1e-5. The dynamic viscosity
is μ = ρ ν.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SOURCE = "ITTC 7.5-02-01-03 rev. 02 (2011)"
SEA_SALINITY = 35.16504          # g/kg, the standard seawater of the tables
FROUDE_LIMIT = 0.4               # length Froude number above which a displacement-speed set-up loses validity

Row = Tuple[float, float, float]  # (temperature °C, density kg/m³, kinematic viscosity m²/s)

FRESH: Tuple[Row, ...] = (
    (0.1, 999.8498, 1.7858e-06), (1, 999.9018, 1.7312e-06), (2, 999.943, 1.6736e-06),
    (3, 999.9672, 1.6191e-06), (4, 999.9749, 1.5673e-06), (5, 999.9666, 1.5182e-06),
    (6, 999.9429, 1.4716e-06), (7, 999.9043, 1.4272e-06), (8, 999.851, 1.3849e-06),
    (9, 999.7836, 1.3447e-06), (10, 999.7025, 1.3063e-06), (11, 999.6079, 1.2697e-06),
    (12, 999.5004, 1.2347e-06), (13, 999.3801, 1.2012e-06), (14, 999.2474, 1.1692e-06),
    (15, 999.1026, 1.1386e-06), (16, 998.9461, 1.1093e-06), (17, 998.778, 1.0811e-06),
    (18, 998.5986, 1.0542e-06), (19, 998.4083, 1.0283e-06), (20, 998.2072, 1.0034e-06),
    (21, 997.9955, 9.795e-07), (22, 997.7735, 9.5653e-07), (23, 997.5414, 9.3442e-07),
    (24, 997.2994, 9.1315e-07), (25, 997.0476, 8.9266e-07), (26, 996.7864, 8.7291e-07),
    (27, 996.5158, 8.5388e-07), (28, 996.236, 8.3552e-07), (29, 995.9471, 8.1781e-07),
    (30, 995.6495, 8.0071e-07), (31, 995.3431, 7.8419e-07), (32, 995.0281, 7.6823e-07),
    (33, 994.7048, 7.528e-07), (34, 994.3731, 7.3788e-07), (35, 994.0333, 7.2344e-07),
    (36, 993.6855, 7.0947e-07), (37, 993.3298, 6.9595e-07), (38, 992.9663, 6.8285e-07),
    (39, 992.5951, 6.7015e-07), (40, 992.2164, 6.5785e-07), (41, 991.8302, 6.4592e-07),
    (42, 991.4366, 6.3435e-07), (43, 991.0358, 6.2313e-07), (44, 990.6279, 6.1223e-07),
    (45, 990.2129, 6.0166e-07), (46, 989.7909, 5.9139e-07), (47, 989.3621, 5.8141e-07),
    (48, 988.9264, 5.7172e-07), (49, 988.4841, 5.6229e-07), (50, 988.0351, 5.5313e-07),
)
SEA: Tuple[Row, ...] = (
    (0.1, 1028.1499, 1.848e-06), (1, 1028.0941, 1.7926e-06), (2, 1028.0197, 1.7341e-06),
    (3, 1027.9327, 1.6787e-06), (4, 1027.8336, 1.6262e-06), (5, 1027.7225, 1.5762e-06),
    (6, 1027.6, 1.5288e-06), (7, 1027.4662, 1.4836e-06), (8, 1027.3214, 1.4406e-06),
    (9, 1027.1659, 1.3995e-06), (10, 1027.0, 1.3604e-06), (11, 1026.8238, 1.323e-06),
    (12, 1026.6376, 1.2873e-06), (13, 1026.4416, 1.2532e-06), (14, 1026.236, 1.2205e-06),
    (15, 1026.021, 1.1892e-06), (16, 1025.7967, 1.1592e-06), (17, 1025.5633, 1.1304e-06),
    (18, 1025.321, 1.1028e-06), (19, 1025.07, 1.0763e-06), (20, 1024.8103, 1.0508e-06),
    (21, 1024.5421, 1.0263e-06), (22, 1024.2656, 1.0027e-06), (23, 1023.9808, 9.8002e-07),
    (24, 1023.6881, 9.5818e-07), (25, 1023.3873, 9.3713e-07), (26, 1023.0788, 9.1683e-07),
    (27, 1022.7626, 8.9726e-07), (28, 1022.4389, 8.7837e-07), (29, 1022.1078, 8.6014e-07),
    (30, 1021.7694, 8.4253e-07), (31, 1021.4238, 8.2551e-07), (32, 1021.0712, 8.0906e-07),
    (33, 1020.7118, 7.9314e-07), (34, 1020.3456, 7.7775e-07), (35, 1019.9727, 7.6285e-07),
    (36, 1019.5934, 7.4842e-07), (37, 1019.2078, 7.3444e-07), (38, 1018.8159, 7.2089e-07),
    (39, 1018.418, 7.0776e-07), (40, 1018.0142, 6.9503e-07), (41, 1017.6046, 6.8268e-07),
    (42, 1017.1894, 6.707e-07), (43, 1016.7687, 6.5906e-07), (44, 1016.3427, 6.4776e-07),
    (45, 1015.9115, 6.3679e-07), (46, 1015.4753, 6.2613e-07), (47, 1015.0343, 6.1577e-07),
    (48, 1014.5886, 6.0569e-07), (49, 1014.1384, 5.959e-07), (50, 1013.6839, 5.8637e-07),
)
TABLES: Dict[str, Tuple[Row, ...]] = {"fresh": FRESH, "sea": SEA}
WATER_TYPES = ("fresh", "sea", "own")
WATER_NAMES = {"fresh": "fresh water", "sea": "sea water", "own": "own values"}


# --------------------------------------------------------------------------------------------------------- water
def properties(water_type: str = "fresh", temperature_c: float = 15.0, table: Optional[Sequence[Row]] = None) -> Dict[str, Any]:
    """Density, kinematic and dynamic viscosity of fresh or sea water at a temperature, from the ITTC table (or the
    ``table`` given: rows of temperature, density, kinematic viscosity, in ascending temperature)."""
    wt = str(water_type).lower()
    if table is None:
        if wt not in TABLES:
            raise ValueError(f"water type {water_type!r}: use fresh or sea (or own values)")
        rows, source = TABLES[wt], SOURCE
    else:
        rows, source = sorted((float(a), float(b), float(c)) for a, b, c in table), "table of your own"
    if len(rows) < 2:
        raise ValueError("a water table needs at least two temperatures")
    t = float(temperature_c)
    lo, hi = rows[0][0], rows[-1][0]
    if not lo - 1e-9 <= t <= hi + 1e-9:
        raise ValueError(f"water temperature {t:g} °C is outside the table ({lo:g} to {hi:g} °C)")
    for (t0, r0, n0), (t1, r1, n1) in zip(rows, rows[1:]):
        if t <= t1 + 1e-12:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            rho, nu = r0 + f * (r1 - r0), n0 + f * (n1 - n0)
            break
    return {"type": wt, "temperature_c": t, "density": rho, "kinematic_viscosity": nu, "viscosity": rho * nu, "source": source}


def read_table_csv(path: str | Path) -> List[Row]:
    """A water table from a CSV file with a header: temperature (°C), density (kg/m³) and either the kinematic
    viscosity (m²/s, column 'kinematic_viscosity' or 'nu') or the dynamic one (Pa s, 'viscosity' or 'mu')."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}

        def col(*names):
            for n in names:
                for k, c in cols.items():
                    if k == n or k.startswith(n + " ") or k.startswith(n + "("):
                        return c
            return None
        c_t, c_r = col("temperature", "temperature_c", "t"), col("density", "rho")
        c_nu, c_mu = col("kinematic_viscosity", "nu"), col("viscosity", "mu", "dynamic_viscosity")
        if not c_t or not c_r or not (c_nu or c_mu):
            raise ValueError("the water table needs the columns temperature, density and kinematic_viscosity (or viscosity)")
        rows = []
        for rec in reader:
            if not (rec.get(c_t) or "").strip():
                continue
            t, rho = float(rec[c_t]), float(rec[c_r])
            nu = float(rec[c_nu]) if c_nu else float(rec[c_mu]) / rho
            rows.append((t, rho, nu))
    rows.sort()
    if len(rows) < 2 or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("the water table needs at least two distinct temperatures")
    if not all(500.0 < r[1] < 2000.0 and 1e-8 < r[2] < 1e-4 for r in rows):
        raise ValueError("the water table holds values that are not a liquid's density (kg/m³) and kinematic viscosity (m²/s)")
    return rows


def write_table_csv(rows: Sequence[Row], path: str | Path) -> Path:
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["temperature_c", "density", "kinematic_viscosity"])
        for t, rho, nu in rows:
            w.writerow([f"{t:g}", f"{rho:.4f}", f"{nu:.5e}"])
    return path


def water(cfg: dict) -> Dict[str, Any]:
    """The water of a configuration: ``fluids.water.type`` fresh / sea with ``temperature_c`` (and an optional
    ``table_file``), or 'own' (default, also when no type is given) for the density and viscosity as written."""
    w = ((cfg.get("fluids") or {}).get("water") or {})
    wt = str(w.get("type") or "own").lower()
    if wt in TABLES:
        table = read_table_csv(w["table_file"]) if w.get("table_file") else None
        return properties(wt, float(w.get("temperature_c", 15.0)), table)
    rho, mu = float(w.get("density", 998.2)), float(w.get("viscosity", 8.889e-4))
    return {"type": "own", "temperature_c": w.get("temperature_c"), "density": rho, "kinematic_viscosity": mu / rho,
            "viscosity": mu, "source": "values as given"}


def apply(cfg: dict) -> dict:
    """Write the water's density and viscosity into ``fluids.water`` (in place, and returns ``cfg``), so every stage
    reads them where it always has. Running it again gives the same result."""
    w = cfg.setdefault("fluids", {}).setdefault("water", {})
    if str(w.get("type") or "own").lower() in TABLES:
        p = water(cfg)
        w["density"], w["viscosity"] = round(p["density"], 4), float(f"{p['viscosity']:.6e}")
    return cfg


# --------------------------------------------------------------------------------------------------------- scale
def scale_ratio(cfg: dict) -> float:
    """λ = ship length / model length (``hull.scale_ratio``, 1 for a run at the size of the file)."""
    v = (cfg.get("hull") or {}).get("scale_ratio")
    lam = 1.0 if v is None else float(v)
    if not lam > 0:
        raise ValueError(f"hull.scale_ratio must be positive (got {lam:g})")
    return lam


def length_factor(cfg: dict) -> float:
    """The factor every length of the hull file is multiplied by for the run: 1/λ."""
    return 1.0 / scale_ratio(cfg)


def model_speed(v: float, cfg: dict) -> float:
    """A speed as the run uses it. ``speed.at_scale: ship`` means the speeds were given for the ship: by Froude
    similarity the model runs at V_ship / √λ."""
    at = str(((cfg.get("speed") or {}).get("at_scale") or "model")).lower()
    return float(v) / math.sqrt(scale_ratio(cfg)) if at == "ship" else float(v)


def ship_speed(v_model: float, cfg: dict) -> float:
    return float(v_model) * math.sqrt(scale_ratio(cfg))


def run_kind_words(cfg: dict) -> str:
    """What a run computes, in a phrase: the resistance only (the wake at the disk calculated, or not), or the resistance
    and the self-propulsion point."""
    p = (cfg or {}).get("propeller") or {}
    from .arrangement import kind

    twin = kind(p) == "twin"
    pmod = str(p.get("model") or "none").lower()
    if pmod in ("mrf_blade", "mrf", "blade_mrf"):
        return ("the resistance and the self-propulsion point (two rotating 3D MRF propellers, twin screws)" if twin
                else "the resistance and the self-propulsion point (a rotating 3D MRF propeller)")
    if pmod == "disk":
        return ("the resistance and the self-propulsion point (two working propeller disks, twin screws)" if twin
                else "the resistance and the self-propulsion point (a working propeller disk)")
    return (("the resistance only, with the wake at the twin propeller disks calculated" if twin
             else "the resistance only, with the wake at the propeller disk calculated") if p.get("enabled", True)
            else "the resistance only")


def extrapolation(cfg: dict) -> Dict[str, Any]:
    """The ITTC-78 extrapolation settings of the post stage: on, with λ, whenever the hull runs at a scale."""
    e = dict(((cfg.get("post") or {}).get("ittc78_extrapolation") or {}))
    lam = scale_ratio(cfg)
    if lam > 1.0 + 1e-12:
        e["enabled"], e["scale"] = True, lam
    return e


# ------------------------------------------------------------------------------------------------------ symmetry
_ASYMMETRY: Dict[tuple, float] = {}


def hull_asymmetry(mesh, samples: int = 4000, seed: int = 0) -> float:
    """How far the hull is from its mirror image in the centre plane y = 0, as a fraction of its length: the largest
    distance from a mirrored surface point to the hull (0 for a symmetric hull; a half hull counts as symmetric).
    Remembered per mesh, so a page that asks often does not measure again."""
    import numpy as np

    key = (id(mesh), len(mesh.faces), tuple(np.round(np.asarray(mesh.bounds, dtype=float).ravel(), 9)))
    if key not in _ASYMMETRY:
        if len(_ASYMMETRY) > 32:
            _ASYMMETRY.clear()
        _ASYMMETRY[key] = _measure_asymmetry(mesh, samples, seed)
    return _ASYMMETRY[key]


def _measure_asymmetry(mesh, samples: int, seed: int) -> float:
    import numpy as np
    import trimesh

    lo, hi = mesh.bounds
    L = float(max(hi[0] - lo[0], 1e-12))
    tol = 1e-3 * L
    if lo[1] >= -tol or hi[1] <= tol:                       # a half hull: symmetric by definition
        return 0.0
    pts, _ = trimesh.sample.sample_surface_even(mesh, samples, seed=seed) if hasattr(trimesh.sample, "sample_surface_even") \
        else trimesh.sample.sample_surface(mesh, samples)
    mirrored = np.asarray(pts) * np.array([1.0, -1.0, 1.0])
    _, dist, _ = trimesh.proximity.closest_point(mesh, mirrored)
    return float(np.max(dist)) / L


def symmetric(mesh, tol_frac: float = 1e-3) -> bool:
    return hull_asymmetry(mesh) <= tol_frac


def resolve_symmetry(cfg: dict, mesh=None) -> Tuple[str, str]:
    """('half' | 'full', why). ``domain.symmetry`` half / full are used as written; 'auto' takes a half domain only
    when the flow is symmetric: no heel and no drift, no propeller model that turns, and a hull symmetric about y = 0
    (judged on ``mesh`` when given)."""
    s = str(((cfg.get("domain") or {}).get("symmetry") or "half")).lower()
    if s.startswith("full"):
        return "full", "set to full"
    if not s.startswith("auto"):
        return "half", "set to half"
    h = cfg.get("hull") or {}
    if abs(float(h.get("heel_deg") or 0.0)) > 1e-9 or abs(float(h.get("drift_deg") or 0.0)) > 1e-9:
        return "full", "heel or drift makes the flow asymmetric"
    man_cfg = cfg.get("maneuvering") or {}
    if abs(float(man_cfg.get("yaw_rate_r_prime") or 0.0)) > 1e-9:
        return "full", "steady rotating-arm yaw rate makes the flow asymmetric"
    pmod_sym = str(((cfg.get("propeller") or {}).get("model")) or "none").lower()
    if pmod_sym in ("disk", "mrf_blade", "mrf", "blade_mrf"):      # working disk or 3D rotating MRF blade
        from .arrangement import kind

        if kind(cfg.get("propeller") or {}) not in ("twin", "quad"):
            return "full", "a working propeller makes the flow asymmetric (its swirl turns one way)"
        # twin screws turning opposite ways, mirrored: the flow stays symmetric (the hull is judged below)
    if mesh is not None and not symmetric(mesh):
        return "full", f"the hull is not symmetric about its centre plane ({100 * hull_asymmetry(mesh):.2g} % of L)"
    if pmod_sym in ("disk", "mrf_blade", "mrf", "blade_mrf"):
        return "half", ("the hull and the twin propellers (mirrored, turning opposite ways) are symmetric: half the domain with "
                        "the starboard propeller, the forces doubled")
    return "half", "the hull and the flow are symmetric: half the domain, the forces doubled"


# ---------------------------------------------------------------------------------------------------- Froude limit
def froude_note(fn: float) -> Optional[str]:
    """A warning when the length Froude number is above the displacement-speed limit, else None."""
    if fn is None or not fn > FROUDE_LIMIT:
        return None
    return (f"Fn {fn:.3g} is above {FROUDE_LIMIT:g}: this set-up is for displacement speeds. Above it the hull rises and "
            "trims markedly, the wave system steepens and the free surface breaks at the bow, which a fixed (or between-"
            "levels re-posed) hull with this free-surface band does not follow well. Read the results as indicative.")


# --------------------------------------------------------------------------------------------- blockage correction
def tank_blockage_correction(
    V: float,
    A_m: float,
    b_tank: float,
    h_tank: float,
    fn_h: float,
    cb: float,
    method: str = "schuster",
    *,
    L: Optional[float] = None,
    nabla: Optional[float] = None,
    fn: Optional[float] = None,
    r_v_over_r_t: float = 1.0,
) -> Dict[str, Any]:
    """Towing-tank blockage and finite-depth speed correction (ITTC 7.5-02-02-01).

    Supported ``method`` choices:
    - ``"schuster"``: Schuster (1955) mean-flow corrector dV/V = m / (1 - m - Fn_h^2) + (1 - R_V/R_T) (2/3) Fn_h^10
    - ``"scott"``: Scott (1970) empirical corrector scaling with displacement volume / C_B and Froude wave term
    - ``"tamura"``: Tamura (1972) image-doublet corrector dV/V = 0.67 m (L / b_tank)^(3/4) / (1 - Fn_h^2)
    """
    V_f, A_mf = float(V), float(A_m)
    b_t, h_t = float(b_tank), float(h_tank)
    fnh, cb_f = float(fn_h), float(cb)
    if b_t <= 0.0 or h_t <= 0.0:
        raise ValueError(f"b_tank and h_tank must be positive (got {b_t:g}, {h_t:g})")
    if A_mf < 0.0:
        raise ValueError(f"midship area A_m must be non-negative (got {A_mf:g})")
    if fnh < 0.0 or fnh >= 1.0:
        raise ValueError(f"subcritical blockage correction requires 0 <= fn_h < 1 (got {fnh:g})")
    A_tank = b_t * h_t
    m = A_mf / A_tank
    denom = 1.0 - m - fnh ** 2
    if denom <= 1e-6:
        raise ValueError(f"blockage m={m:.4g} at fn_h={fnh:.4g} reaches or exceeds critical channel limit")
    meth = str(method or "schuster").strip().lower()
    L_eff = float(L) if L is not None and float(L) > 0.0 else 11.5 * math.sqrt(max(A_mf, 0.0))
    if A_mf == 0.0 or V_f == 0.0:
        dv_over_v = 0.0
        if meth not in ("schuster", "scott", "tamura"):
            raise ValueError(f"blockage method must be 'schuster', 'scott' or 'tamura' (got {method!r})")
    elif meth == "schuster":
        wave_term = (1.0 - float(r_v_over_r_t)) * (2.0 / 3.0) * (fnh ** 10)
        dv_over_v = m / denom + wave_term
    elif meth == "tamura":
        dv_over_v = 0.67 * m * (max(L_eff / b_t, 1e-6) ** 0.75) / max(1.0 - fnh ** 2, 1e-6)
    elif meth == "scott":
        vol = float(nabla) if nabla is not None and float(nabla) > 0.0 else max(cb_f, 0.3) * L_eff * A_mf
        k1 = 0.6 + 1.8 * min(max(cb_f, 0.35), 0.95)
        fn_l = float(fn) if fn is not None else (fnh * math.sqrt(h_t / max(L_eff, 1e-6)) if L_eff > 0.0 else 0.0)
        k2 = 2.4 * (fn_l - 0.22) ** 2 if 0.22 < fn_l < 0.38 else (2.4 * (0.38 - 0.22) ** 2 if fn_l >= 0.38 else 0.0)
        dv_over_v = (k1 * vol * (A_tank ** (-1.5)) + k2 * A_mf / max(vol ** (2.0 / 3.0), 1e-12) * m) / max(1.0 - fnh ** 2, 1e-6)
    else:
        raise ValueError(f"blockage method must be 'schuster', 'scott' or 'tamura' (got {method!r})")
    return {
        "method": meth,
        "dV_over_V": float(dv_over_v),
        "dV": float(V_f * dv_over_v),
        "V_corrected": float(V_f * (1.0 + dv_over_v)),
        "blockage_ratio": float(m),
        "fn_h": float(fnh),
        "cb": float(cb_f),
    }
