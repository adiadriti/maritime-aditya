"""
propeller.py — the propeller as a body-force disk, and the self-propulsion point.

* Open-water curves: a table of J, K_T, K_Q (CSV or config), or the Wageningen B-series polynomials
  (``hullres/data/bseries.json``) for Z blades, expanded area ratio A_E/A_0 and pitch ratio P/D.
* The disk: momentum sources in a thin cylinder (``thickness`` along x) between the hub and the tip, with the
  Hough–Ordway radial distribution of thrust and torque, written as Fluent expressions of ``Position.x/y/z`` and
  of two named expressions, ``T_prop`` [N] and ``Q_prop`` [N m], that the run updates between blocks.
* The inflow: the axial velocity averaged over the annulus on a plane upstream of the disk, less the velocity the
  disk itself induces there (actuator-disk momentum theory), gives the advance ratio J = V_A / (n D).
* The self-propulsion point: the rate of revolutions at which the thrust equals the resistance of the
  self-propelled hull less the skin-friction correction F_D of ITTC-78 (zero for a run at ship scale).
* What follows from it: P_D = 2 pi n Q, the thrust deduction t, the effective wake w_T by thrust identity and the
  efficiencies.  With a disk loaded from open-water curves the relative rotative efficiency is 1 by construction.

Frame: the CFD frame of the run (bow at -x, flow towards +x, +y starboard, z up).  The thrust on the fluid points
aft (+x).  A right-handed screw turns clockwise seen from aft, looking forward: the fluid is pushed from the top
towards starboard, so the tangential force is along (0, z - z_p, -(y - y_p)) / r; a left-handed one the opposite.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

BSERIES_FILE = Path(__file__).with_name("data") / "bseries.json"
# the range the B-series polynomials were fitted over (outside it they are extrapolations)
BSERIES_RANGE = {"Z": (2, 7), "AE_A0": (0.30, 1.05), "P_D": (0.50, 1.40)}


# --------------------------------------------------------------------------------------
# open-water curves
# --------------------------------------------------------------------------------------
@dataclass
class OpenWater:
    J: np.ndarray
    KT: np.ndarray
    KQ: np.ndarray
    source: str = "table"
    measured: bool = False

    def __post_init__(self):
        self.J, self.KT, self.KQ = (np.asarray(a, dtype=float) for a in (self.J, self.KT, self.KQ))
        if self.J.ndim != 1 or self.J.shape != self.KT.shape or self.J.shape != self.KQ.shape:
            raise ValueError("an open-water curve needs matching one-dimensional J, KT, KQ arrays")
        if not all(np.all(np.isfinite(a)) for a in (self.J, self.KT, self.KQ)):
            raise ValueError("an open-water curve has a non-finite J, KT or KQ")
        o = np.argsort(self.J)
        self.J, self.KT, self.KQ = self.J[o], self.KT[o], self.KQ[o]
        if len(self.J) < 3:
            raise ValueError("an open-water curve needs at least three points")
        if np.any(np.diff(self.J) <= 0):
            raise ValueError("the advance ratios of an open-water curve must all differ")
        if self.KT[0] <= 0 or self.KQ[0] <= 0:
            raise ValueError("an open-water curve must give thrust and torque at its lowest J")

    def check_advance_ratio(self, J: float) -> None:
        # np.interp silently holds the endpoints outside the supporting data.
        if not math.isfinite(J) or J < self.J[0] - 1e-12 or J > self.J[-1] + 1e-12:
            raise ValueError(f"J={J:g} is outside the open-water table [{self.J[0]:g}, {self.J[-1]:g}]")

    def kt(self, J: float) -> float:
        if self.measured:
            self.check_advance_ratio(J)
        return float(np.interp(J, self.J, self.KT))

    def kq(self, J: float) -> float:
        if self.measured:
            self.check_advance_ratio(J)
        return float(np.interp(J, self.J, self.KQ))

    def eta0(self, J: float) -> float:
        kq = self.kq(J)
        if kq <= 0.0:
            return float("nan")
        if abs(float(J)) <= 1.0e-12:
            return 0.0
        return float(J * self.kt(J) / (2.0 * math.pi * kq))

    def eta_d_bollard(self, J: float = 0.0) -> float:
        """Bendemann static bollard merit coefficient ``((K_T / pi)^(3/2)) / (2 K_Q)`` in ``[0, 1]``."""
        kt = max(self.kt(J), 0.0)
        kq = self.kq(J)
        return float(((kt / math.pi) ** 1.5) / (2.0 * kq)) if kq > 0.0 else 0.0

    def j_zero_thrust(self) -> float:
        """The advance ratio at which K_T crosses zero (the end of the useful curve)."""
        neg = np.where(self.KT <= 0.0)[0]
        if not len(neg):
            return float(self.J[-1])
        k = int(neg[0])
        if k == 0:
            return float(self.J[0])
        j0, j1, t0, t1 = self.J[k - 1], self.J[k], self.KT[k - 1], self.KT[k]
        return float(j0 + (j1 - j0) * t0 / (t0 - t1))

    def j_from_kt(self, kt: float) -> float:
        """Thrust identity: the advance ratio at which the open-water K_T equals ``kt`` (on the falling part)."""
        if self.measured:
            roots = [j0 + (kt - t0) * (j1 - j0) / (t1 - t0)
                     for j0, j1, t0, t1 in zip(self.J, self.J[1:], self.KT, self.KT[1:])
                     if t1 <= kt <= t0 and t1 < t0]
            if not roots or not np.allclose(roots, roots[0], rtol=1e-10, atol=1e-12):
                raise ValueError(f"no unique falling-branch thrust identity for KT={kt:g} in measured table")
            return float(roots[0])
        j_end = self.j_zero_thrust()
        m = self.J <= j_end
        J = np.r_[self.J[m], j_end]
        K = np.r_[self.KT[m], 0.0]
        if kt >= K[0]:
            return float(J[0])
        if kt <= 0.0:
            return float(j_end)
        # K_T falls with J: interpolate J against the reversed curve
        return float(np.interp(kt, K[::-1], J[::-1]))

    def as_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "J": self.J.tolist(), "KT": self.KT.tolist(), "KQ": self.KQ.tolist(),
                "measured": self.measured}


def read_table(path: str | Path) -> OpenWater:
    """A CSV with the columns J, KT, KQ (a header line, any order of columns; # comments allowed)."""
    rows = [ln.strip() for ln in Path(path).read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(rows) < 4:
        raise ValueError(f"{Path(path).name}: expected a header and at least three open-water rows")
    head = [h.strip().lower().replace("_", "").replace(" ", "") for h in rows[0].split(",")]
    try:
        ij, it, iq = head.index("j"), head.index("kt"), head.index("kq")
    except ValueError:
        raise ValueError(f"{Path(path).name}: the header must name the columns J, KT and KQ") from None
    try:
        data = np.array([[float(r.split(",")[k]) for k in (ij, it, iq)] for r in rows[1:]])
    except (ValueError, IndexError):
        raise ValueError(f"{Path(path).name}: each row must contain numeric J, KT and KQ") from None
    return OpenWater(data[:, 0], data[:, 1], data[:, 2], source=f"table {Path(path).name}")


def measured_curve_from_payload(bem: dict, ll: dict, metadata: dict) -> Optional[OpenWater]:
    """Recover the supplied curve, including archives predating explicit rating metadata."""
    raw = ll.get("open_water_curve") or bem.get("open_water_curve") or {}
    rating = bem.get("rating") or {}
    if not (rating.get("source") == "measured_table"
            or str(metadata.get("import_source", "")).startswith("openwater_csv:")
            or raw.get("kind") == "measured_table" or raw.get("measured")
            or str(raw.get("source", "")).startswith("table ")):
        return None
    if any(raw.get(k) is None for k in ("J", "KT", "KQ")):
        raise ValueError("measured open-water data missing from the saved design")
    return OpenWater(raw["J"], raw["KT"], raw["KQ"], source=str(raw.get("source") or "measured table"), measured=True)


_BSERIES: Dict[str, Any] = {}


def bseries_coefficients() -> Dict[str, List[List[float]]]:
    """The K_T and K_Q polynomial coefficients (C, s, t, u, v) of the Wageningen B-series (read once)."""
    if "c" not in _BSERIES:
        if not BSERIES_FILE.is_file():
            raise FileNotFoundError("the B-series coefficients (hullres/data/bseries.json) are not installed: give an open-water table")
        _BSERIES["c"] = json.loads(BSERIES_FILE.read_text(encoding="utf-8"))
    return _BSERIES["c"]


def bseries(Z: int, AE_A0: float, P_D: float, J: Optional[Sequence[float]] = None, strict: bool = True) -> OpenWater:
    """The open-water curve of a Wageningen B-series propeller (Re 2e6, no Reynolds correction)."""
    for name, val in (("Z", Z), ("AE_A0", AE_A0), ("P_D", P_D)):
        lo, hi = BSERIES_RANGE[name]
        if not lo <= float(val) <= hi:
            msg = f"B-series {name} = {val} is outside the range of the series ({lo} to {hi})"
            if strict:
                raise ValueError(msg)
    c = bseries_coefficients()
    J = np.asarray(J if J is not None else np.linspace(0.0, 1.6, 161), dtype=float)

    def poly(rows):
        out = np.zeros_like(J)
        for C, s, t, u, v in rows:
            out += C * J ** s * float(P_D) ** t * float(AE_A0) ** u * float(Z) ** v
        return out
    kt, kq = poly(c["kt"]), poly(c["kq"])
    # keep the curve up to a little beyond zero thrust (the polynomials are not meant beyond it)
    j0 = OpenWater(J, kt, kq).j_zero_thrust() if kt[0] > 0 else float(J[-1])
    keep = J <= j0 + 0.05
    return OpenWater(J[keep], kt[keep], kq[keep], source=f"B{int(Z)}-{int(round(100 * float(AE_A0)))}, P/D {float(P_D):g}")


def _calibrate_open_water_arrays(
    j_raw: Sequence[float],
    kt_raw: Sequence[float],
    kq_raw: Sequence[float],
    *,
    j_target: Optional[float] = None,
    kt_target: Optional[float] = None,
    kq_target: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a strictly increasing >=5-point open-water curve (KT[0]>0, KQ[0]>0) smoothly calibrated to
    match ``(kt_target, kq_target)`` at ``j_target`` when provided.
    """
    j_a = np.asarray(j_raw, dtype=float).ravel()
    kt_a = np.asarray(kt_raw, dtype=float).ravel()
    kq_a = np.asarray(kq_raw, dtype=float).ravel()
    order = np.argsort(j_a)
    j_a, kt_a, kq_a = j_a[order], kt_a[order], kq_a[order]

    # Deduplicate any identical J entries while preserving order
    keep_u = np.r_[True, np.diff(j_a) > 1.0e-7]
    j_a, kt_a, kq_a = j_a[keep_u], kt_a[keep_u], kq_a[keep_u]

    # Ensure curve reaches low J (<= 0.08) so high-thrust bisection in n_for_thrust has sufficient bollard margin
    if len(j_a) >= 2 and j_a[0] > 0.08:
        j0_new = 0.05
        dj01 = max(float(j_a[1] - j_a[0]), 1.0e-4)
        slope_kt = min((float(kt_a[1]) - float(kt_a[0])) / dj01, -0.15)
        slope_kq = min((float(kq_a[1]) - float(kq_a[0])) / dj01, -0.015)
        kt0_new = max(float(kt_a[0]) + slope_kt * (j0_new - float(j_a[0])), 1.04 * float(kt_a[0]), 0.05)
        kq0_new = max(float(kq_a[0]) + slope_kq * (j0_new - float(j_a[0])), 1.03 * float(kq_a[0]), 0.005)
        j_a = np.r_[j0_new, j_a]
        kt_a = np.r_[kt0_new, kt_a]
        kq_a = np.r_[kq0_new, kq_a]

    if j_target is not None and math.isfinite(float(j_target)):
        jt = float(j_target)
        if kt_target is not None and float(kt_target) > 0.0:
            kt_interp = float(np.interp(jt, j_a, kt_a))
            if kt_interp > 1.0e-4:
                scale_kt = float(np.clip(float(kt_target) / kt_interp, 0.35, 2.50))
                kt_a = kt_a * scale_kt
                # Exact residual nudge localized smoothly if clamped
                rem_kt = float(kt_target) - float(np.interp(jt, j_a, kt_a))
                if abs(rem_kt) > 1.0e-9:
                    kt_a = kt_a + rem_kt * np.exp(-(((j_a - jt) / 0.25) ** 2))
            else:
                kt_a = kt_a + (float(kt_target) - kt_interp)
        if kq_target is not None and float(kq_target) > 0.0:
            kq_interp = float(np.interp(jt, j_a, kq_a))
            if kq_interp > 1.0e-5:
                scale_kq = float(np.clip(float(kq_target) / kq_interp, 0.35, 2.50))
                kq_a = kq_a * scale_kq
                rem_kq = float(kq_target) - float(np.interp(jt, j_a, kq_a))
                if abs(rem_kq) > 1.0e-10:
                    kq_a = np.maximum(kq_a + rem_kq * np.exp(-(((j_a - jt) / 0.25) ** 2)), 1.0e-4)
            else:
                kq_a = np.maximum(kq_a + (float(kq_target) - kq_interp), 1.0e-4)

        # Insert exact design J node if not already present so linear interpolation hits target to machine precision
        if np.min(np.abs(j_a - jt)) > 1.0e-5 and float(j_a[0]) < jt < float(j_a[-1]):
            kt_ins = float(kt_target) if (kt_target is not None and float(kt_target) > 0.0) else float(np.interp(jt, j_a, kt_a))
            kq_ins = float(kq_target) if (kq_target is not None and float(kq_target) > 0.0) else float(np.interp(jt, j_a, kq_a))
            idx = int(np.searchsorted(j_a, jt))
            j_a = np.insert(j_a, idx, jt)
            kt_a = np.insert(kt_a, idx, kt_ins)
            kq_a = np.insert(kq_a, idx, kq_ins)

    # Extend past zero-thrust crossing if curve stopped while KT was still large
    if len(j_a) >= 2 and float(kt_a[-1]) > 0.02:
        dj_end = max(float(j_a[-1] - j_a[-2]), 1.0e-4)
        sl_end = min((float(kt_a[-1]) - float(kt_a[-2])) / dj_end, -0.25)
        j_zero = min(float(j_a[-1]) - float(kt_a[-1]) / sl_end, float(j_a[-1]) + 0.85)
        kq_sl = (float(kq_a[-1]) - float(kq_a[-2])) / dj_end
        kq_zero = max(float(kq_a[-1]) + kq_sl * (j_zero - float(j_a[-1])), 0.15 * float(kq_a[0]), 1.0e-4)
        j_a = np.r_[j_a, j_zero]
        kt_a = np.r_[kt_a, 0.0]
        kq_a = np.r_[kq_a, kq_zero]

    if len(j_a) < 5:
        j_dense = np.linspace(float(j_a[0]), float(j_a[-1]), 9)
        if j_target is not None and float(j_a[0]) < float(j_target) < float(j_a[-1]):
            j_dense = np.unique(np.round(np.r_[j_dense, float(j_target)], 7))
        kt_a = np.interp(j_dense, j_a, kt_a)
        kq_a = np.interp(j_dense, j_a, kq_a)
        j_a = j_dense

    if kt_a[0] <= 0.0:
        kt_a[0] = max(float(np.max(kt_a)), 0.15)
    if kq_a[0] <= 0.0:
        kq_a[0] = max(float(np.max(kq_a)), 0.015)
    kq_a = np.maximum(kq_a, 1.0e-5)
    return j_a, kt_a, kq_a


def inject_synthesized_blade_into_cfg(
    cfg: dict,
    res_or_dict: Any,
    *,
    out_dir: Optional[Path] = None,
    scale_ratio: Optional[float] = None,
    enable_self_propulsion: bool = True,
    descale_to_model_re: bool = False,
) -> Dict[str, Any]:
    """Inject a synthesized 3D propeller (`BladeDesignResult`, JSON dict, or path to `propeller_design_result.json`
    / `<work_dir>`) into ``cfg`` for Two-Way Body-Force Self-Propulsion VOF.

    Populates ``cfg['propeller']['open_water']`` with the BEM/RANS-calibrated ``J, KT, KQ`` table, custom radial
    loading ``r_over_R, dT_dr, dQ_dr``, and ``synthesized_summary``, returning ``synthesized_summary``.
    """
    res_obj: Any = None
    res_base_dir: Optional[Path] = None

    if isinstance(res_or_dict, (str, Path)):
        p_in = Path(res_or_dict)
        if p_in.is_dir():
            cand1 = p_in / "propeller_design_result.json"
            cand2 = p_in / "blade_design" / "propeller_design_result.json"
            p_json = cand1 if cand1.is_file() else cand2
        else:
            p_json = p_in
        if not p_json.is_file():
            raise FileNotFoundError(f"Synthesized blade result JSON not found at {res_or_dict}")
        d = json.loads(p_json.read_text(encoding="utf-8"))
        res_base_dir = p_json.parent
    elif hasattr(res_or_dict, "as_dict") and callable(res_or_dict.as_dict):
        res_obj = res_or_dict
        d = res_or_dict.as_dict()
    elif isinstance(res_or_dict, dict):
        d = res_or_dict
    else:
        raise TypeError(f"Expected BladeDesignResult, dict, or Path, got {type(res_or_dict).__name__}")

    spec_d = d.get("spec") or {}
    geom_d = d.get("geometry_running") or d.get("geometry") or {}
    geom_sum = geom_d.get("summary") or {}
    stations = geom_d.get("stations") or []

    Z = int(geom_d.get("Z") or geom_sum.get("Z") or spec_d.get("Z") or 5)
    D_ship_m = float(geom_d.get("D_m") or geom_sum.get("D_m") or spec_d.get("D_m") or 4.0)
    hub_ratio = float(geom_d.get("hub_ratio") or geom_sum.get("hub_ratio") or spec_d.get("hub_ratio") or 0.18)
    hand = str(geom_d.get("hand") or spec_d.get("hand") or "right").strip().lower()
    n_propellers = int(spec_d.get("n_propellers") or ((d.get("twin_summary") or {}).get("n_propellers")) or 1)
    twin_hand = str(
        ((d.get("twin_summary") or {}).get("selected_twin_hand"))
        or spec_d.get("twin_hand")
        or "outward"
    ).strip().lower()

    ae_a0: Optional[float] = None
    pd_07: Optional[float] = None
    c07_over_D: Optional[float] = None
    t07_over_c: Optional[float] = None

    if res_obj is not None and hasattr(res_obj, "geometry_running"):
        g_run = res_obj.geometry_running
        ae_a0 = float(g_run.expanded_area_ratio)
        pd_07 = float(g_run.pitch_07_over_D)

    if ae_a0 is None and geom_sum.get("AE_A0") is not None:
        ae_a0 = float(geom_sum["AE_A0"])
    if pd_07 is None:
        pd_cand = geom_sum.get("P_D_07") if geom_sum.get("P_D_07") is not None else geom_sum.get("P_D_07R")
        if pd_cand is not None:
            pd_07 = float(pd_cand)

    if stations:
        xr_s = np.array([float(s.get("r_over_R", 0.7)) for s in stations], dtype=float)
        rm_s = np.array([float(s.get("r_m", 0.5 * D_ship_m * float(s.get("r_over_R", 0.7)))) for s in stations], dtype=float)
        ch_s = np.array([float(s.get("chord_m", 0.2 * D_ship_m)) for s in stations], dtype=float)
        pd_s = np.array([float(s.get("pitch_over_D", 1.0)) for s in stations], dtype=float)
        tc_s = np.array([float(s.get("t_over_c", 0.05)) for s in stations], dtype=float)
        if ae_a0 is None and len(rm_s) >= 2:
            ae_a0 = float(Z * np.trapezoid(ch_s, rm_s) / max(math.pi * ((0.5 * D_ship_m) ** 2), 1.0e-12))
        if pd_07 is None:
            pd_07 = float(np.interp(0.70, xr_s, pd_s))
        c07_over_D = float(np.interp(0.70, xr_s, ch_s)) / max(D_ship_m, 1.0e-12)
        t07_over_c = float(np.interp(0.70, xr_s, tc_s))

    ae_a0_f = float(ae_a0 if ae_a0 is not None else 0.65)
    pd_07_f = float(pd_07 if pd_07 is not None else 1.00)

    bem = d.get("bem3d_steady") or {}
    ll = d.get("lifting_line") or {}
    rating = bem.get("rating") or {}
    measured = measured_curve_from_payload(bem, ll, geom_d.get("metadata") or {})
    conds = spec_d.get("conditions") or []
    cond0 = conds[0] if conds else {}

    rpm_ship = float(
        rating.get("rpm")
        or ll.get("rpm")
        or cond0.get("shaft_rpm")
        or (((d.get("strength") or {}).get("engine_layout_check") or {}).get("rpm_operating"))
        or 115.0
    )
    j_des = next(float(j) for j in (rating.get("J"), bem.get("J"), ll.get("J"), 0.60) if j is not None)
    kt_bem = float(bem["KT"]) if bem.get("KT") is not None else (float(ll["KT"]) if ll.get("KT") is not None else None)
    kq_bem = float(bem["KQ"]) if bem.get("KQ") is not None else (float(ll["KQ"]) if ll.get("KQ") is not None else None)
    eta_0_val = float(bem.get("eta_0") or ll.get("eta_viscous") or ll.get("eta_0") or 0.65)

    # Extract open-water curve J, KT, KQ (preferring RANS open_water_csv / KT_rans calibration when available)
    ow_raw = (
        (getattr(res_obj, "open_water_curve", None) if res_obj is not None else None)
        or d.get("open_water_curve")
        or bem.get("open_water_curve")
        or ll.get("open_water_curve")
    )
    if isinstance(ow_raw, dict) and ow_raw.get("J") is not None and len(ow_raw["J"]) >= 2:
        j_base = np.asarray(ow_raw["J"], dtype=float)
        kt_base = np.asarray(ow_raw["KT"], dtype=float)
        kq_base = np.asarray(ow_raw["KQ"], dtype=float)
    else:
        bs_fb = bseries(
            int(np.clip(Z, 2, 7)),
            float(np.clip(ae_a0_f, 0.30, 1.05)),
            float(np.clip(pd_07_f, 0.50, 1.40)),
            strict=False,
        )
        j_base, kt_base, kq_base = bs_fb.J, bs_fb.KT, bs_fb.KQ

    cfd_ow = d.get("cfd_openwater") or {}
    # New reports explicitly distinguish diagnostic loads from settled
    # values. Preserve legacy reports that predate convergence evidence.
    if cfd_ow.get("converged") is False or cfd_ow.get("calibration_eligible") is False:
        cfd_ow = {}
    csv_ow_loaded: Optional[OpenWater] = None
    if measured is None and cfd_ow.get("open_water_csv"):
        csv_cand = Path(str(cfd_ow["open_water_csv"]))
        if not csv_cand.is_absolute() and res_base_dir is not None:
            csv_cand = res_base_dir / csv_cand
        if csv_cand.is_file():
            try:
                csv_ow_loaded = read_table(csv_cand)
            except Exception:
                csv_ow_loaded = None

    if measured is not None:
        # Never calibrate a measured curve to a reconstructed geometry or to a CFD estimate.
        j_cal, kt_cal, kq_cal = measured.J, measured.KT, measured.KQ
        eta_0_val = measured.eta0(j_des)
        if not math.isfinite(eta_0_val):
            raise ValueError("measured table has nonpositive torque at the design point")
    elif csv_ow_loaded is not None and len(csv_ow_loaded.J) >= 5 and (csv_ow_loaded.J[-1] - csv_ow_loaded.J[0]) >= 0.35:
        j_cal, kt_cal, kq_cal = _calibrate_open_water_arrays(csv_ow_loaded.J, csv_ow_loaded.KT, csv_ow_loaded.KQ)
        if cfd_ow.get("eta_0_rans") is not None:
            eta_0_val = float(cfd_ow["eta_0_rans"])
    elif cfd_ow.get("KT_rans") is not None and float(cfd_ow["KT_rans"]) > 0.0:
        j_rans = float(cfd_ow["J_design"]) if cfd_ow.get("J_design") is not None else j_des
        kt_rans = float(cfd_ow["KT_rans"])
        kq_rans = (
            float(cfd_ow["KQ_rans"])
            if cfd_ow.get("KQ_rans") is not None
            else (float(cfd_ow["10KQ_rans"]) / 10.0 if cfd_ow.get("10KQ_rans") is not None else kq_bem)
        )
        j_cal, kt_cal, kq_cal = _calibrate_open_water_arrays(
            j_base, kt_base, kq_base, j_target=j_rans, kt_target=kt_rans, kq_target=kq_rans,
        )
        j_des = j_rans
        if cfd_ow.get("eta_0_rans") is not None:
            eta_0_val = float(cfd_ow["eta_0_rans"])
    else:
        j_cal, kt_cal, kq_cal = _calibrate_open_water_arrays(
            j_base, kt_base, kq_base, j_target=j_des, kt_target=kt_bem, kq_target=kq_bem,
        )

    has_explicit_eta0 = (
        cfd_ow.get("eta_0_rans") is not None
        or bem.get("eta_0") is not None
        or ll.get("eta_viscous") is not None
        or ll.get("eta_0") is not None
    )
    ow_obj = measured or OpenWater(j_cal, kt_cal, kq_cal, source="synthesized 3D blade")
    if (not has_explicit_eta0 or bem.get("J") is not None or cfd_ow.get("KT_rans") is not None) and math.isfinite(ow_obj.eta0(j_des)) and ow_obj.eta0(j_des) > 0:
        if cfd_ow.get("eta_0_rans") is None and (bem.get("eta_0") is None or (kt_bem is not None and kq_bem is not None)):
            eta_0_val = float(ow_obj.eta0(j_des))

    # Extract custom radial loading weights (r_over_R, dT_dr, dQ_dr)
    if (
        bem.get("r_over_R") is not None
        and (bem.get("dT_dr_Nm") is not None or bem.get("dT_dr") is not None)
        and (bem.get("dQ_dr_N") is not None or bem.get("dQ_dr") is not None)
    ):
        xr_rl = [float(x) for x in bem["r_over_R"]]
        dt_rl = [max(0.0, float(x)) for x in (bem["dT_dr_Nm"] if bem.get("dT_dr_Nm") is not None else bem["dT_dr"])]
        dq_rl = [max(0.0, float(x)) for x in (bem["dQ_dr_N"] if bem.get("dQ_dr_N") is not None else bem["dQ_dr"])]
    elif ll.get("r_over_R") is not None and ll.get("gamma_m2s") is not None:
        xr_arr = np.asarray(ll["r_over_R"], dtype=float)
        gam_arr = np.maximum(np.asarray(ll["gamma_m2s"], dtype=float), 0.0)
        xr_rl = [float(x) for x in xr_arr]
        dt_rl = [float(x) for x in (gam_arr * xr_arr)]
        dq_rl = [float(x) for x in (gam_arr * (xr_arr ** 1.5))]
    elif stations:
        xr_arr = np.array([float(s.get("r_over_R", 0.7)) for s in stations], dtype=float)
        gam_arr = np.array([max(float(s.get("gamma_m2s") or s.get("cl_design") or 0.1), 1.0e-4) for s in stations], dtype=float)
        xr_rl = [float(x) for x in xr_arr]
        dt_rl = [float(x) for x in (gam_arr * xr_arr)]
        dq_rl = [float(x) for x in (gam_arr * (xr_arr ** 1.5))]
    else:
        xr_arr = np.linspace(hub_ratio + 0.02, 0.98, 9)
        rs_arr = np.clip((xr_arr - hub_ratio) / max(1.0 - hub_ratio, 1.0e-6), 0.0, 1.0)
        sh_arr = rs_arr * np.sqrt(1.0 - rs_arr)
        xr_rl = [float(x) for x in xr_arr]
        dt_rl = [float(x) for x in (sh_arr * xr_arr)]
        dq_rl = [float(x) for x in (sh_arr * (xr_arr ** 2))]

    radial_loading: Dict[str, List[float]] = {
        "r_over_R": [round(float(x), 6) for x in xr_rl],
        "dT_dr": [round(float(x), 6) for x in dt_rl],
        "dQ_dr": [round(float(x), 6) for x in dq_rl],
    }

    # Resolve model scale factor scale_eff
    if scale_ratio is not None:
        scale_eff = max(float(scale_ratio), 1.0e-9)
    else:
        ittc_cfg = ((cfg.get("post") or {}).get("ittc78_extrapolation") or {})
        sc_ittc = float(ittc_cfg.get("scale") or 1.0) if ittc_cfg.get("enabled") else 1.0
        draft_raw = ((cfg.get("waterline") or {}).get("draft"))
        draft_val = float(draft_raw) if (draft_raw is not None and float(draft_raw) > 0.0) else 0.0
        if sc_ittc > 1.0 and (draft_val <= 0.0 or D_ship_m > 1.5 * draft_val):
            scale_eff = sc_ittc
        else:
            scale_eff = 1.0

    D_model_m = D_ship_m / scale_eff

    # Resolve 0.7R section geometry & full-scale vs model-scale Reynolds numbers
    sec_fb_07 = bseries_section_07(max(3, min(int(Z), 7)), ae_a0_f)
    c07_eff = float(c07_over_D if c07_over_D is not None else sec_fb_07["c_over_D"])
    t07_eff = float(t07_over_c if t07_over_c is not None else sec_fb_07["t_over_c"])
    n_s_rps = max(float(rpm_ship) / 60.0, 1.0e-3)
    v_r07_s = math.hypot(j_des * n_s_rps * D_ship_m, 0.7 * math.pi * n_s_rps * D_ship_m)
    re_ship_07 = round(max(c07_eff * D_ship_m * v_r07_s / 1.19e-6, 1.0e6), 1)

    ow_ship = ow_obj
    dk_re: Dict[str, float] = {"dKT": 0.0, "dKQ": 0.0, "C_DM": 0.0, "C_DS": 0.0, "dC_D": 0.0}
    if scale_eff > 1.0 + 1.0e-6 and descale_to_model_re:
        n_m_rps = n_s_rps * math.sqrt(scale_eff)
        v_r07_m = math.hypot(j_des * n_m_rps * D_model_m, 0.7 * math.pi * n_m_rps * D_model_m)
        re_test_07 = round(max(c07_eff * D_model_m * v_r07_m / 1.14e-6, 2.5e5), 1)
        k_p_cfg = float(((cfg.get("powering") or {}).get("blade_roughness")) or K_P_DEFAULT)
        dk_re = ittc78_delta_k(
            pd_07_f, c07_eff, t07_eff, int(Z), c07_eff * D_ship_m, re_test_07, k_p_cfg,
        )
        # Inverse of ITTC-78 (K_TS = K_TM - dKT, K_QS = K_QM - dKQ) -> K_TM = K_TS + dKT, K_QM = K_QS + dKQ
        kt_mod = np.asarray(ow_ship.KT, dtype=float) + float(dk_re["dKT"])
        if kt_mod[0] <= 0.0:
            kt_mod[0] = max(float(ow_ship.KT[0]), 1.0e-3)
        kq_mod = np.maximum(np.asarray(ow_ship.KQ, dtype=float) + float(dk_re["dKQ"]), 1.0e-5)
        ow_active = OpenWater(ow_ship.J, kt_mod, kq_mod, source=ow_ship.source + " (model Re de-scaled)",
                              measured=ow_ship.measured)
        curve_scale = "model_descaled"
    else:
        re_test_07 = re_ship_07
        ow_active = ow_ship
        curve_scale = "ship"

    csv_written: Optional[str] = None
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        csv_p = od / "synthesized_open_water.csv"
        origin = "Measured open-water table" if measured else "Synthesized 3D wake-adapted propeller open-water curve"
        csv_lines = [f"# {origin} ({curve_scale})", "J,KT,KQ"]
        for j_v, kt_v, kq_v in zip(ow_active.J, ow_active.KT, ow_active.KQ):
            csv_lines.append(f"{float(j_v)},{float(kt_v)},{float(kq_v)}")
        csv_p.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
        csv_written = str(csv_p)

    synthesized_summary: Dict[str, Any] = {
        "measured": ow_ship.measured,
        "curve_source": ow_ship.source,
        "Z": int(Z),
        "D_m": round(float(D_ship_m), 6),
        "D_ship_m": round(float(D_ship_m), 6),
        "D_model_m": round(float(D_model_m), 6),
        "scale_eff": round(float(scale_eff), 6),
        "hub_ratio": round(float(hub_ratio), 5),
        "hand": hand,
        "n_propellers": int(n_propellers),
        "AE_A0": round(float(ae_a0_f), 5),
        "P_D_07": round(float(pd_07_f), 5),
        "P_D_07R": round(float(pd_07_f), 5),
        "J_design": round(float(j_des), 5),
        "KT_design": round(float(ow_ship.kt(j_des)), 5),
        "KQ_design": round(float(ow_ship.kq(j_des)), 6),
        "KT_active_design": round(float(ow_active.kt(j_des)), 5),
        "KQ_active_design": round(float(ow_active.kq(j_des)), 6),
        "eta_0": round(float(eta_0_val), 5),
        "RPM_ship": round(float(rpm_ship), 3),
        "curve_scale": curve_scale,
        "Re_ship_07R": re_ship_07,
        "Re_test_07R": re_test_07,
        "dKT_ittc78": round(float(dk_re["dKT"]), 6),
        "dKQ_ittc78": round(float(dk_re["dKQ"]), 7),
    }
    if csv_written:
        synthesized_summary["open_water_csv"] = csv_written

    pc = cfg.setdefault("propeller", {})
    pc["enabled"] = True
    pc["hub_ratio"] = round(float(hub_ratio), 5)
    pc["hand"] = hand
    pc["arrangement"] = "twin" if int(n_propellers) >= 2 else "single"
    if int(n_propellers) >= 2:
        pc["twin_hand"] = twin_hand
    pc["synthesized_D_model_m"] = float(D_model_m)
    if pc.get("placement") not in ("auto", None):
        pc["diameter"] = float(D_model_m)
        pc["hub_diameter"] = float(hub_ratio) * float(D_model_m)

    ow_cfg = pc.setdefault("open_water", {})
    ow_cfg["source"] = "synthesized_blade"
    ow_cfg["curve_source"] = ow_active.source if measured else "synthesized 3D blade"
    ow_cfg["measured"] = ow_ship.measured
    ow_cfg["Z"] = int(Z)
    ow_cfg["AE_A0"] = round(float(ae_a0_f), 5)
    ow_cfg["P_D"] = round(float(pd_07_f), 5)
    ow_cfg["curve_scale"] = curve_scale
    ow_cfg["table"] = np.column_stack((ow_active.J, ow_active.KT, ow_active.KQ)).tolist()
    ow_cfg["ship_table"] = np.column_stack((ow_ship.J, ow_ship.KT, ow_ship.KQ)).tolist()
    if csv_written:
        ow_cfg["file"] = csv_written
    else:
        ow_cfg.pop("file", None)
    ow_cfg["chord_07_over_D"] = round(float(c07_eff), 5)
    ow_cfg["thickness_07_over_c"] = round(float(t07_eff), 5)
    ow_cfg["test_reynolds"] = re_test_07
    ow_cfg["ship_reynolds"] = re_ship_07
    ow_cfg["radial_loading"] = radial_loading
    ow_cfg["synthesized_summary"] = synthesized_summary

    if enable_self_propulsion:
        if str(pc.get("model") or "").lower() not in ("mrf_blade", "mrf", "blade_mrf"):
            pc["model"] = "disk"
        cfg.setdefault("powering", {})["propeller_update"] = "synthesized_blade"

    return synthesized_summary


def curve_from_cfg(cfg: dict, base: Optional[Path] = None) -> OpenWater:
    ow = ((cfg.get("propeller") or {}).get("open_water") or {})
    src = str(ow.get("source") or "table").lower().strip()
    if src in ("bseries", "b-series", "wageningen", "wageningen_b"):
        return bseries(int(ow.get("Z") or 4), float(ow.get("AE_A0") or 0.55), float(ow.get("P_D") or 1.0))
    if src in ("synthesized_blade", "synthesized", "designed_blade"):
        tbl = ow.get("table")
        curve_source = str(ow.get("curve_source") or "synthesized 3D blade")
        if isinstance(tbl, (list, tuple)) and len(tbl) >= 3:
            return OpenWater(
                [r[0] for r in tbl],
                [r[1] for r in tbl],
                [r[2] for r in tbl],
                source=curve_source, measured=bool(ow.get("measured")),
            )
        if ow.get("file"):
            p = Path(ow["file"])
            if not p.is_absolute() and base is not None:
                p = base / p
            if p.is_file():
                ow_f = read_table(p)
                ow_f.source = curve_source
                ow_f.measured = bool(ow.get("measured"))
                return ow_f
        if ow.get("measured"):
            raise ValueError("measured open-water table missing from the configuration")
        roots: List[Path] = []
        if base is not None:
            roots.append(Path(base))
        if cfg.get("work_dir"):
            wd_p = Path(str(cfg["work_dir"]))
            if not wd_p.is_absolute() and base is not None:
                roots.append(Path(base) / wd_p)
            roots.append(wd_p)
        for rt in roots:
            for rel in (Path("blade_design") / "propeller_design_result.json", Path("propeller_design_result.json")):
                jp = rt / rel
                if jp.is_file():
                    tmp_cfg = copy.deepcopy(cfg)
                    inject_synthesized_blade_into_cfg(tmp_cfg, jp, enable_self_propulsion=False)
                    return curve_from_cfg(tmp_cfg)
        return bseries(
            int(ow.get("Z") or 5),
            float(ow.get("AE_A0") or 0.65),
            float(ow.get("P_D") or 1.0),
            strict=False,
        )
    if ow.get("table"):
        rows = ow["table"]
        return OpenWater([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], source="table in the configuration")
    if ow.get("file"):
        p = Path(ow["file"])
        if not p.is_absolute() and base is not None:
            p = base / p
        return read_table(p)
    raise ValueError("propeller.open_water: give source: bseries (with Z, AE_A0, P_D), a table, or a file with J, KT, KQ")


# --------------------------------------------------------------------------------------
# the disk's loading (Hough–Ordway)
# --------------------------------------------------------------------------------------
def loading_constants(T: float, Q: float, R: float, hub_ratio: float, thickness: float) -> Tuple[float, float]:
    """A_x [N/m^3] and A_theta [N/m^3] of f_x = A_x r* sqrt(1 - r*) and f_theta = A_theta r* sqrt(1 - r*) / r',
    r' = r / R, r* = (r' - r_h') / (1 - r_h'), so that the thrust and the torque over the disk are T and Q:
    both integrals over the annulus give 4 (3 r_h' + 4) / 105."""
    rh = float(hub_ratio)
    k = 8.0 * math.pi * float(thickness) * (3.0 * rh + 4.0) * (1.0 - rh) / 105.0
    return float(T) / (k * R ** 2), float(Q) / (k * R ** 3)


def f_axial(r: np.ndarray, T: float, R: float, hub_ratio: float, thickness: float) -> np.ndarray:
    A_x, _ = loading_constants(T, 0.0, R, hub_ratio, thickness)
    rs = (np.asarray(r, dtype=float) / R - hub_ratio) / (1.0 - hub_ratio)
    inside = (rs >= 0.0) & (rs <= 1.0)
    rs_c = np.clip(rs, 0.0, 1.0)
    return np.where(inside, A_x * rs_c * np.sqrt(1.0 - rs_c), 0.0)


def f_tangential(r: np.ndarray, Q: float, R: float, hub_ratio: float, thickness: float) -> np.ndarray:
    _, A_t = loading_constants(0.0, Q, R, hub_ratio, thickness)
    rp = np.asarray(r, dtype=float) / R
    rs = (rp - hub_ratio) / (1.0 - hub_ratio)
    inside = (rs >= 0.0) & (rs <= 1.0)
    rs_c = np.clip(rs, 0.0, 1.0)
    return np.where(inside, A_t * rs_c * np.sqrt(1.0 - rs_c) / np.maximum(rp, 1e-12), 0.0)


def source_expressions(x_p: float, y_p: float, z_p: float, R: float, hub_ratio: float, thickness: float, hand: str = "right",
                       T_name: str = "T_prop", Q_name: str = "Q_prop") -> Dict[str, str]:
    """The Fluent expressions of the x, y and z momentum sources [N/m^3] of the disk.  Only IF, abs, sqrt, + - * /
    and units are used (the language Fluent's named expressions accept); the loads are the named expressions
    ``T_name`` [N] and ``Q_name`` [N m]."""
    rh = float(hub_ratio)
    k = 8.0 * math.pi * float(thickness) * (3.0 * rh + 4.0) * (1.0 - rh) / 105.0
    dy = f"(Position.y - ({y_p:.9g} [m]))"
    dz = f"(Position.z - ({z_p:.9g} [m]))"
    r = f"sqrt({dy}*{dy} + {dz}*{dz} + 1e-12 [m^2])"
    rp = f"({r} / ({R:.9g} [m]))"
    rs = f"(({rp} - {rh:.9g}) / {1.0 - rh:.9g})"
    shape = f"({rs} * sqrt(abs(1 - {rs})))"

    def inside(body: str) -> str:
        return (f"IF(abs(Position.x - ({x_p:.9g} [m])) <= {0.5 * thickness:.9g} [m], IF({rs} >= 0, IF({rs} <= 1, {body}, 0 [N m^-3]), "
                f"0 [N m^-3]), 0 [N m^-3])")
    ax = f"({T_name} / ({k * R ** 2:.9g} [m^3])) * {shape}"
    at = f"({Q_name} / ({k * R ** 3:.9g} [m^4])) * {shape} / {rp}"
    sgn = 1.0 if str(hand).lower().startswith("r") else -1.0
    # the tangential direction (0, dz, -dy) / r for a right-handed screw
    return {"x": inside(ax), "y": inside(f"{sgn:+g} * {at} * {dz} / {r}"), "z": inside(f"{-sgn:+g} * {at} * {dy} / {r}")}


def custom_radial_source_expressions(
    x_p: float,
    y_p: float,
    z_p: float,
    R: float,
    hub_ratio: float,
    thickness: float,
    r_over_R: Sequence[float],
    dT_dr_weights: Sequence[float],
    dQ_dr_weights: Sequence[float],
    hand: str = "right",
    T_name: str = "T_prop",
    Q_name: str = "Q_prop",
) -> Dict[str, str]:
    """Fluent momentum source expressions driven by a custom designed blade's actual radial loading
    (for Two-Way Coupled RANS-BEM effective wake extraction, superseding generic Hough-Ordway shapes).

    Fits degree-3 polynomials ``P_T(r*)`` and ``P_Q(r*)`` multiplied by ``r* * sqrt(1 - r*)`` so hub/tip vanish
    smoothly and exact annulus volume integrals equal ``T_name`` and ``Q_name``.
    """
    rh = float(hub_ratio)
    xr = np.asarray(r_over_R, dtype=float)
    rs_pts = np.clip((xr - rh) / max(1.0 - rh, 1e-9), 1e-4, 1.0 - 1e-4)
    env = rs_pts * np.sqrt(1.0 - rs_pts)
    # Fit ratio dT/(r dr) / env as quadratic in r*
    wt_dens = np.maximum(np.asarray(dT_dr_weights, dtype=float), 0.0) / np.maximum(xr * env, 1e-6)
    wq_dens = np.maximum(np.asarray(dQ_dr_weights, dtype=float), 0.0) / np.maximum((xr ** 2) * env, 1e-6)
    ct = np.polyfit(rs_pts, wt_dens / max(float(np.mean(wt_dens)), 1e-12), deg=min(2, len(rs_pts) - 1))
    cq = np.polyfit(rs_pts, wq_dens / max(float(np.mean(wq_dens)), 1e-12), deg=min(2, len(rs_pts) - 1))
    # Exact analytical/quadrature normalization over r' in [rh, 1]
    u_quad = np.linspace(0.0, 1.0, 401)
    rp_quad = rh + (1.0 - rh) * u_quad
    st_quad = np.maximum(np.polyval(ct, u_quad), 0.05) * u_quad * np.sqrt(1.0 - u_quad)
    sq_quad = np.maximum(np.polyval(cq, u_quad), 0.05) * u_quad * np.sqrt(1.0 - u_quad)
    int_t = 2.0 * math.pi * float(thickness) * (1.0 - rh) * float(np.trapezoid(st_quad * rp_quad, u_quad))
    int_q = 2.0 * math.pi * float(thickness) * (1.0 - rh) * float(np.trapezoid(sq_quad * rp_quad, u_quad))

    dy = f"(Position.y - ({y_p:.9g} [m]))"
    dz = f"(Position.z - ({z_p:.9g} [m]))"
    r = f"sqrt({dy}*{dy} + {dz}*{dz} + 1e-12 [m^2])"
    rp = f"({r} / ({R:.9g} [m]))"
    rs = f"(({rp} - {rh:.9g}) / {1.0 - rh:.9g})"

    def _poly_expr(coeffs: np.ndarray) -> str:
        c = list(coeffs)
        while len(c) < 3:
            c.insert(0, 0.0)
        raw = f"({c[0]:.7g} * {rs} * {rs} + {c[1]:.7g} * {rs} + {c[2]:.7g})"
        return f"IF({raw} > 0.05, {raw}, 0.05)"

    shape_t = f"({_poly_expr(ct)} * {rs} * sqrt(abs(1 - {rs})))"
    shape_q = f"({_poly_expr(cq)} * {rs} * sqrt(abs(1 - {rs})))"

    def inside(body: str) -> str:
        return (f"IF(abs(Position.x - ({x_p:.9g} [m])) <= {0.5 * thickness:.9g} [m], IF({rs} >= 0, IF({rs} <= 1, {body}, 0 [N m^-3]), "
                f"0 [N m^-3]), 0 [N m^-3])")

    ax = f"({T_name} / ({int_t * R ** 2:.9g} [m^3])) * {shape_t}"
    at = f"({Q_name} / ({int_q * R ** 3:.9g} [m^4])) * {shape_q} / {rp}"
    sgn = 1.0 if str(hand).lower().startswith("r") else -1.0
    return {"x": inside(ax), "y": inside(f"{sgn:+g} * {at} * {dz} / {r}"), "z": inside(f"{-sgn:+g} * {at} * {dy} / {r}")}


def evaluate_expression(expr: str, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, values: Dict[str, float]) -> np.ndarray:
    """The value of one of :func:`source_expressions` at points (for tests and checks): the same text, read with the
    units removed, Position.x/y/z the coordinates and the named expressions given in ``values``.
    Evaluated via a strict ``ast.parse(..., mode='eval')`` numeric/array walker (never ``eval()``)."""
    import ast
    import operator
    import re

    py = re.sub(r"\[[^\]]*\]", "", expr)
    py = py.replace("Position.x", "X").replace("Position.y", "Y").replace("Position.z", "Z")
    X_a, Y_a, Z_a = np.asarray(X, dtype=float), np.asarray(Y, dtype=float), np.asarray(Z, dtype=float)
    env: Dict[str, Any] = {"X": X_a, "Y": Y_a, "Z": Z_a, "True": True, "False": False}
    env.update({str(k): float(v) for k, v in values.items()})
    funcs = {
        "sqrt": np.sqrt,
        "abs": np.abs,
        "IF": lambda c, a, b: np.where(c, a, b),
    }
    bin_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    unary_ops = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
        ast.Not: np.logical_not,
    }
    cmp_ops = {
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
    }

    tree = ast.parse(py, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)):
                return node.value
            raise ValueError(f"unsupported literal in expression: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"unknown identifier in expression: {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            op_fn = unary_ops.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"unsupported unary operator: {type(node.op).__name__}")
            return op_fn(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op_fn = bin_ops.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"unsupported binary operator: {type(node.op).__name__}")
            return op_fn(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            acc = None
            for op, comp in zip(node.ops, node.comparators):
                cmp_fn = cmp_ops.get(type(op))
                if cmp_fn is None:
                    raise ValueError(f"unsupported comparison operator: {type(op).__name__}")
                right = _eval(comp)
                cur = cmp_fn(left, right)
                acc = cur if acc is None else np.logical_and(acc, cur)
                left = right
            return acc
        if isinstance(node, ast.BoolOp):
            vals = [_eval(v) for v in node.values]
            comb = np.logical_and if isinstance(node.op, ast.And) else (np.logical_or if isinstance(node.op, ast.Or) else None)
            if comb is None:
                raise ValueError(f"unsupported boolean operator: {type(node.op).__name__}")
            res = vals[0]
            for v in vals[1:]:
                res = comb(res, v)
            return res
        if isinstance(node, ast.IfExp):
            return np.where(_eval(node.test), _eval(node.body), _eval(node.orelse))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in funcs or node.keywords:
                raise ValueError(f"unsupported function call in expression: {ast.dump(node.func)}")
            fn = funcs[node.func.id]
            args = [_eval(a) for a in node.args]
            expected = 3 if node.func.id == "IF" else 1
            if len(args) != expected:
                raise ValueError(f"{node.func.id} expects {expected} arguments, got {len(args)}")
            return fn(*args)
        raise ValueError(f"unsupported syntax in expression: {type(node).__name__}")

    out = np.asarray(_eval(tree), dtype=float)
    bshape = np.broadcast_shapes(X_a.shape, Y_a.shape, Z_a.shape)
    if bshape and out.shape != bshape:
        out = np.broadcast_to(out, bshape).copy()
    return out


# --------------------------------------------------------------------------------------
# the inflow and the induced velocity
# --------------------------------------------------------------------------------------
def induced_on_axis(T: float, rho: float, R: float, hub_ratio: float, V_A: float, x_offset: float) -> float:
    """The axial velocity a uniformly loaded actuator disk of thrust ``T`` induces on its axis at ``x_offset`` from
    it (negative upstream): w0 (1 + x / sqrt(x^2 + R^2)), with w0 the induced velocity at the disk from momentum
    theory, T = 2 rho A w0 (V_A + w0)."""
    A = math.pi * R ** 2 * (1.0 - hub_ratio ** 2)
    if T <= 0:
        return 0.0
    w0 = 0.5 * (-V_A + math.sqrt(V_A ** 2 + 2.0 * T / (rho * A)))
    x = float(x_offset)
    return float(w0 * (1.0 + x / math.sqrt(x * x + R * R)))


# ---- the induction averaged over the annulus of the inflow plane --------------------------------------------------
# The disk's wake as nested semi-infinite vortex cylinders (linear actuator-disk theory, no wake contraction): ring k of
# the disk, between radii a_k and a_k+1, carries the thrust of the Hough-Ordway loading over it; its far-wake velocity
# W_k = 2 w0_k follows from momentum theory on the ring, p_k = 2 rho w0_k (V_A + w0_k) with p_k its thrust per area.
# The axial velocity at (x, r) is sum_k W_k [G(x, r, a_k+1) - G(x, r, a_k)], with G the velocity a semi-infinite
# cylinder of radius a and unit far-wake jump induces: the Biot-Savart integral of its ring vortices (complete elliptic
# integrals).  On the axis G = (1 + x / sqrt(x^2 + a^2)) / 2; just ahead of the disk it is 1/2 inside the cylinder.
N_RINGS = 24                                              # rings of the disk (the loading)
N_SAMPLE = 32                                             # radii of the annulus at which the plane is averaged


def ring_axial(x: float, r: np.ndarray, a: float, x_ring: np.ndarray) -> np.ndarray:
    """The axial velocity at (x, r) of unit-circulation vortex rings of radius ``a`` at ``x_ring`` (positive along +x for
    a circulation that drives the flow towards +x inside the ring)."""
    from scipy.special import ellipe, ellipk

    z = float(x) - np.asarray(x_ring, dtype=float)[None, :]
    rr = np.asarray(r, dtype=float)[:, None]
    q = (a + rr) ** 2 + z ** 2
    m = 4.0 * a * rr / q
    K, E = ellipk(m), ellipe(m)
    return (1.0 / (2.0 * math.pi)) / np.sqrt(q) * (K + (a * a - rr * rr - z * z) / ((a - rr) ** 2 + z ** 2) * E)


def cylinder_axial(x: float, r: np.ndarray, a: float) -> np.ndarray:
    """G(x, r, a): the axial velocity at (x, r), x < 0 ahead of the disk, induced by a semi-infinite vortex cylinder of
    radius ``a`` from the disk (x = 0) downstream with a unit far-wake velocity inside it (adaptive quadrature of its
    ring vortices along the cylinder)."""
    from scipy.integrate import quad_vec

    rr = np.atleast_1d(np.asarray(r, dtype=float))
    near = float(a)                                       # the length over which the rings matter most
    f = lambda xp: ring_axial(x, rr, a, np.array([xp]))[:, 0]  # noqa: E731
    head, _e1 = quad_vec(f, 0.0, 8.0 * near, epsrel=1e-10, epsabs=1e-13, limit=400)
    tail, _e2 = quad_vec(f, 8.0 * near, np.inf, epsrel=1e-10, epsabs=1e-13, limit=400)
    return head + tail


_G_CACHE: Dict[Tuple[float, float, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _g_matrix(R: float, hub_ratio: float, x_offset: float):
    """The ring radii, the sample radii and G at every sample radius for every ring radius (geometry only: cached)."""
    key = (round(float(R), 12), round(float(hub_ratio), 12), round(float(x_offset), 12))
    if key not in _G_CACHE:
        a = np.linspace(hub_ratio * R, R, N_RINGS + 1)
        rs = np.linspace(hub_ratio * R, R, 2 * N_SAMPLE + 1)[1::2]         # mid-points of equal bands
        G = np.column_stack([cylinder_axial(x_offset, rs, ak) for ak in a])
        _G_CACHE[key] = (a, rs, G)
    return _G_CACHE[key]


def ring_far_wake(T: float, rho: float, R: float, hub_ratio: float, V_A: float, a: np.ndarray) -> np.ndarray:
    """The far-wake velocity W_k = 2 w0_k of each ring from its share of the Hough-Ordway thrust (momentum theory)."""
    rh = float(hub_ratio)
    am = 0.5 * (a[1:] + a[:-1])
    rs = np.clip((am / R - rh) / (1.0 - rh), 0.0, 1.0)
    shape = rs * np.sqrt(1.0 - rs)
    area = math.pi * (a[1:] ** 2 - a[:-1] ** 2)
    p = float(T) * shape / max(float((shape * area).sum()), 1e-300)        # thrust per area of each ring: sums to T
    w0 = 0.5 * (-float(V_A) + np.sqrt(float(V_A) ** 2 + 2.0 * np.clip(p, 0.0, None) / float(rho)))
    return 2.0 * w0


def induced_annulus_mean(T: float, rho: float, R: float, hub_ratio: float, V_A: float, x_offset: float) -> float:
    """The axial velocity the disk induces, averaged over the annulus (area weighted) on the plane ``x_offset`` from it
    (negative upstream): the quantity the inflow plane's area mean includes besides the speed of advance."""
    if T <= 0:
        return 0.0
    a, rs, G = _g_matrix(R, hub_ratio, x_offset)
    W = ring_far_wake(T, rho, R, hub_ratio, V_A, a)
    u = (G[:, 1:] - G[:, :-1]) @ W
    return float((u * rs).sum() / rs.sum())


def advance_speed(V_plane: float, T: float, rho: float, R: float, hub_ratio: float, x_offset: float, iterations: int = 30,
                  model: str = "annulus", V_ship: Optional[float] = None) -> float:
    """The speed of advance V_A: the area mean of the axial velocity over the annulus on the inflow plane less the mean
    the disk induces there (``model`` "annulus": the Hough-Ordway loading and the nested vortex cylinders; "axis": the
    on-axis value of a uniformly loaded disk, as before 0.16.0).  Supports static bollard (``V_ship == 0`` -> ``V_A -> 0``)."""
    induced = induced_annulus_mean if str(model) == "annulus" else induced_on_axis
    is_bollard = V_ship is not None and abs(float(V_ship)) <= 1e-9
    floor = 0.0 if is_bollard else 0.01 * max(float(V_plane), 0.0)
    V_A = 0.0 if is_bollard else float(V_plane)
    for _ in range(iterations):
        raw = float(V_plane) - induced(T, rho, R, hub_ratio, V_A, x_offset)
        new = max(floor, raw)
        if abs(new - V_A) < 1e-12 * max(1.0, abs(V_A)):
            V_A = new
            break
        V_A = new
    return V_A


def annulus_mean(points: np.ndarray, u: np.ndarray, y_p: float, z_p: float, R: float, hub_ratio: float) -> Optional[float]:
    """The plain mean of ``u`` over the points of a plane cut that lie in the disk's annulus; None when none lies
    there.  It weights dense mesh regions (a boundary layer) more: the run's speed of advance is the area mean of
    :func:`hullres.powering.inflow_speed`; this one is only reported beside it."""
    p = np.asarray(points, dtype=float)
    uu = np.asarray(u, dtype=float)
    r = np.hypot(p[:, 1] - y_p, p[:, 2] - z_p)
    m = (r >= hub_ratio * R) & (r <= R) & np.isfinite(uu)
    return float(np.mean(uu[m])) if m.any() else None


# --------------------------------------------------------------------------------------
# the self-propulsion point
# --------------------------------------------------------------------------------------
def friction_correction(ittc78: Optional[Dict[str, Any]], c_t_model: float, q: float, S: float) -> float:
    """F_D = q S (C_TM - (C_TS - C_AAS)): the skin-friction correction of ITTC-78, with the form factor and the
    roughness allowance the extrapolation used; the ship's air resistance is the ship's, not the model's, so it stays
    out of F_D (zero when the run is at ship scale and there is no extrapolation)."""
    if not ittc78:
        return 0.0
    e = ittc78
    if all(e.get(k) is not None for k in ("one_plus_k", "C_FM", "C_FS")):
        # the same difference from its parts, (1+k)(C_FM - C_FS) - dC_F - C_A (ITTC 7.5-02-03-01.4): it does not depend on
        # which C_T the extrapolation was made from.  (0.18.0: C_TM - C_TS mixed the last iteration's C_T with a C_TS from
        # the period mean, and gave the live twin run F_D 2.59 N instead of 5.12 N.)
        return float(q * S * (float(e["one_plus_k"]) * (float(e["C_FM"]) - float(e["C_FS"]))
                              - float(e.get("delta_C_F") or 0.0) - float(e.get("C_A") or 0.0)))
    return float(q * S * (float(c_t_model) - (float(e["C_TS"]) - float(e.get("C_AA") or 0.0))))


def thrust_for(n: float, V_A: float, D: float, rho: float, ow: OpenWater) -> Tuple[float, float, float]:
    """T, Q and J of the open-water curve at the rate ``n`` [1/s] and the speed of advance ``V_A``."""
    if n <= 0.0:
        return 0.0, 0.0, (0.0 if V_A <= 0.0 else float("inf"))
    J = max(float(V_A), 0.0) / (n * D) if V_A >= 0.0 else float(V_A) / (n * D)
    kt, kq = ow.kt(J), ow.kq(J)
    return kt * rho * n * n * D ** 4, kq * rho * n * n * D ** 5, J


def measured_n_for_thrust(T_req: float, V_A: float, D: float, rho: float, ow: OpenWater) -> float:
    """Find a unique forward operating point within a piecewise-linear table, in revolutions/s."""
    from scipy.optimize import brentq

    if not all(math.isfinite(v) and v > 0 for v in (T_req, D, rho)) or not math.isfinite(V_A) or V_A < 0:
        raise ValueError("measured thrust matching requires positive thrust, diameter and density, and nonnegative advance speed")
    if V_A == 0.0:
        ow.check_advance_ratio(0.0)
        if ow.kt(0.0) <= 0.0:
            raise ValueError("measured table lacks positive static thrust")
        return math.sqrt(T_req / (rho * D**4 * ow.kt(0.0)))

    # In J-space each segment is a concave quadratic. Split at its maximum to
    # catch multiple solutions even if both endpoint residuals have the same sign.
    factor = T_req / (rho * D**2 * V_A**2)
    def residual(j: float) -> float:
        return ow.kt(j) - factor * j**2

    js = ow.J
    peaks = np.diff(ow.KT) / np.diff(js) / (2 * factor)
    peaks = peaks[(peaks > js[:-1]) & (peaks < js[1:])]
    knots = np.unique(np.r_[js, peaks, max(float(js[0]), 0.0)])
    knots = knots[(knots >= 0.0) & (knots <= js[-1])]
    roots = []
    for a, b in zip(knots, knots[1:]):
        fa, fb = residual(a), residual(b)
        if abs(fa) < 1e-13:
            roots.append(float(a))
        if abs(fb) < 1e-13:
            roots.append(float(b))
        if fa * fb < 0:
            roots.append(brentq(residual, a, b, xtol=1e-14))
    roots = [j for j in roots if j > 0]
    if not roots:
        raise ValueError(f"required thrust is outside the measured table for J=[{js[0]:g}, {js[-1]:g}]")
    if not np.allclose(roots, roots[0], rtol=1e-10, atol=1e-12):
        raise ValueError("multiple measured operating points match thrust, specify shaft RPM")
    return V_A / (D * roots[0])


def n_for_thrust(T_req: float, V_A: float, D: float, rho: float, ow: OpenWater, n_hi: float = 1e3) -> float:
    """The rate of revolutions at which the open-water thrust at V_A equals ``T_req`` (bisection; T rises with n)."""
    if ow.measured:
        return measured_n_for_thrust(T_req, V_A, D, rho, ow)
    if T_req <= 0:
        return V_A / (ow.j_zero_thrust() * D) if V_A > 0 else 0.0
    lo = (V_A / (ow.j_zero_thrust() * D)) if V_A > 0 else 1e-6
    hi = max(2.0 * lo, 1.0)
    while thrust_for(hi, V_A, D, rho, ow)[0] < T_req and hi < n_hi:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if thrust_for(mid, V_A, D, rho, ow)[0] < T_req:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class SelfPropulsion:
    """The rpm loop between the blocks of the solve: each update takes the window means of the hull's resistance
    with the propeller working and of the speed of advance, and moves the rate of revolutions towards the point
    where the thrust equals the resistance less F_D; each step is limited (``max_step`` of n) and relaxed."""
    D: float
    rho: float
    ow: OpenWater
    F_D: float = 0.0
    relax: float = 0.6
    max_step: float = 0.15
    tolerance: float = 0.01
    n: float = 0.0
    T: float = 0.0
    Q: float = 0.0
    J: float = 0.0
    settled_count: int = 0
    n_propellers: int = 1           # the propellers on the ship, all at one rate: each carries (R - F_D) / n_propellers

    def start(self, n0: float, V_A: float) -> None:
        self.n = float(n0)
        self.T, self.Q, self.J = thrust_for(self.n, V_A, self.D, self.rho, self.ow)

    def update(self, R_sp: float, V_A: float) -> Dict[str, Any]:
        T_req = (float(R_sp) - self.F_D) / max(int(self.n_propellers), 1)        # the thrust each propeller must give
        T_now, Q_now, J_now = thrust_for(self.n, V_A, self.D, self.rho, self.ow)
        balance = (T_now - T_req) / max(abs(T_req), 1e-12)
        n_target = n_for_thrust(T_req, V_A, self.D, self.rho, self.ow)
        step = self.relax * (n_target - self.n)
        cap = self.max_step * self.n
        limited = abs(step) > cap
        step = max(-cap, min(cap, step))
        self.n = self.n + step
        self.T, self.Q, self.J = thrust_for(self.n, V_A, self.D, self.rho, self.ow)
        self.settled_count = self.settled_count + 1 if abs(balance) <= self.tolerance else 0
        return {"n": self.n, "T": self.T, "Q": self.Q, "J": self.J, "T_required": T_req, "balance": balance, "limited": limited,
                "V_A": V_A, "R_sp": R_sp}

    def settled(self, needed: int = 2) -> bool:
        return self.settled_count >= needed


def kort_nozzle_thrust_fraction(J: float, nozzle_profile: Optional[str] = None, P_D: float = 1.0) -> float:
    """Rotor share ``tau(J) = T_rotor / T_total`` for ducted MARIN Ka-series / Kort 19A / Kort 37 / Pumpjet propulsors
    (Oosterveld 1970, MARIN Report No. 36). Returns ``1.0`` for open propellers."""
    prof = str(nozzle_profile or "none").strip().lower().replace("-", "_")
    if prof in ("", "none", "open", "open_screw", "false"):
        return 1.0
    j_pos = max(float(J), 0.0)
    pd_eff = max(float(P_D), 0.6)
    if "37" in prof:
        return float(np.clip(0.58 + 0.44 * (j_pos / pd_eff), 0.54, 0.98))
    if "pump" in prof or "33" in prof:
        return float(np.clip(0.72 + 0.22 * (j_pos / pd_eff), 0.68, 0.96))
    # Default accelerating MARIN 19A Kort nozzle
    return float(np.clip(0.56 + 0.48 * (j_pos / pd_eff), 0.52, 0.98))


def waterjet_momentum_powering(
    R_T_N: float,
    V_ship_ms: float,
    D_nozzle_m: float,
    *,
    n_jets: int = 2,
    rho: float = 1025.9,
    g: float = 9.81,
    wake_fraction_wj: float = 0.12,
    thrust_deduction_wj: float = 0.03,
    inlet_loss_zeta: float = 0.08,
    nozzle_loss_zeta: float = 0.03,
    elevation_m: float = 0.15,
    eta_pump: float = 0.86,
) -> Dict[str, Any]:
    """ITTC 7.5-02-05-03.1 High-Speed Marine Vehicles waterjet / pumpjet momentum-flux propulsion coupling."""
    nj = max(int(n_jets), 1)
    v_s = max(float(V_ship_ms), 0.0)
    is_bollard = v_s <= 1e-9
    w_wj = float(np.clip(wake_fraction_wj, -0.05, 0.35))
    t_wj = float(np.clip(thrust_deduction_wj, -0.05, 0.25))
    v_in = 0.0 if is_bollard else v_s * (1.0 - w_wj)
    t_total = max(float(R_T_N), 0.0) / max(1.0 - t_wj, 0.25)
    t_unit = t_total / nj
    d_n = max(float(D_nozzle_m), 0.02)
    a_n = 0.25 * math.pi * d_n * d_n
    # Momentum balance: rho * A_n * V_jet * (V_jet - V_in) = T_unit
    v_jet = 0.5 * (v_in + math.sqrt(v_in * v_in + 4.0 * t_unit / max(rho * a_n, 1e-9)))
    m_dot = rho * a_n * v_jet
    q_flow = a_n * v_jet
    head_m = (
        (v_jet * v_jet - (1.0 - float(inlet_loss_zeta)) * (v_in * v_in))
        / max(2.0 * g * (1.0 - float(nozzle_loss_zeta)), 1e-6)
        + max(float(elevation_m), 0.0)
    )
    p_jet_unit = m_dot * g * max(head_m, 0.0)
    p_shaft = p_jet_unit / max(float(eta_pump), 0.25)
    p_d_total = nj * p_shaft
    p_e = max(float(R_T_N), 0.0) * v_s
    mu_jet = (v_in / v_jet) if v_jet > 1e-9 else 0.0
    eta_ideal = (2.0 * mu_jet / (1.0 + mu_jet)) if not is_bollard else 0.0
    eta_d = 0.0 if (is_bollard or p_d_total <= 0.0) else (p_e / p_d_total)
    return {
        "propulsor_type": "waterjet_momentum_flux",
        "n_propellers": nj,
        "D_nozzle_m": d_n,
        "V_ship_ms": v_s,
        "V_inlet_ms": v_in,
        "V_jet_ms": v_jet,
        "jet_velocity_ratio_mu": mu_jet,
        "mass_flow_per_jet_kg_s": m_dot,
        "vol_flow_per_jet_m3_s": q_flow,
        "pump_head_m": head_m,
        "T_per_jet_N": t_unit,
        "T_total": t_total,
        "P_D_per_shaft": p_shaft,
        "P_D": p_d_total,
        "P_E_corrected": p_e,
        "w_T": w_wj,
        "t": t_wj,
        "eta_ideal_jet": eta_ideal,
        "eta_pump": float(eta_pump),
        "eta_D": eta_d,
    }


def powering(T: float, Q: float, n: float, D: float, rho: float, V: float, R_T0: float, F_D: float, ow: OpenWater,
             n_propellers: int = 1, nozzle_profile: Optional[str] = None, P_D_ratio: float = 1.0) -> Dict[str, Any]:
    """The self-propulsion point's quantities: P_D, t, w_T (thrust identity), J_T, eta_0, eta_R, eta_H, eta_D.  T, Q, n,
    J, w_T and the open-water quantities are each propeller's; R_T0, F_D, P_E and t the whole ship's: t from the total
    thrust N T, the delivered power P_D in total (``P_D_per_shaft`` each)."""
    N = max(int(n_propellers), 1)
    denom_t = rho * n * n * (D ** 4)
    denom_q = rho * n * n * (D ** 5)
    KT_b = T / denom_t if denom_t > 0.0 else 0.0
    KQ_b = Q / denom_q if denom_q > 0.0 else 0.0
    J_T = ow.j_from_kt(KT_b) if denom_t > 0.0 else 0.0
    V_A = J_T * n * D
    is_bollard = abs(float(V)) <= 1.0e-9
    w_T = 0.0 if is_bollard else (1.0 - V_A / V)
    t = (N * T - (R_T0 - F_D)) / (N * T) if T > 0 else (0.0 if is_bollard else float("nan"))
    KQ_ow = ow.kq(J_T)
    eta_0 = (0.0 if is_bollard else J_T * KT_b / (2.0 * math.pi * KQ_ow)) if KQ_ow > 0 else float("nan")
    eta_R = KQ_ow / KQ_b if KQ_b > 0 else float("nan")
    eta_H = ((1.0 - t) if is_bollard else ((1.0 - t) / (1.0 - w_T) if w_T < 1.0 else float("nan")))
    eta_D = 0.0 if is_bollard else (eta_0 * eta_H * eta_R)
    eta_d_bollard = float(((max(KT_b, 0.0) / math.pi) ** 1.5) / (2.0 * KQ_b)) if KQ_b > 0.0 else 0.0
    P_shaft = 2.0 * math.pi * n * Q
    P_D = N * P_shaft
    P_E = (R_T0 - F_D) * V
    tau_rot = kort_nozzle_thrust_fraction(0.0 if is_bollard else J_T, nozzle_profile=nozzle_profile, P_D=P_D_ratio)
    out_p = {"n": n, "rpm": 60.0 * n, "T": T, "Q": Q, "P_D": P_D, "P_D_per_shaft": P_shaft, "T_total": N * T, "n_propellers": N,
             "KT_behind": KT_b, "KQ_behind": KQ_b, "J_T": J_T, "V_A": V_A, "w_T": w_T,
             "t": t, "eta_0": eta_0, "eta_R": eta_R, "eta_H": eta_H, "eta_D": eta_D,
             "eta_d_bollard": eta_d_bollard, "P_E_corrected": P_E,
             "eta_D_from_powers": (0.0 if is_bollard else P_E / P_D) if P_D > 0 else float("nan"), "R_T0": R_T0, "F_D": F_D}
    if tau_rot < 0.9999:
        out_p.update(
            nozzle_profile=str(nozzle_profile),
            tau_rotor_share=tau_rot,
            T_rotor=tau_rot * T,
            T_nozzle=(1.0 - tau_rot) * T,
        )
    return out_p
# --------------------------------------------------------------------------------------
# to the ship: the ITTC-78 performance prediction, and the B-series Reynolds correction
# --------------------------------------------------------------------------------------
# the Wageningen B-series' blade at 0.7 R (series tables: chord c Z / (D A_E/A_0), thickness t / D = A - B Z), for 4 to
# 7 blades; the three-bladed series has a table of its own, not at hand, and the same values are used with a note
BSERIES_CHORD_07 = 2.144
BSERIES_THICKNESS_07 = (0.0216, 0.0015)
K_P_DEFAULT = 30.0e-6                                     # blade roughness of the ship's propeller [m], ITTC-78
W_R_DEFAULT = 0.04                                        # the rudder's share of the wake, ITTC-78


def bseries_kt_kq(Z: int, AE_A0: float, P_D: float, J: float) -> Tuple[float, float]:
    """K_T and K_Q of the B-series polynomials at one J (Re 2e6), evaluated exactly."""
    c = bseries_coefficients()
    kt = sum(C * J ** s * P_D ** t * AE_A0 ** u * Z ** v for C, s, t, u, v in c["kt"])
    kq = sum(C * J ** s * P_D ** t * AE_A0 ** u * Z ** v for C, s, t, u, v in c["kq"])
    return float(kt), float(kq)


def bseries_reynolds_delta(Z: int, AE_A0: float, P_D: float, J: float, Re: float) -> Tuple[float, float]:
    """Oosterveld and van Oossanen (1975): the corrections dK_T and dK_Q added to the B-series polynomials (which hold at
    Re 2e6) for a Reynolds number above 2e6, Re based on the chord and the section's speed at 0.75 R.  The bracket is
    log10(Re) - 0.301.  Zero at and below 2e6.  Coefficients checked against two transcriptions (Carlton; a typed table
    in Biven 2009) and against a printed program output (Z 4, A_E/A_0 0.6293, P/D 0.8171, J 0.5408, Re 3.68e7:
    K_T 0.1615, K_Q 0.02205)."""
    if not Re or Re <= 2.0e6:
        return 0.0, 0.0
    L = math.log10(float(Re)) - 0.301
    A, P, Zf, Jf = float(AE_A0), float(P_D), float(Z), float(J)
    dkt = (0.000353485 - 0.00333758 * A * Jf ** 2 - 0.00478125 * A * P * Jf + 0.000257792 * L ** 2 * A * Jf ** 2
           + 0.0000643192 * L * P ** 6 * Jf ** 2 - 0.0000110636 * L ** 2 * P ** 6 * Jf ** 2 - 0.0000276305 * L ** 2 * Zf * A * Jf ** 2
           + 0.0000954 * L * Zf * A * P * Jf + 0.0000032049 * L * Zf ** 2 * A * P ** 3 * Jf)
    dkq = (-0.000591412 + 0.00696898 * P - 0.0000666654 * Zf * P ** 6 + 0.0160818 * A ** 2 - 0.000938091 * L * P
           - 0.00059593 * L * P ** 2 + 0.0000782099 * L ** 2 * P ** 2 + 0.0000052199 * L * Zf * A * Jf ** 2
           - 0.00000088528 * L ** 2 * Zf * A * P * Jf + 0.0000230171 * L * Zf * P ** 6 - 0.00000184341 * L ** 2 * Zf * P ** 6
           - 0.00400252 * L * A ** 2 + 0.000220915 * L ** 2 * A ** 2)
    return float(dkt), float(dkq)


def bseries_section_07(Z: int, AE_A0: float) -> Dict[str, float]:
    """The B-series blade section at 0.7 R relative to the diameter: chord c/D, thickness t/D and t/c."""
    c = BSERIES_CHORD_07 * float(AE_A0) / float(Z)
    t = BSERIES_THICKNESS_07[0] - BSERIES_THICKNESS_07[1] * float(Z)
    return {"c_over_D": c, "t_over_D": t, "t_over_c": t / c}


def ittc78_delta_k(P_D: float, c_over_D: float, t_over_c: float, Z: int, chord_ship: float, Re_model: float,
                   k_p: float = K_P_DEFAULT) -> Dict[str, float]:
    """ITTC-78 (7.5-02-03-01.4, 2021): the scale effect on the open-water curve from the blade-section drag at 0.7 R.
    K_TS = K_TM - dK_T, K_QS = K_QM - dK_Q with dK_T = -dC_D 0.3 (P/D)(c Z / D), dK_Q = dC_D 0.25 (c Z / D),
    dC_D = C_DM - C_DS, C_DM = 2 (1 + 2 t/c) [0.044 Re^(-1/6) - 5 Re^(-2/3)] at the open-water test's Reynolds number,
    C_DS = 2 (1 + 2 t/c) (1.89 + 1.62 log10(c / k_p))^(-2.5) for the ship's blade (fully rough)."""
    f = 2.0 * (1.0 + 2.0 * float(t_over_c))
    c_dm = f * (0.044 / float(Re_model) ** (1.0 / 6.0) - 5.0 / float(Re_model) ** (2.0 / 3.0))
    c_ds = f * (1.89 + 1.62 * math.log10(float(chord_ship) / float(k_p))) ** -2.5
    d_cd = c_dm - c_ds
    czd = float(c_over_D) * float(Z)
    return {"C_DM": c_dm, "C_DS": c_ds, "dC_D": d_cd, "dKT": -d_cd * 0.3 * float(P_D) * czd, "dKQ": d_cd * 0.25 * czd}


def full_scale_wake(w_TM: float, t: float, one_plus_k: float, C_FS: float, C_FM: float, dC_F: float, w_R: float = W_R_DEFAULT) -> float:
    """w_TS = (t + w_R) + (w_TM - t - w_R) [(1+k) C_FS + dC_F] / [(1+k) C_FM], at most w_TM (ITTC-78).
    When ``w_TM <= t + w_R`` (low-wake transom twin-screw or negative orbital wake), wake is potential-dominated and Froude-invariant."""
    if float(w_TM) <= float(t) + float(w_R):
        return float(w_TM)
    w = (t + w_R) + (w_TM - t - w_R) * (one_plus_k * C_FS + dC_F) / max(one_plus_k * C_FM, 1e-12)
    return float(min(w, w_TM))


def _solve_load(kt_of, load: float, j_lo: float, j_hi: float) -> Optional[float]:
    """The advance ratio where K_T(J) / J^2 equals the propeller loading (it falls with J)."""
    f = lambda J: kt_of(J) / (J * J) - load  # noqa: E731
    a, b = max(j_lo, 1e-3), j_hi
    if f(a) < 0 or f(b) > 0:
        return None
    for _ in range(200):
        m = 0.5 * (a + b)
        if f(m) > 0:
            a = m
        else:
            b = m
        if b - a < 1e-12:
            break
    return 0.5 * (a + b)


def propeller_inputs(cfg: dict, saved: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """What the scale correction needs of the propeller: the pitch ratio, the blade section at 0.7 R and the Reynolds
    number of the open-water test; from ``saved`` (``p['disk_propeller']`` when the run redesigned its disk propeller),
    else from the B-series' tables or given with a table of the curve
    (propeller.open_water: P_D, Z, chord_07_over_D, thickness_07_over_c, test_reynolds).  None of a value not known."""
    if saved and saved.get("source") == "synthesized_blade":
        ow_s = ((cfg.get("propeller") or {}).get("open_water") or {})
        z_s = int(saved.get("Z") or ow_s.get("Z") or 5)
        ae_s = float(saved.get("AE_A0") or ow_s.get("AE_A0") or 0.65)
        pd_s = float(saved.get("P_D") or ow_s.get("P_D") or 1.0)
        sec_fb = bseries_section_07(max(3, min(z_s, 7)), ae_s)
        return {
            "bseries": False,
            "Z": z_s,
            "AE_A0": ae_s,
            "P_D": pd_s,
            "c_over_D": ow_s.get("chord_07_over_D") or sec_fb["c_over_D"],
            "t_over_c": ow_s.get("thickness_07_over_c") or sec_fb["t_over_c"],
            "Re_model": ow_s.get("test_reynolds") or 2.0e6,
            "curve_scale": ow_s.get("curve_scale"),
            "note": "synthesized 3D wake-adapted blade section at 0.7 R",
        }
    if saved and saved.get("Z") is not None and saved.get("AE_A0") is not None and saved.get("P_D") is not None:
        Z, A, P = int(saved["Z"]), float(saved["AE_A0"]), float(saved["P_D"])
        sec = bseries_section_07(Z, A)
        return {
            "bseries": True,
            "Z": Z,
            "AE_A0": A,
            "P_D": P,
            "c_over_D": sec["c_over_D"],
            "t_over_c": sec["t_over_c"],
            "Re_model": 2.0e6,
            "note": ("B-series blade at 0.7 R from the redesigned disk propeller"
                     + (" (the three-bladed series' own chord table was not at hand: the four-to-seven-bladed values are used)" if Z == 3 else "")),
        }
    ow = ((cfg.get("propeller") or {}).get("open_water") or {})
    src = str(ow.get("source") or "table").lower()
    out: Dict[str, Any] = {"bseries": src in ("bseries", "b-series", "wageningen")}
    if out["bseries"]:
        Z, A, P = int(ow.get("Z") or 4), float(ow.get("AE_A0") or 0.55), float(ow.get("P_D") or 1.0)
        sec = bseries_section_07(Z, A)
        out.update(Z=Z, AE_A0=A, P_D=P, c_over_D=sec["c_over_D"], t_over_c=sec["t_over_c"], Re_model=2.0e6,
                   note=("B-series blade at 0.7 R from the series tables" + (" (the three-bladed series' own chord table was not at hand: "
                                                                             "the four-to-seven-bladed values are used)" if Z == 3 else "")))
    else:
        out.update(Z=ow.get("Z"), P_D=ow.get("P_D"), c_over_D=ow.get("chord_07_over_D"), t_over_c=ow.get("thickness_07_over_c"),
                   Re_model=ow.get("test_reynolds"), curve_scale=ow.get("curve_scale"),
                   note="the blade section and the test's Reynolds number given with the curve")
    return out


def ship_powering(p: Dict[str, Any], res: Dict[str, Any], params: dict, cfg: dict, ow: "OpenWater") -> Optional[Dict[str, Any]]:
    """The ship's powering from the model's self-propulsion point by the ITTC-78 method (7.5-02-03-01.4, 2021):
    t and eta_R as the model's; w_TS from w_TM; the open-water curve corrected for the blade-section drag at 0.7 R; the
    ship's loading K_T/J^2 = (1/N_P) S_S C_TS / (2 D_S^2 (1-t)(1-w_TS)^2) gives each propeller's J_TS, then n_S, T_S, Q_S
    and P_DS of each propeller; eta_D = P_E / (N_P P_DS).  Twin screws on open shafts: w_TS = w_TM, as the procedure says
    is common (2.4.4: the scale effect on the wake is usually small); powering.twin_wake_scaling: true scales it as for a
    single screw (the procedure's advice for a twin skeg).
    None when the run has no ship-scale extrapolation (it is at ship scale: the point is the ship's)."""
    e = (res or {}).get("ittc78") or {}
    if not e or not e.get("C_TS") or float(e.get("scale") or 1.0) <= 1.0 + 1e-12:
        return None
    for k in ("one_plus_k", "speed_ship", "wetted_area_ship", "rho_ship"):
        if e.get(k) is None:
            raise ValueError(f"the resistance's extrapolation lacks {k} (post-process the run again)")
    lam = float(e["scale"])
    pcfg = (cfg.get("powering") or {})
    w_R = float(pcfg.get("rudder_wake") if pcfg.get("rudder_wake") is not None else W_R_DEFAULT)
    k_p = float(pcfg.get("blade_roughness") or K_P_DEFAULT)
    t, w_TM = float(p["t"]), float(p["w_T"])
    eta_R = float(p.get("eta_R")) if p.get("eta_R") is not None and p.get("eta_R") == p.get("eta_R") else 1.0
    dp = p.get("disk_propeller") if isinstance(p.get("disk_propeller"), dict) else None
    D_M = float(p.get("D") or (dp or {}).get("D_model") or (params.get("propeller") or {})["diameter"])
    if dp and dp.get("Z") and dp.get("AE_A0") and dp.get("P_D") and dp.get("source") != "synthesized_blade":
        ow_dp = bseries(int(dp["Z"]), float(dp["AE_A0"]), float(dp["P_D"]), strict=False)
        if str(getattr(ow, "source", "")).startswith("B") and ow.source != ow_dp.source:
            ow = ow_dp
    D_S, V_S, S_S, rho_S = lam * D_M, float(e["speed_ship"]), float(e["wetted_area_ship"]), float(e["rho_ship"])
    N = max(int(p.get("n_propellers") or 1), 1)                 # each propeller carries 1/N of the ship's thrust
    if abs(V_S) <= 1e-9:
        # Static bollard Froude scaling (J = 0)
        n_S = float(p.get("n") or 0.0) / math.sqrt(max(lam, 1.0))
        kt0, kq0 = ow.kt(0.0), ow.kq(0.0)
        T_S = kt0 * rho_S * (n_S ** 2) * (D_S ** 4)
        Q_S = (kq0 / max(eta_R, 1e-6)) * rho_S * (n_S ** 2) * (D_S ** 5)
        P_DS_shaft = 2.0 * math.pi * n_S * Q_S
        return {
            "method": "ITTC-78 static bollard Froude scaling (J = 0)",
            "scale": lam, "V_S": 0.0, "D_S": D_S, "S_S": S_S, "rho_S": rho_S, "C_TS": 0.0,
            "t": t, "w_TM": 0.0, "w_TS": 0.0, "w_TS_rule": "static bollard (V_S = 0)", "w_R": w_R, "eta_R": eta_R,
            "load_KT_J2": None, "J_TS": 0.0, "KT_S": kt0, "KQ_S": kq0,
            "n": n_S, "rpm": 60.0 * n_S, "T_S": T_S, "Q_S": Q_S,
            "P_DS": N * P_DS_shaft, "P_DS_per_shaft": P_DS_shaft, "n_propellers": N, "P_ES": 0.0,
            "eta_0": 0.0, "eta_H": 1.0 - t, "eta_D": 0.0,
            "eta_d_bollard": float(((max(kt0, 0.0) / math.pi) ** 1.5) / (2.0 * max(kq0, 1e-9))),
            "curve_correction": "static bollard J=0", "dK": {"dKT": 0.0, "dKQ": 0.0},
        }
    skegs = bool((((params.get("features") or {}).get("skegs")) or {}).get("present"))
    scale_twin = pcfg.get("twin_wake_scaling")
    if scale_twin is None or str(scale_twin).lower() == "auto":       # automatic: scaled for a twin skeg found on the hull
        scale_twin = skegs
    if N >= 2 and not scale_twin:
        w_TS = w_TM                                             # twin screws, open shafts: no scale effect (ITTC 7.5-02-03-01.4, 2.4.4)
        w_rule = "w_TS = w_TM: twin screws on open shafts (ITTC 7.5-02-03-01.4, 2.4.4)"
    else:
        w_TS = full_scale_wake(w_TM, t, float(e["one_plus_k"]), float(e["C_FS"]), float(e["C_FM"]), float(e["delta_C_F"]), w_R)
        w_rule = "w_TS from w_TM by the ITTC-78 scaling" + ((" (twin skegs found on the hull: scaled as for a single screw, as the "
                                                             "procedure advises for a twin skeg)" if skegs else
                                                             " (powering.twin_wake_scaling: a twin skeg)") if N >= 2 else "")
    load = S_S * float(e["C_TS"]) / (2.0 * N * D_S ** 2 * (1.0 - t) * (1.0 - w_TS) ** 2)
    pin = propeller_inputs(cfg, saved=dp)
    dk = {"dKT": 0.0, "dKQ": 0.0}
    missing = [k for k in ("P_D", "c_over_D", "t_over_c", "Z", "Re_model") if pin.get(k) in (None, "")]
    if str(pin.get("curve_scale") or "").lower() == "ship":
        corr = f"none: open-water curve already evaluated at full-scale ship Reynolds number (Re {float(pin.get('Re_model') or 1.0e7):.3g})"
    elif missing:
        corr = "none: the curve's blade section or test Reynolds number is not given (" + ", ".join(missing) + ")"
    else:
        dk = ittc78_delta_k(float(pin["P_D"]), float(pin["c_over_D"]), float(pin["t_over_c"]), int(pin["Z"]), float(pin["c_over_D"]) * D_S,
                            float(pin["Re_model"]), k_p)
        corr = (f"ITTC-78 at 0.7 R: dK_T {dk['dKT']:+.5f}, dK_Q {dk['dKQ']:+.6f} (C_DM {dk['C_DM']:.5f} at Re {float(pin['Re_model']):.3g}, "
                f"C_DS {dk['C_DS']:.5f}, k_p {k_p * 1e6:g} um); {pin['note']}")
        if float(pin["Re_model"]) < 2.0e5:
            corr += "; the open-water test's Reynolds number is below the 2e5 the procedure asks for"

    def kts(J):
        return ow.kt(J) - dk["dKT"]

    def kqs(J):
        return ow.kq(J) - dk["dKQ"]
    j_hi = float(ow.J[-1])
    for J in np.linspace(float(ow.J[0]), float(ow.J[-1]), 400):
        if kts(J) <= 0:
            j_hi = float(J)
            break
    J_TS = _solve_load(kts, load, max(float(ow.J[0]), 1e-3), j_hi)
    if J_TS is None:
        raise ValueError(f"the ship's propeller loading K_T/J^2 = {load:.4g} lies outside the open-water curve")
    KT, KQ = kts(J_TS), kqs(J_TS)
    n_S = (1.0 - w_TS) * V_S / (J_TS * D_S)
    T_S = KT * rho_S * n_S ** 2 * D_S ** 4
    Q_S = KQ / eta_R * rho_S * n_S ** 2 * D_S ** 5
    P_DS_shaft = 2.0 * math.pi * n_S * Q_S
    P_DS = N * P_DS_shaft
    P_ES = float(e["C_TS"]) * 0.5 * rho_S * V_S ** 3 * S_S
    out = {"method": ("ITTC-78 (7.5-02-03-01.4, 2021): its wake, propeller-correction and loading formulas, with the resistance "
                      "extrapolation's C_TS (the 1978 roughness allowance, C_A 0" + (", the air resistance" if e.get("C_AA") else ", no air resistance")
                      + f", 1+k {float(e['one_plus_k']):.4g} ({e.get('one_plus_k_source', 'Holtrop')}))"), "scale": lam, "V_S": V_S, "D_S": D_S, "S_S": S_S, "rho_S": rho_S, "C_TS": float(e["C_TS"]),
           "t": t, "w_TM": w_TM, "w_TS": w_TS, "w_TS_rule": w_rule, "w_R": w_R, "eta_R": eta_R, "load_KT_J2": load, "J_TS": J_TS, "KT_S": KT, "KQ_S": KQ,
           "n": n_S, "rpm": 60.0 * n_S, "T_S": T_S, "Q_S": Q_S, "P_DS": P_DS, "P_DS_per_shaft": P_DS_shaft, "n_propellers": N, "P_ES": P_ES,
           "eta_0": J_TS * KT / (2.0 * math.pi * KQ), "eta_H": (1.0 - t) / (1.0 - w_TS), "eta_D": P_ES / P_DS if P_DS > 0 else float("nan"),
           "curve_correction": corr, "dK": dk}
    if pin.get("bseries"):                                  # the cross-check: the series' own Reynolds correction at the ship's Re
        from . import naval_arch as na

        nu_S = float(e.get("mu_ship") or na.MU_SEA_15C) / rho_S
        Z, A, P = int(pin["Z"]), float(pin["AE_A0"]), float(pin["P_D"])
        c75 = 2.073 * A * D_S / Z                            # the series' chord at 0.75 R, the Reynolds number's reference
        n_b = n_S
        J_b = J_TS
        for _ in range(30):
            Re75 = c75 * math.sqrt((J_b * n_b * D_S) ** 2 + (0.75 * math.pi * n_b * D_S) ** 2) / nu_S

            def kt_b(J, _re=Re75):
                return bseries_kt_kq(Z, A, P, J)[0] + bseries_reynolds_delta(Z, A, P, J, _re)[0]
            J_new = _solve_load(kt_b, load, 1e-3, j_hi + 0.2)
            if J_new is None:
                break
            n_new = (1.0 - w_TS) * V_S / (J_new * D_S)
            done = abs(n_new - n_b) < 1e-9 * n_b
            J_b, n_b = J_new, n_new
            if done:
                break
        else:
            J_new = J_b
        if J_new is not None:
            kq_b = bseries_kt_kq(Z, A, P, J_b)[1] + bseries_reynolds_delta(Z, A, P, J_b, Re75)[1]
            out.update(rpm_bseries_reynolds=60.0 * n_b, J_bseries_reynolds=J_b, Re_075_ship=Re75,
                       P_DS_bseries_reynolds_per_shaft=2.0 * math.pi * n_b * kq_b / eta_R * rho_S * n_b ** 2 * D_S ** 5,
                       P_DS_bseries_reynolds=N * 2.0 * math.pi * n_b * kq_b / eta_R * rho_S * n_b ** 2 * D_S ** 5)   # all shafts, as P_DS
    return out
