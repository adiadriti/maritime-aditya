"""
gci.py — grid-convergence index (Richardson extrapolation) for the mesh
refinement study.

Follows the procedure of Celik et al. (2008), "Procedure for Estimation and
Reporting of Uncertainty Due to Discretization in CFD Applications", ASME
J. Fluids Eng. 130, and the convergence classification of Stern et al. (2001)
used by the ITTC (7.5-03-01-01):

    h_i   = (V / N_i)^(1/3)                 representative cell size (3-D)
    r_21  = h_2 / h_1,  r_32 = h_3 / h_2    refinement ratios (1 = fine, 3 = coarse)
    e_21  = f_2 - f_1,  e_32 = f_3 - f_2
    R     = e_21 / e_32                     0 < R < ln(r_21)/ln(r_32) monotonic convergence,
                                            -1 < R < 0 oscillatory convergence,
                                            R >= ln(r_21)/ln(r_32) divergence, R <= -1 oscillatory divergence
    p     = [ ln(e_32/e_21) + q(p) ] / ln r_21,  q(p) = ln[(r_21^p - s)/(r_32^p - s)],  s = sign(e_32/e_21)
    f_ext = (r_21^p f_1 - f_2) / (r_21^p - 1)     (monotonic convergence / 2-grid only)
    GCI_fine = Fs |(f_1 - f_2)/f_1| / (r_21^p - 1),  Fs = 1.25 (3-grid monotonic) or 3.0 (p_limited / 2-grid)

For oscillatory convergence (-1 < R < 0), ITTC 7.5-03-01-01 §3.2 estimates the fine-grid uncertainty
from half the oscillation range U_SN = 0.5 (f_max - f_min) without Richardson extrapolation.
For divergence (R >= ln(r_21)/ln(r_32) or R <= -1), neither Richardson extrapolation nor GCI is meaningful
(f_ext = None, gci_fine = None).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence


@dataclass
class GCIResult:
    f: List[float]                 # fine, medium, coarse
    N: List[Optional[float]]
    h: List[float]
    r21: float
    r32: Optional[float]
    e21: float
    e32: Optional[float]
    R: Optional[float]
    condition: str
    p: Optional[float]
    p_limited: bool
    f_ext: Optional[float]
    e21_approx: float              # |f1 - f2| / |f1|
    e21_ext: Optional[float]       # |f_ext - f1| / |f_ext|
    gci_fine: Optional[float]      # relative (fraction of f1)
    gci_medium: Optional[float]
    asymptotic_ratio: Optional[float]   # gci_medium / (r21^p gci_fine) -> 1 in the asymptotic range
    uncertainty_fine: Optional[float]   # absolute, = gci_fine * |f1|
    notes: List[str] = field(default_factory=list)
    safety_factor: Optional[float] = None

    def as_dict(self) -> dict:
        return asdict(self)


def representative_size(N: float, volume: float = 1.0, dim: int = 3) -> float:
    return (volume / N) ** (1.0 / dim)


def _log_expm1(x: float) -> float:
    """Overflow- and cancellation-safe ``ln(exp(x) - 1)`` for ``x > 0``."""
    if x > 50.0:
        return x + math.log1p(-math.exp(-x))
    return math.log(math.expm1(x))


def _log1p_exp(x: float) -> float:
    """Overflow-safe ``ln(1 + exp(x))`` for any finite ``x``."""
    if x > 50.0:
        return x + math.log1p(math.exp(-x))
    if x < -50.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def observed_order(e21: float, e32: float, r21: float, r32: float, iterations: int = 100) -> float:
    """Safeguarded Brent root-finder for Celik et al. (2008) generalized unequal-grid observed order ``p``."""
    _ = iterations
    if e21 == 0.0:
        raise ZeroDivisionError("e21 must be non-zero")
    ratio = e32 / e21
    if not math.isfinite(ratio) or ratio == 0.0:
        raise ValueError("invalid difference ratio e32 / e21")
    ln_r21 = math.log(r21)
    ln_r32 = math.log(r32)
    if ln_r21 <= 0.0 or ln_r32 <= 0.0:
        raise ValueError("refinement ratios r21 and r32 must exceed 1")

    s = 1.0 if ratio > 0.0 else -1.0
    ln_ratio = math.log(abs(ratio))
    order_tol = 2.0e-12

    if abs(r21 - r32) <= 1.0e-12:
        p = ln_ratio / ln_r21
        return 2.0 if math.isclose(p, 2.0, rel_tol=0.0, abs_tol=order_tol) else p

    from scipy.optimize import brentq

    if s > 0.0:
        # As p -> 0+, ln(r21^p * (r32^p - 1) / (r21^p - 1)) -> -ln(ln(r21) / ln(r32)).
        # Positive p > 0 exists iff R = e21 / e32 < ln(r21) / ln(r32), i.e. ln_ratio + ln(ln_r21 / ln_r32) > 0.
        limit_zero = -ln_ratio - math.log(ln_r21 / ln_r32)
        if abs(limit_zero) <= 1.0e-15:
            return 0.0

        if limit_zero < 0.0:
            def _res_pos(pv: float) -> float:
                return pv * ln_r21 - ln_ratio - (_log_expm1(pv * ln_r21) - _log_expm1(pv * ln_r32))

            lo, hi = 1.0e-7, 100.0
            fa = _res_pos(lo)
            while fa >= 0.0 and lo > 1.0e-15:
                lo *= 0.1
                fa = _res_pos(lo)
            fb = _res_pos(hi)
            while fb <= 0.0 and hi < 1.0e4:
                hi *= 2.0
                fb = _res_pos(hi)
            if fa < 0.0 < fb:
                p = float(brentq(_res_pos, lo, hi, xtol=1.0e-13, maxiter=200))
                return 2.0 if math.isclose(p, 2.0, rel_tol=0.0, abs_tol=order_tol) else p
            return hi if fb <= 0.0 else 0.0

        # Diverging monotonic triplet (R > ln(r21) / ln(r32)): true exponent is strictly negative (p < 0).
        def _res_neg(pv: float) -> float:
            # For pv < 0, 1 - exp(pv * ln_r) = -expm1(pv * ln_r) > 0
            q_neg = math.log(-math.expm1(pv * ln_r21)) - math.log(-math.expm1(pv * ln_r32))
            return pv * ln_r21 - ln_ratio - q_neg

        lo_n, hi_n = -100.0, -1.0e-7
        fa_n, fb_n = _res_neg(lo_n), _res_neg(hi_n)
        while fb_n <= 0.0 and hi_n < -1.0e-15:
            hi_n *= 0.1
            fb_n = _res_neg(hi_n)
        while fa_n >= 0.0 and lo_n > -1.0e4:
            lo_n *= 2.0
            fa_n = _res_neg(lo_n)
        if fa_n < 0.0 < fb_n:
            return float(brentq(_res_neg, lo_n, hi_n, xtol=1.0e-13, maxiter=200))
        return lo_n if fa_n >= 0.0 else 0.0

    # s < 0 (oscillatory ratio < 0): strictly monotonic residual pv*ln_r21 - ln|ratio| - ln[(r21^pv + 1)/(r32^pv + 1)]
    def _res_osc(pv: float) -> float:
        return pv * ln_r21 - ln_ratio - (_log1p_exp(pv * ln_r21) - _log1p_exp(pv * ln_r32))

    if abs(ln_ratio) <= 1.0e-15:
        return 0.0
    if ln_ratio > 0.0:
        lo_o, hi_o = 1.0e-7, 100.0
        while _res_osc(lo_o) >= 0.0 and lo_o > 1.0e-15:
            lo_o *= 0.1
        while _res_osc(hi_o) <= 0.0 and hi_o < 1.0e4:
            hi_o *= 2.0
        if _res_osc(lo_o) < 0.0 < _res_osc(hi_o):
            p = float(brentq(_res_osc, lo_o, hi_o, xtol=1.0e-13, maxiter=200))
            return 2.0 if math.isclose(p, 2.0, rel_tol=0.0, abs_tol=order_tol) else p
        return hi_o
    lo_on, hi_on = -100.0, -1.0e-7
    if _res_osc(lo_on) < 0.0 < _res_osc(hi_on):
        return float(brentq(_res_osc, lo_on, hi_on, xtol=1.0e-13, maxiter=200))
    return -abs(ln_ratio) / ln_r21


def gci(f: Sequence[float], N: Optional[Sequence[float]] = None, h: Optional[Sequence[float]] = None, dim: int = 3,
        fs: Optional[float] = None, p_theoretical: float = 2.0, p_max: Optional[float] = None) -> GCIResult:
    """Richardson extrapolation / GCI for 2 or 3 solutions ordered fine -> coarse.

    Give either the cell counts ``N`` or the representative sizes ``h``; with
    neither, a refinement ratio of sqrt(2) between successive grids is assumed.
    ``fs`` defaults to 1.25 for clean 3-grid monotonic convergence and 3.0 when
    ``p_limited`` or ``n == 2`` (Roache / Celik safety factor).
    ``p_max`` (default 2 x p_theoretical) caps unrealistic observed orders, and
    ``0 < p < 0.5`` is clamped to 0.5 with ``p_limited = True``.
    """
    f = [float(x) for x in f]
    n = len(f)
    if n < 2:
        raise ValueError("at least two solutions are needed")
    notes: List[str] = []
    if h is None:
        if N is not None:
            h = [representative_size(float(x), 1.0, dim) for x in N]
        else:
            h = [math.sqrt(2.0) ** i for i in range(n)]
            notes.append("no cell counts given: a refinement ratio of sqrt(2) was assumed")
    h = [float(x) for x in h]
    Nl = [float(x) for x in N] if N is not None else [None] * n
    r21 = h[1] / h[0]
    if r21 <= 1.0:
        raise ValueError("solutions must be ordered fine -> coarse (h increasing: r21 <= 1)")
    e21 = f[1] - f[0]
    e21_approx = abs(e21 / f[0]) if f[0] != 0 else float("nan")
    p_max = p_max or 2.0 * p_theoretical
    p_limited = False
    p_min = 0.5

    if n >= 3:
        r32 = h[2] / h[1]
        if r32 <= 1.0:
            raise ValueError("solutions must be ordered fine -> coarse (h increasing: r32 <= 1)")
        e32 = f[2] - f[1]
        if abs(e21) < 1e-14 and abs(e32) < 1e-14:
            return GCIResult(
                f=f, N=Nl, h=h, r21=r21, r32=r32, e21=e21, e32=e32, R=0.0,
                condition="converged (identical solutions)", p=p_theoretical, p_limited=False,
                f_ext=f[0], e21_approx=0.0, e21_ext=0.0, gci_fine=0.0, gci_medium=0.0,
                asymptotic_ratio=1.0, uncertainty_fine=0.0, notes=notes, safety_factor=1.25,
            )
        R = e21 / e32 if abs(e32) > 0 else float("inf")
        r_limit = math.log(r21) / math.log(r32)
        if not math.isfinite(R) or R >= r_limit:
            notes.append(
                f"the fine-to-coarse change ratio exceeds the positive-order limit (R >= ln(r21)/ln(r32) = {r_limit:.3f}): Richardson extrapolation and GCI are undefined"
            )
            return GCIResult(
                f=f, N=Nl, h=h, r21=r21, r32=r32, e21=e21, e32=e32, R=R,
                condition="divergence", p=None, p_limited=True,
                f_ext=None, e21_approx=e21_approx, e21_ext=None, gci_fine=None, gci_medium=None,
                asymptotic_ratio=None, uncertainty_fine=None, notes=notes,
            )
        if R <= -1.0:
            notes.append("oscillatory divergence (R <= -1): oscillation grows with refinement; Richardson extrapolation and GCI are undefined")
            return GCIResult(
                f=f, N=Nl, h=h, r21=r21, r32=r32, e21=e21, e32=e32, R=R,
                condition="oscillatory divergence", p=None, p_limited=True,
                f_ext=None, e21_approx=e21_approx, e21_ext=None, gci_fine=None, gci_medium=None,
                asymptotic_ratio=None, uncertainty_fine=None, notes=notes,
            )
        if R < 0.0:
            # -1 < R < 0: oscillatory convergence (ITTC 7.5-03-01-01 §3.2)
            u_osc = 0.5 * (max(f) - min(f))
            gci_osc = (u_osc / abs(f[0])) if f[0] != 0 else None
            notes.append("oscillatory convergence (-1 < R < 0): uncertainty taken as half the range 0.5 * (f_max - f_min) per ITTC 7.5-03-01-01 §3.2; no Richardson extrapolation")
            return GCIResult(
                f=f, N=Nl, h=h, r21=r21, r32=r32, e21=e21, e32=e32, R=R,
                condition="oscillatory convergence", p=None, p_limited=True,
                f_ext=None, e21_approx=e21_approx, e21_ext=None, gci_fine=gci_osc, gci_medium=None,
                asymptotic_ratio=None, uncertainty_fine=u_osc, notes=notes,
            )
        # 0 <= R < ln(r21)/ln(r32): monotonic convergence
        condition = "monotonic convergence"
        if abs(e21) < 1e-14:
            p, p_limited = p_theoretical, True
        else:
            try:
                p = observed_order(e21, e32, r21, r32)
            except (ValueError, ArithmeticError):
                p = p_theoretical
                p_limited = True
            if not math.isfinite(p) or p <= 0.0:
                p, p_limited = p_theoretical, True
            elif p < p_min:
                notes.append(f"observed order {p:.2f} is below {p_min:g}; clamped to {p_min:g} with safety factor 3.0")
                p, p_limited = p_min, True
            elif p > p_max:
                notes.append(f"observed order {p:.2f} is unrealistically high; limited to {p_max:g}")
                p, p_limited = p_max, True
    else:
        r32, e32, R = None, None, None
        condition = "two grids only (theoretical order assumed)"
        p = p_theoretical
        p_limited = True

    fs_eff = float(fs) if fs is not None else (3.0 if (p_limited or n == 2) else 1.25)
    denom = r21**p - 1.0
    f_ext = (r21**p * f[0] - f[1]) / denom if denom != 0 else f[0]
    e21_ext = abs((f_ext - f[0]) / f_ext) if f_ext != 0 else float("nan")
    gci_fine = fs_eff * e21_approx / denom if denom != 0 else float("nan")
    gci_medium, asymptotic = None, None
    if n >= 3 and f[1] != 0 and r32 is not None:
        e32_approx = abs(e32 / f[1])
        d32 = r32**p - 1.0
        gci_medium = fs_eff * e32_approx / d32 if d32 != 0 else float("nan")
        if gci_fine and math.isfinite(gci_fine) and gci_fine > 0:
            asymptotic = gci_medium / (r21**p * gci_fine)
    u_fine = abs(gci_fine * f[0]) if (gci_fine is not None and math.isfinite(gci_fine)) else None
    return GCIResult(
        f=f, N=Nl, h=h, r21=r21, r32=r32, e21=e21, e32=e32, R=R, condition=condition, p=p, p_limited=p_limited,
        f_ext=f_ext, e21_approx=e21_approx, e21_ext=e21_ext, gci_fine=gci_fine, gci_medium=gci_medium,
        asymptotic_ratio=asymptotic, uncertainty_fine=u_fine, notes=notes, safety_factor=fs_eff,
    )


def _fmt(val: Optional[float], spec: str, suffix: str = "", prefix: str = "", scale: float = 1.0) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{prefix}{format(scale * float(val), spec)}{suffix}"


def summary_rows(res: GCIResult, name: str = "C_T") -> List[tuple]:
    p_str = "—" if res.p is None or not math.isfinite(res.p) else (f"{res.p:.2f}" + (" (limited)" if res.p_limited else ""))
    rows = [
        (f"{name} fine / medium / coarse", " / ".join(f"{x:.5g}" for x in res.f)),
        ("Cells fine / medium / coarse", " / ".join("—" if x is None else f"{x:.3g}" for x in res.N)),
        ("Refinement ratio r21 / r32", f"{res.r21:.3f} / {res.r32:.3f}" if res.r32 else f"{res.r21:.3f}"),
        ("Convergence ratio R", f"{res.R:.3f}" if res.R is not None and math.isfinite(res.R) else "—"),
        ("Condition", res.condition),
        ("Observed order p", p_str),
        (f"Extrapolated {name}", _fmt(res.f_ext, ".5g")),
        ("Relative error fine-medium", _fmt(res.e21_approx, ".2f", " %", scale=100.0)),
        ("GCI fine", _fmt(res.gci_fine, ".2f", " %", scale=100.0)),
        (f"Numerical uncertainty of {name} (fine)", _fmt(res.uncertainty_fine, ".3g", prefix="±")),
    ]
    if res.gci_medium is not None and math.isfinite(res.gci_medium):
        rows.append(("GCI medium", f"{100 * res.gci_medium:.2f} %"))
    if res.asymptotic_ratio is not None and math.isfinite(res.asymptotic_ratio):
        rows.append(("Asymptotic ratio (→ 1)", f"{res.asymptotic_ratio:.3f}"))
    return rows


def combined_verification_uncertainty(
    u_grid: Optional[float],
    u_time: float = 0.0,
    u_iter: float = 0.0,
    *,
    reference_value: Optional[float] = None,
) -> dict:
    """ITTC 7.5-03-01-01 §4 (Stern et al. 2001) combined numerical simulation uncertainty
    ``U_SN = sqrt(U_G^2 + U_T^2 + U_I^2)`` uniting spatial grid, physical time-step, and iterative uncertainties."""
    ug = abs(float(u_grid)) if (u_grid is not None and math.isfinite(float(u_grid))) else 0.0
    ut = abs(float(u_time)) if (u_time is not None and math.isfinite(float(u_time))) else 0.0
    ui = abs(float(u_iter)) if (u_iter is not None and math.isfinite(float(u_iter))) else 0.0
    u_sn2 = ug * ug + ut * ut + ui * ui
    u_sn = math.sqrt(u_sn2)
    if u_sn2 > 0.0:
        shares = {"grid": 100.0 * ug * ug / u_sn2, "time": 100.0 * ut * ut / u_sn2, "iterative": 100.0 * ui * ui / u_sn2}
        dominant = max(shares, key=shares.get)
    else:
        shares = {"grid": 0.0, "time": 0.0, "iterative": 0.0}
        dominant = "none"
    ref = abs(float(reference_value)) if (reference_value is not None and float(reference_value) != 0.0) else None
    u_sn_pct = (100.0 * u_sn / ref) if ref is not None else None
    return {
        "u_grid": ug,
        "u_time": ut,
        "u_iter": ui,
        "u_sn": u_sn,
        "U_SN": u_sn,
        "u_sn_pct": u_sn_pct,
        "U_SN_pct": u_sn_pct,
        "variance_shares_pct": shares,
        "dominant_source": dominant,
        "standard": "ITTC 7.5-03-01-01 (U_SN = sqrt(U_G^2 + U_T^2 + U_I^2))",
    }
