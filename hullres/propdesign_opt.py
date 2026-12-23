"""
propdesign_opt.py — the Wageningen B-series operating point that serves a required thrust best.

    optimum_for_diameter(T, V_A, D, rho, Z, AE_A0)   -> the pitch ratio and rate of revolutions of best efficiency
    optimum_for_rpm(T, V_A, n, rho, Z, AE_A0, D_max) -> the diameter (at most D_max) and pitch ratio of best efficiency

Both search the pitch ratio over the series' range (0.5 to 1.4) for the highest open-water efficiency eta_0 at the
loading the thrust asks for, with the series' polynomials evaluated exactly (``propeller.bseries_kt_kq``): a coarse
scan, then a golden-section refinement around the best point.  The speed of advance is the effective one (behind the
hull), so the efficiencies are the open-water ones at that inflow.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

from . import propeller as pr

PD_RANGE = (0.5, 1.4)


RE_BSERIES_THRESHOLD = 2.0e6


def _eta_d_bollard_from_kt_kq(kt: float, kq: float) -> float:
    """Bendemann static bollard merit coefficient ``((K_T / pi)^(3/2)) / (2 K_Q)``."""
    return float(((max(float(kt), 0.0) / math.pi) ** 1.5) / (2.0 * float(kq))) if kq > 0.0 else 0.0


def _re_075(Z: int, AE: float, J: float, V_A: float, D: float, nu: float, n: Optional[float] = None) -> float:
    n_use = float(n) if (n is not None and n > 0.0) else (float(V_A) / (float(J) * float(D)) if (J > 1.0e-9 and D > 0.0) else 0.0)
    c75 = 2.073 * float(AE) * float(D) / float(Z)
    va_pos = max(float(V_A), 0.0)
    v75 = math.sqrt(va_pos * va_pos + (0.75 * math.pi * n_use * float(D)) ** 2)
    return c75 * v75 / float(nu)


def _kt_kq(
    Z: int,
    AE: float,
    PD: float,
    J: float,
    V_A: float = 0.0,
    D: float = 0.0,
    nu: Optional[float] = None,
    reynolds_correction: bool = False,
    n: Optional[float] = None,
) -> Tuple[float, float]:
    kt, kq = pr.bseries_kt_kq(Z, AE, PD, J)
    has_kinematics = (V_A > 0.0 and J > 1.0e-9) or (n is not None and n > 0.0)
    if reynolds_correction and nu and nu > 0.0 and D > 0.0 and has_kinematics:
        re75 = _re_075(Z, AE, J, V_A, D, nu, n=n)
        if re75 > RE_BSERIES_THRESHOLD:
            dkt, dkq = pr.bseries_reynolds_delta(Z, AE, PD, J, re75)
            kt += dkt
            kq += dkq
    return kt, kq


def j_for_load(
    Z: int,
    AE: float,
    PD: float,
    load: float,
    *,
    V_A: float = 0.0,
    D: float = 0.0,
    nu: Optional[float] = None,
    reynolds_correction: bool = False,
) -> Optional[float]:
    """The advance ratio where K_T(J)/J^2 equals ``load`` (K_T/J^2 falls with J) for one pitch ratio, or None when the
    load is beyond what this propeller gives before zero thrust."""
    def kt(J):
        return _kt_kq(Z, AE, PD, J, V_A=V_A, D=D, nu=nu, reynolds_correction=reynolds_correction)[0]
    j_hi = 0.02
    while j_hi < 2.0 and kt(j_hi) > 0:
        j_hi += 0.02
    return pr._solve_load(kt, load, 1e-3, max(j_hi - 0.02, 2e-3) if kt(j_hi) <= 0 else j_hi)


def _point(
    Z: int,
    AE: float,
    PD: float,
    J: float,
    V_A: float,
    D: float,
    rho: float,
    nu: Optional[float] = None,
    reynolds_correction: bool = False,
    n_override: Optional[float] = None,
) -> Dict[str, Any]:
    n = float(n_override) if (n_override is not None and n_override > 0.0) else (float(V_A) / (float(J) * float(D)))
    kt, kq = _kt_kq(Z, AE, PD, J, V_A=V_A, D=D, nu=nu, reynolds_correction=reynolds_correction, n=n)
    eta_0 = (0.0 if abs(float(J)) <= 1.0e-12 else J * kt / (2.0 * math.pi * kq)) if kq > 0 else float("nan")
    if abs(float(J)) <= 1.0e-12:
        eta_bp = _eta_d_bollard_from_kt_kq(kt, kq)
    else:
        kt0, kq0 = _kt_kq(Z, AE, PD, 0.0, V_A=0.0, D=D, nu=nu, reynolds_correction=reynolds_correction, n=n)
        eta_bp = _eta_d_bollard_from_kt_kq(kt0, kq0)
    out = {"Z": Z, "AE_A0": AE, "P_D": PD, "J": J, "KT": kt, "KQ": kq, "eta_0": eta_0, "eta_d_bollard": eta_bp,
           "D": D, "n": n, "rpm": 60.0 * n, "T": kt * rho * n * n * D ** 4, "Q": kq * rho * n * n * D ** 5,
           "P_D_W": 2.0 * math.pi * n * kq * rho * n * n * D ** 5}
    if nu and nu > 0.0:
        re75 = _re_075(Z, AE, J, V_A, D, nu, n=n)
        out["Re_075R"] = re75
        out["reynolds_corrected"] = bool(reynolds_correction and re75 > RE_BSERIES_THRESHOLD)
    return out


def _golden(f: Callable[[float], float], a: float, b: float, tol: float = 1e-6) -> float:
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def _best(eta: Callable[[float], float], lo: float = PD_RANGE[0], hi: float = PD_RANGE[1], n: int = 37) -> float:
    """The pitch ratio of the highest efficiency: a scan, then golden section in the bracket around its best point."""
    grid = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    vals = [eta(x) for x in grid]
    k = max(range(n), key=lambda i: vals[i] if vals[i] == vals[i] else -1.0)
    a, b = grid[max(0, k - 1)], grid[min(n - 1, k + 1)]
    return _golden(eta, a, b, 1e-6)


def optimum_for_diameter(
    T: float,
    V_A: float,
    D: float,
    rho: float,
    Z: int,
    AE: float,
    *,
    nu: Optional[float] = None,
    reynolds_correction: bool = False,
) -> Optional[Dict[str, Any]]:
    """At a given diameter: the pitch ratio and rate of revolutions of the highest eta_0 (or bollard merit at J -> 0)
    that give the thrust T at V_A."""
    if T <= 0.0 or D <= 0.0 or rho <= 0.0:
        return None
    if V_A <= 1.0e-6:
        def _bollard_n_kt_kq(PD: float) -> Optional[Tuple[float, float, float]]:
            kt0, kq0 = pr.bseries_kt_kq(Z, AE, PD, 0.0)
            if kt0 <= 0.0 or kq0 <= 0.0:
                return None
            n_est = math.sqrt(T / (rho * kt0 * (D ** 4)))
            if reynolds_correction and nu and nu > 0.0:
                for _ in range(3):
                    kt_c, kq_c = _kt_kq(Z, AE, PD, 0.0, V_A=0.0, D=D, nu=nu, reynolds_correction=True, n=n_est)
                    if kt_c <= 0.0 or kq_c <= 0.0:
                        break
                    n_est = math.sqrt(T / (rho * kt_c * (D ** 4)))
                    kt0, kq0 = kt_c, kq_c
            return n_est, kt0, kq0

        def eta_bp(PD: float) -> float:
            res = _bollard_n_kt_kq(PD)
            return _eta_d_bollard_from_kt_kq(res[1], res[2]) if res is not None else -1.0

        PD = _best(eta_bp)
        sol = _bollard_n_kt_kq(PD)
        if sol is None:
            return None
        out = _point(Z, AE, PD, 0.0, 0.0, D, rho, nu=nu, reynolds_correction=reynolds_correction, n_override=sol[0])
        out.update(load_KT_J2=0.0, mode="the diameter given (bollard J=0)")
        return out

    load = T / (rho * V_A * V_A * D * D)

    def eta(PD: float) -> float:
        J = j_for_load(Z, AE, PD, load, V_A=V_A, D=D, nu=nu, reynolds_correction=reynolds_correction)
        if J is None:
            return -1.0
        kt, kq = _kt_kq(Z, AE, PD, J, V_A=V_A, D=D, nu=nu, reynolds_correction=reynolds_correction)
        return J * kt / (2.0 * math.pi * kq) if kq > 0 else -1.0
    PD = _best(eta)
    J = j_for_load(Z, AE, PD, load, V_A=V_A, D=D, nu=nu, reynolds_correction=reynolds_correction)
    if J is None:
        return None
    out = _point(Z, AE, PD, J, V_A, D, rho, nu=nu, reynolds_correction=reynolds_correction)
    out.update(load_KT_J2=load, mode="the diameter given")
    return out


def optimum_for_rpm(
    T: float,
    V_A: float,
    n: float,
    rho: float,
    Z: int,
    AE: float,
    D_max: Optional[float] = None,
    *,
    nu: Optional[float] = None,
    reynolds_correction: bool = False,
) -> Optional[Dict[str, Any]]:
    """At a given rate of revolutions: the diameter (at most D_max) and pitch ratio of the highest eta_0 (or bollard
    merit at J -> 0) for thrust T."""
    if T <= 0.0 or n <= 0.0 or rho <= 0.0:
        return None
    if V_A <= 1.0e-6:
        def _bollard_d_kt_kq(PD: float) -> Optional[Tuple[float, float, float]]:
            kt0, kq0 = pr.bseries_kt_kq(Z, AE, PD, 0.0)
            if kt0 <= 0.0 or kq0 <= 0.0:
                return None
            d_est = (T / (rho * n * n * kt0)) ** 0.25
            if reynolds_correction and nu and nu > 0.0:
                for _ in range(3):
                    kt_c, kq_c = _kt_kq(Z, AE, PD, 0.0, V_A=0.0, D=d_est, nu=nu, reynolds_correction=True, n=n)
                    if kt_c <= 0.0 or kq_c <= 0.0:
                        break
                    d_est = (T / (rho * n * n * kt_c)) ** 0.25
                    kt0, kq0 = kt_c, kq_c
            return d_est, kt0, kq0

        def eta_bp_rpm(PD: float) -> float:
            res = _bollard_d_kt_kq(PD)
            if res is None:
                return -1.0
            if D_max is not None and res[0] > D_max * (1.0 + 1.0e-9):
                return -1.0
            return _eta_d_bollard_from_kt_kq(res[1], res[2])

        PD = _best(eta_bp_rpm)
        sol = _bollard_d_kt_kq(PD)
        if sol is None or (D_max is not None and sol[0] > D_max * (1.0 + 1.0e-9)):
            if D_max is None:
                return None
            out = optimum_for_diameter(T, 0.0, D_max, rho, Z, AE, nu=nu, reynolds_correction=reynolds_correction)
            if out:
                out["mode"] = "the rate given, the diameter limited by the room at the stern"
            return out
        out = _point(Z, AE, PD, 0.0, 0.0, sol[0], rho, nu=nu, reynolds_correction=reynolds_correction, n_override=n)
        out.update(mode="the rate of revolutions given (bollard J=0)")
        return out

    def _kt_at_j(PD: float, j_val: float) -> float:
        d_val = V_A / (n * j_val)
        return _kt_kq(Z, AE, PD, j_val, V_A=V_A, D=d_val, nu=nu, reynolds_correction=reynolds_correction)[0]

    def d_for(PD: float) -> Optional[float]:
        # T = K_T(J) rho n^2 D^4 with J = V_A / (n D): K_T(J) / J^4 = T n^2 / (rho V_A^4)
        c = T * n * n / (rho * V_A ** 4)
        # solve K_T(J) J^-4 = c by bisection on J (it falls with J)
        a, b = 1e-3, 1.8
        fa = _kt_at_j(PD, a) / a ** 4 - c
        fb = _kt_at_j(PD, b) / b ** 4 - c
        if fa < 0 or fb > 0:
            return None
        for _ in range(200):
            m = 0.5 * (a + b)
            if _kt_at_j(PD, m) / m ** 4 - c > 0:
                a = m
            else:
                b = m
        J = 0.5 * (a + b)
        return V_A / (n * J)

    def eta(PD: float) -> float:
        D = d_for(PD)
        if D is None or (D_max is not None and D > D_max * (1 + 1e-9)):
            return -1.0
        J = V_A / (n * D)
        kt, kq = _kt_kq(Z, AE, PD, J, V_A=V_A, D=D, nu=nu, reynolds_correction=reynolds_correction)
        return J * kt / (2.0 * math.pi * kq) if kq > 0 else -1.0
    PD = _best(eta)
    D = d_for(PD)
    if D is None or (D_max is not None and D > D_max * (1 + 1e-9)):
        if D_max is None:
            return None
        out = optimum_for_diameter(T, V_A, D_max, rho, Z, AE, nu=nu, reynolds_correction=reynolds_correction)
        if out:
            out["mode"] = "the rate given, the diameter limited by the room at the stern"
        return out
    out = _point(Z, AE, PD, V_A / (n * D), V_A, D, rho, nu=nu, reynolds_correction=reynolds_correction)
    out.update(mode="the rate of revolutions given")
    return out
