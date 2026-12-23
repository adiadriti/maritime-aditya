"""
units.py — numbers with the unit that suits their size, so the same caption, table or check reads well
for a 3 m model and a 300 m ship: millimetres for small lengths, metres otherwise; N, kN or MN; kg or t;
W, kW or MW.  Every function returns the text "value unit" (or "—" for None / NaN).
"""

from __future__ import annotations

import math
from typing import Optional


def _ok(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _num(x: float, sig: int) -> str:
    return f"{x:.{sig}g}"


def length(m, sig: int = 3, ref: Optional[float] = None) -> str:
    """A length: mm below 0.5 m (or when the reference length `ref`, e.g. L, is under 10 m and the value
    is under 1 m), otherwise m."""
    if not _ok(m):
        return "—"
    m = float(m)
    small = abs(m) < 0.5 or (ref is not None and _ok(ref) and float(ref) < 10.0 and abs(m) < 1.0)
    return f"{_num(1e3 * m, sig)} mm" if small else f"{_num(m, sig)} m"


def force(n, sig: int = 4) -> str:
    if not _ok(n):
        return "—"
    n = float(n)
    a = abs(n)
    if a >= 1e6:
        return f"{_num(n / 1e6, sig)} MN"
    if a >= 1e4:
        return f"{_num(n / 1e3, sig)} kN"
    return f"{_num(n, sig)} N"


def moment(nm, sig: int = 4) -> str:
    if not _ok(nm):
        return "—"
    nm = float(nm)
    a = abs(nm)
    if a >= 1e6:
        return f"{_num(nm / 1e6, sig)} MN·m"
    if a >= 1e4:
        return f"{_num(nm / 1e3, sig)} kN·m"
    return f"{_num(nm, sig)} N·m"


def mass(kg, sig: int = 4) -> str:
    if not _ok(kg):
        return "—"
    kg = float(kg)
    return f"{_num(kg / 1e3, sig)} t" if abs(kg) >= 1e4 else f"{_num(kg, sig)} kg"


def power(w, sig: int = 4) -> str:
    if not _ok(w):
        return "—"
    w = float(w)
    a = abs(w)
    if a >= 1e6:
        return f"{_num(w / 1e6, sig)} MW"
    if a >= 1e4:
        return f"{_num(w / 1e3, sig)} kW"
    return f"{_num(w, sig)} W"


def length_unit(ref_length: float) -> tuple:
    """(scale, unit) for an axis whose lengths are of the order of `ref_length` (m): (1000, 'mm') under 0.5 m."""
    return (1e3, "mm") if _ok(ref_length) and abs(float(ref_length)) < 0.5 else (1.0, "m")
