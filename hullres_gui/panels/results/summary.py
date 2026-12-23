"""Plain-English bottom-line summary and drag-swing table helpers for ResultsPanel."""

from __future__ import annotations

from hullres import sanity as sanity_mod

def _swing_table_rows(res: dict) -> list:
    """The results table's rows for the drag over its swing (min / mean / max of R_T and C_T); none for a result
    written before they were kept."""
    from hullres.post_pyfluent import swing_range

    s = swing_range(res.get("coefficients_period_mean") or {})
    if s is None:
        return []
    what = "whole swing" if s["whole"] else "last iterations (no whole swing)"
    return [
        (f"R_T over the {what}: min / mean / max [N]", " / ".join(f"{x:.4g}" for x in s["R_T"])),
        (f"C_T over the {what}: min / mean / max", " / ".join(f"{x:.5f}" for x in s["C_T"])),
    ]


def bottom_line(r: dict) -> str:
    """The post-processed run in plain sentences: the result, the baseline, how converged, y+, the free hull,
    the wake and the transom, with units that suit the size of the ship."""
    from hullres import units
    from hullres.convergence import narrative_from_state

    fs, hm = r.get("full_ship") or {}, r.get("holtrop_mennen") or {}
    sp = r.get("speed") or {}
    L = float((r.get("hydrostatics") or {}).get("LWL") or 1.0)
    out = []
    sv = sanity_mod.of(r)
    if sv["verdict"] != "plausible":                     # first, before any number is read as a result
        out.append(sv["summary"])
    if fs.get("C_T") is not None:
        out.append(
            f"C_T = {fs['C_T']:.4g} at Fn {float(sp.get('Fn') or fs.get('fn') or 0):.3g}: R_T {units.force(fs.get('R_total'))}, "
            f"P_E {units.power(fs.get('P_E'))} for the whole ship"
            + (f"; friction C_F {fs['C_F']:.4g} is {100 * fs['C_F'] / fs['C_T']:.0f} % of it" if fs.get("C_F") else "")
            + "."
        )
    pm = r.get("coefficients_period_mean") or {}
    from hullres.post_pyfluent import headline_note

    sw = headline_note(r, force=units.force)
    if sw:                                               # what the figures above are, and how far the drag swings
        out.append(sw[:-1] + (f" (C_T {pm['C_T_min']:.4g} to {pm['C_T_max']:.4g}, mean {pm['C_T']:.4g})." if pm.get("C_T_min") is not None else "."))
    elif pm.get("C_T") is not None and pm.get("u_i_pct") is not None:
        out.append(f"Averaged over whole periods of the drag's oscillation, C_T = {pm['C_T']:.4g} ± {pm['u_i_pct']:.2f} % (iterative uncertainty).")
    if hm.get("C_T") and fs.get("C_T"):
        out.append(f"Holtrop-Mennen gives {hm['C_T']:.4g} (CFD {100 * (fs['C_T'] / hm['C_T'] - 1):+.1f} %).")
    cv = r.get("convergence") or {}
    said = narrative_from_state(cv)
    if said:
        out.append(said[0])
        if len(said) > 1 and not said[1].startswith("The stop policy"):
            out.append(said[1])
    yp = ((r.get("yplus") or {}).get("stats")) or {}
    if yp.get("area_weighted_mean") is not None:
        out.append(
            f"Wall y+ averages {yp['area_weighted_mean']:.0f}"
            + (f"; {100 * yp['fraction_in_band']:.0f} % of the wetted hull lies in the target band" if yp.get("fraction_in_band") is not None else "")
            + (f" ({r['yplus'].get('verdict')})" if (r.get("yplus") or {}).get("verdict") else "")
            + "."
        )
    at = r.get("attitude_estimate") or {}
    if at.get("sinkage_m") is not None and sanity_mod.attitude_credible(r):
        out.append(f"Free to sink and trim, the hull would sink {units.length(at['sinkage_m'], 3, L)} and trim {at.get('trim_deg', 0.0):.3g}° (bow down +).")
    wk = r.get("nominal_wake") or {}
    if wk.get("w_nominal") is not None:
        out.append(f"Nominal wake fraction at the propeller plane w_n = {wk['w_nominal']:.3f}.")
    trf = r.get("transom") or (r.get("features") or {}).get("transom") or {}
    if trf.get("present"):
        if trf.get("force_N") is not None and fs.get("R_total"):
            out.append(f"The transom carries {units.force(trf['force_N'])} ({100 * trf['force_N'] / fs['R_total']:.0f} % of R_T).")
        elif trf.get("regime"):
            out.append(f"Transom: {trf['regime']}.")
    return " ".join(out) or "The results hold no coefficients."


def _breakable(text: str) -> str:
    """Let a label wrap long paths: a zero-width space after every path separator."""
    return str(text).replace("\\", "\\\u200b").replace("/", "/\u200b")

