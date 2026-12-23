"""validate_designs.py — the propeller chain on many hulls, one and two propellers, offline (no Fluent).

For each hull and each arrangement (a single screw on the centre line, twin screws mirrored about it) the set-up
stage runs as the pipeline runs it (``compute_parametric_setup``), with a working propeller disk, and then:

- the placement: a disk is found for every propeller, the clearances asked are met, a twin pair is mirrored with
  opposite hands, its tips are the spacing apart and within the waterline beam, and it lies UNDER the hull (measured
  here from the mesh by rays straight up, not by the placement's own test); neither end of the search decides it
  (the aft window, the lateral range), and it does not move when the window or the lateral grid is changed;
- the boxes: one refinement cylinder per disk in the domain, the names unique and none a prefix of another;
- the domain rule: a single working screw in a full domain; a twin pair in a half domain when the hull is symmetric;
- the set-up checks: none fails;
- the propeller design data at the design scale (Holtrop's resistance, no CFD): Holtrop's single- or twin-screw
  factors (screws = the number of propellers), physical w, t and eta_D, a recommendation or the reason for none.

Every cell is a pass, "no room under the hull" (a twin pair behind a fine stern: the expected warning) or a fail
with the list of what failed.  The table is written as markdown and HTML.

    python tools/validate_designs.py                       # the two examples (and the trial hulls, see below), at lambda 25
    python tools/validate_designs.py --model none          # the resistance-only run (the wake at the disk)
    python tools/validate_designs.py --only twin --y-over-b 0.3     # twin shafts typed at 0.3 B
    python tools/validate_designs.py --hull my.stl:0.2:0.25 --scale 30 --out C:/somewhere

The trial hulls are included when the environment variable HULLRES_TRIAL_HULLS names their folder.

``--hull FILE:DRAUGHT:FROUDE`` (repeatable) adds any hull (STL, OBJ, PLY or STEP; STEP is tessellated first).
"""
from __future__ import annotations

import argparse
import copy
import html
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HULLRES_SKIP_FLUENT_PROBE", "1")

import yaml  # noqa: E402

from hullres import arrangement as arr_mod  # noqa: E402
from hullres import bois as boi_mod  # noqa: E402
from hullres import checks as chk  # noqa: E402
from hullres import hydrostatics as hydro  # noqa: E402
from hullres import propdesign  # noqa: E402

def _find_trial_dir() -> Optional[Path]:
    if os.environ.get("HULLRES_TRIAL_HULLS"):
        p = Path(os.environ["HULLRES_TRIAL_HULLS"])
        return p if p.is_dir() else None
    cand = ROOT.parent / "trial_hulls"
    return cand if cand.is_dir() else None


TRIAL_DIR = _find_trial_dir()                                               # the trial hulls' folder
TOL = 1e-6


def default_cases() -> List[Dict[str, Any]]:
    """The two examples that come with the tool and, when present in ``ROOT.parent / "trial_hulls"`` or named by
    ``HULLRES_TRIAL_HULLS``, the trial hulls (their README's draughts and Froude numbers)."""
    cases = [{"name": "wigley (example)", "file": ROOT / "examples" / "wigley" / "wigley_half.stl", "draft": None, "froude": None},
             {"name": "transom (example)", "file": ROOT / "examples" / "transom" / "transom_full.stl", "draft": 0.25, "froude": 0.267}]
    if TRIAL_DIR is not None:
        cs_file = "cruiser_stern_half.step" if (TRIAL_DIR / "cruiser_stern_half.step").is_file() else "cruiser_stern.step"
        for name, f, T, Fn in (("cruiser stern (trial)", cs_file, 0.22, 0.26),
                               ("full cargo (trial)", "full_cargo.step", 0.30, 0.18),
                               ("fast transom (trial)", "fast_transom.step", 0.14, 0.40),
                               ("twin skeg (trial)", "twin_skeg.stl", 0.22, 0.20)):
            if (TRIAL_DIR / f).is_file():
                cases.append({"name": name, "file": TRIAL_DIR / f, "draft": T, "froude": Fn})
    return cases


def surface(file: Path, cache: Path, cad_units_scale: float = 1.0) -> Path:
    """A surface mesh of the hull: the file itself, or a STEP file tessellated (cached) as the pipeline does."""
    if file.suffix.lower() not in (".step", ".stp"):
        return file
    out = cache / f"{file.stem}_tessellated.stl"
    if not out.is_file() or out.stat().st_mtime < file.stat().st_mtime:
        from hullres.cad_tessellate import tessellate_with_cadquery

        cache.mkdir(parents=True, exist_ok=True)
        tessellate_with_cadquery(file, out, cad_units_scale)
    return out


def configure(base: dict, case: Dict[str, Any], stl: Path, arrangement: str, scale: float, model: str = "disk",
              y_over_B: float = 0.0, full_scale: float = 0.0) -> dict:
    """full_scale > 0: the hull enlarged that many times (the ship itself, its draught too, the same Froude number) and
    the design at the hull's own scale (no extrapolation)."""
    c = copy.deepcopy(base)
    c["hull"].update({"file": str(case["file"]), "mesh_file": str(stl), "units_scale": float(full_scale) if full_scale else 1.0})
    if full_scale:
        case = dict(case, draft=float(case.get("draft") or (base.get("waterline") or {}).get("draft") or 0.0) * float(full_scale))
        scale = 1.0
        if case.get("froude") is None and (base.get("speed") or {}).get("speed_ms"):     # the same Froude number: V sqrt(lambda)
            c["speed"] = {"speed_ms": float(base["speed"]["speed_ms"]) * float(full_scale) ** 0.5, "speed_knots": None, "froude": None}
    if case.get("draft") is not None:
        c["waterline"].update({"draft": float(case["draft"]), "displacement_t": None, "volume_m3": None, "waterline_z": None,
                               "trim_deg": 0.0, "draft_ap": None, "draft_fp": None})
        c["stability"] = dict(c.get("stability") or {}, lcg=None, kg=None, tcg=0.0, tow_height=None)
    if case.get("froude") is not None:
        c["speed"] = {"speed_ms": None, "speed_knots": None, "froude": float(case["froude"])}
    c["sweep"] = dict(c.get("sweep") or {}, enabled=False)
    p = c.setdefault("propeller", {})
    p.update({"enabled": True, "model": model, "placement": "auto", "arrangement": arrangement, "y_over_B": float(y_over_B),
              "x": None, "y": 0.0, "z": None, "diameter": None, "hub_diameter": None})
    c.setdefault("domain", {})["symmetry"] = "auto"
    e = c.setdefault("post", {}).setdefault("ittc78_extrapolation", {})
    e.update({"enabled": scale > 1.0, "scale": float(scale)})
    return c


def _f(v, fmt="{:.3g}") -> str:
    return fmt.format(v) if isinstance(v, (int, float)) and v == v and not isinstance(v, bool) else "—"


def hull_above(hull, x: float, ys, z: float, z_to: float) -> List[bool]:
    """Rays straight up from (x, y, z): whether each meets the hull below z_to (trimesh's own ray test)."""
    import numpy as np

    org = np.array([[float(x), float(y), float(z)] for y in ys])
    loc, idx, _ = hull.ray.intersects_location(org, np.tile([0.0, 0.0, 1.0], (len(org), 1)), multiple_hits=True)
    hit = [False] * len(org)
    for p, i in zip(loc, idx):
        if z < p[2] <= z_to:
            hit[int(i)] = True
    return hit


SAME_ROWS = ("Total resistance R_T", "Total resistance coefficient C_T", "Effective power P_E", "Residuary resistance",
             "First cell height on the hull", "Wall y+", "Cell count", "Effective wake w", "Thrust deduction t", "Hull efficiency")


def theory_check(p: dict, cfg: dict, dd: dict, work: Path) -> Tuple[str, List[str]]:
    """The theory-and-CFD tables (hullres.theory) of this cell, on a CFD result made equal to the theory: Holtrop and
    Mennen's resistance without the correlation allowance (a smooth hull's CFD has none), the CFD's C_W estimate with the
    same 1 + k, the y+ and the first cell of the flat plate, the set-up's cell estimate, Holtrop's propulsion factors at
    the disk, Kelvin's transverse wave behind the stern.  Every like-with-like comparison must then read 'the same' (the
    wavelength within 1 %), whatever the hull and its size; no group may fail and no value be missing or not a number;
    the ITTC-78 group appears exactly when the run is a model extrapolated to a ship.  Returns (summary, issues)."""
    import csv as _csv
    import math

    from hullres import checks as checks_mod
    from hullres import theory as th
    from hullres import yplus as yp_mod

    bad: List[str] = []
    hm, h = p["holtrop_mennen"], p["hydrostatics"]
    w = p["fluids"]["water"]
    rho, mu = float(w["rho"]), float(w["mu"])
    V, S, L = float(hm["speed"]), float(hm.get("S") or h["WSA"]), float(h["LWL"])
    q = 0.5 * rho * V * V
    RT0 = float(hm["R_T"]) - float(hm.get("R_A") or 0.0)
    k, cf = float(hm["one_plus_k1"]), float(hm["cf"])
    CT, CF = RT0 / (q * S), 1.05 * cf
    fs = {"rho": rho, "wetted_area": S, "speed": V, "re": float(hm["re"]), "length": L, "R_total": RT0, "C_T": CT, "C_F": CF,
          "C_F_ittc57": cf, "R_viscous": CF * q * S, "R_pressure": (CT - CF) * q * S, "P_E": RT0 * V, "one_plus_k": k,
          "C_W_estimate": CT - k * cf}
    pd_ = p.get("prism_design") or {}
    results: Dict[str, Any] = {"holtrop_mennen": hm, "full_ship": fs, "prism_design": pd_,
                               "mesh": {"cell_count": checks_mod.estimate_cell_count(p)["total"]},
                               "wave_profile": {"z_max": 0.4 * V * V / (2 * 9.81)}}
    if pd_.get("first_height"):
        y_pred = yp_mod.yplus_for_first_height(float(pd_["first_height"]), float(pd_["speed"]), float(pd_["length"]), float(pd_["rho"]), float(pd_["mu"]))
        results["yplus"] = {"stats": {"area_weighted_mean": y_pred, "target": pd_.get("target_yplus"), "fraction_in_band": 0.95}}
    e = (cfg.get("post") or {}).get("ittc78_extrapolation") or {}
    lam = float(e.get("scale") or 1.0) if e.get("enabled") else 1.0
    if lam > 1.0:
        results["ittc78"] = dict(propdesign._extrapolate(results, cfg, lam), one_plus_k_source="Holtrop")
    fac = dd.get("factors") or {}
    hp = fac.get("holtrop") or {}
    N = int(dd.get("n_propellers") or 1)
    if hp.get("w") is not None and (p.get("propeller") or {}).get("diameter"):
        wf, tf = float(hp["w"]), float(hp["t"])
        T_each = RT0 / (N * (1.0 - tf))
        results["powering"] = {"rpm": 600.0, "T": T_each, "V_A": V * (1.0 - wf), "w_T": wf, "t": tf, "eta_R": 1.0, "eta_0": 0.6,
                               "eta_H": (1.0 - tf) / (1.0 - wf), "D": float(p["propeller"]["diameter"]), "n_propellers": N, "settled": True}
        results["propeller_design"] = dd
    post = Path(work) / "post"
    post.mkdir(parents=True, exist_ok=True)
    lam_k = 2.0 * math.pi * V * V / 9.81
    # the cut spans this cell's domain (x/L from the stern: (L/2 - x) / L), with the beach this run would get
    d = p["domain"]
    xl_lo, xl_hi = (0.5 * L - float(d["x_out"])) / L, (0.5 * L - float(d["x_in"])) / L
    with (post / "wave_profile_centreline_xl.csv").open("w", newline="", encoding="utf-8") as f:
        wr = _csv.writer(f)
        wr.writerow(["x_over_L_from_stern", "z_over_L"])
        n_pts = 800
        for i in range(n_pts + 1):
            xl = xl_lo + (xl_hi - xl_lo) * i / n_pts
            wr.writerow([xl, 1e-3 * math.sin(2.0 * math.pi * xl * L / lam_k + 0.3) if xl < 0 else 0.0])
    from hullres.solver_pyfluent import beach_extent

    beach = beach_extent(p, cfg)
    (Path(work) / "solver").mkdir(parents=True, exist_ok=True)
    (Path(work) / "solver" / "solver_manifest.json").write_text(json.dumps({"numerical_beach": beach}, default=float), encoding="utf-8")
    xl_end = ((0.5 * L - float(beach["x_start"])) / L) if beach.get("enabled") else xl_lo + 0.02
    free = max(0.0, -0.25 - xl_end) * L
    groups = th.collect(work, results, p, cfg)
    ids = {g["id"] for g in groups}
    text = " ".join(str(v) for g in groups for r in g["rows"] for v in r.values()) + " ".join(g["intro"] for g in groups)
    for g in groups:
        if g["intro"].startswith("Not made"):
            bad.append(f"theory group {g['title']}: {g['intro'][:100]}")
    for word in ("nan", "None", "inf "):
        if word in text:
            bad.append(f"theory tables: '{word.strip()}' in a value")
    want = {"theory-resistance", "theory-friction", "theory-waves", "theory-setup", "theory-hydrostatics"}
    if pd_.get("first_height"):
        want.add("theory-boundary")
    if "powering" in results:
        want.add("theory-propulsion")
    if lam > 1.0:
        want.add("theory-ittc78")
    elif "theory-ittc78" in ids:
        bad.append("theory: an ITTC-78 group for a run without an extrapolation")
    for x in sorted(want - ids):
        bad.append(f"theory: group {x} missing")
    rows = {r["quantity"]: r for g in groups for r in g["rows"]}
    for key in SAME_ROWS:
        r = next((v for q_, v in rows.items() if q_.startswith(key)), None)
        if r is None:
            if key in ("Effective wake w", "Thrust deduction t", "Hull efficiency") and "powering" not in results:
                continue
            if key in ("First cell height on the hull", "Wall y+") and not pd_.get("first_height"):
                continue
            bad.append(f"theory: row '{key}' missing")
        elif r["compare"].split(";")[0] != "the same":
            bad.append(f"theory: '{key}' compares like with like but reads '{r['compare'][:40]}' ({r['theory']} / {r['cfd']})")
    wl = rows.get("Transverse wavelength") or {}
    m = re.match(r"CFD ([0-9.]+) %", wl.get("compare") or "")
    measured = bool(wl) and (wl.get("compare") == "the same" or bool(m and float(m.group(1)) <= 1.0))
    if free >= 1.6 * lam_k and not measured:
        bad.append(f"theory: {free / lam_k:.2g} wavelengths of free water, yet the wavelength reads "
                   f"'{(wl.get('compare') or wl.get('cfd') or '')[:40]}' ({wl.get('source', '')[-80:]})")
    elif free < 1.4 * lam_k and (measured or "1.5 are needed" not in wl.get("source", "")):
        bad.append(f"theory: {free / lam_k:.2g} wavelengths of free water: the row should say it is not measured and why "
                   f"({wl.get('source', '')[-80:]})")
    wave_word = (f"wavelength measured ({free / lam_k:.2g} λ free)" if measured else f"wavelength not measured: {free / lam_k:.2g} λ free"
                 + (" before the beach" if beach.get("enabled") else ""))
    if lam > 1.0:
        rs = rows.get("Ship's resistance R_TS") or {}
        if "kN" not in rs.get("theory", "") and "N" not in rs.get("theory", ""):
            bad.append("theory: the ship's resistance has no theoretical value")
    return f"{len(groups)} groups, {len(rows)} rows; {wave_word}", bad


def evaluate(case: Dict[str, Any], arrangement: str, base: dict, out: Path, scale: float, model: str = "disk",
             y_over_B: float = 0.0, full_scale: float = 0.0) -> Dict[str, Any]:
    """One cell of the matrix: the set-up, its placement, boxes, domain, checks and design data, each asserted.
    model: disk (a working propeller: the self-propelled run's set-up) or none (the resistance only, the wake at the
    disk); y_over_B: a twin shaft's position typed (0: searched)."""
    import trimesh

    typed = arrangement == "twin" and float(y_over_B) > 0.0
    row: Dict[str, Any] = {"hull": case["name"], "arrangement": arrangement + (f" (y/B {float(y_over_B):g} typed)" if typed else ""),
                           "model": model, "issues": []}
    bad = row["issues"]
    t0 = time.time()
    stl = surface(Path(case["file"]), out / "_surfaces")
    cfg = configure(base, case, stl, arrangement, scale, model, y_over_B, full_scale)
    work = out / (Path(case["file"]).stem + "_" + arrangement + ("" if model == "disk" else f"_{model}") + (f"_y{float(y_over_B):g}" if typed else ""))
    p = hydro.compute_parametric_setup(cfg, stl, work, stability_curves=False)
    hull = trimesh.load(str(work / "hull_cfd_frame_full.stl"), force="mesh")
    h, d = p["hydrostatics"], p["domain"]
    N_want = 2 if arrangement == "twin" else 1
    arr = arr_mod.from_params(p)
    row.update(L=h["LWL"], B=h["BWL"], T=h["T"], domain=d.get("symmetry"))
    # the placement
    if arr is None or arr.n_propellers != N_want:
        bad.append(f"{N_want} propeller(s) asked, {0 if arr is None else arr.n_propellers} placed")
        return row
    s = max(arr.disks, key=lambda q: q.y)
    D = s.diameter
    pr = p["propeller"]
    room = pr.get("room") or {}
    req = room.get("requirements") or {}
    row.update(n=arr.n_propellers, D=D, D_over_T=D / h["T"], x=s.x, y=s.y, z=s.z, hands="/".join(q.hand for q in arr.disks),
               rule=str(pr.get("rule") or ""))
    row["D_vs_asked"] = D / float(room["D_start"]) if room.get("D_start") else None
    f = p["features"]
    x_stern, LWL = float(f.get("x_stern", f.get("x_aft"))), float(f["LWL"])
    row["x_from_stern_over_D"] = (s.x - x_stern) / D
    if room and s.x <= x_stern - 0.35 * LWL + 0.05 * D:
        bad.append("the disk is at the forward end of the search window (the window decides, not the hull)")
    if not room:
        bad.append("no disk met the clearances: the configuration's ratios were used")
    else:
        for k in ("tip_clearance_over_D", "clearance_07R_over_D", "baseline_clearance_over_D"):
            if room.get(k) is not None and req.get(k) is not None and float(room[k]) < float(req[k]) - 1e-3:
                bad.append(f"{k} {float(room[k]):.3f} < {float(req[k]):.3f}")
        if room.get("tip_immersion_over_D") is not None and float(room["tip_immersion_over_D"]) < 0.2 - 1e-3:
            bad.append(f"tip immersion {float(room['tip_immersion_over_D']):.3f} D < 0.2 D")
        row["tip_clearance"] = room.get("tip_clearance_over_D")
        row["relaxed"] = bool(room.get("stern_wave_relaxed"))
    if N_want == 2:
        import numpy as np

        tt = (2.0 * s.y - D) / D
        row["tips_apart"] = tt
        cov = hull_above(hull, s.x, np.linspace(s.y - 0.5 * D, s.y + 0.5 * D, 7), s.z, D)
        row["under_hull"] = all(cov)
        row["no_room"] = bool(room.get("no_room_under_hull"))
        if row["no_room"]:
            if s.x < float(f.get("x_aft", x_stern)) - 1e-9:
                bad.append("'no room under the hull', yet the pair is ahead of the hull's aft end")
            if any(cov):
                row["note"] = "behind the aft end, partly under the hull"
        elif not all(cov):
            bad.append(f"the disk is not under the hull ({sum(cov)} of {len(cov)} rays up meet it)")
        grid = room.get("lateral_grid") or []
        if not row["no_room"] and len(grid) > 1 and abs(s.y - max(grid)) < 1e-9 * max(1.0, abs(s.y)):
            bad.append("the shaft is at the outer end of the lateral range (the beam limit decides, not the hull)")
        # the same search with a longer window and a finer lateral grid: the answer must not move
        try:
            from hullres import sternroom

            alt = sternroom.fit(hull, f, float(room.get("D_start") or D), float(s.hub_diameter) / D, req, 0.0, n_propellers=2,
                                y_fixed=(float(y_over_B) * h["BWL"] if typed else None), window_over_L=0.45, n_lateral=25)
            if alt is None:
                bad.append("the sensitivity search found no disk")
            else:
                step = (max(grid) - min(grid)) / max(len(grid) - 1, 1) if len(grid) > 1 else 0.0
                row["sensitivity"] = f"dx {(alt['x'] - s.x) / D:+.2f} D, dy {(alt['y'] - s.y) / D:+.2f} D, D {alt['diameter'] / D:.3f}"
                moved = abs(alt["x"] - s.x) > 0.5 * D or abs(alt["y"] - s.y) > step + 1e-9 or abs(alt["diameter"] / D - 1.0) > 0.051
                if moved and alt["x"] < x_stern - 0.35 * LWL:
                    # the longer window found a disk forward of the aft body searched: excluded there by design
                    row["sensitivity"] += " (forward of the aft 0.35 L: outside the aft body, excluded by design)"
                elif moved:
                    bad.append(f"the placement moves with the search settings ({row['sensitivity']})")
        except Exception as exc:
            bad.append(f"the sensitivity search failed: {exc}")
        if (d.get("symmetry") == "half") and s.y - 0.5 * D < -1e-9:
            bad.append("the modelled disk crosses the centre plane in a half domain")
        crossing = [b["name"] for b in d.get("bois") or [] if b["name"].endswith("_stbd") and
                    ((b["center"][1] - (b["radius"] if b.get("shape") == "cylinder" else 0.5 * b["size"][1])) < 0.0)]
        if crossing:
            row["boxes_crossing_centre"] = ", ".join(crossing)
        if not arr.mirrored_pair():
            bad.append("the pair is not mirrored with opposite hands")
        if tt < float(req.get("tip_to_tip_over_D", 0.25)) - 1e-3:
            bad.append(f"tips {tt:.3f} D apart < {float(req.get('tip_to_tip_over_D', 0.25)):.2f} D")
        if s.y + 0.5 * D > 0.5 * h["BWL"] * (1.0 + 1e-6):
            bad.append(f"the outer tip {s.y + 0.5 * D - 0.5 * h['BWL']:.4g} m outside the waterline beam")
    else:
        if abs(s.y) > TOL:
            bad.append(f"a single screw off the centre line (y {s.y:.4g})")
    # the boxes
    names = [b["name"] for b in d.get("bois") or []]
    disk_boxes = [n for n in names if boi_mod.is_disk_box(n)]
    modelled = arr.modelled(d.get("symmetry") or "full")
    row["boxes"] = ", ".join(n for n in names if n.startswith("boi_prop"))
    want_boxes = len(modelled) if model == "disk" else 0               # a working disk's own cylinder only
    if len(disk_boxes) != want_boxes:
        bad.append(f"{len(disk_boxes)} disk boxes for {want_boxes} working disks")
    if len(set(names)) != len(names):
        bad.append("box names repeat")
    for a in names:
        for b in names:
            if a != b and b.startswith(a):
                bad.append(f"box name {a} is a prefix of {b}")
    # the domain rule
    if model == "disk" and N_want == 1 and d.get("symmetry") != "full":
        bad.append("a single working screw in a half domain")
    if N_want == 2 and arr.allows_half() and d.get("symmetry") == "full" and (cfg.get("domain") or {}).get("symmetry") == "auto":
        row["note"] = "full domain (the hull is not symmetric enough for a half)"
    if N_want == 2 and d.get("symmetry") == "half" and not arr.allows_half():
        bad.append("a half domain for a pair that does not allow it")
    row["modelled"] = len(modelled)
    # the set-up checks
    rep = chk.run_setup_checks(cfg, p, hull=hull)
    fails = [x for x in rep.checks if x.status == "fail"]
    row["checks"] = f"{rep.count('ok')} ok, {rep.count('warn')} warn, {len(fails)} fail"
    for x in fails:
        bad.append(f"check '{x.name}' fails: {x.detail[:120]}")
    row["warns"] = [x.name for x in rep.checks if x.status == "warn"]
    # the design data
    dd = propdesign.design(None, p, cfg, hull)
    fac = dd.get("factors") or {}
    hp = fac.get("holtrop") or {}
    row.update(w=fac.get("w"), t=fac.get("t"), holtrop=hp.get("method"), lam=(dd.get("basis") or {}).get("scale"))
    # the propeller choice (0.19.0): the mesh's disk the largest that fits, the diameter by the rule up to it, the note
    from hullres import arrangement as arr_choice

    dch, rec = dd.get("diameter_choice") or {}, dd.get("recommended") or {}
    row.update(D_rule=dch.get("rule"), D_factor=dch.get("factor"), D_ship=rec.get("D"), P_D=rec.get("P_D"), Z=rec.get("Z"),
               rpm_ship=rec.get("rpm"), eta_D=rec.get("eta_D"), T_design=(dd.get("basis") or {}).get("T"))
    if rec:
        fl = float(((cfg.get("propeller_design") or {}).get("diameter_floor")) or 0.5)
        if dch.get("factor") is None or float(dch["factor"]) > 1.0 + 1e-9 or float(dch["factor"]) < fl - 1e-9:
            bad.append(f"the chosen diameter's factor {dch.get('factor')} is outside {fl:g} .. 1 of the largest that fits")
        if not ((cfg.get("propeller_design") or {}).get("shaft_rpm")) and not dd.get("rpm_note"):
            bad.append("no shaft speed given and no recommended shaft speed in the design data")
    if model == "disk" and arr_choice.designs_itself(cfg):
        rmD = (dd.get("room") or {}).get("D_model")
        if rmD and abs(float(p["propeller"]["diameter"]) - float(rmD)) > 1e-6 * float(rmD):
            bad.append(f"the mesh's disk {float(p['propeller']['diameter']):.4g} m is not the largest that fits ({float(rmD):.4g} m)")
    if int(dd.get("n_propellers") or 0) != N_want:
        bad.append(f"design data for {dd.get('n_propellers')} propellers")
    if int(hp.get("screws") or 0) != N_want:
        bad.append(f"Holtrop's factors for {hp.get('screws')} screws")
    for k, lo, hi in (("w", 0.0, 0.6), ("t", 0.0, 0.4)):
        v = fac.get(k)
        if not (isinstance(v, (int, float)) and lo < float(v) < hi):
            bad.append(f"{k} = {v} outside {lo}..{hi}")
    r = dd.get("recommended")
    if r:
        row.update(rec=f"{N_want} × B{r['Z']}-{100 * r['AE_A0']:.0f}" if N_want == 2 else f"B{r['Z']}-{100 * r['AE_A0']:.0f}",
                   P_D=r["P_D"], rpm=r["rpm"], eta_D=r["eta_D"], P_D_kW=r["P_D_W"] / 1e3, P_D_shaft_kW=r.get("P_D_shaft_W", r["P_D_W"]) / 1e3)
        if not 0.3 < float(r["eta_D"]) < 0.9:
            bad.append(f"eta_D {r['eta_D']:.3f} outside 0.3..0.9")
        if N_want == 2 and abs(float(r.get("P_D_shaft_W", 0.0)) * 2 - float(r["P_D_W"])) > 1e-6 * float(r["P_D_W"]):
            bad.append("the power per shaft is not half the total")
    else:
        row["rec"] = "none: " + str(dd.get("no_recommendation") or "")[:90]
    T_tot = (dd.get("required") or {}).get("T_total")
    T_each = (dd.get("required") or {}).get("T")
    if isinstance(T_tot, (int, float)) and isinstance(T_each, (int, float)) and abs(T_each * N_want - T_tot) > 1e-9 * abs(T_tot):
        bad.append("the thrust asked of each propeller is not the total over N")
    # the theory-and-CFD tables of this hull at this size (on a CFD result made equal to the theory)
    try:
        row["theory"], th_bad = theory_check(p, cfg, dd, work)
        bad += th_bad
    except Exception as exc:
        bad.append(f"theory tables: {type(exc).__name__}: {exc}")
    row["seconds"] = time.time() - t0
    row["verdict"] = "fail" if bad else ("no room under the hull" if row.get("no_room") else "pass")
    return row


COLUMNS = [("hull", "Hull"), ("arrangement", "Propellers"), ("model", "run"), ("D", "D [m]"), ("D_over_T", "D/T"), ("D_vs_asked", "D / D asked"),
           ("y_over_B", "y/B"),
           ("x_from_stern_over_D", "x from stern end / D"), ("under_hull", "under the hull"),
           ("tip_clearance", "tip cl. / D"), ("tips_apart", "tips apart / D"), ("hands", "hands"), ("domain", "domain"),
           ("modelled", "disks modelled"), ("boxes", "disk boxes"), ("checks", "set-up checks"), ("holtrop", "factors"),
           ("w", "w"), ("t", "t"), ("rec", "recommended"), ("eta_D", "η_D"), ("P_D_kW", "P_D total [kW]"),
           ("P_D_shaft_kW", "P_D per shaft [kW]"), ("sensitivity", "window 0.45 L, 25 laterals"), ("theory", "theory tables"),
           ("verdict", "verdict")]


def _cell(row: Dict[str, Any], k: str) -> str:
    v = row.get(k)
    if k == "verdict":
        return ("FAIL: " + "; ".join(row["issues"])) if row.get("issues") else str(row.get("verdict") or "pass")
    if k == "y_over_B":
        return _f(row["y"] / row["B"], "{:.3f}") if isinstance(row.get("y"), float) and row.get("B") else "—"
    if k == "under_hull":
        return "—" if v is None else ("yes" if v else "no")
    if k == "x_from_stern_over_D":
        return _f(v, "{:+.2f}")
    if k in ("D", "y"):
        return _f(v, "{:.4g}")
    if k in ("D_over_T", "tip_clearance", "tips_apart", "w", "t", "eta_D", "D_vs_asked"):
        return _f(v, "{:.3f}")
    if k in ("P_D_kW", "P_D_shaft_kW"):
        return _f(v, "{:.4g}")
    if k == "holtrop":
        return "Holtrop 1982 twin" if "1982" in str(v) else ("Holtrop 1984 single" if v else "—")
    return "—" if v is None else str(v)


def write(rows: List[Dict[str, Any]], out: Path, scale: float) -> Dict[str, Path]:
    ok = sum(1 for r in rows if not r.get("issues") and r.get("verdict") == "pass")
    nr = sum(1 for r in rows if not r.get("issues") and r.get("verdict") == "no room under the hull")
    nf = sum(1 for r in rows if r.get("issues"))
    head = (f"{len(rows)} cells: {ok} pass, {nr} no room under the hull (twin screws behind a fine stern, warned), {nf} fail. "
            f"The set-up as the pipeline runs it, a working propeller disk, the design data at lambda {scale:g} from Holtrop's "
            "resistance (no CFD).")
    md = ["# Propeller arrangements across hulls", "", head, "",
          "| " + " | ".join(t for _, t in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        md.append("| " + " | ".join(_cell(r, k).replace("|", "/") for k, _ in COLUMNS) + " |")
    md += ["", "## Warnings of the set-up checks", ""]
    for r in rows:
        md.append(f"- {r['hull']}, {r['arrangement']}: " + (", ".join(r.get("warns") or []) or "none"))
    md += ["", "## Placement rules", ""]
    for r in rows:
        md.append(f"- {r['hull']}, {r['arrangement']}: {r.get('rule', '')}")
    pm = out / "design_matrix.md"
    pm.write_text("\n".join(md) + "\n", encoding="utf-8")
    th = "".join(f"<th>{html.escape(t)}</th>" for _, t in COLUMNS)
    tr = []
    for r in rows:
        cls = "bad" if r.get("issues") else ("warn" if r.get("verdict") != "pass" else "ok")
        tr.append(f"<tr class='{cls}'>" + "".join(f"<td>{html.escape(_cell(r, k))}</td>" for k, _ in COLUMNS) + "</tr>")
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Propeller arrangements</title><style>"
            "body{font-family:Segoe UI,Arial,sans-serif;margin:16px;background:#fff;color:#111}"
            "table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #ccc;padding:4px 6px;text-align:left;vertical-align:top}"
            "th{background:#eef}tr.bad td{background:#fde}tr.warn td{background:#fff6dd}tr.ok td:last-child{color:#060}</style></head><body>"
            f"<h1>Propeller arrangements across hulls</h1><p>{html.escape(head)}</p><table><tr>{th}</tr>{''.join(tr)}</table></body></html>")
    ph = out / "design_matrix.html"
    ph.write_text(page, encoding="utf-8")
    (out / "design_matrix.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    return {"md": pm, "html": ph}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path.home() / "hullres_runs" / "design_matrix"))
    ap.add_argument("--scale", type=float, default=25.0, help="lambda of the design data (1: the hull's own scale)")
    ap.add_argument("--hull", action="append", default=[], help="FILE:DRAUGHT:FROUDE, another hull (repeatable)")
    ap.add_argument("--only", choices=("single", "twin"), help="one arrangement only")
    ap.add_argument("--model", choices=("disk", "none"), default="disk",
                    help="disk: a working propeller (the self-propelled set-up); none: the resistance only, the wake at the disk")
    ap.add_argument("--y-over-b", type=float, default=0.0, help="twin cells: the shaft's position typed as y/B (0: searched)")
    ap.add_argument("--full-scale", type=float, default=0.0,
                    help="the hulls enlarged this many times (the ships themselves, at the same Froude number), the design at their own scale")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cases = default_cases()
    for spec in a.hull:
        f, T, Fn = spec.rsplit(":", 2)
        cases.append({"name": Path(f).stem, "file": Path(f), "draft": float(T), "froude": float(Fn)})
    rows = []
    for case in cases:
        for arrangement in ([a.only] if a.only else ["single", "twin"]):
            try:
                r = evaluate(case, arrangement, base, out, a.scale, a.model, a.y_over_b, a.full_scale)
            except Exception as exc:
                r = {"hull": case["name"], "arrangement": arrangement, "issues": [f"{type(exc).__name__}: {exc}"],
                     "trace": traceback.format_exc()}
            rows.append(r)
            print(f"{case['name']:<24} {r['arrangement']:<6} " + (str(r.get("verdict") or "pass") if not r["issues"] else "FAIL: " + "; ".join(r["issues"]))
                  + f"  ({r.get('seconds', 0):.0f} s)", flush=True)
    paths = write(rows, out, a.scale)
    print(f"written: {paths['md']}  {paths['html']}")
    return 0 if all(not r["issues"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
