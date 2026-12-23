"""
checks.py — set-up checks: geometry, domain, bodies of influence, mesh sizing,
solver settings, propeller plane and sweep consistency.

Run before meshing (``hullres-run config.yaml --check``, the GUI's Checks page
or automatically before "Run all"): every check looks at the configuration and
the hull parameters of the hydrostatics stage (``hull_params.json``), and —
when the hull mesh is available — at the hull itself.  The result is a list of
ok / warn / fail / info items with a one-line fix each; a FAIL means the run
would produce a wrong answer or not run at all, a WARN means it would run but
the result deserves a second look.

Nothing here needs Ansys, so the checks also work on the laptop that prepares
the case.
"""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import naval_arch as na
from . import units
from . import yplus as yp_mod


@dataclass
class Check:
    name: str
    status: str                 # ok | warn | fail | info
    detail: str = ""
    group: str = ""
    fix: Optional[str] = None


@dataclass
class Report:
    checks: List[Check] = field(default_factory=list)

    def add(self, name, status, detail="", group="", fix=None):
        self.checks.append(Check(name, status, detail, group, fix))

    @property
    def worst(self) -> str:
        order = {"info": 0, "ok": 0, "warn": 1, "fail": 2}
        return max((c.status for c in self.checks), key=lambda s: order[s], default="ok")

    def count(self, status: str) -> int:
        return sum(1 for c in self.checks if c.status == status)

    def summary(self) -> str:
        return f"{self.count('ok')} ok, {self.count('warn')} warnings, {self.count('fail')} failures, {self.count('info')} notes"

    def text(self) -> str:
        icon = {"ok": "[ok]  ", "warn": "[warn]", "fail": "[FAIL]", "info": "[i]   "}
        return "\n".join(f"{icon[c.status]} {c.group:>10} | {c.name}: {c.detail}" + (f"   -> {c.fix}" if c.fix else "") for c in self.checks)

    def markdown(self) -> str:
        out = ["| Status | Area | Check | Detail | Fix |", "|---|---|---|---|---|"]
        for c in self.checks:
            out.append(f"| {c.status.upper()} | {c.group} | {c.name} | {c.detail} | {c.fix or ''} |")
        return "\n".join(out)

    def as_dicts(self) -> List[dict]:
        return [c.__dict__ for c in self.checks]


def in_synced_folder(path: Path) -> Optional[str]:
    """Name of the cloud-sync product whose folder contains ``path`` (OneDrive, Dropbox, ...), else None."""
    try:
        p = str(Path(path).resolve()).lower()
    except Exception:
        p = str(path).lower()
    for env in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        root = os.environ.get(env)
        if root and p.startswith(str(Path(root).resolve()).lower()):
            return "OneDrive"
    for marker, name in (("\\onedrive", "OneDrive"), ("/onedrive", "OneDrive"), ("\\dropbox", "Dropbox"), ("/dropbox", "Dropbox"),
                         ("\\google drive", "Google Drive"), ("/google drive", "Google Drive"), ("\\icloudDrive", "iCloud")):
        if marker.lower() in p:
            return name
    return None


def _ram_gb() -> Optional[float]:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 1e9
        except Exception:
            return None


def estimate_cell_count(params: dict) -> Dict[str, float]:
    """Rough cell budget: BOIs at their size, the rest of the domain at max size, plus the prism stacks."""
    from .bois import BOI

    d, s, h = params["domain"], params["mesh_sizes"], params["hydrostatics"]
    width = d["y_max"] - d.get("y_min", 0.0)
    span_x, span_z = d["x_out"] - d["x_in"], d["z_top"] - d["z_bottom"]
    dom_vol = span_x * width * span_z
    boi_cells, boi_vol = 0.0, 0.0
    for b in d.get("bois", []):
        if not b.get("enabled", True):
            continue
        v = BOI.from_dict(b).volume()
        # only the part inside the domain counts; BOIs overlap the domain faces on purpose
        v = min(v, dom_vol)
        boi_cells += 0.55 * v / float(b["size_mesh"]) ** 3            # poly-hexcore fills ~55 % of the box volume with hex of that size
        boi_vol += v
    core = 0.3 * max(dom_vol - boi_vol, 0.0) / s["max_size"] ** 3
    fs_area = span_x * width
    fs_prisms = 2.0 * fs_area / s["boi_size"] ** 2 * s["prism_layers"] * 0.6
    factor = 0.5 if d.get("symmetry", "half") == "half" else 1.0
    wsa = h["WSA"] * factor
    hull_faces = wsa / (0.87 * s["face_size_ship"] ** 2)
    hull_prisms = hull_faces * s.get("hull_prism_layers", 0) if s.get("hull_prisms_enabled") else 0.0
    # Calibration against the workshop case meshed on this machine (Fluent 2026 R1 poly-hexcore):
    # the raw sum gave 0.76 M cells, the volume mesh had 1.158 M (transition polyhedra between the
    # prism stacks, the BOI and the core are not in the geometric terms).
    calibration = 1.5
    total = calibration * (boi_cells + core + fs_prisms + hull_prisms)
    return {"boi": calibration * boi_cells, "core": calibration * core, "free_surface_prisms": calibration * fs_prisms,
            "hull_prisms": calibration * hull_prisms, "total": total, "calibration": calibration,
            "memory_gb": 1.3 * total / 1e6}


def _disk_cells(rep: "Report", cfg: dict, params: dict) -> None:
    """How many cells the working disk has across its thickness: the size its refinement box asks for, but never below
    the mesh's smallest size (which bounds every box).  Fewer than two: the body force falls in one layer of cells, and
    the cells carry a multiple of the load (the first live self-propelled run: one 15 mm cell across a 7.4 mm disk, 2.1
    times its load)."""
    from .bois import is_disk_box

    pr = params.get("propeller") or {}
    if not pr.get("diameter"):
        return
    th = float(((cfg.get("powering") or {}).get("thickness_over_D")) or 0.05) * float(pr["diameter"])
    boxes = [b for b in ((params.get("domain") or {}).get("bois") or []) if is_disk_box(b.get("name") if isinstance(b, dict) else getattr(b, "name", ""))]
    sizes = [float(b.get("size_mesh") if isinstance(b, dict) else b.size_mesh) for b in boxes]
    asked = max(sizes) if sizes else None                       # every disk's box: the coarsest decides
    floor = float((params.get("mesh_sizes") or {}).get("min_size") or 0.0)
    cell = max(asked or floor, floor) if (asked or floor) else None
    if not cell:
        return
    n = th / cell
    st = "ok" if n >= 2.5 else ("warn" if n >= 1.5 else "fail")
    rep.add("Working propeller: cells across the disk", st,
            f"{n:.1f} cells across the disk's {units.length(th, 3)} (cells of {units.length(cell, 3)}"
            + (f": the box asks {units.length(asked, 3)} but the mesh's smallest size is {units.length(floor, 3)}" if asked and floor > asked * (1 + 1e-3) else "")
            + ")", "propeller",
            None if st == "ok" else "a smaller mesh.min_size, or a thicker disk (powering.thickness_over_D): with fewer than two cells the "
                                    "cells carry a multiple of the load and its distribution along the shaft is lost")


def boi_mod_is_disk(name: str) -> bool:
    from .bois import is_disk_box

    return is_disk_box(name)


def _twin_layout(rep: "Report", params: dict, full: bool, hull=None) -> None:
    """Twin propellers: the tips of the two apart (at least the tip clearance asked, an assumption: no class figure) and
    within the beam at the waterline; under the hull (its section above each disk across its width); mirrored about
    the centre plane with opposite hands."""
    from . import arrangement as arr_mod

    arr = arr_mod.from_params(params)
    if arr is None or arr.n_propellers < 2:
        return
    s = max(arr.disks, key=lambda d: d.y)
    D = s.diameter
    tt = (2.0 * s.y - D) / D
    want = float(((params.get("propeller") or {}).get("room") or {}).get("requirements", {}).get("tip_to_tip_over_D", 0.25))
    rep.add("Twin propellers: spacing", "ok" if tt >= want - 1e-6 else "warn",
            f"the tips are {tt:.2f} D apart (shafts {2 * s.y:.4g} m apart); asked at least {want:.2f} D, a project choice "
            "(no class rule for the spacing)", "propeller",
            None if tt >= want - 1e-6 else "move the shafts apart (propeller.y_over_B) or reduce the diameter")
    B = float((params.get("hydrostatics") or {}).get("BWL") or 0.0)
    if B > 0:
        out = s.y + 0.5 * D - 0.5 * B
        rep.add("Twin propellers: within the beam", "ok" if out <= 1e-6 * B else "warn",
                (f"the outer tip is {-out:.4g} m inside the waterline beam" if out <= 1e-6 * B else f"the outer tip is {out:.4g} m outside the waterline beam")
                + " (a project choice: no class rule)",
                "propeller", None if out <= 1e-6 * B else "move the shafts in or reduce the diameter")
    if hull is not None:
        try:
            from . import sternroom

            rm = sternroom.Room(hull, x_from=float(s.x) - 2.0 * D, z_to=2.0 * D)
            cov = rm.covered(float(s.x), float(s.y), float(s.z), 0.5 * D, D)
            rep.add("Twin propellers: under the hull", "ok" if cov else "warn",
                    "the hull lies above each disk across its width" if cov else
                    "the disks are not under the hull (no hull above them across their width): behind a fine stern or beside "
                    "the hull, unprotected and in little of the hull's wake",
                    "propeller", None if cov else "a twin arrangement needs a wide or overhanging stern; consider a single screw")
        except Exception as exc:
            rep.add("Twin propellers: under the hull", "info", f"not measured: {exc}", "propeller")
    rep.add("Twin propellers: arrangement", "ok" if arr.mirrored_pair() else "warn",
            ("mirrored about the centre plane, " + ("outward" if s.hand == "right" else "inward") + "-turning "
             f"(starboard {s.hand}-handed)") if arr.mirrored_pair() else "the two disks are not mirror images with opposite hands", "propeller")


def _propeller_room(rep: "Report", cfg: dict, params: dict, pr: dict, hull) -> None:
    """The propeller's particulars against the design rules: the tip and 0.7 R clearances to the hull (class guidance),
    the baseline clearance, the tip immersion and the diameter over the draught.  Each a ratio of D or T."""
    from . import sternroom

    D = float(pr["diameter"])
    pc = cfg.get("propeller") or {}
    from .arrangement import n_propellers

    req = sternroom.requirements(pc, n_propellers=n_propellers(params))
    Z = req["Z"]
    ft = params.get("features") or {}
    hyd = params.get("hydrostatics") or {}
    T = float(hyd.get("T") or ft.get("T_mid") or ft.get("T_max") or 0.0)
    try:
        m = sternroom.measure(hull, float(pr["x"]), float(pr.get("y") or 0.0), float(pr["z"]), D, float(pr.get("hub_diameter") or 0.18 * D) / D,
                              z_keel=ft.get("z_keel"))
    except Exception as exc:
        rep.add("Propeller tip clearance", "info", f"not measured: {exc}", "propeller")
        return
    twin = int(req.get("n_propellers") or 1) >= 2
    dnv_c = (0.30 if twin else 0.24) - 0.01 * Z                # DNV single / twin screw (signs reconstructed from Z = 4 values)
    tc = m.get("tip_clearance_over_D")
    if tc is not None:
        if tc >= req["tip_clearance_over_D"] - 1e-9:
            rep.add("Propeller tip clearance", "ok", f"{tc:.2f} D to the hull (at {m['tip_clearance_at_deg']:.0f} deg on the tip circle); the "
                    f"guidance asks {req['tip_clearance_over_D']:.2f} D (ABS 25 % D, DNV {'twin' if twin else 'single'} screw {dnv_c:.2f} D for {Z} blades)", "propeller")
        else:
            rep.add("Propeller tip clearance", "warn", f"{tc:.2f} D to the hull, less than the {req['tip_clearance_over_D']:.2f} D asked "
                    f"(ABS 25 % D" + (f"; it meets DNV's {dnv_c:.2f} D" if tc >= dnv_c else f", DNV {dnv_c:.2f} D") + "): the pressure pulses on "
                    "the hull grow as the clearance falls (about clearance^-1.5)", "propeller",
                    "set propeller.placement: auto (the largest disk that meets the clearances), or a smaller diameter")
        c7 = m.get("clearance_07R_over_D")
        rep.add("Propeller clearance at 0.7 R", "ok" if c7 >= req["clearance_07R_over_D"] - 1e-9 else "warn",
                f"{c7:.2f} D from the 0.7 R circle to the hull; " + (f"asked {req['clearance_07R_over_D']:.2f} D (twin screws: no propeller "
                "post, the tip figure)" if twin else f"DNV asks (0.35 - 0.02 Z) D = {req['clearance_07R_over_D']:.2f} D"), "propeller")
    bc = m.get("baseline_clearance_over_D")
    if bc is not None:
        rep.add("Propeller baseline clearance", "ok" if bc >= req["baseline_clearance_over_D"] - 1e-9 else "warn",
                f"the tip is {bc:.3f} D above the base line" if bc >= 0 else f"the tip is {-bc:.3f} D below the base line",
                "propeller", None if bc >= req["baseline_clearance_over_D"] - 1e-9 else
                "DNV asks 0.035 D, and the propeller does not normally reach below the base line (MAN)")
    ti = m["tip_immersion_over_D"]
    rep.add("Propeller tip immersion", "ok" if ti >= 0.5 else ("info" if ti >= req["tip_immersion_over_D"] else "warn"),
            f"the tip is {ti:.2f} D under the still waterline" + ("" if ti >= 0.5 else
            "; design practice keeps about 0.5 D so the propeller stays submerged in ballast with an aft trim (Schneekluth and Bertram)"),
            "propeller")
    if T > 0:
        dt = D / T
        rep.add("Propeller diameter over draught", "ok" if dt <= 0.65 else ("info" if dt <= 0.75 else "warn"),
                f"D/T {dt:.3f}; MAN's upper limits: 0.65 bulk carriers and tankers, 0.75 container ships, 0.85 ro-pax", "propeller")


UPDATE_WORDS = {
    "given": "the propeller given in the configuration (its curve and diameter)",
    "before_run": "designed before the run from Holtrop and Mennen's estimate",
    "after_bare_hull": "redesigned after the bare hull from its CFD resistance (Holtrop's w and t), before the disk is switched on",
    "second_pass": "redesigned after the bare hull, then a second pass with the propeller recommended from the CFD resistance and the CFD's own w and t",
}


def _bare_iterations(rep: "Report", cfg: dict, params: dict) -> None:
    """Enough iterations for the bare hull's drag to show a whole swing: the self-propulsion point's R_T0 is the mean over
    whole swings of it, else the mean of the last iterations, which sat 10 to 60 % off in the live runs."""
    from . import budget
    from . import powering as pw_mod

    try:
        sw = params.get("sweep") or {}
        if sw.get("enabled") and sw.get("speeds"):
            speeds = [float(v) for v in sw["speeds"]]
            base = int((cfg.get("sweep") or {}).get("iterations_per_speed") or (cfg.get("solver") or {}).get("iterations") or 3000)
            caps = pw_mod.sweep_phase_iterations(params, cfg, speeds, budget.sweep_iterations(params, cfg, speeds, base))["bare"]
            scale = [b / 1000.0 for b in budget.sweep_iterations(params, cfg, speeds, 1000)]
        else:
            speeds, caps, scale = [float(params["speed"]["V"])], [int(pw_mod.settings(cfg)["bare_iterations"])], [1.0]
        passes = [budget.hull_flow_throughs(params, cfg, n, v) for v, n in zip(speeds, caps)]
    except Exception as exc:
        rep.add("Bare-hull iterations", "info", f"not worked out: {exc}", "propeller")
        return
    k = min(range(len(speeds)), key=lambda i: passes[i])
    need = pw_mod.BARE_PASSES_MIN
    where = f"at most {caps[k]} iterations at {speeds[k]:.4g} m/s: the water passes the hull about {passes[k]:.0f} times (an estimate)"
    if passes[k] >= need:
        rep.add("Bare-hull iterations", "ok", f"the bare hull runs {where}; about {need:.0f} passes give a mean over whole swings of its "
                "drag (the live runs needed 7 to 12)", "propeller")
        return
    K = int(math.ceil(need / (passes[k] / caps[k]) / max(scale[k], 1e-9) / 50.0) * 50)
    rep.add("Bare-hull iterations", "warn", f"the bare hull runs {where}. In the live runs its drag swung over 4 to 6 passes and a mean "
            f"over a whole swing needed 7 to 12; with fewer than about {need:.0f}, R_T0 may be the mean of the last iterations of a "
            "swing (10 to 60 % off there), and t, w_T and the powers with it", "propeller",
            f"powering.bare_iterations about {K} (the bare hull still ends once its drag has settled)")


def _propeller_choice(rep: "Report", cfg: dict, params: dict, pr: dict) -> None:
    """Which propeller the disk will carry, the rule for its diameter, the shaft speed, and (no shaft speed) the shaft speed
    recommended before the run (Holtrop and Mennen's estimate)."""
    from . import arrangement as arr_mod
    from . import propdesign

    mode = arr_mod.propeller_update(cfg)
    pw = cfg.get("powering") or {}
    extra = ""
    if mode == "second_pass":
        n2 = int(pw.get("self_propelled_iterations") or (cfg.get("solver") or {}).get("iterations") or 1500)
        extra = (f"; up to {max(1, min(3, int(pw.get('max_passes') or 2)))} passes, each up to {n2} more iterations of the self-propelled "
                 "phase on the same mesh (the bare hull is not solved again)")
    rep.add("Propeller choice", "info", UPDATE_WORDS[mode] + extra, "propeller")
    if mode == "given":
        return
    s = propdesign.settings(cfg)
    D_mesh = float(pr.get("diameter") or 0.0)
    floor = float(pw.get("same_mesh_floor") or 0.6)
    if s.get("shaft_rpm"):
        rule = f"the best diameter at the shaft speed given, {float(s['shaft_rpm']):g} rpm (ship), at most the largest that fits"
    elif str(s.get("diameter_rule") or "efficiency").lower().startswith("eff"):
        rule = (f"the smallest diameter within {100 * float(s.get('diameter_tolerance') or 0.01):.1f} % of the best efficiency, at most "
                "the largest that fits")
    else:
        rule = "the largest diameter that fits the stern"
    rep.add("Propeller diameter", "info", f"{rule}; the mesh is built around the largest that fits ({D_mesh:.4g} m at model scale), and any "
            f"disk down to {floor:g} of it runs on that mesh (a smaller one gets a new mesh, started from the bare hull)", "propeller")
    try:
        d = propdesign.design(None, params, cfg, None, _room=propdesign.room_from_disk(params, propdesign._scale(None, cfg)))
        ch = propdesign.choice(d)
    except Exception as exc:
        rep.add("Propeller before the run", "info", f"not estimated: {exc}", "propeller")
        return
    if not ch:
        rep.add("Propeller before the run", "warn", f"no B-series propeller passes at Holtrop's estimate: {d.get('no_recommendation')}", "propeller")
        return
    note = d.get("rpm_note") or ""
    rep.add("Propeller before the run", "info",
            f"B{ch['Z']}-{100 * ch['AE_A0']:.0f}, P/D {ch['P_D']:.3f}, D {ch['D']:.4g} m, {ch['rpm']:.4g} rpm, eta_D {ch['eta_D']:.3f} from "
            f"Holtrop and Mennen's estimate" + (" (the disk's propeller)" if mode == "before_run" else " (replaced by the CFD's after the bare hull)")
            + (f". {note}" if note else ""), "propeller")
    if float(ch["D_model"]) < floor * D_mesh - 1e-12:
        rep.add("Propeller and the mesh", "warn", f"the estimate's diameter is {float(ch['D_model']) / D_mesh:.2f} of the mesh's disk: a new mesh "
                "may follow the bare hull (it adds the meshing and about 200 iterations)", "propeller")


def _propeller_series_and_cavitation(rep: "Report", cfg: dict, params: dict, pr: dict) -> None:
    """A working disk's B-series curve inside the series' tested range, and its blade area against Keller's minimum and
    Burrill's back-cavitation line at the thrust the resistance asks for (Holtrop's estimate before a run)."""
    from . import propdesign

    ow = ((cfg.get("propeller") or {}).get("open_water")) or {}
    if str(ow.get("source") or "bseries").lower() not in ("bseries", "b-series", "wageningen"):
        return
    try:
        Z, AE, PD = int(ow.get("Z", 4)), float(ow.get("AE_A0", 0.55)), float(ow.get("P_D", 1.0))
    except (TypeError, ValueError):
        return
    lo, hi = propdesign.AE_RANGE.get(Z, (0.30, 1.05))
    bad = [s for s, c in ((f"Z {Z} (the series has 2 to 7)", 2 <= Z <= 7), (f"A_E/A_0 {AE:.2f} (tested {lo:.2f} to {hi:.2f} for {Z} blades)", lo - 1e-9 <= AE <= hi + 1e-9),
                          (f"P/D {PD:.2f} (0.5 to 1.4)", 0.5 <= PD <= 1.4)) if not c]
    rep.add("B-series range", "ok" if not bad else "warn", "inside the series' tested range" if not bad else "outside: " + "; ".join(bad), "propeller",
            None if not bad else "the polynomials are fitted to the tested propellers: outside them they extrapolate")
    try:
        c = propdesign.check_propeller(None, params, cfg, Z, AE, PD, float(pr["diameter"]), float(pr["z"]))
    except Exception as exc:
        rep.add("Propeller cavitation", "info", f"not estimated: {exc}", "propeller")
        return
    k = c["keller"]
    rep.add("Blade area (Keller)", "ok" if AE >= k - 1e-9 else "warn",
            f"A_E/A_0 {AE:.2f} against Keller's minimum {k:.2f} for the estimated thrust {c['T'] / 1e3:.4g} kN ({c['basis']})", "propeller",
            None if AE >= k - 1e-9 else "a larger blade area (or more immersion) keeps the propeller free of cavitation")
    b = c.get("burrill")
    if b:
        rep.add("Back cavitation (Burrill)", "ok" if b["margin"] >= 0 else "warn",
                f"tau_c {b['tau_c']:.3f} at sigma_0.7R {b['sigma_07R']:.3f}, against {b['tau_limit']:.3f} on the {b['line_pct']} % line "
                f"(margin {100 * b['margin']:+.0f} %)", "propeller",
                None if b["margin"] >= 0 else f"a blade area of at least {b['AE_min']:.2f} puts it on the line")


def run_setup_checks(cfg: dict, params: dict, hull=None, cpu_count: Optional[int] = None) -> Report:
    """All set-up checks.  ``hull``: optional trimesh of the hull in the CFD frame (bounds, containment)."""
    rep = Report()
    h, d, s, sp = params["hydrostatics"], params["domain"], params["mesh_sizes"], params["speed"]
    L, T, B = float(h["LWL"]), float(h["T"]), float(h["BWL"])
    V = float(sp["V"])
    V_size = float(sp.get("sizing_speed", V))
    g = float(params["gravity"])
    rho, mu = float(params["fluids"]["water"]["rho"]), float(params["fluids"]["water"]["mu"])
    full = d.get("symmetry", "half") == "full"
    rise = na.dynamic_head_height(V_size, g)
    lam = na.transverse_wavelength(V_size, g)
    bounds = np.array(params["baseline_adjustment"]["hull_bounds_cfd_frame"], dtype=float)
    hull_lo, hull_hi = bounds[0], bounds[1]
    cpu_count = cpu_count or os.cpu_count() or 1

    # ---- geometry ------------------------------------------------------------------------
    ext = hull_hi - hull_lo
    if ext[0] >= ext[1] and ext[0] >= ext[2]:
        rep.add("Hull orientation", "ok", f"length {ext[0]:.3f} m along x, beam {ext[1]:.3f} m, height {ext[2]:.3f} m", "geometry")
    else:
        rep.add("Hull orientation", "fail", f"the hull is not longest along x (x {ext[0]:.3f}, y {ext[1]:.3f}, z {ext[2]:.3f} m)", "geometry",
                "set hull.length_axis / up_axis so the stern-bow axis is the longest extent")
    if hull is not None:
        try:
            wt = bool(hull.is_watertight)
            vol = float(abs(hull.volume))
            rep.add("Hull watertight", "ok" if wt else "fail", f"{'closed' if wt else 'open'} surface, {len(hull.faces)} triangles, volume {vol:.4g} m³", "geometry",
                    None if wt else "repair the CAD (gaps, missing deck or transom) — the hydrostatics and the boolean subtraction need a closed solid")
        except Exception as exc:
            rep.add("Hull watertight", "warn", f"could not be evaluated: {exc}", "geometry")
    freeboard = float(h["freeboard"])
    if freeboard <= 0:
        rep.add("Freeboard", "fail", "the waterline is above the top of the hull", "geometry", "lower the draft or load a hull with a deck")
    elif freeboard < 1.5 * rise:
        rep.add("Freeboard vs bow wave", "warn", f"freeboard {units.length(freeboard, 3)}, bow stagnation rise {units.length(rise, 3)} at {V_size:.3g} m/s: the deck may be wetted", "geometry",
                "give the hull a deck / bulwark or accept green water on the fore deck")
    else:
        rep.add("Freeboard vs bow wave", "ok", f"freeboard {units.length(freeboard, 3)} > 1.5 x stagnation rise {units.length(rise, 3)}", "geometry")
    height = float(h["top_z"] - h["keel_z"])
    frac = T / height if height > 0 else 0.0
    rep.add("Draft", "ok" if 0.1 <= frac <= 0.9 else "warn", f"T = {T:.4f} m = {100*frac:.0f} % of the hull height; displacement {h['DISP']/1000:.4g} t, CB {h['CB']:.3f}", "geometry",
            None if 0.1 <= frac <= 0.9 else "check the draft / displacement input and the mesh units (hull.units_scale)")
    sym_in = params.get("symmetry", {})
    hull_cfg = cfg.get("hull", {}) or {}
    heel, drift = float(hull_cfg.get("heel_deg", 0.0) or 0.0), float(hull_cfg.get("drift_deg", 0.0) or 0.0)
    if not full and (abs(heel) > 1e-9 or abs(drift) > 1e-9):
        rep.add("Symmetry", "fail", f"heel {heel} deg / drift {drift} deg with a half domain", "geometry", "set domain.symmetry: full for an asymmetric attitude")
    else:
        note = f"{sym_in.get('input_kind', '?')} hull input, {'full' if full else 'half'} domain" + (
            f" ({sym_in['why']})" if sym_in.get("why") else "")
        if full and abs(heel) < 1e-9 and abs(drift) < 1e-9:
            note += " — a symmetric case runs twice as fast in a half domain"
        rep.add("Symmetry", "ok" if not (full and abs(heel) < 1e-9 and abs(drift) < 1e-9) else "info", note, "geometry")
    if abs(float(params["baseline_adjustment"].get("trim_deg", 0.0))) > 5:
        rep.add("Static trim", "warn", f"trim {params['baseline_adjustment']['trim_deg']} deg is large for a still-water run", "geometry")

    # ---- domain ---------------------------------------------------------------------------
    from . import autosize as az_mod

    dcfg = az_mod.effective_domain_cfg(cfg["domain"])
    # the domain as built: the automatic sizing may lengthen it (waves at the highest speed, the wave window before the beach)
    x_fwd, x_aft = min(-0.5 * L, float(bounds[0][0])), max(0.5 * L, float(bounds[1][0]))
    built = {"upstream_L": (x_fwd - float(d["x_in"])) / L, "downstream_L": (float(d["x_out"]) - x_aft) / L,
             "half_width_L": float(d["y_max"]) / L}
    why_x = (d.get("derivation") or {})
    for key, lo_ok, label in (("upstream_L", 0.5, "upstream length"), ("downstream_L", 1.0, "downstream length"), ("half_width_L", 1.0, "half width")):
        val = float(dcfg[key])
        got = built[key] if built[key] > 0 else val
        more = (f" (configured {val:g} L; " + str(why_x.get("x_out" if key == "downstream_L" else "x_in", "lengthened")) + ")") \
            if got > val * (1 + 1e-3) and key != "half_width_L" else ""
        rep.add(f"Domain {label}", "ok" if got >= lo_ok - 1e-9 else "warn", f"{got:.3g} L (workshop {lo_ok:g} L or more){more}", "domain",
                None if got >= lo_ok - 1e-9 else f"increase domain.{key} so the boundaries do not reflect the wave system")
    depth = -float(d["z_bottom"])
    if depth < 0.5 * lam:
        rep.add("Domain depth vs wavelength", "warn", f"depth {depth:.3g} m < half the transverse wavelength {0.5*lam:.3g} m (V {V_size:.3g} m/s)", "domain",
                "increase domain.depth_T; the bottom will influence the wave pattern (deep-water condition h > lambda/2)")
    else:
        rep.add("Domain depth vs wavelength", "ok", f"depth {depth:.3g} m >= lambda/2 = {0.5*lam:.3g} m", "domain")
    fnh = V_size / math.sqrt(g * depth) if depth > 0 else float("inf")
    rep.add("Depth Froude number", "ok" if fnh < 0.30 else "warn",
            f"Fnh = {fnh:.3f} ({'deep water' if fnh < 0.30 else 'finite-depth wave effects start around Fnh ~ 0.30 per ITTC'})", "domain",
            None if fnh < 0.30 else "increase domain.depth_T / domain.min_depth_L unless shallow water is intended")
    air = float(d["z_top"])
    rep.add("Air height", "ok" if air >= 1.5 * rise else "warn",
            f"{air:.3g} m above the free surface; bow wave rise {units.length(rise, 3)}, freeboard {units.length(freeboard, 3)}", "domain",
            None if air >= 1.5 * rise else "increase domain.air_height_T")
    # a deck flush with the domain top (the demo: deck at 2 T, air height 1 T) is inside; the waterline solver's
    # tolerance must not decide it
    flush = 1e-5 * max(float(hull_hi[2] - hull_lo[2]), 1e-6)
    inside = (hull_lo[0] > d["x_in"] and hull_hi[0] < d["x_out"] and hull_lo[2] > d["z_bottom"] and hull_hi[2] <= d["z_top"] + flush
              and abs(hull_hi[1]) < d["y_max"] and abs(hull_lo[1]) < d["y_max"])
    top_only = not inside and (hull_lo[0] > d["x_in"] and hull_hi[0] < d["x_out"] and hull_lo[2] > d["z_bottom"]
                               and abs(hull_hi[1]) < d["y_max"] and abs(hull_lo[1]) < d["y_max"])
    rep.add("Hull inside the domain", "ok" if inside else "fail",
            f"hull x [{hull_lo[0]:.3g}, {hull_hi[0]:.3g}] z [{hull_lo[2]:.3g}, {hull_hi[2]:.3g}] in domain x [{d['x_in']:.3g}, {d['x_out']:.3g}] z [{d['z_bottom']:.3g}, {d['z_top']:.3g}]"
            + (f"; the deck rises {1e3 * (hull_hi[2] - d['z_top']):.3g} mm above the domain top" if top_only else ""),
            "domain", None if inside else ("raise domain.air_height_T so that the whole hull is inside the domain" if top_only
                                           else "enlarge the domain ratios or check the hull units"))
    water_section = (d["y_max"] - d.get("y_min", 0.0)) * depth
    am = float(h["AM"]) * (0.5 if not full else 1.0)
    blockage = am / water_section if water_section > 0 else 1.0
    rep.add("Blockage", "ok" if blockage < 0.01 else "warn", f"midship area / water section = {100*blockage:.2f} %", "domain",
            None if blockage < 0.01 else "widen or deepen the domain (towing-tank practice: blockage below 1 %)")

    # ---- bodies of influence ---------------------------------------------------------------
    from .bois import BOI

    bois = [BOI.from_dict(b) for b in d.get("bois", []) if b.get("enabled", True)]
    if not bois:
        rep.add("Bodies of influence", "fail", "no BOI is enabled", "boi", "enable at least the wake box — the free surface needs the refinement")
    else:
        allb = np.array([b.bounds() for b in bois])
        x1, y1, z0, z1 = allb[:, 1].max(), allb[:, 3].max(), allb[:, 4].min(), allb[:, 5].max()
        x_stern = float(h["x_stern"] - h["x_mid"])
        wake_len = x1 - x_stern
        rep.add("BOI wake coverage", "ok" if wake_len >= 0.5 * L else "warn", f"refinement reaches {wake_len/L:.2f} L behind the stern (Kelvin wake)", "boi",
                None if wake_len >= 0.5 * L else "extend the wake BOI at least 0.5 L behind the stern")
        kelvin_w = math.tan(math.radians(na.KELVIN_HALF_ANGLE_DEG)) * min(wake_len, L) + 0.5 * B
        rep.add("BOI Kelvin wedge width", "ok" if y1 >= 0.9 * kelvin_w else "warn", f"BOI half width {y1:.3g} m, Kelvin wedge at 1 L astern {kelvin_w:.3g} m", "boi",
                None if y1 >= 0.9 * kelvin_w else "widen the wake BOI (0.4 L in the workshop) or add a Kelvin wedge BOI")
        rep.add("BOI vertical extent", "ok" if z0 <= -1.0 * T and z1 >= 1.2 * rise else "warn", f"z from {z0:.3g} m to {z1:.3g} m (draft {T:.3g} m, bow rise {units.length(rise, 3)})", "boi",
                None if z0 <= -1.0 * T and z1 >= 1.2 * rise else "the BOI should cover the whole wetted hull and the wave crests")
        feats = params.get("features") or {}
        lam_lo = float(feats.get("wavelength_min") or lam)        # the shortest waves of the speed range
        lam_hi = float(feats.get("wavelength_max") or lam)
        v_wave = s.get("wave_sizing_speed")
        _vs = [float(v) for v in ((params.get("sweep") or {}).get("speeds") or [])] + [float(sp["V"]), float(V_size)]
        v_lo_f, v_hi_f = min(_vs), max(_vs)
        # a sweep sized for its highest speed (the default) is judged there; the lowest speed is then stated, not failed
        at_top = bool(v_wave and v_hi_f and v_lo_f and abs(float(v_wave) - float(v_hi_f)) < 1e-9 and float(v_hi_f) > float(v_lo_f) * (1 + 1e-9))
        lam_judge, where = (lam_hi, "at the highest speed") if at_top else (lam_lo, "at the lowest speed")
        for b in bois:
            if (b.name in ("boi_transom", "boi_propeller") or b.name.startswith(("boi_propwake_",)) or boi_mod_is_disk(b.name)) \
                    and getattr(b, "auto", False):
                continue                                           # local boxes of the hull, not wave zones
            cells_per_lambda = lam_judge / b.size_mesh
            # ITTC 7.5-03-02-03 asks for about 40 cells per transverse wavelength on the free surface; the
            # workshop mesh has 34
            st = "ok" if cells_per_lambda >= 33 else ("warn" if cells_per_lambda >= 15 else "fail")
            if st == "fail" and len(bois) > 1 and b.name != "boi_wake":
                st = "warn"                                        # an extra, coarser box of the user's: the wave zone decides
            rep.add(f"BOI {b.name} resolves the waves", st, f"{cells_per_lambda:.0f} cells per transverse wavelength ({units.length(lam_judge, 3)} {where}) at {units.length(b.size_mesh, 3)}", "boi",
                    None if st == "ok" else "reduce the BOI cell size or raise the lowest speed (ITTC: ~40 cells per wavelength; the workshop mesh has 34)")
            if at_top and b.name == "boi_wake":
                n_lo = lam_lo / b.size_mesh
                rep.add("Waves at the lowest sweep speed", "info" if n_lo >= 20 else "warn",
                        f"the mesh is sized for the highest speed; at the lowest speed ({float(v_lo_f):.3g} m/s) the waves are {units.length(lam_lo, 3)} long: "
                        f"{n_lo:.0f} cells per wavelength", "boi",
                        None if n_lo >= 20 else "the wave resistance at the lowest speeds is under-resolved: narrow the speed range, or set sweep.waves_sized_for to "
                        "'lowest' (finer, larger mesh)")
            ratio = b.size_mesh / s["face_size_ship"]
            if ratio > 8:
                rep.add(f"BOI {b.name} vs hull face size", "warn", f"BOI size is {ratio:.0f} x the hull face size", "boi", "a jump above ~8 needs many transition layers; refine the BOI or coarsen the hull faces")

    # ---- mesh sizing ------------------------------------------------------------------------
    cells_L = L / s["face_size_ship"]
    st = "ok" if cells_L >= 150 else ("warn" if cells_L >= 80 else "fail")
    rep.add("Hull face size", st, f"{units.length(s['face_size_ship'], 3)} = L/{cells_L:.0f} (workshop L/300)", "sizing",
            None if st == "ok" else "reduce mesh.face_size_ship; fewer than ~100 cells along the hull cannot carry the pressure distribution")
    rep.add("Surface max size", "ok" if s["max_size"] <= L / 20 else "warn", f"{units.length(s['max_size'], 3)} = L/{L / s['max_size']:.0f}", "sizing",
            None if s["max_size"] <= L / 20 else "reduce mesh.max_size")
    if s["min_size"] > s["face_size_ship"] * 1.001:
        rep.add("Surface min size", "warn", f"min size {units.length(s['min_size'], 3)} is larger than the hull face size {units.length(s['face_size_ship'], 3)}", "sizing", "set mesh.min_size <= face_size_ship")
    band = float(s["prism_band_thickness"])
    rep.add("Free-surface prism band", "ok" if band >= 0.4 * rise else "warn",
            f"{s['prism_layers']} layers x {units.length(s['prism_first_height'], 3)} = {units.length(band, 3)} each side; bow wave rise {units.length(rise, 3)} at {V_size:.3g} m/s", "sizing",
            None if band >= 0.4 * rise else "enable mesh.adapt_prism_band_to_speed or add layers so the band covers the wave elevation")
    pd = params.get("prism_design") or {}
    if s.get("hull_prisms_enabled"):
        tgt = float(s.get("hull_prism_target_yplus", 0.0))
        if tgt <= 1.0 or 30.0 <= tgt <= 300.0:
            st = "ok"
        elif 1.0 < tgt < 30.0:
            st = "warn"
        else:
            st = "warn"
        rep.add("Hull prism layers / y+", st, f"target y+ {tgt:g} -> first height {units.length(s['hull_prism_first_height'], 3)}, {s['hull_prism_layers']} layers, growth {s['hull_prism_growth']}, "
                f"sized at {V_size:.3g} m/s", "sizing", None if st == "ok" else "use y+ <= 1 (wall resolved) or 30..300 (wall functions); 5..30 is the buffer layer")
        tr = pd.get("transition_ratio")
        if tr is not None:
            rep.add("Prism stack transition", "ok" if 0.3 <= tr <= 1.5 else "warn", f"last layer / hull face size = {tr:.2f} (stack {units.length(pd.get('total_thickness', 0), 3)}, "
                    f"boundary layer ~{units.length(pd.get('bl_thickness', 0), 3)})", "sizing", None if 0.3 <= tr <= 1.5 else "adjust mesh.hull_prisms.layers / growth so the last layer matches the surface size")
        try:                                           # what this hull asks for (yplus.recommend_yplus), beside what is set
            sp_all = [float(v) for v in (pd.get("yplus_by_speed") or {})] + [float(V_size)]
            rec = yp_mod.recommend_yplus(sp_all, L, rho, mu, features=params.get("features") or {},
                                         cb=(params.get("hydrostatics") or {}).get("CB"))
            rep.add("Hull y+ recommended", "info", yp_mod.recommendation_text(rec) + f" Set now: {tgt:g}.", "sizing")
        except Exception:
            pass
        for v, y in (pd.get("yplus_by_speed") or {}).items():
            if y > 1.05 * tgt:
                rep.add("y+ at sweep speed", "fail", f"y+ {y:.0f} at {v} m/s exceeds the target {tgt:g}: the mesh was not sized for the highest speed", "sizing",
                        "enable sweep.size_mesh_for_max_speed")
            elif 5.0 < y < 28.0:
                rep.add("y+ at sweep speed", "warn", f"y+ {y:.1f} at {v} m/s lies in the buffer layer (5 < y+ < 28)", "sizing",
                        "raise mesh.hull_prisms.target_yplus so the lowest sweep speed stays >= 30, or use wall-resolved y+ <= 1")
    else:
        y_est = yp_mod.yplus_for_first_height(s["face_size_ship"], V_size, L, rho, mu)
        rep.add("Hull prism layers / y+", "warn", f"no hull prism layers: the first cell is ~the face size, y+ ~ {y_est:.0f} at {V_size:.3g} m/s", "sizing",
                "enable mesh.hull_prisms for a controlled y+ (the workshop mesh had none)")
    est = estimate_cell_count(params)
    ram = _ram_gb()
    procs = int(cfg["solver"].get("processor_count", 4))
    st = "ok" if est["total"] < 20e6 else "warn"
    detail = f"~{est['total']/1e6:.2f} M cells (BOIs {est['boi']/1e6:.2f} M, core {est['core']/1e6:.2f} M, free-surface prisms {est['free_surface_prisms']/1e6:.2f} M, hull prisms {est['hull_prisms']/1e6:.2f} M); ~{est['memory_gb']:.1f} GB"
    if ram and est["memory_gb"] > 0.8 * ram:
        st = "fail"
        detail += f" against {ram:.0f} GB installed"
    rep.add("Cell count estimate", st, detail, "sizing", None if st == "ok" else "coarsen the BOIs / max size or run on a bigger machine")
    per_proc = est["total"] / max(procs, 1)
    rep.add("Cells per solver process", "ok" if per_proc >= 30e3 else "warn", f"{per_proc/1e3:.0f} k on {procs} processes ({cpu_count} CPUs seen)", "sizing",
            None if per_proc >= 30e3 else "fewer processes: below ~30 k cells per process the parallel efficiency collapses")
    if procs > cpu_count:
        rep.add("Processor count", "warn", f"solver.processor_count {procs} > {cpu_count} CPUs on this machine", "solver", "reduce solver.processor_count (or run on the workstation)")
    from . import sequencing as seq_mod

    if seq_mod.enabled(cfg):                             # the mesh sequence: what it will run, before it runs
        try:
            lv = seq_mod.plan(cfg, params)
            s_q = seq_mod.settings(cfg)
            free, why = seq_mod.free_motion_possible(cfg, s_q)
            sizes = ", ".join(f"x{r['factor']:.3g}" + (f" ~{r['cells_estimate'] / 1e6:.2g} M" if r.get("cells_estimate") else "") for r in lv)
            caps = f"the coarse meshes at most {int(s_q['level_iterations'])} iterations each" if len(lv) > 1 else "one mesh"
            motion = ("the hull moved to its sinkage and trim between the meshes"
                      + (", a coarse mesh stopping when its drag and its sinkage and trim have settled" if s_q.get("level_attitude_stop", True) else "")
                      + (f", the last mesh solved again at most {int(s_q['repeat_last'])} time(s) when they have not" if int(s_q.get("repeat_last") or 0) else "")
                      if free else f"the hull fixed ({why})")
            rep.add("Mesh sequence", "info", f"{len(lv)} meshes, coarse to fine ({sizes}); {caps}; {motion}", "sizing")
            coarse = lv[0].get("cells_estimate") if lv else None
            if coarse is not None and len(lv) > 1 and coarse < 20e3:
                rep.add("Mesh sequence: coarsest mesh", "warn", f"the coarsest mesh would have only ~{coarse / 1e3:.0f} k cells", "sizing",
                        "use fewer levels (sequence.levels) or a smaller ratio between them (sequence.ratio)")
        except Exception as exc:
            rep.add("Mesh sequence", "warn", f"the sequence could not be planned: {exc}", "sizing")
    ref = (cfg.get("mesh", {}) or {}).get("refinement", {}) or {}
    if ref:
        fine = min(float(v) for v in (ref.get("levels") or {"fine": 0.7071}).values())
        rep.add("Refinement study budget", "info", f"fine level (x{fine:.3g}) ~{est['total']/fine**3/1e6:.1f} M cells, ~{est['memory_gb']/fine**3:.0f} GB", "sizing")

    # ---- speed / solver ---------------------------------------------------------------------
    fn, re = float(sp["Fn"]), float(sp["Re"])
    from . import tank

    fn_note = tank.froude_note(fn)
    fn_ok = 0.05 <= fn <= tank.FROUDE_LIMIT
    rep.add("Froude number", "ok" if fn_ok else "warn", f"Fn = {fn:.4f} at {V:.4g} m/s ({sp['knots']:.3g} kn)", "speed",
            None if fn_ok else (fn_note or "below 0.05 the wave resistance is negligible: the resistance is almost all friction"))
    sc = params.get("scale") or {}
    if float(sc.get("ratio") or 1.0) > 1.0 + 1e-12:
        rep.add("Scale", "info", f"lambda = {sc['ratio']:g}: the model runs at 1/{sc['ratio']:g} of the file's size and at {V:.4g} m/s; "
                f"the ship ({sc.get('L_ship', 0):.4g} m) at {sc.get('V_ship', 0):.4g} m/s ({sc.get('V_ship', 0) / 0.5144444:.3g} kn), "
                "reached by ITTC-78 from the model result", "speed")
    wat = (params.get("fluids") or {}).get("water") or {}
    if wat:
        rho_w, mu_w = float(wat.get("rho", 0) or 0), float(wat.get("mu", 0) or 0)
        what = (f"{tank.WATER_NAMES.get(wat.get('type'), wat.get('type'))} at {float(wat['temperature_c']):g} °C ({wat.get('source')})"
                if wat.get("type") in tank.TABLES and wat.get("temperature_c") is not None else "values as given")
        rep.add("Water", "info", f"{what}: density {rho_w:.4f} kg/m³, viscosity {mu_w:.4e} Pa s", "speed")
    rep.add("Reynolds number", "ok" if re >= 5e5 else "warn", f"Re = {re:.3g}", "speed", None if re >= 5e5 else "transitional flow: a fully turbulent RANS model over-predicts the friction")
    scfg = cfg["solver"]
    it = int(scfg.get("iterations", 3000))
    try:
        from . import budget

        ft_words = "; " + budget.words(params, cfg, it).split(": ", 1)[1]
    except Exception:
        ft_words = ""
    rep.add("Iterations", "ok" if it >= 1000 else "warn", f"{it} pseudo-transient iterations, time-scale factor {scfg.get('time_scale_factor', 0.1)}{ft_words}", "solver",
            None if it >= 1000 else "the workshop needed ~3000 iterations for the forces to settle")
    tsf = float(scfg.get("time_scale_factor", 0.1))
    if not 0.02 <= tsf <= 1.0:
        rep.add("Time-scale factor", "warn", f"{tsf} is outside the usual 0.05 .. 0.5", "solver")
    types = params.get("boundaries", {}).get("types", {}) or {}
    for name, want, status in (("inflow", "pressure-inlet", "fail"), ("outflow", "pressure-outlet", "warn"), ("ship", "wall", "fail"), ("interface", "internal", "fail")):
        got = types.get(name, want)
        rep.add(f"Boundary type {name}", "ok" if got == want else status, f"{got}", "solver", None if got == want else f"{name} should be {want} for the open-channel set-up")
    adv = scfg.get("advanced", {}) or {}
    from .solver_pyfluent import TURBULENCE_MODELS

    from . import motion_dfbi

    tm = str(adv.get("turbulence_model", "sst")).lower()
    rep.add("Turbulence model", "ok" if tm in TURBULENCE_MODELS else "fail", tm, "solver", None if tm in TURBULENCE_MODELS else f"choose one of {sorted(TURBULENCE_MODELS)}")
    if str(adv.get("vof_formulation", "implicit")).lower() == "explicit" and not motion_dfbi.is_transient(cfg):
        rep.add("VOF formulation", "warn", "explicit VOF needs a transient run; the solver is steady and keeps implicit", "solver")
    ia = scfg.get("interface_adaption", {}) or {}
    if ia.get("enabled"):
        lvl, freq = int(ia.get("max_level", 2)), int(ia.get("frequency", 100))
        st = "ok" if lvl <= 2 and freq >= 20 else "warn"
        rep.add("Interface adaption", st, f"predefined VOF criterion every {freq} iterations, max level {lvl}; cell count may grow by ~{1 + 0.4*lvl:.1f} x", "solver",
                None if st == "ok" else "max level 1-2 and 50+ iterations between adaptions keep the run stable")
    else:
        rep.add("Interface adaption", "info", "off (prism band alone resolves the free surface)", "solver")

    # ---- propeller plane ----------------------------------------------------------------------
    pr = params.get("propeller")
    if pr and pr.get("enabled", True):
        R = 0.5 * float(pr["diameter"])
        x_stern = float(h["x_stern"] - h["x_mid"])
        if pr["z"] + R >= 0.0:
            rep.add("Propeller disk submerged", "fail", f"disk top at z = {pr['z'] + R:.4g} m crosses the free surface", "propeller", "lower the propeller centre or reduce the diameter")
        elif pr["z"] + R > -0.1 * R:
            rep.add("Propeller disk submerged", "warn", f"disk top {abs(pr['z'] + R)*1e3:.0f} mm below the still waterline — the stern wave trough may ventilate it", "propeller")
        else:
            rep.add("Propeller disk submerged", "ok", f"disk top {abs(pr['z'] + R)*1e3:.0f} mm below the waterline, centre z = {pr['z']:.4g} m", "propeller")
        if pr["x"] < 0.0 or pr["x"] > x_stern + 0.1 * L:
            rep.add("Propeller plane position", "warn", f"x = {pr['x']:.4g} m is not in the stern region (midship 0 .. stern {x_stern:.4g} m)", "propeller", "a nominal wake plane sits just ahead of the stern")
        else:
            rep.add("Propeller plane position", "ok", f"x = {pr['x']:.4g} m, {(x_stern - pr['x'])/L*100:.1f} % L ahead of the stern", "propeller")
        if pr["z"] - R < d["z_bottom"] or abs(pr["y"]) + R > d["y_max"]:
            rep.add("Propeller disk inside the domain", "fail", "the disk leaves the domain", "propeller", "check propeller.y / z / diameter")
        _twin_layout(rep, params, full, hull)
        pmod_chk = str(((cfg.get("propeller") or {}).get("model")) or "none").lower()
        if pmod_chk in ("disk", "mrf_blade", "mrf", "blade_mrf"):
            try:
                _propeller_choice(rep, cfg, params, pr)
            except Exception as exc:
                rep.add("Propeller choice", "info", f"not evaluated: {exc}", "propeller")
        if not full and pr["y"] < -1e-9:
            rep.add("Propeller side", "warn", f"y = {pr['y']:.4g} m (port) in a half domain: the mirrored solution is used", "propeller", "give y >= 0 in a half domain")
        if hull is not None:
            try:
                th = np.linspace(0, 2 * math.pi, 48, endpoint=False)
                pts = []
                for rr in (0.5 * float(pr["hub_diameter"]), 0.7 * R, R):
                    pts.append(np.column_stack([np.full_like(th, pr["x"]), pr["y"] + rr * np.sin(th), pr["z"] + rr * np.cos(th)]))
                pts = np.vstack(pts)
                inside_hull = int(np.count_nonzero(hull.contains(pts)))
                rep.add("Propeller disk clear of the hull", "ok" if inside_hull == 0 else "fail",
                        f"{inside_hull} of {len(pts)} disk sample points inside the hull solid", "propeller",
                        None if inside_hull == 0 else "move the disk aft or lower / shrink it (the nominal wake plane must be in the water)")
            except Exception as exc:
                rep.add("Propeller disk clear of the hull", "info", f"not evaluated: {exc}", "propeller")
        _propeller_room(rep, cfg, params, pr, hull)
    else:
        rep.add("Propeller plane", "info", "nominal wake extraction off (propeller.enabled false)", "propeller")
    # ---- a working propeller (body-force disk or 3D rotating MRF blade, self-propelled run) ---------------------
    if str(((cfg.get("propeller") or {}).get("model")) or "none").lower() in ("disk", "mrf_blade", "mrf", "blade_mrf"):
        from . import propeller as prop_mod

        if not (pr and pr.get("enabled", True)):
            rep.add("Working propeller", "fail", "propeller.model is disk but there is no propeller plane", "propeller", "set propeller.enabled: true")
        else:
            D = float(pr["diameter"])
            V_run = float(params["speed"]["V"])
            head = V_run ** 2 / (2.0 * float(params.get("gravity", 9.81)))
            imm = -(float(pr["z"]) + 0.5 * D)
            if imm < 0.1 * D:
                rep.add("Working propeller: tip immersion", "fail", f"the tip is {imm * 1e3:.0f} mm under the still water, less than a tenth of the diameter: "
                        "the disk would push on air (a source cannot be kept to the water)", "propeller", "lower the propeller or reduce its diameter")
            elif imm + 1e-9 * D < 0.5 * head:
                rep.add("Working propeller: tip immersion", "warn", f"the tip is {imm * 1e3:.0f} mm under the still water, less than half the dynamic head "
                        f"V^2/2g ({head * 1e3:.0f} mm) the stern wave can draw down: watch the water fraction at the disk", "propeller")
            else:
                rep.add("Working propeller: tip immersion", "ok", f"the tip is {imm * 1e3:.0f} mm under the still water ({imm / D:.2f} D)", "propeller")
        if str(((cfg.get("propeller") or {}).get("model")) or "none").lower() in ("mrf_blade", "mrf", "blade_mrf"):
            d_chk = float((pr or {}).get("diameter") or 0.1)
            rep.add(
                "Working propeller: 3D MRF rotor mesh",
                "ok",
                f"3D rotating MRF cell zone (fluid_prop_mrf) with blade face size {1000.0 * max(0.014 * d_chk, 0.0008):.2f} mm, "
                "5 rotor y+ prism layers, and conformal internal mrf_interface",
                "propeller",
            )
        else:
            _disk_cells(rep, cfg, params)
        from . import arrangement as arr_mod

        arr = arr_mod.from_params(params)
        if not full and not (arr is not None and arr.allows_half()):
            rep.add("Working propeller: domain", "fail", "a half domain is set, but the swirl of a working propeller turns one way "
                    "(a half domain is exact only for twin propellers mirrored about the centre plane and turning opposite ways, "
                    "the starboard one wholly at y > 0)", "propeller", "set domain.symmetry: full (or auto)")
        elif not full:
            rep.add("Working propeller: domain", "ok", f"a half domain with the starboard propeller ({arr.first.hand}-handed); the port "
                    f"one is its mirror image, turning the other way", "propeller")
        try:
            ow = prop_mod.curve_from_cfg(cfg)
            rep.add("Open-water curve", "ok", f"{ow.source}: J {ow.J[0]:.3g} to {ow.J[-1]:.3g}, zero thrust at J {ow.j_zero_thrust():.3g}", "propeller")
        except Exception as exc:
            rep.add("Open-water curve", "fail", str(exc), "propeller", "give propeller.open_water (B-series Z, AE_A0, P_D, or a table or file of J, KT, KQ)")
        if pr and pr.get("enabled", True):
            _propeller_series_and_cavitation(rep, cfg, params, pr)
        if bool((cfg.get("sequence") or {}).get("enabled")):
            rep.add("Working propeller: run", "info", "a mesh sequence: the coarse meshes are solved bare, the last mesh bare and then with the "
                    "disk (when it is solved again for its sinkage and trim, the disk waits for that solve)", "propeller")
        elif bool((cfg.get("sweep") or {}).get("enabled")):
            rep.add("Working propeller: run", "info", "a speed sweep: every speed bare and then with the disk, in one session (the disk of the "
                    "speed before is left without load while the next speed's bare hull settles)", "propeller")
        if not bool((cfg.get("sequence") or {}).get("enabled")):
            _bare_iterations(rep, cfg, params)

    # ---- sweep ----------------------------------------------------------------------------------
    sw = params.get("sweep") or {}
    if sw.get("enabled"):
        speeds = list(sw.get("speeds") or [])
        fns = [na.froude_number(v, L, g) for v in speeds]
        st = "ok" if len(speeds) >= 2 else "warn"
        rep.add("Sweep speeds", st, f"{len(speeds)} speeds {min(speeds):.3g} .. {max(speeds):.3g} m/s (Fn {min(fns):.3f} .. {max(fns):.3f}); mesh sized for {sw.get('sizing_speed', max(speeds)):.3g} m/s", "sweep",
                None if st == "ok" else "a resistance curve needs at least 3-5 speeds")
        if max(fns) > 0.6 or min(fns) < 0.05:
            rep.add("Sweep Froude range", "warn", "part of the sweep lies outside Fn 0.05 .. 0.6", "sweep")
        if abs(float(sw.get("sizing_speed", 0.0)) - max(speeds)) > 1e-9:
            rep.add("Sweep sizing speed", "fail", "the mesh is not sized for the highest sweep speed", "sweep", "enable sweep.size_mesh_for_max_speed")
        base = int((cfg.get("sweep", {}) or {}).get("iterations_per_speed") or it)
        status, fix = "info", None
        try:
            from . import budget

            per = budget.sweep_iterations(params, cfg, speeds, base)
            ft = [budget.hull_flow_throughs(params, cfg, b, v) for v, b in zip(speeds, per)]
            extra = (f"; {min(per)} .. {max(per)} per speed, more at the slower speeds so the water passes the hull about "
                     f"{min(ft):.0f} .. {max(ft):.0f} times at each (an estimate)" if len(set(per)) > 1 else
                     f"; the water passes the hull about {min(ft):.0f} .. {max(ft):.0f} times per speed (an estimate)")
            total_it = sum(per)
            from . import powering as pw_mod

            if pw_mod.disk_model(cfg):                              # every speed bare and then with the disk: both phases count
                ph = pw_mod.sweep_phase_iterations(params, cfg, speeds, per)
                total_it = sum(ph["bare"]) + sum(ph["propeller"])
                extra += (f"; self-propelled, so per speed at most {min(ph['bare'])} .. {max(ph['bare'])} iterations bare and then "
                          f"{min(ph['propeller'])} .. {max(ph['propeller'])} with the disk")
            else:                               # resistance only (a self-propelled sweep's bare hull: "Bare-hull iterations")
                need = budget.SWING_PASSES_MIN
                k = min(range(len(speeds)), key=lambda i: ft[i])
                if ft[k] >= need:
                    status = "ok"
                    extra += f"; about {need:.0f} passes give a mean over a whole swing of the drag (the live runs needed 6.5 to 13.4)"
                else:
                    status = "warn"
                    extra += (f". At {speeds[k]:.4g} m/s the water passes the hull about {ft[k]:.0f} times: in the live runs a whole "
                              f"swing of the drag first came at 6.5 to 13.4 passes, and none in 9 or fewer after a cold start or a speed "
                              f"step; with fewer than about {need:.0f}, a speed's resistance may be the last iterations of a swing "
                              "(10 to 60 % off there)")
                    fix = (f"sweep.iterations_per_speed about {budget.base_for_passes(params, cfg, speeds, need)} "
                           "(a speed still ends once its drag has settled)")
        except Exception:
            total_it, extra = len(speeds) * base, ""
        rep.add("Sweep iteration budget", status, f"{total_it} iterations at most in total on one mesh{extra}", "sweep", fix)

    # ---- what was found on the hull ---------------------------------------------------------------
    ft = params.get("features") or {}
    if ft:
        tr = ft.get("transom") or {}
        if ft.get("bow_direction_suspect"):
            rep.add("Bow direction", "warn", "a flat end face is at the bow and none at the stern: the hull may point the wrong way", "geometry",
                    "turn the hull around (hull.length_axis, or 'Turn hull around' on the Geometry page)")
        if abs(float(ft.get("y_centre") or 0.0)) > 0.01 * B and str(params.get("symmetry", {}).get("input_kind", "")) != "half":
            rep.add("Hull centre plane", "warn", f"the hull's centre is {units.length(ft['y_centre'], 3)} off y = 0", "geometry",
                    "move the hull file's origin onto the centre plane: a half domain cuts the hull at y = 0")
        if not (0.3 <= L <= 500.0):
            rep.add("Hull length", "warn", f"L_WL = {L:.4g} m is outside 0.3 .. 500 m", "geometry", "check hull.units_scale (0.001 for a file in mm)")
        if tr.get("present"):
            if tr.get("immersed"):
                rep.add("Transom stern", "info", f"immersed {units.length(tr.get('immersion'), 3)}, {units.length(tr.get('breadth'), 3)} wide"
                        + (f"; Fn_T = {tr['Fn_T']:.2f}: {tr['regime']}" if tr.get("Fn_T") else "")
                        + ("; a wet or partly wet transom sheds an unsteady wake: expect an oscillating drag and judge the run by its period mean"
                           if tr.get("Fn_T") and tr["Fn_T"] < 4.5 else ""), "geometry")
            else:
                rep.add("Transom stern", "info", "the transom is above the still waterline (dry at rest)", "geometry")
        pr = params.get("propeller") or {}
        if pr.get("enabled") and tr.get("present") and pr.get("x") is not None:
            gap = float(tr.get("x", 0.0)) - float(pr["x"])
            D = float(pr.get("diameter") or 0.0)
            if abs(gap) < 0.25 * D:
                rep.add("Propeller disk vs transom", "warn", f"the disk is {units.length(gap, 3)} from the transom plane: the wake plane cuts the transom corner flow",
                        "propeller", "set propeller.placement: auto, or move the disk at least half a diameter ahead of the transom")

    # ---- housekeeping -----------------------------------------------------------------------------
    work = Path(cfg.get("work_dir", "runs/default"))
    try:
        work.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(str(work)).free / 1e9
        rep.add("Work directory", "ok" if free > 10 else "warn", f"{work} ({free:.0f} GB free)", "project", None if free > 10 else "a run writes several GB of case/data files")
    except Exception as exc:
        rep.add("Work directory", "fail", f"{work}: {exc}", "project", "set work_dir to a writable folder")
    synced = in_synced_folder(work) or in_synced_folder(Path((cfg.get("database", {}) or {}).get("path") or "runs/index.sqlite"))
    if synced:
        rep.add("Synced folder", "warn", f"the run folder or the run database lies in a cloud-synced folder ({synced})", "project",
                "Fluent writes multi-GB case files there and SQLite keeps a lock: point work_dir and database.path outside OneDrive/Dropbox "
                "(e.g. %LOCALAPPDATA%\\hullres\\runs)")
    if not str(cfg.get("project_name", "")).strip():
        rep.add("Project name", "fail", "empty", "project", "set project_name")
    return rep
