"""
arrangement.py — the propellers of a ship: one on the centre line, or two mirrored about it (twin screws).

    kind(prop_cfg)                         -> 'single' | 'twin'
    build(cfg, L, T, B, feats, hull)       -> the Arrangement the configuration asks for, the automatic placement filled in
                                              from the hull (``features.default_propeller``)
    arr.disks                              -> every propeller, starboard first, each a Disk (name, x, y, z, D, hub, hand)
    arr.modelled(domain)                   -> the disks the CFD domain holds: all in a full domain; in a half domain the
                                              disk on the centre line, or the starboard one of a mirrored pair
    arr.allows_half()                      -> whether a half domain is exact with these propellers working
    arr.as_params() / from_params(params)  -> the run folder: params["propellers"] (the list), params["arrangement"];
                                              params["propeller"] stays the first disk, as before 0.18.0

Every other module asks this one: nothing else knows how many propellers there are.  Three counts are kept apart:
the propellers on the ship (``n_propellers``, in the powering formulas), the disks in the CFD domain
(``modelled``: the sources, the reports, the inflow) and the domain's force factor (the hull forces only).

The hand: a right-handed screw turns clockwise seen from aft looking forward, so the tops of its blades move to
starboard.  Twin screws turn opposite ways; outward-turning (the tops moving away from the centre line, the usual
choice) has the starboard screw right-handed and the port one left-handed; inward-turning the reverse.  A mirrored pair
with opposite hands makes the flow symmetric about the centre plane, so a half domain with the starboard disk is exact
for a symmetric hull; a single screw's swirl turns one way and needs the full domain.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

KINDS = ("single", "twin", "triple", "quad")
TWIN_HANDS = ("outward", "inward")
# which propeller the working disk carries (powering.propeller_update): the one given in the configuration; or designed by
# the program before the run (Holtrop's estimate), after the bare hull (its CFD resistance), or then again in a second pass
# (the CFD resistance and the CFD's own w and t).  A configuration without the key keeps the propeller given (as before 0.19.0).
PROPELLER_UPDATES = ("given", "before_run", "after_bare_hull", "second_pass", "synthesized_blade")


def propeller_update(cfg: Optional[dict]) -> str:
    """The configuration's ``powering.propeller_update``: 'given' unless a working disk/MRF rotor and one of the automatic options."""
    pc = (cfg or {}).get("propeller") or {}
    if str(pc.get("model") or "none").lower() not in ("disk", "mrf_blade", "mrf", "blade_mrf") or not pc.get("enabled", True):
        return "given"
    v = str((((cfg or {}).get("powering")) or {}).get("propeller_update") or "given").lower().replace("-", "_").replace(" ", "_")
    return v if v in PROPELLER_UPDATES else "given"


def designs_itself(cfg: Optional[dict]) -> bool:
    """True when the program designs the disk's propeller (every option but 'given'): the mesh is then built around the
    largest disk that fits the stern, and the design chooses a diameter up to it."""
    return propeller_update(cfg) != "given"


def kind(prop_cfg: Optional[dict]) -> str:
    pc = prop_cfg or {}
    np_explicit = pc.get("n_propellers")
    if np_explicit is not None:
        try:
            ni = int(np_explicit)
            if ni >= 4:
                return "quad"
            if ni == 3:
                return "triple"
            if ni == 2:
                return "twin"
            if ni == 1:
                return "single"
        except (TypeError, ValueError):
            pass
    v = str(pc.get("arrangement") or "single").strip().lower()
    if v in ("quad", "4", "four", "quadruple", "quad-screw", "quad screw"):
        return "quad"
    if v in ("triple", "3", "three", "triple-screw", "triple screw"):
        return "triple"
    if v in ("twin", "2", "two", "twin screw", "twin-screw"):
        return "twin"
    return "single"


def n_propellers(cfg_or_params: Optional[dict]) -> int:
    """The propellers on the ship (1..4), from configuration or run parameters."""
    d = cfg_or_params or {}
    a = d.get("arrangement")
    if isinstance(a, dict) and a.get("n_propellers"):
        return int(a["n_propellers"])
    k = kind(d.get("propeller") or {})
    return {"single": 1, "twin": 2, "triple": 3, "quad": 4}.get(k, 1)


def twin_hands(twin_hand: str = "outward") -> Dict[str, str]:
    """The starboard and port hands of a twin pair."""
    out = str(twin_hand or "outward").lower() != "inward"
    return {"starboard": "right" if out else "left", "port": "left" if out else "right"}


def opposite(hand: str) -> str:
    return "left" if str(hand).lower().startswith("r") else "right"


@dataclass
class Disk:
    """One propeller disk in the CFD frame (metres; +y starboard, z negative below the still water)."""

    name: str
    x: float
    y: float
    z: float
    diameter: float
    hub_diameter: float
    hand: str = "right"
    n_radial: int = 12
    n_circ: int = 72

    @property
    def radius(self) -> float:
        return 0.5 * float(self.diameter)

    def mirrored(self, name: str) -> "Disk":
        return Disk(name, self.x, -self.y, self.z, self.diameter, self.hub_diameter, opposite(self.hand), self.n_radial, self.n_circ)

    def as_dict(self) -> Dict[str, Any]:
        """The keys of ``wake.PropellerDisk`` and the hand."""
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any], hand: Optional[str] = None) -> "Disk":
        D = float(d["diameter"])
        return Disk(str(d.get("name") or "propeller"), float(d["x"]), float(d.get("y") or 0.0), float(d["z"]), D,
                    float(d.get("hub_diameter") or 0.18 * D), str(hand or d.get("hand") or "right"),
                    int(d.get("n_radial", 12)), int(d.get("n_circ", 72)))


@dataclass
class Arrangement:
    kind: str
    disks: List[Disk]
    twin_hand: Optional[str] = None
    rule: str = ""
    placement: str = "auto"
    room: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_propellers(self) -> int:
        return len(self.disks)

    @property
    def first(self) -> Disk:
        return self.disks[0]

    def mirrored_pair(self, tol: float = 1e-9) -> bool:
        """Two disks, mirror images of each other about y = 0 (the same x, z and size, y opposite), opposite hands."""
        if len(self.disks) != 2:
            return False
        a, b = self.disks
        L = max(abs(a.x), abs(a.diameter), 1.0)
        same = all(abs(u - v) <= tol * L for u, v in ((a.x, b.x), (a.z, b.z), (a.diameter, b.diameter), (a.y, -b.y)))
        return same and opposite(a.hand) == b.hand and abs(a.y) > tol * L

    def allows_half(self) -> bool:
        """A half domain is exact only for symmetric even-shaft pairs (twin or quad) with opposite hands across y = 0
        whose starboard disks lie wholly at y > 0.  Never for single or triple screws (centre-shaft swirl)."""
        if len(self.disks) == 2:
            if not self.mirrored_pair():
                return False
            s = max(self.disks, key=lambda d: d.y)
            return s.y - s.radius > 0.0
        if len(self.disks) == 4:
            stbd = sorted([d for d in self.disks if d.y > 0.0], key=lambda d: d.y)
            port = sorted([d for d in self.disks if d.y < 0.0], key=lambda d: -d.y)
            if len(stbd) != 2 or len(port) != 2:
                return False
            return all(
                abs(s.x - p.x) <= 1e-6 and abs(s.z - p.z) <= 1e-6 and abs(s.y + p.y) <= 1e-6
                and opposite(s.hand) == p.hand and (s.y - s.radius > 0.0)
                for s, p in zip(stbd, port)
            )
        return False

    def modelled(self, domain: str) -> List[Disk]:
        """The disks the CFD domain holds.  A half domain holds the disks at y >= 0 (a centre-line disk, cut in half, or
        the starboard disk of a pair); a full domain all of them."""
        if str(domain).lower().startswith("half"):
            return [d for d in self.disks if d.y >= -1e-12]
        return list(self.disks)

    def as_params(self) -> Dict[str, Any]:
        return {"propellers": [d.as_dict() for d in self.disks],
                "arrangement": {"kind": self.kind, "n_propellers": self.n_propellers, "twin_hand": self.twin_hand,
                                "hands": [d.hand for d in self.disks], "placement": self.placement, "rule": self.rule,
                                "allows_half": self.allows_half(), **self.extra}}


def from_params(params: Optional[dict]) -> Optional[Arrangement]:
    """A run folder's arrangement: its ``propellers`` list, else the one ``propeller`` (a folder from before 0.18.0);
    None without a propeller."""
    p = params or {}
    lst = p.get("propellers")
    a = p.get("arrangement") or {}
    if isinstance(lst, list) and lst:
        disks = [Disk.from_dict(d) for d in lst]
    elif isinstance(p.get("propeller"), dict) and p["propeller"].get("diameter"):
        disks = [Disk.from_dict(p["propeller"], hand=(p["propeller"].get("hand") or "right"))]
    else:
        return None
    k = str(a.get("kind") or {1: "single", 2: "twin", 3: "triple", 4: "quad"}.get(len(disks), "twin"))
    return Arrangement(k, disks, a.get("twin_hand"), str(a.get("rule") or ""), str(a.get("placement") or "auto"))


def build(cfg: dict, L: float, T: float, B: Optional[float] = None, feats: Optional[dict] = None, hull=None,
          z_wl: float = 0.0, log=print, hyd: Optional[dict] = None) -> Arrangement:
    """Build 1..4-shaft propulsor arrangement, auto-locking multihull shafts onto demihull centerlines ±y_demi
    (never placing a rotor in empty air at y = 0 between catamaran/SWATH hulls) and handling submerged tail cones."""
    from . import features as feat_mod
    from .wake import PropellerDisk

    pc = dict(cfg.get("propeller") or {})
    k = kind(pc)
    hyd_d = hyd or {}
    n_hulls = int(hyd_d.get("n_hulls") or (2 if (((feats or {}).get("skegs") or {}).get("demihull")) else 1))
    y_demis = [abs(float(v)) for v in (hyd_d.get("y_demi_m") or []) if abs(float(v)) > 1e-6]
    if not y_demis and (((feats or {}).get("skegs") or {}).get("demihull")):
        y_demis = [abs(float(feats["skegs"]["y"]))]

    # Guard against placing a single screw in an empty catamaran/SWATH tunnel at y = 0
    raw_arr = str(pc.get("arrangement") or "").strip().lower()
    if n_hulls == 2 and k in ("single", "triple") and raw_arr in ("", "auto", "single"):
        k = "twin"
        log("[arrangement] 2-hull catamaran/SWATH has dry centerline tunnel at y=0: auto-upgraded arrangement to twin demihull shafts")

    mode = feat_mod.propeller_placement(pc)
    q = dict(pc)
    rule = {"ratios": "ratios of L and T from the configuration", "absolute": "position given in the configuration"}.get(mode, "")
    room = None
    y_over_B = pc.get("y_over_B")
    y_given = pc.get("y") not in (None, "") and abs(float(pc["y"])) > 1e-12
    if k != "single" and B and y_over_B not in (None, "", "auto") and abs(float(y_over_B)) > 0.0 and not y_given:
        q["y"] = abs(float(y_over_B)) * float(B)
    y_fixed = None
    if k != "single" and q.get("y") not in (None, "") and abs(float(q["y"])) > 1e-12:
        y_fixed = abs(float(q["y"]))
    elif k in ("twin", "triple", "quad") and y_demis:
        y_fixed = float(max(y_demis))
    if k != "single" and y_fixed is None:
        q.pop("y", None)

    is_sub = bool(hyd_d.get("submerged") or (feats or {}).get("submerged"))
    if mode == "auto":
        rule = "at the stern end of the waterline (ratios of L and T): the hull's features were not found"
        pc_place = dict(pc)
        if designs_itself(cfg):
            pc_place["diameter"] = float(((cfg.get("propeller_design") or {}).get("max_diameter_over_T")) or 0.75) * float(T)
        if is_sub and hull is not None and k == "single":
            import numpy as np

            hb = np.asarray(hull.bounds, dtype=float)
            h_sub = max(float(hb[1, 2] - hb[0, 2]), 1e-6)
            d_sub = float(pc_place.get("diameter") or (0.58 * h_sub))
            z_ax = 0.5 * float(hb[0, 2] + hb[1, 2])
            x_ax = float(hb[1, 0]) - 0.04 * L
            q.update({"x": x_ax, "y": 0.0, "z": z_ax, "diameter": d_sub, "hub_diameter": float(pc.get("hub_ratio", 0.20) or 0.20) * d_sub})
            rule = f"submerged tail-cone axis placement at x={x_ax:+.3f} m, z={z_ax:+.3f} m, D={d_sub:.3f} m"
        elif feats and hull is not None:
            try:
                n_search = 2 if k in ("twin", "triple", "quad") else 1
                a = feat_mod.default_propeller(hull, feats, pc_place, z_wl, n_propellers=n_search, y_fixed=y_fixed)
                q.update({"x": a["x"], "y": a.get("y", 0.0), "z": a["z"], "diameter": a["diameter"], "hub_diameter": a["hub_diameter"]})
                rule, room = a["rule"], a.get("room")
            except Exception as exc:
                log(f"WARNING: automatic propeller placement failed ({exc}); the ratios of the configuration are used")

    d0 = PropellerDisk.from_cfg(q, L, T)
    hands = twin_hands(str(pc.get("twin_hand") or "outward"))
    if k == "twin":
        y = abs(float(d0.y))
        if y <= 0.0:
            y = float(max(y_demis)) if y_demis else 0.25 * float(B or 4.0 * d0.diameter)
            rule += "; shaft lateral offset from demihull/quarter-beam rule"
        stbd = Disk("propeller", d0.x, y, d0.z, d0.diameter, d0.hub_diameter, hands["starboard"], d0.n_radial, d0.n_circ)
        return Arrangement("twin", [stbd, stbd.mirrored("propeller_port")], str(pc.get("twin_hand") or "outward"), rule, mode, room)
    if k == "triple":
        y_w = abs(float(d0.y)) or (float(max(y_demis)) if y_demis else 0.28 * float(B or 5.0 * d0.diameter))
        ctr = Disk("propeller", d0.x + 0.15 * d0.diameter, 0.0, d0.z, d0.diameter, d0.hub_diameter, str(pc.get("hand") or "right"), d0.n_radial, d0.n_circ)
        stbd = Disk("propeller_stbd", d0.x, y_w, d0.z, d0.diameter, d0.hub_diameter, hands["starboard"], d0.n_radial, d0.n_circ)
        port = stbd.mirrored("propeller_port")
        return Arrangement("triple", [ctr, stbd, port], str(pc.get("twin_hand") or "outward"), rule + "; triple-screw center + wing shafts", mode, room)
    if k == "quad":
        if n_hulls == 2 and y_demis:
            yc = float(max(y_demis))
            sep = max(0.62 * d0.diameter, 0.06 * float(B or 6.0 * d0.diameter))
            y_in, y_out = max(yc - sep, 0.65 * d0.diameter), yc + sep
        else:
            b_eff = float(B or 8.0 * d0.diameter)
            y_in = max(0.16 * b_eff, 0.70 * d0.diameter)
            y_out = max(0.32 * b_eff, y_in + 1.25 * d0.diameter)
        s_in = Disk("propeller", d0.x + 0.20 * d0.diameter, y_in, d0.z, d0.diameter, d0.hub_diameter, hands["starboard"], d0.n_radial, d0.n_circ)
        p_in = s_in.mirrored("propeller_in_port")
        s_out = Disk("propeller_out_stbd", d0.x - 0.15 * d0.diameter, y_out, d0.z + 0.08 * d0.diameter, d0.diameter, d0.hub_diameter, hands["starboard"], d0.n_radial, d0.n_circ)
        p_out = s_out.mirrored("propeller_out_port")
        return Arrangement("quad", [s_in, p_in, s_out, p_out], str(pc.get("twin_hand") or "outward"), rule + "; quad-screw inner/outer wing shafts", mode, room)
    disk = Disk(str(d0.name or "propeller"), d0.x, float(d0.y), d0.z, d0.diameter, d0.hub_diameter, str(pc.get("hand") or "right"),
                d0.n_radial, d0.n_circ)
    return Arrangement("single", [disk], None, rule, mode, room)
