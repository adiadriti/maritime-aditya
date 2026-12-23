"""
bois.py — bodies of influence (BOI) shared by every stage and by the GUI.

A BOI is a closed solid that only carries a *mesh size*; Fluent Meshing refines
the volume mesh inside it ("Body Of Influence" local sizing).  The workshop used
a single box around hull + near wake; WDB engineers typically want several:
a tight box around the hull, a Kelvin-wedge prism behind the stern, a cylinder
at the bow or the propeller plane, ...

All coordinates are in the CFD frame (metres, free surface z = 0, midship
x = 0, bow towards -x, starboard +y).  The GUI edits these objects live; the
hydrostatics stage writes them into ``hull_params.json``; the geometry stage
turns them into solids (own component, no shared topology); the meshing stage
adds one local sizing per BOI.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

SHAPES = ("box", "cylinder", "wedge")
KELVIN_HALF_ANGLE_DEG = 19.47


@dataclass
class BOI:
    name: str = "boi_wake"
    shape: str = "box"
    enabled: bool = True
    # box (centre/size/yaw) ------------------------------------------------------------
    center: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    size: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    yaw_deg: float = 0.0            # rotation about +z through the centre (box) / apex (wedge)
    # cylinder (centre + radius + height along axis) -------------------------------------
    radius: float = 0.5
    height: float = 1.0
    axis: str = "z"
    # Kelvin wedge prism (apex at the stern, opening downstream = +x) --------------------
    apex: List[float] = field(default_factory=lambda: [0.0, 0.0])
    half_angle_deg: float = KELVIN_HALF_ANGLE_DEG
    length: float = 1.0
    z_range: List[float] = field(default_factory=lambda: [-0.3, 0.2])
    # meshing ---------------------------------------------------------------------------
    size_mesh: float = 0.04         # target cell size inside the BOI [m]
    growth_rate: float = 1.2
    # a box the program derives from the hull (the wave zone, a transom wake, a propeller disk) is rebuilt for
    # every hull, waterline and speed; a box the user made or edited is kept as it is
    auto: bool = False
    rule: str = ""

    # ---------------------------------------------------------------------------------
    @staticmethod
    def from_dict(d: dict) -> "BOI":
        b = BOI()
        for k, v in d.items():
            if hasattr(b, k):
                setattr(b, k, list(v) if isinstance(v, (tuple, list, np.ndarray)) else v)
        if b.shape not in SHAPES:
            raise ValueError(f"BOI '{b.name}': unknown shape {b.shape!r} (use {SHAPES})")
        if not b.name.startswith("boi"):
            b.name = "boi_" + b.name
        return b

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("center", "size", "apex", "z_range"):
            d[k] = [float(x) for x in d[k]]
        return d

    # ---------------------------------------------------------------------------------
    def wedge_corners_2d(self) -> np.ndarray:
        """Apex and the two base points of the wedge in the xy plane (yaw applied)."""
        xa, ya = self.apex
        half = self.length * math.tan(math.radians(self.half_angle_deg))
        pts = np.array([[0.0, 0.0], [self.length, half], [self.length, -half]])
        if abs(self.yaw_deg) > 0:
            c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
            pts = pts @ np.array([[c, s], [-s, c]])
        return pts + np.array([xa, ya])

    def box_corners(self) -> np.ndarray:
        """The 8 corners of a (yawed) box, order compatible with vtkBoxWidget."""
        cx, cy, cz = self.center
        lx, ly, lz = self.size
        local = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                          [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float) * 0.5 * np.array([lx, ly, lz])
        if abs(self.yaw_deg) > 0:
            c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            local = local @ R.T
        return local + np.array([cx, cy, cz])

    def bounds(self) -> Tuple[float, float, float, float, float, float]:
        if self.shape == "box":
            p = self.box_corners()
        elif self.shape == "wedge":
            p2 = self.wedge_corners_2d()
            p = np.array([[x, y, z] for z in self.z_range for x, y in p2])
        else:  # cylinder
            cx, cy, cz = self.center
            r, h = self.radius, self.height
            ext = {"x": [h / 2, r, r], "y": [r, h / 2, r], "z": [r, r, h / 2]}[self.axis]
            p = np.array([[cx - ext[0], cy - ext[1], cz - ext[2]], [cx + ext[0], cy + ext[1], cz + ext[2]]])
        lo, hi = p.min(axis=0), p.max(axis=0)
        return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))

    def volume(self) -> float:
        if self.shape == "box":
            return float(np.prod(self.size))
        if self.shape == "cylinder":
            return math.pi * self.radius**2 * self.height
        half = self.length * math.tan(math.radians(self.half_angle_deg))
        return self.length * half * (self.z_range[1] - self.z_range[0])

    def describe(self) -> str:
        if self.shape == "box":
            return (f"box {self.size[0]:.3g} x {self.size[1]:.3g} x {self.size[2]:.3g} m at "
                    f"({self.center[0]:.3g}, {self.center[1]:.3g}, {self.center[2]:.3g}), yaw {self.yaw_deg:.1f} deg")
        if self.shape == "cylinder":
            return f"cylinder r {self.radius:.3g} m, h {self.height:.3g} m along {self.axis} at ({self.center[0]:.3g}, {self.center[1]:.3g}, {self.center[2]:.3g})"
        return (f"Kelvin wedge apex ({self.apex[0]:.3g}, {self.apex[1]:.3g}), half-angle {self.half_angle_deg:.2f} deg, "
                f"length {self.length:.3g} m, z {self.z_range[0]:.3g}..{self.z_range[1]:.3g}")

    # ---------------------------------------------------------------------------------
    def preview_polydata(self):
        """PyVista surface for the viewport (lazy import so the solver stages stay Qt-free)."""
        import pyvista as pv

        if self.shape == "box":
            pts = self.box_corners()
            faces = np.array([[4, 0, 1, 2, 3], [4, 4, 5, 6, 7], [4, 0, 1, 5, 4], [4, 1, 2, 6, 5], [4, 2, 3, 7, 6], [4, 3, 0, 4, 7]]).ravel()
            return pv.PolyData(pts, faces, deep=True)
        if self.shape == "cylinder":
            d = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[self.axis]
            return pv.Cylinder(center=self.center, direction=d, radius=self.radius, height=self.height, resolution=48, capping=True)
        p2 = self.wedge_corners_2d()
        z0, z1 = self.z_range
        pts = np.array([[x, y, z0] for x, y in p2] + [[x, y, z1] for x, y in p2])
        faces = np.array([[3, 0, 1, 2], [3, 3, 4, 5], [4, 0, 1, 4, 3], [4, 1, 2, 5, 4], [4, 2, 0, 3, 5]], dtype=object)
        flat = [int(v) for f in faces for v in f]
        return pv.PolyData(pts, np.array(flat), deep=True)


# ------------------------------------------------------------------------------------------
# Defaults and resolution from the config
# ------------------------------------------------------------------------------------------
def default_box(dom_cfg: dict, L: float, T: float, x_in: float, x_out: float, boi_size: float, full: Optional[bool] = None) -> BOI:
    """The workshop BOI: a box from upstream of the inflow to downstream of the outflow,
    0.4 L wide, 1.3 T deep, 1 T high — expressed as the parametric ratios in config.
    In a full domain (``full`` or ``domain.symmetry: full``) the box spans both sides."""
    b = dom_cfg["boi"]
    if full is None:
        full = str(dom_cfg.get("symmetry", "half")).lower() == "full"
    x0, x1 = x_in - b["x_margin_L"] * L, x_out + b["x_margin_L"] * L
    y1 = b["half_width_L"] * L
    y0 = -y1 if full else -b["y_margin_L"] * L
    z0, z1 = -b["below_T"] * T, b["above_T"] * T
    return BOI(name="boi_wake", shape="box", center=[0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)],
               size=[x1 - x0, y1 - y0, z1 - z0], size_mesh=boi_size, growth_rate=float(b.get("growth_rate", 1.2)),
               auto=True, rule="the wave zone around the hull and its near wake")


def suggested_extra_bois(L: float, T: float, x_stern: float, boi_size: float) -> List[BOI]:
    """Optional presets the GUI offers with one click (not used unless added)."""
    return [
        BOI(name="boi_kelvin", shape="wedge", apex=[x_stern, 0.0], half_angle_deg=KELVIN_HALF_ANGLE_DEG, length=1.0 * L,
            z_range=[-0.6 * T, 0.6 * T], size_mesh=1.5 * boi_size),
        BOI(name="boi_hull_near", shape="box", center=[0.0, 0.0, 0.0], size=[1.15 * L, 0.5 * L, 2.2 * T], size_mesh=0.5 * boi_size),
        BOI(name="boi_bow", shape="cylinder", center=[-0.5 * L, 0.0, 0.0], radius=0.08 * L, height=2.0 * T, axis="z", size_mesh=0.4 * boi_size),
    ]


def is_disk_box(name: str) -> bool:
    """A working propeller disk's refinement box (one per disk the domain holds)."""
    return str(name).startswith(("boi_propdisk", "boi_propeller_disk"))       # the second: run folders of 0.17.0


def disk_box_name(i: int, y: float, twin: bool) -> str:
    """The name of a working disk's box, no name a prefix of another box's (Fluent Meshing falls back to matching its labels
    by prefix): boi_propdisk for a single screw (0.17.0's boi_propeller_disk began with the transom's boi_propeller); for
    twin screws by side."""
    if not twin:
        return "boi_propdisk" if i == 0 else f"boi_propdisk_{i + 1}"
    return "boi_propdisk_stbd" if y >= 0 else "boi_propdisk_port"


def resolve_bois(cfg: dict, L: float, T: float, x_in: float, x_out: float, boi_size: float) -> List[BOI]:
    """BOIs from ``domain.bois`` (absolute, CFD frame) or the parametric default."""
    dom = cfg["domain"]
    raw = [d for d in (dom.get("bois") or []) if not d.get("auto")]      # derived boxes are rebuilt, not read back
    had_default = any(d.get("auto") and d.get("name") == "boi_wake" for d in (dom.get("bois") or []))
    if raw:
        bois = [BOI.from_dict(d) for d in raw]
        if had_default and not any(b.name == "boi_wake" for b in bois):
            bois.insert(0, default_box(dom, L, T, x_in, x_out, boi_size))
    else:
        bois = [default_box(dom, L, T, x_in, x_out, boi_size)]
    names = [b.name for b in bois]
    if len(set(names)) != len(names):
        raise ValueError(f"BOI names must be unique: {names}")
    return bois


def legacy_box_dict(bois: List[BOI], fallback: Optional[BOI] = None) -> Dict[str, float]:
    """Axis-aligned bounds of the first enabled box BOI (the 'boi' key older code reads)."""
    for b in bois:
        if b.enabled and b.shape == "box":
            x0, x1, y0, y1, z0, z1 = b.bounds()
            return {"x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1, "z_min": z0, "z_max": z1}
    src = fallback or bois[0]
    x0, x1, y0, y1, z0, z1 = src.bounds()
    return {"x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1, "z_min": z0, "z_max": z1}
