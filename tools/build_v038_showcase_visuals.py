#!/usr/bin/env python3
"""
Wide, light-theme hero renders for the v0.38 client showcase deck.

Renders, from the real demo-run geometry (runs/naval_dtmb5415_demo: CFD hull STL,
designed propeller STL and the CFD free-surface wave plan):
  showcase_cover_hero.png        2400 x 1350  full ship + Kelvin wake, ship on the right
  showcase_towtank_wide.gif      1280 x 720   animated travelling Kelvin wake, whole ship in frame
  showcase_towtank_wide_key.png  1280 x 720   static key frame of the same view

Usage:  python tools/build_v038_showcase_visuals.py [--out DIR] [--only cover|tank]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

pv.OFF_SCREEN = True
REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs" / "naval_dtmb5415_demo"

OCEAN = LinearSegmentedColormap.from_list(
    "showcase_ocean", ["#0A3D62", "#0E64A0", "#1E88C8", "#4FB0E6", "#A7DBF5", "#F4FBFF"])


def _mirror_y(mesh: pv.PolyData) -> pv.PolyData:
    m = mesh.copy(deep=True)
    p = m.points.copy()
    p[:, 1] *= -1.0
    m.points = p
    return m.flip_faces(inplace=False).compute_normals(cell_normals=False, point_normals=True, feature_angle=32.0)


def _superstructure() -> pv.PolyData:
    parts = [
        pv.Box(bounds=(-33.0, 4.0, -6.5, 6.5, 8.5, 14.3)),
        pv.Box(bounds=(-25.5, -5.5, -4.9, 4.9, 14.2, 18.4)),
        pv.Cone(center=(-15.0, 0.0, 23.2), direction=(0, 0, 1), height=10.0, radius=3.5, resolution=4),
        pv.Box(bounds=(6.0, 43.0, -6.1, 6.1, 8.5, 13.7)),
        pv.Box(bounds=(12.0, 24.5, -3.5, 3.5, 13.6, 17.2)),
        pv.Cone(center=(-48.5, 0.0, 10.1), direction=(0, 0, 1), height=3.3, radius=2.8, resolution=6),
        pv.Cylinder(center=(-53.0, 0.0, 10.25), direction=(-1.0, 0.0, 0.14), radius=0.28, height=6.6, resolution=16),
    ]
    m = parts[0].triangulate()
    for p in parts[1:]:
        m = m.merge(p.triangulate())
    return m.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=True)


def _lights(pl: pv.Plotter) -> None:
    pl.remove_all_lights()
    for pos, inten in (((-130, -145, 170), 0.95), ((145, 125, 135), 0.62), ((0, -160, -70), 0.32),
                       ((-90, 140, 65), 0.42)):
        pl.add_light(pv.Light(position=pos, focal_point=(0, 0, 0), color="white", intensity=inten))


class Scene:
    def __init__(self):
        wp = json.loads((RUN / "report" / "data" / "fig_view_wave_plan.json").read_text(encoding="utf-8"))
        t = wp["traces"][0]
        self.interp = RegularGridInterpolator(
            (np.asarray(t["y"], float), np.asarray(t["x"], float)),
            np.nan_to_num(np.asarray(t["z"], float), nan=0.0), bounds_error=False, fill_value=0.0)
        hull = pv.read(str(RUN / "hydro" / "hull_cfd_frame_full.stl")).compute_normals(
            cell_normals=False, point_normals=True, feature_angle=32.0, auto_orient_normals=True)
        self.hull_top = hull.clip(normal=(0, 0, 1), origin=(0, 0, -0.10), invert=False)
        self.hull_sub = hull.clip(normal=(0, 0, -1), origin=(0, 0, -0.10), invert=False)
        self.boot = hull.clip(normal=(0, 0, 1), origin=(0, 0, -0.34), invert=False).clip(
            normal=(0, 0, -1), origin=(0, 0, 0.28), invert=False)
        prop = pv.read(str(RUN / "blade_design" / "propeller_mesh.stl")).compute_normals(
            cell_normals=False, point_normals=True, feature_angle=32.0)
        self.props = [prop, _mirror_y(prop)]
        self.sup = _superstructure()

    def water(self, phase: float, x=(-420.0, 900.0), y=(-520.0, 520.0), nx=520, ny=380) -> pv.StructuredGrid:
        xg = np.linspace(*x, nx)
        yg = np.linspace(*y, ny)
        XX, YY = np.meshgrid(xg, yg)
        Zb = self.interp(np.column_stack([YY.ravel(), XX.ravel()])).reshape(XX.shape)
        dx = np.maximum(XX + 74.5, 0.0)
        half = 0.36 * dx + 7.2
        wedge = np.exp(-0.5 * (np.maximum(np.abs(YY) - half, 0.0) / 9.0) ** 2) * (XX > -78.0)
        decay = np.exp(-dx / 420.0)
        k = 2.0 * math.pi / 67.8
        travel = (0.40 * np.cos(k * dx - phase) + 0.30 * np.cos(1.45 * k * dx - 1.15 * k * np.abs(YY) - phase)
                  ) * wedge * decay
        # gentle ambient swell so the open water is not flat
        swell = 0.07 * np.cos(0.045 * XX + 0.03 * YY + 0.5 * phase) + 0.05 * np.cos(0.07 * YY - 0.02 * XX)
        ZZ = 1.42 * Zb + travel + swell
        g = pv.StructuredGrid(XX, YY, ZZ)
        g["h"] = ZZ.ravel(order="F")
        return g

    def render(self, size, cam_pos, focal, view_angle, phase=1.35) -> Image.Image:
        pl = pv.Plotter(off_screen=True, window_size=size)
        pl.set_background("white")
        _lights(pl)
        pl.add_mesh(self.hull_top, color="#5A6E82", specular=0.38, specular_power=26, smooth_shading=True)
        pl.add_mesh(self.sup, color="#6A7E92", specular=0.30, specular_power=22, smooth_shading=False)
        pl.add_mesh(self.hull_sub, color="#A62B2B", specular=0.46, specular_power=28, smooth_shading=True)
        pl.add_mesh(self.boot, color="#F8FAFC", specular=0.25, smooth_shading=True)
        for p in self.props:
            pl.add_mesh(p, color="#C8963E", specular=0.8, specular_power=40, smooth_shading=True)
        pl.add_mesh(self.water(phase), scalars="h", cmap=OCEAN, clim=[-0.75, 1.0], show_scalar_bar=False,
                    specular=0.55, specular_power=30, smooth_shading=True, opacity=1.0)
        pl.camera.position = cam_pos
        pl.camera.focal_point = focal
        pl.camera.up = (0, 0, 1)
        pl.camera.view_angle = view_angle
        try:
            pl.enable_anti_aliasing("ssaa")
        except Exception:
            pass
        img = Image.fromarray(pl.screenshot(return_img=True)).convert("RGB")
        pl.close()
        return img


def haze(img: Image.Image, top_frac=0.30, strength=1.0, start=0.0) -> Image.Image:
    """Fade the far water into a white horizon so no hard water edge is visible."""
    arr = np.asarray(img, dtype=np.float32)
    h = arr.shape[0]
    ys = np.arange(h, dtype=np.float32) / h
    a = np.clip(1.0 - (ys - start) / top_frac, 0.0, 1.0) ** 1.4 * strength
    a[ys < start] = 1.0
    arr = arr * (1 - a[:, None, None]) + 255.0 * a[:, None, None]
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def build_cover(out: Path, sc: Scene) -> Path:
    img = sc.render((2400, 1350), cam_pos=(-215.0, 175.0, 165.0), focal=(55.0, 25.0, 0.0), view_angle=30.0)
    img = haze(img, top_frac=0.42)
    p = out / "showcase_cover_hero.png"
    img.save(p, optimize=True)
    print(p)
    return p


def build_tank(out: Path, sc: Scene, n=30) -> Path:
    frames = []
    for k in range(n):
        ph = 2 * math.pi * k / n
        fr = sc.render((1280, 720), cam_pos=(-105.0, -215.0, 120.0), focal=(30.0, 0.0, 0.0), view_angle=33.0,
                       phase=ph)
        frames.append(haze(fr, top_frac=0.30, start=0.035))
        print(f"frame {k + 1}/{n}", end="\r")
    frames[min(8, n - 1)].save(out / "showcase_towtank_wide_key.png", optimize=True)
    pal = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT) for f in frames]
    p = out / "showcase_towtank_wide.gif"
    pal[0].save(p, save_all=True, append_images=pal[1:], duration=85, loop=0, optimize=False, disposal=1)
    print("\n", p)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "presentation_assets" / "showcase_v038")
    ap.add_argument("--only", choices=["cover", "tank"], default=None)
    ap.add_argument("--frames", type=int, default=30)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    scene = Scene()
    if a.only in (None, "cover"):
        build_cover(a.out, scene)
    if a.only in (None, "tank"):
        build_tank(a.out, scene, n=a.frames)
