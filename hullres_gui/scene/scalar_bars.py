"""Scalar-bar layout manager and bow flow-direction cue for the 3D viewport."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from .. import theme

V = theme.VIEW


class ScalarBarMixin:
    """Non-overlapping scalar-bar registry and model-frame flow-direction cue."""

    def _ensure_bar_state(self) -> tuple:
        bars = getattr(self, "_scalar_bars", None)
        if bars is None:
            bars = {}
            self._scalar_bars = bars
        order = getattr(self, "_bar_order", None)
        if order is None:
            order = []
            self._bar_order = order
        return bars, order

    def _remove_scalar_bar(self, slot: str) -> None:
        sbars, order = ScalarBarMixin._ensure_bar_state(self)
        title = sbars.pop(slot, None)
        if slot in order:
            order.remove(slot)
        if title:
            try:
                self.plotter.remove_scalar_bar(title, render=False)
            except Exception:
                pass
        ScalarBarMixin._layout_scalar_bars(self)

    def _register_scalar_bar(self, slot: str, title: str) -> dict:
        sbars, order = ScalarBarMixin._ensure_bar_state(self)
        old = sbars.get(slot)
        if old and old != title:
            try:
                self.plotter.remove_scalar_bar(old, render=False)
            except Exception:
                pass
        sbars[slot] = title
        if slot == "free_surface":
            return {
                "title": title,
                "color": V["text"],
                "title_font_size": 13,
                "label_font_size": 11,
                "vertical": False,
                "position_x": 0.26,
                "position_y": 0.03,
                "width": 0.44,
                "height": 0.055,
                "n_labels": 5,
            }
        if slot in order:
            order.remove(slot)
        order.append(slot)
        return {
            "title": title,
            "color": V["text"],
            "title_font_size": 12,
            "label_font_size": 10,
            "vertical": True,
            "position_x": 0.835,
            "position_y": 0.20,
            "width": 0.050,
            "height": 0.50,
            "n_labels": 5,
        }

    def _layout_scalar_bars(self) -> None:
        sbars, order = ScalarBarMixin._ensure_bar_state(self)
        bars = getattr(self.plotter, "scalar_bars", {}) or {}
        # Horizontal free-surface bar at bottom center
        fs_title = sbars.get("free_surface")
        if fs_title and fs_title in bars:
            b = bars[fs_title]
            try:
                b.SetPosition(0.26, 0.03)
                b.SetWidth(0.44)
                b.SetHeight(0.055)
                b.SetVisibility(True)
            except Exception:
                pass
        # Vertical bars on right edge: stack at most two (primary top, secondary bottom) so they NEVER overlap
        active = [s for s in order if s in sbars and sbars[s] in bars]
        shown = active[-2:]
        hidden = active[:-2]
        for s in hidden:
            try:
                bars[sbars[s]].SetVisibility(False)
            except Exception:
                pass
        if len(shown) == 1:
            b = bars[sbars[shown[0]]]
            try:
                b.SetPosition(0.835, 0.20)
                b.SetWidth(0.050)
                b.SetHeight(0.52)
                if hasattr(b, "SetVerticalTitleSeparation"):
                    b.SetVerticalTitleSeparation(10)
                b.SetVisibility(True)
            except Exception:
                pass
        elif len(shown) == 2:
            # newest at top (0.53..0.88), second at bottom (0.10..0.45)
            for s, py in ((shown[1], 0.53), (shown[0], 0.10)):
                b = bars[sbars[s]]
                try:
                    b.SetPosition(0.835, py)
                    b.SetWidth(0.050)
                    b.SetHeight(0.35)
                    if hasattr(b, "SetVerticalTitleSeparation"):
                        b.SetVerticalTitleSeparation(8)
                    b.SetVisibility(True)
                except Exception:
                    pass

    def _clear_flow_cue(self) -> None:
        for a in getattr(self, "_flow_cue_actors", []) or []:
            try:
                self.plotter.remove_actor(a, render=False)
            except Exception:
                pass
        self._flow_cue_actors = []

    def _update_flow_cue(self) -> None:
        self._clear_flow_cue()
        if self._hull_whole is None:
            return
        b = self._hull_whole.bounds
        L = max(float(b[1] - b[0]), 1e-3)
        B = max(float(b[3] - b[2]), 0.08 * L)
        z_ref = float(self._plane_widget.GetOrigin()[2]) if self._plane_widget is not None else 0.5 * float(b[4] + b[5])
        start = np.array([float(b[0]) - 0.22 * L, -0.55 * B, z_ref], dtype=float)
        arrow_len = 0.14 * L
        try:
            arr = pv.Arrow(start=start, direction=(1.0, 0.0, 0.0), scale=arrow_len, tip_length=0.28, tip_radius=0.07, shaft_radius=0.022)
            a_mesh = self.plotter.add_mesh(arr, color=theme.C["navy_500"], opacity=0.75, name="flow_cue_arrow", render=False, pickable=False)
            self._flow_cue_actors.append(a_mesh)
            lbl = self.plotter.add_point_labels(
                np.array([start + np.array([0.5 * arrow_len, 0.0, 0.03 * L])]),
                ["BOW  ·  FLOW (+X) →"],
                font_size=10,
                text_color=theme.C["navy_600"],
                shape=None,
                show_points=False,
                name="flow_cue_label",
                render=False,
                pickable=False,
            )
            if lbl is not None:
                self._flow_cue_actors.append(lbl)
        except Exception:
            pass
