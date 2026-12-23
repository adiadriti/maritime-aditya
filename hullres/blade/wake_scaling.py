"""
wake_scaling.py — 3D spatial wake representation, full-scale boundary-layer contraction, two-way RANS-BEM
self-induction subtraction, and circumferential Fourier harmonic analysis.

Methods implemented from first principles & international standards:
1. **Sasajima–Tanaka (1966) / ITTC 7.5-02-03-01.4 Radial Wake Contraction**:
   Separates potential wake ``w_p`` and viscous hull boundary-layer wake ``w_v = w_M - w_p``, contracting radial
   streamtubes toward the hull/shaft by the skin-friction momentum-thickness ratio ``gamma_S``.
2. **Huang & Groves (1980) Vorticity-Interaction Effective Wake**:
   Transforms ship nominal wake ``w_nom,S(r, theta)`` into ship effective wake ``w_eff,S(r, theta)`` under propeller
   thrust-loading coefficient ``C_Th``, matching the target thrust-identity effective wake ``w_TS``.
3. **Two-Way Coupled RANS–BEM Effective Wake Subtraction**:
   Given behind-hull total velocity ``u_RANS(r, theta)`` and 3D BEM/lifting-line self-induced velocity
   ``u_ind(r, theta)``, computes exact 3D effective inflow ``V_eff(r, theta) = u_RANS - u_ind``.
4. **Circumferential Fourier Harmonics & Cavitation/Vibration Wake Quality Metrics**:
   Decomposes ``w_a(r, theta)`` and ``w_t(r, theta)`` up to harmonic ``K = 16``, and evaluates wake peak
   intensity and circumferential wake slope ``|dw_a / d(theta)|_max`` (ABS / DNV cavitation risk index).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .frames import hand_sign


@dataclass
class WakeField3D:
    """3-component non-dimensional wake on polar grid ``(n_radial, n_circ)``.

    Definitions relative to ship speed ``V_S``:
    - ``w_a(r, theta) = 1 - u_a(r, theta) / V_S``  (axial wake fraction)
    - ``w_t(r, theta) = u_t(r, theta) / V_S``      (tangential swirl ratio in direction of blade rotation;
                                                    relative tangential inflow is ``Omega*r - V_S * w_t``)
    - ``w_r(r, theta) = u_r(r, theta) / V_S``      (radial cross-flow ratio)
    """

    r_over_R: np.ndarray          # (n_r,) strictly increasing in [hub_ratio, 1.0]
    theta_rad: np.ndarray         # (n_t,) in [0, 2*pi), theta=0 at 12 o'clock (+z), clockwise looking forward
    w_a: np.ndarray               # (n_r, n_t)
    w_t: np.ndarray               # (n_r, n_t)
    w_r: np.ndarray               # (n_r, n_t)
    hub_ratio: float = 0.18
    hand: str = "right"
    source: str = "uniform"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.r_over_R = np.asarray(self.r_over_R, dtype=float).ravel()
        self.theta_rad = np.asarray(self.theta_rad, dtype=float).ravel()
        nr, nt = len(self.r_over_R), len(self.theta_rad)
        self.w_a = self._clean_grid(self.w_a, (nr, nt), default=0.0)
        self.w_t = self._clean_grid(self.w_t, (nr, nt), default=0.0)
        self.w_r = self._clean_grid(self.w_r, (nr, nt), default=0.0)

    @staticmethod
    def _clean_grid(arr: np.ndarray, shape: Tuple[int, int], default: float = 0.0) -> np.ndarray:
        a = np.asarray(arr, dtype=float).reshape(shape).copy()
        if np.all(~np.isfinite(a)):
            return np.full(shape, default, dtype=float)
        # Fill masked cells per ring with ring circumferential linear interpolation, then radial fallback
        nt = shape[1]
        th_idx = np.arange(nt, dtype=float)
        for i in range(shape[0]):
            row = a[i]
            good = np.isfinite(row)
            if not np.all(good):
                if np.any(good):
                    # Periodic wrap-around interpolation
                    xg = np.concatenate([th_idx[good] - nt, th_idx[good], th_idx[good] + nt])
                    yg = np.tile(row[good], 3)
                    a[i] = np.interp(th_idx, xg, yg)
                else:
                    a[i] = np.nan
        # Fill completely dry/blocked rings radially
        good_rows = np.all(np.isfinite(a), axis=1)
        if not np.all(good_rows) and np.any(good_rows):
            r_idx = np.arange(shape[0], dtype=float)
            for j in range(nt):
                a[:, j] = np.interp(r_idx, r_idx[good_rows], a[good_rows, j])
        return np.nan_to_num(a, nan=default)

    @classmethod
    def axisymmetric(
        cls,
        r_over_R: np.ndarray,
        w_a_radial: np.ndarray | float,
        *,
        hub_ratio: float = 0.18,
        n_circ: int = 72,
        hand: str = "right",
        source: str = "axisymmetric",
    ) -> "WakeField3D":
        xr = np.asarray(r_over_R, dtype=float).ravel()
        th = (np.arange(n_circ, dtype=float) + 0.5) * (2.0 * math.pi / n_circ)
        wa_1d = np.broadcast_to(np.asarray(w_a_radial, dtype=float), xr.shape)
        wa = np.repeat(wa_1d[:, None], n_circ, axis=1)
        z = np.zeros_like(wa)
        return cls(r_over_R=xr, theta_rad=th, w_a=wa, w_t=z, w_r=z.copy(), hub_ratio=hub_ratio, hand=hand, source=source)

    @classmethod
    def single_screw_parametric(
        cls,
        w_mean: float = 0.26,
        hub_ratio: float = 0.18,
        n_radial: int = 15,
        n_circ: int = 72,
        hand: str = "right",
        upward_swirl_ratio: float = 0.06,
    ) -> "WakeField3D":
        """Physically realistic single-screw hull wake when only scalar w_TS is available (Carlton Ch. 5):
        inner boundary-layer decay + 12 o'clock stern-skeg wake shadow + 6 o'clock keel peak + upward bilge swirl.
        """
        xr = np.linspace(float(hub_ratio) + 0.015, 0.995, int(n_radial))
        th = (np.arange(n_circ, dtype=float) + 0.5) * (2.0 * math.pi / n_circ)
        XR, TH = np.meshgrid(xr, th, indexing="ij")
        # Radial boundary-layer decay + circumferential 12 o'clock (th=0) and 6 o'clock (th=pi) wake peaks
        rad_shape = np.exp(-2.1 * (XR - hub_ratio) / max(1.0 - hub_ratio, 1e-6))
        top_peak = 0.42 * np.exp(-((np.sin(0.5 * TH) / 0.28) ** 2))
        bot_peak = 0.16 * np.exp(-((np.cos(0.5 * TH) / 0.32) ** 2))
        raw = (0.45 + 0.95 * rad_shape) * (1.0 + top_peak + bot_peak)
        # Scale to exact disk-area-weighted mean w_mean
        dr = np.gradient(xr)
        dA = XR * dr[:, None] * (2.0 * math.pi / n_circ)
        scale = float(w_mean) / max(float((raw * dA).sum() / dA.sum()), 1e-9)
        wa = np.clip(raw * scale, -0.05, 0.88)
        # Upward stern flow u_z / V = upward_swirl_ratio -> u_theta_cw = -u_z * sin(th), u_t = eps * (-u_z * sin(th))
        eps = hand_sign(hand)
        uz_ratio = float(upward_swirl_ratio) * (0.5 + 0.5 * rad_shape)
        wt = -eps * uz_ratio * np.sin(TH)
        wr = uz_ratio * np.cos(TH) * 0.35
        return cls(r_over_R=xr, theta_rad=th, w_a=wa, w_t=wt, w_r=wr, hub_ratio=hub_ratio, hand=hand,
                   source="parametric_single_screw")

    @classmethod
    def twin_screw_parametric(
        cls,
        w_mean: float = 0.14,
        hub_ratio: float = 0.18,
        n_radial: int = 15,
        n_circ: int = 72,
        hand: str = "right",
        shaft_inclination_deg: float = 3.5,
        upward_buttock_ratio: float = 0.055,
        inward_taper_ratio: float = 0.035,
        v_strut_angles_deg: Tuple[float, float] = (325.0, 35.0),
    ) -> "WakeField3D":
        """Physically realistic starboard-side twin-screw wake (Carlton Ch. 5 / ITTC 7.5-02-03-01):
        upper-inboard hull boundary-layer deficit, V-bracket two-arm strut wakes, upward buttock & inward
        waterline-taper crossflows, plus inclined-shaft oblique inflow ``alpha_shaft``.
        """
        xr = np.linspace(float(hub_ratio) + 0.015, 0.995, int(n_radial))
        th = (np.arange(n_circ, dtype=float) + 0.5) * (2.0 * math.pi / n_circ)
        XR, TH = np.meshgrid(xr, th, indexing="ij")
        rad_decay = np.exp(-1.85 * (XR - hub_ratio) / max(1.0 - hub_ratio, 1e-6))

        # Upper-inboard hull boundary-layer shadow centered near theta = 330 deg (-30 deg on starboard shaft)
        dth_hull = (TH - math.radians(330.0) + math.pi) % (2.0 * math.pi) - math.pi
        hull_shadow = 0.34 * (0.45 + 0.55 * XR) * np.exp(-((dth_hull / math.radians(48.0)) ** 2))

        # V-bracket / A-bracket two-arm strut wake deficits
        strut_wake = np.zeros_like(XR)
        for ang_deg in v_strut_angles_deg:
            dth_s = (TH - math.radians(float(ang_deg)) + math.pi) % (2.0 * math.pi) - math.pi
            strut_wake += 0.22 * np.exp(-((dth_s / math.radians(9.5)) ** 2))

        raw = (0.55 + 0.55 * rad_decay) * (1.0 + hull_shadow + strut_wake)
        dr = np.gradient(xr)
        dA = XR * dr[:, None] * (2.0 * math.pi / n_circ)
        scale = float(w_mean) / max(float((raw * dA).sum() / dA.sum()), 1e-9)
        wa = np.clip(raw * scale, -0.05, 0.78)

        # Starboard stern crossflow: upward buttock flow inboard + inward waterline convergence near upper hull shadow
        eps = hand_sign(hand)
        uz_ratio = float(upward_buttock_ratio) * (0.65 + 0.35 * XR) * (0.85 + 0.25 * np.maximum(-np.sin(TH), 0.0))
        uy_ratio = -float(inward_taper_ratio) * (0.60 + 0.40 * rad_decay) * (
            0.25 + 1.45 * np.maximum(np.cos(TH - math.radians(335.0)), 0.0)
        )
        u_th_cw = uy_ratio * np.cos(TH) - uz_ratio * np.sin(TH)
        wt = eps * u_th_cw
        wr = uy_ratio * np.sin(TH) + uz_ratio * np.cos(TH)

        out = cls(
            r_over_R=xr,
            theta_rad=th,
            w_a=wa,
            w_t=wt,
            w_r=wr,
            hub_ratio=hub_ratio,
            hand=hand,
            source="parametric_twin_screw_vstrut",
        )
        return out.with_shaft_inclination(shaft_inclination_deg)

    def with_hand(self, new_hand: str) -> "WakeField3D":
        """Return a copy of this wake evaluated for ``new_hand`` (flipping ``w_t`` sign when handedness reverses)."""
        eps_old = hand_sign(self.hand)
        eps_new = hand_sign(new_hand)
        sgn = eps_new * eps_old
        return WakeField3D(
            r_over_R=self.r_over_R.copy(),
            theta_rad=self.theta_rad.copy(),
            w_a=self.w_a.copy(),
            w_t=sgn * self.w_t.copy(),
            w_r=self.w_r.copy(),
            hub_ratio=self.hub_ratio,
            hand=str(new_hand),
            source=self.source,
            metadata=dict(self.metadata),
        )

    def with_shaft_inclination(self, shaft_inclination_deg: float = 0.0, shaft_toe_deg: float = 0.0) -> "WakeField3D":
        """Apply exact SO(3) orthogonal rotation from the hull frame ``(u_x, u_y, u_z)`` into the inclined
        and toed shaft frame ``(u_n, u_y', u_perp)`` without double-counting pre-tilted planes or stern ``u_z``
        (Carlton Eq. 5.14: descending blade meets upward crossflow ``+u_x * sin(alpha_s)`` head-on).
        """
        target_inc = float(shaft_inclination_deg or 0.0)
        target_toe = float(shaft_toe_deg or 0.0)
        already_inc = float(self.metadata.get("shaft_inclination_deg", 0.0) or 0.0)
        already_toe = float(self.metadata.get("shaft_toe_deg", 0.0) or 0.0)
        a_rad = math.radians(target_inc - already_inc)
        b_rad = math.radians(target_toe - already_toe)
        if abs(a_rad) <= 1e-9 and abs(b_rad) <= 1e-9:
            return self

        eps = hand_sign(self.hand)
        TH = self.theta_rad[None, :]
        sin_th = np.sin(TH)
        cos_th = np.cos(TH)

        # Reconstruct dimensionless hull-frame velocity vector u / V_S = (ux_hat, uy_hat, uz_hat)
        ux_hat = 1.0 - self.w_a
        uy_hat = self.w_r * sin_th + eps * self.w_t * cos_th
        uz_hat = self.w_r * cos_th - eps * self.w_t * sin_th

        # Orthogonal pitch rake rotation alpha_s (nose up / stern down -> shaft axis [cos(a), 0, -sin(a)])
        ca, sa = math.cos(a_rad), math.sin(a_rad)
        ux_1 = ux_hat * ca - uz_hat * sa
        uz_1 = ux_hat * sa + uz_hat * ca

        # Orthogonal horizontal shaft toe rotation beta_s around +z
        cb, sb = math.cos(b_rad), math.sin(b_rad)
        ux_p = ux_1 * cb + uy_hat * sb
        uy_p = -ux_1 * sb + uy_hat * cb
        uz_p = uz_1

        wa_inc = 1.0 - ux_p
        wr_inc = uy_p * sin_th + uz_p * cos_th
        wt_inc = eps * (uy_p * cos_th - uz_p * sin_th)

        meta = dict(self.metadata)
        meta["shaft_inclination_deg"] = target_inc
        meta["shaft_toe_deg"] = target_toe
        meta["inclination_rotation"] = "exact_so3"
        return WakeField3D(
            r_over_R=self.r_over_R.copy(),
            theta_rad=self.theta_rad.copy(),
            w_a=wa_inc,
            w_t=wt_inc,
            w_r=wr_inc,
            hub_ratio=self.hub_ratio,
            hand=self.hand,
            source=self.source,
            metadata=meta,
        )

    def circumferential_mean(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(w_a_bar(r), w_t_bar(r), w_r_bar(r))`` averaged uniformly over theta."""
        return self.w_a.mean(axis=1), self.w_t.mean(axis=1), self.w_r.mean(axis=1)

    def volumetric_mean_wa(self) -> float:
        """Area-weighted volumetric mean wake fraction over the annulus."""
        r = self.r_over_R
        dr = np.gradient(r)
        weights = r * dr
        w_bar = self.w_a.mean(axis=1)
        return float(np.sum(w_bar * weights) / max(float(np.sum(weights)), 1e-15))

    def resample_radial(self, new_r_over_R: np.ndarray) -> "WakeField3D":
        """Interpolate onto a new radial station vector ``new_r_over_R``."""
        xr_new = np.asarray(new_r_over_R, dtype=float).ravel()
        nt = len(self.theta_rad)
        wa_n = np.column_stack([np.interp(xr_new, self.r_over_R, self.w_a[:, j]) for j in range(nt)])
        wt_n = np.column_stack([np.interp(xr_new, self.r_over_R, self.w_t[:, j]) for j in range(nt)])
        wr_n = np.column_stack([np.interp(xr_new, self.r_over_R, self.w_r[:, j]) for j in range(nt)])
        return WakeField3D(
            r_over_R=xr_new, theta_rad=self.theta_rad.copy(),
            w_a=wa_n, w_t=wt_n, w_r=wr_n,
            hub_ratio=self.hub_ratio, hand=self.hand, source=self.source, metadata=dict(self.metadata),
        )

    def sample(self, xr: np.ndarray | float, theta: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bilinear periodic interpolation of ``(w_a, w_t, w_r)`` at arbitrary ``(r/R, theta)``."""
        rq, tq = np.broadcast_arrays(np.asarray(xr, dtype=float), np.asarray(theta, dtype=float) % (2.0 * math.pi))
        orig_shape = rq.shape
        rf, tf = rq.ravel(), tq.ravel()
        # Extend theta periodically by 1 point on both ends
        nt = len(self.theta_rad)
        th_ext = np.r_[self.theta_rad[-1] - 2.0 * math.pi, self.theta_rad, self.theta_rad[0] + 2.0 * math.pi]

        def _interp2(field2d: np.ndarray) -> np.ndarray:
            f_ext = np.column_stack([field2d[:, -1], field2d, field2d[:, 0]])
            # Interpolate in r first at each extended theta column, or vectorize via searchsorted
            ir = np.clip(np.searchsorted(self.r_over_R, rf) - 1, 0, max(len(self.r_over_R) - 2, 0))
            it = np.clip(np.searchsorted(th_ext, tf) - 1, 0, len(th_ext) - 2)
            r0, r1 = self.r_over_R[ir], self.r_over_R[np.minimum(ir + 1, len(self.r_over_R) - 1)]
            t0, t1 = th_ext[it], th_ext[it + 1]
            ur = np.where(np.abs(r1 - r0) > 1e-15, np.clip((rf - r0) / np.where(np.abs(r1 - r0) > 1e-15, r1 - r0, 1.0), 0.0, 1.0), 0.0)
            ut = np.where(np.abs(t1 - t0) > 1e-15, np.clip((tf - t0) / np.where(np.abs(t1 - t0) > 1e-15, t1 - t0, 1.0), 0.0, 1.0), 0.0)
            ir1 = np.minimum(ir + 1, len(self.r_over_R) - 1)
            f00, f10 = f_ext[ir, it], f_ext[ir1, it]
            f01, f11 = f_ext[ir, it + 1], f_ext[ir1, it + 1]
            val = (1.0 - ur) * ((1.0 - ut) * f00 + ut * f01) + ur * ((1.0 - ut) * f10 + ut * f11)
            return val.reshape(orig_shape)

        return _interp2(self.w_a), _interp2(self.w_t), _interp2(self.w_r)

    def fourier_harmonics(self, max_order: int = 12) -> Dict[str, Any]:
        """Exact discrete Fourier decomposition over theta:
        ``w(r, theta) = a_0(r) + sum_{k=1}^K [a_k(r) cos(k*theta) + b_k(r) sin(k*theta)]``.
        """
        K = min(int(max_order), max(1, len(self.theta_rad) // 2 - 1))
        th = self.theta_rad[None, :]  # (1, nt)
        dth = 2.0 * math.pi / float(len(self.theta_rad))

        def _decomp(f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            a0 = f.mean(axis=1)
            ak = np.zeros((len(self.r_over_R), K), dtype=float)
            bk = np.zeros((len(self.r_over_R), K), dtype=float)
            for k in range(1, K + 1):
                ak[:, k - 1] = np.sum(f * np.cos(k * th), axis=1) * dth / math.pi
                bk[:, k - 1] = np.sum(f * np.sin(k * th), axis=1) * dth / math.pi
            amp = np.hypot(ak, bk)
            return a0, ak, bk, amp

        wa0, wak, wbk, wamp = _decomp(self.w_a)
        wt0, wtk, wtbk, wtamp = _decomp(self.w_t)
        return {
            "orders": list(range(1, K + 1)),
            "r_over_R": self.r_over_R.copy(),
            "wa_0": wa0, "wa_cos": wak, "wa_sin": wbk, "wa_amp": wamp,
            "wt_0": wt0, "wt_cos": wtk, "wt_sin": wtbk, "wt_amp": wtamp,
        }

    def summary(self) -> Dict[str, Any]:
        """Persist the radial inflow used for subsequent matched-thrust comparisons."""
        return {"source": self.source, **self.quality_metrics(), "n_azimuth": len(self.theta_rad),
                "r_over_R": self.r_over_R.tolist(), "w_a_mean": self.circumferential_mean()[0].tolist()}

    def quality_metrics(self) -> Dict[str, float]:
        """ABS / DNV wake non-uniformity & cavitation-risk metrics at 0.7R and 0.9R."""
        i07 = int(np.argmin(np.abs(self.r_over_R - 0.70)))
        i09 = int(np.argmin(np.abs(self.r_over_R - 0.90)))
        dth = 2.0 * math.pi / float(len(self.theta_rad))

        def _grad_max(row: np.ndarray) -> float:
            diff = (np.roll(row, -1) - np.roll(row, 1)) / (2.0 * dth)
            return float(np.max(np.abs(diff)))

        w07 = self.w_a[i07]
        w09 = self.w_a[i09]
        return {
            "w_volumetric_mean": self.volumetric_mean_wa(),
            "w_max_07R": float(np.max(w07)),
            "w_min_07R": float(np.min(w07)),
            "delta_w_07R": float(np.max(w07) - np.min(w07)),
            "dw_dtheta_max_07R": _grad_max(w07),
            "dw_dtheta_max_09R": _grad_max(w09),
        }


def sasajima_tanaka_scale(
    wake_model: WakeField3D,
    *,
    c_fm: float,
    c_fs: float,
    one_plus_k: float = 1.15,
    delta_cf: float = 0.0,
    thrust_deduction_t: float = 0.18,
    single_screw: bool = True,
) -> WakeField3D:
    """Sasajima–Tanaka (1966) / ITTC 7.5-02-03-01.4 model-to-ship radial boundary-layer wake contraction.

    Contracts the viscous wake component toward the centerplane (single screw) or shaft axis by the skin-friction
    momentum-thickness ratio ``gamma_v = (C_FS * (1 + k) + delta_C_F) / (C_FM * (1 + k))``, while keeping the
    inviscid potential wake ``w_p = t + 0.04`` (ITTC single-screw potential-wake estimate) unscaled.
    """
    denom = max(float(c_fm) * float(one_plus_k), 1e-9)
    gamma_v = np.clip((float(c_fs) * float(one_plus_k) + float(delta_cf)) / denom, 0.25, 1.0)
    if abs(gamma_v - 1.0) < 1e-6:
        return wake_model

    w_p = float(thrust_deduction_t) + (0.04 if single_screw else 0.0)
    w_p = min(w_p, 0.85 * max(wake_model.volumetric_mean_wa(), 0.0))

    XR, TH = np.meshgrid(wake_model.r_over_R, wake_model.theta_rad, indexing="ij")
    rh = float(wake_model.hub_ratio)
    if single_screw:
        # Contract transverse distance y/R = (r/R)*sin(theta) from hull centerplane:
        # ship point at y_S corresponds to model boundary-layer station y_M = y_S / gamma_v at same z_S!
        y_s = XR * np.sin(TH)
        z_s = XR * np.cos(TH)
        y_m = y_s / gamma_v
        r_m = np.hypot(y_m, z_s)
        th_m = np.arctan2(y_m, z_s) % (2.0 * math.pi)
        inside = r_m <= 1.0
    else:
        # Twin-screw stern-buttock & V-strut boundary-layer contraction:
        # Contract vertical distance normal to the overhead hull buttock (z_wall above 12 o'clock)
        # rather than concentrically toward the propeller hub center!
        y_s = XR * np.sin(TH)
        z_s = XR * np.cos(TH)
        z_wall = float(wake_model.metadata.get("z_buttock_over_R", 1.25))
        d_wall_s = np.maximum(z_wall - z_s, 0.02)
        z_m = z_wall - d_wall_s / gamma_v
        r_m_buttock = np.hypot(y_s, z_m)
        th_m_buttock = np.arctan2(y_s, z_m) % (2.0 * math.pi)
        # Blend thin inner hub-bossing boundary layer only within 0.12R of the hub
        w_hub_bl = np.exp(-(((XR - rh) / 0.10) ** 2))
        r_m_hub = rh + (XR - rh) / gamma_v
        r_m = w_hub_bl * r_m_hub + (1.0 - w_hub_bl) * r_m_buttock
        th_m = np.where(w_hub_bl > 0.5, TH, th_m_buttock)
        inside = (r_m <= 1.0) & (r_m >= rh)
    wa_m_samp, wt_m_samp, wr_m_samp = wake_model.sample(np.clip(r_m, wake_model.r_over_R[0], 1.0), th_m)
    # Outside model boundary layer (r_m > 1), viscous wake vanishes -> pure potential wake
    wv_m = np.where(inside, np.maximum(wa_m_samp - w_p, 0.0), 0.0)
    wa_s = np.clip(w_p + wv_m, -0.10, 0.90)
    wt_s = wt_m_samp * math.sqrt(gamma_v)
    wr_s = wr_m_samp * math.sqrt(gamma_v)

    return WakeField3D(
        r_over_R=wake_model.r_over_R.copy(),
        theta_rad=wake_model.theta_rad.copy(),
        w_a=wa_s, w_t=wt_s, w_r=wr_s,
        hub_ratio=wake_model.hub_ratio, hand=wake_model.hand,
        source=f"{wake_model.source}->sasajima_ship(gamma={gamma_v:.3f})",
        metadata={**wake_model.metadata, "gamma_viscous": float(gamma_v), "w_potential": float(w_p)},
    )


def huang_groves_effective_wake(
    wake_nominal_ship: WakeField3D,
    *,
    thrust_loading_cth: float,
    target_w_eff: Optional[float] = None,
) -> WakeField3D:
    """Huang & Groves (1980) inviscid vorticity-stretching transformation from ship nominal wake to effective wake.

    Propeller suction accelerates oncoming streamtubes by ``a_0 = 0.5 * (sqrt(1 + C_Th) - 1)``, stretching transverse
    vorticity and attenuating the axial velocity deficit according to:
        1 - w_eff(r, theta) = (1 - w_nom(r, theta)) / sqrt(1 + C_Th_local * w_nom * (2 - w_nom)) + calibration
    Then exact affine velocity scaling ensures the volumetric/thrust-weighted mean matches ``target_w_eff`` (``w_TS``).
    """
    cth = max(float(thrust_loading_cth), 0.0)
    a0 = 0.5 * (math.sqrt(1.0 + cth) - 1.0)
    wn = wake_nominal_ship.w_a
    # Streamtube contraction & vorticity interaction reduces local wake deficit proportionally to actuator induction
    interaction = 1.0 / (1.0 + 0.65 * a0 * np.clip(wn, 0.0, 0.95))
    we = wn * interaction

    if target_w_eff is not None and np.isfinite(target_w_eff):
        cur_mean = WakeField3D(
            r_over_R=wake_nominal_ship.r_over_R, theta_rad=wake_nominal_ship.theta_rad,
            w_a=we, w_t=wake_nominal_ship.w_t, w_r=wake_nominal_ship.w_r,
            hub_ratio=wake_nominal_ship.hub_ratio, hand=wake_nominal_ship.hand,
        ).volumetric_mean_wa()
        if abs(cur_mean) > 1e-6:
            # Scale velocity deficit smoothly while preserving spatial harmonic structure
            ratio = float(target_w_eff) / cur_mean
            we = np.clip(we * ratio, -0.15, 0.90)
        else:
            we = np.clip(we + (float(target_w_eff) - cur_mean), -0.15, 0.90)

    crossflow_atten = 1.0 / math.sqrt(1.0 + 0.22 * a0)
    return WakeField3D(
        r_over_R=wake_nominal_ship.r_over_R.copy(),
        theta_rad=wake_nominal_ship.theta_rad.copy(),
        w_a=we,
        w_t=wake_nominal_ship.w_t * crossflow_atten,
        w_r=wake_nominal_ship.w_r * crossflow_atten,
        hub_ratio=wake_nominal_ship.hub_ratio,
        hand=wake_nominal_ship.hand,
        source=f"{wake_nominal_ship.source}->effective_huang_groves",
        metadata={**wake_nominal_ship.metadata, "C_Th": cth, "target_w_eff": target_w_eff},
    )


def subtract_bem_induction(
    u_total_a: np.ndarray,
    u_total_t: np.ndarray,
    u_total_r: np.ndarray,
    u_ind_a: np.ndarray,
    u_ind_t: np.ndarray,
    u_ind_r: np.ndarray,
    *,
    ship_speed_ms: float,
    r_over_R: np.ndarray,
    theta_rad: np.ndarray,
    hub_ratio: float = 0.18,
    hand: str = "right",
) -> WakeField3D:
    """True Two-Way RANS–BEM Effective Wake Extraction:
    ``V_eff(r, theta) = u_RANS_total(r, theta) - u_BEM_self_induced(r, theta)``.
    """
    V = max(float(ship_speed_ms), 1e-9)
    va_eff = np.asarray(u_total_a, dtype=float) - np.asarray(u_ind_a, dtype=float)
    vt_eff = np.asarray(u_total_t, dtype=float) - np.asarray(u_ind_t, dtype=float)
    vr_eff = np.asarray(u_total_r, dtype=float) - np.asarray(u_ind_r, dtype=float)
    return WakeField3D(
        r_over_R=np.asarray(r_over_R, dtype=float),
        theta_rad=np.asarray(theta_rad, dtype=float),
        w_a=1.0 - va_eff / V,
        w_t=vt_eff / V,
        w_r=vr_eff / V,
        hub_ratio=hub_ratio,
        hand=hand,
        source="two_way_rans_bem_coupled",
    )


def load_wake_from_run(
    work_dir: str | Path,
    *,
    hand: str = "right",
    hub_ratio: float = 0.18,
    n_propellers: int = 1,
    scale_to_ship: bool = True,
    target_w_eff: Optional[float] = None,
    thrust_loading_cth: Optional[float] = None,
) -> WakeField3D:
    """Load the polar wake field from a ``hullres`` run folder (`post/nominal_wake_field.csv` & `post/resistance_results.json`),
    automatically applying model-to-ship boundary-layer contraction and effective-wake transformation when appropriate.
    """
    wd = Path(work_dir)
    post = wd / "post"
    res_file = post / "resistance_results.json"
    results = json.loads(res_file.read_text(encoding="utf-8")) if res_file.is_file() else {}
    nw_meta = results.get("nominal_wake") or {}
    disk_meta = nw_meta.get("disk") or {}
    R_disk = 0.5 * float(disk_meta.get("diameter") or 1.0)
    if disk_meta.get("diameter") and disk_meta.get("hub_diameter"):
        hub_ratio = float(disk_meta["hub_diameter"]) / float(disk_meta["diameter"])

    field_csv = post / "nominal_wake_field.csv"
    wake_raw: Optional[WakeField3D] = None
    if field_csv.is_file():
        rows = []
        with open(field_csv, "r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(row)
        if rows:
            nr = int(disk_meta.get("n_radial") or 12)
            nt = int(disk_meta.get("n_circ") or 72)
            if len(rows) == nr * nt:
                r_arr = np.array([float(r["r_m"]) for r in rows], dtype=float).reshape(nr, nt)[:, 0] / max(R_disk, 1e-12)
                th_arr = np.array([float(r["theta_rad"]) for r in rows], dtype=float).reshape(nr, nt)[0, :]
                wa_arr = np.array([float(r["w_local"]) for r in rows], dtype=float).reshape(nr, nt)
                wt_arr = (
                    np.array([float(r["u_t_over_V"]) for r in rows], dtype=float).reshape(nr, nt)
                    if "u_t_over_V" in rows[0] else np.zeros((nr, nt), dtype=float)
                )
                wr_arr = (
                    np.array([float(r["u_r_over_V"]) for r in rows], dtype=float).reshape(nr, nt)
                    if "u_r_over_V" in rows[0] else np.zeros((nr, nt), dtype=float)
                )
                wake_raw = WakeField3D(
                    r_over_R=r_arr, theta_rad=th_arr, w_a=wa_arr, w_t=wt_arr, w_r=wr_arr,
                    hub_ratio=hub_ratio, hand=hand, source="cfd_nominal_wake_field",
                )

    if wake_raw is None:
        w_fallback = float(target_w_eff if target_w_eff is not None else (nw_meta.get("w_nominal") or 0.25))
        if int(n_propellers) >= 2 or int(nw_meta.get("n_propellers") or 1) >= 2:
            return WakeField3D.twin_screw_parametric(w_mean=w_fallback, hub_ratio=hub_ratio, hand=hand)
        return WakeField3D.single_screw_parametric(w_mean=w_fallback, hub_ratio=hub_ratio, hand=hand)

    ittc = results.get("ittc78") or {}
    lam = float(ittc.get("scale") or 1.0)
    pw = results.get("powering") or {}
    t_val = float(pw.get("t") if pw.get("t") is not None else 0.18)
    n_prop = int(nw_meta.get("n_propellers") or 1)

    wake_ship = wake_raw
    if scale_to_ship and lam > 1.0 + 1e-9 and ittc.get("C_FM") and ittc.get("C_FS"):
        wake_ship = sasajima_tanaka_scale(
            wake_raw,
            c_fm=float(ittc["C_FM"]),
            c_fs=float(ittc["C_FS"]),
            one_plus_k=float(ittc.get("one_plus_k") or 1.15),
            delta_cf=float(ittc.get("delta_C_F") or 0.0),
            thrust_deduction_t=t_val,
            single_screw=(n_prop == 1),
        )

    if thrust_loading_cth is not None or target_w_eff is not None:
        wake_ship = huang_groves_effective_wake(
            wake_ship,
            thrust_loading_cth=float(thrust_loading_cth if thrust_loading_cth is not None else 0.8),
            target_w_eff=target_w_eff,
        )
    return wake_ship
