#!/usr/bin/env python3
"""
Standalone Python 6-DOF Vectorial Fossen Marine Craft Simulator
Vessel : wigley_demo (Model Scale (1:1))
Frame  : Fossen SNAME / NED Body-Fixed (+x_b forward bow, +y_b starboard, +z_b downward about midship WL CO)

Equation of Motion (Thor I. Fossen, Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd Ed., 2021):
    (M_RB + M_A) * nu_dot + (C_RB(nu) + C_A(nu)) * nu + (D_L + D_NL(nu)) * nu + g(eta)
        = tau_prop(nu, n_rps) + tau_rudder(nu, n_rps, delta_rad) + tau_ext

Usage:
    python wigley_demo_fossen_6dof.py
    # Or import in your own Python control / RL / autonomy loop:
    from wigley_demo_fossen_6dof import FossenVessel6DOF
    vessel = FossenVessel6DOF()
    eta, nu, hist = vessel.simulate_turning_circle(delta_deg=35.0, t_end=60.0)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import numpy as np


def skew3(a: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -a[2], a[1]],
        [a[2], 0.0, -a[0]],
        [-a[1], a[0], 0.0],
    ], dtype=float)


def m2c(M: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Exact skew-symmetric 6x6 Coriolis-centripetal matrix C(nu) = -C(nu)^T (Fossen Theorem 3.2)."""
    Ms = 0.5 * (M + M.T)
    nu1, nu2 = nu[:3], nu[3:6]
    S1 = skew3(Ms[:3, :3] @ nu1 + Ms[:3, 3:6] @ nu2)
    S2 = skew3(Ms[3:6, :3] @ nu1 + Ms[3:6, 3:6] @ nu2)
    C = np.zeros((6, 6), dtype=float)
    C[:3, 3:6] = -S1
    C[3:6, :3] = -S1
    C[3:6, 3:6] = -S2
    return C


def euler_kinematics_6dof(eta: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """6-DOF body-to-NED kinematic transformation eta_dot = J(eta) @ nu."""
    phi, theta, psi = float(eta[3]), float(eta[4]), float(eta[5])
    cp, sp = math.cos(phi), math.sin(phi)
    ct = math.cos(theta)
    if abs(ct) < 1e-4:
        ct = math.copysign(1e-4, ct if ct != 0.0 else 1.0)
    st = math.sin(theta)
    tt = st / ct
    cs, ss = math.cos(psi), math.sin(psi)

    R_nb = np.array([
        [cs * ct, -ss * cp + cs * st * sp, ss * sp + cs * cp * st],
        [ss * ct, cs * cp + sp * st * ss, -cs * sp + st * ss * cp],
        [-st, ct * sp, ct * cp],
    ], dtype=float)
    T_ang = np.array([
        [1.0, sp * tt, cp * tt],
        [0.0, cp, -sp],
        [0.0, sp / ct, cp / ct],
    ], dtype=float)
    eta_dot = np.zeros(6, dtype=float)
    eta_dot[:3] = R_nb @ nu[:3]
    eta_dot[3:6] = T_ang @ nu[3:6]
    return eta_dot


class FossenVessel6DOF:
    """6-DOF Vectorial Marine Craft Model extracted by Adriti Maritime Studio."""

    VESSEL_NAME: str = "wigley_demo"
    L_WL: float = 3.014
    B_WL: float = 0.30128
    DRAFT: float = 0.18837
    RHO: float = 999.103
    G_ACC: float = 9.81
    MASS: float = 75.825
    U0: float = 1.452

    def __init__(self, use_wave_freq_added_mass: bool = False) -> None:
        self.M_RB = np.array([[75.82544, 0.0, 0.0, -0.0, 6.70107, -0.0], [0.0, 75.82544, 0.0, -6.70107, -0.0, -0.00026], [0.0, 0.0, 75.82544, 0.0, 0.00026, -0.0], [0.0, -6.70107, 0.0, 1.43531, 0.0, 2e-05], [6.70107, 0.0, 0.00026, 0.0, 43.64303, 0.0], [-0.0, -0.00026, 0.0, 2e-05, 0.0, 43.05082]], dtype=float)
        self.M_A0 = np.array([[1.62548, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 156.64939, 0.0, -8.2093, 0.0, -0.27298], [0.0, 0.0, 53.9027, 0.0, -0.02499, 0.0], [0.0, -8.2093, 0.0, 0.63607, 0.0, 0.09817], [0.0, 0.0, -0.02499, 0.0, 15.62937, 0.0], [0.0, -0.27298, 0.0, 0.09817, 0.0, 115.09921]], dtype=float)
        self.M_A_we = np.array([[1.62548, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 171.35029, 0.0, -4.32614, 0.0, 0.38995], [0.0, 0.0, 48.07686, 0.0, 0.00513, 0.0], [0.0, -4.32614, 0.0, 0.64032, 0.0, -0.01024], [0.0, 0.0, 0.00513, 0.0, 15.02387, 0.0], [0.0, 0.38995, 0.0, -0.01024, 0.0, 125.90079]], dtype=float)
        self.M_A = self.M_A_we if use_wave_freq_added_mass else self.M_A0
        self.M_inv = np.linalg.inv(self.M_RB + self.M_A)
        self.D_L = np.array([[1.00305, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 103.81362, 0.0, 7.82236, 0.0, -39.79369], [0.0, 0.0, 102.79944, 0.0, -0.01558, 0.0], [0.0, -7.82236, 0.0, 1.33011, 0.0, 2.82061], [0.0, 0.0, -0.01558, 0.0, 47.71272, 0.0], [0.0, -66.67848, 0.0, -2.82061, 0.0, 166.69973]], dtype=float)
        self.G_lin = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 5922.97118, 0.0, -1.83872, 0.0], [0.0, 0.0, 0.0, 43.95354, 0.0, 0.0], [0.0, 0.0, -1.83872, 0.0, 2694.714, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=float)

        # Nonlinear surge resistance, 5th-order GZ(phi), quadratic roll, and 41-station Hoerner cross-flow strips
        self.X_u = -1.003047600684189
        self.X_uu = -6.757661707774763e-21
        self.X_uuu = -1.7340600662300965
        self.gz_poly = np.array([0.059089, 0.016695, -0.008571], dtype=float)
        self.K_pp = -0.19814
        self.xs_strip = np.array([-1.507, -1.43165, -1.3563, -1.28095, -1.2056, -1.13025, -1.0549, -0.97955, -0.9042, -0.82885, -0.7535, -0.67815, -0.6028, -0.52745, -0.4521, -0.37675, -0.3014, -0.22605, -0.1507, -0.07535, 0.0, 0.07535, 0.1507, 0.22605, 0.3014, 0.37675, 0.4521, 0.52745, 0.6028, 0.67815, 0.7535, 0.82885, 0.9042, 0.97955, 1.0549, 1.13025, 1.2056, 1.28095, 1.3563, 1.43165, 1.507], dtype=float)
        t_cd = np.array([0.237996, 0.210583, 0.202247, 0.192796, 0.182274, 0.174167, 0.166891, 0.160095, 0.153835, 0.148776, 0.144296, 0.140068, 0.136321, 0.13325, 0.130268, 0.127886, 0.125897, 0.124291, 0.123341, 0.122609, 0.122456, 0.122565, 0.123221, 0.124324, 0.125821, 0.127798, 0.1303, 0.133261, 0.136572, 0.140046, 0.144264, 0.148765, 0.153998, 0.160095, 0.166978, 0.174014, 0.182078, 0.192479, 0.230555, 0.208835, 0.236652], dtype=float)
        dx = np.zeros_like(self.xs_strip)
        if len(self.xs_strip) >= 3:
            dx[1:-1] = 0.5 * (self.xs_strip[2:] - self.xs_strip[:-2])
            dx[0] = 0.5 * (self.xs_strip[1] - self.xs_strip[0])
            dx[-1] = 0.5 * (self.xs_strip[-1] - self.xs_strip[-2])
        self.w_strip = 0.5 * self.RHO * t_cd * dx
        self.xw_strip = self.xs_strip * self.w_strip
        self.z_cf_arm = 0.42 * self.DRAFT

        # Propulsor & Rudder allocation
        self.n_prop = 1
        self.D_prop = 0.11679
        self.t_ded = 0.11498
        self.w_wake = 0.17184
        self.n0_rps = 9.39946
        self.x_p = -1.44672
        self.z_p = 0.11679
        self.KT_poly = np.array([1.019158, -0.374454, -0.119676], dtype=float)
        self.KQ_poly = np.array([0.180804, 0.012622, -0.062826], dtype=float)

        self.x_R = -1.48409
        self.gamma_R = 0.4087
        self.w_R = 0.09731
        self.kappa_slip = 0.5505
        self.A_rudder = 0.00994
        self.q_rud_ref = 1412.551
        self.U_ref = 1.452
        self.Y_delta = -42.81682184685943
        self.N_delta = 62.570507541600655
        self.K_delta = 4.7861343652628765
        self.X_dd = -9.524317879137561
        self.delta_max_rad = math.radians(35.0)
        self.delta_stall_rad = math.radians(27.5)
        self.delta_rate_max_rad_s = math.radians(13.372)

        # Nomoto & ILOS Autopilot default gains
        self.K_nomoto = 2.30803
        self.T_nomoto = 8.49

    def wageningen_4quadrant(self, u: float, n_rps: float, pitch_norm: float = 1.0) -> Tuple[float, float]:
        """Nonsingular 4-quadrant Wageningen thrust [N] & shaft torque [N·m] per shaft across [-pi, +pi]."""
        u_f, n_f = float(u), float(n_rps)
        if abs(u_f) < 1e-12 and abs(n_f) < 1e-12:
            return 0.0, 0.0
        u_sc = max(0.06 * abs(n_f) * self.D_prop, 0.05)
        s_u = 0.5 * (1.0 + math.tanh(float(np.clip(u_f / u_sc, -25.0, 25.0))))
        w_eff = self.w_wake * (0.06 + 0.94 * s_u)
        V_A = u_f * (1.0 - w_eff)
        v_rot = 0.7 * math.pi * n_f * self.D_prop
        V_R2 = V_A * V_A + v_rot * v_rot
        if V_R2 < 1e-12:
            return 0.0, 0.0
        beta_p = math.atan2(V_A, v_rot)
        A0 = 0.25 * math.pi * (self.D_prop ** 2)
        a0, a1, a2 = float(self.KT_poly[0]), float(self.KT_poly[1]), float(self.KT_poly[2])
        b0, b1, b2 = float(self.KQ_poly[0]), float(self.KQ_poly[1]), float(self.KQ_poly[2])
        if abs(a2) > 1e-6:
            dj = max(0.0, a1 * a1 - 4.0 * a2 * a0)
            cands = [r for r in ((-a1 - math.sqrt(dj)) / (2.0 * a2), (-a1 + math.sqrt(dj)) / (2.0 * a2)) if r > 0.25]
            J_T0 = float(np.clip(min(cands) if cands else (-a0 / min(a1, -0.15)), 0.60, 1.48))
        else:
            J_T0 = float(np.clip(-a0 / min(a1, -0.15), 0.60, 1.48))
        J_Q0 = float(np.clip(1.09 * J_T0, 0.65, 1.68))
        c_conv = 0.49 * (math.pi ** 3) / 8.0
        ct0, cq0 = max(a0, 0.14) / c_conv, max(b0, 0.016) / c_conv
        kt_k = (0.7 * math.pi) / J_T0
        cb1, sb1 = math.cos(beta_p), math.sin(beta_p)
        if abs(pitch_norm - 1.0) > 1e-4:
            ct = ct0 * (pitch_norm * cb1 - 0.92 * kt_k * sb1)
            cq = cq0 * (0.18 + 0.82 * (pitch_norm ** 2) * cb1 - 0.50 * pitch_norm * kt_k * sb1)
        else:
            cb2, sb2 = math.cos(2.0 * beta_p), math.sin(2.0 * beta_p)
            sb3 = math.sin(3.0 * beta_p)
            bt0 = math.atan2(J_T0, 0.7 * math.pi)
            B1_t = -(0.06 + 0.88 * math.cos(bt0) + 0.06 * math.cos(2.0 * bt0) - 0.18 * math.sin(2.0 * bt0) + 1.05 * math.sin(3.0 * bt0)) / max(math.sin(bt0) + math.sin(3.0 * bt0), 0.35)
            ct_4q = ct0 * (0.06 + 0.88 * cb1 + 0.06 * cb2 + B1_t * sb1 - 0.18 * sb2 + (B1_t + 1.05) * sb3)
            bq0 = math.atan2(J_Q0, 0.7 * math.pi)
            B1_q = -(0.045 + 0.91 * math.cos(bq0) + 0.045 * math.cos(2.0 * bq0) - 0.16 * math.sin(2.0 * bq0) + 0.92 * math.sin(3.0 * bq0)) / max(math.sin(bq0) + math.sin(3.0 * bq0), 0.35)
            cq_4q = cq0 * (0.045 + 0.91 * cb1 + 0.045 * cb2 + B1_q * sb1 - 0.16 * sb2 + (B1_q + 0.92) * sb3)
            if n_f > 1e-6 and V_A >= 0.0 and (V_A / (n_f * self.D_prop)) < 0.96 * J_T0:
                J = V_A / (n_f * self.D_prop)
                den = (math.pi / 8.0) * (J * J + 0.49 * (math.pi ** 2))
                ct_1q = (a0 + a1 * J + a2 * J * J) / den
                cq_1q = (b0 + b1 * J + b2 * J * J) / den
                xi = 0.0 if J <= 0.65 * J_T0 else min(max((J - 0.65 * J_T0) / max(0.31 * J_T0, 1e-6), 0.0), 1.0)
                wb = (xi ** 3) * (10.0 + xi * (-15.0 + 6.0 * xi))
                ct = (1.0 - wb) * ct_1q + wb * ct_4q
                cq = (1.0 - wb) * cq_1q + wb * cq_4q
            else:
                ct, cq = ct_4q, cq_4q
        return 0.5 * self.RHO * V_R2 * A0 * ct, 0.5 * self.RHO * V_R2 * A0 * self.D_prop * cq

    def restoring_forces(self, eta: np.ndarray) -> np.ndarray:
        g_vec = self.G_lin @ eta
        phi_c = float(np.clip(eta[3], -1.05, 1.05))
        gz = self.gz_poly[0] * phi_c + self.gz_poly[1] * (phi_c ** 3) + self.gz_poly[2] * (phi_c ** 5)
        g_vec[3] = self.MASS * self.G_ACC * gz
        return g_vec

    def actuator_forces(self, nu_r: np.ndarray, n_rps: float, delta_rad: float, pitch_norm: float = 1.0) -> np.ndarray:
        u, v, _w, _p, _q, r = nu_r
        T_one, _ = self.wageningen_4quadrant(float(u), float(n_rps), pitch_norm=pitch_norm)
        t_eff = self.t_ded if T_one >= 0.0 else 0.35 * self.t_ded
        X_p = self.n_prop * (1.0 - t_eff) * T_one
        M_p = self.z_p * X_p
        Y_walk = (-0.095 * abs(T_one)) if (self.n_prop == 1 and T_one < 0.0) else 0.0
        N_walk = self.x_p * Y_walk

        vr_in = max(float(u), 0.0) * (1.0 - self.w_R)
        if T_one > 0.0:
            A0_p = 0.25 * math.pi * (self.D_prop ** 2)
            vj = math.sqrt(vr_in ** 2 + (2.0 * T_one) / max(self.RHO * A0_p, 1e-9)) - vr_in
            vs = vr_in + 2.0 * self.kappa_slip * vj * 0.82
            eta_r = float(np.clip(self.D_prop / max(math.sqrt(max(self.A_rudder, 1e-6) * 1.80), 1e-6), 0.55, 0.92))
            q_inst = 0.5 * self.RHO * (eta_r * (vs ** 2) + (1.0 - eta_r) * (vr_in ** 2))
            v_eff_r = max(vs, 0.15 * self.U_ref)
        else:
            q_inst = 0.22 * 0.5 * self.RHO * (vr_in ** 2)
            v_eff_r = max(abs(float(u)), 0.15 * self.U_ref)
        beta_R = delta_rad - self.gamma_R * math.atan2(-v - self.x_R * r, v_eff_r)
        ab = abs(beta_R)
        st_f = 1.0 - 0.14 * min(ab / max(self.delta_stall_rad, 0.1), 1.3) ** 3 if ab <= self.delta_stall_rad else 0.86 * (self.delta_stall_rad / ab)
        uf = float(np.clip(q_inst / self.q_rud_ref, 0.0, 2.5))
        return np.array([
            X_p + self.X_dd * (beta_R ** 2) * uf,
            Y_walk + self.Y_delta * beta_R * st_f * uf,
            0.0,
            self.K_delta * beta_R * st_f * uf,
            M_p,
            N_walk + self.N_delta * beta_R * st_f * uf,
        ], dtype=float)

    def derivatives(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        n_rps: Optional[float] = None,
        delta_rad: float = 0.0,
        tau_ext: Optional[np.ndarray] = None,
        v_c_ned: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute (eta_dot, nu_dot) for state vectors eta [6] and nu [6] with optional irrotational ocean current v_c_ned [3]."""
        n_use = self.n0_rps if n_rps is None else float(n_rps)
        d_use = float(np.clip(delta_rad, -self.delta_max_rad, self.delta_max_rad))

        if v_c_ned is not None:
            phi, theta, psi = float(eta[3]), float(eta[4]), float(eta[5])
            cp, sp = math.cos(phi), math.sin(phi)
            ct, st = math.cos(theta), math.sin(theta)
            cs, ss = math.cos(psi), math.sin(psi)
            R_nb = np.array([
                [cs * ct, -ss * cp + cs * st * sp, ss * sp + cs * cp * st],
                [ss * ct, cs * cp + sp * st * ss, -cs * sp + st * ss * cp],
                [-st, ct * sp, ct * cp],
            ], dtype=float)
            vc_b = R_nb.T @ np.asarray(v_c_ned, dtype=float).ravel()[:3]
            nu_c = np.array([vc_b[0], vc_b[1], vc_b[2], 0.0, 0.0, 0.0], dtype=float)
            nu_r = nu - nu_c
            nu_c_dot = np.zeros(6, dtype=float)
            nu_c_dot[:3] = -(skew3(nu[3:6]) @ vc_b)
        else:
            nu_r = nu
            nu_c_dot = np.zeros(6, dtype=float)

        c_vec = m2c(self.M_RB, nu) @ nu + m2c(self.M_A, nu_r) @ nu_r
        dl_vec = self.D_L @ nu_r
        ur = float(nu_r[0])
        dl_vec[0] = (-self.X_u) * ur + (-self.X_uu) * abs(ur) * ur + (-self.X_uuu) * (ur ** 3)

        # 41-station Hoerner cross-flow drag + passive roll moment (-z_cf * Y_cf) + nonlinear roll damping
        d_nl = np.zeros(6, dtype=float)
        if len(self.xs_strip) > 0:
            v_loc = nu_r[1] + self.xs_strip * nu_r[5] - self.z_cf_arm * nu_r[3]
            av_v = np.abs(v_loc) * v_loc
            Y_cf = -float(np.dot(self.w_strip, av_v))
            N_cf = -float(np.dot(self.xw_strip, av_v))
            c_xi = 0.045 * self.RHO * self.L_WL * self.DRAFT
            d_nl[0] = c_xi * ur * ((nu_r[1] ** 2 + (0.25 * self.L_WL * nu_r[5]) ** 2) / math.sqrt(ur * ur + nu_r[1] ** 2 + 1e-6))
            d_nl[1] = -Y_cf
            d_nl[3] = -(-self.z_cf_arm * Y_cf + self.K_pp * abs(nu_r[3]) * nu_r[3])
            d_nl[5] = -N_cf

        g_vec = self.restoring_forces(eta)
        tau = self.actuator_forces(nu_r, n_use, d_use)
        if tau_ext is not None:
            tau = tau + np.asarray(tau_ext, dtype=float).ravel()[:6]

        nu_dot = self.M_inv @ (tau + self.M_A @ nu_c_dot - c_vec - dl_vec - d_nl - g_vec)
        eta_dot = euler_kinematics_6dof(eta, nu)
        return eta_dot, nu_dot

    def step_rk4(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        delta_actual: float,
        delta_cmd_rad: float,
        dt: float,
        n_rps: Optional[float] = None,
        tau_ext: Optional[np.ndarray] = None,
        v_c_ned: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Advance (eta, nu, delta_actual) by one 4th-order Runge-Kutta step with SOLAS steering-rate limiting."""
        tau_s = max(0.035 * (self.L_WL / max(self.U0, 0.05)), 0.02)
        d_target = float(np.clip(delta_cmd_rad, -self.delta_max_rad, self.delta_max_rad))
        d_dot = float(np.clip((d_target - delta_actual) / tau_s, -self.delta_rate_max_rad_s, self.delta_rate_max_rad_s))
        d_mid = float(np.clip(delta_actual + 0.5 * dt * d_dot, -self.delta_max_rad, self.delta_max_rad))
        d_next = float(np.clip(delta_actual + dt * d_dot, -self.delta_max_rad, self.delta_max_rad))

        ke1, kn1 = self.derivatives(eta, nu, n_rps, delta_actual, tau_ext, v_c_ned)
        ke2, kn2 = self.derivatives(eta + 0.5 * dt * ke1, nu + 0.5 * dt * kn1, n_rps, d_mid, tau_ext, v_c_ned)
        ke3, kn3 = self.derivatives(eta + 0.5 * dt * ke2, nu + 0.5 * dt * kn2, n_rps, d_mid, tau_ext, v_c_ned)
        ke4, kn4 = self.derivatives(eta + dt * ke3, nu + dt * kn3, n_rps, d_next, tau_ext, v_c_ned)

        eta_next = eta + (dt / 6.0) * (ke1 + 2.0 * ke2 + 2.0 * ke3 + ke4)
        nu_next = nu + (dt / 6.0) * (kn1 + 2.0 * kn2 + 2.0 * kn3 + kn4)
        return eta_next, nu_next, d_next

    def simulate_turning_circle(
        self,
        delta_deg: float = 35.0,
        t_end: Optional[float] = None,
        v_c_ned: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Run a 6-DOF turning-circle simulation (with optional NED ocean current v_c_ned) and return time-history arrays."""
        t_char = self.L_WL / max(self.U0, 0.05)
        dt = float(np.clip(0.035 * t_char, 0.01, 0.40))
        t_total = float(t_end) if t_end is not None else (35.0 * t_char)
        n_steps = int(max(t_total / dt, 100))

        eta = np.zeros(6, dtype=float)
        vc0 = np.asarray(v_c_ned, dtype=float).ravel()[:3] if v_c_ned is not None else np.zeros(3, dtype=float)
        nu = np.array([self.U0 + vc0[0], vc0[1], vc0[2], 0.0, 0.0, 0.0], dtype=float)
        delta = 0.0
        d_cmd = math.radians(delta_deg)

        t_arr = np.zeros(n_steps + 1)
        eta_arr = np.zeros((n_steps + 1, 6))
        nu_arr = np.zeros((n_steps + 1, 6))
        delta_arr = np.zeros(n_steps + 1)
        nu_arr[0] = nu

        for k in range(1, n_steps + 1):
            eta, nu, delta = self.step_rk4(eta, nu, delta, d_cmd, dt, v_c_ned=v_c_ned)
            t_arr[k] = k * dt
            eta_arr[k] = eta
            nu_arr[k] = nu
            delta_arr[k] = delta
        return {"t": t_arr, "eta": eta_arr, "nu": nu_arr, "delta_rad": delta_arr}

    def simulate_crash_stop(self, astern_rpm_ratio: float = 0.72) -> Dict[str, np.ndarray]:
        """Run a 6-DOF Full-Astern Crash-Stop (4-quadrant shaft reversal) until u <= 0."""
        t_char = self.L_WL / max(self.U0, 0.05)
        dt = float(np.clip(0.03 * t_char, 0.01, 0.35))
        max_steps = int(max(45.0 * t_char / dt, 300))
        eta = np.zeros(6, dtype=float)
        nu = np.array([self.U0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        delta, n_cur = 0.0, self.n0_rps
        n_target = -abs(astern_rpm_ratio) * self.n0_rps
        ramp = (1.0 + abs(astern_rpm_ratio)) * self.n0_rps / max(1.1 * t_char, 0.1)

        t_hist, eta_hist, nu_hist, n_hist = [0.0], [eta.copy()], [nu.copy()], [n_cur]
        track_reach = 0.0
        for k in range(1, max_steps + 1):
            if k * dt >= 0.14 * t_char:
                n_cur = max(n_target, n_cur - ramp * dt)
            prev_xy = eta[:2].copy()
            eta, nu, delta = self.step_rk4(eta, nu, delta, 0.0, dt, n_rps=n_cur)
            track_reach += float(np.hypot(eta[0] - prev_xy[0], eta[1] - prev_xy[1]))
            t_hist.append(k * dt)
            eta_hist.append(eta.copy())
            nu_hist.append(nu.copy())
            n_hist.append(n_cur)
            if nu[0] <= 0.0:
                break
        return {
            "t": np.array(t_hist),
            "eta": np.vstack(eta_hist),
            "nu": np.vstack(nu_hist),
            "n_rps": np.array(n_hist),
            "track_reach_over_L": track_reach / self.L_WL,
        }

    def simulate_waypoint_mission(self, waypoints_over_L: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """Run a closed-loop Fossen ILOS + Pole-Placement PID waypoint-following mission."""
        wps = (
            np.asarray(waypoints_over_L, dtype=float) * self.L_WL
            if waypoints_over_L is not None
            else np.array([[0.0, 0.0], [6.0, 0.0], [13.0, 3.0], [20.0, 3.0]], dtype=float) * self.L_WL
        )
        t_char = self.L_WL / max(self.U_ref, 0.05)
        dt = float(np.clip(0.04 * t_char, 0.01, 0.40))
        K_n = max(abs(self.K_nomoto), 0.12 / t_char)
        T_n = float(np.clip(abs(self.T_nomoto), 0.35 * t_char, 5.5 * t_char))
        wn = 1.45 / t_char
        Kp = float(np.clip((T_n * wn * wn) / K_n, 0.85, 4.2))
        Kd = float(np.clip((2.0 * 0.92 * wn * T_n - 1.0) / K_n, 0.35 * t_char, 3.6 * t_char))
        look = 2.6 * self.L_WL
        kap = 0.12
        eta = np.array([wps[0, 0], wps[0, 1], 0.0, 0.0, 0.0, math.atan2(wps[1, 1] - wps[0, 1], wps[1, 0] - wps[0, 0])], dtype=float)
        nu = np.array([max(self.U0, 0.55 * self.U_ref), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        delta, y_int, seg = 0.0, 0.0, 0
        t_h, eta_h, ye_h = [0.0], [eta.copy()], [0.0]
        max_steps = int(max(55.0 * t_char / dt, 400))
        for k in range(1, max_steps + 1):
            p0, p1 = wps[seg], wps[seg + 1]
            L_s = max(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])), 1e-6)
            pi_p = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            s_a = (eta[0] - p0[0]) * math.cos(pi_p) + (eta[1] - p0[1]) * math.sin(pi_p)
            y_e = -(eta[0] - p0[0]) * math.sin(pi_p) + (eta[1] - p0[1]) * math.cos(pi_p)
            if seg < len(wps) - 2 and (L_s - s_a) <= 1.65 * self.L_WL:
                seg += 1
                continue
            if seg == len(wps) - 2 and (L_s - s_a) <= 0.4 * self.L_WL:
                break
            y_int += dt * (look * y_e) / (look * look + (y_e + kap * y_int) ** 2)
            psi_d = pi_p - math.atan((y_e + kap * y_int) / look)
            psi_err = math.atan2(math.sin(psi_d - eta[5]), math.cos(psi_d - eta[5]))
            d_cmd = Kp * psi_err - Kd * nu[5]
            eta, nu, delta = self.step_rk4(eta, nu, delta, d_cmd, dt)
            t_h.append(k * dt)
            eta_h.append(eta.copy())
            ye_h.append(y_e)
        return {"t": np.array(t_h), "eta": np.vstack(eta_h), "cross_track_m": np.array(ye_h), "waypoints_m": wps}


if __name__ == "__main__":
    vessel = FossenVessel6DOF()
    res = vessel.simulate_turning_circle(delta_deg=35.0)
    cs = vessel.simulate_crash_stop()
    ap = vessel.simulate_waypoint_mission()
    x_over_L = res["eta"][:, 0] / vessel.L_WL
    y_over_L = res["eta"][:, 1] / vessel.L_WL
    psi_deg = np.degrees(res["eta"][:, 5])
    phi_deg = np.degrees(res["eta"][:, 3])
    idx_180 = int(np.argmax(psi_deg >= 180.0)) if np.any(psi_deg >= 180.0) else -1
    td_L = abs(float(y_over_L[idx_180])) if idx_180 > 0 else float(np.max(y_over_L) - np.min(y_over_L))
    cte_rms_L = float(np.sqrt(np.mean((ap["cross_track_m"] / vessel.L_WL) ** 2)))
    print(f"[Fossen 6-DOF Python Simulator] Vessel={vessel.VESSEL_NAME} | L_WL={vessel.L_WL:.3f} m | U0={vessel.U0:.3f} m/s")
    print(f"  35-deg Turning Circle -> Max Heading={psi_deg.max():.1f} deg | Tactical Diameter={td_L:.3f} L | Peak Heel={np.max(np.abs(phi_deg)):.2f} deg")
    print(f"  Full-Astern Crash-Stop -> Track Reach={cs['track_reach_over_L']:.2f} L | Stop Time={cs['t'][-1]:.1f} s")
    print(f"  ILOS + PID Autopilot   -> Cross-Track RMS={cte_rms_L:.3f} L over {len(ap['waypoints_m'])} waypoints")
