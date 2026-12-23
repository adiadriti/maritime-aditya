"""Pure Functional `@jax.jit` (`float64`) Differentiable Hydrodynamics, Cavitation & DNV/ABS Scantling Kernel.

Invariants (AGENTS.md Sections 1, 2 & 3):
- 100% pure functional `jax.numpy` (`float64` enabled via `jax_enable_x64 = True`) with zero side effects and
  `C^inf` smooth softplus barrier transitions so `jax.jacfwd` and `jax.value_and_grad` compute exact analytical
  physics sensitivities (`< 1e-6` agreement against central finite differences, zero `NaN`s).
- Computes:
  * Wake-adapted BEMT / Goldstein-Prandtl Lifting-Line open-water & behind-wake performance (`T_total_N`,
    `Q_total_Nm`, `P_D_kW`, `K_T`, `ten_K_Q`, `eta_0`, `thrust_signed_rel_err`),
  * Smooth local Burrill + Keller + `1xBPF` wake-harmonic cavitation & pressure-pulse objective (`cavitation_penalty`,
    `dp_1BPF_kPa`, `min_burrill_margin_pct`),
  * Analytical `C2` radial spline fairness energy (`c2_unfairness`),
  * DNV (`DNV-RU-SHIP Pt.4 Ch.5`) & ABS (`ABS Rules Pt.4 Ch.3`) thickness constraints at `0.25R` & `0.60R` plus
    centrifugal + cantilever root bending stress constraint (`g_dnv_025 <= 0`, `g_dnv_060 <= 0`, `g_root_stress <= 0`).
- Supports both PropForge `PropellerSpec` design vectors and Adriti Maritime Studio 12-D `RadialNURBSParameters` vectors.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from propforge.math_kernel.metasurface import _extract_static_meta, _reconstruct_law_coeffs
from propforge.math_kernel.radial_laws import (
    eval_bernstein,
    eval_clamped_nurbs_1d_jax,
    eval_cubic_bspline,
    total_radial_fairness_energy_jax,
)

jax.config.update("jax_enable_x64", True)

_GL32_X_NP, _GL32_W_NP = np.polynomial.legendre.leggauss(32)
_GL32_U01 = jnp.asarray(0.5 * (_GL32_X_NP + 1.0), dtype=jnp.float64)
_GL32_W01 = jnp.asarray(0.5 * _GL32_W_NP, dtype=jnp.float64)


def _softplus(x: jnp.ndarray, beta: float = 40.0) -> jnp.ndarray:
    return jax.nn.softplus(beta * x) / beta


def _smooth_max(a: jnp.ndarray, b: float | jnp.ndarray, beta: float = 40.0) -> jnp.ndarray:
    return b + _softplus(a - b, beta=beta)


def _smooth_min(a: jnp.ndarray, b: float | jnp.ndarray, beta: float = 40.0) -> jnp.ndarray:
    return b - _softplus(b - a, beta=beta)


def _smooth_clip(x: jnp.ndarray, lo: float | jnp.ndarray, hi: float | jnp.ndarray, beta: float = 40.0) -> jnp.ndarray:
    return lo + _softplus(x - lo, beta=beta) - _softplus(x - hi, beta=beta)


def _smooth_abs(x: jnp.ndarray, eps: float = 1.0e-7) -> jnp.ndarray:
    return jnp.sqrt(x * x + eps * eps)


def _trapz_jax(y: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(0.5 * (y[:-1] + y[1:]) * (x[1:] - x[:-1]))


def _interp_linear_smooth_jax(xq: float, xs: jnp.ndarray, ys: jnp.ndarray) -> jnp.ndarray:
    """Exact differentiable 1D interpolation at fixed scalar `xq` on a static strictly increasing grid `xs`."""
    idx_hi = int(np.clip(np.searchsorted(np.asarray(xs), xq), 1, len(xs) - 1))
    idx_lo = idx_hi - 1
    x0 = float(xs[idx_lo])
    x1 = float(xs[idx_hi])
    w = (float(xq) - x0) / max(x1 - x0, 1.0e-12)
    return (1.0 - w) * ys[idx_lo] + w * ys[idx_hi]


def _eval_law_jax(coeffs: jnp.ndarray, xi: jnp.ndarray, basis: str, knots: Optional[jnp.ndarray]) -> jnp.ndarray:
    if basis == "cubic_bspline" and knots is not None:
        return eval_cubic_bspline(coeffs, knots, xi)
    return eval_bernstein(coeffs, xi)


class DifferentiablePropForgePhysics:
    """Persistent `@jax.jit` (`float64`) physics + analytical Jacobian evaluator for a `PropellerSpec`."""

    def __init__(self, spec: Any, *, n_stations: int = 25) -> None:
        self.base_spec = spec
        self.meta = _extract_static_meta(spec)
        self.n_stations = int(n_stations)

        D = float(spec.D_m)
        R = float(spec.R_m)
        r_h = float(spec.r_hub_m)
        Z = float(spec.Z)
        op = spec.operating_point
        mat = op.material

        # Cosine-clustered radial quadrature grid across [0, 1] (with interior BEMT stations on [0.02, 0.985])
        th_b = np.linspace(0.06, 0.97, self.n_stations, dtype=np.float64)
        xi_b_np = 0.5 * (1.0 - np.cos(math.pi * th_b))
        r_b_np = r_h + xi_b_np * (R - r_h)
        xr_b_np = r_b_np / max(R, 1.0e-12)

        # Disk-area-normalized stern wake profile w(r)
        hr = float(spec.hub.hub_ratio)
        w_eff = float(op.wake_fraction_w)
        shape = np.exp(-2.1 * np.maximum(xr_b_np - hr, 0.0)) + 0.35
        denom = float(np.trapezoid(shape * xr_b_np, xr_b_np))
        norm_shape = shape * ((0.5 * (1.0 - hr * hr)) / max(denom, 1.0e-12))
        wake_rad_np = np.clip(w_eff * norm_shape, -0.35, 0.88)
        wake_harmony_amp = float(np.clip(0.32 * abs(w_eff), 0.03, 0.28))

        xi_s_np = np.linspace(0.0, 1.0, 33, dtype=np.float64)
        r_s_np = r_h + xi_s_np * (R - r_h)
        xr_s_np = r_s_np / max(R, 1.0e-12)

        xi_b_j = jnp.asarray(xi_b_np, dtype=jnp.float64)
        r_b_j = jnp.asarray(r_b_np, dtype=jnp.float64)
        wake_j = jnp.asarray(wake_rad_np, dtype=jnp.float64)

        xi_s_j = jnp.asarray(xi_s_np, dtype=jnp.float64)
        r_s_j = jnp.asarray(r_s_np, dtype=jnp.float64)

        rho_w = float(op.rho_kgm3)
        nu_w = float(op.nu_m2s)
        V_s = float(op.V_s_ms)
        V_A = float(op.V_A_ms)
        n_rps = float(op.n_rps)
        omega = 2.0 * math.pi * n_rps
        J_des = float(op.advance_ratio_J(D))
        T_target_default = float(op.thrust_req_N)
        p_atm = float(op.p_atm_Pa)
        p_vap = float(op.p_vapor_Pa)
        h_imm = float(op.immersion_depth_m)
        p_shaft_minus_pv = max(float(op.static_pressure_shaft_Pa) - p_vap, 1.0e3)

        rho_m = float(mat.density_kgm3)
        sigma_allow_MPa = float(mat.allowable_stress_MPa)
        sigma_allow_Pa = sigma_allow_MPa * 1.0e6
        f_mat = float(mat.dnv_f_material)
        c_area = 0.708 if spec.foil_family.family == "cst" else 0.724
        c_mod = 0.086 if spec.foil_family.family == "cst" else 0.089
        t_te_oc = float(spec.foil_family.t_te_over_c)
        t_te_min = float(spec.foil_family.t_te_min_m)

        duct_on = bool(spec.duct.enabled)
        duct_is_pj = str(spec.duct.profile) == "decelerating_pumpjet"
        duct_len_od = float(spec.duct.length_over_D)
        duct_gap_od = float(spec.duct.tip_gap_over_D)
        duct_toc = float(spec.duct.max_thickness_over_c)
        stator_on = bool(spec.stator.enabled)

        laws_meta_fair = {
            lname: (info["basis"], info["knots"])
            for lname, info in self.meta["full_laws"].items()
        }
        full_laws = self.meta["full_laws"]
        meta_ref = self.meta

        idx_ge_025 = int(np.searchsorted(r_s_np, 0.25 * R))
        idx_ge_060 = int(np.searchsorted(r_s_np, 0.60 * R))

        def _core_physics(p_vec: jnp.ndarray, T_target_N: jnp.ndarray) -> Dict[str, jnp.ndarray]:
            cmap = _reconstruct_law_coeffs(p_vec, meta_ref)

            # 1. Analytical C2 Radial Fairness Energy across all 7 laws
            c2_fair = total_radial_fairness_energy_jax(cmap, laws_meta_fair)

            # 2. Evaluate radial laws on BEMT grid `xi_b_j`
            c_od_b = _smooth_max(_eval_law_jax(cmap["chord_over_D"], xi_b_j, full_laws["chord_over_D"]["basis"], full_laws["chord_over_D"]["knots"]), 0.015, 60.0)
            p_od_b = _smooth_max(_eval_law_jax(cmap["pitch_over_D"], xi_b_j, full_laws["pitch_over_D"]["basis"], full_laws["pitch_over_D"]["knots"]), 0.15, 40.0)
            toc_b = _smooth_max(_eval_law_jax(cmap["thickness_over_c"], xi_b_j, full_laws["thickness_over_c"]["basis"], full_laws["thickness_over_c"]["knots"]), 0.008, 80.0)
            foc_b = _eval_law_jax(cmap["camber_over_c"], xi_b_j, full_laws["camber_over_c"]["basis"], full_laws["camber_over_c"]["knots"])
            sk_b_deg = _eval_law_jax(cmap["skew_deg"], xi_b_j, full_laws["skew_deg"]["basis"], full_laws["skew_deg"]["knots"])

            chord_b = c_od_b * D
            pitch_b = p_od_b * D
            phi_b = jnp.arctan2(pitch_b, 2.0 * math.pi * r_b_j)

            v_a_raw = V_s * (1.0 - wake_j)
            v_a = _smooth_max(v_a_raw, 0.02 * n_rps * D, 50.0)
            v_t0 = omega * r_b_j

            u_duct_fac = (0.90 if duct_is_pj else (1.0 + 0.22 * max(1.05 - J_des, 0.0))) if duct_on else 1.0
            v_a_disk = v_a * u_duct_fac
            beta = jnp.arctan2(v_a_disk, v_t0)

            alpha_zl = -2.04 * foc_b
            solidity = (Z * chord_b) / (2.0 * math.pi * r_b_j)
            k_ls = 1.0 / (1.0 + 1.15 * (chord_b / R) + 0.55 * solidity)

            # Smooth initial inflow angle & 18 unrolled C^inf damped Goldstein-Prandtl BEMT iterations
            phi_minus_azl = _smooth_max(phi_b - alpha_zl, beta + 0.01, 30.0)
            beta_i = _smooth_clip(0.55 * beta + 0.45 * phi_minus_azl, 0.025, 1.40, 30.0)

            ln10 = math.log(10.0)
            for _ in range(18):
                sin_bi = _smooth_max(jnp.sin(beta_i), 1.0e-3, 60.0)
                cos_bi = _smooth_max(jnp.cos(beta_i), 1.0e-3, 60.0)

                f_tip_raw = (0.5 * Z) * jnp.maximum(R - r_b_j, 1.0e-5 * R) / (r_b_j * sin_bi)
                if duct_on:
                    gap_eff = max(duct_gap_od * 35.0, 0.14)
                    f_tip_raw = f_tip_raw / gap_eff
                f_hub_raw = (0.5 * Z) * jnp.maximum(r_b_j - r_h, 1.0e-5 * R) / (r_h * sin_bi)

                exp_tip = _smooth_clip(jnp.exp(-_smooth_clip(f_tip_raw, 0.01, 32.0, 15.0)), 1.0e-5, 1.0 - 2.0e-5, 50.0)
                exp_hub = _smooth_clip(jnp.exp(-_smooth_clip(f_hub_raw, 0.01, 32.0, 15.0)), 1.0e-5, 1.0 - 2.0e-5, 50.0)
                F_tip = (2.0 / math.pi) * jnp.arccos(exp_tip)
                F_hub = (2.0 / math.pi) * jnp.arccos(exp_hub)
                F_loss = _smooth_clip(F_tip * F_hub, 0.08, 0.9999, 40.0)

                alpha_eff = phi_b - beta_i
                cl_it = _smooth_clip(2.0 * math.pi * k_ls * (alpha_eff - alpha_zl), -0.45, 1.45, 25.0)
                gamma_ind = (solidity * _smooth_max(cl_it, -0.25, 30.0)) / (8.0 * F_loss * sin_bi)
                beta_target = _smooth_clip(beta + jnp.arctan(gamma_ind), 0.025, 1.42, 30.0)
                beta_i = 0.55 * beta_i + 0.45 * beta_target

            sin_bi = jnp.sin(beta_i)
            cos_bi = jnp.cos(beta_i)
            u_a_ind = v_t0 * cos_bi * jnp.sin(beta_i - beta) / _smooth_max(jnp.sin(beta), 0.08, 40.0)
            w_rel = jnp.sqrt((v_a_disk + 0.5 * _softplus(u_a_ind, 30.0)) ** 2 + v_t0 ** 2) * 0.96 + 0.04 * v_t0

            re_loc = _smooth_max(w_rel * chord_b / nu_w, 2.0e4, 1.0e-2)
            cf = 0.075 / ((jnp.log(re_loc) / ln10 - 2.0) ** 2)
            alpha_eff = phi_b - beta_i
            cl = _smooth_clip(2.0 * math.pi * k_ls * (alpha_eff - alpha_zl), -0.45, 1.45, 25.0)
            cl_ideal = 2.0 * math.pi * k_ls * (-0.85 * alpha_zl)
            cd = 2.0 * cf * (1.0 + 2.0 * toc_b + 60.0 * (toc_b ** 4)) + 0.014 * ((cl - cl_ideal) ** 2)

            cx_f = cl * cos_bi - cd * sin_bi
            ct_f = cl * sin_bi + cd * cos_bi
            q_dyn = 0.5 * rho_w * (w_rel ** 2)
            dT_dr = Z * q_dyn * chord_b * cx_f
            dQ_dr = Z * q_dyn * chord_b * ct_f * r_b_j

            T_rotor = _trapz_jax(dT_dr, r_b_j)
            Q_rotor = _trapz_jax(dQ_dr, r_b_j)

            if duct_on:
                c_duct = duct_len_od * D
                a_shroud = 2.0 * (2.0 * math.pi * R * c_duct)
                v_inf = J_des * n_rps * D
                re_d = max(v_inf * c_duct / nu_w, 5.0e4)
                cf_d = 0.075 / ((math.log10(re_d) - 2.0) ** 2)
                drag_duct = 0.5 * rho_w * (v_inf ** 2) * a_shroud * cf_d * (1.0 + 1.8 * duct_toc)
                t_pos = _softplus(T_rotor, 0.05)
                if not duct_is_pj:
                    tau_noz = 0.34 * max(1.0 - 0.78 * J_des, 0.0)
                    T_duct = tau_noz * t_pos - drag_duct
                else:
                    T_duct = -0.04 * t_pos - drag_duct
                if stator_on:
                    T_duct = T_duct + 0.055 * t_pos
            else:
                T_duct = jnp.array(0.0, dtype=jnp.float64)

            T_total = T_rotor + T_duct
            Q_total = _smooth_max(Q_rotor, 1.0e-3, 20.0)
            P_D_kW = (omega * Q_total) * 1.0e-3

            denom_kt = max(rho_w * (n_rps ** 2) * (D ** 4), 1.0e-12)
            denom_kq = max(rho_w * (n_rps ** 2) * (D ** 5), 1.0e-12)
            K_T = T_total / denom_kt
            K_Q = Q_total / denom_kq
            eta_raw = (J_des * _softplus(K_T, 50.0)) / (2.0 * math.pi * _smooth_max(K_Q, 1.0e-7, 100.0))
            eta_0 = _smooth_clip(eta_raw, 0.0, 0.92, 40.0)

            # 3. Smooth Burrill + Keller + 1xBPF Wake-Pulse Cavitation Objective
            h_top = np.maximum(h_imm - r_b_np, 0.25)
            p_loc = jnp.asarray(p_atm + rho_w * 9.80665 * h_top, dtype=jnp.float64)
            if duct_on and duct_is_pj:
                p_loc = p_loc + 0.16 * 0.5 * rho_w * (V_A ** 2)

            q_rel = _smooth_max(0.5 * rho_w * (w_rel ** 2), 1.0, 10.0)
            sigma_r = _smooth_max((p_loc - p_vap) / q_rel, 1.0e-4, 50.0)
            proj_chord = _smooth_max(chord_b * jnp.cos(phi_b), 1.0e-4 * D, 50.0)
            tau_c = _softplus(dT_dr, 0.02) / (Z * proj_chord * q_rel)
            tau_burrill_lim = 0.30 * jnp.power(sigma_r, 0.72)
            burrill_margin_pct = 100.0 * (tau_burrill_lim - tau_c) / _smooth_max(tau_burrill_lim, 1.0e-6, 100.0)

            ae_a0_act = (Z * _trapz_jax(chord_b, r_b_j)) / (math.pi * R * R)
            ae_a0_kel = ((1.3 + 0.3 * Z) * _softplus(T_rotor, 0.02)) / (p_shaft_minus_pv * (D ** 2)) + 0.12
            keller_margin_pct = 100.0 * (ae_a0_act - ae_a0_kel) / _smooth_max(ae_a0_kel, 1.0e-4, 50.0)

            def_burrill = _softplus((12.0 - burrill_margin_pct[2:-2]) / 100.0, 25.0)
            def_keller = _softplus((5.0 - keller_margin_pct) / 100.0, 25.0)

            # Smooth 1xBPF hull pressure pulse surrogate (skew phase-cancellation reduces 1xBPF harmonic!)
            skew_span_rad = jnp.deg2rad(_smooth_abs(sk_b_deg[-1] - sk_b_deg[0], 0.05))
            k_skew_cancel = jnp.exp(-0.55 * skew_span_rad)
            dp_1bpf_kPa = (
                0.001
                * (rho_w * (n_rps * D) ** 2)
                * (0.045 * _softplus(K_T, 40.0) + 0.11 * wake_harmony_amp * jnp.mean(tau_c))
                * (0.42 + 0.58 * k_skew_cancel)
            )
            cav_penalty = (
                jnp.mean(def_burrill * def_burrill)
                + def_keller * def_keller
                + 0.02 * jnp.mean(tau_c / tau_burrill_lim)
                + 0.004 * dp_1bpf_kPa
            )

            # Smooth conservative lower-bound minimum of burrill_margin_pct[2:-2] via log-sum-exp
            # (`-1/beta * log(sum(exp(-beta * m))) <= min(m)` without optimistic `+ ln(N)/beta` mean shift)
            bm_int = burrill_margin_pct[2:-2]
            beta_bm = 2.5
            min_bm_smooth = -jax.scipy.special.logsumexp(-beta_bm * bm_int) / beta_bm

            # 4. Smooth DNV / ABS Scantling & Root Stress Constraints on `xi_s_j`
            c_od_s = _smooth_max(_eval_law_jax(cmap["chord_over_D"], xi_s_j, full_laws["chord_over_D"]["basis"], full_laws["chord_over_D"]["knots"]), 0.015, 60.0)
            toc_s = _smooth_max(_eval_law_jax(cmap["thickness_over_c"], xi_s_j, full_laws["thickness_over_c"]["basis"], full_laws["thickness_over_c"]["knots"]), 0.008, 80.0)
            foc_s = _eval_law_jax(cmap["camber_over_c"], xi_s_j, full_laws["camber_over_c"]["basis"], full_laws["camber_over_c"]["knots"])
            p_od_s = _smooth_max(_eval_law_jax(cmap["pitch_over_D"], xi_s_j, full_laws["pitch_over_D"]["basis"], full_laws["pitch_over_D"]["knots"]), 0.15, 40.0)
            rk_s = (
                _eval_law_jax(cmap["rake_over_D"], xi_s_j, full_laws["rake_over_D"]["basis"], full_laws["rake_over_D"]["knots"])
                + _eval_law_jax(cmap["tip_rake_over_D"], xi_s_j, full_laws["tip_rake_over_D"]["basis"], full_laws["tip_rake_over_D"]["knots"])
            ) * D
            sk_s_deg = _eval_law_jax(cmap["skew_deg"], xi_s_j, full_laws["skew_deg"]["basis"], full_laws["skew_deg"]["knots"])
            sk_s_rad = jnp.deg2rad(sk_s_deg)

            chord_s = c_od_s * D
            pitch_s = p_od_s * D
            phi_s = jnp.arctan2(pitch_s, 2.0 * math.pi * r_s_j)
            t_max_s = toc_s * chord_s
            t_te_s = _smooth_max(t_te_oc * chord_s, t_te_min, 500.0)

            area_s = c_area * chord_s * t_max_s + 0.35 * chord_s * t_te_s
            w_mod_s = _smooth_max(c_mod * chord_s * (t_max_s ** 2) * (1.0 + 1.4 * (foc_s ** 2)), 1.0e-12, 1.0e6)

            vol_1b = _trapz_jax(area_s, r_s_j)
            mass_1b = rho_m * vol_1b
            x_cg_s = rk_s + r_s_j * sk_s_rad * jnp.tan(phi_s)

            f_cf = rho_m * (omega ** 2) * _trapz_jax(area_s * r_s_j, r_s_j)
            m_cf_root = rho_m * (omega ** 2) * _trapz_jax(area_s * r_s_j * (x_cg_s - x_cg_s[0]), r_s_j)

            T_use = _smooth_max(T_total, 1.0, 1.0)
            Q_use = _smooth_max(Q_total, 1.0, 1.0)
            T_1 = T_use / Z
            FQ_1 = Q_use / max(Z * 0.68 * R, 1.0e-9)
            arm_T = max(0.70 * R - r_h, 0.05 * R)
            arm_Q = max(0.68 * R - r_h, 0.05 * R)
            m_hyd_root = T_1 * arm_T * jnp.cos(phi_s[0]) + FQ_1 * arm_Q * jnp.sin(phi_s[0])

            sigma_root_MPa = (
                (f_cf / _smooth_max(area_s[0], 1.0e-10, 1.0e6))
                + (_smooth_abs(m_cf_root, 1.0e-3) / w_mod_s[0])
                + (_smooth_abs(m_hyd_root, 1.0e-3) / w_mod_s[0])
            ) * 1.0e-6

            tip_sk_abs = _smooth_abs(sk_s_deg[-1], 0.05)

            def _station_rule_jax(xr_t: float, idx_ge: int, load_frac: float, cp_frac: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
                c_loc = _interp_linear_smooth_jax(xr_t, xr_s_np, chord_s)
                t_act = _interp_linear_smooth_jax(xr_t, xr_s_np, t_max_s)
                phi_loc = _interp_linear_smooth_jax(xr_t, xr_s_np, phi_s)
                x_loc = _interp_linear_smooth_jax(xr_t, xr_s_np, x_cg_s)

                r_sub = r_s_j[idx_ge:]
                a_sub = area_s[idx_ge:]
                x_sub = x_cg_s[idx_ge:] - x_loc
                m_cf_loc = _smooth_abs(rho_m * (omega ** 2) * _trapz_jax(a_sub * r_sub * x_sub, r_sub), 1.0e-3)

                lever = max((cp_frac - xr_t) * R, 0.04 * R)
                m_hyd_loc = load_frac * _smooth_abs(T_1 * lever * jnp.cos(phi_loc) + FQ_1 * lever * jnp.sin(phi_loc), 1.0e-3)
                k_sk = 1.0 + 0.0065 * _softplus(tip_sk_abs - 15.0, 5.0) * (1.0 + 0.6 * xr_t)
                t_flr = 0.0032 * D * (1.0 - 0.42 * xr_t)

                # ABS governing factor 1.28 / f_mat >= DNV 1.22 / f_mat
                m_gov = (1.28 / f_mat) * k_sk * m_hyd_loc + m_cf_loc
                t_req_raw = jnp.sqrt(m_gov / _smooth_max(c_mod * c_loc * sigma_allow_Pa, 1.0, 1.0))
                t_req = _smooth_max(t_req_raw, t_flr, 500.0)
                g_val = (t_req - t_act) / t_req
                return g_val, 100.0 * (t_act - t_req) / t_req

            g_dnv_025, margin_025_pct = _station_rule_jax(0.25, idx_ge_025, 0.95, 0.70)
            g_dnv_060, margin_060_pct = _station_rule_jax(0.60, idx_ge_060, 0.52, 0.82)
            g_root_stress = (sigma_root_MPa - sigma_allow_MPa) / max(sigma_allow_MPa, 1.0)

            thrust_signed_rel_err = (T_total - T_target_N) / jnp.maximum(T_target_N, 1.0)
            thrust_abs_rel_err = _smooth_abs(thrust_signed_rel_err, 1.0e-7)

            return {
                "T_total_N": T_total,
                "Q_total_Nm": Q_total,
                "P_D_kW": P_D_kW,
                "K_T": K_T,
                "K_Q": K_Q,
                "ten_K_Q": 10.0 * K_Q,
                "eta_0": eta_0,
                "cavitation_penalty": cav_penalty,
                "dp_1BPF_kPa": dp_1bpf_kPa,
                "min_burrill_margin_pct": min_bm_smooth,
                "c2_unfairness": c2_fair,
                "sigma_root_MPa": sigma_root_MPa,
                "mass_single_blade_kg": mass_1b,
                "ae_a0": ae_a0_act,
                "thrust_signed_rel_err": thrust_signed_rel_err,
                "thrust_abs_rel_err": thrust_abs_rel_err,
                "g_dnv_025": g_dnv_025,
                "g_dnv_060": g_dnv_060,
                "g_root_stress": g_root_stress,
                "margin_025_pct": margin_025_pct,
                "margin_060_pct": margin_060_pct,
            }

        self._default_T_target = T_target_default
        self._jit_eval = jax.jit(_core_physics)
        self._jit_eval_and_jac = jax.jit(
            lambda pv, tt: (_core_physics(pv, tt), jax.jacfwd(lambda p_in: _core_physics(p_in, tt))(pv))
        )

    def evaluate(
        self,
        p_vec: Optional[np.ndarray | jnp.ndarray] = None,
        *,
        T_target_N: Optional[float] = None,
    ) -> Dict[str, float]:
        pv = jnp.asarray(self.base_spec.pack_design_vector() if p_vec is None else p_vec, dtype=jnp.float64)
        tt = jnp.asarray(self._default_T_target if T_target_N is None else float(T_target_N), dtype=jnp.float64)
        res = self._jit_eval(pv, tt)
        return {k: float(v) for k, v in res.items()}

    def evaluate_with_jacobian(
        self,
        p_vec: Optional[np.ndarray | jnp.ndarray] = None,
        *,
        T_target_N: Optional[float] = None,
    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        pv = jnp.asarray(self.base_spec.pack_design_vector() if p_vec is None else p_vec, dtype=jnp.float64)
        tt = jnp.asarray(self._default_T_target if T_target_N is None else float(T_target_N), dtype=jnp.float64)
        vals, jacs = self._jit_eval_and_jac(pv, tt)
        v_out = {k: float(v) for k, v in vals.items()}
        j_out = {k: np.array(g, dtype=np.float64, copy=True) for k, g in jacs.items()}
        return v_out, j_out


def build_maritime_studio_12d_jax_polisher(
    base_nurbs: Any,
    spec: Any,
    cond: Any,
    wake: Any,
    *,
    is_ducted: bool = False,
    free_rpm: bool = False,
) -> Tuple[Callable[[np.ndarray], Dict[str, Any]], Callable[[np.ndarray], Tuple[Dict[str, float], Dict[str, np.ndarray]]]]:
    """Construct a `@jax.jit` (`float64`) physics + analytical-Jacobian oracle over Maritime Studio's 12-D
    `PropellerZeroFailureProblem` decision vector (plus explicit pitch trim `pd_07` as `z[12]`) so `SLSQP`
    polishes `NSGA-II`/`NSGA-III` Pareto designs with exact gradients and exact thrust equality `T == T_req`.
    """
    Z = float(base_nurbs.Z)
    D = float(base_nurbs.D_m)
    R = 0.5 * D
    xh = float(np.clip(base_nurbs.hub_ratio, 0.10, 0.45))
    r_h = xh * R
    span_u = max(1.0 - xh, 1.0e-6)
    u_07 = float(np.clip((0.70 - xh) / span_u, 0.0, 1.0))

    n_st = 21
    xr_np = np.linspace(xh + 0.015 * span_u, 0.985, n_st, dtype=np.float64)
    u_st_np = np.clip((xr_np - xh) / span_u, 0.0, 1.0)
    r_st_np = xr_np * R

    wa_b, wt_b, _ = wake.circumferential_mean()
    wa_st_np = np.interp(xr_np, wake.r_over_R, wa_b)
    wt_st_np = np.interp(xr_np, wake.r_over_R, wt_b)
    wa_disk = float(wake.volumetric_mean_wa())
    wake_amp = float(np.clip(np.max(wa_b) - np.min(wa_b) if len(wa_b) > 1 else 0.22, 0.04, 0.45))

    vs = float(cond.ship_speed_ms)
    rho = float(cond.rho)
    nu = max(float(cond.nu), 1.0e-9)
    t_req = max(float(cond.thrust_req_N), 1.0)
    rpm_base = max(float(base_nurbs.rpm), 10.0)
    p_atm_h = 101_325.0 + rho * 9.80665 * float(getattr(cond, "shaft_immersion_m", 4.5) or 4.5)
    p_vap = 1_750.0

    b_pd = jnp.asarray(base_nurbs.pitch_ctrl, dtype=jnp.float64)
    b_ch = jnp.asarray(base_nurbs.chord_shape_ctrl, dtype=jnp.float64)
    w_ch = jnp.asarray(base_nurbs.chord_weights, dtype=jnp.float64)
    b_toc_d = jnp.asarray(base_nurbs.thickness_over_D_ctrl, dtype=jnp.float64)
    b_cam = jnp.asarray(base_nurbs.camber_f_over_c_ctrl, dtype=jnp.float64)
    rk_deg_base = float(spec.rake_deg)
    allow_trk = bool(spec.allow_tip_rake) and (not is_ducted)

    u_st_j = jnp.asarray(u_st_np, dtype=jnp.float64)
    xr_j = jnp.asarray(xr_np, dtype=jnp.float64)
    r_j = jnp.asarray(r_st_np, dtype=jnp.float64)
    wa_j = jnp.asarray(wa_st_np, dtype=jnp.float64)
    wt_j = jnp.asarray(wt_st_np, dtype=jnp.float64)

    def _tip_cap_jax(uv: jnp.ndarray) -> jnp.ndarray:
        vc = _smooth_clip((uv - 0.52) / 0.48, 0.0, 0.999, 50.0)
        return jnp.sqrt(_smooth_max(1.0 - (vc ** 3) * (2.0 - vc), 1.0e-4, 200.0))

    def _eval_13d(z13: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        # z13 = [x[0..11] (12-D pymoo vector), pd_07 (explicit thrust-trim variable!)]
        ae_a0 = z13[0]
        dpd_root = z13[1]
        dpd_tip = z13[2]
        c_root_sc = z13[3]
        c_pk_sh = z13[4]
        sk_tip = 0.0 if is_ducted else z13[5]
        sk_belly = 0.0 if is_ducted else z13[6]
        tip_rk = z13[7] if allow_trk else jnp.array(0.0, dtype=jnp.float64)
        cam_sc = z13[8]
        r_mid_suc = z13[9]
        r_end_t = z13[10]
        rpm_fac = z13[11] if free_rpm else jnp.array(1.0, dtype=jnp.float64)
        pd_07 = z13[12]

        rpm = rpm_base * rpm_fac
        n_rps = rpm / 60.0
        omega = 2.0 * math.pi * n_rps

        mod_pd = jnp.stack([1.0 + dpd_root, 1.0 + 0.45 * dpd_root, jnp.array(1.0), 1.0 + 0.45 * dpd_tip, 1.0 + dpd_tip])
        p_ctrl = b_pd * mod_pd
        p_raw, _, d2p = eval_clamped_nurbs_1d_jax(p_ctrl, u_st_j, degree=3)
        p_07_raw, _, _ = eval_clamped_nurbs_1d_jax(p_ctrl, jnp.array([u_07], dtype=jnp.float64), degree=3)
        p_sc = pd_07 / _smooth_max(p_07_raw[0], 1.0e-4, 50.0)
        pd_rad = _smooth_clip(p_raw * p_sc, 0.25, 2.40, 30.0)

        c_end_w = 0.25 if is_ducted else 0.15
        mod_ch = jnp.stack([c_root_sc, 0.5 * (1.0 + c_root_sc), 1.0 - 0.35 * c_pk_sh, 1.0 + 0.65 * c_pk_sh, 1.0 + c_end_w * c_pk_sh])
        ch_ctrl = _smooth_max(b_ch * mod_ch, 0.25, 40.0)
        c_gl, _, _ = eval_clamped_nurbs_1d_jax(ch_ctrl, _GL32_U01, degree=3, weights=w_ch)
        if is_ducted:
            c_gl_eff = _smooth_max(c_gl, 0.05, 50.0)
            c_st_raw, _, d2c = eval_clamped_nurbs_1d_jax(ch_ctrl, u_st_j, degree=3, weights=w_ch)
            c_st_eff = _smooth_max(c_st_raw, 0.05, 50.0)
        else:
            c_gl_eff = _smooth_max(c_gl, 0.05, 50.0) * _tip_cap_jax(_GL32_U01)
            c_st_raw, _, d2c = eval_clamped_nurbs_1d_jax(ch_ctrl, u_st_j, degree=3, weights=w_ch)
            c_st_eff = _smooth_max(c_st_raw, 0.05, 50.0) * _tip_cap_jax(u_st_j)
        unit_ae = (2.0 * Z / math.pi) * span_u * jnp.sum(_GL32_W01 * c_gl_eff)
        c_od = c_st_eff * (ae_a0 / _smooth_max(unit_ae, 1.0e-5, 50.0))
        c_m = c_od * D

        t_od, _, d2t = eval_clamped_nurbs_1d_jax(b_toc_d, u_st_j, degree=3)
        toc = _smooth_max(t_od, 0.003, 100.0) / _smooth_max(c_od, 0.02, 50.0)
        foc, _, d2f = eval_clamped_nurbs_1d_jax(b_cam * cam_sc, u_st_j, degree=3)

        if vs < 0.05:
            a0_bp = max(0.25 * math.pi * D * D, 1.0e-6)
            u_bp = math.sqrt(t_req / max(2.0 * rho * a0_bp, 1.0))
            ua = jnp.full_like(xr_j, max(0.55 * u_bp, 0.15))
            ut = _smooth_max(omega * r_j, 0.08 * omega * R, 40.0)
        else:
            ua = _smooth_max(vs * (1.0 - wa_j), 0.08 * vs, 40.0)
            ut = _smooth_max(omega * r_j - vs * wt_j, 0.08 * omega * R, 40.0)
        vr = jnp.hypot(ua, ut)
        beta = jnp.arctan2(ua, ut)

        trk_abs = _smooth_abs(tip_rk, 1.0e-4)
        kappel_ind = 1.0 - 0.80 * _smooth_min(trk_abs, 0.024, 80.0) + 8.0 * (_softplus(trk_abs - 0.024, 80.0) ** 2)
        kappel_wet = 1.0 + 1.7 * trk_abs

        phi_rad = jnp.arctan(pd_rad / (math.pi * xr_j))
        f_exp = _smooth_clip(0.5 * Z * (1.0 - xr_j) / (xr_j * _smooth_max(jnp.sin(beta), 0.06, 40.0)), 0.02, 20.0, 20.0)
        F_pg = (2.0 / math.pi) * jnp.arccos(_smooth_clip(jnp.exp(-f_exp / _smooth_max(kappel_ind, 0.82, 40.0)), 1.0e-5, 0.9999, 50.0))
        if is_ducted:
            F_pg = 0.68 + 0.32 * F_pg

        solidity = Z * c_m / (2.0 * math.pi * r_j)
        cl_alpha = (2.0 * math.pi) / (1.0 + 1.15 * solidity + 0.35 / _smooth_max(F_pg, 0.12, 40.0))
        alpha_0 = -2.05 * foc + 0.28 * solidity * toc
        alpha_geom = phi_rad - beta - alpha_0
        sin_b = _smooth_max(jnp.sin(_smooth_max(0.5 * (phi_rad + beta), 0.06, 40.0)), 0.08, 40.0)
        lam_i = (Z * c_m * cl_alpha) / (8.0 * math.pi * r_j * _smooth_max(F_pg, 0.12, 40.0) * sin_b)
        alpha_eff = alpha_geom / (1.0 + lam_i)
        beta_i = beta + (alpha_geom - alpha_eff) * kappel_ind
        cl = cl_alpha * alpha_eff

        # Shock-free incidence deviation & viscous drag
        alpha_ideal = 0.88 * (-alpha_0)
        d_alpha = alpha_eff - alpha_ideal
        re_c = _smooth_max(vr * c_m / nu, 2.0e4, 1.0e-2)
        cf = 0.075 / ((jnp.log(re_c) / math.log(10.0) - 2.0) ** 2)
        cd_base = 2.0 * cf * (1.0 + 2.0 * toc + 60.0 * (toc ** 4))
        stall_ex = _softplus(_smooth_abs(d_alpha, 1.0e-4) - 0.055, 40.0)
        cd = cd_base * kappel_wet + 0.35 * (d_alpha ** 2) + 2.4 * (stall_ex ** 2)

        vi = vr * jnp.cos(beta_i - beta)
        q_dyn = 0.5 * rho * (vi ** 2) * c_m
        sb_i, cb_i = jnp.sin(beta_i), jnp.cos(beta_i)
        dT = Z * q_dyn * (cl * cb_i - cd * sb_i)
        dQ = Z * r_j * q_dyn * (cl * sb_i + cd * cb_i)

        T_eval = _trapz_jax(dT, r_j)
        Q_eval = _smooth_max(_trapz_jax(dQ, r_j), 1.0e-2, 20.0)
        P_D_kW = (omega * Q_eval) * 1.0e-3

        # Smooth 1xBPF pressure pulse & cavitation + fillet notch index matching PropellerZeroFailureProblem
        sk_rad_tip = jnp.deg2rad(_smooth_abs(sk_tip, 0.05))
        skew_cancel = jnp.exp(-0.52 * sk_rad_tip) * (1.0 - 0.12 * _smooth_abs(sk_belly, 0.01))
        sigma_loc = (p_atm_h - rho * 9.80665 * r_j - p_vap) / _smooth_max(0.5 * rho * (vi ** 2), 10.0, 10.0)
        cp_suct = 0.55 * _smooth_abs(cl, 1.0e-3) + 1.25 * toc + 2.2 * _smooth_abs(d_alpha, 1.0e-4)
        cav_excess = _softplus(cp_suct - 0.85 * sigma_loc, 15.0)
        back_cav_pct = 100.0 * jnp.mean(cav_excess / (0.40 + cav_excess))
        dp_1bpf_kPa = (
            0.001
            * rho
            * ((n_rps * D) ** 2)
            * (0.048 * (T_eval / max(rho * ((rpm_base / 60.0) ** 2) * (D ** 4), 1.0)) + 0.095 * wake_amp * (1.0 + 0.025 * back_cav_pct))
            * (0.38 + 0.62 * skew_cancel)
        )
        kt_fillet = 1.08 + 0.18 / _smooth_max(r_mid_suc, 0.15, 40.0) + 0.06 / _smooth_max(r_end_t, 0.10, 40.0)
        f3_notch = back_cav_pct + 10.0 * _softplus(kt_fillet - 1.12, 40.0)

        fairness = 1.0e-4 * (jnp.mean(d2p * d2p) + jnp.mean(d2c * d2c) + 10.0 * jnp.mean(d2t * d2t) + 10.0 * jnp.mean(d2f * d2f))
        thrust_rel_err = (T_eval - t_req) / t_req
        _ = rk_deg_base
        _ = wa_disk

        return {
            "P_D_kW": P_D_kW,
            "dp_1BPF_kPa": dp_1bpf_kPa,
            "f3_cav_fillet": f3_notch,
            "back_cavitation_pct": back_cav_pct,
            "Kt_fillet": kt_fillet,
            "T_eval_N": T_eval,
            "thrust_signed_rel_err": thrust_rel_err,
            "fairness_energy": fairness,
        }

    jit_val = jax.jit(_eval_13d)
    jit_val_jac = jax.jit(lambda z: (_eval_13d(z), jax.jacfwd(_eval_13d)(z)))

    def eval_fn(z13_np: np.ndarray) -> Dict[str, float]:
        r = jit_val(jnp.asarray(z13_np, dtype=jnp.float64))
        return {k: float(v) for k, v in r.items()}

    def eval_jac_fn(z13_np: np.ndarray) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
        v, g = jit_val_jac(jnp.asarray(z13_np, dtype=jnp.float64))
        return {k: float(val) for k, val in v.items()}, {k: np.array(gr, dtype=np.float64, copy=True) for k, gr in g.items()}

    return eval_fn, eval_jac_fn
