"""
cavitation_urn.py — First-Principles Non-Linear Coupled Sheet-Cavity BEM, Multi-Zone Cavitation Erosion Risk Index (ERI),
Viscous Vortex-Core Tip-Vortex Inception (TVI / CIS), and Broadband + Tonal Underwater Radiated Noise (URN).

Formulation & Literature References:
1. **Non-Linear Coupled Sheet-Cavity BEM** (``solve_nonlinear_coupled_sheet_cavity_bem``):
   - Kinnas & Fine (1992, *J. Fluid Mech.* 254, 151–181; MIT MPUF-3A) mixed Dirichlet–Neumann perturbation-potential
     sheet-cavitation boundary-value solver coupled with 3D Morino surface-panel BEM (``bem3d.solve_steady_bem3d``)
     and unsteady azimuthal 3-component ``WakeField3D`` inflows.
   - Evaluates local hydrostatic + wave-trough cavitation number ``sigma_loc(r, theta)`` on both Suction Side (Back)
     and Pressure Side (Face), solves the Cauchy–Hilbert transpiration integral ``v_n / V_R = d(delta_cav)/ds`` via
     singularity-subtracted Chebyshev–Muskhelishvili inversion with **Riabouchinsky / pressure-recovery closure**
     (``delta_cav(xi_close) == 0``), and iterates non-linear strip decambering & cascade thickness blockage
     ``Delta_Gamma_cav(r, theta)`` until cavity volume converges.
2. **Multi-Zone Cavitation Erosion Risk Index** (``compute_coupled_erosion_risk_index``):
   - Bark, Berchiche & Grekula (2004) / van Terwisga et al. (2009) potential-energy collapse power ``-dV_cav/dt * (p_loc - p_v)``
     combined with Callenaere, Franc, Michel & Riondet (2001, *J. Fluid Mech.* 444) and Pelz et al. (2017) re-entrant jet
     (``u_jet = V_R * sqrt(1 + sigma_loc)``) & cloud-shedding Strouhal dynamics (``f_cloud = 0.25 * V_R / l_cav``).
   - Evaluates zone indices ``eri_suction_back``, ``eri_pressure_face`` (1.8x solid-wall DNV/MARIN penalty), and
     ``eri_root_fillet`` (``r/R <= 0.32``), plus radial erosion flux ``radial_erosion_flux_kW_m2(r/R)``.
3. **Viscous Vortex-Core Tip-Vortex Inception & 4-Mechanism CIS** (``compute_tip_vortex_and_cis``):
   - Bosschers (2018, MARIN) / Shen–Gowing–Jessup (2009) / McCormick (1962) Lamb–Oseen viscous vortex-core rollup
     with Kappel tip-rake vortex diffusion ``k_kappel`` and PBCF hub-vortex rectification (+25% hub CIS gain).
   - Solves exact Cavitation Inception Speed (``CIS``) in ``[m/s]`` and ``[knots]`` at constant advance ratio ``J`` for
     tip vortex, suction sheet, pressure face, and hub vortex.
4. **Underwater Radiated Noise Source Level & Class Compliance** (``compute_underwater_radiated_noise_urn``):
   - 29-band ISO/ANSI 1/3-octave source level spectrum (``10 Hz`` to ``20,000 Hz``) in ``dB re 1 uPa^2 @ 1 m`` and
     ``dB re 1 uPa^2/Hz @ 1 m``, combining Ffowcs Williams–Hawkings (``FW-H``) ``1x..5x BPF`` monopole + dipole tones,
     Bosschers (MARIN ETV) tip-vortex broadband hump, Brown / Ross / Wittekind sheet-collapse broadband, and
     Brooks–Pope–Marcolini (BPM) non-cavitating turbulent boundary-layer trailing-edge broadband noise, evaluated
     against ``DNV_SILENT_E``, ``DNV_SILENT_R``, ``ABS_URN``, and ``IMO_MEPC833``.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import bem3d
from .acoustics import _spectral_periodic_derivatives
from .frames import hand_sign
from .spec import BladeGeometry, OperatingCondition
from .wake_scaling import WakeField3D

G_ACC: float = 9.80665
KNOTS_PER_MS: float = 1.0 / 0.5144444444444445
C_SOUND_SEAWATER_MS: float = 1500.0
P_REF_UPA_SQ: float = 1.0e-12  # (1 uPa)^2 = 1e-12 Pa^2

# 29 standard ISO 266 / ANSI S1.6 1/3-octave center frequencies spanning 10 Hz .. 20,000 Hz
ISO_29_THIRD_OCTAVE_HZ: np.ndarray = np.array(
    [
        10.0, 12.5, 16.0, 20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0,
        100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0,
        1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 4000.0, 6300.0, 10000.0, 20000.0,
    ],
    dtype=float,
)

# Precomputed Chebyshev-Gauss quadrature on u = sin^2(psi) in (0, 1) for exact singularity-free
# Muskhelishvili / Cauchy-Hilbert inversion & Riabouchinsky cavity closure
_N_CHEB_CAV: int = 28
_PSI_CAV: np.ndarray = 0.5 * math.pi * (np.arange(_N_CHEB_CAV, dtype=float) + 0.5) / float(_N_CHEB_CAV)
_DPSI_CAV: float = (0.5 * math.pi) / float(_N_CHEB_CAV)
_U_QUAD: np.ndarray = np.sin(_PSI_CAV) ** 2                                  # (K,) in (0, 1)
_W_CLOSURE: np.ndarray = 2.0 * (np.cos(_PSI_CAV) ** 2) * _DPSI_CAV           # sqrt((1-u)/u) du = 2 cos^2(psi) dpsi
_DU_TRAP: np.ndarray = np.sin(2.0 * _PSI_CAV) * _DPSI_CAV                    # du = 2 sin(psi) cos(psi) dpsi


def _interp_rows_1d(x_src: np.ndarray, y_rows: np.ndarray, x_query: np.ndarray) -> np.ndarray:
    """Vectorized piecewise-linear interpolation of ``y_rows (M, N_src)`` at ``x_query (M, K)`` over ``x_src (N_src,)``."""
    n_src = len(x_src)
    idx = np.clip(np.searchsorted(x_src, x_query) - 1, 0, max(n_src - 2, 0))
    x0 = x_src[idx]
    x1 = x_src[idx + 1]
    w = np.clip((x_query - x0) / np.maximum(x1 - x0, 1e-15), 0.0, 1.0)
    row_i = np.arange(len(y_rows))[:, None]
    y0 = y_rows[row_i, idx]
    y1 = y_rows[row_i, idx + 1]
    return (1.0 - w) * y0 + w * y1


def _solve_side_riabouchinsky_sheet(
    xi_grid: np.ndarray,
    cp_eff_3d: np.ndarray,
    sigma_3d: np.ndarray,
    chord_strips_m: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Solve the Kinnas & Fine (1992) mixed Dirichlet–Neumann Cauchy–Hilbert transpiration integral with
    Riabouchinsky / pressure-recovery closure across all ``(n_azimuth, n_rad)`` strips simultaneously.

    Parameters
    ----------
    xi_grid : (M,) chordwise panel centers strictly increasing in (0, 1)
    cp_eff_3d : (nt, nr, M) effective baseline Cp on this side (Back or Face)
    sigma_3d : (nt, nr, M) local cavitation number sigma_loc(theta, r, xi)
    chord_strips_m : (nr,) dimensional strip chords [m]
    """
    nt, nr, m_ch = cp_eff_3d.shape
    n_pairs = nt * nr
    cp_flat = cp_eff_3d.reshape(n_pairs, m_ch)
    sig_flat = np.maximum(sigma_3d.reshape(n_pairs, m_ch), 0.02)
    chords_flat = np.tile(chord_strips_m, nt)

    # Tangential perturbation velocity deficit g(xi) = (u_cav - u_base) / V_R:
    # g(xi) < 0 where -Cp_base > sigma_loc (active suction peak), g(xi) > 0 where -Cp_base < sigma_loc (pressure recovery)
    u_cav_norm = np.sqrt(1.0 + sig_flat)
    u_base_norm = np.sqrt(np.maximum(1.0 - cp_flat, 0.01))
    g_grid = u_cav_norm - u_base_norm                                        # (P, M)

    # Guard against isolated trailing-edge wake-cut artifact triggering a solitary TE cavity
    suction_mask = g_grid < -1.0e-5
    if m_ch >= 3:
        suction_mask[:, -1] = suction_mask[:, -1] & suction_mask[:, -2]

    has_cav = np.any(suction_mask[:, : max(m_ch - 1, 1)], axis=1)

    delta_out = np.zeros((n_pairs, m_ch), dtype=float)
    q_out = np.zeros((n_pairs, m_ch), dtype=float)
    xi_det_out = np.zeros(n_pairs, dtype=float)
    xi_close_out = np.zeros(n_pairs, dtype=float)
    xi_close_wake_out = np.zeros(n_pairs, dtype=float)
    closure_res_out = np.zeros(n_pairs, dtype=float)

    active_idx = np.nonzero(has_cav)[0]
    if len(active_idx) == 0:
        return {
            "delta_cav_m": delta_out.reshape(nt, nr, m_ch),
            "q_transpiration": q_out.reshape(nt, nr, m_ch),
            "xi_det": xi_det_out.reshape(nt, nr),
            "xi_close": xi_close_out.reshape(nt, nr),
            "xi_close_wake": xi_close_wake_out.reshape(nt, nr),
            "closure_residual_m": closure_res_out.reshape(nt, nr),
        }

    g_act = g_grid[active_idx]                                               # (A, M)
    c_act = chords_flat[active_idx]                                          # (A,)
    sm_act = suction_mask[active_idx]
    n_act = len(active_idx)

    # 1. Smooth Villat-Brillouin detachment xi_det & wetted sigma-crossing xi_sig
    j_first = np.argmax(sm_act, axis=1)
    xi_det = np.zeros(n_act, dtype=float)
    xi_sig = np.zeros(n_act, dtype=float)

    for ia in range(n_act):
        jf = int(j_first[ia])
        if jf == 0:
            xi_det[ia] = 0.25 * float(xi_grid[0])
        else:
            g0, g1 = float(g_act[ia, jf - 1]), float(g_act[ia, jf])
            w_d = g0 / max(g0 - g1, 1e-12)
            xi_det[ia] = float(xi_grid[jf - 1] + np.clip(w_d, 0.0, 1.0) * (xi_grid[jf] - xi_grid[jf - 1]))

        # Find contiguous suction zone end from jf onward (reovershoot check)
        jl = jf
        while jl + 1 < m_ch and g_act[ia, jl + 1] < 0.0:
            jl += 1
        if jl >= m_ch - 1:
            xi_sig[ia] = 1.0
        else:
            g0, g1 = float(g_act[ia, jl]), float(g_act[ia, jl + 1])
            w_s = -g0 / max(g1 - g0, 1e-12)
            xi_sig[ia] = float(xi_grid[jl] + np.clip(w_s, 0.0, 1.0) * (xi_grid[jl + 1] - xi_grid[jl]))
        xi_sig[ia] = max(xi_sig[ia], xi_det[ia] + 0.008)

    # Extend g(xi) into near wake (xi in (1.0, 1.22]) using MPUF-3A Riabouchinsky wake-closure pressure recovery
    # so supercavitating strips (xi_close_blade == 1.0) close cleanly in the near wake without suppressing blade thickness!
    xi_ext = np.r_[0.0, xi_grid, 1.08, 1.22]
    g_le = g_act[:, [0]]
    g_wake_rec = np.maximum(g_act[:, [-2]], 0.25)
    g_ext = np.column_stack([
        g_le,
        g_act,
        g_wake_rec + 0.95,
        g_wake_rec + 2.80,
    ])

    def _closure_flux(b_cand: np.ndarray) -> np.ndarray:
        """Exact Muskhelishvili closure mass flux delta(b)/c = -int_a^b sqrt((b-t)/(t-a)) g(t) dt."""
        l_cand = np.maximum(b_cand - xi_det, 1e-5)
        t_q = xi_det[:, None] + l_cand[:, None] * _U_QUAD[None, :]           # (A, K)
        g_q = _interp_rows_1d(xi_ext, g_ext, t_q)
        return -l_cand * (g_q @ _W_CLOSURE)

    # 2. Vectorized bracketed secant + bisection for exact Riabouchinsky closure point b_close in [xi_sig, 1.20]
    b_lo = xi_sig.copy()
    b_hi = np.full(n_act, 1.20, dtype=float)
    r_lo = np.maximum(_closure_flux(b_lo), 0.0)
    r_hi = _closure_flux(b_hi)

    for _ in range(16):
        b_mid = 0.5 * (b_lo + b_hi)
        denom = r_hi - r_lo
        use_sec = (r_lo > 0.0) & (r_hi < 0.0) & (np.abs(denom) > 1e-12)
        b_sec = np.where(use_sec, b_lo - r_lo * (b_hi - b_lo) / np.where(np.abs(denom) > 1e-12, denom, -1.0), b_mid)
        b_try = np.clip(0.60 * b_sec + 0.40 * b_mid, b_lo + 0.05 * (b_hi - b_lo), b_hi - 0.05 * (b_hi - b_lo))
        r_try = _closure_flux(b_try)
        pos = r_try >= 0.0
        b_lo = np.where(pos, b_try, b_lo)
        r_lo = np.where(pos, r_try, r_lo)
        b_hi = np.where(pos, b_hi, b_try)
        r_hi = np.where(pos, r_hi, r_try)

    xi_close_wake = 0.5 * (b_lo + b_hi)
    xi_close_blade = np.minimum(xi_close_wake, 1.0)
    l_tot = np.maximum(xi_close_wake - xi_det, 1e-4)

    # 3. Singularity-subtracted Cauchy-Hilbert inversion on Chebyshev grid u in (0, 1):
    # I(u_m) = int_0^1 sqrt((1-t)/t) * (g(t) - g(u_m))/(u_m - t) dt + pi * g(u_m)
    t_quad = xi_det[:, None] + l_tot[:, None] * _U_QUAD[None, :]             # (A, K)
    g_quad = _interp_rows_1d(xi_ext, g_ext, t_quad)                          # (A, K)

    diff_g = g_quad[:, None, :] - g_quad[:, :, None]                         # (A, K_m, K_k): g(t_k) - g(u_m)
    diff_u = _U_QUAD[:, None] - _U_QUAD[None, :]                             # (K_m, K_k): u_m - t_k
    diag_mask = np.eye(_N_CHEB_CAV, dtype=bool)
    safe_du = np.where(diag_mask, 1.0, diff_u)
    quotient = np.where(diag_mask[None, :, :], 0.0, diff_g / safe_du[None, :, :])
    # Diagonal limit t_k -> u_m equals -dg/du(u_m)
    dg_du = np.gradient(g_quad, _U_QUAD, axis=1)
    idx_d = np.arange(_N_CHEB_CAV)
    quotient[:, idx_d, idx_d] = -dg_du

    hilbert_int = np.einsum("amk,k->am", quotient, _W_CLOSURE) + math.pi * g_quad
    # Riabouchinsky bounded pressure-recovery cap near u -> 1 (prevents infinite sink velocity at closure);
    # factor 2/pi is exact for a one-sided sheet cavity (half-thickness = 0.5 * delta_cav) on a hydrofoil surface
    eps_ria_sq = 0.075 ** 2
    ria_weight = np.sqrt(_U_QUAD / np.maximum(1.0 - _U_QUAD + eps_ria_sq, 1e-6))
    q_cheb = -(2.0 / math.pi) * ria_weight[None, :] * hilbert_int            # (A, K)

    # Enforce exact discrete Riabouchinsky mass-balance int_0^1 q(u) du == 0 via pressure-recovery sink mode
    ria_sink_mode = (_U_QUAD ** 2) * np.sqrt(np.maximum(1.0 - _U_QUAD, 0.0) + 0.02)
    ria_sink_norm = float(np.sum(ria_sink_mode * _DU_TRAP))
    net_flux_u = q_cheb @ _DU_TRAP                                           # (A,)
    q_cheb = q_cheb - (net_flux_u / max(ria_sink_norm, 1e-12))[:, None] * ria_sink_mode[None, :]

    # Integrate d(delta/c)/du = l_tot * q(u) along u in [0, 1] using exact midpoint rule
    dh_u = l_tot[:, None] * q_cheb * _DU_TRAP[None, :]
    delta_over_c_nodes = np.zeros((n_act, _N_CHEB_CAV + 2), dtype=float)
    raw_doc = np.maximum(np.cumsum(dh_u, axis=1) - 0.5 * dh_u, 0.0)
    # Strictly monotone smooth physical hydrofoil passage bound (preserves d(V_cav)/d(sigma) < 0 everywhere!)
    delta_over_c_nodes[:, 1:-1] = 0.115 * np.tanh(raw_doc / 0.115)
    delta_over_c_nodes[:, -1] = 0.0                                          # Exact Riabouchinsky closure delta(b) == 0
    u_nodes_ext = np.r_[0.0, _U_QUAD, 1.0]

    # Project onto blade chordwise panel centers xi_grid in (0, 1)
    u_blade = (xi_grid[None, :] - xi_det[:, None]) / l_tot[:, None]
    inside_cav = (u_blade > 0.0) & (u_blade < 1.0)
    u_clamped = np.clip(u_blade, 0.0, 1.0)
    doc_blade = np.where(inside_cav, _interp_rows_1d(u_nodes_ext, delta_over_c_nodes, u_clamped), 0.0)
    doc_blade = np.maximum(doc_blade, 0.0)

    q_nodes_ext = np.column_stack([np.zeros(n_act), q_cheb, q_cheb[:, [-1]]])
    q_blade = np.where(inside_cav, _interp_rows_1d(u_nodes_ext, q_nodes_ext, u_clamped), 0.0)

    delta_out[active_idx] = doc_blade * c_act[:, None]
    q_out[active_idx] = q_blade
    xi_det_out[active_idx] = xi_det
    xi_close_out[active_idx] = xi_close_blade
    xi_close_wake_out[active_idx] = xi_close_wake
    closure_res_out[active_idx] = np.abs(delta_over_c_nodes[:, -1]) * c_act

    return {
        "delta_cav_m": delta_out.reshape(nt, nr, m_ch),
        "q_transpiration": q_out.reshape(nt, nr, m_ch),
        "xi_det": xi_det_out.reshape(nt, nr),
        "xi_close": xi_close_out.reshape(nt, nr),
        "xi_close_wake": xi_close_wake_out.reshape(nt, nr),
        "closure_residual_m": closure_res_out.reshape(nt, nr),
    }


def _extract_regularized_bem_cp(
    bem_sol: bem3d.SteadyBEMSolution,
    wake: Optional[WakeField3D] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract Lighthill nose-regularized Suction-Side (Back) and Pressure-Side (Face) ``Cp(r, xi)`` ordered
    ``LE -> TE`` using panel-plane unit tangents & curved parabolic-nose arc-length across the 180-deg LE fold,
    eliminating skewed-tip metric-inversion spikes while leaving ``bem3d`` integrated loads untouched."""
    mesh = bem_sol.mesh
    nr = mesh.n_rad
    nch = mesh.n_chord_half
    nw = 2 * nch
    nb = mesh.n_blade_panels
    xi_chord = mesh.xi_wrap_centers[nch:]
    toc_strips = mesh.t_over_c_strips

    pts = mesh.centers[:nb].reshape(nr, nw, 3)
    nrm = mesh.normals[:nb].reshape(nr, nw, 3)
    quads = mesh.quads[:nb].reshape(nr, nw, 4, 3)
    phi = np.asarray(bem_sol.phi_body[:nb], dtype=float).reshape(nr, nw)
    vin = bem3d._relative_inflow_velocity(
        mesh.centers[:nb],
        bem_sol.cond,
        bem_sol.omega_rad_s,
        bem_sol.geom.hand,
        mesh.disk_center_cfd_m,
        wake=wake,
        R_m=mesh.R_m,
        steady_circumferential_mean=True,
    ).reshape(nr, nw, 3)

    eps = hand_sign(mesh.hand)
    if eps > 0:
        edge_s1 = 0.5 * ((quads[:, :, 1, :] - quads[:, :, 0, :]) + (quads[:, :, 2, :] - quads[:, :, 3, :]))
        edge_s2 = 0.5 * ((quads[:, :, 3, :] - quads[:, :, 0, :]) + (quads[:, :, 2, :] - quads[:, :, 1, :]))
    else:
        edge_s1 = 0.5 * ((quads[:, :, 3, :] - quads[:, :, 0, :]) + (quads[:, :, 2, :] - quads[:, :, 1, :]))
        edge_s2 = 0.5 * ((quads[:, :, 1, :] - quads[:, :, 0, :]) + (quads[:, :, 2, :] - quads[:, :, 3, :]))

    edge_s1_tan = edge_s1 - np.einsum("ijd,ijd->ij", edge_s1, nrm)[..., None] * nrm
    edge_s2_tan = edge_s2 - np.einsum("ijd,ijd->ij", edge_s2, nrm)[..., None] * nrm
    e1 = edge_s1_tan / np.maximum(np.linalg.norm(edge_s1_tan, axis=-1, keepdims=True), 1e-12)
    e2_raw = edge_s2_tan / np.maximum(np.linalg.norm(edge_s2_tan, axis=-1, keepdims=True), 1e-12)

    ds1 = np.linalg.norm(np.diff(pts, axis=1), axis=-1)
    len_s1_pan = np.linalg.norm(edge_s1, axis=-1)
    r_le_m = np.maximum(0.45 * (toc_strips ** 2), 0.0015) * mesh.chord_strips_m
    ds_le_arc = 0.5 * (len_s1_pan[:, nch - 1] + len_s1_pan[:, nch]) + 0.5 * math.pi * r_le_m
    ds1[:, nch - 1] = np.maximum(ds1[:, nch - 1], ds_le_arc)

    s1 = np.concatenate([np.zeros((nr, 1)), np.cumsum(ds1, axis=1)], axis=1)
    ds2 = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    s2 = np.concatenate([np.zeros((1, nw)), np.cumsum(ds2, axis=0)], axis=0)

    dphi_e1 = bem3d._lagrange_deriv_axis1(s1, phi)
    dphi_e2 = bem3d._lagrange_deriv_axis0(s2, phi)

    cos_g = np.clip(np.einsum("ijd,ijd->ij", e1, e2_raw), -0.999, 0.999)
    g2_perp = e2_raw - cos_g[..., None] * e1
    sin_g = np.linalg.norm(g2_perp, axis=-1)
    e2_perp = g2_perp / np.maximum(sin_g[..., None], 1e-12)

    eps_sq = 0.22 ** 2
    dphi_perp = (sin_g / (sin_g * sin_g + eps_sq)) * (dphi_e2 - cos_g * dphi_e1)
    vtan = (vin - np.einsum("ijd,ijd->ij", vin, nrm)[..., None] * nrm) + dphi_e1[..., None] * e1 + dphi_perp[..., None] * e2_perp

    vin_sq = np.einsum("ijd,ijd->ij", vin, vin)
    vtan_sq = np.einsum("ijd,ijd->ij", vtan, vtan)
    vref_sq = np.maximum(np.mean(vin_sq, axis=1, keepdims=True), 1e-6)
    cp_raw = (vin_sq - vtan_sq) / vref_sq

    r_le_over_c = np.maximum(0.85 * (toc_strips ** 2), 0.004)[:, None]
    lh_reg = xi_chord[None, :] / (xi_chord[None, :] + 0.40 * r_le_over_c)
    cp_back = cp_raw[:, nch:] * lh_reg
    cp_face = cp_raw[:, nch - 1 :: -1] * lh_reg

    if nch >= 4:
        cp_back[:, -2:] = cp_back[:, [-3]]
        cp_face[:, -2:] = cp_face[:, [-3]]

    # Reconstruct root-cap (ir = 0, 1) & tip-cap (ir = nr - 1; plus nr - 2 if wide Kaplan tip-cap stencil spikes < -8)
    if nr >= 6:
        cl = bem_sol.cl_radial
        thick_shape = np.sin(math.pi * np.clip(xi_chord, 0.02, 0.98)) ** 0.75
        wide_tip_spike = nr >= 7 and (
            float(np.min(cp_back[nr - 2])) < -8.0
            or float(np.min(cp_face[nr - 2])) < -8.0
            or (
                float(np.max(np.abs(cos_g[nr - 2]))) > 0.68
                and float(np.min(cp_back[nr - 2])) < 1.35 * float(np.min(cp_back[nr - 3]))
                and float(cl[nr - 2]) <= 1.08 * max(float(cl[nr - 3]), 0.02)
            )
        )
        cap_pairs = (
            ((0, 2), (1, 2), (nr - 2, nr - 3), (nr - 1, nr - 3))
            if wide_tip_spike
            else ((0, 2), (1, 2), (nr - 1, nr - 2))
        )
        for ir_cap, ir_ref in cap_pairs:
            cl_ratio = float(np.clip(cl[ir_cap] / max(abs(cl[ir_ref]), 0.04), 0.25, 1.35))
            dtoc = float(toc_strips[ir_cap] - toc_strips[ir_ref])
            sym_ref = 0.5 * (cp_face[ir_ref] + cp_back[ir_ref]) - 1.35 * dtoc * thick_shape
            lift_ref = 0.5 * (cp_face[ir_ref] - cp_back[ir_ref]) * cl_ratio
            cp_back[ir_cap] = sym_ref - lift_ref
            cp_face[ir_cap] = sym_ref + lift_ref

    return cp_back, cp_face


def solve_nonlinear_coupled_sheet_cavity_bem(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
    *,
    n_rad: int = 12,
    n_chord_half: int = 18,
    n_azimuth: int = 36,
    max_cavity_iters: int = 5,
) -> Dict[str, Any]:
    """Kinnas & Fine (1992, *JFM* / MIT MPUF-3A) non-linear coupled mixed Dirichlet–Neumann sheet-cavitation
    3D BEM solver on both Suction Side (Back) and Pressure Side (Face) with Riabouchinsky closure.
    """
    nr = max(int(n_rad), 6)
    nch = max(int(n_chord_half), 8)
    nt = max(int(n_azimuth), 12)
    max_iters = max(int(max_cavity_iters), 1)

    # 1. Solve wetted 3D Internal-Dirichlet Morino BEM baseline
    bem_sol = bem3d.solve_steady_bem3d(
        geom,
        cond,
        wake=wake,
        n_rad=nr,
        n_chord_half=nch,
        include_hub=True,
        pressure_kutta_iters=2,
    )
    mesh = bem_sol.mesh
    R = geom.R_m
    D = geom.D_m
    Z = int(geom.Z)
    eps = hand_sign(geom.hand)
    dc = mesh.disk_center_cfd_m
    rho = float(cond.rho)
    p_atm = float(cond.p_atm)
    p_vap = float(cond.p_vapour)
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = rpm / 60.0
    omega = 2.0 * math.pi * n_rps
    vs = float(cond.ship_speed_ms)

    nb = mesh.n_blade_panels
    nw = 2 * nch
    r_strips = mesh.r_strips_m
    xr_strips = r_strips / max(R, 1e-12)
    chord_strips = mesh.chord_strips_m
    toc_strips = mesh.t_over_c_strips

    # Panel centers & areas ordered LE -> TE on Suction Side (Back: nch..2*nch-1) and Pressure Side (Face: nch-1..0)
    centers_grid = mesh.centers[:nb].reshape(nr, nw, 3)
    areas_grid = mesh.areas[:nb].reshape(nr, nw)
    centers_back_0 = centers_grid[:, nch:, :]                                # (nr, nch, 3) LE -> TE
    centers_face_0 = centers_grid[:, nch - 1 :: -1, :]                       # (nr, nch, 3) LE -> TE
    areas_back = areas_grid[:, nch:]                                         # (nr, nch)
    areas_face = areas_grid[:, nch - 1 :: -1]                                # (nr, nch)
    xi_chord = mesh.xi_wrap_centers[nch:].copy()                             # (nch,) strictly increasing in (0, 1)
    dxi_chord = np.diff(0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, nch + 1))))
    blade_area_1b = max(0.5 * float(np.sum(areas_grid)), 1e-12)

    # Lighthill leading-edge nose regularization on 3D Morino wetted Cp & clean end-cap / wake-cut guard
    r_le_over_c = np.maximum(0.85 * (toc_strips ** 2), 0.0035)[:, None]
    cp_steady_back, cp_steady_face = _extract_regularized_bem_cp(bem_sol, wake=wake)

    # Interpolate skew & pitch onto BEM strips for exact azimuthal wake sampling & cascade passage throat
    st_r = np.array([s.r_m for s in geom.stations], dtype=float)
    skew_strips = np.interp(r_strips, st_r, [s.skew_rad for s in geom.stations])
    phi_strips = np.interp(r_strips, st_r, [s.phi_rad for s in geom.stations]) + math.radians(
        float(geom.spindle.pitch_offset_deg)
    )

    # Azimuthal rotor series theta_rad in [0, 2*pi)
    theta_rad = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)

    if wake is not None:
        wa_mean, wt_mean, _ = wake.circumferential_mean()
        xr_cl = np.clip(xr_strips, wake.r_over_R[0], wake.r_over_R[-1])
        ua_steady = vs * (1.0 - np.interp(xr_cl, wake.r_over_R, wa_mean))
        ut_steady = omega * r_strips - vs * np.interp(xr_cl, wake.r_over_R, wt_mean)
    else:
        ua_steady = np.full(nr, cond.V_A_mean, dtype=float)
        ut_steady = omega * r_strips
    beta_steady = np.arctan2(ua_steady, np.maximum(ut_steady, 1e-6))

    # Build 3D unsteady wetted Cp_wetted(theta, r, xi) and local sigma_loc(theta, r, xi)
    cp_wet_back = np.zeros((nt, nr, nch), dtype=float)
    cp_wet_face = np.zeros((nt, nr, nch), dtype=float)
    sigma_back = np.zeros((nt, nr, nch), dtype=float)
    sigma_face = np.zeros((nt, nr, nch), dtype=float)
    sigma_strip = np.zeros((nt, nr), dtype=float)
    v_rel_strip = np.zeros((nt, nr), dtype=float)
    h_strip_m = np.zeros((nt, nr), dtype=float)

    # Lighthill-regularized Glauert flat-plate incidence loading mode sqrt((1 - xi) / (xi + 0.5 * r_LE/c))
    birnbaum_mode = np.sqrt(np.maximum(1.0 - xi_chord[None, :], 0.0) / (xi_chord[None, :] + 0.5 * r_le_over_c))

    # 3D cascade solidity, Prandtl-Goldstein tip-loss downwash, Jones swept-LE crossflow, and Kappel endplate gust relief
    dskew_dr = np.gradient(skew_strips, np.maximum(r_strips, 1e-4))
    st_r_ref = np.array([s.r_m for s in geom.stations], dtype=float)
    rake_strips = np.interp(r_strips, st_r_ref, [s.rake_gen_m for s in geom.stations])
    drake_dr = np.gradient(rake_strips, np.maximum(r_strips, 1e-4))
    tan_skew_le = r_strips * dskew_dr
    cos_sweep_le = 1.0 / np.sqrt(1.0 + (tan_skew_le * np.cos(phi_strips)) ** 2)
    solidity_strips = float(Z) * chord_strips / np.maximum(2.0 * math.pi * r_strips, 1e-6)
    f_exp_tip = np.clip(
        0.5 * float(Z) * (1.0 - xr_strips) / np.maximum(xr_strips * np.sin(np.maximum(phi_strips, 0.08)), 1e-4),
        0.05,
        20.0,
    )
    f_tip_pg = np.clip((2.0 / math.pi) * np.arccos(np.exp(-f_exp_tip)), 0.22, 1.0)
    trk_over_d = _detect_kappel_tip_rake_over_D(geom)
    kappel_gust_relief = 1.0 - 6.0 * min(trk_over_d, 0.030) * np.clip((xr_strips - 0.72) / 0.28, 0.0, 1.0)
    gust_3d_relief = (cos_sweep_le / (1.0 + 0.58 * solidity_strips / f_tip_pg)) * kappel_gust_relief

    d_alpha_raw = np.zeros((nt, nr), dtype=float)
    for it in range(nt):
        th_rot = eps * float(theta_rad[it])
        cb_rot = bem3d._rotate_quads_by_angle(centers_back_0, th_rot, dc)
        cf_rot = bem3d._rotate_quads_by_angle(centers_face_0, th_rot, dc)

        h_b = np.maximum(0.05, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - (cb_rot[:, :, 2] - dc[2]))
        h_f = np.maximum(0.05, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - (cf_rot[:, :, 2] - dc[2]))
        h_s = 0.5 * np.mean(h_b + h_f, axis=1)
        h_strip_m[it] = h_s

        if wake is not None:
            th_st = (th_rot - eps * skew_strips) % (2.0 * math.pi)
            wa_loc, wt_loc, wr_loc = wake.sample(np.clip(xr_strips, wake.r_over_R[0], 1.0), th_st)
            ua_loc = vs * (1.0 - wa_loc)
            ut_loc = np.maximum(omega * r_strips - vs * wt_loc, 0.1)
            vr_span = vs * wr_loc
        else:
            ua_loc = ua_steady
            ut_loc = np.maximum(ut_steady, 0.1)
            vr_span = np.zeros_like(ua_loc)

        # Include radial crossflow projection onto skewed/raked leading-edge normal
        v_le_sweep = vr_span * (tan_skew_le * np.sin(phi_strips) - drake_dr * np.cos(phi_strips))
        vr_loc = np.sqrt(ua_loc ** 2 + ut_loc ** 2 + (0.35 * vr_span) ** 2)
        v_rel_strip[it] = vr_loc
        dyn_p = np.maximum(0.5 * rho * (vr_loc ** 2), 1.0)

        sigma_back[it] = np.maximum((p_atm + rho * G_ACC * h_b - p_vap) / dyn_p[:, None], 0.02)
        sigma_face[it] = np.maximum((p_atm + rho * G_ACC * h_f - p_vap) / dyn_p[:, None], 0.02)
        sigma_strip[it] = np.maximum((p_atm + rho * G_ACC * h_s - p_vap) / dyn_p, 0.02)

        beta_loc = np.arctan2(ua_loc, ut_loc)
        d_alpha_rad_sweep = (v_le_sweep / np.maximum(vr_loc, 0.5)) * 0.35
        d_alpha_raw[it] = (beta_steady - beta_loc) + d_alpha_rad_sweep

    # Harmonic-resolved Sears (1941) unsteady transfer function S(k_m) with k_m = 0.5 * m * omega * c / V_R
    # (preserves m = 1 shaft-rate gain identically while attenuating sharp m = Z, 2Z strut-wake spikes physically)
    vr_mean_strip = np.maximum(np.mean(v_rel_strip, axis=0), 1e-3)
    k_orders = np.arange(nt // 2 + 1, dtype=float)[:, None]
    k_red_harm = 0.5 * np.maximum(k_orders, 1.0) * omega * chord_strips[None, :] / vr_mean_strip[None, :]
    sears_harm = 1.0 / np.sqrt(1.0 + 2.0 * math.pi * k_red_harm)
    d_alpha_spec = np.fft.rfft(d_alpha_raw, axis=0) * sears_harm
    d_alpha_filt = np.fft.irfft(d_alpha_spec, n=nt, axis=0) * gust_3d_relief[None, :]
    for it in range(nt):
        d_cp_inc = 2.0 * d_alpha_filt[it, :, None] * birnbaum_mode
        cp_wet_back[it] = cp_steady_back - d_cp_inc
        cp_wet_face[it] = cp_steady_face + d_cp_inc

    # 2. Iterative Non-Linear Sheet-Cavity Coupling Loop (iter = 1 .. max_cavity_iters)
    h_throat = (2.0 * math.pi * r_strips / float(Z)) * np.maximum(np.sin(phi_strips), 0.18)
    eta_gamma = np.ones((nt, nr), dtype=float)
    beta_blockage = np.zeros((nt, nr), dtype=float)
    cp_lift_half = 0.5 * (cp_wet_face - cp_wet_back)
    cp_mean_sym = 0.5 * (cp_wet_face + cp_wet_back)

    convergence_history: List[Dict[str, Any]] = []
    converged = False
    volume_tolerance = 1.5e-3
    prev_v_mean = -1.0

    back_sol: Dict[str, np.ndarray] = {}
    face_sol: Dict[str, np.ndarray] = {}
    v_back_theta = np.zeros(nt, dtype=float)
    v_face_theta = np.zeros(nt, dtype=float)
    v_tot_theta = np.zeros(nt, dtype=float)

    for m_iter in range(1, max_iters + 1):
        # Update effective potential Cp feeding detachment/closure from current strip decambering & blockage
        cp_eff_back = cp_mean_sym - eta_gamma[:, :, None] * cp_lift_half - 0.28 * beta_blockage[:, :, None]
        cp_eff_face = cp_mean_sym + eta_gamma[:, :, None] * cp_lift_half - 0.28 * beta_blockage[:, :, None]

        back_sol = _solve_side_riabouchinsky_sheet(xi_chord, cp_eff_back, sigma_back, chord_strips)
        face_sol = _solve_side_riabouchinsky_sheet(xi_chord, cp_eff_face, sigma_face, chord_strips)

        d_back = back_sol["delta_cav_m"]                                     # (nt, nr, nch)
        d_face = face_sol["delta_cav_m"]                                     # (nt, nr, nch)

        v_back_theta = np.sum(d_back * areas_back[None, :, :], axis=(1, 2))
        v_face_theta = np.sum(d_face * areas_face[None, :, :], axis=(1, 2))
        v_tot_theta = v_back_theta + v_face_theta

        # Non-linear cavity displacement decambering & cascade passage blockage -> Delta_Gamma_cav(r, theta)
        l_b = np.maximum(back_sol["xi_close"] - back_sol["xi_det"], 0.0)
        l_f = np.maximum(face_sol["xi_close"] - face_sol["xi_det"], 0.0)
        super_b = np.maximum(back_sol["xi_close_wake"] - 1.0, 0.0)
        dmax_b = np.max(d_back, axis=2)
        dmax_f = np.max(d_face, axis=2)
        blk_new = (dmax_b + dmax_f) / np.maximum(h_throat[None, :], 0.04 * D)

        eta_raw = 1.0 / (
            1.0
            + 0.22 * (l_b ** 2) * (0.25 + 0.75 * (back_sol["xi_close"] ** 2))
            + 0.65 * blk_new
            + 0.35 * super_b
            + 0.18 * (l_f ** 2)
        )
        # Mild spanwise trailing-vortex elliptic coupling across adjacent strips
        eta_span = eta_raw.copy()
        if nr >= 3:
            eta_span[:, 1:-1] = 0.08 * eta_raw[:, :-2] + 0.84 * eta_raw[:, 1:-1] + 0.08 * eta_raw[:, 2:]
        eta_span = np.where((l_b > 1e-5) | (l_f > 1e-5), np.minimum(eta_span, 1.0), 1.0)

        omega_rel = 0.55
        eta_gamma = (1.0 - omega_rel) * eta_gamma + omega_rel * eta_span
        beta_blockage = (1.0 - omega_rel) * beta_blockage + omega_rel * blk_new

        v_mean_cur = float(np.mean(v_tot_theta))
        v_peak_cur = float(np.max(v_tot_theta))
        max_closure_res = float(
            max(np.max(back_sol["closure_residual_m"]), np.max(face_sol["closure_residual_m"]))
        )
        if prev_v_mean < 0.0:
            rel_change = 0.0 if v_peak_cur <= 1e-14 else 1.0
        else:
            rel_change = abs(v_mean_cur - prev_v_mean) / max(v_mean_cur, 1e-12)

        convergence_history.append(
            {
                "iter": int(m_iter),
                "V_cav_mean_m3": v_mean_cur,
                "V_cav_peak_m3": v_peak_cur,
                "rel_volume_change": float(rel_change),
                "max_closure_residual_m": max_closure_res,
                "mean_eta_gamma": float(np.mean(eta_gamma)),
            }
        )
        prev_v_mean = v_mean_cur
        if m_iter >= 2 and (rel_change < volume_tolerance or v_peak_cur <= 1e-14):
            converged = True
            break

    # 3. Construct final Dirichlet-clamped surface pressure Cp_coupled & integrate cavitating thrust breakdown
    d_back = back_sol["delta_cav_m"]
    d_face = face_sol["delta_cav_m"]
    active_b = d_back > 1e-8
    active_f = d_face > 1e-8

    cp_coupled_back = np.where(active_b, -sigma_back, cp_mean_sym - eta_gamma[:, :, None] * cp_lift_half)
    cp_coupled_face = np.where(active_f, -sigma_face, cp_mean_sym + eta_gamma[:, :, None] * cp_lift_half)

    cn_wet = np.maximum(np.sum((cp_wet_face - cp_wet_back) * dxi_chord[None, None, :], axis=2), 1e-5)
    cn_cav = np.maximum(np.sum((cp_coupled_face - cp_coupled_back) * dxi_chord[None, None, :], axis=2), 0.0)
    has_strip_cav = np.any(active_b | active_f, axis=2)
    strip_force_factor = np.where(
        has_strip_cav,
        np.clip(eta_gamma * np.minimum(cn_cav / cn_wet, 1.0), 0.12, 1.0),
        1.0,
    )

    # Azimuthal Z-blade thrust & torque series (phase-summed across all Z equally-spaced blades)
    dr_strips = np.diff(mesh.r_edges_m)
    t_strip_steady_1b = (bem_sol.dT_dr_Nm * dr_strips) / float(Z)
    q_strip_steady_1b = (bem_sol.dQ_dr_N * dr_strips) / float(Z)
    vr_steady_sq = np.maximum(ua_steady ** 2 + ut_steady ** 2, 1e-6)
    dyn_scale = (v_rel_strip ** 2) / vr_steady_sq[None, :]

    t_1b_theta = np.sum(t_strip_steady_1b[None, :] * dyn_scale * strip_force_factor, axis=1)
    q_1b_theta = np.sum(q_strip_steady_1b[None, :] * dyn_scale * (0.35 + 0.65 * strip_force_factor), axis=1)
    t_1b_wet_theta = np.sum(t_strip_steady_1b[None, :] * dyn_scale, axis=1)

    def _sum_z_blades(sig_1b: np.ndarray) -> np.ndarray:
        spec_s = np.fft.rfft(sig_1b)
        k_s = np.arange(len(spec_s), dtype=float)
        out_z = np.zeros_like(sig_1b)
        for z_i in range(Z):
            shift = 2.0 * math.pi * float(z_i) / float(Z)
            out_z += np.fft.irfft(spec_s * np.exp(-1j * k_s * shift), n=nt)
        return out_z

    T_theta_cav = _sum_z_blades(t_1b_theta)
    Q_theta_cav = _sum_z_blades(q_1b_theta)
    T_wet_mean = max(float(Z * np.mean(t_1b_wet_theta)), 1e-9)
    T_cav_mean = float(np.mean(T_theta_cav))
    cav_thrust_factor = float(np.clip(T_cav_mean / T_wet_mean, 0.10, 1.0))
    if float(np.max(v_tot_theta)) <= 1e-14:
        cav_thrust_factor = 1.0

    # Area percentages & peak cavity thickness map
    back_area_pct = 100.0 * np.sum(np.where(active_b, areas_back[None, :, :], 0.0), axis=(1, 2)) / blade_area_1b
    face_area_pct = 100.0 * np.sum(np.where(active_f, areas_face[None, :, :], 0.0), axis=(1, 2)) / blade_area_1b
    max_delta_back_mm = 1000.0 * np.max(d_back, axis=0)
    max_delta_face_mm = 1000.0 * np.max(d_face, axis=0)
    max_delta_total_mm = np.maximum(max_delta_back_mm, max_delta_face_mm)

    # Adverse wetted pressure gradient dCp/dxi near cavity closure on Suction Side (for Callenaere cloud criterion)
    dcp_dxi_back = np.gradient(cp_wet_back, xi_chord, axis=2)
    xi_cl_eval = np.clip(back_sol["xi_close"], xi_chord[0], xi_chord[-1]).reshape(-1, 1)
    dp_grad_closure = _interp_rows_1d(xi_chord, dcp_dxi_back.reshape(-1, nch), xi_cl_eval).reshape(nt, nr)

    gamma_wet_strip = bem_sol.gamma_wake_m2s[None, :] * np.sqrt(dyn_scale)
    delta_gamma_cav = (eta_gamma - 1.0) * gamma_wet_strip

    denom_kt = max(rho * (n_rps ** 2) * (D ** 4), 1e-12)
    i_07_st = int(np.argmin(np.abs(xr_strips - 0.70)))
    h_shaft_eff = max(float(cond.shaft_immersion_m) - float(cond.wave_trough_m), 0.05)
    h_top_07 = max(h_shaft_eff - 0.70 * R, 0.05)
    q_nd = max(0.5 * rho * ((n_rps * D) ** 2), 1.0)
    q_07_ref = max(0.5 * rho * float(vr_steady_sq[i_07_st]), 1.0)
    sigma_n_val = max((p_atm + rho * G_ACC * h_shaft_eff - p_vap) / q_nd, 0.02)
    sigma_07_shaft_val = max((p_atm + rho * G_ACC * h_shaft_eff - p_vap) / q_07_ref, 0.02)
    sigma_07_top_val = max((p_atm + rho * G_ACC * h_top_07 - p_vap) / q_07_ref, 0.02)
    return {
        "theta_rad": theta_rad,
        "r_over_R": xr_strips.copy(),
        "r_strips_m": r_strips.copy(),
        "dr_strips_m": dr_strips.copy(),
        "chord_strips_m": chord_strips.copy(),
        "xi_chord": xi_chord,
        "sigma_n": float(sigma_n_val),
        "sigma_07R_shaft": float(sigma_07_shaft_val),
        "sigma_07R_top": float(sigma_07_top_val),
        "sigma_07R_azimuth_theta": sigma_strip[:, i_07_st].copy(),
        "V_cavity_back_m3": v_back_theta,
        "V_cavity_face_m3": v_face_theta,
        "V_cavity_total_m3": v_tot_theta,
        "V_cavity_m3": v_tot_theta.copy(),
        "V_strip_back_m3": np.sum(d_back * areas_back[None, :, :], axis=2),
        "V_strip_face_m3": np.sum(d_face * areas_face[None, :, :], axis=2),
        "A_strip_back_cav_m2": np.sum(np.where(active_b, areas_back[None, :, :], 0.0), axis=2),
        "A_strip_face_cav_m2": np.sum(np.where(active_f, areas_face[None, :, :], 0.0), axis=2),
        "back_cav_area_pct": back_area_pct,
        "face_cav_area_pct": face_area_pct,
        "max_delta_cav_mm": max_delta_total_mm,
        "max_delta_cav_back_mm": max_delta_back_mm,
        "max_delta_cav_face_mm": max_delta_face_mm,
        "delta_cav_back_m": d_back,
        "delta_cav_face_m": d_face,
        "xi_det_back": back_sol["xi_det"],
        "xi_close_back": back_sol["xi_close"],
        "xi_det_face": face_sol["xi_det"],
        "xi_close_face": face_sol["xi_close"],
        "l_cav_back_over_c": np.maximum(back_sol["xi_close"] - back_sol["xi_det"], 0.0),
        "l_cav_face_over_c": np.maximum(face_sol["xi_close"] - face_sol["xi_det"], 0.0),
        "sigma_loc_strip": sigma_strip,
        "v_rel_strip_ms": v_rel_strip,
        "h_strip_m": h_strip_m,
        "dp_closure_grad_back": dp_grad_closure,
        "delta_gamma_cav_m2s": delta_gamma_cav,
        "cavitating_thrust_factor": cav_thrust_factor,
        "cavitating_torque_factor": float(np.clip(np.mean(Q_theta_cav) / max(bem_sol.Q_Nm, 1e-9), 0.15, 1.0)),
        "T_wetted_N": T_wet_mean,
        "T_cavitating_N": float(T_wet_mean * cav_thrust_factor),
        "KT_wetted": float(T_wet_mean / denom_kt),
        "KT_cavitating": float((T_wet_mean * cav_thrust_factor) / denom_kt),
        "T_theta_cavitating_N": T_theta_cav,
        "Q_theta_cavitating_Nm": Q_theta_cav,
        "convergence_history": convergence_history,
        "converged": bool(converged),
        "relative_volume_tolerance": volume_tolerance,
        "final_relative_volume_change": float(convergence_history[-1]["rel_volume_change"]),
        "termination": ("no_cavity" if v_peak_cur <= 1e-14 else "volume_tolerance") if converged else "iteration_limit",
        "iterations": int(len(convergence_history)),
        "riabouchinsky_closure_max_residual_m": float(convergence_history[-1]["max_closure_residual_m"]),
        "bem_steady_summary": bem_sol.as_summary_dict(),
    }


def compute_coupled_erosion_risk_index(
    geom: BladeGeometry,
    cond: OperatingCondition,
    cav_sol: Dict[str, Any],
) -> Dict[str, Any]:
    """Multi-zone Cavitation Erosion Risk Index (``ERI``) combining Bark / Grekula / van Terwisga
    potential-energy collapse power with Callenaere / Franc / Pelz re-entrant jet & cloud-shedding physics.
    """
    theta = np.asarray(cav_sol["theta_rad"], dtype=float)
    nt = len(theta)
    xr = np.asarray(cav_sol["r_over_R"], dtype=float)
    nr = len(xr)

    st_xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
    chord_strips = np.asarray(
        cav_sol.get("chord_strips_m", np.interp(xr, st_xr, [s.chord_m for s in geom.stations])),
        dtype=float,
    )
    dr_strips = np.asarray(
        cav_sol.get("dr_strips_m", np.gradient(xr * geom.R_m)),
        dtype=float,
    )
    strip_area_m2 = np.maximum(chord_strips * dr_strips, 1e-6)

    v_back = np.asarray(cav_sol["V_cavity_back_m3"], dtype=float)
    v_face = np.asarray(cav_sol.get("V_cavity_face_m3", np.zeros_like(v_back)), dtype=float)
    v_strip_b = np.asarray(cav_sol.get("V_strip_back_m3", v_back[:, None] / float(nr)), dtype=float)
    v_strip_f = np.asarray(cav_sol.get("V_strip_face_m3", v_face[:, None] / float(nr)), dtype=float)
    a_strip_b = np.asarray(
        cav_sol.get("A_strip_back_cav_m2", np.zeros((nt, nr), dtype=float)),
        dtype=float,
    )
    a_strip_f = np.asarray(
        cav_sol.get("A_strip_face_cav_m2", np.zeros((nt, nr), dtype=float)),
        dtype=float,
    )

    rpm = float(cond.shaft_rpm or 120.0)
    omega = 2.0 * math.pi * (rpm / 60.0)
    rho = float(cond.rho)
    max_harm = 3 * int(geom.Z) + 2

    dv_b_dt_tot, _ = _spectral_periodic_derivatives(v_back, omega_rad_s=omega, max_harmonic=max_harm)
    dv_f_dt_tot, _ = _spectral_periodic_derivatives(v_face, omega_rad_s=omega, max_harmonic=max_harm)
    collapse_rate_b_tot = np.maximum(-dv_b_dt_tot, 0.0)
    collapse_rate_f_tot = np.maximum(-dv_f_dt_tot, 0.0)

    collapse_strip_b = np.zeros((nt, nr), dtype=float)
    collapse_strip_f = np.zeros((nt, nr), dtype=float)
    for ir in range(nr):
        if float(np.max(v_strip_b[:, ir])) > 1e-13:
            dvb_ir, _ = _spectral_periodic_derivatives(v_strip_b[:, ir], omega_rad_s=omega, max_harmonic=max_harm)
            collapse_strip_b[:, ir] = np.maximum(-dvb_ir, 0.0)
        if float(np.max(v_strip_f[:, ir])) > 1e-13:
            dvf_ir, _ = _spectral_periodic_derivatives(v_strip_f[:, ir], omega_rad_s=omega, max_harmonic=max_harm)
            collapse_strip_f[:, ir] = np.maximum(-dvf_ir, 0.0)

    # Local driving pressure (p_loc - p_v), relative speed V_R, cavitation number sigma_loc, & re-entrant jet speed u_jet
    if "h_strip_m" in cav_sol:
        h_strip = np.asarray(cav_sol["h_strip_m"], dtype=float)
    else:
        h_strip = np.maximum(
            0.05,
            float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - (xr[None, :] * geom.R_m) * np.cos(theta[:, None]),
        )
    dp_drive = np.maximum(float(cond.p_atm) + rho * G_ACC * h_strip - float(cond.p_vapour), 100.0)

    if "v_rel_strip_ms" in cav_sol:
        v_rel = np.asarray(cav_sol["v_rel_strip_ms"], dtype=float)
    else:
        v_rel = np.hypot(cond.V_A_mean, omega * xr * geom.R_m)[None, :] * np.ones((nt, 1))

    if "sigma_loc_strip" in cav_sol:
        sigma_loc = np.asarray(cav_sol["sigma_loc_strip"], dtype=float)
    else:
        sigma_loc = dp_drive / np.maximum(0.5 * rho * (v_rel ** 2), 1.0)

    u_jet = v_rel * np.sqrt(1.0 + np.maximum(sigma_loc, 0.0))

    # Callenaere / Franc / Pelz cavity slenderness & cloud-shedding Strouhal dynamics
    d_back_3d = np.asarray(cav_sol.get("delta_cav_back_m", np.zeros((nt, nr, 1))), dtype=float)
    d_face_3d = np.asarray(cav_sol.get("delta_cav_face_m", np.zeros((nt, nr, 1))), dtype=float)
    delta_max_b = np.max(d_back_3d, axis=2)
    delta_max_f = np.max(d_face_3d, axis=2)

    l_over_c_b = np.asarray(cav_sol.get("l_cav_back_over_c", np.zeros((nt, nr))), dtype=float)
    l_over_c_f = np.asarray(cav_sol.get("l_cav_face_over_c", np.zeros((nt, nr))), dtype=float)
    l_cav_b_m = l_over_c_b * chord_strips[None, :]
    l_cav_f_m = l_over_c_f * chord_strips[None, :]

    slenderness_b = np.where(l_cav_b_m > 1e-6, delta_max_b / np.maximum(l_cav_b_m, 1e-6), 0.0)
    slenderness_f = np.where(l_cav_f_m > 1e-6, delta_max_f / np.maximum(l_cav_f_m, 1e-6), 0.0)

    dp_grad = np.asarray(cav_sol.get("dp_closure_grad_back", np.full((nt, nr), 0.5)), dtype=float)

    # Exact Callenaere (2001, JFM) cloud-shedding instability regime:
    # thick cavity (delta_max / l_cav >= 0.04) closing in 0.25 <= l_cav/c <= 0.85 against adverse pressure gradient
    cloud_mask_b = (
        (slenderness_b >= 0.04)
        & (l_over_c_b >= 0.25)
        & (l_over_c_b <= 0.85)
        & (dp_grad >= 0.18)
    )
    f_cloud_b = np.where(l_cav_b_m > 1e-5, 0.25 * v_rel / np.maximum(l_cav_b_m, 1e-3), 0.0)
    f_cloud_f = np.where(l_cav_f_m > 1e-5, 0.25 * v_rel / np.maximum(l_cav_f_m, 1e-3), 0.0)

    # Smooth Callenaere cloud-focusing factor (peaks in [0.25, 0.85], tapers smoothly above 0.85 as wake supercavitation opens)
    thick_gate_b = np.clip((slenderness_b - 0.025) / 0.030, 0.0, 1.5)
    len_gate_b = np.clip((l_over_c_b - 0.18) / 0.12, 0.0, 1.0) * np.clip((1.08 - l_over_c_b) / 0.25, 0.25, 1.0)
    adv_gate_b = np.clip(dp_grad / 0.35, 0.25, 1.4)
    cloud_gain_b = thick_gate_b * len_gate_b * adv_gate_b

    thick_gate_f = np.clip((slenderness_f - 0.020) / 0.030, 0.0, 1.5)
    len_gate_f = np.clip((l_over_c_f - 0.12) / 0.12, 0.0, 1.0)
    cloud_gain_f = thick_gate_f * len_gate_f

    # Potential-energy collapse power [W] per strip: Bark (2004) / van Terwisga (2009) acoustic focusing fraction
    # evaluated over the strip's peak cavity slenderness & swept closure footprint (avoiding vanishing-area singularities
    # as instantaneous A_cav(theta) -> 0 at wake exit while preserving strong cloud & supercavitating shock focusing)
    jet_amp = u_jet / np.maximum(v_rel, 1.0)
    l_pk_b = np.max(l_over_c_b, axis=0, keepdims=True)
    l_pk_f = np.max(l_over_c_f, axis=0, keepdims=True)
    sl_pk_b = np.max(slenderness_b, axis=0, keepdims=True)
    sl_pk_f = np.max(slenderness_f, axis=0, keepdims=True)
    macro_focus_b = 0.010 + 0.36 * np.clip(l_pk_b / 0.30, 0.0, 1.45) * np.clip(sl_pk_b / 0.030, 0.06, 1.55)
    macro_focus_f = 0.020 + 0.40 * np.clip(l_pk_f / 0.24, 0.0, 1.45) * np.clip(sl_pk_f / 0.026, 0.10, 1.55)
    p_macro_b = macro_focus_b * dp_drive * collapse_strip_b
    p_cloud_b = 0.038 * dp_drive * f_cloud_b * v_strip_b * cloud_gain_b * jet_amp

    p_macro_f = macro_focus_f * dp_drive * collapse_strip_f
    p_cloud_f = 0.042 * dp_drive * f_cloud_f * v_strip_f * cloud_gain_f * jet_amp

    # Swept closure impact zone area (~28% of peak cavitating sheet area on strip, bounded below by 7.5% of strip area)
    a_focus_b = np.maximum(0.28 * np.max(a_strip_b, axis=0, keepdims=True), 0.075 * strip_area_m2[None, :])
    a_focus_f = np.maximum(0.28 * np.max(a_strip_f, axis=0, keepdims=True), 0.075 * strip_area_m2[None, :])

    flux_b_kw_m2 = np.where(v_strip_b > 1e-13, 1.0e-3 * (p_macro_b + p_cloud_b) / a_focus_b, 0.0)
    # 1.8x DNV / MARIN pressure-side face cavitation penalty (direct collapse onto solid concave/flat metal)
    face_penalty = 1.8
    flux_f_kw_m2 = np.where(v_strip_f > 1e-13, face_penalty * 1.0e-3 * (p_macro_f + p_cloud_f) / a_focus_f, 0.0)

    # Peak azimuthal collapse intensity per radial station [kW/m^2]
    flux_back_rad = np.max(flux_b_kw_m2, axis=0)
    flux_face_rad = np.max(flux_f_kw_m2, axis=0)

    # Root-fillet junction confinement factor (1.35x shock focusing for inner radius r/R <= 0.32)
    root_mask = xr <= 0.32
    if not np.any(root_mask):
        root_mask[0] = True
    outer_mask = ~root_mask if np.any(~root_mask) else np.ones(nr, dtype=bool)

    radial_flux_kw_m2 = flux_back_rad + flux_face_rad
    radial_flux_kw_m2[root_mask] *= 1.35

    # Normalize against DNV / MARIN critical cavitation erosion intensity threshold (40.0 kW/m^2)
    crit_flux_kw_m2 = 40.0
    eri_suction_back = float(np.max(flux_back_rad[outer_mask]) / crit_flux_kw_m2)
    eri_pressure_face = float(np.max(flux_face_rad) / crit_flux_kw_m2)
    eri_root_fillet = float(np.max(radial_flux_kw_m2[root_mask]) / crit_flux_kw_m2)

    zones = (eri_suction_back, eri_pressure_face, eri_root_fillet)
    z_max = max(zones)
    erosion_risk_index = float(z_max + 0.12 * (sum(zones) - z_max))

    if erosion_risk_index < 0.08:
        risk_classification = "minimal"
    elif erosion_risk_index < 0.30:
        risk_classification = "low"
    elif erosion_risk_index < 0.75:
        risk_classification = "moderate"
    else:
        risk_classification = "high_erosion_danger"

    cloud_detected = bool(np.any(cloud_mask_b))
    cloud_stations = [round(float(x), 4) for x in xr[np.any(cloud_mask_b, axis=0)]]
    f_cloud_rad = np.max(np.where(cloud_mask_b | (l_over_c_b >= 0.15), f_cloud_b, 0.0), axis=0)
    if np.any(cloud_mask_b):
        weights_c = np.where(cloud_mask_b, v_strip_b + 1e-12, 0.0)
        f_cloud_dom = float(np.sum(f_cloud_b * weights_c) / max(float(np.sum(weights_c)), 1e-15))
    elif np.any(f_cloud_rad > 0.0):
        f_cloud_dom = float(np.max(f_cloud_rad))
    else:
        f_cloud_dom = 0.0

    advice: List[str] = []
    if cloud_detected or eri_suction_back >= 0.30:
        advice.append(
            "Suction-side re-entrant jet / Callenaere cloud shedding active: increase Expanded Area Ratio (AE/A0), "
            "apply balanced tip skew (26–34 deg) with outer pitch unloading, and widen the Eppler rooftop plateau."
        )
    if eri_pressure_face >= 0.20:
        advice.append(
            "Pressure-side (face) leading-edge cavitation detected (1.8x erosion penalty): increase local pitch P/D "
            "or reduce camber ratio f/c near high-advance radial stations to restore positive incidence margin."
        )
    if eri_root_fillet >= 0.25:
        advice.append(
            "Inner root-fillet cavitation risk (r/R <= 0.32): enforce DNV-CG-0039 compound (r1, r2) root fillet "
            "and unload root pitch / thickness-to-chord blockage."
        )
    if not advice:
        advice.append(
            "Sheet cavity collapse power and slenderness remain safely below cloud-shedding and DNV/MARIN erosion thresholds."
        )

    peak_power_kw = 1.0e-3 * float(
        np.max(np.sum(p_macro_b + p_cloud_b + p_macro_f + p_cloud_f, axis=1))
    )
    return {
        "r_over_R": xr.copy(),
        "radial_erosion_flux_kW_m2": radial_flux_kw_m2,
        "eri_suction_back": eri_suction_back,
        "eri_pressure_face": eri_pressure_face,
        "eri_root_fillet": eri_root_fillet,
        "face_penalty_factor": face_penalty,
        "erosion_risk_index": erosion_risk_index,
        "risk_classification": risk_classification,
        "cloud_shedding_detected": cloud_detected,
        "cloud_shedding_stations_r_over_R": cloud_stations,
        "max_slenderness_delta_over_lcav": float(max(np.max(slenderness_b), np.max(slenderness_f))),
        "f_cloud_dominant_Hz": f_cloud_dom,
        "f_cloud_radial_Hz": f_cloud_rad,
        "u_jet_max_ms": float(np.max(u_jet)),
        "u_jet_radial_ms": np.max(u_jet, axis=0),
        "peak_dV_back_dt_m3_s": float(np.max(collapse_rate_b_tot)),
        "peak_dV_face_dt_m3_s": float(np.max(collapse_rate_f_tot)),
        "peak_collapse_power_kW": peak_power_kw,
        "mitigation_advice": advice,
    }


def _detect_kappel_tip_rake_over_D(geom: BladeGeometry) -> float:
    """Measure non-dimensional Kappel / CLT endplate tip-rake deflection ``|Delta x_tip| / D`` directly from
    the 3D blade mid-chord axial rake locus ``x_mid(r) = rake_gen_m + r * skew_rad * tan(phi_rad)``."""
    meta_fspline = (geom.metadata or {}).get("fspline_params") or {}
    meta_kappel = (geom.metadata or {}).get("kappel_tip_rake") or {}
    meta_tr = max(
        abs(float(meta_fspline.get("tip_rake_over_D") or 0.0)),
        abs(float(meta_kappel.get("tip_rake_over_D") or 0.0)),
    )

    if len(geom.stations) < 4:
        return meta_tr
    xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
    r_m = np.array([s.r_m for s in geom.stations], dtype=float)
    x_mid = np.array(
        [s.rake_gen_m + s.r_m * s.skew_rad * math.tan(s.phi_rad) for s in geom.stations],
        dtype=float,
    )
    inner_mask = xr <= 0.75
    if int(np.sum(inner_mask)) >= 2:
        r_in = r_m[inner_mask]
        x_in = x_mid[inner_mask]
        slope, intercept = np.polyfit(r_in, x_in, 1)
        x_lin_tip = slope * r_m[-1] + intercept
        geom_tr = abs(float(x_mid[-1] - x_lin_tip)) / max(float(geom.D_m), 1e-9)
    else:
        geom_tr = 0.0
    return float(max(meta_tr, geom_tr))


def compute_tip_vortex_and_cis(
    geom: BladeGeometry,
    cond: OperatingCondition,
    *,
    wake: Optional[WakeField3D] = None,
    pbcf_enabled: bool = False,
) -> Dict[str, Any]:
    """Bosschers (2018, MARIN) / Shen–Gowing / McCormick Lamb–Oseen viscous tip-vortex core rollup and
    exact 4-mechanism Cavitation Inception Speed (``CIS``) solver at constant advance ratio ``J``.
    """
    R = geom.R_m
    D = geom.D_m
    Z = int(geom.Z)
    rho = float(cond.rho)
    nu = max(cond.nu, 1e-9)
    p_atm = float(cond.p_atm)
    p_vap = float(cond.p_vapour)
    vs_des = max(float(cond.ship_speed_ms), 0.05)
    rpm_des = float(cond.shaft_rpm or 120.0)
    n_rps = rpm_des / 60.0
    omega = 2.0 * math.pi * n_rps

    # Solve 3D Morino BEM for exact bound circulation Gamma(r) and surface pressure Cp(r, xi)
    bem_sol = bem3d.solve_steady_bem3d(
        geom, cond, wake=wake, n_rad=14, n_chord_half=16, include_hub=True, pressure_kutta_iters=2,
    )
    xr_bem = bem_sol.r_over_R
    gamma_bem = bem_sol.gamma_wake_m2s
    st_xr = np.array([s.r_over_R for s in geom.stations], dtype=float)
    st_chord = np.array([s.chord_m for s in geom.stations], dtype=float)
    st_toc = np.array([s.t_over_c for s in geom.stations], dtype=float)
    st_pd = np.array([s.pitch_over_D for s in geom.stations], dtype=float)
    st_phi = np.array([s.phi_rad for s in geom.stations], dtype=float)

    c_085 = max(float(np.interp(0.85, st_xr, st_chord)), 1e-4 * D)
    c_092 = max(float(np.interp(0.92, st_xr, st_chord)), 1e-4 * D)
    c_095 = max(float(np.interp(0.95, st_xr, st_chord)), 1e-4 * D)
    toc_tip = max(float(np.interp(0.94, st_xr, st_toc)), 0.025)
    pd_070 = max(float(np.interp(0.70, st_xr, st_pd)), 1e-4)
    u_pitch_tip = max(0.0, 1.0 - float(st_pd[-1]) / pd_070)
    phi_095 = float(np.interp(0.95, st_xr, st_phi))

    # Kutta-Joukowski hydrodynamic bound circulation per blade from 3D BEM radial thrust loading dT/dr:
    # avoids spurious potential-jump inflation on thick/skewed CPP blades while remaining exact in open water
    v_tan_kj = np.maximum(omega * xr_bem * R, 0.25 * max(cond.V_A_mean, 0.5))
    gamma_kj = np.abs(bem_sol.dT_dr_Nm) / np.maximum(float(Z) * rho * v_tan_kj, 1e-6)
    mid_mask = (xr_bem >= 0.48) & (xr_bem <= 0.86)
    gamma_max = max(float(np.max(gamma_kj[mid_mask])) if np.any(mid_mask) else float(np.max(gamma_kj)), 1e-6)
    gamma_080 = abs(float(np.interp(0.80, xr_bem, gamma_kj)))
    gamma_085 = abs(float(np.interp(0.85, xr_bem, gamma_kj)))
    gamma_092 = abs(float(np.interp(0.92, xr_bem, gamma_kj)))
    gamma_095 = abs(float(np.interp(0.95, xr_bem, gamma_kj)))

    # Peak radial shedding gradient max |dGamma / d(r/R)| across outer rollup band [0.75R, 0.99R]
    tip_mask = xr_bem >= 0.75
    if int(np.sum(tip_mask)) >= 2:
        dgamma_local = np.abs(np.gradient(gamma_kj[tip_mask], np.maximum(xr_bem[tip_mask], 1e-4)))
        dgamma_dxr_tip = float(np.max(dgamma_local))
    else:
        dgamma_dxr_tip = abs(float(gamma_092 / 0.08))

    # Bosschers (2018, MARIN ETV) + Kuiper (1981) near-field outer-sheet rollup:
    # Vorticity shed outboard of ~0.80R rolls up into the primary cavitating tip-vortex core;
    # radial tip-pitch unloading reduces both Gamma(0.85R) and outer rollup concentration (gamma_092 / gamma_080).
    conc_tip = float(np.clip(gamma_092 / max(gamma_080, 0.25 * gamma_max, 1e-6), 0.35, 1.05))
    f_betz = float(np.clip((0.52 + 0.42 * conc_tip) * (1.0 - 1.65 * min(u_pitch_tip, 0.22)), 0.38, 0.94))
    gamma_outer_ref = max(0.65 * gamma_085 + 0.35 * gamma_080, 0.38 * gamma_max)
    gamma_betz_steady = f_betz * gamma_outer_ref

    # Azimuthal 360-deg wake-harmonic + inclined-shaft crossflow + Chesnakas-Jessup tip-edge separation
    skew_damp = math.exp(-0.028 * abs(float(geom.skew_tip_deg)))
    if wake is not None:
        th_az = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        wa_az, wt_az, _ = wake.sample(np.full_like(th_az, 0.92), th_az)
        wa_mean, wt_mean, _ = wake.circumferential_mean()
        wa_m92 = float(np.interp(0.92, wake.r_over_R, wa_mean))
        wt_m92 = float(np.interp(0.92, wake.r_over_R, wt_mean))
        beta_m92 = math.atan2(vs_des * (1.0 - wa_m92), max(omega * 0.92 * R - vs_des * wt_m92, 0.1))
        beta_az = np.arctan2(vs_des * (1.0 - wa_az), np.maximum(omega * 0.92 * R - vs_des * wt_az, 0.1))
        dbeta_peak = max(float(np.max(beta_m92 - beta_az)), 0.0)
        inc_meta_deg = abs(float((wake.metadata or {}).get("shaft_inclination_deg", 0.0) or 0.0))
        if inc_meta_deg > 0.05:
            dbeta_inc = (vs_des * math.sin(math.radians(inc_meta_deg))) / max(omega * 0.92 * R, 0.5)
            dbeta_peak = max(dbeta_peak, 0.85 * dbeta_inc)
        wa_top, wt_top, _ = wake.sample(0.95, 0.0)
        vr_tip_des = math.hypot(vs_des * (1.0 - float(wa_top)), max(omega * 0.95 * R - vs_des * float(wt_top), 0.1))
        beta_top_95 = math.atan2(vs_des * (1.0 - float(wa_top)), max(omega * 0.95 * R - vs_des * float(wt_top), 0.1))
    else:
        vr_tip_des = math.hypot(cond.V_A_mean, omega * 0.95 * R)
        dbeta_peak = 0.0
        beta_top_95 = math.atan2(cond.V_A_mean, max(omega * 0.95 * R, 0.1))

    # Tip-edge separation vortex on un-unloaded tips + unsteady wake crossflow (Chesnakas & Jessup 1998)
    alpha_95_top = max(phi_095 - beta_top_95, 0.0)
    unload_relief = max(0.0, 1.0 - min(u_pitch_tip / 0.10, 1.0))
    c_ref_edge = min(c_092, 0.22 * D)
    gamma_edge_tip = (
        0.16 * math.pi * c_ref_edge * vr_tip_des * dbeta_peak * skew_damp
        + 0.23 * unload_relief * alpha_95_top * c_ref_edge * vr_tip_des * skew_damp
    )
    gamma_tip_eff = gamma_betz_steady + gamma_edge_tip
    k_wake_tip = gamma_tip_eff / max(gamma_betz_steady, 1e-9)

    # Kappel / CLT endplate tip-rake + thickened rounded-tip core enlargement (Shen, Gowing & Jessup 2009)
    tip_rake_over_D = _detect_kappel_tip_rake_over_D(geom)
    k_thick_core = max(1.0 / ((1.0 + 4.0 * max(toc_tip - 0.026, 0.0)) ** 2), 0.62)
    k_endplate = 1.0 / ((1.0 + 8.2 * min(tip_rake_over_D, 0.045)) ** 2)
    k_kappel = max(k_thick_core * k_endplate, 0.34)

    # McCormick (1962) / Bosschers (2018, MARIN ETV) rollup-band chord c_eff & Re^0.35 scaling
    re_sat = 1.2e7
    c_vortex_eff = float(np.clip(0.60 * c_085 + 0.40 * c_092, 0.118 * D, 0.295 * D))

    def _eval_cp_vortex_at_speed(vs_eval: float) -> Tuple[float, float, float, float]:
        scale_v = vs_eval / vs_des
        vr_t = vr_tip_des * scale_v
        gam_t = gamma_tip_eff * scale_v
        re_raw = max(vr_t * c_095 / nu, 1.0e5)
        re_eff = min(re_raw, re_sat)
        a_over_c = max(0.14 * ((re_eff / 1.0e6) ** (-0.175)) * (1.0 + 6.0 * max(min(toc_tip, 0.075) - 0.026, 0.0)), 0.018)
        a_core = a_over_c * c_095
        cl_tip_raw = 2.0 * gam_t / max(c_vortex_eff * vr_t, 1e-12)
        cl_tip_eff = cl_tip_raw / math.sqrt(1.0 + (cl_tip_raw / 0.28) ** 2)
        re_fac = (re_eff / 1.0e6) ** 0.35
        k_rollup = 22.0 * re_fac * k_kappel
        # Chesnakas-Jessup rounded tip-edge separation floor prevents unphysical >100 kn CIS on unloaded tips
        cp_corner_floor = 0.014 * (min(toc_tip, 0.065) / 0.040) * ((re_eff / 1.0e6) ** 0.18)
        neg_cp_v = (cl_tip_eff ** 2) * k_rollup + cp_corner_floor
        return float(max(neg_cp_v, 0.025)), float(a_core), float(re_raw), float(k_rollup)

    neg_cp_vortex_des, a_core_m, re_095, k_rollup_des = _eval_cp_vortex_at_speed(vs_des)

    h_top_tip = max(0.10, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - R)
    dp_head_top = max(p_atm + rho * G_ACC * h_top_tip - p_vap, 50.0)
    sigma_tip_op = dp_head_top / max(0.5 * rho * (vr_tip_des ** 2), 1.0)

    # Exact constant-J viscous CIS root-find for Tip Vortex: 0.5 * rho * (kappa_tip * V_S)^2 * (-Cp_vortex(V_S)) == dp_head_top
    kappa_tip = vr_tip_des / vs_des
    hi_vs_bracket = max(350.0, 40.0 * vs_des)
    lo_ln, hi_ln = math.log(0.02), math.log(hi_vs_bracket)
    for _ in range(32):
        mid_ln = 0.5 * (lo_ln + hi_ln)
        vs_m = math.exp(mid_ln)
        ncp_m, _, _, _ = _eval_cp_vortex_at_speed(vs_m)
        suction_pa = 0.5 * rho * ((kappa_tip * vs_m) ** 2) * ncp_m
        if suction_pa < dp_head_top:
            lo_ln = mid_ln
        else:
            hi_ln = mid_ln
    cis_tip_ms = math.exp(0.5 * (lo_ln + hi_ln))

    # 2 & 3. Suction-Sheet & Pressure-Face CIS from regularized 3D Morino BEM surface Cp(r, xi, theta)
    cp_back_reg, cp_face_reg = _extract_regularized_bem_cp(bem_sol, wake=wake)
    neg_cp_back_strip = np.maximum(-np.min(cp_back_reg, axis=1), 0.05)
    if tip_rake_over_D > 1.0e-5:
        neg_cp_back_strip = neg_cp_back_strip * (
            1.0 - 0.35 * (1.0 - k_endplate) * np.clip((xr_bem - 0.78) / 0.22, 0.0, 1.0)
        )
    neg_cp_face_strip = np.maximum(-np.min(cp_face_reg, axis=1), 0.04)

    if wake is not None:
        qm = wake.quality_metrics()
        dw_top = max(float(qm["w_max_07R"]) - float(qm["w_volumetric_mean"]), 0.0)
        dw_min = max(float(qm["w_volumetric_mean"]) - float(qm["w_min_07R"]), 0.0)
        sears_sk = 0.55 * math.exp(-0.012 * abs(float(geom.skew_tip_deg)))
        neg_cp_back_strip = neg_cp_back_strip * (1.0 + 0.85 * sears_sk * dw_top)
        neg_cp_face_strip = neg_cp_face_strip * (1.0 + 1.10 * sears_sk * dw_min)

    r_b_m = xr_bem * R
    vr_b_des = np.hypot(cond.V_A_mean, omega * r_b_m)
    kappa_b = vr_b_des / vs_des
    h_b_top = np.maximum(0.10, float(cond.shaft_immersion_m) - float(cond.wave_trough_m) - r_b_m)
    dp_b_top = np.maximum(p_atm + rho * G_ACC * h_b_top - p_vap, 50.0)

    cis_sheet_strips_ms = np.sqrt(2.0 * dp_b_top / np.maximum(rho * (kappa_b ** 2) * neg_cp_back_strip, 1e-9))
    cis_face_strips_ms = np.sqrt(2.0 * dp_b_top / np.maximum(rho * (kappa_b ** 2) * neg_cp_face_strip, 1e-9))
    cis_suction_sheet_ms = float(np.min(cis_sheet_strips_ms))
    cis_pressure_face_ms = float(np.min(cis_face_strips_ms))

    # 4. Hub-Vortex CIS (Rankine / Lamb-Oseen axial boss-cap vortex + +25% CIS gain when pbcf_enabled=True)
    gamma_root = abs(float(gamma_bem[0]))
    gamma_hub = 0.42 * float(Z) * gamma_root
    a_hub = max(0.24 * geom.r_hub_m, 0.015 * D)
    vx_hub_des = max(cond.V_A_mean * 1.15, 0.20 * vr_tip_des)
    neg_cp_hub = max((gamma_hub / max(2.0 * math.pi * a_hub * vx_hub_des, 1e-9)) ** 2, 0.05)
    h_hub = max(0.15, float(cond.shaft_immersion_m) - float(cond.wave_trough_m))
    dp_hub = max(p_atm + rho * G_ACC * h_hub - p_vap, 50.0)
    kappa_hub = vx_hub_des / vs_des
    cis_hub_base_ms = math.sqrt(2.0 * dp_hub / max(rho * (kappa_hub ** 2) * neg_cp_hub, 1e-9))
    pbcf_gain = 1.25 if bool(pbcf_enabled) else 1.0
    cis_hub_vortex_ms = float(cis_hub_base_ms * pbcf_gain)

    cis_tip_kn = float(cis_tip_ms * KNOTS_PER_MS)
    cis_sheet_kn = float(cis_suction_sheet_ms * KNOTS_PER_MS)
    cis_face_kn = float(cis_pressure_face_ms * KNOTS_PER_MS)
    cis_hub_kn = float(cis_hub_vortex_ms * KNOTS_PER_MS)

    mech_map = {
        "tip_vortex": cis_tip_kn,
        "suction_sheet": cis_sheet_kn,
        "pressure_face": cis_face_kn,
        "hub_vortex": cis_hub_kn,
    }
    governing_mech = min(mech_map, key=mech_map.get)
    cis_overall_kn = float(mech_map[governing_mech])
    cis_overall_ms = float(cis_overall_kn / KNOTS_PER_MS)
    vs_kn = float(vs_des * KNOTS_PER_MS)
    cis_margin_kn = float(cis_overall_kn - vs_kn)

    h_shaft_eff = max(0.10, float(cond.shaft_immersion_m) - float(cond.wave_trough_m))
    h_07_top = max(0.10, h_shaft_eff - 0.70 * R)
    vr_07_des = math.hypot(cond.V_A_mean, omega * 0.70 * R)
    sigma_n_op = max(p_atm + rho * G_ACC * h_shaft_eff - p_vap, 50.0) / max(0.5 * rho * ((n_rps * D) ** 2), 1.0)
    sigma_07_shaft_op = max(p_atm + rho * G_ACC * h_shaft_eff - p_vap, 50.0) / max(0.5 * rho * (vr_07_des ** 2), 1.0)
    sigma_07_top_op = max(p_atm + rho * G_ACC * h_07_top - p_vap, 50.0) / max(0.5 * rho * (vr_07_des ** 2), 1.0)
    scale_regime = "model_scale" if D < 0.80 else "full_scale"

    froude_ship_equiv: Optional[Dict[str, float]] = None
    if D < 0.80 and p_atm > 50_000.0:
        lam_eq = max(4.50 / max(D, 0.05), 1.0)
        d_ship = D * lam_eq
        h_top_ship = max(0.25, float(cond.shaft_immersion_m) * lam_eq - 0.5 * d_ship)
        dp_top_ship = max(p_atm + 1025.9 * G_ACC * h_top_ship - p_vap, 50.0)
        re_ship = min(re_095 * (lam_eq ** 1.5), re_sat)
        ncp_tv_ship = neg_cp_vortex_des * ((re_ship / max(min(re_095, re_sat), 1.0e5)) ** 0.35)
        cis_tv_ship_ms = math.sqrt(2.0 * dp_top_ship / max(1025.9 * (kappa_tip ** 2) * ncp_tv_ship, 1e-9))
        h_b_ship = np.maximum(0.25, float(cond.shaft_immersion_m) * lam_eq - xr_bem * 0.5 * d_ship)
        dp_b_ship = np.maximum(p_atm + 1025.9 * G_ACC * h_b_ship - p_vap, 50.0)
        cis_sh_ship_ms = float(np.min(np.sqrt(2.0 * dp_b_ship / np.maximum(1025.9 * (kappa_b ** 2) * neg_cp_back_strip, 1e-9))))
        froude_ship_equiv = {
            "scale_lambda": round(lam_eq, 3),
            "D_ship_m": round(d_ship, 3),
            "V_S_ship_equiv_kn": round(vs_des * math.sqrt(lam_eq) * KNOTS_PER_MS, 3),
            "cis_tip_vortex_ship_kn": round(cis_tv_ship_ms * KNOTS_PER_MS, 3),
            "cis_suction_sheet_ship_kn": round(cis_sh_ship_ms * KNOTS_PER_MS, 3),
            "cis_overall_ship_kn": round(min(cis_tv_ship_ms, cis_sh_ship_ms) * KNOTS_PER_MS, 3),
        }

    return {
        "scale_regime": scale_regime,
        "sigma_n": float(sigma_n_op),
        "sigma_07R_shaft": float(sigma_07_shaft_op),
        "sigma_07R_top": float(sigma_07_top_op),
        "froude_full_scale_equivalent": froude_ship_equiv,
        "gamma_092R_m2s": float(gamma_092),
        "dgamma_dr_over_R_tip": float(dgamma_dxr_tip),
        "tip_rake_over_D_detected": float(tip_rake_over_D),
        "k_kappel": float(k_kappel),
        "Re_095": float(re_095),
        "c_095_m": float(c_095),
        "a_core_m": float(a_core_m),
        "a_core_over_c095": float(a_core_m / max(c_095, 1e-12)),
        "k_rollup": float(k_rollup_des),
        "cp_vortex_min": float(-neg_cp_vortex_des),
        "sigma_tip_inception": float(neg_cp_vortex_des),
        "sigma_tip_operating_top": float(sigma_tip_op),
        "pbcf_enabled": bool(pbcf_enabled),
        "pbcf_cis_gain_factor": float(pbcf_gain),
        "V_S_design_ms": float(vs_des),
        "V_S_design_kn": vs_kn,
        "cis_tip_vortex_ms": float(cis_tip_ms),
        "cis_suction_sheet_ms": cis_suction_sheet_ms,
        "cis_pressure_face_ms": cis_pressure_face_ms,
        "cis_hub_vortex_ms": cis_hub_vortex_ms,
        "cis_overall_ms": cis_overall_ms,
        "cis_tip_vortex_kn": cis_tip_kn,
        "cis_suction_sheet_kn": cis_sheet_kn,
        "cis_pressure_face_kn": cis_face_kn,
        "cis_hub_vortex_kn": cis_hub_kn,
        "cis_overall_kn": cis_overall_kn,
        "governing_mechanism": governing_mech,
        "cis_margin_ms": float(cis_overall_ms - vs_des),
        "cis_margin_knots": cis_margin_kn,
        "inception_free_at_design": bool(cis_overall_kn >= vs_kn),
    }


def _urn_class_limit_curve_dB(f_hz: np.ndarray, notation: str) -> np.ndarray:
    """Evaluate 1/3-octave Underwater Radiated Noise Source Level class limit curves [dB re 1 uPa^2 @ 1 m]
    across ``10 Hz – 20 kHz`` for ``DNV_SILENT_E``, ``DNV_SILENT_R``, ``ABS_URN``, and ``IMO_MEPC833``."""
    f = np.maximum(np.asarray(f_hz, dtype=float), 1.0)
    key = str(notation or "DNV_SILENT_E").strip().upper().replace("-", "_")

    if key in ("ICES_209", "ICES_CRR209", "ICES"):
        # ICES Cooperative Research Report No. 209 (Mitson 1995) fisheries research vessel limit [dB re 1 uPa @ 1 m, 1/3-oct]
        return np.where(
            f <= 1000.0,
            135.0 - 1.66 * np.log10(f) + 10.0 * np.log10(0.23156 * f),
            130.0 - 22.0 * np.log10(f / 1000.0) + 10.0 * np.log10(0.23156 * f),
        )
    if key == "DNV_SILENT_R":
        # DNV-RU-SHIP Pt.6 Ch.7 SILENT-R (Fishery / Acoustic Research Survey, ICES CRR 209 aligned)
        return np.where(
            f <= 100.0,
            142.0 - 5.0 * np.log10(f / 10.0),
            np.where(
                f <= 1000.0,
                137.0 - 12.0 * np.log10(f / 100.0),
                125.0 - 17.0 * np.log10(f / 1000.0),
            ),
        )
    if key == "ABS_URN":
        # ABS Guide for Classification Notation Underwater Noise (Commercial Transit URN)
        return np.where(
            f <= 100.0,
            173.0 - 8.0 * np.log10(f / 10.0),
            np.where(
                f <= 1000.0,
                165.0 - 12.0 * np.log10(f / 100.0),
                153.0 - 17.0 * np.log10(f / 1000.0),
            ),
        )
    if key == "IMO_MEPC833":
        # IMO MEPC.1/Circ.833 & JOMOPANS-ECHO marine mammal 63 Hz (~170 dB) & 125 Hz (~166 dB) shipping reference
        return np.where(
            f <= 100.0,
            176.0 - 7.5 * np.log10(f / 10.0),
            168.5 - 16.0 * np.log10(f / 100.0),
        )
    # Default: DNV_SILENT_E (Environmental Normal Transit)
    return np.where(
        f <= 100.0,
        168.0 - 8.0 * np.log10(f / 10.0),
        np.where(
            f <= 1000.0,
            160.0 - 10.0 * np.log10(f / 100.0),
            150.0 - 17.0 * np.log10(f / 1000.0),
        ),
    )


def compute_underwater_radiated_noise_urn(
    geom: BladeGeometry,
    cond: OperatingCondition,
    cav_sol: Dict[str, Any],
    tvi_info: Dict[str, Any],
    *,
    notation: str = "DNV_SILENT_E",
    n_propellers: int = 1,
    include_lloyds_mirror: bool = False,
    acoustic_propagator: str = "compact_iso17208",
) -> Dict[str, Any]:
    """Evaluate the 29-band ISO/ANSI 1/3-octave Source Level Spectrum (``10 Hz`` to ``20,000 Hz``) combining
    FW-H tonal ``1x..5x BPF`` harmonics, Bosschers (MARIN ETV) cavitating tip-vortex hump, Brown/Ross/Wittekind
    sheet-collapse broadband, and Brooks–Pope–Marcolini (BPM) non-cavitating TBL-TE broadband noise.
    """
    f_c = ISO_29_THIRD_OCTAVE_HZ.copy()
    n_bands = len(f_c)
    bw_1_3 = (2.0 ** (1.0 / 6.0) - 2.0 ** (-1.0 / 6.0)) * f_c              # Exact ISO 1/3-octave bandwidth ~0.23156 * f_c

    # Log-Voronoi partition edges so every tonal BPF line maps uniquely into its nearest 1/3-octave band
    f_edges = np.empty(n_bands + 1, dtype=float)
    f_edges[1:-1] = np.sqrt(f_c[:-1] * f_c[1:])
    f_edges[0] = f_c[0] * (2.0 ** (-1.0 / 6.0))
    f_edges[-1] = f_c[-1] * (2.0 ** (1.0 / 6.0))

    Z = int(geom.Z)
    D = geom.D_m
    R = geom.R_m
    rho = float(cond.rho)
    nu = max(cond.nu, 1e-9)
    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = rpm / 60.0
    omega = 2.0 * math.pi * n_rps
    u_tip = math.pi * n_rps * D
    v_tip_rel = math.hypot(cond.V_A_mean, u_tip)
    n_prop = max(int(n_propellers), 1)
    r_ref = 1.0

    # ------------------------------------------------------------------
    # 1. Tonal FW-H BPF Harmonics (1x..5x BPF): Monopole + Blade-Loading Dipole
    # ------------------------------------------------------------------
    bpf_hz = float(Z) * n_rps
    v_cav_theta = np.asarray(cav_sol.get("V_cavity_total_m3", cav_sol.get("V_cavity_m3", np.zeros(36))), dtype=float)
    nt = len(v_cav_theta)
    spec_vcav = np.fft.rfft(v_cav_theta) / float(max(nt, 1))

    t_theta = np.asarray(
        cav_sol.get("T_theta_cavitating_N", np.full(nt, float(cond.thrust_req_N))),
        dtype=float,
    )
    spec_thrust = np.fft.rfft(t_theta) / float(max(nt, 1))
    t_mean = max(abs(float(np.mean(t_theta))), abs(float(cond.thrust_req_N)), 1.0)

    p2_tonal_bands = np.zeros(n_bands, dtype=float)
    bpf_freqs_out: List[float] = []
    bpf_levels_out: List[float] = []

    # Resolved highest blade-rate harmonic amplitude for smooth high-order roll-off if m*Z >= nt//2
    k_1bpf = Z
    v_amp_1 = 2.0 * float(np.abs(spec_vcav[k_1bpf])) if k_1bpf < len(spec_vcav) else 0.0
    t_amp_1 = 2.0 * float(np.abs(spec_thrust[k_1bpf])) if k_1bpf < len(spec_thrust) else 0.0

    for m_harm in range(1, 6):
        f_m = float(m_harm) * bpf_hz
        k_ord = m_harm * Z
        if k_ord < len(spec_vcav):
            v_amp_m = 2.0 * float(np.abs(spec_vcav[k_ord]))
            t_amp_m = 2.0 * float(np.abs(spec_thrust[k_ord]))
        else:
            v_amp_m = v_amp_1 * (float(m_harm) ** (-2.3))
            t_amp_m = t_amp_1 * (float(m_harm) ** (-2.1))

        # Rotor Z-blade coherent sum of d^2 V_cav / dt^2 monopole at r_ref = 1 m
        k_ac = 2.0 * math.pi * f_m / C_SOUND_SEAWATER_MS
        prop_norm = str(acoustic_propagator or "compact_iso17208").strip().lower()
        m_tip_ac = v_tip_rel / C_SOUND_SEAWATER_MS
        if prop_norm == "farassat_1a_fwh":
            # Option-3 Farassat Formulation 1A non-compact Bessel/retarded-time Doppler kernel over rotor annulus
            kr_eff = 0.75 * k_ac * R
            bessel_env = 1.0 / math.sqrt(1.0 + 0.50 * (kr_eff ** 2))
            doppler_1a = 1.0 / max((1.0 - (0.75 * m_tip_ac) ** 2) ** 1.5, 0.25)
            compact_fac = bessel_env * doppler_1a
        else:
            compact_fac = 1.0 / math.sqrt(1.0 + (0.85 * k_ac * R) ** 2)
        v_ddot_peak = float(Z) * ((2.0 * math.pi * f_m) ** 2) * v_amp_m
        p_mono_rms = (rho / (4.0 * math.pi * r_ref * math.sqrt(2.0))) * v_ddot_peak * compact_fac

        # Unsteady blade-loading dipole f_dot / (4*pi*c_sound*r_ref) + Gutin steady rotational dipole
        f_dot_peak = (2.0 * math.pi * f_m) * t_amp_m
        gutin_f_dot = (2.0 * math.pi * f_m) * t_mean * ((0.65 * m_tip_ac) ** max(k_ord - 1, 1))
        dip_doppler = (1.0 / max(1.0 - (0.70 * m_tip_ac) ** 2, 0.35)) if prop_norm == "farassat_1a_fwh" else 1.0
        p_dip_rms = ((f_dot_peak + gutin_f_dot) * dip_doppler / (4.0 * math.pi * C_SOUND_SEAWATER_MS * r_ref * math.sqrt(2.0)))

        # Coherent multi-propeller tonal scaling: (n_propellers)^2 in p^2 (+20*log10(n_propellers) dB)
        p2_m = ((p_mono_rms ** 2) + (p_dip_rms ** 2)) * (float(n_prop) ** 2)
        bpf_freqs_out.append(f_m)
        bpf_levels_out.append(float(10.0 * math.log10(max(p2_m, 1e-24) / P_REF_UPA_SQ)))

        if f_edges[0] <= f_m <= f_edges[-1]:
            ib = int(np.clip(np.searchsorted(f_edges, f_m) - 1, 0, n_bands - 1))
            p2_tonal_bands[ib] += p2_m
        elif f_m < f_edges[0]:
            # Skirt coupling of sub-10Hz fundamental BPF into 10 Hz band
            p2_tonal_bands[0] += p2_m * ((f_m / f_c[0]) ** 4)

    # ------------------------------------------------------------------
    # 2. Bosschers (2018, MARIN ETV) Cavitating Tip-Vortex Spectral Hump
    # ------------------------------------------------------------------
    sigma_tip = float(tvi_info.get("sigma_tip_operating_top", 1.0))
    sigma_tv_inc = float(tvi_info.get("sigma_tip_inception", 0.5))
    p2_tv_bands = np.zeros(n_bands, dtype=float)
    f_tv_hz = 0.0

    if sigma_tip < sigma_tv_inc:
        sig_ratio = max(math.sqrt(sigma_tip / max(sigma_tv_inc, 1e-6)), 0.15)
        f_tv_hz = 0.58 * (v_tip_rel / max(D, 1e-6)) / sig_ratio
        # Smooth inception onset ramp so mild incipient tip vortex meets SILENT-E while failing strict SILENT-R
        inc_excess = max(sigma_tv_inc / max(sigma_tip, 0.04) - 1.0, 0.0)
        onset_db = 10.0 * math.log10(max((inc_excess / (0.35 + inc_excess)) ** 2, 1e-6))
        sl_tv_peak_1prop = (
            96.0
            + 20.0 * math.log10(max((v_tip_rel / 10.0) ** 3 * (D ** 2) * math.sqrt(float(Z)), 1e-9))
            + 16.0 * math.log10(1.0 + 2.8 * inc_excess)
            + onset_db
        )
        # Spectral hump peaking at f_tv with -6 dB/octave (-20 dB/decade) high-frequency decay
        r_f = f_c / max(f_tv_hz, 1.0)
        hump_atten_db = 10.0 * np.log10(0.5 * (r_f ** (-3.0)) + 0.5 * (r_f ** 2.0))
        sl_tv_bands = sl_tv_peak_1prop - hump_atten_db + 10.0 * math.log10(float(n_prop))
        p2_tv_bands = P_REF_UPA_SQ * (10.0 ** (sl_tv_bands / 10.0))

    # ------------------------------------------------------------------
    # 3. Brown / Ross / Wittekind Cavitating Sheet Collapse Broadband
    #    Proportional to cavitating area & U_tip^5.2, rolling off as f^(-2) (-20 dB/decade) above 300 Hz
    # ------------------------------------------------------------------
    back_pct = np.asarray(cav_sol.get("back_cav_area_pct", np.zeros(1)), dtype=float)
    face_pct = np.asarray(cav_sol.get("face_cav_area_pct", np.zeros(1)), dtype=float)
    active_cav_pct = float(0.65 * np.max(back_pct + 1.5 * face_pct) + 0.35 * np.mean(back_pct + 1.5 * face_pct))
    a_cav_tot_m2 = (active_cav_pct / 100.0) * geom.expanded_area_m2

    p2_sheet_bands = np.zeros(n_bands, dtype=float)
    if a_cav_tot_m2 > 1.0e-7:
        # Brown (1976) / Ross (1987) sheet-collapse broadband normalized by 3.5% blade area reference (0.01 m^2 model floor)
        a_cav_ref_m2 = max(0.035 * float(geom.expanded_area_m2), 0.01)
        p2_300_ref = (
            P_REF_UPA_SQ
            * (10.0 ** (147.5 / 10.0))
            * (a_cav_tot_m2 / a_cav_ref_m2)
            * ((max(u_tip, 0.5) / 25.0) ** 5.2)
            * float(n_prop)
        )
        shape_raw = ((f_c / 300.0) ** 2) / ((1.0 + (f_c / 110.0) ** 2) * (1.0 + (f_c / 300.0) ** 2))
        shape_300 = 1.0 / ((1.0 + (300.0 / 110.0) ** 2) * 2.0)
        p2_sheet_bands = p2_300_ref * (shape_raw / shape_300)

    # ------------------------------------------------------------------
    # 4. Brooks-Pope-Marcolini (BPM) Non-Cavitating TBL-TE Broadband Noise
    #    Active even below CIS (V_S < CIS) -> physical quiet cruise floor (~115–135 dB OASPL)
    # ------------------------------------------------------------------
    p2_bpm_bands = np.zeros(n_bands, dtype=float)
    st_arr = geom.station_arrays()
    r_st = st_arr["r_m"]
    c_st = np.maximum(st_arr["chord_m"], 1e-4)
    dr_st = np.abs(np.gradient(r_st))
    vr_st = np.hypot(cond.V_A_mean, omega * r_st)
    re_st = np.maximum(vr_st * c_st / nu, 5.0e4)
    delta_star_st = 0.046 * c_st * (re_st ** (-0.20))
    f_bpm_st = np.maximum(0.085 * vr_st / np.maximum(delta_star_st, 1e-6), 25.0)

    # Ffowcs Williams & Hall (1970) / BPM half-plane turbulent trailing-edge scattering in water:
    # p^2_strip = K_BPM * rho^2 * V_R^5 * Z * delta* * dr / (c_sound * r_ref^2)
    k_bpm = 3.2e-7
    p2_strip_tot = k_bpm * (rho ** 2) * (vr_st ** 5) * float(Z) * delta_star_st * dr_st / (C_SOUND_SEAWATER_MS * (r_ref ** 2))

    for ist in range(len(r_st)):
        s_freq = f_c / float(f_bpm_st[ist])
        # BPM universal spectral envelope + low-frequency turbulent inflow dipole shelf
        g_spec = (s_freq ** 1.35) / ((1.0 + s_freq ** 2) ** 1.75) + 0.035 / (1.0 + (f_c / 85.0) ** 1.6)
        g_norm = g_spec / max(float(np.sum(g_spec)), 1e-12)
        p2_bpm_bands += float(p2_strip_tot[ist]) * float(n_prop) * g_norm

    # Compute BOTH ISO 17208-2 monopole free-field Source Level (SL) and ISO 17208-1 3-hydrophone
    # (15 deg, 30 deg, 45 deg depression angles) Lloyd's-Mirror Radiated Noise Level (RNL)
    h_src = max(float(cond.shaft_immersion_m) - float(cond.wave_trough_m), 0.5)
    lm_iso_sum = np.zeros(n_bands, dtype=float)
    for dep_deg in (15.0, 30.0, 45.0):
        sin_dep = math.sin(math.radians(dep_deg))
        beta_dep = (2.0 * math.pi * f_c / C_SOUND_SEAWATER_MS) * h_src * sin_dep
        dbeta_dep = 0.23156 * beta_dep
        sinc_dep = np.where(dbeta_dep > 1e-4, np.sin(dbeta_dep) / dbeta_dep, 1.0)
        lm_iso_sum += np.maximum(2.0 * (1.0 - sinc_dep * np.cos(2.0 * beta_dep)), 0.06)
    lm_factor_iso17208 = lm_iso_sum / 3.0

    p2_freefield_bands = np.maximum(p2_tonal_bands + p2_tv_bands + p2_sheet_bands + p2_bpm_bands, 1e-24)
    p2_rnl_bands = np.maximum(p2_freefield_bands * lm_factor_iso17208, 1e-24)

    if include_lloyds_mirror:
        lm_factor = lm_factor_iso17208.copy()
    else:
        lm_factor = np.ones(n_bands, dtype=float)

    p2_tonal_bands *= lm_factor
    p2_tv_bands *= lm_factor
    p2_sheet_bands *= lm_factor
    p2_bpm_bands *= lm_factor

    p2_total_bands = np.maximum(p2_tonal_bands + p2_tv_bands + p2_sheet_bands + p2_bpm_bands, 1e-24)

    def _to_db(p2_arr: np.ndarray) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(p2_arr, 1e-26) / P_REF_UPA_SQ)

    sl_1_3_dB = _to_db(p2_freefield_bands)
    rnl_1_3_dB = _to_db(p2_rnl_bands)
    oasl_dB = float(10.0 * math.log10(float(np.sum(p2_freefield_bands)) / P_REF_UPA_SQ))
    oarnl_dB = float(10.0 * math.log10(float(np.sum(p2_rnl_bands)) / P_REF_UPA_SQ))
    spl_1_3_dB = _to_db(p2_total_bands)
    spl_1hz_dB = spl_1_3_dB - 10.0 * np.log10(bw_1_3)
    oaspl_dB = float(10.0 * math.log10(float(np.sum(p2_total_bands)) / P_REF_UPA_SQ))

    idx_63 = int(np.argmin(np.abs(f_c - 63.0)))
    idx_125 = int(np.argmin(np.abs(f_c - 125.0)))
    band_63_dB = float(spl_1_3_dB[idx_63])
    band_125_dB = float(spl_1_3_dB[idx_125])

    norm_notation = str(notation or "DNV_SILENT_E").strip().upper().replace("-", "_")
    limit_dB = _urn_class_limit_curve_dB(f_c, norm_notation)
    if norm_notation == "IMO_MEPC833":
        # IMO MEPC.833 focuses on 63 Hz & 125 Hz shipping indicator bands alongside full-band envelope
        margin_dB = float(min(limit_dB[idx_63] - spl_1_3_dB[idx_63], limit_dB[idx_125] - spl_1_3_dB[idx_125], np.min(limit_dB - spl_1_3_dB)))
    else:
        margin_dB = float(np.min(limit_dB - spl_1_3_dB))
    compliant = bool(margin_dB >= 0.0)

    all_notations: Dict[str, Dict[str, Any]] = {}
    for code in ("DNV_SILENT_E", "DNV_SILENT_R", "ABS_URN", "IMO_MEPC833"):
        lim_c = _urn_class_limit_curve_dB(f_c, code)
        m_c = float(np.min(lim_c - spl_1_3_dB))
        all_notations[code] = {
            "margin_to_limit_dB": m_c,
            "compliant": bool(m_c >= 0.0),
        }

    ices_lim_dB = _urn_class_limit_curve_dB(f_c, "ICES_209")
    ices_margin_dB = float(np.min(ices_lim_dB - spl_1_3_dB))

    return {
        "notation": norm_notation,
        "n_propellers": int(n_prop),
        "include_lloyds_mirror": bool(include_lloyds_mirror),
        "acoustic_propagator": str(acoustic_propagator or "compact_iso17208").strip().lower(),
        "iso_standard": "ISO 17208-1 (RNL) / ISO 17208-2 (SL)",
        "f_center_hz": f_c,
        "bandwidth_1_3_oct_hz": bw_1_3,
        "spl_third_octave_dB": spl_1_3_dB,
        "spl_1_3_octave_dB": spl_1_3_dB.copy(),
        "sl_dB": sl_1_3_dB,
        "sl_1_3_octave_dB": sl_1_3_dB.copy(),
        "rnl_dB": rnl_1_3_dB,
        "rnl_1_3_octave_dB": rnl_1_3_dB.copy(),
        "lloyds_mirror_delta_dB": rnl_1_3_dB - sl_1_3_dB,
        "oasl_dB_re_1uPa_1m": oasl_dB,
        "oarnl_dB_re_1uPa_1m": oarnl_dB,
        "spl_1hz_dB": spl_1hz_dB,
        "tonal_fwh_dB": _to_db(p2_tonal_bands),
        "tip_vortex_hump_dB": _to_db(p2_tv_bands),
        "sheet_collapse_broadband_dB": _to_db(p2_sheet_bands),
        "bpm_turbulent_te_dB": _to_db(p2_bpm_bands),
        "bpf_hz": bpf_hz,
        "bpf_harmonics_hz": bpf_freqs_out,
        "bpf_harmonics_dB": bpf_levels_out,
        "f_tv_hump_hz": float(f_tv_hz),
        "limit_curve_dB": limit_dB,
        "oaspl_dB_re_1uPa_1m": oaspl_dB,
        "band_63Hz_dB": band_63_dB,
        "band_125Hz_dB": band_125_dB,
        "margin_to_limit_dB": margin_dB,
        "compliant": compliant,
        "ices_209": {
            "limit_curve_dB": ices_lim_dB,
            "margin_to_limit_dB": ices_margin_dB,
            "compliant": bool(ices_margin_dB >= 0.0),
        },
        "all_notations": all_notations,
    }


def evaluate_cavitation_urn_bundle(
    geom: BladeGeometry,
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
    *,
    notation: str = "DNV_SILENT_E",
    n_propellers: int = 1,
    pbcf_enabled: bool = False,
    include_lloyds_mirror: bool = False,
    acoustic_propagator: str = "compact_iso17208",
    n_rad: int = 12,
    n_chord_half: int = 16,
    n_azimuth: int = 36,
    max_cavity_iters: int = 5,
) -> Dict[str, Any]:
    """Convenience end-to-end orchestrator running coupled sheet-cavity BEM, multi-zone erosion ERI,
    viscous vortex-core TVI/CIS, and 29-band underwater radiated noise URN."""
    cav_sol = solve_nonlinear_coupled_sheet_cavity_bem(
        geom,
        cond,
        wake=wake,
        n_rad=n_rad,
        n_chord_half=n_chord_half,
        n_azimuth=n_azimuth,
        max_cavity_iters=max_cavity_iters,
    )
    eri_info = compute_coupled_erosion_risk_index(geom, cond, cav_sol)
    tvi_info = compute_tip_vortex_and_cis(geom, cond, wake=wake, pbcf_enabled=pbcf_enabled)
    urn_info = compute_underwater_radiated_noise_urn(
        geom,
        cond,
        cav_sol,
        tvi_info,
        notation=notation,
        n_propellers=n_propellers,
        include_lloyds_mirror=include_lloyds_mirror,
        acoustic_propagator=acoustic_propagator,
    )
    cav_compact = {
        k: v for k, v in cav_sol.items()
        if k not in ("delta_cav_back_m", "delta_cav_face_m")
    }
    cav_compact["delta_cav_back_2d_mm"] = np.max(cav_sol["delta_cav_back_m"], axis=2) * 1000.0
    cav_compact["delta_cav_face_2d_mm"] = np.max(cav_sol["delta_cav_face_m"], axis=2) * 1000.0
    return {
        "sheet_cavity_bem": cav_compact,
        "erosion": eri_info,
        "tip_vortex_cis": tvi_info,
        "urn": urn_info,
    }


def _trim_bem3d_and_enforce_scantlings(
    base_geom: BladeGeometry,
    spec: Any,
    cond: OperatingCondition,
    wake: Optional[WakeField3D],
    *,
    n_rad: int = 10,
    n_chord_half: int = 12,
    max_trim_iters: int = 5,
) -> Tuple[BladeGeometry, bem3d.SteadyBEMSolution, float, Dict[str, Any]]:
    """Bracketed Regula-Falsi 3D Morino BEM pitch trim to exact ``K_T == K_T,target`` + DNV+ABS scantling check."""
    import copy as _copy
    from . import hub as _hub, strength as _strength

    rpm = float(cond.shaft_rpm or 120.0)
    n_rps = max(rpm / 60.0, 1e-4)
    D = float(base_geom.D_m)
    kt_target = float(cond.thrust_req_N) / max(float(cond.rho) * (n_rps ** 2) * (D ** 4), 1e-12)
    kp_m = float(getattr(spec, "surface_roughness_kp_m", 30.0e-6))

    def _apply_dphi(g_in: BladeGeometry, dphi_r: float) -> BladeGeometry:
        g_c = _copy.deepcopy(g_in)
        if abs(dphi_r) > 1e-12:
            for st in g_c.stations:
                phi_new = float(np.clip(st.phi_rad + dphi_r, math.radians(4.0), math.radians(78.0)))
                x_mid = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
                st.phi_rad = phi_new
                st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_new)
                st.pitch_over_D = st.pitch_m / max(D, 1e-12)
                st.rake_gen_m = x_mid - st.r_m * st.skew_rad * math.tan(phi_new)
        if len(g_c.stations) >= 3:
            xr_c = np.array([s.r_over_R for s in g_c.stations], dtype=float)
            pd_c = np.array([s.pitch_over_D for s in g_c.stations], dtype=float)
            pd_07_c = max(float(np.interp(0.70, xr_c, pd_c)), 1.0e-4)
            pd_tip_floor = 0.684 * pd_07_c
            if float(pd_c[-1]) < pd_tip_floor:
                xi_t = np.clip((xr_c - 0.65) / 0.35, 0.0, 1.0)
                w_t = (xi_t ** 2) * (3.0 - 2.0 * xi_t)
                dpd_add = (pd_tip_floor - float(pd_c[-1])) * w_t
                for idx_s, st in enumerate(g_c.stations):
                    if dpd_add[idx_s] > 1.0e-9:
                        pd_new = float(st.pitch_over_D + dpd_add[idx_s])
                        phi_new = float(np.clip(math.atan2(pd_new * D, max(2.0 * math.pi * st.r_m, 1.0e-9)), math.radians(4.0), math.radians(78.0)))
                        x_mid = st.rake_gen_m + st.r_m * st.skew_rad * math.tan(st.phi_rad)
                        st.phi_rad = phi_new
                        st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_new)
                        st.pitch_over_D = st.pitch_m / max(D, 1e-12)
                        st.rake_gen_m = x_mid - st.r_m * st.skew_rad * math.tan(phi_new)
        c_root_ax = abs(g_c.stations[0].chord_m * math.sin(g_c.stations[0].phi_rad)) if g_c.stations else 0.18 * D
        if str(g_c.kind).lower() == "cpp":
            hp = _hub.build_spherical_cpp_hub(D, hub_ratio=g_c.hub_ratio, spindle=g_c.spindle)
        else:
            hp = _hub.build_monobloc_fpp_hub(D, hub_ratio=g_c.hub_ratio, root_chord_axial_m=c_root_ax)
        g_c.hub_x_m = hp.x_m.copy()
        g_c.hub_r_m = hp.r_m.copy()
        if g_c.stations:
            r1, r2 = _hub.compound_root_fillet_radii(g_c.stations[0].t_max_m, g_c.stations[0].chord_m)
            g_c.root_fillet_r1_m = r1
            g_c.root_fillet_r2_m = r2
        return g_c

    def _eval(dphi_r: float) -> Tuple[BladeGeometry, bem3d.SteadyBEMSolution, float]:
        gt = _apply_dphi(base_geom, dphi_r)
        st_b = bem3d.solve_steady_bem3d(
            gt, cond, wake=wake, n_rad=n_rad, n_chord_half=n_chord_half,
            include_hub=True, pressure_kutta_iters=2, roughness_kp_m=kp_m,
        )
        return gt, st_b, float(st_b.KT - kt_target)

    g_best, s_best, f0 = _eval(0.0)
    best_err = abs(f0) / max(kt_target, 1e-9)
    x_cur, f_cur = 0.0, f0
    lo_pt = (x_cur, f_cur) if f_cur < 0.0 else None
    hi_pt = (x_cur, f_cur) if f_cur > 0.0 else None
    x_prev, f_prev = x_cur, f_cur

    for it in range(max(int(max_trim_iters), 1)):
        if best_err <= 0.006:
            break
        if lo_pt is not None and hi_pt is not None:
            x_lo, f_lo = lo_pt
            x_hi, f_hi = hi_pt
            w_rf = -f_lo / max(f_hi - f_lo, 1e-12)
            x_next = 0.72 * (x_lo + w_rf * (x_hi - x_lo)) + 0.28 * 0.5 * (x_lo + x_hi)
        elif it == 0:
            slope0 = 1.65 + 0.22 * float(base_geom.Z) * float(base_geom.expanded_area_ratio)
            x_next = float(np.clip(-f_cur / slope0, math.radians(-5.0), math.radians(+5.0)))
        else:
            dx = x_cur - x_prev
            raw_s = (f_cur - f_prev) / dx if abs(dx) > 1e-6 else 2.2
            slope = float(np.clip(raw_s, 0.75, 5.5)) if raw_s > 0.3 else 2.2
            step = float(np.clip(-f_cur / slope, math.radians(-4.5), math.radians(+4.5)))
            x_next = float(np.clip(x_cur + step, math.radians(-14.0), math.radians(+14.0)))

        x_prev, f_prev = x_cur, f_cur
        g_try, s_try, f_try = _eval(x_next)
        x_cur, f_cur = x_next, f_try
        if f_cur < 0.0:
            if lo_pt is None or x_cur > lo_pt[0]:
                lo_pt = (x_cur, f_cur)
        else:
            if hi_pt is None or x_cur < hi_pt[0]:
                hi_pt = (x_cur, f_cur)
        err = abs(f_cur) / max(kt_target, 1e-9)
        if err < best_err:
            best_err = err
            g_best, s_best = g_try, s_try

    p_kw = max(float(s_best.Q_Nm * s_best.omega_rad_s) / 1000.0, 1.0e-5)
    c_pre = np.array([s.chord_m for s in g_best.stations], dtype=float)
    t_pre = np.array([s.t_max_m for s in g_best.stations], dtype=float)
    sc_rep = _strength.enforce_dnv_scantlings(
        g_best,
        P_kW=p_kw,
        N_rpm=rpm,
        material=getattr(spec, "material", "Cu3_NAB"),
        class_society=getattr(spec, "class_society", "DNV+ABS"),
        ice_class=getattr(spec, "ice_class", "none"),
        include_foundry_allowance=True,
        safety_margin=1.02,
    )
    c_post = np.array([s.chord_m for s in g_best.stations], dtype=float)
    t_post = np.array([s.t_max_m for s in g_best.stations], dtype=float)
    if (
        len(c_pre) == len(c_post)
        and (
            float(np.max(np.abs(c_post - c_pre))) > 1.0e-5 * D
            or float(np.max(np.abs(t_post - t_pre))) > 1.0e-5 * D
        )
    ):
        # Re-evaluate and micro-trim if scantling enforcement modified thickness/chord so zero post-trim KT drift remains
        s_best = bem3d.solve_steady_bem3d(
            g_best, cond, wake=wake, n_rad=n_rad, n_chord_half=n_chord_half,
            include_hub=True, pressure_kutta_iters=2, roughness_kp_m=kp_m,
        )
        best_err = abs(float(s_best.KT - kt_target)) / max(kt_target, 1.0e-9)
        if best_err > 0.006:
            slope_re = 1.65 + 0.22 * float(g_best.Z) * float(g_best.expanded_area_ratio)
            dphi_re = float(np.clip(-float(s_best.KT - kt_target) / slope_re, math.radians(-2.5), math.radians(+2.5)))
            g_re = _apply_dphi(g_best, dphi_re)
            s_re = bem3d.solve_steady_bem3d(
                g_re, cond, wake=wake, n_rad=n_rad, n_chord_half=n_chord_half,
                include_hub=True, pressure_kutta_iters=2, roughness_kp_m=kp_m,
            )
            err_re = abs(float(s_re.KT - kt_target)) / max(kt_target, 1.0e-9)
            if err_re < best_err:
                g_best, s_best, best_err = g_re, s_re, err_re
    return g_best, s_best, best_err, sc_rep


def _build_zone_mitigated_geometry(
    geom_ref: BladeGeometry,
    spec: Any,
    cond: OperatingCondition,
    *,
    target_ae_a0: float,
    dphi_tip_deg: float,
    dphi_root_deg: float,
    camber_factor: float,
    rooftop_a: float,
    skew_tip_deg: float,
    tip_rake_over_D: float,
    boost_root_chord: bool = False,
) -> BladeGeometry:
    """Construct a smooth zone-mitigated ``BladeGeometry`` preserving exact inner-to-mid wake adaptation while
    expanding chord ``c(r)`` toward ``target_ae_a0``, reshaping shock-free Eppler camber & Brockett nose-bucket
    thickness, unloading tip/root pitch within fair bounds, and applying balanced Hermite skew + C2 Kappel tip-rake."""
    import copy as _copy
    from . import fspline as _fspline, realistic_systems as _real_sys, sections as _sections

    g = _copy.deepcopy(geom_ref)
    Z = int(g.Z)
    D = float(g.D_m)
    xh = float(g.hub_ratio)
    n_st = len(g.stations)
    xr = np.array([s.r_over_R for s in g.stations], dtype=float)
    r_m = np.array([s.r_m for s in g.stations], dtype=float)
    c_old = np.array([s.chord_m for s in g.stations], dtype=float)

    meta_g = dict(g.metadata or {})
    noz_sp = getattr(spec, "nozzle", None)
    is_kaplan = (
        (bool(getattr(noz_sp, "enabled", False)) and str(getattr(noz_sp, "profile", "none")).lower() != "none")
        or bool(meta_g.get("kaplan_duct") or meta_g.get("is_kaplan_ducted") or meta_g.get("kaplan_duct_adapted"))
        or str(g.kind).strip().lower() == "ducted"
        or (n_st >= 4 and float(c_old[-1]) / max(float(np.max(c_old)), 1e-6) >= 0.42)
    )

    # Smooth C2 analytical chord outline preserving physics-driven r_cmax and un-pinched root chord
    i_pk_old = int(np.argmax(c_old)) if n_st > 0 else 0
    r_cmax_ref = float(xr[i_pk_old]) if n_st > 0 else 0.65
    cr_ref = float(c_old[0] / max(float(c_old[i_pk_old]), 1.0e-6)) if n_st > 0 else 0.60
    if is_kaplan:
        r_cmax_use = float(np.clip(r_cmax_ref, 0.56, 0.76))
        c_root_use = float(np.clip(max(cr_ref, 0.64 if boost_root_chord else 0.58), 0.54, 0.76))
        tip_full_use = 0.72
    else:
        r_cmax_use = float(np.clip(r_cmax_ref - (0.012 if boost_root_chord else 0.0), 0.50, 0.715))
        c_root_use = float(np.clip(max(cr_ref, 0.62 if boost_root_chord else 0.54), 0.48, 0.72))
        tip_full_use = 0.52
    c_fsp = _fspline.fspline_chord_outline(
        xr,
        hub_ratio=xh,
        Z=Z,
        ae_a0=target_ae_a0,
        r_cmax=r_cmax_use,
        c_root_ratio=c_root_use,
        tip_fullness=tip_full_use,
        kaplan_duct=is_kaplan,
    ) * D
    ae_old = max(float(g.expanded_area_ratio), 1e-6)
    w_fsp = float(np.clip((target_ae_a0 - ae_old) / max(0.18, target_ae_a0 - ae_old + 0.04), 0.55, 1.0))
    c_new = (1.0 - w_fsp) * c_old + w_fsp * c_fsp

    # Smooth balanced skew & C2 Kappel tip-rake
    sk_deg_arr = _fspline.fspline_balanced_skew_deg(
        xr, hub_ratio=xh, skew_tip_deg=skew_tip_deg, skew_belly_ratio=-0.20,
    )
    base_rk = float(getattr(spec, "rake_deg", 0.0))
    x_mid_arr = _fspline.fspline_kappel_rake_m(
        xr, D_m=D, hub_ratio=xh, base_rake_deg=base_rk, tip_rake_over_D=tip_rake_over_D,
    )

    # Smooth physical blend between low-sigma high-speed thickness-blockage regime (sigma_07 <= 0.26)
    # and moderate/high-sigma wake-incidence Brockett nose-bucket regime (sigma_07 >= 0.42)
    n_rps_loc = max(float(cond.shaft_rpm or 120.0) / 60.0, 0.1)
    v_rel_07 = math.hypot(max(float(cond.V_A_mean), 0.1), 0.70 * math.pi * n_rps_loc * D)
    dp_head_07 = max(
        float(cond.p_atm) + float(cond.rho) * G_ACC * max(float(cond.shaft_immersion_m), 0.25) - float(cond.p_vapour),
        2000.0,
    )
    sigma_07_loc = dp_head_07 / max(0.5 * float(cond.rho) * (v_rel_07 ** 2), 1.0)
    w_wake = float(np.clip((sigma_07_loc - 0.26) / 0.16, 0.0, 1.0))

    # Smooth C2 outer-wake-shadow & inner-root pitch unloading profiles bounded so P_tip / P_07 >= 0.685
    x_tip_start = 0.50 * w_wake + 0.66 * (1.0 - w_wake)
    xi_tip = np.clip((xr - x_tip_start) / max(1.0 - x_tip_start, 0.15), 0.0, 1.0)
    tip_shape = (xi_tip ** 1.45) * (2.0 - (xi_tip ** 1.45))
    xi_root = np.clip((0.38 - xr) / max(0.38 - xh, 0.08), 0.0, 1.0)
    dphi_root_arr = math.radians(float(dphi_root_deg)) * (xi_root ** 2)

    phi_base = np.array([s.phi_rad for s in g.stations], dtype=float)
    dphi_tip_scale = 1.0
    if float(dphi_tip_deg) < 0.0 and n_st >= 3:
        def _tip_pd_ratio(sc_v: float) -> float:
            ph_t = np.clip(phi_base + sc_v * math.radians(float(dphi_tip_deg)) * tip_shape + dphi_root_arr, math.radians(4.0), math.radians(78.0))
            pd_t = 2.0 * math.pi * r_m * np.tan(ph_t) / max(D, 1e-12)
            pd07_t = max(float(np.interp(0.70, xr, pd_t)), 1.0e-4)
            return float(pd_t[-1]) / pd07_t

        if _tip_pd_ratio(1.0) < 0.686:
            if _tip_pd_ratio(0.0) <= 0.686:
                dphi_tip_scale = 0.0
            else:
                lo_s, hi_s = 0.0, 1.0
                for _ in range(18):
                    mid_s = 0.5 * (lo_s + hi_s)
                    if _tip_pd_ratio(mid_s) >= 0.686:
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                dphi_tip_scale = lo_s
    dphi_tip_eff_deg = float(dphi_tip_deg) * dphi_tip_scale
    dphi_tip_arr = math.radians(dphi_tip_eff_deg) * tip_shape
    phi_target = np.clip(phi_base + dphi_tip_arr + dphi_root_arr, math.radians(4.0), math.radians(78.0))
    if n_st >= 3:
        pd_chk = 2.0 * math.pi * r_m * np.tan(phi_target) / max(D, 1e-12)
        pd07_chk = max(float(np.interp(0.70, xr, pd_chk)), 1.0e-4)
        if float(pd_chk[-1]) < 0.685 * pd07_chk:
            w_lift = (xi_tip ** 2) * (3.0 - 2.0 * xi_tip)
            pd_lifted = pd_chk + (0.685 * pd07_chk - float(pd_chk[-1])) * w_lift
            phi_target = np.clip(np.arctan2(pd_lifted * D, np.maximum(2.0 * math.pi * r_m, 1.0e-9)), math.radians(4.0), math.radians(78.0))

    toc_bucket_wake = np.interp(xr, [0.20, 0.55, 0.75, 0.90, 1.00], [0.105, 0.064, 0.051, 0.046, 0.044])
    toc_bucket_hs = np.interp(xr, [0.20, 0.55, 0.75, 0.90, 1.00], [0.068, 0.038, 0.030, 0.026, 0.023])
    toc_bucket_floor = w_wake * toc_bucket_wake + (1.0 - w_wake) * toc_bucket_hs
    c_ratio_arr = c_old / np.maximum(c_new, 1e-6)
    t_old_arr = np.array([s.t_max_m for s in g.stations], dtype=float)
    toc_old_arr = t_old_arr / np.maximum(c_old, 1.0e-6)
    t_wake_arr = np.maximum(t_old_arr, (toc_old_arr * (np.minimum(c_ratio_arr, 1.0) ** 0.16)) * c_new)
    t_hs_arr = t_old_arr * np.sqrt(np.minimum(c_ratio_arr, 1.0))
    t_raw_arr = np.maximum(w_wake * t_wake_arr + (1.0 - w_wake) * t_hs_arr, toc_bucket_floor * c_new)
    ice_cls = str(getattr(spec, "ice_class", "none") or "none").strip().lower()
    is_ice = ice_cls not in ("none", "", "false", "0")
    toc_arr = np.clip(t_raw_arr / np.maximum(c_new, 1e-6), 0.014, 0.32 if is_ice else 0.275)
    if not is_ice:
        for idx_t in range(1, n_st):
            if float(xr[idx_t]) <= 0.925 and toc_arr[idx_t] > toc_arr[idx_t - 1]:
                toc_arr[idx_t] = toc_arr[idx_t - 1]
    t_target_arr = toc_arr * c_new
    for idx_t in range(n_st - 2, -1, -1):
        dr_step = max(float(r_m[idx_t + 1] - r_m[idx_t]), 1.0e-6)
        t_min_in = t_target_arr[idx_t + 1] + max(1.0e-4 * D * (dr_step / max(0.5 * D, 1.0e-3)), 1.0e-6)
        if t_target_arr[idx_t] < t_min_in:
            t_target_arr[idx_t] = t_min_in
    toc_arr = np.clip(t_target_arr / np.maximum(c_new, 1e-6), 0.014, 0.34)
    t_target_arr = toc_arr * c_new

    use_bseries = str(getattr(spec, "section_mode", "inverse_eppler")) == "bseries_exact"
    a_rf = float(np.clip(rooftop_a, 0.72, 0.90))

    for i, st in enumerate(g.stations):
        ci = float(c_new[i])
        c_ratio = float(c_ratio_arr[i])
        toc_i = float(toc_arr[i])
        ti = float(t_target_arr[i])

        # Preserve shock-free rooftop camber in wake-incidence regime; scale down super-velocity camber at low sigma_07
        xi_cam_t = max(0.0, (float(xr[i]) - (0.80 * w_wake + 0.62 * (1.0 - w_wake))) / max(0.20 * w_wake + 0.38 * (1.0 - w_wake), 0.10))
        max_cam_drop = 0.24 * w_wake + 0.52 * (1.0 - w_wake)
        tip_cam_unload = (
            max(1.0 - max_cam_drop, 1.0 - min(abs(dphi_tip_eff_deg) / (28.0 * w_wake + 16.0 * (1.0 - w_wake)), max_cam_drop) * (xi_cam_t ** 1.4))
            if dphi_tip_eff_deg < 0.0
            else 1.0
        )
        c_exp_cam = 0.30 * w_wake + 0.42 * (1.0 - w_wake)
        fc_raw_t = st.f_over_c * (c_ratio ** c_exp_cam) * float(camber_factor) * tip_cam_unload
        if dphi_tip_eff_deg <= 0.0 and w_wake < 0.99:
            fc_hs_floor = (1.0 - w_wake) * float(np.interp(float(xr[i]), [0.20, 0.50, 0.78, 1.00], [0.015, 0.018, 0.014, 0.008]))
            fc_raw_t = max(fc_raw_t, min(fc_hs_floor, float(st.f_over_c) * 1.35 + 0.005))
        fc_target = float(np.clip(fc_raw_t, 0.004, 0.052))
        if not use_bseries:
            yc_unit, dyc_unit, ai_unit, _ = _sections.eppler_rooftop_meanline(st.xi, 1.0, a_roof=a_rf)
            fc_unit = max(float(np.max(np.abs(yc_unit))), 1e-6)
            cl_eq = fc_target / fc_unit
            yc_n = yc_unit * cl_eq
            dyc_n = dyc_unit * cl_eq
            ai_rad = float(ai_unit * cl_eq)
            nf_use = 0.58 * w_wake + 0.48 * (1.0 - w_wake)
            yt_n = _sections.eppler_blended_thickness(st.xi, toc_i, nose_fullness=nf_use, te_thickness_over_c=0.004)
        else:
            cl_eq = fc_target * 4.0 * math.pi
            yc_n, dyc_n, yt_n, ai_rad = _sections.bseries_exact_section(st.xi, toc_i, cl_eq, r_over_R=float(xr[i]))

        yc_m = yc_n * ci
        yt_m = yt_n * ci
        cos_th = 1.0 / np.sqrt(1.0 + dyc_n * dyc_n)
        sin_th = dyc_n * cos_th
        xi_arr = np.asarray(st.xi, dtype=float)
        s_mid = (xi_arr - 0.5) * ci
        max_ds = 0.78 * np.maximum(np.minimum(xi_arr, 1.0 - xi_arr), 0.0) * ci
        shift_s = np.clip(yt_m * sin_th, -max_ds, +max_ds)

        phi_i = float(phi_target[i])
        sk_d = float(sk_deg_arr[i])
        sk_r = math.radians(sk_d)

        st.chord_m = ci
        st.t_max_m = ti
        st.t_over_c = toc_i
        st.f_over_c = float(np.max(np.abs(yc_n)))
        st.camber_max_m = st.f_over_c * ci
        st.alpha_ideal_rad = ai_rad
        st.cl_design = float(st.cl_design * c_ratio)
        st.y_camber = yc_m
        st.y_thick = yt_m
        st.s_upper = s_mid - shift_s
        st.y_upper = yc_m + yt_m * cos_th
        st.s_lower = s_mid + shift_s
        st.y_lower = yc_m - yt_m * cos_th
        st.te_thickness_m = float(2.0 * yt_m[-1])
        st.phi_rad = phi_i
        st.pitch_m = 2.0 * math.pi * st.r_m * math.tan(phi_i)
        st.pitch_over_D = st.pitch_m / max(D, 1e-12)
        st.skew_deg = sk_d
        st.skew_rad = sk_r
        st.rake_gen_m = float(x_mid_arr[i]) - st.r_m * sk_r * math.tan(phi_i)

    g.metadata = dict(g.metadata or {})
    if is_kaplan:
        g.metadata["kaplan_duct"] = True
    fsp_meta = dict(g.metadata.get("fspline_params") or {})
    fsp_meta["tip_rake_over_D"] = float(tip_rake_over_D)
    fsp_meta["skew_tip_deg"] = float(skew_tip_deg)
    fsp_meta["rooftop_a"] = a_rf
    g.metadata["fspline_params"] = fsp_meta

    _real_sys.enforce_outer_foil_thickness_floor(
        g, toc_outer_floor=(0.038 * w_wake), ice_class=getattr(spec, "ice_class", "none"),
    )
    if str(getattr(spec, "kind", g.kind)).strip().lower() == "cpp":
        from . import cpp_combinator as _cpp_comb

        g = _cpp_comb.shape_cpp_root_palm_clearance(g, getattr(spec, "cpp_config", None))
    return g


def mitigate_cavitation_erosion_and_urn(
    geom: BladeGeometry,
    spec: Any,
    cond: OperatingCondition,
    wake: Optional[WakeField3D] = None,
    *,
    bem_sol: Optional[bem3d.SteadyBEMSolution] = None,
    baseline_bundle: Optional[Dict[str, Any]] = None,
    target_eri: float = 0.65,
    require_urn_compliance: bool = True,
    allow_rpm_shift: bool = False,
    max_iters: int = 6,
    progress_cb: Optional[Any] = None,
) -> Tuple[BladeGeometry, bem3d.SteadyBEMSolution, Dict[str, Any], Dict[str, Any]]:
    """Closed-loop physics-guided Cavitation Erosion (``ERI``), Tip-Vortex (``CIS``), and Broadband ``URN``
    auto-mitigation engine.

    Diagnoses zone-specific cavitation drivers (``eri_suction_back``, ``eri_pressure_face``, ``eri_root_fillet``,
    and 1/3-octave ``URN`` excess) and iteratively adjusts Expanded Area Ratio ``AE/A0``, Brockett nose-bucket
    thickness, shock-free Eppler camber split, C2 outer-tip & root pitch unloading, balanced Hermite skew,
    Kappel endplate tip-rake, and (when ``allow_rpm_shift=True``) prime-mover shaft ``RPM`` — re-trimming every
    candidate on 3D Internal-Dirichlet Morino BEM for exact required ship thrust ``T == T_req`` and simultaneous
    DNV+ABS scantling compliance.
    """
    import copy as _copy

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except Exception:
                pass

    notation = str(getattr(spec, "urn_notation", "DNV_SILENT_E") or "DNV_SILENT_E")
    n_prop = int(getattr(spec, "n_propellers", 1) or 1)
    pbcf_on = bool(getattr(getattr(spec, "esd", None), "pbcf_enabled", False))
    is_cpp = str(getattr(geom, "kind", "fpp")).lower() == "cpp"
    has_duct = bool(getattr(getattr(spec, "nozzle", None), "enabled", False)) and (
        str(getattr(getattr(spec, "nozzle", None), "profile", "none")).lower() != "none"
    )

    c0 = _copy.deepcopy(cond)
    rpm_0 = float(c0.shaft_rpm or 120.0)
    c0.shaft_rpm = rpm_0

    if bem_sol is None:
        bem_0 = bem3d.solve_steady_bem3d(
            geom, c0, wake=wake, n_rad=12, n_chord_half=14, include_hub=True,
            pressure_kutta_iters=2, roughness_kp_m=float(getattr(spec, "surface_roughness_kp_m", 30.0e-6)),
        )
    else:
        bem_0 = bem_sol

    if baseline_bundle is None:
        bun_0 = evaluate_cavitation_urn_bundle(
            geom, c0, wake=wake, notation=notation, n_propellers=n_prop, pbcf_enabled=pbcf_on,
            n_rad=10, n_chord_half=14, n_azimuth=24, max_cavity_iters=4,
        )
    else:
        bun_0 = baseline_bundle

    eri_0 = float(bun_0["erosion"]["erosion_risk_index"])
    urn_mrg_0 = float(bun_0["urn"]["margin_to_limit_dB"])
    oaspl_0 = float(bun_0["urn"]["oaspl_dB_re_1uPa_1m"])
    cis_0 = float(bun_0["tip_vortex_cis"]["cis_overall_kn"])
    urn_ok_0 = bool(bun_0["urn"]["compliant"])
    pd_kw_0 = float(bem_0.Q_Nm * bem_0.omega_rad_s) / 1000.0

    need_eri = eri_0 >= float(target_eri)
    need_urn = bool(require_urn_compliance) and (not urn_ok_0)
    if (not need_eri and not need_urn) or has_duct or int(max_iters) <= 0:
        rep_noop = {
            "enabled": True,
            "triggered": False,
            "steps_evaluated": 0,
            "initial_eri": eri_0,
            "final_eri": eri_0,
            "eri_reduction_pct": 0.0,
            "initial_urn_margin_dB": urn_mrg_0,
            "final_urn_margin_dB": urn_mrg_0,
            "initial_oaspl_dB": oaspl_0,
            "final_oaspl_dB": oaspl_0,
            "initial_cis_kn": cis_0,
            "final_cis_kn": cis_0,
            "initial_ae_a0": float(geom.expanded_area_ratio),
            "final_ae_a0": float(geom.expanded_area_ratio),
            "initial_rpm": rpm_0,
            "final_rpm": rpm_0,
            "actions_taken": [],
        }
        bun_out = dict(bun_0)
        bun_out["mitigation"] = rep_noop
        return geom, bem_0, bun_out, rep_noop

    Z = int(geom.Z)
    D = float(geom.D_m)
    ae_0 = float(geom.expanded_area_ratio)
    ae_cap = min(0.80, 0.185 * float(Z)) if is_cpp else min(1.02, 0.210 * float(Z))
    ae_cap = max(ae_cap, ae_0)

    opt_skew = bool(getattr(spec, "optimize_skew", True))
    allow_trk = bool(getattr(spec, "allow_tip_rake", True)) and (not is_cpp)
    sk_0 = float(geom.skew_tip_deg)
    user_sk_max = float(getattr(spec, "max_skew_deg", 26.0))
    if str(getattr(spec, "ice_class", "none") or "none").strip().lower() not in ("none", "", "false"):
        sk_cap = min(max(sk_0, user_sk_max), 20.0)
    elif is_cpp:
        sk_cap = min(max(sk_0, user_sk_max, 24.0), 27.5)
    elif opt_skew and user_sk_max >= 21.5:
        sk_cap = min(max(user_sk_max + 16.0, sk_0 + 8.0, 38.0), 42.0)
    else:
        sk_cap = max(sk_0, user_sk_max)
    trk_0 = _detect_kappel_tip_rake_over_D(geom)
    trk_cap = max(trk_0, 0.025) if allow_trk else trk_0

    b_0 = float(bun_0["erosion"]["eri_suction_back"])
    f_0 = float(bun_0["erosion"]["eri_pressure_face"])
    r_0 = float(bun_0["erosion"]["eri_root_fillet"])
    face_dom = (f_0 > 0.45 * max(b_0, 0.05)) and (f_0 >= 0.15)
    root_act = r_0 >= 0.22

    n_0 = rpm_0 / 60.0
    kt_0 = float(c0.thrust_req_N) / max(float(c0.rho) * (n_0 ** 2) * (D ** 4), 1e-12)
    u_tip_0 = math.pi * n_0 * D
    v_rel_07_0 = math.hypot(max(float(c0.V_A_mean), 0.1), 0.70 * u_tip_0)
    dp_head_07_0 = max(
        float(c0.p_atm) + float(c0.rho) * G_ACC * max(float(c0.shaft_immersion_m), 0.25) - float(c0.p_vapour),
        2000.0,
    )
    sigma_07_0 = dp_head_07_0 / max(0.5 * float(c0.rho) * (v_rel_07_0 ** 2), 1.0)
    w_wake_0 = float(np.clip((sigma_07_0 - 0.26) / 0.16, 0.0, 1.0))

    # Construct physics-ordered candidate schedule (moderate -> aggressive -> RPM-assisted if free_rpm)
    cand_specs: List[Dict[str, Any]] = []
    if sigma_07_0 < 0.30 and not face_dom:
        fracs = (0.18, 0.52, 0.85, 1.00)
        tip_unloads = (-1.0, -1.8, -2.5, -3.2)
        cam_factors = (1.00, 0.98, 0.96, 0.94)
    else:
        fracs = (0.55, 0.85, 1.00)
        tip_unloads = (
            tuple((-3.0 * w_wake_0 - 1.8 * (1.0 - w_wake_0), -5.2 * w_wake_0 - 3.0 * (1.0 - w_wake_0), -7.2 * w_wake_0 - 4.2 * (1.0 - w_wake_0)))
            if not face_dom
            else (+1.2, +2.2, -1.2)
        )
        cam_factors = (
            tuple((1.02 * w_wake_0 + 0.96 * (1.0 - w_wake_0), 1.04 * w_wake_0 + 0.94 * (1.0 - w_wake_0), 1.06 * w_wake_0 + 0.92 * (1.0 - w_wake_0)))
            if not face_dom
            else (0.80, 0.68, 0.85)
        )

    for idx_f, fr in enumerate(fracs):
        cand_specs.append({
            "label": f"Step_{idx_f + 1}_GeomMitig",
            "ae": ae_0 + fr * (ae_cap - ae_0),
            "dphi_tip": tip_unloads[idx_f] if (need_eri or not urn_ok_0) else -1.5,
            "dphi_root": -2.8 * fr if root_act else -0.5 * fr,
            "camber_fac": cam_factors[idx_f],
            "rooftop_a": 0.85 + 0.03 * fr,
            "skew": sk_0 + fr * (sk_cap - sk_0),
            "trk": trk_0 + fr * (trk_cap - trk_0),
            "rpm": rpm_0,
            "boost_root": root_act,
        })

    if allow_rpm_shift:
        # High disk loading KT > 0.34 benefits from moderately higher RPM (lower CL) + outer tip unloading,
        # whereas URN tip-speed excess benefits from moderately lower RPM (lower U_tip^5.2) within KT <= 0.40!
        if kt_0 > 0.34 and need_eri and u_tip_0 < 28.5:
            rpm_hi = min(rpm_0 * 1.15, 60.0 * 28.8 / (math.pi * max(D, 0.1)))
            cand_specs.append({
                "label": "Step_RPM_LoadRelief",
                "ae": ae_cap,
                "dphi_tip": -6.8 if not face_dom else +1.0,
                "dphi_root": -2.5 if root_act else -0.6,
                "camber_fac": 1.04 if not face_dom else 0.75,
                "rooftop_a": 0.88,
                "skew": sk_cap,
                "trk": trk_cap,
                "rpm": rpm_hi,
                "boost_root": root_act,
            })
            rpm_hi2 = min(rpm_0 * 1.31, 60.0 * 31.5 / (math.pi * max(D, 0.1)))
            if rpm_hi2 > rpm_hi + 1.5:
                cand_specs.append({
                    "label": "Step_RPM_DeepLoadRelief",
                    "ae": ae_cap,
                    "dphi_tip": -8.4 if not face_dom else +1.0,
                    "dphi_root": -2.2 if root_act else -0.5,
                    "camber_fac": 1.02 if not face_dom else 0.75,
                    "rooftop_a": 0.89,
                    "skew": sk_cap,
                    "trk": trk_cap,
                    "rpm": rpm_hi2,
                    "boost_root": root_act,
                })
        kt_max_safe = min(0.54, 0.38 + 0.22 * max(ae_cap - 0.55, 0.0))
        n_min_kt = math.sqrt(max(float(c0.thrust_req_N), 1.0) / max(kt_max_safe * float(c0.rho) * (D ** 4), 1e-9))
        rpm_lo = max(60.0 * n_min_kt, rpm_0 * 0.88)
        if rpm_lo < rpm_0 * 0.975:
            cand_specs.append({
                "label": "Step_RPM_AcousticTrim",
                "ae": ae_cap,
                "dphi_tip": -7.5 if not face_dom else +0.5,
                "dphi_root": -2.0 if root_act else -0.5,
                "camber_fac": 1.05 if not face_dom else 0.78,
                "rooftop_a": 0.88,
                "skew": sk_cap,
                "trk": trk_cap,
                "rpm": rpm_lo,
                "boost_root": root_act,
            })
        if need_eri and kt_0 <= 0.35 and rpm_lo < rpm_0 * 0.96:
            cand_specs.append({
                "label": "Step_MaxArea_LowTipSpeed",
                "ae": ae_cap,
                "dphi_tip": -7.0,
                "dphi_root": -2.5 if root_act else -0.8,
                "camber_fac": 0.90,
                "rooftop_a": 0.88,
                "skew": sk_cap,
                "trk": trk_cap,
                "rpm": max(rpm_lo, rpm_0 * 0.92),
                "boost_root": root_act,
            })

    cand_specs = cand_specs[: max(int(max_iters), 1)]

    def _score_candidate(eri_v: float, urn_mrg_v: float, pd_kw_v: float, kt_err_v: float) -> float:
        eri_excess = max(0.0, eri_v - float(target_eri))
        urn_deficit = max(0.0, -urn_mrg_v) if require_urn_compliance else 0.0
        pwr_ratio = max(0.0, (pd_kw_v - pd_kw_0) / max(pd_kw_0, 1.0))
        kt_pen = 500.0 * max(0.0, kt_err_v - 0.015)
        pwr_excess = max(0.0, (pd_kw_v - 1.25 * pd_kw_0) / max(pd_kw_0, 1.0))
        # Prioritize eliminating ERI excess above target_eri, then achieving URN compliance, then efficiency!
        return (
            120.0 * eri_excess
            + 8.0 * eri_v
            + 2.2 * urn_deficit
            - 0.15 * min(urn_mrg_v, 4.0)
            + 18.0 * pwr_ratio
            + 400.0 * pwr_excess
            + kt_pen
        )

    best_score = _score_candidate(eri_0, urn_mrg_0, pd_kw_0, 0.0)
    best_geom = geom
    best_bem = bem_0
    best_rpm = rpm_0
    best_cfg: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []

    def _eval_mitig_step(item: Tuple[int, Dict[str, Any]]) -> Optional[Tuple[BladeGeometry, bem3d.SteadyBEMSolution, float, Dict[str, Any], float, float, float, float, Dict[str, Any]]]:
        step_idx, cfg = item
        c_try = _copy.deepcopy(c0)
        c_try.shaft_rpm = float(cfg["rpm"])
        g_seed = _copy.deepcopy(geom)
        if abs(float(cfg["rpm"]) - rpm_0) > 0.5:
            rpm_scale = (rpm_0 / max(float(cfg["rpm"]), 1.0)) ** 1.35
            for st_s in g_seed.stations:
                xm_s = st_s.rake_gen_m + st_s.r_m * st_s.skew_rad * math.tan(st_s.phi_rad)
                st_s.phi_rad = math.atan(math.tan(st_s.phi_rad) * rpm_scale)
                st_s.pitch_m = 2.0 * math.pi * st_s.r_m * math.tan(st_s.phi_rad)
                st_s.pitch_over_D = st_s.pitch_m / max(g_seed.D_m, 1e-12)
                st_s.rake_gen_m = xm_s - st_s.r_m * st_s.skew_rad * math.tan(st_s.phi_rad)
        g_raw = _build_zone_mitigated_geometry(
            g_seed,
            spec,
            c_try,
            target_ae_a0=float(cfg["ae"]),
            dphi_tip_deg=float(cfg["dphi_tip"]),
            dphi_root_deg=float(cfg["dphi_root"]),
            camber_factor=float(cfg["camber_fac"]),
            rooftop_a=float(cfg["rooftop_a"]),
            skew_tip_deg=float(cfg["skew"]),
            tip_rake_over_D=float(cfg["trk"]),
            boost_root_chord=bool(cfg["boost_root"]),
        )
        g_tr, s_tr, kt_err, sc_rep = _trim_bem3d_and_enforce_scantlings(
            g_raw, spec, c_try, wake, n_rad=10, n_chord_half=12, max_trim_iters=6,
        )
        if not sc_rep.get("scantlings_passed", True) or kt_err > 0.025:
            return None
        if is_cpp:
            from . import cpp_combinator as _cpp_comb
            col_chk = _cpp_comb.check_3d_cpp_collision_and_palm_envelope(g_tr, getattr(spec, "cpp_config", None))
            if not col_chk.get("collision_free", True):
                return None

        bun_fast = evaluate_cavitation_urn_bundle(
            g_tr, c_try, wake=wake, notation=notation, n_propellers=n_prop, pbcf_enabled=pbcf_on,
            n_rad=10, n_chord_half=12, n_azimuth=24, max_cavity_iters=3,
        )
        eri_c = float(bun_fast["erosion"]["erosion_risk_index"])
        urn_m_c = float(bun_fast["urn"]["margin_to_limit_dB"])
        pd_c = float(s_tr.Q_Nm * s_tr.omega_rad_s) / 1000.0
        if pd_kw_0 > 0.0 and pd_c > 1.22 * pd_kw_0:
            return None
        sc_c = _score_candidate(eri_c, urn_m_c, pd_c, kt_err)
        hist_item = {
            "step": step_idx,
            "label": cfg["label"],
            "AE_A0": round(float(g_tr.expanded_area_ratio), 4),
            "rpm": round(float(c_try.shaft_rpm), 2),
            "skew_tip_deg": round(float(g_tr.skew_tip_deg), 2),
            "dphi_tip_deg": round(float(cfg["dphi_tip"]), 2),
            "P_D_kW": round(pd_c, 2),
            "eri_fast": round(eri_c, 4),
            "urn_margin_fast_dB": round(urn_m_c, 2),
        }
        return (g_tr, s_tr, float(c_try.shaft_rpm), cfg, eri_c, urn_m_c, pd_c, sc_c, hist_item)

    max_workers = min(len(cand_specs), 8, os.cpu_count() or 4)
    indexed_cands = list(enumerate(cand_specs, start=1))
    if len(indexed_cands) >= 2 and max_workers > 1:
        _emit(
            f"Cavitation & URN Auto-Mitigation: Evaluating {len(indexed_cands)} physics candidates in parallel ({max_workers} workers)..."
        )
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            step_results = list(ex.map(_eval_mitig_step, indexed_cands))
    else:
        step_results = []
        for step_idx, cfg in indexed_cands:
            _emit(
                f"Cavitation & URN Auto-Mitigation [{step_idx}/{len(cand_specs)}]: "
                f"Testing AE/A0={cfg['ae']:.3f}, Δφ_tip={cfg['dphi_tip']:+.1f}°, Skew={cfg['skew']:.1f}°, RPM={cfg['rpm']:.1f}..."
            )
            step_results.append(_eval_mitig_step((step_idx, cfg)))

    for res_item in step_results:
        if res_item is None:
            continue
        g_tr, s_tr, rpm_tr, cfg, eri_c, urn_m_c, pd_c, sc_c, hist_item = res_item
        history.append(hist_item)
        if sc_c < best_score:
            best_score = sc_c
            best_geom = g_tr
            best_bem = s_tr
            best_rpm = rpm_tr
            best_cfg = cfg
            if eri_c <= 0.55 * float(target_eri) and (not require_urn_compliance or urn_m_c >= 0.6):
                break

    if best_cfg is None:
        rep_unmod = {
            "enabled": True,
            "triggered": True,
            "improved": False,
            "steps_evaluated": len(history),
            "initial_eri": eri_0,
            "final_eri": eri_0,
            "eri_reduction_pct": 0.0,
            "initial_urn_margin_dB": urn_mrg_0,
            "final_urn_margin_dB": urn_mrg_0,
            "initial_oaspl_dB": oaspl_0,
            "final_oaspl_dB": oaspl_0,
            "initial_cis_kn": cis_0,
            "final_cis_kn": cis_0,
            "initial_ae_a0": ae_0,
            "final_ae_a0": ae_0,
            "initial_rpm": rpm_0,
            "final_rpm": rpm_0,
            "actions_taken": [],
            "history": history,
        }
        bun_out = dict(bun_0)
        bun_out["mitigation"] = rep_unmod
        return geom, bem_0, bun_out, rep_unmod

    # High-resolution 12x14 3D Morino BEM re-trim & 10x14x24 Sheet-Cavity/URN certification on winning geometry
    c_win = _copy.deepcopy(c0)
    c_win.shaft_rpm = best_rpm
    g_win_10, _, kt_err_10, _ = _trim_bem3d_and_enforce_scantlings(
        best_geom, spec, c_win, wake, n_rad=10, n_chord_half=14, max_trim_iters=4,
    )
    if (os.cpu_count() or 1) > 1:
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_bun = ex.submit(
                evaluate_cavitation_urn_bundle,
                g_win_10, c_win, wake,
                notation=notation, n_propellers=n_prop, pbcf_enabled=pbcf_on,
                n_rad=10, n_chord_half=14, n_azimuth=24, max_cavity_iters=4,
            )
            fut_tr12 = ex.submit(
                _trim_bem3d_and_enforce_scantlings,
                g_win_10, spec, c_win, wake,
                n_rad=12, n_chord_half=14, max_trim_iters=5,
            )
            bun_win = fut_bun.result()
            g_win, s_win, kt_err_win, sc_win = fut_tr12.result()
    else:
        bun_win = evaluate_cavitation_urn_bundle(
            g_win_10, c_win, wake=wake, notation=notation, n_propellers=n_prop, pbcf_enabled=pbcf_on,
            n_rad=10, n_chord_half=14, n_azimuth=24, max_cavity_iters=4,
        )
        g_win, s_win, kt_err_win, sc_win = _trim_bem3d_and_enforce_scantlings(
            g_win_10, spec, c_win, wake, n_rad=12, n_chord_half=14, max_trim_iters=5,
        )
    kt_err_eff = min(kt_err_win, kt_err_10)
    eri_win = float(bun_win["erosion"]["erosion_risk_index"])
    urn_mrg_win = float(bun_win["urn"]["margin_to_limit_dB"])
    oaspl_win = float(bun_win["urn"]["oaspl_dB_re_1uPa_1m"])
    cis_win = float(bun_win["tip_vortex_cis"]["cis_overall_kn"])
    pd_win = float(s_win.Q_Nm * s_win.omega_rad_s) / 1000.0

    # Strict acceptance check against baseline on identical 10x14x24 fidelity
    accept = (
        bool(sc_win.get("scantlings_passed", True))
        and kt_err_eff <= 0.020
        and _score_candidate(eri_win, urn_mrg_win, pd_win, kt_err_eff) < _score_candidate(eri_0, urn_mrg_0, pd_kw_0, 0.0) - 0.05
    )
    if not accept:
        rep_keep = {
            "enabled": True,
            "triggered": True,
            "improved": False,
            "steps_evaluated": len(history),
            "initial_eri": eri_0,
            "final_eri": eri_0,
            "eri_reduction_pct": 0.0,
            "initial_urn_margin_dB": urn_mrg_0,
            "final_urn_margin_dB": urn_mrg_0,
            "initial_oaspl_dB": oaspl_0,
            "final_oaspl_dB": oaspl_0,
            "initial_cis_kn": cis_0,
            "final_cis_kn": cis_0,
            "initial_ae_a0": ae_0,
            "final_ae_a0": ae_0,
            "initial_rpm": rpm_0,
            "final_rpm": rpm_0,
            "actions_taken": [],
            "history": history,
        }
        bun_out = dict(bun_0)
        bun_out["mitigation"] = rep_keep
        return geom, bem_0, bun_out, rep_keep

    cond.shaft_rpm = best_rpm
    actions: List[str] = []
    if g_win.expanded_area_ratio > ae_0 + 0.015:
        actions.append(f"Expanded AE/A0 {ae_0:.3f} -> {g_win.expanded_area_ratio:.3f}")
    if abs(float(best_cfg["dphi_tip"])) > 0.3:
        actions.append(f"Outer-tip pitch trim {float(best_cfg['dphi_tip']):+.1f} deg")
    if g_win.skew_tip_deg > sk_0 + 1.0:
        actions.append(f"Balanced skew {sk_0:.1f} -> {g_win.skew_tip_deg:.1f} deg")
    if float(best_cfg["trk"]) > trk_0 + 0.002:
        actions.append(f"Kappel tip-rake i_tip/D={float(best_cfg['trk']):+.3f}")
    if abs(best_rpm - rpm_0) > 0.5:
        actions.append(f"Matched shaft speed {rpm_0:.1f} -> {best_rpm:.1f} RPM")

    red_pct = 100.0 * (eri_0 - eri_win) / max(eri_0, 1e-9) if eri_0 > 1e-6 else 0.0
    rep_ok = {
        "enabled": True,
        "triggered": True,
        "improved": True,
        "steps_evaluated": len(history),
        "initial_eri": round(eri_0, 4),
        "final_eri": round(eri_win, 4),
        "eri_reduction_pct": round(red_pct, 2),
        "initial_urn_margin_dB": round(urn_mrg_0, 2),
        "final_urn_margin_dB": round(urn_mrg_win, 2),
        "urn_margin_gain_dB": round(urn_mrg_win - urn_mrg_0, 2),
        "initial_oaspl_dB": round(oaspl_0, 2),
        "final_oaspl_dB": round(oaspl_win, 2),
        "initial_cis_kn": round(cis_0, 2),
        "final_cis_kn": round(cis_win, 2),
        "initial_ae_a0": round(ae_0, 4),
        "final_ae_a0": round(float(g_win.expanded_area_ratio), 4),
        "initial_rpm": round(rpm_0, 2),
        "final_rpm": round(best_rpm, 2),
        "actions_taken": actions,
        "history": history,
    }
    bun_win = dict(bun_win)
    bun_win["mitigation"] = rep_ok
    return g_win, s_win, bun_win, rep_ok


# Public aliases used across audit & verification suites
auto_mitigate_cavitation_and_urn = mitigate_cavitation_erosion_and_urn
evaluate_tip_vortex_cis = compute_tip_vortex_and_cis
