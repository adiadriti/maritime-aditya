"""Track B (Shipyard & 5-Axis CNC NURBS Track): Clocked-Seam `.3dm` Exporter & BRepKernelAdapter Protocol.

Guarantees (AGENTS.md Section 2 & Section 4):
- All coordinates natively in SI metres (`UnitSystem.Meters`).
- Untrimmed Z bicubic (`p=3, q=3`) C2 NURBS blades (chord-length parameterized for zero TE control-polygon folding)
  + finite blunt TE ruled NURBS strips + variable-radius `root_fillet` NURBS collars + CPP circular `palm_flange`
  NURBS surfaces, all oriented with consistent outward surface normals across Right-Handed & Left-Handed rotors.
- Hub barrel (`hub`) and aft fairwater cap (`boss_cap` across all 5x5 parametric hub & boss-cap shapes) plus optional
  Kort/pump-jet `duct` generated as Z angular sector rational NURBS patches (`2*pi / Z`) with longitudinal seams
  clocked strictly midway between adjacent blades (`theta_seam = theta_blade +/- pi / Z`).
- Dedicated individual CNC-machined CPP blade + bolted palm `.3dm` exporter in both Hot Running and `Unloaded CNC`
  (cold pre-twisted) states.
- Clean `BRepKernelAdapter` protocol ready to bind `NVIDIA-Omniverse/usd-brep` (`SMLib` `_omni_solid`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import jax.numpy as jnp
import numpy as np
import rhino3dm as r3d

from propforge.math_kernel.metasurface import (
    _eval_metasurface_uv_core,
    _extract_static_meta,
    _reconstruct_law_coeffs,
    blade_angles_ittc,
    blade_clocking_angles_math,
    clocked_sector_seams_math,
    evaluate_metasurface_grid_jax,
    hand_sign,
)
from propforge.math_kernel.nurbs_fit import averaged_clamped_knots_jax, fit_bicubic_nurbs_jax, to_rhino3dm_surface
from propforge.math_kernel.radial_laws import _bspline_basis_matrix, evaluate_radial_laws_bundle


@runtime_checkable
class BRepKernelAdapter(Protocol):
    """Protocol for binding analytical B-Rep solid kernels such as `NVIDIA-Omniverse/usd-brep` (`SMLib`)."""

    def is_available(self) -> bool:
        """Return True when the native analytical B-Rep kernel (`usd_brep` / `_omni_solid`) is importable."""
        ...

    def boolean_union_nurbs(self, hub_sectors: Sequence[Any], blade_patches: Sequence[Any]) -> Any:
        """Analytically trim and boolean-union untrimmed NURBS blades against clocked-seam hub sectors."""
        ...

    def variable_fillet_edges(self, solid_brep: Any, guide_curves: Sequence[np.ndarray], radii_law_m: np.ndarray) -> Any:
        """Apply chordwise variable-radius rolling-ball B-Rep fillet along blade-hub intersection loops."""
        ...

    def export_brep_usd(self, solid_brep: Any, out_path: Union[str, Path]) -> Path:
        """Write untessellated analytical NURBS B-Rep to OpenUSD (`.usd` / `.usda`) or `.brep`."""
        ...


class UsdBrepSMLibAdapter:
    """Runtime adapter binding `NVIDIA-Omniverse/usd-brep` (`SMLib` `_omni_solid`).

    CRITICAL INVARIANT: `import usd_brep; usd_brep.usd.ensure_plugin_registered()` executes prior to
    any OpenUSD stage operations so `omniSolid` (`BrepArray`) schema registration always succeeds.
    """

    @staticmethod
    def _load_usd_brep() -> Any:
        import usd_brep

        usd_brep.usd.ensure_plugin_registered()
        return usd_brep

    def is_available(self) -> bool:
        try:
            import importlib.util

            return importlib.util.find_spec("usd_brep") is not None
        except Exception:
            return False

    def build_rotor_solid_from_spec(self, spec: Any) -> Tuple[Any, Dict[str, Any]]:
        """Construct a manifold `usd_brep.Brep` rotor solid (with SMLib variable root fillets) from `PropellerSpec`."""
        ub = self._load_usd_brep()
        if hasattr(spec, "stations") and hasattr(spec, "D_m"):
            from hullres.blade.usd_smlib_cad import build_propeller_rotor_smlib

            return build_propeller_rotor_smlib(spec)

        from hullres.blade.spec import BladeGeometry
        from hullres.blade.usd_smlib_cad import build_propeller_rotor_smlib
        from propforge.schema.maritime_studio import to_hullres_dict

        geom_dict = to_hullres_dict(spec)
        geom = BladeGeometry.from_dict(geom_dict)
        rotor, rep = build_propeller_rotor_smlib(geom)
        if not ub.is_manifold_solid(rotor):
            rotor, _, _, _, _ = ub.stitch_into_solid(rotor)
            rep["is_manifold_solid"] = bool(ub.is_manifold_solid(rotor))
        return rotor, rep

    def boolean_union_nurbs(self, hub_sectors: Sequence[Any], blade_patches: Sequence[Any]) -> Any:
        ub = self._load_usd_brep()
        if hub_sectors and hasattr(hub_sectors[0], "__class__") and "Brep" in type(hub_sectors[0]).__name__:
            cur = ub.brep_copy(hub_sectors[0])
            for h in hub_sectors[1:]:
                cur = ub.boolean_union(cur, ub.brep_copy(h))
            for b in blade_patches:
                cur = ub.boolean_union(cur, ub.brep_copy(b))
            return cur
        return {
            "kernel": "usd_brep_smlib",
            "n_hub_sectors": len(hub_sectors),
            "n_blade_patches": len(blade_patches),
            "status": "ready",
        }

    def variable_fillet_edges(
        self, solid_brep: Any, guide_curves: Sequence[np.ndarray], radii_law_m: np.ndarray
    ) -> Any:
        ub = self._load_usd_brep()
        r_min = float(np.min(radii_law_m))
        r_max = float(np.max(radii_law_m))
        if hasattr(solid_brep, "__class__") and "Brep" in type(solid_brep).__name__:
            cand = ub.brep_copy(solid_brep)
            edges = ub.get_edges_via_api(cand)
            if edges:
                try:
                    ub.variable_radius_fillet(
                        cand,
                        edges[: min(len(edges), 8)],
                        start_radius=r_min,
                        end_radius=r_max,
                        xsect_type=1,
                        continuity=1,
                    )
                    if ub.is_manifold_solid(cand):
                        return cand
                except Exception:
                    pass
            return solid_brep
        return {
            "kernel": "usd_brep_smlib",
            "solid": solid_brep,
            "n_guides": len(guide_curves),
            "r_min_m": r_min,
            "r_max_m": r_max,
        }

    def export_brep_usd(self, solid_brep: Any, out_path: Union[str, Path]) -> Path:
        ub = self._load_usd_brep()
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()
        if hasattr(solid_brep, "Z") and hasattr(solid_brep, "D_m"):
            brep_obj, _ = self.build_rotor_solid_from_spec(solid_brep)
        else:
            brep_obj = solid_brep
        ub.usd.export_brep(
            ub.brep_copy(brep_obj),
            str(p),
            export_uv_curves=True,
            shrink_face_domains=True,
        )
        return p


def hub_and_boss_cap_meridian_split(
    spec: Any,
    n_axial: int = 33,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(x_barrel, r_barrel, x_cap, r_cap)` in SI metres supporting all 5x5 parametric
    `hub_shape` and `boss_cap_shape` combinations with `G0/G1` continuity at the aft junction `x_aft`.

    - `hub_shape`: `"cylindrical"`, `"conical_tapered"` (default), `"spherical_barrel_cpp"`,
      `"flared_pod"`, `"pumpjet_flow_guide"`.
    - `boss_cap_shape`: `"ogive_dome"` (default), `"conical_naval"`, `"truncated_vortex_damping"`,
      `"costa_bulb"`, `"pbcf_finned"`.
    """
    D = float(spec.D_m)
    r_h = float(spec.r_hub_m)
    hub_obj = getattr(spec, "hub", None)
    x_fwd = -float(getattr(hub_obj, "axial_fwd_over_D", 0.22)) * D
    x_aft = float(getattr(hub_obj, "axial_aft_over_D", 0.20)) * D
    L_cap_nom = max(float(getattr(hub_obj, "boss_cap_length_over_D", 0.18)) * D, 0.25 * r_h)
    taper = float(getattr(hub_obj, "nose_taper_ratio", 0.92))

    hub_shape = str(getattr(hub_obj, "hub_shape", "conical_tapered") or "conical_tapered").strip().lower()
    boss_cap_shape = str(getattr(hub_obj, "boss_cap_shape", "ogive_dome") or "ogive_dome").strip().lower()

    n_main = max(int(0.62 * n_axial), 12)
    n_cap = max(int(n_axial) - n_main + 1, 10)

    t_main = np.linspace(0.0, 1.0, n_main, dtype=np.float64)
    x_main = x_fwd + (x_aft - x_fwd) * t_main

    if hub_shape == "cylindrical":
        r_main = np.full_like(x_main, r_h)
    elif hub_shape == "spherical_barrel_cpp":
        # Spherical-cheeked CPP barrel peaking at mid-hub with smooth C2 shoulder landings (dr/dx = 0 at x_aft)
        r_main = r_h * (0.94 + 0.08 * (np.sin(math.pi * t_main) ** 2))
    elif hub_shape == "flared_pod":
        # Flared thruster/pod hub expanding smoothly forward toward pod housing (> 1.08 * r_h)
        s_pod = np.clip(t_main / 0.45, 0.0, 1.0)
        q_pod = (s_pod**3) * (10.0 - 15.0 * s_pod + 6.0 * (s_pod**2))
        r_main = r_h * (1.14 - 0.14 * q_pod)
    elif hub_shape == "pumpjet_flow_guide":
        # Contoured meridional flow-guide hub expanding smoothly across rotor-stator passage (dr/dx = 0 at ends)
        q_pj = (t_main**2) * (3.0 - 2.0 * t_main)
        r_main = r_h * (0.86 + 0.20 * q_pj)
    else:
        # Default `"conical_tapered"` — bit-identical to baseline PropForge hub barrel
        s_blend = np.clip(t_main / 0.30, 0.0, 1.0)
        q_blend = (s_blend**3) * (10.0 - 15.0 * s_blend + 6.0 * (s_blend**2))
        r_main = r_h * (taper + (1.0 - taper) * q_blend)

    r_aft = float(r_main[-1])
    tau_cap = np.linspace(0.0, 1.0, n_cap, dtype=np.float64)

    if boss_cap_shape == "conical_naval":
        L_eff = max(L_cap_nom, 1.35 * r_aft)
        x_cap_full = x_aft + L_eff * tau_cap
        # Smooth C1 quadratic shoulder over u in [0, 0.16] into straight conical naval fairwater taper
        r_tip = 0.05 * r_aft
        u = tau_cap
        u0 = 0.16
        # Match value and slope of cone line at u0 with zero slope at u=0
        # Cone slope m_c so f(0)=r_aft, f'(0)=0, f(u0) + m_c*(1-u0) = r_tip -> r_aft + 0.5*m_c*u0 + m_c*(1-u0) = r_tip
        m_c = (r_tip - r_aft) / (1.0 - 0.5 * u0)
        r_cap_full = np.where(
            u <= u0,
            r_aft + 0.5 * m_c * (u**2) / u0,
            (r_aft + 0.5 * m_c * u0) + m_c * (u - u0),
        )
    elif boss_cap_shape == "truncated_vortex_damping":
        L_eff = 0.78 * L_cap_nom
        x_cap_full = x_aft + L_eff * tau_cap
        r_end = 0.32 * r_aft  # >= 0.18 * r_h finite vortex-damping bluff face
        r_cap_full = r_end + (r_aft - r_end) * 0.5 * (1.0 + np.cos(math.pi * tau_cap))
    elif boss_cap_shape == "costa_bulb":
        L_eff = max(L_cap_nom, 1.28 * r_aft)
        x_cap_full = x_aft + L_eff * tau_cap
        u = tau_cap
        r_tip_floor = 0.06 * r_aft
        base_ogive = r_tip_floor + (r_aft - r_tip_floor) * np.sqrt(np.maximum(1.0 - (u**2.5), 0.0))
        # Smooth C2 Costa propulsion bulb swell (dr/dx = 0 at u=0, positive bulb swell over u in (0.05, 0.38))
        swell = 0.15 * r_aft * (np.sin(math.pi * u) ** 2) * ((1.0 - u) ** 1.2) * 2.4
        r_cap_full = base_ogive + swell
    elif boss_cap_shape == "pbcf_finned":
        L_eff = max(L_cap_nom, 0.95 * r_aft)
        s_cap = np.sin(0.5 * math.pi * tau_cap)
        x_cap_full = x_aft + L_eff * s_cap
        r_tip_floor = 0.06 * r_aft
        r_cap_full = r_tip_floor + (r_aft - r_tip_floor) * np.sqrt(np.maximum(1.0 - (s_cap**3), 0.0))
    else:
        # Default `"ogive_dome"` — bit-identical to baseline PropForge boss cap
        s_cap = np.sin(0.5 * math.pi * tau_cap)
        x_cap_full = x_aft + L_cap_nom * s_cap
        r_tip_floor = 0.06 * r_aft
        r_cap_full = r_tip_floor + (r_aft - r_tip_floor) * np.sqrt(np.maximum(1.0 - (s_cap**3), 0.0))

    r_cap_full = np.asarray(r_cap_full, dtype=np.float64)
    r_cap_full[0] = r_aft
    return x_main, r_main, x_cap_full, r_cap_full


def hub_meridian_profile(spec: Any, n_axial: int = 33) -> Tuple[np.ndarray, np.ndarray]:
    """Generate smooth C2 axisymmetric hub + boss cap meridian `(x_m, r_m)` in SI metres (all 5x5 shapes)."""
    x_main, r_main, x_cap_full, r_cap_full = hub_and_boss_cap_meridian_split(spec, n_axial=n_axial)
    return np.concatenate([x_main, x_cap_full[1:]]), np.concatenate([r_main, r_cap_full[1:]])


def eval_hub_radius_at_x(spec: Any, x_local: np.ndarray | float) -> np.ndarray:
    """Evaluate axisymmetric hub radius `r_hub(x_local)` [m] at arbitrary axial station(s)."""
    xh, rh = hub_meridian_profile(spec, n_axial=81)
    return np.interp(np.asarray(x_local, dtype=np.float64), xh, rh)


def duct_meridian_profile(spec: Any, n_loop: int = 65) -> Tuple[np.ndarray, np.ndarray]:
    """Generate closed 2D axisymmetric shroud/nozzle foil meridian loop `(x_m, r_m)` in SI metres.

    Constructed so:
    1. Wrap-around traversal order is preserved (`u=0` Outer TE -> `u=0.5` Rounded Lip LE -> `u=1` Inner TE).
    2. The inner throat contour (`u >= 0.5`) achieves its exact smooth global minimum radius
       `r_throat == R + tip_gap_over_D * D` right at the rotor plane `x = x_center` (`< 1e-12 m` error).
    """
    D = float(spec.D_m)
    R = float(spec.R_m)
    c_duct = float(spec.duct.length_over_D) * D
    gap = float(spec.duct.tip_gap_over_D) * D
    r_throat_target = R + gap
    alpha = math.radians(float(spec.duct.chord_angle_deg))
    toc = max(float(spec.duct.max_thickness_over_c), 0.04)
    foc = float(spec.duct.camber_over_c)
    te_t = max(float(spec.duct.te_thickness_over_c) * c_duct, 1.0e-4 * D)
    x_center = float(spec.duct.axial_center_over_D) * D

    u = np.linspace(0.0, 1.0, int(n_loop), dtype=np.float64)
    sigma = -np.cos(math.pi * u)  # -1 (Outer TE) -> 0 (Rounded LE Lip) -> +1 (Inner TE)
    s = sigma * sigma             # [0, 1] from LE (0) to TE (1)

    # Smooth half-thickness amplitude H(s) so thickness offset is -sigma * H(s):
    # At s=0 (sigma=0): C^inf rounded LE nose; at s=1 (sigma=+/-1): finite blunt TE thickness te_t.
    # T_half(s) = sqrt(s) * H(s) on inner/outer walls.
    a_t = c_duct * 1.35 * toc
    # H(s) = a_t * (1 - s) * (0.58 + 0.42 * (1 - s)) + 0.5 * te_t * s
    H_s = a_t * (1.0 - s) * (1.0 - 0.42 * s) + 0.5 * te_t * s

    # Exact value, 1st derivative, and 2nd derivative of T_half(s) = sqrt(s) * H(s) at throat s = 0.5
    s0 = 0.5
    sq0 = math.sqrt(s0)
    H_0 = a_t * 0.5 * (1.0 - 0.21) + 0.25 * te_t
    dH_0 = a_t * (-1.0 * (1.0 - 0.21) + 0.5 * (-0.42)) + 0.5 * te_t
    d2H_0 = a_t * (2.0 * 0.42)

    T_0 = sq0 * H_0
    dT_0 = 0.5 * H_0 / sq0 + sq0 * dH_0
    d2T_0 = -0.25 * H_0 / (s0 * sq0) + dH_0 / sq0 + sq0 * d2H_0

    # Design smooth polynomial meanline r_base(s) so r_inner(s) = r_base(s) - sqrt(s)*H(s) satisfies:
    #   r_inner(0.5) == r_throat_target,  r_inner'(0.5) == 0,  and r_inner(s) > r_throat_target for all s != 0.5!
    ds = s - 0.5
    tan_a = math.tan(alpha)
    if tan_a >= 0.0:
        # Accelerating MARIN 19A / 37 Kort nozzle: strong bellmouth inlet flare (ds < 0), gentle aft diffuser (ds > 0)
        inlet_gain = max(0.32 * tan_a + 0.45 * max(foc, 0.0), 0.04) * c_duct
        k2 = max(0.5 * d2T_0, 0.0) + 1.15 * inlet_gain
        k3 = -0.75 * inlet_gain  # larger flare on inlet (ds = -0.5 -> -k3*0.125 > 0) while k2*ds^2 + k3*ds^3 > 0 on [0, 0.5]
    else:
        # Decelerating pump-jet shroud: fuller aft diffuser, smooth inlet contraction to rotor throat
        decel_gain = max(0.28 * abs(tan_a) + 0.35 * abs(foc), 0.035) * c_duct
        k2 = max(0.5 * d2T_0, 0.0) + 1.10 * decel_gain
        k3 = +0.55 * decel_gain

    r_base = (r_throat_target + T_0) + dT_0 * ds + k2 * (ds * ds) + k3 * (ds * ds * ds)

    x_loop = x_center + ds * c_duct
    r_loop = r_base - sigma * H_s
    return x_loop, r_loop


def _chord_length_uv_params(S_grid: np.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute Piegl-Tiller (`The NURBS Book` Eq. 9.5) averaged chord-length parameters `(u_chord, v_chord)` in `[0, 1]`.

    Eliminates trailing-edge control-polygon fold-back caused by uniform-`u` collocation on cosine-clustered grids
    where `||dS/du|| -> 0` at `u in {0, 1}`.
    """
    S = np.asarray(S_grid, dtype=np.float64)
    du_seg = np.mean(np.linalg.norm(np.diff(S, axis=0), axis=-1), axis=1)
    du_seg = np.maximum(du_seg, 1.0e-9)
    u_c = np.concatenate([[0.0], np.cumsum(du_seg)])
    u_c /= u_c[-1]
    u_c[0], u_c[-1] = 0.0, 1.0

    dv_seg = np.mean(np.linalg.norm(np.diff(S, axis=1), axis=-1), axis=0)
    dv_seg = np.maximum(dv_seg, 1.0e-9)
    v_c = np.concatenate([[0.0], np.cumsum(dv_seg)])
    v_c /= v_c[-1]
    v_c[0], v_c[-1] = 0.0, 1.0
    return jnp.asarray(u_c, dtype=jnp.float64), jnp.asarray(v_c, dtype=jnp.float64)


def _fit_1d_cubic_curve_control_points(pts_2d_or_3d: np.ndarray, t_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit global cubic (degree 3) C2 B-spline control points & clamped knots to a 1D curve."""
    pts = jnp.asarray(pts_2d_or_3d, dtype=jnp.float64)
    t = jnp.asarray(t_grid, dtype=jnp.float64)
    knots = averaged_clamped_knots_jax(t, degree=3)
    B = _bspline_basis_matrix(t, knots, degree=3).T
    ctrl = jnp.linalg.solve(B, pts)
    return np.asarray(ctrl, dtype=np.float64), np.asarray(knots, dtype=np.float64)


def build_clocked_revolved_nurbs_sectors(
    x_meridian: np.ndarray,
    r_meridian: np.ndarray,
    *,
    Z: int,
    hand: str = "right",
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    convention: str = "maritime_studio",
) -> List[Tuple[r3d.NurbsSurface, Tuple[float, float]]]:
    """Build `Z` exact rational NURBS angular sector patches (`2*pi/Z`) with seams clocked at `theta_blade +/- pi/Z`.

    Each sector uses a 2-span exact quadratic rational circular arc (`nu=5`, `degree_u=2`, weights `[1, w, 1, w, 1]`
    with `w = cos(pi / (2*Z))`) tensor-producted with a cubic (`degree_v=3`) C2 meridian spline.
    """
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    xm = np.asarray(x_meridian, dtype=np.float64)
    rm = np.asarray(r_meridian, dtype=np.float64)
    nv = xm.shape[0]
    v_param = np.linspace(0.0, 1.0, nv, dtype=np.float64)

    meridian_2d = np.column_stack([xm, rm])
    ctrl_xr, knots_v_full = _fit_1d_cubic_curve_control_points(meridian_2d, v_param)
    knots_v_rhino = knots_v_full[1:-1]  # OpenNURBS omits outer superfluous end knots

    seams = clocked_sector_seams_math(Z, hand=hand, convention=convention)
    half_sub = math.pi / (2.0 * float(Z))
    w_arc = math.cos(half_sub)
    sec_w = 1.0 / w_arc
    knots_u_rhino = [0.0, 0.0, 0.5, 0.5, 1.0, 1.0]  # nu=5, degree_u=2 -> 5 + 2 - 1 = 6 knots

    sectors: List[Tuple[r3d.NurbsSurface, Tuple[float, float]]] = []
    for k in range(int(Z)):
        th_lo, th_hi = float(seams[k, 0]), float(seams[k, 1])
        th_mid = 0.5 * (th_lo + th_hi)
        th_q1 = 0.5 * (th_lo + th_mid)
        th_q3 = 0.5 * (th_mid + th_hi)

        angles_5 = [th_lo, th_q1, th_mid, th_q3, th_hi]
        radial_mult_5 = [1.0, sec_w, 1.0, sec_w, 1.0]
        weights_5 = [1.0, w_arc, 1.0, w_arc, 1.0]

        surf = r3d.NurbsSurface.Create(3, True, 3, 4, 5, nv)  # order_u = 3 (deg 2), order_v = 4 (deg 3)
        for iu, kv in enumerate(knots_u_rhino):
            surf.KnotsU[iu] = float(kv)
        for iv, kv in enumerate(knots_v_rhino):
            surf.KnotsV[iv] = float(kv)

        for i in range(5):
            ang = angles_5[i]
            rmult = radial_mult_5[i]
            w = weights_5[i]
            ca, sa = math.cos(ang), math.sin(ang)
            for j in range(nv):
                xc = xp + float(ctrl_xr[j, 0])
                rc = float(ctrl_xr[j, 1]) * rmult
                yc = yp + rc * ca
                zc = zp + rc * sa
                surf.Points.SetPoint(i, j, r3d.Point4d(w * xc, w * yc, w * zc, w))

        sectors.append((surf, (th_lo, th_hi)))
    return sectors


def _build_ruled_te_strip_rhino(te_start: np.ndarray, te_end: np.ndarray) -> r3d.NurbsSurface:
    """Create a degree-(1, 3) C2 ruled NURBS surface bridging the finite trailing edge (`te_start -> te_end`).

    When `te_start = S_outward[-1, :, :]` and `te_end = S_outward[0, :, :]` (closing the cyclic chordwise loop
    of an outward-oriented blade skin `S_outward`), `NormalAt(u, v)` points strictly outward downstream for
    both Right-Handed and Left-Handed rotors.
    """
    nv = te_start.shape[0]
    ds = np.maximum(np.linalg.norm(np.diff(0.5 * (te_start + te_end), axis=0), axis=-1), 1.0e-9)
    v_param = np.concatenate([[0.0], np.cumsum(ds)])
    v_param /= v_param[-1]
    ctrl_a, kv_full = _fit_1d_cubic_curve_control_points(te_start, v_param)
    ctrl_b, _ = _fit_1d_cubic_curve_control_points(te_end, v_param)

    surf = r3d.NurbsSurface.Create(3, False, 2, 4, 2, nv)  # order_u = 2 (deg 1), order_v = 4 (deg 3)
    surf.KnotsU[0] = 0.0
    surf.KnotsU[1] = 1.0
    for idx, val in enumerate(kv_full[1:-1]):
        surf.KnotsV[idx] = float(val)

    for j in range(nv):
        surf.Points.SetPoint(0, j, r3d.Point3d(float(ctrl_a[j, 0]), float(ctrl_a[j, 1]), float(ctrl_a[j, 2])))
        surf.Points.SetPoint(1, j, r3d.Point3d(float(ctrl_b[j, 0]), float(ctrl_b[j, 1]), float(ctrl_b[j, 2])))
    return surf


def _build_cubic_curve_rhino(pts_3d: np.ndarray) -> r3d.NurbsCurve:
    """Fit a C2 cubic (`degree=3`) `rhino3dm.NurbsCurve` through ordered 3D points using chord-length parameterization."""
    pts = np.asarray(pts_3d, dtype=np.float64)
    n_pts = pts.shape[0]
    ds = np.maximum(np.linalg.norm(np.diff(pts, axis=0), axis=-1), 1.0e-9)
    t = np.concatenate([[0.0], np.cumsum(ds)])
    t /= t[-1]
    ctrl, k_full = _fit_1d_cubic_curve_control_points(pts, t)

    crv = r3d.NurbsCurve(3, False, 4, n_pts)
    for idx, kv in enumerate(k_full[1:-1]):
        crv.Knots[idx] = float(kv)
    for i in range(n_pts):
        crv.Points[i] = r3d.ControlPoint(float(ctrl[i, 0]), float(ctrl[i, 1]), float(ctrl[i, 2]), 1.0)
    return crv


def _build_root_fillet_nurbs_surface_rhino(
    S_outward: np.ndarray,
    xh: np.ndarray,
    rh: np.ndarray,
    *,
    r_fillet_mid_m: float,
    beta: float = 1.35,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    n_v_fillet: int = 9,
) -> r3d.NurbsSurface:
    """Construct an outward-oriented bicubic `(p=3, q=3)` variable-radius concave root-fillet NURBS collar.

    Blends smoothly from an outward-flared skirt on the hub barrel `(x, r_hub(x))` at `v = 0` into the
    wetted blade root waist on `S_outward` at `v = 1`, preserving `S_u x S_v` outward fluid-facing normals.
    """
    xp, yp, zp = float(disk_center[0]), float(disk_center[1]), float(disk_center[2])
    nu, nv, _ = S_outward.shape
    # Locate first spanwise station above r_hub + 0.85 * r_fillet_mid_m for clean waist tangency
    r_stations = np.mean(np.hypot(S_outward[:, :, 1] - yp, S_outward[:, :, 2] - zp), axis=0)
    r_h_nom = float(np.median(rh))
    iv_waist = int(np.searchsorted(r_stations, r_h_nom + 0.85 * r_fillet_mid_m))
    iv_waist = int(np.clip(iv_waist, 2, max(nv // 4, 3)))
    iv_inner = max(iv_waist - 2, 0)

    p_waist = S_outward[:, iv_waist, :]
    p_base_blade = S_outward[:, iv_inner, :]
    chord_center = np.mean(p_base_blade, axis=0, keepdims=True)

    # Chordwise variable fillet radius law r_f(u) peaking at mid-chord (u ~ 0.25 and u ~ 0.75 around LE u ~ 0.5)
    u_lin = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    s_chord = np.cos(math.pi * u_lin) ** 2
    rf_u = float(r_fillet_mid_m) * (0.28 + 0.72 * np.power(np.maximum(np.sin(math.pi * s_chord), 0.0), float(beta)))

    # Project flared hub-toe curve onto exact hub barrel r = r_hub(x_loc)
    out_dir = p_base_blade - chord_center
    # Remove radial component so flare spreads tangentially/axially along the hub skin
    r_vec = np.column_stack([np.zeros(nu), p_base_blade[:, 1] - yp, p_base_blade[:, 2] - zp])
    r_unit = r_vec / np.maximum(np.linalg.norm(r_vec, axis=1, keepdims=True), 1.0e-12)
    tang_dir = out_dir - np.sum(out_dir * r_unit, axis=1, keepdims=True) * r_unit
    tang_unit = tang_dir / np.maximum(np.linalg.norm(tang_dir, axis=1, keepdims=True), 1.0e-12)

    p_toe_raw = p_base_blade + (0.92 * rf_u)[:, None] * tang_unit
    x_loc_toe = p_toe_raw[:, 0] - xp
    th_toe = np.arctan2(p_toe_raw[:, 2] - zp, p_toe_raw[:, 1] - yp)
    r_hub_toe = np.interp(x_loc_toe, xh, rh)
    p_toe = np.column_stack([xp + x_loc_toe, yp + r_hub_toe * np.cos(th_toe), zp + r_hub_toe * np.sin(th_toe)])

    # Corner vertex for quarter-circle concave blend between hub toe (v=0) and blade waist (v=1)
    x_loc_c = p_base_blade[:, 0] - xp
    th_c = np.arctan2(p_base_blade[:, 2] - zp, p_base_blade[:, 1] - yp)
    r_hub_c = np.interp(x_loc_c, xh, rh) + 0.15 * rf_u
    p_corner = np.column_stack([xp + x_loc_c, yp + r_hub_c * np.cos(th_c), zp + r_hub_c * np.sin(th_c)])

    tau = np.linspace(0.0, 1.0, int(n_v_fillet), dtype=np.float64)[None, :, None]
    # Quadratic Bezier concave fillet arc across v in [0, 1]: P(v) = (1-v)^2 P_toe + 2v(1-v) P_corner + v^2 P_waist
    G_fillet = ((1.0 - tau) ** 2) * p_toe[:, None, :] + 2.0 * tau * (1.0 - tau) * p_corner[:, None, :] + (tau**2) * p_waist[:, None, :]

    u_c, v_c = _chord_length_uv_params(G_fillet)
    nd = fit_bicubic_nurbs_jax(jnp.asarray(G_fillet, dtype=jnp.float64), u_c, v_c, degree_u=3, degree_v=3)
    return to_rhino3dm_surface(nd)


def _build_cpp_palm_flange_nurbs_rhino(
    r_sphere: float,
    r_palm: float,
    r_fillet_collar: float,
    *,
    x_spindle_m: float = 0.0,
    tilt_deg: float = 0.0,
    delta_phi_deg: float = 0.0,
    hand: str = "right",
    blade_theta_ittc_rad: float = 0.0,
    disk_center: Sequence[float] = (0.0, 0.0, 0.0),
    include_base_cap: bool = False,
) -> List[Tuple[str, str, r3d.NurbsSurface]]:
    """Build exact rational `(p=2, q=3)` outward-oriented NURBS surface(s) for a circular bolted CPP palm flange."""
    from propforge.cpp.kinematics import rodrigues_rotate_points_jax, spindle_origin_and_axis_jax

    eps = hand_sign(hand)
    orig_j, ax_j = spindle_origin_and_axis_jax(
        x_spindle_m=x_spindle_m,
        tilt_deg=tilt_deg,
        blade_theta_ittc_rad=blade_theta_ittc_rad,
        disk_center=disk_center,
    )
    origin = np.asarray(orig_j, dtype=np.float64)
    k_ax = np.asarray(ax_j, dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(k_ax[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(k_ax, ref)
    e1 /= max(float(np.linalg.norm(e1)), 1.0e-15)
    e2 = np.cross(k_ax, e1)  # e1 x e2 == +k_ax

    s_seat = math.sqrt(max(r_sphere * r_sphere - r_palm * r_palm, (0.55 * r_sphere) ** 2))
    s_base = 0.72 * r_sphere
    s_proud = s_seat + 0.035 * r_palm
    s_prof = np.linspace(s_base, s_proud + 0.85 * r_fillet_collar, 11, dtype=np.float64)
    u_p = (s_prof - s_base) / max(s_prof[-1] - s_base, 1.0e-9)
    # Smooth proud circular bolted palm rim tapering into flared trunnion fillet neck
    u_tail = np.maximum(u_p - 0.45, 0.0) / 0.55
    rho_prof = r_palm * np.where(
        u_p <= 0.45,
        0.96 + 0.04 * np.sin(math.pi * (u_p / 0.45)),
        1.00 - 0.44 * (u_tail ** 1.4),
    )

    nv = len(s_prof)
    v_param = np.linspace(0.0, 1.0, nv, dtype=np.float64)
    ctrl_sr, kv_full = _fit_1d_cubic_curve_control_points(np.column_stack([s_prof, rho_prof]), v_param)
    kv_rhino = kv_full[1:-1]

    # Full 360-deg 4-span exact rational quadratic circle (nu=9, degree_u=2, weights=[1, 1/sqrt(2), 1, ...])
    w_q = 1.0 / math.sqrt(2.0)
    sec_q = math.sqrt(2.0)
    angs_9 = [0.25 * math.pi * i for i in range(9)]
    rmult_9 = [1.0 if (i % 2 == 0) else sec_q for i in range(9)]
    wts_9 = [1.0 if (i % 2 == 0) else w_q for i in range(9)]
    ku_rhino = [0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0]

    # Unrotated Euclidean control points (9, nv, 3): u (+e_az) x v (+k_ax) = +e_rho (radially outward from spindle!)
    P_eucl = np.zeros((9, nv, 3), dtype=np.float64)
    for i in range(9):
        ca, sa = math.cos(angs_9[i]), math.sin(angs_9[i])
        radial_dir = ca * e1 + sa * e2
        for j in range(nv):
            P_eucl[i, j] = origin + float(ctrl_sr[j, 0]) * k_ax + (float(ctrl_sr[j, 1]) * rmult_9[i]) * radial_dir

    P_rot = np.asarray(
        rodrigues_rotate_points_jax(
            jnp.asarray(P_eucl, dtype=jnp.float64),
            float(delta_phi_deg),
            x_spindle_m=x_spindle_m,
            tilt_deg=tilt_deg,
            eps_hand=eps,
            blade_theta_ittc_rad=blade_theta_ittc_rad,
            disk_center=jnp.asarray(disk_center, dtype=jnp.float64),
        ),
        dtype=np.float64,
    )

    surf = r3d.NurbsSurface.Create(3, True, 3, 4, 9, nv)
    for iu, kv in enumerate(ku_rhino):
        surf.KnotsU[iu] = float(kv)
    for iv, kv in enumerate(kv_rhino):
        surf.KnotsV[iv] = float(kv)
    for i in range(9):
        w = wts_9[i]
        for j in range(nv):
            x, y, z = float(P_rot[i, j, 0]), float(P_rot[i, j, 1]), float(P_rot[i, j, 2])
            surf.Points.SetPoint(i, j, r3d.Point4d(w * x, w * y, w * z, w))

    out: List[Tuple[str, str, r3d.NurbsSurface]] = [("palm_flange", "palm_flange", surf)]

    if include_base_cap:
        # Bicubic (p=3, q=3) flat circular inner palm seating disk at s = s_base with outward normal -k_ax
        ug = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
        vg = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
        UU, VV = np.meshgrid(ug, vg, indexing="ij")
        # Smooth Schwarz-Christoffel / elliptical disk mapping [-1,1]^2 -> disk of radius r_palm*0.96
        disk_x = (0.96 * r_palm) * UU * np.sqrt(np.maximum(1.0 - 0.5 * (VV * VV), 0.0))
        disk_y = (0.96 * r_palm) * VV * np.sqrt(np.maximum(1.0 - 0.5 * (UU * UU), 0.0))
        # Reverse VV -> -VV so S_u (+e1) x S_v (-e2) = -k_ax (strictly outward away from blade tip!)
        G_base_unrot = origin[None, None, :] + s_base * k_ax[None, None, :] + disk_x[..., None] * e1 - disk_y[..., None] * e2
        G_base = np.asarray(
            rodrigues_rotate_points_jax(
                jnp.asarray(G_base_unrot, dtype=jnp.float64),
                float(delta_phi_deg),
                x_spindle_m=x_spindle_m,
                tilt_deg=tilt_deg,
                eps_hand=eps,
                blade_theta_ittc_rad=blade_theta_ittc_rad,
                disk_center=jnp.asarray(disk_center, dtype=jnp.float64),
            ),
            dtype=np.float64,
        )
        uc_b, vc_b = _chord_length_uv_params(G_base)
        nd_base = fit_bicubic_nurbs_jax(jnp.asarray(G_base, dtype=jnp.float64), uc_b, vc_b, degree_u=3, degree_v=3)
        out.append(("palm_seating_base", "palm_flange", to_rhino3dm_surface(nd_base)))

    return out


def compute_blade_hub_intersection_curve(
    spec: Any,
    *,
    theta_clock: float = 0.0,
    n_u: int = 49,
) -> Dict[str, Any]:
    """Solve exact 3D blade-hub intersection curve `r_blade(u, v_root(u)) == r_hub(X_local)` along `u in [0, 1]`."""
    meta = _extract_static_meta(spec)
    p_vec = jnp.asarray(spec.pack_design_vector(), dtype=jnp.float64)
    cmap = _reconstruct_law_coeffs(p_vec, meta)
    xi_min = -0.10

    u_samples = jnp.linspace(0.0, 1.0, int(n_u), dtype=jnp.float64)
    v_init = (2.0 / math.pi) * math.asin(-xi_min / (1.0 - xi_min))
    v_curr = np.full(int(n_u), v_init, dtype=np.float64)

    dv_step = 1.0e-4
    for _ in range(5):
        pts0 = np.asarray(
            _eval_metasurface_uv_core(
                u_samples, jnp.asarray(v_curr), cmap, meta, xi_min=xi_min, theta_clock=theta_clock, apply_disk_center=False
            )
        )
        pts1 = np.asarray(
            _eval_metasurface_uv_core(
                u_samples,
                jnp.asarray(v_curr + dv_step),
                cmap,
                meta,
                xi_min=xi_min,
                theta_clock=theta_clock,
                apply_disk_center=False,
            )
        )
        r0 = np.hypot(pts0[:, 1], pts0[:, 2]) - eval_hub_radius_at_x(spec, pts0[:, 0])
        r1 = np.hypot(pts1[:, 1], pts1[:, 2]) - eval_hub_radius_at_x(spec, pts1[:, 0])
        dr_dv = (r1 - r0) / dv_step
        v_curr = np.clip(v_curr - r0 / np.where(np.abs(dr_dv) > 1e-8, dr_dv, 1.0), 0.001, 0.45)

    pts_local = np.asarray(
        _eval_metasurface_uv_core(
            u_samples, jnp.asarray(v_curr), cmap, meta, xi_min=xi_min, theta_clock=theta_clock, apply_disk_center=False
        )
    )
    residual_m = float(np.max(np.abs(np.hypot(pts_local[:, 1], pts_local[:, 2]) - eval_hub_radius_at_x(spec, pts_local[:, 0]))))
    thetas = np.unwrap(np.arctan2(pts_local[:, 2], pts_local[:, 1]))
    shift = round((float(np.mean(thetas)) - float(theta_clock)) / (2.0 * math.pi)) * (2.0 * math.pi)
    thetas_centered = thetas - shift

    dc = np.asarray(spec.disk_center_cfd_m, dtype=np.float64)
    pts_global = pts_local + dc[None, :]
    return {
        "points_m": pts_global,
        "u": np.asarray(u_samples, dtype=np.float64),
        "v_root": v_curr,
        "thetas_rad": thetas_centered,
        "max_radial_residual_m": residual_m,
    }


def _build_stator_vane_nurbs_surfaces(spec: Any, convention: str = "maritime_studio") -> List[r3d.NurbsSurface]:
    """Build untrimmed bicubic NURBS stator vanes spanning hub-to-duct when `spec.stator.enabled` is True."""
    if not spec.stator.enabled or not spec.duct.enabled:
        return []
    D = float(spec.D_m)
    R = float(spec.R_m)
    r_h = float(spec.r_hub_m)
    r_outer = R + float(spec.duct.tip_gap_over_D) * D + 0.005 * D
    r_inner = 0.94 * r_h
    n_vanes = int(spec.stator.n_vanes)
    sign_ax = 1.0 if spec.stator.position == "post_swirl" else -1.0
    x_stator = sign_ax * float(spec.stator.axial_offset_over_D) * D
    c_vane = float(spec.stator.chord_over_D) * D
    toc = float(spec.stator.thickness_over_c)
    foc = float(spec.stator.camber_over_c)
    dc = np.asarray(spec.disk_center_cfd_m, dtype=np.float64)

    nu, nv = 33, 17
    u_g = np.linspace(0.0, 1.0, nu, dtype=np.float64)
    v_g = np.linspace(0.0, 1.0, nv, dtype=np.float64)
    sigma = -np.cos(math.pi * u_g)[:, None]
    s = sigma * sigma
    yt = sigma * (c_vane * 1.9 * toc * (1.0 - s) * (0.55 + 0.45 * (1.0 - s)) + s * (0.006 * c_vane))
    yc = (foc * c_vane) * 4.0 * s * (1.0 - s)

    r_span = (r_inner + (r_outer - r_inner) * v_g)[None, :]
    swirl_rad = np.deg2rad(
        float(spec.stator.swirl_angle_root_deg)
        + (float(spec.stator.swirl_angle_tip_deg) - float(spec.stator.swirl_angle_root_deg)) * v_g
    )[None, :]

    x_2d = (s - 0.5) * c_vane
    y_2d = yc + yt
    X_loc = x_stator + x_2d * np.cos(swirl_rad) - y_2d * np.sin(swirl_rad)
    arc_u = x_2d * np.sin(swirl_rad) + y_2d * np.cos(swirl_rad)

    surfaces: List[r3d.NurbsSurface] = []
    for k in range(n_vanes):
        th_vane = (0.5 * math.pi if convention == "maritime_studio" else 0.0) + (2.0 * math.pi * (k + 0.5) / n_vanes)
        th = th_vane + arc_u / np.maximum(r_span, 1.0e-6)
        pts = np.stack(
            [
                dc[0] + X_loc,
                dc[1] + r_span * np.cos(th),
                dc[2] + r_span * np.sin(th),
            ],
            axis=-1,
        )
        uc_s, vc_s = _chord_length_uv_params(pts)
        nurbs_d = fit_bicubic_nurbs_jax(jnp.asarray(pts), uc_s, vc_s)
        surfaces.append(to_rhino3dm_surface(nurbs_d))
    return surfaces


def _rotate_local_math_grid_to_clock(
    s_local: np.ndarray,
    theta_clock: float,
    disk_center: Sequence[float],
) -> np.ndarray:
    """Rotate a local `theta_clock=0` blade grid around `+X` by `theta_clock` and shift by `disk_center`."""
    pts = np.asarray(s_local, dtype=np.float64)
    ct, st = math.cos(float(theta_clock)), math.sin(float(theta_clock))
    x = pts[..., 0] + float(disk_center[0])
    y = pts[..., 1] * ct - pts[..., 2] * st + float(disk_center[1])
    z = pts[..., 1] * st + pts[..., 2] * ct + float(disk_center[2])
    return np.stack([x, y, z], axis=-1)


def build_cam_nurbs_assembly(
    spec: Any,
    *,
    n_u: int = 49,
    n_v: int = 33,
    xi_min: float = -0.06,
    convention: str = "maritime_studio",
    unloaded: bool = False,
    pretwist_result: Optional[Dict[str, Any]] = None,
    delta_phi_deg: float = 0.0,
    x_spindle_m: float = 0.0,
    tilt_deg: float = 0.0,
) -> Dict[str, Any]:
    """Build complete multi-patch NURBS CAD assembly (blades, TE strips, root fillets, CPP palms,
    clocked hub & boss-cap sectors, clocked duct sectors, stator vanes, and root guides).
    """
    Z = int(spec.Z)
    eps = hand_sign(spec.hand)
    th_blades = blade_clocking_angles_math(Z, hand=spec.hand, convention=convention)
    th_ittc = blade_angles_ittc(Z, hand=spec.hand, theta0=0.0)
    seams = clocked_sector_seams_math(Z, hand=spec.hand, convention=convention)

    cold_local_grid: Optional[np.ndarray] = None
    if pretwist_result is not None and "S_jig_cold" in pretwist_result:
        cold_local_grid = np.asarray(pretwist_result["S_jig_cold"], dtype=np.float64)
    elif unloaded:
        from propforge.gates_and_physics.hydroelastic import solve_cold_to_hot_pretwist

        pt_rep = solve_cold_to_hot_pretwist(spec, n_u=n_u, n_v=n_v)
        cold_local_grid = np.asarray(pt_rep["S_jig_cold"], dtype=np.float64)

    xh_bar, rh_bar, xh_cap, rh_cap = hub_and_boss_cap_meridian_split(spec, n_axial=33)
    xh_full = np.concatenate([xh_bar, xh_cap[1:]])
    rh_full = np.concatenate([rh_bar, rh_cap[1:]])

    laws0 = evaluate_radial_laws_bundle(spec, np.array([0.0], dtype=np.float64))
    c_root = float(laws0["chord_over_D"][0]) * float(spec.D_m)
    t_root = float(laws0["thickness_over_c"][0]) * c_root
    r_f_mid = float(np.clip(float(spec.fillet.r_f_mid_over_t_root) * t_root, 0.002 * float(spec.D_m), 0.14 * float(spec.r_hub_m)))

    blade_surfaces: List[r3d.NurbsSurface] = []
    blade_nurbs_dicts: List[Dict[str, Any]] = []
    te_surfaces: List[r3d.NurbsSurface] = []
    fillet_surfaces: List[r3d.NurbsSurface] = []
    palm_surfaces: List[r3d.NurbsSurface] = []
    guide_curves_rhino: List[r3d.NurbsCurve] = []
    guide_reports: List[Dict[str, Any]] = []

    is_cpp = str(getattr(spec, "kind", "fpp")).strip().lower() == "cpp"
    palm_env: Optional[Dict[str, Any]] = None
    if is_cpp:
        from propforge.cpp.kinematics import evaluate_cpp_palm_and_bolt_envelope

        palm_env = evaluate_cpp_palm_and_bolt_envelope(Z, float(spec.D_m), float(spec.hub.hub_ratio), c_root, t_root)

    for k in range(Z):
        th_k = float(th_blades[k])
        if cold_local_grid is not None:
            S_np = _rotate_local_math_grid_to_clock(cold_local_grid, th_k, spec.disk_center_cfd_m)
        else:
            grid_res = evaluate_metasurface_grid_jax(
                spec,
                n_u=n_u,
                n_v=n_v,
                xi_min=xi_min,
                theta_clock=th_k,
                apply_disk_center=True,
            )
            S_np = np.asarray(grid_res["S"], dtype=np.float64)

        if abs(float(delta_phi_deg)) > 1.0e-12:
            from propforge.cpp.kinematics import rodrigues_rotate_points_jax

            S_np = np.asarray(
                rodrigues_rotate_points_jax(
                    jnp.asarray(S_np, dtype=jnp.float64),
                    float(delta_phi_deg),
                    x_spindle_m=x_spindle_m,
                    tilt_deg=tilt_deg,
                    eps_hand=eps,
                    blade_theta_ittc_rad=float(th_ittc[k]),
                    disk_center=jnp.asarray(spec.disk_center_cfd_m, dtype=jnp.float64),
                ),
                dtype=np.float64,
            )

        # Orient chordwise parameter `u` so `S_u x S_v` points strictly OUTWARD for both Right- and Left-Handed blades!
        S_outward = S_np[::-1, :, :] if eps < 0.0 else S_np
        u_c, v_c = _chord_length_uv_params(S_outward)
        nurbs_k = fit_bicubic_nurbs_jax(jnp.asarray(S_outward, dtype=jnp.float64), u_c, v_c, degree_u=3, degree_v=3)
        blade_nurbs_dicts.append(nurbs_k)
        blade_surfaces.append(to_rhino3dm_surface(nurbs_k))

        # Close cyclic chordwise loop `S_outward[-1] -> S_outward[0]` so TE strip normal points outward downstream
        te_surfaces.append(_build_ruled_te_strip_rhino(S_outward[-1, :, :], S_outward[0, :, :]))

        if getattr(spec.fillet, "enabled", True):
            fillet_surfaces.append(
                _build_root_fillet_nurbs_surface_rhino(
                    S_outward,
                    xh_full,
                    rh_full,
                    r_fillet_mid_m=r_f_mid,
                    beta=float(getattr(spec.fillet, "beta", 1.35)),
                    disk_center=spec.disk_center_cfd_m,
                )
            )

        if is_cpp and palm_env is not None:
            for _, _, p_srf in _build_cpp_palm_flange_nurbs_rhino(
                r_sphere=float(palm_env["r_sphere_m"]),
                r_palm=float(palm_env["palm_radius_m"]),
                r_fillet_collar=max(0.32 * t_root, 0.004 * float(spec.D_m)),
                x_spindle_m=x_spindle_m,
                tilt_deg=tilt_deg,
                delta_phi_deg=delta_phi_deg,
                hand=spec.hand,
                blade_theta_ittc_rad=float(th_ittc[k]),
                disk_center=spec.disk_center_cfd_m,
                include_base_cap=False,
            ):
                palm_surfaces.append(p_srf)

        g_rep = compute_blade_hub_intersection_curve(spec, theta_clock=th_k, n_u=n_u)
        th_lo, th_hi = float(seams[k, 0]), float(seams[k, 1])
        margin_lo = float(np.min(g_rep["thetas_rad"] - th_lo))
        margin_hi = float(np.min(th_hi - g_rep["thetas_rad"]))
        g_rep["sector_seam_lo_rad"] = th_lo
        g_rep["sector_seam_hi_rad"] = th_hi
        g_rep["min_seam_clearance_rad"] = min(margin_lo, margin_hi)
        g_rep["crosses_seam"] = bool(min(margin_lo, margin_hi) <= 0.0)
        guide_reports.append(g_rep)
        guide_curves_rhino.append(_build_cubic_curve_rhino(g_rep["points_m"]))

    hub_sectors = build_clocked_revolved_nurbs_sectors(
        xh_bar, rh_bar, Z=Z, hand=spec.hand, disk_center=spec.disk_center_cfd_m, convention=convention
    )
    boss_cap_sectors = build_clocked_revolved_nurbs_sectors(
        xh_cap, rh_cap, Z=Z, hand=spec.hand, disk_center=spec.disk_center_cfd_m, convention=convention
    )

    duct_sectors: List[Tuple[r3d.NurbsSurface, Tuple[float, float]]] = []
    if spec.duct.enabled:
        xd, rd = duct_meridian_profile(spec, n_loop=57)
        # Reverse meridian traversal `(xd[::-1], rd[::-1])` for `.3dm` so `S_u x S_v` points outward from the foil!
        duct_sectors = build_clocked_revolved_nurbs_sectors(
            xd[::-1], rd[::-1], Z=Z, hand=spec.hand, disk_center=spec.disk_center_cfd_m, convention=convention
        )

    stator_surfaces = _build_stator_vane_nurbs_surfaces(spec, convention=convention)

    return {
        "Z": Z,
        "blade_clocking_rad": th_blades,
        "sector_seams_rad": seams,
        "blade_surfaces": blade_surfaces,
        "blade_nurbs_dicts": blade_nurbs_dicts,
        "te_surfaces": te_surfaces,
        "fillet_surfaces": fillet_surfaces,
        "palm_surfaces": palm_surfaces,
        "hub_sectors": hub_sectors,
        "boss_cap_sectors": boss_cap_sectors,
        "duct_sectors": duct_sectors,
        "stator_surfaces": stator_surfaces,
        "guide_curves": guide_curves_rhino,
        "guide_reports": guide_reports,
    }


def export_nurbs_3dm(
    spec: Any,
    out_path: Union[str, Path],
    *,
    n_u: int = 49,
    n_v: int = 33,
    convention: str = "maritime_studio",
    unloaded: bool = False,
    pretwist_result: Optional[Dict[str, Any]] = None,
    delta_phi_deg: float = 0.0,
    x_spindle_m: float = 0.0,
    tilt_deg: float = 0.0,
) -> Dict[str, Any]:
    """Export untrimmed multi-patch NURBS `.3dm` archive with clocked `pi/Z` hub, boss-cap & duct seams."""
    assembly = build_cam_nurbs_assembly(
        spec,
        n_u=n_u,
        n_v=n_v,
        convention=convention,
        unloaded=unloaded,
        pretwist_result=pretwist_result,
        delta_phi_deg=delta_phi_deg,
        x_spindle_m=x_spindle_m,
        tilt_deg=tilt_deg,
    )
    model = r3d.File3dm()
    model.Settings.ModelUnitSystem = r3d.UnitSystem.Meters

    def _add_layer(name: str, rgba: Tuple[int, int, int, int]) -> int:
        idx = len(model.Layers)
        layer = r3d.Layer()
        layer.Name = name
        layer.Color = rgba
        model.Layers.Add(layer)
        return idx

    idx_blades = _add_layer("Blades_NURBS", (218, 165, 68, 255))
    idx_te = _add_layer("Blades_TE_Caps", (235, 110, 75, 255))
    idx_fillets = _add_layer("Blades_Root_Fillets", (245, 158, 11, 255))
    idx_palms = _add_layer("CPP_Palm_Flanges", (20, 184, 166, 255))
    idx_hub = _add_layer("Hub_Clocked_Sectors", (110, 145, 175, 255))
    idx_boss = _add_layer("Boss_Cap_Clocked_Sectors", (90, 125, 160, 255))
    idx_duct = _add_layer("Duct_Clocked_Sectors", (56, 189, 248, 255))
    idx_stator = _add_layer("Stator_NURBS", (168, 85, 247, 255))
    idx_guides = _add_layer("Root_Intersection_Guides", (34, 197, 94, 255))

    for k, surf in enumerate(assembly["blade_surfaces"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_blades
        attr.Name = f"blade_{k}_nurbs"
        attr.SetUserString("SemanticPatch", "blade_skin")
        attr.SetUserString("BladeIndex", str(k))
        model.Objects.AddSurface(surf, attr)

    for k, te_surf in enumerate(assembly["te_surfaces"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_te
        attr.Name = f"blade_{k}_te_cap"
        attr.SetUserString("SemanticPatch", "blade_te")
        attr.SetUserString("BladeIndex", str(k))
        model.Objects.AddSurface(te_surf, attr)

    for k, f_surf in enumerate(assembly["fillet_surfaces"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_fillets
        attr.Name = f"blade_{k}_root_fillet"
        attr.SetUserString("SemanticPatch", "root_fillet")
        attr.SetUserString("BladeIndex", str(k))
        model.Objects.AddSurface(f_surf, attr)

    for k, p_surf in enumerate(assembly["palm_surfaces"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_palms
        attr.Name = f"cpp_palm_flange_{k}"
        attr.SetUserString("SemanticPatch", "palm_flange")
        attr.SetUserString("BladeIndex", str(k))
        model.Objects.AddSurface(p_surf, attr)

    for k, (h_surf, (th_lo, th_hi)) in enumerate(assembly["hub_sectors"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_hub
        attr.Name = f"hub_sector_{k}"
        attr.SetUserString("SemanticPatch", "hub")
        attr.SetUserString("SectorIndex", str(k))
        attr.SetUserString("SeamMinusRad", f"{th_lo:.12f}")
        attr.SetUserString("SeamPlusRad", f"{th_hi:.12f}")
        model.Objects.AddSurface(h_surf, attr)

    for k, (b_surf, (th_lo, th_hi)) in enumerate(assembly["boss_cap_sectors"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_boss
        attr.Name = f"boss_cap_sector_{k}"
        attr.SetUserString("SemanticPatch", "boss_cap")
        attr.SetUserString("SectorIndex", str(k))
        attr.SetUserString("SeamMinusRad", f"{th_lo:.12f}")
        attr.SetUserString("SeamPlusRad", f"{th_hi:.12f}")
        model.Objects.AddSurface(b_surf, attr)

    for k, (d_surf, (th_lo, th_hi)) in enumerate(assembly["duct_sectors"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_duct
        attr.Name = f"duct_sector_{k}"
        attr.SetUserString("SemanticPatch", "duct")
        attr.SetUserString("SectorIndex", str(k))
        attr.SetUserString("SeamMinusRad", f"{th_lo:.12f}")
        attr.SetUserString("SeamPlusRad", f"{th_hi:.12f}")
        model.Objects.AddSurface(d_surf, attr)

    for k, s_surf in enumerate(assembly["stator_surfaces"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_stator
        attr.Name = f"stator_vane_{k}"
        attr.SetUserString("SemanticPatch", "stator")
        model.Objects.AddSurface(s_surf, attr)

    for k, crv in enumerate(assembly["guide_curves"]):
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_guides
        attr.Name = f"blade_{k}_hub_intersection"
        attr.SetUserString("BladeIndex", str(k))
        model.Objects.AddCurve(crv, attr)

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok = model.Write(str(p), 7)
    if not ok or not p.is_file():
        raise RuntimeError(f"rhino3dm failed writing .3dm archive to {p}")

    return {
        "path": str(p),
        "Z": assembly["Z"],
        "n_blades": len(assembly["blade_surfaces"]),
        "n_root_fillets": len(assembly["fillet_surfaces"]),
        "n_palm_flanges": len(assembly["palm_surfaces"]),
        "n_hub_sectors": len(assembly["hub_sectors"]),
        "n_boss_cap_sectors": len(assembly["boss_cap_sectors"]),
        "n_duct_sectors": len(assembly["duct_sectors"]),
        "n_stator_vanes": len(assembly["stator_surfaces"]),
        "n_guide_curves": len(assembly["guide_curves"]),
        "min_seam_clearance_rad": float(min(g["min_seam_clearance_rad"] for g in assembly["guide_reports"])),
        "any_seam_crossing": any(g["crosses_seam"] for g in assembly["guide_reports"]),
        "is_unloaded_cnc": bool(unloaded or (pretwist_result is not None)),
    }


def export_blade_geometry_3dm(
    geom: Any,
    out_path: Union[str, Path],
    *,
    nozzle_spec: Optional[Any] = None,
) -> Dict[str, Any]:
    """Export an Adriti Maritime Studio `BladeGeometry` to an untrimmed multi-patch `.3dm` NURBS archive in SI metres."""
    from propforge.cad_exchange.step_ap242 import _blade_geometry_to_wrap_grid

    model = r3d.File3dm()
    model.Settings.ModelUnitSystem = r3d.UnitSystem.Meters

    def _add_layer(name: str, rgba: Tuple[int, int, int, int]) -> int:
        idx = len(model.Layers)
        layer = r3d.Layer()
        layer.Name = name
        layer.Color = rgba
        model.Layers.Add(layer)
        return idx

    idx_blades = _add_layer("Blades_NURBS", (218, 165, 68, 255))
    idx_te = _add_layer("Blades_TE_Caps", (235, 110, 75, 255))
    idx_fillets = _add_layer("Blades_Root_Fillets", (245, 158, 11, 255))
    idx_palms = _add_layer("CPP_Palm_Flanges", (20, 184, 166, 255))
    idx_hub = _add_layer("Hub_Clocked_Sectors", (110, 145, 175, 255))
    idx_boss = _add_layer("Boss_Cap_Clocked_Sectors", (90, 125, 160, 255))
    idx_duct = _add_layer("Duct_Clocked_Sectors", (56, 189, 248, 255))

    Z = int(geom.Z)
    eps = hand_sign(geom.hand)
    th_ittc = blade_angles_ittc(Z, hand=geom.hand, theta0=0.0)

    if getattr(geom, "hub_x_m", None) is not None and len(geom.hub_x_m) >= 8:
        hx = np.asarray(geom.hub_x_m, dtype=np.float64)
        hr = np.asarray(geom.hub_r_m, dtype=np.float64)
    else:
        r_h = float(geom.r_hub_m)
        hx = np.linspace(-0.45 * float(geom.D_m) * float(geom.hub_ratio), 0.75 * float(geom.D_m) * float(geom.hub_ratio), 31)
        hr = np.full_like(hx, r_h)
        hr[-9:] = r_h * np.sqrt(np.clip(1.0 - np.linspace(0.0, 0.96, 9) ** 2, 0.04, 1.0))

    split_idx = max(min(int(0.68 * len(hx)), len(hx) - 4), 4)
    hx_bar, hr_bar = hx[: split_idx + 1], hr[: split_idx + 1]
    hx_cap, hr_cap = hx[split_idx:], hr[split_idx:]

    st0 = sorted(geom.stations, key=lambda s: float(s.r_m))[0]
    r_f_mid = max(float(getattr(geom, "root_fillet_r1_m", 0.0) or 0.0), 0.35 * float(st0.t_max_m))
    is_cpp = str(getattr(geom, "kind", "fpp")).strip().lower() == "cpp"
    palm_env_bg: Optional[Dict[str, Any]] = None
    if is_cpp:
        from propforge.cpp.kinematics import evaluate_cpp_palm_and_bolt_envelope

        palm_env_bg = evaluate_cpp_palm_and_bolt_envelope(
            Z,
            float(geom.D_m),
            float(geom.hub_ratio),
            float(st0.chord_m),
            float(st0.t_max_m),
            palm_diameter_over_D=getattr(getattr(geom, "spindle", None), "palm_diameter_over_D", None),
        )

    for k in range(Z):
        S_wrap = _blade_geometry_to_wrap_grid(geom, theta_blade_ittc=float(th_ittc[k]), n_half_chord=25)
        S_out = S_wrap[::-1, :, :] if eps < 0.0 else S_wrap
        u_j, v_j = _chord_length_uv_params(S_out)
        nd = fit_bicubic_nurbs_jax(jnp.asarray(S_out, dtype=jnp.float64), u_j, v_j)
        attr = r3d.ObjectAttributes()
        attr.LayerIndex = idx_blades
        attr.Name = f"blade_{k}_nurbs"
        attr.SetUserString("SemanticPatch", "blade_skin")
        attr.SetUserString("BladeIndex", str(k))
        model.Objects.AddSurface(to_rhino3dm_surface(nd), attr)

        te_srf = _build_ruled_te_strip_rhino(S_out[-1, :, :], S_out[0, :, :])
        attr_te = r3d.ObjectAttributes()
        attr_te.LayerIndex = idx_te
        attr_te.Name = f"blade_{k}_te_cap"
        attr_te.SetUserString("SemanticPatch", "blade_te")
        attr_te.SetUserString("BladeIndex", str(k))
        model.Objects.AddSurface(te_srf, attr_te)

        f_srf = _build_root_fillet_nurbs_surface_rhino(
            S_out, hx, hr, r_fillet_mid_m=r_f_mid, disk_center=geom.disk_center_cfd_m
        )
        attr_f = r3d.ObjectAttributes()
        attr_f.LayerIndex = idx_fillets
        attr_f.Name = f"blade_{k}_root_fillet"
        attr_f.SetUserString("SemanticPatch", "root_fillet")
        attr_f.SetUserString("BladeIndex", str(k))
        model.Objects.AddSurface(f_srf, attr_f)

        if is_cpp and palm_env_bg is not None:
            sp_obj = getattr(geom, "spindle", None)
            for _, _, p_srf in _build_cpp_palm_flange_nurbs_rhino(
                r_sphere=float(palm_env_bg["r_sphere_m"]),
                r_palm=float(palm_env_bg["palm_radius_m"]),
                r_fillet_collar=max(0.32 * float(st0.t_max_m), 0.004 * float(geom.D_m)),
                x_spindle_m=float(getattr(sp_obj, "x_spindle_m", 0.0) or 0.0),
                tilt_deg=float(getattr(sp_obj, "tilt_deg", 0.0) or 0.0),
                delta_phi_deg=float(getattr(sp_obj, "pitch_offset_deg", 0.0) or 0.0),
                hand=geom.hand,
                blade_theta_ittc_rad=float(th_ittc[k]),
                disk_center=geom.disk_center_cfd_m,
                include_base_cap=False,
            ):
                attr_p = r3d.ObjectAttributes()
                attr_p.LayerIndex = idx_palms
                attr_p.Name = f"cpp_palm_flange_{k}"
                attr_p.SetUserString("SemanticPatch", "palm_flange")
                attr_p.SetUserString("BladeIndex", str(k))
                model.Objects.AddSurface(p_srf, attr_p)

    hub_secs = build_clocked_revolved_nurbs_sectors(
        hx_bar, hr_bar, Z=Z, hand=geom.hand, disk_center=geom.disk_center_cfd_m, convention="maritime_studio"
    )
    for k, (hsrf, (th_lo, th_hi)) in enumerate(hub_secs):
        attr_h = r3d.ObjectAttributes()
        attr_h.LayerIndex = idx_hub
        attr_h.Name = f"hub_sector_{k}"
        attr_h.SetUserString("SemanticPatch", "hub")
        attr_h.SetUserString("SeamMinusRad", f"{th_lo:.12f}")
        attr_h.SetUserString("SeamPlusRad", f"{th_hi:.12f}")
        model.Objects.AddSurface(hsrf, attr_h)

    boss_secs = build_clocked_revolved_nurbs_sectors(
        hx_cap, hr_cap, Z=Z, hand=geom.hand, disk_center=geom.disk_center_cfd_m, convention="maritime_studio"
    )
    for k, (bsrf, (th_lo, th_hi)) in enumerate(boss_secs):
        attr_b = r3d.ObjectAttributes()
        attr_b.LayerIndex = idx_boss
        attr_b.Name = f"boss_cap_sector_{k}"
        attr_b.SetUserString("SemanticPatch", "boss_cap")
        attr_b.SetUserString("SeamMinusRad", f"{th_lo:.12f}")
        attr_b.SetUserString("SeamPlusRad", f"{th_hi:.12f}")
        model.Objects.AddSurface(bsrf, attr_b)

    n_duct = 0
    if (
        nozzle_spec is not None
        and getattr(nozzle_spec, "enabled", False)
        and str(getattr(nozzle_spec, "profile", "none") or "none").lower() != "none"
    ):
        from types import SimpleNamespace

        proxy_spec = SimpleNamespace(
            D_m=float(geom.D_m),
            R_m=0.5 * float(geom.D_m),
            duct=SimpleNamespace(
                length_over_D=float(getattr(nozzle_spec, "length_over_D", 0.50)),
                tip_gap_over_D=float(getattr(nozzle_spec, "tip_gap_over_D", 0.008)),
                chord_angle_deg=float(getattr(nozzle_spec, "chord_angle_deg", 10.2)),
                max_thickness_over_c=0.15,
                camber_over_c=-0.03 if "33" in str(getattr(nozzle_spec, "profile", "")) else 0.05,
                te_thickness_over_c=0.012,
                axial_center_over_D=0.0,
            ),
        )
        xd, rd = duct_meridian_profile(proxy_spec, n_loop=57)
        for k, (dsrf, _) in enumerate(
            build_clocked_revolved_nurbs_sectors(
                xd[::-1], rd[::-1], Z=Z, hand=geom.hand, disk_center=geom.disk_center_cfd_m, convention="maritime_studio"
            )
        ):
            attr_d = r3d.ObjectAttributes()
            attr_d.LayerIndex = idx_duct
            attr_d.Name = f"duct_sector_{k}"
            attr_d.SetUserString("SemanticPatch", "duct")
            model.Objects.AddSurface(dsrf, attr_d)
            n_duct += 1

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not model.Write(str(p), 7) or not p.is_file():
        raise RuntimeError(f"rhino3dm failed writing {p}")
    return {
        "path": str(p),
        "Z": Z,
        "n_blades": Z,
        "n_root_fillets": Z,
        "n_palm_flanges": Z if is_cpp else 0,
        "n_hub_sectors": len(hub_secs),
        "n_boss_cap_sectors": len(boss_secs),
        "n_duct_sectors": n_duct,
    }


def export_cpp_blade_palm_3dm(
    spec_or_geom: Any,
    out_path: Union[str, Path],
    *,
    unloaded: bool = False,
    pretwist_result: Optional[Dict[str, Any]] = None,
    delta_phi_deg: float = 0.0,
    x_spindle_m: float = 0.02,
    tilt_deg: float = 4.0,
    blade_idx: int = 0,
    n_u: int = 49,
    n_v: int = 33,
) -> Dict[str, Any]:
    """Export an individual 5-axis CNC-machined CPP blade + circular bolted palm flange + palm-root fillet
    component as an untrimmed outward-oriented `.3dm` NURBS archive in SI metres (Hot Running or `Unloaded CNC`).
    """
    from propforge.cad_exchange.step_ap242 import _blade_geometry_to_wrap_grid
    from propforge.cpp.kinematics import (
        compute_spherical_cpp_hub_meridian,
        evaluate_cpp_palm_and_bolt_envelope,
        rodrigues_rotate_points_jax,
    )

    model = r3d.File3dm()
    model.Settings.ModelUnitSystem = r3d.UnitSystem.Meters

    def _add_layer(name: str, rgba: Tuple[int, int, int, int]) -> int:
        idx = len(model.Layers)
        layer = r3d.Layer()
        layer.Name = name
        layer.Color = rgba
        model.Layers.Add(layer)
        return idx

    idx_blade = _add_layer("CNC_CPP_Blade_NURBS", (218, 165, 68, 255))
    idx_te = _add_layer("CNC_CPP_Blade_TE_Cap", (235, 110, 75, 255))
    idx_fillet = _add_layer("CNC_CPP_Palm_Root_Fillet", (245, 158, 11, 255))
    idx_palm = _add_layer("CNC_CPP_Bolted_Palm_Flange", (20, 184, 166, 255))

    is_hullres = hasattr(spec_or_geom, "stations") and hasattr(spec_or_geom, "hub_ratio")
    if is_hullres:
        geom_use = spec_or_geom
        if unloaded and not bool(getattr(geom_use, "is_unloaded_manufacturing", False)):
            from hullres.blade import strength

            geom_use, _ = strength.compute_unloaded_geometry(geom_use, rpm=120.0, n_rad_el=6, n_chord_el=6, n_thick_el=2)
        Z = int(geom_use.Z)
        D_m = float(geom_use.D_m)
        hub_ratio = float(geom_use.hub_ratio)
        hand = str(geom_use.hand)
        dc = tuple(float(x) for x in geom_use.disk_center_cfd_m)
        b_idx = int(blade_idx) % Z
        th_ittc_b = float(blade_angles_ittc(Z, hand=hand, theta0=0.0)[b_idx])
        st0 = sorted(geom_use.stations, key=lambda s: float(s.r_m))[0]
        c_root, t_root = float(st0.chord_m), float(st0.t_max_m)
        S_np = _blade_geometry_to_wrap_grid(geom_use, theta_blade_ittc=th_ittc_b, n_half_chord=max(n_u // 2 + 1, 25))
        if abs(float(delta_phi_deg)) > 1.0e-12:
            S_np = np.asarray(
                rodrigues_rotate_points_jax(
                    jnp.asarray(S_np, dtype=jnp.float64),
                    float(delta_phi_deg),
                    x_spindle_m=x_spindle_m,
                    tilt_deg=tilt_deg,
                    eps_hand=hand_sign(hand),
                    blade_theta_ittc_rad=th_ittc_b,
                    disk_center=jnp.asarray(dc, dtype=jnp.float64),
                ),
                dtype=np.float64,
            )
    else:
        Z = int(spec_or_geom.Z)
        D_m = float(spec_or_geom.D_m)
        hub_ratio = float(spec_or_geom.hub.hub_ratio)
        hand = str(spec_or_geom.hand)
        dc = tuple(float(x) for x in spec_or_geom.disk_center_cfd_m)
        b_idx = int(blade_idx) % Z
        th_math_b = float(blade_clocking_angles_math(Z, hand=hand, convention="maritime_studio")[b_idx])
        th_ittc_b = float(blade_angles_ittc(Z, hand=hand, theta0=0.0)[b_idx])
        laws0 = evaluate_radial_laws_bundle(spec_or_geom, np.array([0.0], dtype=np.float64))
        c_root = float(laws0["chord_over_D"][0]) * D_m
        t_root = float(laws0["thickness_over_c"][0]) * c_root

        if pretwist_result is not None and "S_jig_cold" in pretwist_result:
            S_np = _rotate_local_math_grid_to_clock(pretwist_result["S_jig_cold"], th_math_b, dc)
        elif unloaded:
            from propforge.gates_and_physics.hydroelastic import solve_cold_to_hot_pretwist

            pt = solve_cold_to_hot_pretwist(spec_or_geom, n_u=n_u, n_v=n_v)
            S_np = _rotate_local_math_grid_to_clock(pt["S_jig_cold"], th_math_b, dc)
        else:
            S_np = np.asarray(
                evaluate_metasurface_grid_jax(
                    spec_or_geom, n_u=n_u, n_v=n_v, xi_min=0.0, theta_clock=th_math_b, apply_disk_center=True
                )["S"],
                dtype=np.float64,
            )

        if abs(float(delta_phi_deg)) > 1.0e-12:
            S_np = np.asarray(
                rodrigues_rotate_points_jax(
                    jnp.asarray(S_np, dtype=jnp.float64),
                    float(delta_phi_deg),
                    x_spindle_m=x_spindle_m,
                    tilt_deg=tilt_deg,
                    eps_hand=hand_sign(hand),
                    blade_theta_ittc_rad=th_ittc_b,
                    disk_center=jnp.asarray(dc, dtype=jnp.float64),
                ),
                dtype=np.float64,
            )

    eps = hand_sign(hand)
    S_out = S_np[::-1, :, :] if eps < 0.0 else S_np
    u_c, v_c = _chord_length_uv_params(S_out)
    nd_blade = fit_bicubic_nurbs_jax(jnp.asarray(S_out, dtype=jnp.float64), u_c, v_c, degree_u=3, degree_v=3)

    attr_b = r3d.ObjectAttributes()
    attr_b.LayerIndex = idx_blade
    attr_b.Name = f"blade_{b_idx}_nurbs"
    attr_b.SetUserString("SemanticPatch", "blade_skin")
    attr_b.SetUserString("ManufacturingState", "unloaded_cnc" if (unloaded or pretwist_result is not None) else "hot_running")
    model.Objects.AddSurface(to_rhino3dm_surface(nd_blade), attr_b)

    te_srf = _build_ruled_te_strip_rhino(S_out[-1, :, :], S_out[0, :, :])
    attr_te = r3d.ObjectAttributes()
    attr_te.LayerIndex = idx_te
    attr_te.Name = f"blade_{b_idx}_te_cap"
    attr_te.SetUserString("SemanticPatch", "blade_te")
    model.Objects.AddSurface(te_srf, attr_te)

    xh_sph, rh_sph, r_sphere = compute_spherical_cpp_hub_meridian(D_m, hub_ratio, x_spindle_m=x_spindle_m, n_pts=49)
    palm_env = evaluate_cpp_palm_and_bolt_envelope(Z, D_m, hub_ratio, c_root, t_root)
    r_fillet_col = max(0.32 * t_root, 0.004 * D_m)

    f_srf = _build_root_fillet_nurbs_surface_rhino(S_out, xh_sph, rh_sph, r_fillet_mid_m=0.65 * r_fillet_col, disk_center=dc)
    attr_f = r3d.ObjectAttributes()
    attr_f.LayerIndex = idx_fillet
    attr_f.Name = f"blade_{b_idx}_root_fillet"
    attr_f.SetUserString("SemanticPatch", "root_fillet")
    model.Objects.AddSurface(f_srf, attr_f)

    palm_patches = _build_cpp_palm_flange_nurbs_rhino(
        r_sphere=r_sphere,
        r_palm=float(palm_env["palm_radius_m"]),
        r_fillet_collar=r_fillet_col,
        x_spindle_m=x_spindle_m,
        tilt_deg=tilt_deg,
        delta_phi_deg=delta_phi_deg,
        hand=hand,
        blade_theta_ittc_rad=th_ittc_b,
        disk_center=dc,
        include_base_cap=True,
    )
    for sub_nm, sem_tag, p_srf in palm_patches:
        attr_p = r3d.ObjectAttributes()
        attr_p.LayerIndex = idx_palm
        attr_p.Name = f"cpp_{sub_nm}_{b_idx}"
        attr_p.SetUserString("SemanticPatch", sem_tag)
        model.Objects.AddSurface(p_srf, attr_p)

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not model.Write(str(p), 7) or not p.is_file():
        raise RuntimeError(f"rhino3dm failed writing individual CNC CPP blade+palm archive to {p}")

    return {
        "path": str(p),
        "format": "RHINO_3DM",
        "blade_index": b_idx,
        "is_unloaded_cnc": bool(unloaded or (pretwist_result is not None)),
        "palm_diameter_m": float(palm_env["palm_diameter_m"]),
        "bolt_count": int(palm_env["bolt_count"]),
        "bolt_designation": str(palm_env["bolt_designation"]),
        "n_nurbs_surfaces": 3 + len(palm_patches),
    }
