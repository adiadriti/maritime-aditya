"""
test_swarm_universal_hull_regimes.py — End-to-end verification of:
  1. Universal CAD Auto-Normalizer (mm/km units, Y-up & -x bow axes, off-centerline monohull dy shift,
     superstructure mast draft immunity, omitted draft/speed inference),
  2. Submerged vehicles (A_WP = 0 hydrostatics, pendulum BG stability, single-phase domain, Hoerner drag),
  3. Multihulls (catamaran demihull B_WL/CB_demi, dry-tunnel skeg detection, 1..4 shaft placement, Molland drag),
  4. High-speed semi-displacement & Savitsky (1964) planing + high-Fn domain cap,
  5. Bluff barges, V = 0 static bollard, transom negative t/w_T, Kort 19A/37 thrust split & waterjet coupling,
  6. Free-surface prism sliver guard & solver LSQ gradient defaults.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from hullres import arrangement as arr_mod
from hullres import autosize as az
from hullres import cad_autoinfer as cai
from hullres import features as feat_mod
from hullres import hydrostatics as hydro
from hullres import motion_dfbi
from hullres import naval_arch as na
from hullres import propeller as pr
from hullres import propdesign as pd_mod
from hullres import sequencing
from hullres import solver_pyfluent as sol
from hullres import stability as stab
from hullres import waves as wv
from hullres import yplus as yp

ROOT = Path(__file__).resolve().parents[1]
TRANSOM_STL = ROOT / "examples" / "transom" / "transom_full.stl"


def _base_cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def _make_ellipsoid_uuv(L: float = 12.0, B: float = 1.4, H: float = 1.4) -> trimesh.Trimesh:
    sph = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    sph.apply_scale([L, B, H])
    return sph


def _make_catamaran_mesh(L: float = 40.0, B_demi: float = 2.4, H_demi: float = 3.2, y_sep: float = 11.6) -> trimesh.Trimesh:
    """Two slender demihulls at y = ±y_sep/2 connected by a dry upper wetdeck bridge above z = 2.4 m."""
    stbd = trimesh.creation.box(extents=[L, B_demi, H_demi])
    stbd.apply_translation([0.0, 0.5 * y_sep, 0.5 * H_demi])
    port = trimesh.creation.box(extents=[L, B_demi, H_demi])
    port.apply_translation([0.0, -0.5 * y_sep, 0.5 * H_demi])
    bridge = trimesh.creation.box(extents=[0.75 * L, y_sep + B_demi, 0.8])
    bridge.apply_translation([0.0, 0.0, H_demi + 0.35])
    return trimesh.util.concatenate([stbd, port, bridge])


def _make_planing_vhull(L: float = 18.0, B: float = 4.6, D: float = 2.0, beta_deg: float = 18.0) -> trimesh.Trimesh:
    """Watertight prismatic V-hull with flat transom at -x (bow at +x in raw CAD) and pointed stem."""
    rise = 0.5 * B * math.tan(math.radians(beta_deg))
    xs = np.linspace(-0.5 * L, 0.5 * L, 25)
    verts = []
    faces = []
    # Build closed cross-sections tapering to a fine stem near +0.5 L
    n_sec = len(xs)
    for x in xs:
        u = (x + 0.5 * L) / L  # 0 at transom, 1 at bow
        taper = max(1.0 - (max(u - 0.55, 0.0) / 0.45) ** 1.6, 0.04)
        hw = 0.5 * B * taper
        zk = 0.15 * D * (max(u - 0.75, 0.0) / 0.25) ** 2
        zc = zk + rise * taper
        zd = D + 0.15 * D * u
        # 5-point perimeter: keel -> stbd chine -> stbd sheer -> port sheer -> port chine
        verts.extend([
            [x, 0.0, zk],
            [x, hw, zc],
            [x, 1.05 * hw, zd],
            [x, -1.05 * hw, zd],
            [x, -hw, zc],
        ])
    verts_a = np.asarray(verts, dtype=float)
    for i in range(n_sec - 1):
        b0 = 5 * i
        b1 = 5 * (i + 1)
        for k in range(5):
            kn = (k + 1) % 5
            faces.append([b0 + k, b1 + k, b1 + kn])
            faces.append([b0 + k, b1 + kn, b0 + kn])
    # Cap aft transom (i = 0) and bow tip (i = n_sec - 1)
    for k in range(1, 4):
        faces.append([0, k + 1, k])
    b_last = 5 * (n_sec - 1)
    for k in range(1, 4):
        faces.append([b_last, b_last + k, b_last + k + 1])
    m = trimesh.Trimesh(vertices=verts_a, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(m)
    return m


# --------------------------------------------------------------------------------------
# 1. Universal CAD Auto-Normalizer (Units, Axes, Off-Centerline Shift, Mast Immunity)
# --------------------------------------------------------------------------------------
def test_autoinfer_mm_units_yup_and_backwards_bow(tmp_path):
    # Start from transom_full.stl (L ~ 4 m, bow +x, +z up), scale by 20,000 -> 80,000 mm (80 m ship in mm),
    # flip bow to -x, and swap Y-up (+z -> +y, +y -> -z)
    m = trimesh.load_mesh(str(TRANSOM_STL))
    m.apply_scale(20000.0)  # 80,000 mm = 80 m ship
    R_weird = np.array([
        [-1.0, 0.0, 0.0, 0.0],  # bow now at -x
        [0.0, 0.0, 1.0, 0.0],   # up now at +y
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    m.apply_transform(R_weird)
    stl_p = tmp_path / "ship_mm_yup_negx.stl"
    m.export(str(stl_p))

    diag = cai.infer_hull_cad_and_envelope(stl_p)
    assert diag["ok"] is True
    assert diag["units_detected"] == "mm"
    assert diag["units_scale"] == pytest.approx(1.0e-3)
    assert diag["L_hull_m"] == pytest.approx(80.0, rel=0.02)
    assert diag["up_axis"] == "+y"
    assert diag["length_axis"] == "-x"
    assert diag["axes_changed_from_default"] is True
    assert diag["water_type"] == "seawater"
    assert diag["scale_ambiguous_model_vs_ship"] is False


def test_off_centerline_monohull_is_centered_never_mirrored_into_catamaran(tmp_path):
    m = trimesh.load_mesh(str(TRANSOM_STL))
    m.apply_scale(10.0)  # L ~ 40 m, B ~ 4.5 m
    # Shift entire full monohull to y in [+6.0, +10.5] m (all y > 0!)
    m.apply_translation([0.0, 8.25, 0.0])
    stl_p = tmp_path / "shifted_monohull.stl"
    m.export(str(stl_p))

    cfg = _base_cfg()
    cfg["hull"].update({"file": str(stl_p), "mesh_file": str(stl_p), "units_scale": 1.0})
    # Leave waterline & speed omitted (None) to test full autonomous setup at the same time!
    cfg["waterline"] = {"draft": None, "displacement_t": None, "volume_m3": None, "waterline_z": None, "trim_deg": 0.0}
    cfg["speed"] = {"speed_ms": None, "speed_knots": None, "froude": None}

    params = hydro.compute_parametric_setup(cfg, stl_p, tmp_path / "out_shifted", stability_curves=False)
    assert params["symmetry"]["input_kind"] == "full"
    # +8.25 m in model +y rotates to -8.25 m in CFD y (+x bow -> -x_cfd, +y_model -> -y_cfd), so centering adds +8.25 m!
    assert abs(params["baseline_adjustment"]["translate"][1]) == pytest.approx(8.25, abs=1e-2)
    b_cfd = params["baseline_adjustment"]["hull_bounds_cfd_frame"]
    assert b_cfd[0][1] == pytest.approx(-b_cfd[1][1], abs=2e-2)
    assert params["hydrostatics"]["n_hulls"] == 1
    assert abs(params["hydrostatics"]["TCB"]) < 1e-3
    assert params["speed"]["V"] > 0.0
    assert params["auto_setup_diagnostic"]["ok"] is True


def test_mast_and_superstructure_do_not_submerge_hull_draft(tmp_path):
    hull_box = trimesh.creation.box(extents=[60.0, 10.0, 6.0])
    hull_box.apply_translation([0.0, 0.0, 3.0])  # keel at 0, main deck at 6 m
    mast = trimesh.creation.box(extents=[2.0, 1.0, 18.0])
    mast.apply_translation([-5.0, 0.0, 15.0])    # top of mast at 24 m (4x main hull depth!)
    ship_with_mast = trimesh.util.concatenate([hull_box, mast])

    diag = cai.infer_hull_cad_and_envelope(ship_with_mast)
    # Design draft must reflect the 6 m main hull (~2.4 - 3.6 m), NEVER 0.45 * 24 m = 10.8 m!
    assert diag["up_axis"] == "+z"
    assert 1.8 <= diag["T_design_m"] <= 4.2
    assert diag["freeboard_est_m"] > 1.5

    # Multi-solid shaped monohull + wide deckhouse (7.5 m = 0.652 B) + 14 m mast (24 m total height)
    box = trimesh.creation.box(extents=[68.0, 11.5, 6.0])
    for _ in range(3):
        box = box.subdivide()
    v = box.vertices.copy()
    xi = v[:, 0] / 68.0
    zeta = (v[:, 2] + 3.0) / 6.0
    bow_fac = np.where(
        xi < 0.0,
        np.clip(1.0 - 0.94 * (np.maximum(0.0, -xi) / 0.50) ** 1.35, 0.05, 1.0),
        np.clip(1.0 - 0.35 * (np.maximum(0.0, xi) / 0.50) ** 1.6, 0.45, 1.0),
    )
    v[:, 1] *= bow_fac * (0.72 + 0.28 * np.sqrt(np.clip(zeta, 0.0, 1.0)))
    v[:, 2] += 3.0
    hull_shaped = trimesh.Trimesh(vertices=v, faces=box.faces, process=True)
    trimesh.repair.fix_normals(hull_shaped)
    deckhouse = trimesh.creation.box(extents=[16.0, 7.5, 5.0])
    deckhouse.apply_translation([-8.0, 0.0, 8.3])
    tall_mast = trimesh.creation.box(extents=[1.6, 1.0, 14.0])
    tall_mast.apply_translation([-6.0, 0.0, 17.0])
    ship_dh_mast = trimesh.util.concatenate([hull_shaped, deckhouse, tall_mast])
    stl_upright = tmp_path / "ship_dh_mast_upright.stl"
    ship_dh_mast.export(str(stl_upright))

    d_up = cai.infer_hull_cad_and_envelope(stl_upright)
    assert d_up["up_axis"] == "+z"
    assert d_up["length_axis"] == "-x"
    assert 1.8 <= d_up["T_design_m"] <= 4.0
    assert d_up["LWL_est_m"] >= 60.0
    assert d_up["B_WL_total_m"] >= 9.0

    # Same ship exported upside-down (-z up, rotated 180 deg about X) must flip cleanly to up_axis == "-z"
    ship_inv = ship_dh_mast.copy()
    ship_inv.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0]))
    stl_inv = tmp_path / "ship_dh_mast_inverted.stl"
    ship_inv.export(str(stl_inv))
    d_inv = cai.infer_hull_cad_and_envelope(stl_inv)
    assert d_inv["up_axis"] == "-z"
    assert d_inv["length_axis"] == "-x"
    assert 1.8 <= d_inv["T_design_m"] <= 4.0
    assert d_inv["LWL_est_m"] >= 60.0


# --------------------------------------------------------------------------------------
# 2. Submerged Vehicles (A_WP = 0, Pendulum BG Stability, Single-Phase Domain, Hoerner Drag)
# --------------------------------------------------------------------------------------
def test_submerged_uuv_hydrostatics_pendulum_stability_and_single_phase(tmp_path):
    uuv = _make_ellipsoid_uuv(L=12.0, B=1.5, H=1.5)
    stl_p = tmp_path / "uuv.stl"
    uuv.export(str(stl_p))

    diag = cai.infer_hull_cad_and_envelope(stl_p)
    assert diag["topology"] == "submerged"
    assert diag["submerged_mode"] is True
    assert diag["single_phase_cfd_recommended"] is True

    cfg = _base_cfg()
    cfg["hull"].update({"file": str(stl_p), "mesh_file": str(stl_p), "units_scale": "auto", "topology": "submerged"})
    cfg["waterline"] = {"draft": None, "displacement_t": None, "volume_m3": None, "waterline_z": None}
    cfg["speed"] = {"speed_ms": 3.0, "speed_knots": None, "froude": None}
    cfg["stability"] = {"lcg": 0.0, "kg": 0.60, "tcg": 0.0, "tow_height": None}  # KB = 0.75 m -> BG = +0.15 m

    params = hydro.compute_parametric_setup(cfg, stl_p, tmp_path / "uuv_run", stability_curves=True)
    h = params["hydrostatics"]
    assert h["submerged"] is True
    assert h["AWP"] == 0.0
    assert h["BMT"] == 0.0 and h["BML"] == 0.0
    assert h["LWL"] == pytest.approx(12.0, rel=0.02)
    expected_vol = (4.0 / 3.0) * math.pi * 6.0 * 0.75 * 0.75
    assert h["VOLM"] == pytest.approx(expected_vol, rel=0.03)
    assert params["domain"]["single_phase_submerged"] is True
    assert params["holtrop_mennen"]["notes"]["regime"] == "submerged_hoerner"
    assert params["holtrop_mennen"]["R_T"] > 0.0

    st = params["stability"]["static"]
    assert st["submerged_pendulum"] is True
    assert st["BG"] == pytest.approx(h["VCB"] - 0.60, abs=0.02)
    assert st["GM_T"] > 0.10
    gz_vals = params["stability"]["gz"]["GZ"]
    assert len(gz_vals) >= 10
    assert gz_vals[-1] == pytest.approx(st["BG"] * math.sin(math.radians(params["stability"]["gz"]["angles_deg"][-1])), abs=0.02)

    # Verify motion_dfbi & sequencing have zero division-by-zero when AWP == 0
    step_qs = motion_dfbi.compute_quasi_static_fs_step(150.0, 400.0, h)
    assert step_qs["sinkage_m"] == 0.0 and math.isfinite(step_qs["trim_deg"])
    mom = stab.cfd_moments([500.0, 0.0, h["DISP"] * 9.81], [0.0, 200.0, 0.0], h, params["stability"]["cg"], st, 1025.9, 9.81, 3.0, h["WSA"], True)
    assert mom["attitude"]["sinkage_m"] == 0.0 and math.isfinite(mom["attitude"]["trim_deg"])


# --------------------------------------------------------------------------------------
# 3. Multihulls (Catamaran Demihull Extraction, Tunnel Protection, 1..4 Shafts, Molland Drag)
# --------------------------------------------------------------------------------------
def test_catamaran_demihull_hydrostatics_shaft_locking_and_molland_resistance(tmp_path):
    cat = _make_catamaran_mesh(L=40.0, B_demi=2.4, H_demi=3.2, y_sep=11.6)
    stl_p = tmp_path / "catamaran.stl"
    cat.export(str(stl_p))

    cfg = _base_cfg()
    cfg["hull"].update({"file": str(stl_p), "mesh_file": str(stl_p), "units_scale": 1.0})
    cfg["waterline"] = {"draft": 1.6, "displacement_t": None, "volume_m3": None, "waterline_z": None, "trim_deg": 0.0}
    cfg["speed"] = {"speed_ms": 10.0, "speed_knots": None, "froude": None}
    cfg["propeller"].update({"enabled": True, "arrangement": "single"})  # Intentionally request 'single' -> must auto-upgrade to twin on ±y_demi!

    params = hydro.compute_parametric_setup(cfg, stl_p, tmp_path / "cat_run", stability_curves=False)
    h = params["hydrostatics"]
    assert h["n_hulls"] == 2
    assert h["topology"] == "catamaran"
    assert h["B_WL_demi"] == pytest.approx(2.4, rel=0.05)
    assert h["B_WL_total"] == pytest.approx(4.8, rel=0.05)
    assert h["CB_demi"] > 0.85  # Box demihulls have CB_demi ~ 1.0, whereas CB_OA ~ 0.34
    assert h["CB"] < 0.45

    # Propeller MUST NOT sit at y = 0 in the empty air tunnel!
    assert params["arrangement"]["kind"] == "twin"
    assert params["arrangement"]["n_propellers"] == 2
    for d in params["propellers"]:
        assert abs(d["y"]) == pytest.approx(5.8, abs=0.4)

    # Molland-Insel multihull interference active
    hm = params["holtrop_mennen"]
    assert hm["notes"]["regime"] == "multihull_molland_insel"
    assert hm["notes"]["wave_interference_tau"] > 0.75

    # Verify 3-shaft (triple) and 4-shaft (quad) arrangements
    cfg3 = copy.deepcopy(cfg)
    cfg3["propeller"]["arrangement"] = "3"
    cfg3["hull"]["topology"] = "monohull"
    arr3 = arr_mod.build(cfg3, 100.0, 5.0, B=16.0)
    assert arr3.n_propellers == 3 and not arr3.allows_half()

    cfg4 = copy.deepcopy(cfg)
    cfg4["propeller"]["arrangement"] = "quad"
    arr4 = arr_mod.build(cfg4, 120.0, 6.0, B=20.0)
    assert arr4.n_propellers == 4 and arr4.allows_half()
    assert len(arr4.modelled("half")) == 2 and len(arr4.modelled("full")) == 4


# --------------------------------------------------------------------------------------
# 4. High-Speed Semi-Displacement & Savitsky (1964) Planing + Domain Extent Cap
# --------------------------------------------------------------------------------------
def test_savitsky_planing_and_semi_displacement_transition_and_domain_cap():
    vhull = _make_planing_vhull(L=18.0, B=4.6, D=2.0, beta_deg=18.0)
    diag = cai.infer_hull_cad_and_envelope(vhull)
    assert diag["topology"] == "planing"
    assert diag["Fn_target"] >= 0.75

    hin = na.HoltropInput(
        L=18.0, B=4.4, T=0.85, vol=28.0, cb=0.42, cp=0.68, cm=0.62, cwp=0.76, lcb=-4.0, S=74.0,
        rho=1025.9, mu=1.188e-3, g=9.81,
    )
    # Semi-displacement blend at Fn = 0.55
    v_semi = 0.55 * math.sqrt(9.81 * 18.0)
    r_semi = na.empirical_resistance(hin, v_semi, hyd={"deadrise_mid_deg": 18.0})
    assert r_semi.notes["regime"] == "semi_displacement_holtrop_savitsky_blend"
    assert 0.0 < r_semi.notes["savitsky_weight"] < 1.0

    # Full Savitsky planing at Fn = 1.15 (~30 kn)
    v_plan = 1.15 * math.sqrt(9.81 * 18.0)
    r_plan = na.empirical_resistance(hin, v_plan, hyd={"topology": "planing", "deadrise_mid_deg": 18.0})
    assert r_plan.notes["regime"] == "savitsky_planing"
    assert 1.5 <= r_plan.notes["running_trim_deg"] <= 8.5
    assert r_plan.notes["lambda_wetted"] > 0.5
    assert r_plan.R_T > 0.0

    # Domain extent cap at Fn = 1.20 prevents >13 L Kelvin explosion
    d_ext, _ = az.domain_extents(az.DOMAIN_PRESETS["ittc"], 18.0, 0.85, [[-9.0, -2.3, -0.85], [9.0, 2.3, 1.15]], v_plan, 9.81)
    assert d_ext["x_out"] < 8.5 * 18.0


# --------------------------------------------------------------------------------------
# 5. Bluff Barges, Static Bollard (V = 0), Kort Nozzle Split, Waterjet & Transom Factors
# --------------------------------------------------------------------------------------
def test_bluff_barge_and_static_bollard_zero_speed_safety(tmp_path):
    hin_barge = na.HoltropInput(
        L=60.0, B=20.0, T=3.8, vol=4195.0, cb=0.92, cp=0.93, cm=0.99, cwp=0.96, lcb=0.0, S=1800.0,
        rho=1025.9, mu=1.188e-3, g=9.81,
    )
    rb = na.empirical_resistance(hin_barge, 3.5, hyd={"topology": "barge"})
    assert rb.notes["regime"] == "barge_hoerner_bluff"
    assert rb.R_T > rb.R_F

    # Static bollard V = 0 across yplus, decompose_resistance, propeller, ship_powering & full hydro setup
    wq0 = yp.wall_quantities(0.0, 32.0, 1025.9, 1.188e-3, allow_bollard=True)
    assert wq0["u_tau"] > 0.0
    dp0 = yp.design_prism_layers(0.0, 32.0, 1025.9, 1.188e-3, target_yplus=50.0)
    assert dp0.first_height > 0.0
    rec0 = yp.recommend_yplus([0.0], 32.0, 1025.9, 1.188e-3)
    assert rec0["first_height_m"] > 0.0

    dec0 = na.decompose_resistance(
        speed=0.0, length=32.0, wetted_area=280.0, f_pressure_x=1200.0, f_viscous_x=300.0, rho=1025.9, mu=1.188e-3
    )
    assert dec0.R_total == pytest.approx(1500.0) and dec0.C_T == 0.0 and dec0.P_E == 0.0

    ow = pr.bseries(4, 0.65, 0.95)
    va0 = pr.advance_speed(1.8, 50000.0, 1025.9, 1.4, 0.18, -1.4, V_ship=0.0)
    assert va0 >= 0.0
    pw0 = pr.powering(150000.0, 42000.0, 2.5, 2.8, 1025.9, 0.0, 0.0, 0.0, ow, n_propellers=2, nozzle_profile="19A", P_D_ratio=0.95)
    assert pw0["eta_d_bollard"] > 0.3
    assert pw0["tau_rotor_share"] == pytest.approx(0.56, abs=0.02)
    assert pw0["T_rotor"] + pw0["T_nozzle"] == pytest.approx(pw0["T"])

    sp0 = pr.ship_powering(
        {"t": 0.04, "w_T": 0.0, "n": 10.0, "D": 0.25, "n_propellers": 2},
        {"ittc78": {"scale": 10.0, "C_TS": 0.003, "one_plus_k": 1.15, "speed_ship": 0.0, "wetted_area_ship": 300.0, "rho_ship": 1025.9}},
        {}, {}, ow,
    )
    assert sp0 is not None and sp0["V_S"] == 0.0 and sp0["P_DS"] > 0.0

    # Full Stage-1 parametric setup at V = 0 static bollard
    cfg0 = _base_cfg()
    cfg0["hull"].update({"file": str(TRANSOM_STL), "mesh_file": str(TRANSOM_STL)})
    cfg0["waterline"].update({"draft": 0.25})
    cfg0["speed"] = {"speed_ms": 0.0, "speed_knots": None, "froude": None}
    p0 = hydro.compute_parametric_setup(cfg0, TRANSOM_STL, tmp_path / "bollard_run", stability_curves=False)
    assert p0["speed"]["V"] == 0.0 and p0["speed"]["bollard_mode"] is True
    assert p0["mesh_sizes"]["hull_prism_first_height"] > 0.0


def test_waterjet_momentum_transom_negative_factors_prism_nudge_and_solver_defaults():
    wj = pr.waterjet_momentum_powering(R_T_N=180000.0, V_ship_ms=20.5, D_nozzle_m=0.72, n_jets=2, rho=1025.9)
    a_noz = 0.25 * math.pi * 0.72 ** 2
    mom_thrust = 1025.9 * a_noz * wj["V_jet_ms"] * (wj["V_jet_ms"] - wj["V_inlet_ms"])
    assert mom_thrust == pytest.approx(wj["T_per_jet_N"], rel=1e-6)
    assert 0.45 < wj["eta_D"] < 0.85

    # Transom slightly negative t and w_T accepted by propdesign
    assert pd_mod.cfd_point_unusable({"settled": True, "t": -0.03, "w_T": -0.04}, scale=1.0) is None
    assert pr.full_scale_wake(-0.03, 0.02, 1.10, 0.0015, 0.0030, 0.0003) == pytest.approx(-0.03)

    # Free-surface prism sliver collision guard
    # Construct transom immersion z_t that lands right on layer 3 boundary of h1 = 0.01, growth = 1.0 (3 * 0.01 = 0.03005)
    h1_nudged, why_n = az.fs_first_height(
        0.01, 5.0, 9.81, feats={"transom": {"present": True, "immersed": True, "immersion": 0.03005}}, n_layers=10, growth=1.0
    )
    assert h1_nudged != pytest.approx(0.01, rel=1e-3)
    assert "nudged" in why_n

    # Solver LSQ gradient & warped-face correction defaults + following-sea encounter guard
    adv = sol.advanced_settings({})
    assert adv["gradient_scheme"] == "least-squares-cell-based"
    assert adv["warped_face_gradient_correction"] is False

    w_fol = wv.wave_kinematics_and_added_resistance(
        {"waves": {"enabled": True, "wave_height_m": 1.5, "wave_period_s": 5.0, "heading_deg": 0.0, "at_scale": "ship"}},
        {"hydrostatics": {"LWL": 120.0, "BWL": 16.0, "T": 5.5, "CB": 0.55}},
        V_ms=14.0,
    )
    assert w_fol["following_sea_overtaking"] is True
    assert w_fol["triple_valued_encounter_regime"] is True
