"""Verification suite for the 1:1 DTMB 5415 Naval Surface Combatant hull and legacy 4-blade propeller."""
from __future__ import annotations

import math
import re
from pathlib import Path

import trimesh

from hullres import cad_tessellate, features, hullcheck, hydrostatics as hs, naval_arch as na, stability as st
from hullres.blade import client_propeller

REPO_ROOT = Path(__file__).resolve().parents[1]
DTMB_DIR = REPO_ROOT / "examples" / "dtmb5415"


def test_dtmb5415_files_exist_and_are_watertight() -> None:
    expected = (
        "dtmb5415_full.stl",
        "dtmb5415_half.stl",
        "dtmb5415_full.step",
        "dtmb5415_half.step",
        "dtmb5415_parameters.txt",
        "naval_legacy_4blade_6150mm.stl",
        "naval_legacy_4blade_6150mm.step",
    )
    for name in expected:
        fp = DTMB_DIR / name
        assert fp.is_file(), f"Missing DTMB 5415 asset: {fp}"
        assert fp.stat().st_size > 150, f"Unexpectedly small asset: {fp}"

    m_full = trimesh.load_mesh(str(DTMB_DIR / "dtmb5415_full.stl"))
    m_half = trimesh.load_mesh(str(DTMB_DIR / "dtmb5415_half.stl"))
    m_prop = trimesh.load_mesh(str(DTMB_DIR / "naval_legacy_4blade_6150mm.stl"))

    assert m_full.is_watertight and m_full.volume > 20000.0
    assert m_half.is_watertight and m_half.volume > 10000.0
    assert math.isclose(m_full.volume, 2.0 * m_half.volume, rel_tol=1e-4)
    assert hullcheck.is_sound(m_full)
    assert m_prop.is_watertight and m_prop.volume > 1.0


def test_dtmb5415_canonical_hydrostatics_and_half_hull_parity() -> None:
    m_full = hs.load_hull_mesh(DTMB_DIR / "dtmb5415_full.stl", units_scale=1.0, length_axis="+x", up_axis="+z")
    m_half_raw = hs.load_hull_mesh(DTMB_DIR / "dtmb5415_half.stl", units_scale=1.0, length_axis="+x", up_axis="+z")
    m_half_rebuilt, sym_info = hs.make_full_hull(m_half_raw)
    assert sym_info["kind"] == "half"
    assert m_half_rebuilt.is_watertight

    z_wl = hs.find_waterline(m_full, draft=6.15, rho=na.RHO_SEA_15C)
    assert abs(z_wl) < 1e-3

    hyd = hs.hydrostatics_at(m_full, z_wl, na.RHO_SEA_15C)
    hyd_half = hs.hydrostatics_at(m_half_rebuilt, z_wl, na.RHO_SEA_15C)

    assert math.isclose(hyd.LWL, 142.0, abs_tol=0.15)
    assert math.isclose(hyd.BWL, 19.06, abs_tol=0.05)
    assert math.isclose(hyd.T, 6.15, abs_tol=0.01)
    assert 8350.0 <= hyd.VOLM <= 8550.0
    disp_t = hyd.DISP / 1000.0
    assert 8550.0 <= disp_t <= 8770.0
    assert math.isclose(hyd.CB, 0.506, abs_tol=0.008)
    assert math.isclose(hyd.CP, 0.618, abs_tol=0.010)
    assert math.isclose(hyd.CM, 0.819, abs_tol=0.015)
    assert math.isclose(hyd.IT, hyd.BMT * hyd.VOLM, rel_tol=1e-9)
    assert math.isclose(hyd.IL, hyd.BML * hyd.VOLM, rel_tol=1e-9)
    assert math.isclose(hyd.VOLM, hyd_half.VOLM, rel_tol=1e-3)


def test_dtmb5415_sonar_dome_bulb_and_naval_transom_detection() -> None:
    m_full = hs.load_hull_mesh(DTMB_DIR / "dtmb5415_full.stl", units_scale=1.0, length_axis="+x", up_axis="+z")
    feats = features.hull_features(m_full, V=na.knots_to_ms(20.0), z_wl=0.0, half_model=False)

    assert feats["bow_direction_suspect"] is False
    assert feats["skegs"]["present"] is False
    assert feats["scale"] == "full"

    bulb = feats["bulb"]
    assert bulb["present"] is True
    assert 1.2 <= bulb["protrusion"] <= 5.0
    assert bulb["area"] >= 4.5
    assert 1.5 <= bulb["h_B"] <= 3.5

    transom = feats["transom"]
    assert transom["present"] is True
    assert transom["immersed"] is True
    assert 0.10 <= transom["immersion"] <= 0.80
    assert transom["breadth"] >= 10.0


def test_dtmb5415_intact_stability_and_imo_gz_at_design_kg() -> None:
    m_full = hs.load_hull_mesh(DTMB_DIR / "dtmb5415_full.stl", units_scale=1.0, length_axis="+x", up_axis="+z")
    hyd = hs.hydrostatics_at(m_full, 0.0, na.RHO_SEA_15C)

    kg = 7.55
    gm_t = hyd.KMT - kg
    assert 1.80 <= gm_t <= 2.20

    hyd_d = hyd.as_dict()
    for free_trim in (False, True):
        gz = st.gz_curve(m_full, hyd_d, {"kg": kg}, max_deg=90.0, step_deg=5.0, free_trim=free_trim)
        gzs = gz["GZ"]
        assert abs(gzs[0]) < 1e-3
        assert all(g > 0.0 for g in gzs[1:15])
        imo = st.imo_is_code_2008(gz, {"GM_T": gm_t}, scale=1.0)
        assert imo["passed"] is True
        assert imo["imo_a749_compliant"] is True
        assert imo["gz_max_m"] >= 1.0
        assert imo["criteria"]["angle_max_gz"]["value"] >= 25.0
        if imo["vanishing_angle_deg"] is not None:
            assert imo["vanishing_angle_deg"] >= 75.0


def test_dtmb5415_step_cad_roundtrip_and_legacy_propeller_import(tmp_path: Path) -> None:
    tess_stl = cad_tessellate.tessellate_with_cadquery(
        DTMB_DIR / "dtmb5415_full.step",
        tmp_path / "dtmb5415_from_step.stl",
        cad_units_scale=1.0,
        tolerance=5e-4,
        angular_tolerance=0.08,
    )
    m_step = hs.load_hull_mesh(tess_stl, units_scale=1.0, length_axis="+x", up_axis="+z")
    hyd_step = hs.hydrostatics_at(m_step, 0.0, na.RHO_SEA_15C)
    assert math.isclose(hyd_step.LWL, 142.0, abs_tol=0.35)
    assert math.isclose(hyd_step.BWL, 19.06, abs_tol=0.10)
    assert math.isclose(hyd_step.T, 6.15, abs_tol=0.05)
    assert 8300.0 <= hyd_step.VOLM <= 8600.0

    for cad_name in ("naval_legacy_4blade_6150mm.stl", "naval_legacy_4blade_6150mm.step"):
        geom, meta = client_propeller.build_geometry_from_3d_cad(DTMB_DIR / cad_name)
        assert geom.Z == 4
        assert math.isclose(geom.D_m, 6.15, abs_tol=0.08)
        assert 0.16 <= geom.hub_ratio <= 0.30
        assert len(geom.stations) >= 10
        assert meta["single_blade_sector"] is False


def test_dtmb5415_parameters_compliance() -> None:
    txt = (DTMB_DIR / "dtmb5415_parameters.txt").read_text(encoding="utf-8")
    forbidden_rx = re.compile(
        r"(60\s*fps|\bfps\b|openusd|\.usda|\.usdc|omniverse|smlib|webgl|three\.js|hrbs|\bpbr\b|"
        r"sqlite|websocket|fastapi|tauri|fidget|numba|pymoo|f-spline|zero-lag|<\s*\d+\s*ms|"
        r"\broi\b|payback|bunker_price|\x63\x61\x65\x73\x65\x73|napa)",
        re.IGNORECASE,
    )
    assert forbidden_rx.search(txt) is None
    for sym in ("$", "€", "£", "₹"):
        assert sym not in txt
