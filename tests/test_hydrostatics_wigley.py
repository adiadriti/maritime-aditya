"""Analytical checks of the hydrostatics stage on the Wigley hull.

Run:  python -m pytest tests -q
(needs examples/wigley/*.stl -> python tools/make_wigley_hull.py --no-step)
"""

import math
from pathlib import Path

import pytest
import yaml

from hullres import naval_arch as na
from hullres.hydrostatics import compute_parametric_setup

ROOT = Path(__file__).resolve().parents[1]
L, B, T = 3.014, 0.3014, 0.188375


@pytest.fixture(scope="module", params=["wigley_half.stl", "wigley_full.stl"])
def params(request, tmp_path_factory):
    stl = ROOT / "examples" / "wigley" / request.param
    if not stl.exists():
        pytest.skip("run tools/make_wigley_hull.py first")
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    return compute_parametric_setup(cfg, stl, tmp_path_factory.mktemp("hydro"))


def test_volume_and_coefficients(params):
    h = params["hydrostatics"]
    assert h["VOLM"] == pytest.approx(4.0 / 9.0 * L * B * T, rel=2e-3)
    assert h["CB"] == pytest.approx(4.0 / 9.0, rel=2e-3)
    assert h["CP"] == pytest.approx(2.0 / 3.0, rel=3e-3)
    assert h["CM"] == pytest.approx(2.0 / 3.0, rel=3e-3)
    assert h["CWP"] == pytest.approx(2.0 / 3.0, rel=2e-3)
    assert h["AWP"] == pytest.approx(B * 2.0 * L / 3.0, rel=2e-3)
    assert abs(h["LCB"]) < 1e-3 * L


def test_wetted_surface_matches_workshop(params):
    # Ansys workshop: wetted area of the half hull = 0.67579115 m^2
    assert params["hydrostatics"]["WSA"] / 2.0 == pytest.approx(0.67579, rel=2e-3)
    assert params["reference_values"]["area"] == pytest.approx(0.67579, rel=2e-3)


def test_kb_and_bm(params):
    h = params["hydrostatics"]
    assert h["VCB"] == pytest.approx(5.0 / 8.0 * T, rel=2e-3)
    i_t = 64.0 / 1680.0 * B**3 * L
    assert h["BMT"] == pytest.approx(i_t / (4.0 / 9.0 * L * B * T), rel=5e-3)


def test_speed_numbers(params):
    s = params["speed"]
    assert s["Fn"] == pytest.approx(1.452 / math.sqrt(9.81 * L), rel=1e-4)
    assert s["Cf_ittc57"] == pytest.approx(na.ittc57_cf(s["Re"]))


def test_domain_follows_workshop_ratios(params, tmp_path):
    """Default config uses ITTC 7.5-03-02-03 deep-water clearances; the 'workshop' preset reproduces the compact
    Ansys workshop box (-L upstream, -5 T bottom, +T air) with the wave window before the beach."""
    from hullres import autosize as az
    from hullres.solver_pyfluent import beach_extent

    d = params["domain"]
    assert d["x_in"] == pytest.approx(-2.0 * L, rel=1e-3)
    assert d["x_out"] >= 3.0 * L * (1 - 1e-3)
    with open(ROOT / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    b = beach_extent(params, cfg)
    assert b["enabled"] and (b["x_start"] - 0.5 * L) - 0.25 * L >= 1.6 * b["wavelength"] * (1 - 1e-6)
    assert d["y_max"] == pytest.approx(1.5 * L, rel=1e-3)
    assert d["z_bottom"] == pytest.approx(-1.0 * L, rel=1e-3)
    assert d["z_top"] == pytest.approx(0.5 * L, rel=1e-3)

    cfg_ws = dict(cfg, domain=az.apply_domain_preset(cfg["domain"], "workshop"))
    p_ws = compute_parametric_setup(cfg_ws, ROOT / "examples" / "wigley" / "wigley_half.stl", tmp_path / "ws")
    d_ws = p_ws["domain"]
    assert d_ws["x_in"] == pytest.approx(-L, rel=1e-3)
    assert d_ws["z_bottom"] == pytest.approx(-5 * T, rel=1e-3)
    assert d_ws["z_top"] == pytest.approx(T, rel=1e-3)


def test_prism_band_and_sizes(params):
    m = params["mesh_sizes"]
    assert m["prism_layers"] == 25
    assert m["min_size"] == pytest.approx(0.010, rel=1e-3)
    assert m["max_size"] == pytest.approx(0.080, rel=1e-3)
    assert m["prism_band_thickness"] == pytest.approx(na.prism_band_thickness(0.001, 25, 1.05), rel=1e-3)


def test_bois_default_and_custom(params, tmp_path):
    """The parametric default BOI reproduces the workshop box; a GUI-written list is honoured."""
    import copy
    from hullres import bois as boi_mod
    from hullres import hydrostatics as hydro
    CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    HULL = ROOT / "examples" / "wigley" / "wigley_half.stl"
    d = params["domain"]
    assert len(d["bois"]) == 1 and d["bois"][0]["name"] == "boi_wake" and d["bois"][0]["shape"] == "box"
    b = boi_mod.BOI.from_dict(d["bois"][0])
    x0, x1, y0, y1, z0, z1 = b.bounds()
    assert x0 == pytest.approx(d["boi"]["x_min"]) and x1 == pytest.approx(d["boi"]["x_max"])
    assert z0 == pytest.approx(-1.3 * T, rel=1e-3) and z1 == pytest.approx(T, rel=1e-3)
    # custom list with every shape
    cfg2 = copy.deepcopy(CFG)
    cfg2["domain"]["bois"] = [
        {"name": "boi_wake", "shape": "box", "center": [1.0, 0.3, -0.1], "size": [6.0, 1.2, 0.5], "yaw_deg": 5.0, "size_mesh": 0.04},
        {"name": "kelvin", "shape": "wedge", "apex": [1.5, 0.0], "length": 3.0, "z_range": [-0.3, 0.2], "size_mesh": 0.06},
        {"name": "boi_bow", "shape": "cylinder", "center": [-1.5, 0.0, 0.0], "radius": 0.2, "height": 0.6, "axis": "z", "size_mesh": 0.02},
    ]
    cfg2["boundaries"] = {"types": {"top": "pressure-outlet"}, "hull_face_groups": {"transom": [[1.5, 0.05, -0.05]]}}
    p2 = hydro.compute_parametric_setup(cfg2, HULL, tmp_path)
    names = [b["name"] for b in p2["domain"]["bois"]]
    assert names == ["boi_wake", "boi_kelvin", "boi_bow"]          # 'kelvin' gets the boi_ prefix
    assert p2["boundaries"]["types"]["top"] == "pressure-outlet" and p2["boundaries"]["types"]["inflow"] == "pressure-inlet"
    assert "ship_transom" in p2["boundaries"]["hull_face_groups"]
    # the midplane_finer band still follows the hull (not the user BOIs)
    assert p2["domain"]["midplane_finer_band_z"] == pytest.approx(params["domain"]["midplane_finer_band_z"])
    wedge = boi_mod.BOI.from_dict(p2["domain"]["bois"][1])
    assert wedge.preview_polydata().n_points == 6 and wedge.volume() > 0
    assert boi_mod.BOI.from_dict(p2["domain"]["bois"][0]).preview_polydata().n_cells == 6
