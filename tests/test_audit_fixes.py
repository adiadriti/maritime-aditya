"""Regression tests for the defects found in the 0.4.0 audit (behaviour verified live on Fluent
2026 R1 where it concerns Fluent)."""
import math
from pathlib import Path

import numpy as np
import pytest

from hullres import boundaries as bnd
from hullres import hydrostatics as hydro
from hullres import yplus as yp
from hullres.post_pyfluent import parse_report_file


def test_report_file_header_as_fluent_writes_it(tmp_path):
    # Fluent 2026 R1: a title line, a quirky second line and the real header in parentheses
    p = tmp_path / "coefficients.out"
    p.write_text('"coefficients-rfile"\n"Iteration" "cd_drag etc.."\n("Iteration" "cd_drag" "rt_drag_force" "cf_friction")\n'
                 "1 0.0168 11.9 0.0055\n2 0.0159 11.3 0.0068\n3 0.0158 11.2 0.0076\n", encoding="utf-8")
    d = parse_report_file(p)
    assert set(d) == {"iteration", "cd_drag", "rt_drag_force", "cf_friction"}
    assert d["iteration"].tolist() == [1.0, 2.0, 3.0] and d["cf_friction"][-1] == pytest.approx(0.0076)


def test_report_file_plain_header(tmp_path):
    p = tmp_path / "c.out"
    p.write_text('"Iteration" "cd_drag"\n1 0.01\n2 0.009\n', encoding="utf-8")
    d = parse_report_file(p)
    assert list(d) == ["iteration", "cd_drag"] and d["cd_drag"][-1] == pytest.approx(0.009)


def test_positive_trim_is_bow_down():
    R = hydro.attitude_matrix(trim_deg=2.0)
    bow = R @ np.array([-1.0, 0.0, 0.0])          # the bow is at -x in the CFD frame
    stern = R @ np.array([1.0, 0.0, 0.0])
    assert bow[2] < 0 < stern[2]
    assert bow[2] == pytest.approx(-math.sin(math.radians(2.0)), rel=1e-9)


def test_face_groups_accept_centroid_and_bbox_rows():
    cfg = {"boundaries": {"hull_face_groups": {"transom": [[1.4, 0.02, -0.05]],
                                                "deck": [[0.0, 0.1, 0.18, -1.5, 0.0, 0.15, 1.5, 0.2, 0.19]]}}}
    g = bnd.hull_face_groups(cfg)
    assert set(g) == {"ship_transom", "ship_deck"}
    assert g["ship_transom"].shape == (1, 3) and g["ship_deck"].shape == (1, 9)
    with pytest.raises(ValueError):
        bnd.hull_face_groups({"boundaries": {"hull_face_groups": {"x": [[1, 2]]}}})


def test_face_fragment_matched_by_bbox_containment():
    # a deck face cut at the waterline: the fragment's bbox centre is far from the face centroid,
    # but its box lies inside the stored face box
    groups = bnd.hull_face_groups({"boundaries": {"hull_face_groups": {
        "deck": [[0.0, 0.1, 0.18, -1.5, 0.0, 0.15, 1.5, 0.2, 0.19]]}}})
    frag_lo, frag_hi = np.array([0.9, 0.05, 0.16]), np.array([1.5, 0.2, 0.19])
    assert bnd.assign_group(0.5 * (frag_lo + frag_hi), groups, tol=0.01, bbox=(frag_lo, frag_hi)) == "ship_deck"
    # centroid-only rows still work by distance, mirrored boxes match in a full domain
    assert bnd.assign_group([1.4, 0.02, -0.05], bnd.hull_face_groups({"boundaries": {"hull_face_groups": {"transom": [[1.4, 0.02, -0.05]]}}}), tol=0.01) == "ship_transom"
    mir_lo, mir_hi = np.array([0.9, -0.2, 0.16]), np.array([1.5, -0.05, 0.19])
    assert bnd.assign_group(0.5 * (mir_lo + mir_hi), groups, tol=0.01, bbox=(mir_lo, mir_hi), mirror_y=True) == "ship_deck"
    assert bnd.assign_group(0.5 * (mir_lo + mir_hi), groups, tol=0.01, bbox=(mir_lo, mir_hi)) is None


def test_yplus_statistics_mask_areas_with_values():
    v = np.array([50.0, np.nan, 50.0, 1000.0])
    a = np.array([1.0, 100.0, 1.0, 1.0])          # the nan face carries a huge area that must drop out
    s = yp.yplus_statistics(v, a, target=50.0)
    assert s["n"] == 3
    assert s["area_weighted_mean"] == pytest.approx((50 + 50 + 1000) / 3)
    assert s["fraction_in_band"] == pytest.approx(2 / 3)


def test_prism_design_fixed_first_height_is_consistent():
    free = yp.design_prism_layers(1.452, 3.014, 998.2, 8.889e-4, target_yplus=50.0, growth=1.2, surface_size=0.01)
    fixed = yp.design_prism_layers(1.452, 3.014, 998.2, 8.889e-4, target_yplus=50.0, growth=1.2, surface_size=0.01, first_height=0.5 * free.first_height)
    assert fixed.first_height == pytest.approx(0.5 * free.first_height)
    assert fixed.target_yplus == pytest.approx(0.5 * free.target_yplus, rel=0.05)
    assert fixed.last_height == pytest.approx(fixed.first_height * fixed.growth ** (fixed.n_layers - 1))
    assert fixed.yplus_by_speed == {} or all(v > 0 for v in fixed.yplus_by_speed.values())


def test_prism_design_follows_the_refinement_size_factor():
    cfg = {"mesh": {"face_size_ship": 0.01, "reference_length": 3.014, "hull_prisms": {"target_yplus": 50.0, "growth": 1.2}}}
    base = yp.design_from_config(cfg, 1.452, 3.014, 998.2, 8.889e-4)
    cfg_fine = {"mesh": dict(cfg["mesh"], size_factor=0.7071)}
    fine = yp.design_from_config(cfg_fine, 1.452, 3.014, 998.2, 8.889e-4)
    assert fine.surface_size == pytest.approx(0.7071 * base.surface_size)


def test_find_waterline_rejects_tiny_displacement():
    import trimesh

    box = trimesh.creation.box(extents=[2.0, 0.4, 0.3])
    with pytest.raises(ValueError, match="smaller than the volume below"):
        hydro.find_waterline(box, volume_m3=1e-9)
    with pytest.raises(ValueError, match="exceeds"):
        hydro.find_waterline(box, volume_m3=10.0)
    z = hydro.find_waterline(box, volume_m3=0.5 * 2.0 * 0.4 * 0.3)
    assert z == pytest.approx(0.0, abs=1e-5)


def test_config_fingerprint_reacts_to_hydro_relevant_changes_only():
    import run_hull_resistance as pipe

    cfg = {"hull": {"file": "a.step"}, "waterline": {"draft": 0.2}, "speed": {"V": 1.452}, "domain": {"upstream_L": 1},
           "mesh": {"min_size": 0.01}, "solver": {"turbulence": {"model": "sst"}, "iterations": 3000}, "post": {"x": 1}}
    f0 = pipe.config_fingerprint(cfg)
    assert f0 == pipe.config_fingerprint(dict(cfg, solver=dict(cfg["solver"], iterations=10), post={"x": 2}))
    assert f0 != pipe.config_fingerprint(dict(cfg, speed={"V": 1.6}))
