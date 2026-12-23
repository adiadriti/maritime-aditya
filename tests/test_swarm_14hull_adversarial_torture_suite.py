"""
Wave 3 End-to-End 14-Design Arbitrary & Adversarial Hull Torture Suite.

Exercises all 14 arbitrary & adversarial vessel designs individually end-to-end through
``load_hull_clean_with_autoinfer`` + ``auto_synthesize_project`` (Stages 1 -> 6),
verifying zero crashes, zero NaN/Inf, physical KPIs, ``any_stale == False``,
strict compliance (0 buzzwords/currency/competitor names), and valid Unified HTML Dossiers.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict

from fastapi.testclient import TestClient
import numpy as np
import pytest
import trimesh

from hullres import hydrostatics as hs_mod
from hullres import naval_arch as na
from hullres_api.server import create_app
from hullres_api.session import ROOT, StudioSession

PROHIBITED_RE = re.compile(
    r"\b(?:60\s*fps|fps|OpenUSD|SMLib|WebGL|Three\.js|HRBS|PBR|SQLite|WebSocket|FastAPI|Tauri|Fidget|Numba|pymoo|F-Spline|Zero-Lag|"
    r"ROI|payback|OPEX|CAPEX|NPV|IRR|\x63\x61\x65\x73\x65\x73|\x66\x72\x69\x65\x6e\x64\x73\x68\x69\x70\s+Systems|Maxsurf|NAPA|Orca3D|Autoship)\b|"
    r"\.usd[ac]\b|<\s*\d+\s*ms|[\$€£¥₹]",
    re.IGNORECASE,
)

META_JARGON_RE = re.compile(
    r"(?:Unified\s+Executive\s+Scorecard|Executive\s+Scorecard|Plain-Language|Plain\s+Language|"
    r"3-Layer|Three-Layer|Layer\s+[123]\b|ASD-STE100|AST\s*STE|STE-?100|Controlled-English|"
    r"S1000D|Data\s+Modules?|DMC-ADRITI|Info-?Code|PUB-ADRITI)",
    re.IGNORECASE,
)


def _assert_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_finite(item, f"{path}[{idx}]")


def _assert_three_layer_html_dossier(html_path_str: str | None, *, min_svgs: int = 4) -> str:
    assert html_path_str, "Missing HTML Dossier path"
    p = Path(html_path_str)
    assert p.is_file() and p.stat().st_size > 8_000, f"HTML dossier missing or too small: {p}"
    raw = p.read_text(encoding="utf-8", errors="ignore")
    # Verify 3-part structural anchors + authoritative MARIN/DNV nomenclature (zero meta-jargon!)
    for idx_str, legacy_id in (("1", "layer-1-ste100"), ("2", "layer-2-s1000d"), ("3", "layer-3-ittc-vv")):
        assert (
            (f'data-dossier-layer="{idx_str}"' in raw)
            or (f'id="section-{idx_str}"' in raw)
            or (legacy_id in raw)
        ), f"Missing structural section anchor {idx_str} in {p.name}"
    assert "adriti_dossier_layer" in raw, f"Missing postMessage layer bridge in {p.name}"
    assert "Executive Summary" in raw, f"Missing 'Executive Summary' heading in {p.name}"
    assert "Technical Analysis" in raw, f"Missing 'Technical Analysis' nav/heading in {p.name}"
    assert "Verification" in raw, f"Missing 'Verification' nav/heading in {p.name}"
    assert "Engineering Note" in raw, f"Missing 'Engineering Note' figure callouts in {p.name}"
    assert "ITTC" in raw, f"Missing ITTC verification table in {p.name}"
    assert not re.search(r"\.adriti-layer-hidden\s*\{\s*display\s*:\s*none", raw, flags=re.I), (
        f"Forbidden chapter-hiding CSS '.adriti-layer-hidden {{ display: none }}' still present in {p.name}"
    )
    n_svgs = len(re.findall(r"<svg\b", raw, flags=re.I))
    assert n_svgs >= min_svgs, f"Expected >= {min_svgs} inline <svg> graphs in {p.name}, found {n_svgs}"
    vis = re.sub(r"<style\b[^>]*>.*?</style>|<script\b[^>]*>.*?</script>|<[^>]+>", " ", raw, flags=re.S)
    assert not re.search(r"\bNaN\b|\bundefined\b", vis), f"NaN/undefined found in {p.name}"
    m = PROHIBITED_RE.search(vis)
    assert m is None, f"Prohibited term {m.group(0)!r} found in {p.name}"
    mj = META_JARGON_RE.search(vis)
    assert mj is None, f"Gimmicky/meta-jargon label {mj.group(0)!r} found in visible text of {p.name}"
    return vis


def _assert_clean_unified_html(html_path_str: str | None) -> str:
    return _assert_three_layer_html_dossier(html_path_str, min_svgs=6)


def _make_shaped_hull_mesh(
    L: float,
    B: float,
    H: float,
    *,
    cb_hint: float = 0.65,
    scale_mult: float = 1.0,
) -> trimesh.Trimesh:
    """Build a watertight monohull mesh (bow at -x, stern at +x, keel at z=0, deck at z=H) with tunable fullness."""
    box = trimesh.creation.box(extents=[L, B, H])
    for _ in range(3):
        box = box.subdivide()
    v = box.vertices.copy()
    xi = v[:, 0] / max(L, 1e-6)  # [-0.5 bow .. +0.5 stern]
    zeta = (v[:, 2] + 0.5 * H) / max(H, 1e-6)  # [0 keel .. 1 deck]
    if cb_hint >= 0.85:
        bow_fac = np.where(xi < -0.38, np.clip(1.0 - 1.6 * (np.maximum(0.0, -0.38 - xi) / 0.12) ** 1.5, 0.55, 1.0), 1.0)
        bilge_fac = 0.94 + 0.06 * np.sqrt(np.clip(zeta, 0.0, 1.0))
    elif cb_hint >= 0.76:
        bow_fac = np.where(
            xi < -0.22,
            np.clip(1.0 - 0.92 * (np.maximum(0.0, -0.22 - xi) / 0.28) ** 1.6, 0.08, 1.0),
            np.where(xi > 0.28, np.clip(1.0 - 0.45 * (np.maximum(0.0, xi - 0.28) / 0.22) ** 1.5, 0.35, 1.0), 1.0),
        )
        bilge_fac = 0.88 + 0.12 * np.sqrt(np.clip(zeta, 0.0, 1.0))
    elif cb_hint >= 0.60:
        bow_fac = np.where(
            xi < 0.0,
            np.clip(1.0 - 0.94 * (np.maximum(0.0, -xi) / 0.50) ** 1.35, 0.05, 1.0),
            np.clip(1.0 - 0.35 * (np.maximum(0.0, xi) / 0.50) ** 1.6, 0.45, 1.0),
        )
        bilge_fac = 0.72 + 0.28 * np.sqrt(np.clip(zeta, 0.0, 1.0))
    else:
        bow_fac = np.where(
            xi < 0.05,
            np.clip(1.0 - 0.96 * (np.maximum(0.0, 0.05 - xi) / 0.55) ** 1.15, 0.04, 1.0),
            np.clip(1.0 - 0.30 * (np.maximum(0.0, xi - 0.05) / 0.45) ** 1.5, 0.52, 1.0),
        )
        bilge_fac = 0.56 + 0.44 * np.sqrt(np.clip(zeta, 0.0, 1.0))

    v[:, 1] *= bow_fac * bilge_fac
    v[:, 2] += 0.5 * H
    v *= scale_mult
    m = trimesh.Trimesh(vertices=v, faces=box.faces, process=True)
    trimesh.repair.fix_normals(m)
    return m


def _make_planing_vhull_mesh(L: float = 18.0, B: float = 4.6, D: float = 2.1, beta_deg: float = 19.0) -> trimesh.Trimesh:
    """Watertight hard-chine prismatic V-hull (bow at -x, flat transom at +x, keel at z=0)."""
    rise = 0.5 * B * math.tan(math.radians(beta_deg))
    xs = np.linspace(-0.5 * L, 0.5 * L, 27)
    verts = []
    faces = []
    n_sec = len(xs)
    for x in xs:
        u = (0.5 * L - x) / L
        taper = max(1.0 - (max(u - 0.55, 0.0) / 0.45) ** 1.6, 0.04)
        hw = 0.5 * B * taper
        zk = 0.16 * D * (max(u - 0.75, 0.0) / 0.25) ** 2
        zc = zk + rise * taper
        zd = D + 0.15 * D * u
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
    for k in range(1, 4):
        faces.append([0, k + 1, k])
    b_last = 5 * (n_sec - 1)
    for k in range(1, 4):
        faces.append([b_last, b_last + k, b_last + k + 1])
    m = trimesh.Trimesh(vertices=verts_a, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(m)
    return m


def _new_client() -> tuple[StudioSession, TestClient]:
    sess = StudioSession(ROOT)
    return sess, TestClient(create_app(sess))


def _run_autopilot_case(client: TestClient, payload: Dict[str, Any]) -> Dict[str, Any]:
    defaults = {
        "opt_mode": "direct",
        "sobol_samples": 6,
        "tsearch_iters": 3,
        "max_spiral_passes": 1,
        "lock_z": True,
        "export_cad": False,
        "auto_remediate_dynamics": True,
        "build_unified_dossier": True,
    }
    req = {**defaults, **payload}
    r = client.post("/api/project/auto_synthesize", json=req)
    assert r.status_code == 200, f"auto_synthesize failed ({r.status_code}): {r.text}"
    data = r.json()
    _assert_finite(data)
    assert data["ok"] is True
    assert [int(s["stage"]) for s in data["stage_log"]] == [1, 2, 3, 4, 5, 6]
    st = data["state"]
    mj_st = META_JARGON_RE.search(str(st))
    assert mj_st is None, f"Meta-jargon {mj_st.group(0)!r} leaked into /api/state!"
    assert st["provenance"]["any_stale"] is False, f"Unexpected stale provenance: {st['provenance']}"
    assert st["blade"]["has_result"] is True
    _assert_clean_unified_html((data.get("unified_dossier") or {}).get("html"))
    prop_html = (st["blade"].get("cad_files") or {}).get("html") or ((st.get("reports_hub") or {}).get("propulsor") or {}).get("html")
    if prop_html and Path(prop_html).is_file():
        _assert_three_layer_html_dossier(prop_html, min_svgs=4)
    return data


def test_case_01_dirty_150000mm_yup_posx_shifted_monohull(tmp_path: Path) -> None:
    """(1) Dirty 150,000 mm, Y-up, +X-bow, off-centerline (+12 m) monohull STL -> mm->m, centered, bow normalized."""
    _, client = _new_client()
    m1 = trimesh.load_mesh(str(ROOT / "examples" / "transom" / "transom_full.stl"))
    m1.apply_scale(37.5)  # 4.0 m * 37.5 = 150.0 m
    v1 = m1.vertices.copy()
    # Raw CAD has bow at +X, vertical up along +Y (offset from 0), lateral along Z shifted +12.0 m off-centerline, in mm!
    m1.vertices = np.column_stack([v1[:, 0], v1[:, 2] + 6.0, v1[:, 1] + 12.0]) * 1000.0
    trimesh.repair.fix_normals(m1)
    p1 = tmp_path / "case01_dirty_150000mm_yup_posx_shifted.stl"
    m1.export(str(p1))

    res1 = _run_autopilot_case(
        client,
        {"hull_path": str(p1), "work_dir": str(tmp_path / "ws_case01"), "max_spiral_passes": 2, "lock_z": False},
    )
    diag1 = res1["auto_setup_diagnostic"]
    assert diag1["detected_units"] == "mm"
    assert float(diag1["applied_units_scale"]) == pytest.approx(0.001)
    assert diag1["detected_up_axis"] == "+y"
    assert diag1["detected_length_axis"] == "+x"
    assert 135.0 <= float(diag1["lwl_m"]) <= 155.0
    assert abs(float(diag1["y_centerline_shift_m"])) == pytest.approx(12.0, abs=0.5)


def test_case_02_multisolid_hull_with_tall_mast_above_deck(tmp_path: Path) -> None:
    """(2) Multi-solid hull with tall superstructure/mast above deck -> T_design stays safely below main deck."""
    _, client = _new_client()
    hull2 = _make_shaped_hull_mesh(68.0, 11.5, 6.0, cb_hint=0.64)
    superstruct = trimesh.creation.box(extents=[16.0, 7.5, 5.0])
    superstruct.apply_translation([-8.0, 0.0, 8.3])
    mast = trimesh.creation.box(extents=[1.6, 1.0, 14.0])
    mast.apply_translation([-6.0, 0.0, 17.0])  # total Z = 24.0 m vs 6.0 m main hull deck!
    m2 = trimesh.util.concatenate([hull2, superstruct, mast])
    p2 = tmp_path / "case02_multisolid_tall_mast_68m.stl"
    m2.export(str(p2))

    res2 = _run_autopilot_case(client, {"hull_path": str(p2), "work_dir": str(tmp_path / "ws_case02")})
    diag2 = res2["auto_setup_diagnostic"]
    assert 1.8 <= float(diag2["inferred_draft_m"]) <= 5.5, f"Draft leaked into superstructure/mast: {diag2}"


def test_case_03_vlcc_330m_slow_full_tanker(tmp_path: Path) -> None:
    """(3) 330 m VLCC Slow-Full Tanker (C_B ~ 0.82, Fn ~ 0.14)."""
    _, client = _new_client()
    m3 = _make_shaped_hull_mesh(330.0, 60.0, 29.5, cb_hint=0.82)
    p3 = tmp_path / "case03_vlcc_330m.stl"
    m3.export(str(p3))
    res3 = _run_autopilot_case(
        client,
        {
            "hull_path": str(p3),
            "work_dir": str(tmp_path / "ws_case03"),
            "draft": 20.8,
            "speed_ms": float(na.knots_to_ms(15.5)),
            "lock_draft": True,
            "lock_speed": True,
        },
    )
    st3 = res3["state"]
    assert st3["blade"]["realistic_envelope"]["archetype"] == "merchant_slow_full"
    assert float(st3["blade"]["inputs"]["D_m"]) <= 0.76 * 20.8


def test_case_04_container_ship_280m_fast_fine(tmp_path: Path) -> None:
    """(4) 280 m Fast-Fine Container Ship (Fn ~ 0.25)."""
    _, client = _new_client()
    m4 = _make_shaped_hull_mesh(280.0, 42.8, 24.0, cb_hint=0.63)
    p4 = tmp_path / "case04_container_280m.stl"
    m4.export(str(p4))
    res4 = _run_autopilot_case(
        client,
        {
            "hull_path": str(p4),
            "work_dir": str(tmp_path / "ws_case04"),
            "draft": 14.0,
            "speed_ms": float(na.knots_to_ms(25.5)),
            "lock_draft": True,
            "lock_speed": True,
        },
    )
    st4 = res4["state"]
    assert st4["blade"]["realistic_envelope"]["archetype"] in ("merchant_fast_fine", "naval_combatant")
    assert float(st4["spiral"]["P_D_trial_kW"]) > 15_000.0


def test_case_05_ultra_bluff_box_barge_65m_remediation(tmp_path: Path) -> None:
    """(5) 65 m Ultra-Bluff Box Barge (L/B ~ 3.0, C_B ~ 0.89 -> auto-remediated rudder/skeg, dissipative N'_r < 0)."""
    _, client = _new_client()
    m5 = _make_shaped_hull_mesh(65.0, 21.6, 6.2, cb_hint=0.90)
    p5 = tmp_path / "case05_bluff_barge_65m.stl"
    m5.export(str(p5))
    res5 = _run_autopilot_case(
        client,
        {
            "hull_path": str(p5),
            "work_dir": str(tmp_path / "ws_case05"),
            "draft": 4.2,
            "speed_ms": float(na.knots_to_ms(7.0)),
            "lock_draft": True,
            "lock_speed": True,
            "max_spiral_passes": 2,
        },
    )
    fos5 = res5["state"]["fossen"]
    nr_row = next(r for r in fos5["sname_prime"] if r["symbol"] == "N'_r")
    assert float(nr_row["value"]) < 0.0, f"Dissipative yaw damping N'_r must remain < 0 on wide barge, got {nr_row}"
    assert res5["dynamics_remediation"]["available"] is True


def test_case_06_asd_tug_32m_static_bollard_zero_speed(tmp_path: Path) -> None:
    """(6) 32 m ASD Tug at Static Bollard (V_S = 0.0 kn) -> Kort 19A/37 + CPP, positive eta_BP, slipstream rudder."""
    sess, client = _new_client()
    m6 = _make_shaped_hull_mesh(32.0, 11.8, 5.8, cb_hint=0.66)
    p6 = tmp_path / "case06_asd_tug_32m_bollard.stl"
    m6.export(str(p6))
    client.post(
        "/api/hull/load",
        json={
            "path": str(p6),
            "work_dir": str(tmp_path / "ws_case06"),
            "draft": 4.2,
            "speed_ms": 0.0,
            "bollard_mode": True,
        },
    )
    sess.blade_inputs.update({"operating_regime": "bollard", "bollard_pull_req_kN": 650.0, "thrust_req_kN": 330.0})
    res6 = _run_autopilot_case(client, {"lock_speed": True, "lock_draft": True})
    st6 = res6["state"]
    assert float(st6["hydro"]["speed_ms"]) == pytest.approx(0.0, abs=1e-6)
    assert str(st6["blade"]["inputs"]["nozzle_profile"]) in ("19A", "37")
    assert str(st6["blade"]["inputs"]["kind"]).lower() == "cpp"
    assert float(st6["spiral"]["eta_0"]) > 0.10
    assert abs(float(st6["fossen"]["actuators"]["N_delta_Nm_rad"])) > 1.0e4


def test_case_07_catamaran_42m_demihull_rotors_and_wetdeck(tmp_path: Path) -> None:
    """(7) 42 m Catamaran -> Twin/Quad rotors on ±y_demi (never y = 0), wetdeck slamming checked."""
    _, client = _new_client()
    demi_s = _make_shaped_hull_mesh(42.0, 3.0, 4.2, cb_hint=0.55)
    demi_p = demi_s.copy()
    demi_s.apply_translation([0.0, +5.8, 0.0])
    demi_p.apply_translation([0.0, -5.8, 0.0])
    bridge = trimesh.creation.box(extents=[30.0, 14.6, 1.0])
    bridge.apply_translation([1.0, 0.0, 4.5])
    m7 = trimesh.util.concatenate([demi_s, demi_p, bridge])
    p7 = tmp_path / "case07_catamaran_42m.stl"
    m7.export(str(p7))

    res7 = _run_autopilot_case(
        client,
        {
            "hull_path": str(p7),
            "work_dir": str(tmp_path / "ws_case07"),
            "draft": 1.8,
            "speed_ms": float(na.knots_to_ms(26.0)),
            "lock_draft": True,
            "lock_speed": True,
        },
    )
    st7 = res7["state"]
    assert st7["auto_setup_diagnostic"]["topology"] == "catamaran"
    sh_layout7 = st7["blade"]["shaft_layout"]
    assert int(sh_layout7["n_propellers"]) in (2, 4)
    for sh_item in sh_layout7["shafts"]:
        assert abs(float(sh_item["cfd_m"][1])) > 2.5, f"Catamaran shaft illegally placed near y=0 tunnel: {sh_item}"
    sk7 = st7["fossen"]["seakeeping"]
    assert "wetdeck_slams_per_hour" in sk7 or "wetdeck_slams_per_hour" in (sk7.get("design_point") or {})


def test_case_08_savitsky_planing_craft_18m_38kn(tmp_path: Path) -> None:
    """(8) 18 m Savitsky Planing Craft (38 kn, Fn > 1.2 -> Savitsky running trim/lift + waterjet assessment)."""
    sess, client = _new_client()
    m8 = _make_planing_vhull_mesh(L=18.0, B=4.6, D=2.1, beta_deg=19.0)
    p8 = tmp_path / "case08_planing_18m_38kn.stl"
    m8.export(str(p8))
    res8 = _run_autopilot_case(
        client,
        {
            "hull_path": str(p8),
            "work_dir": str(tmp_path / "ws_case08"),
            "topology": "planing",
            "draft": 0.85,
            "speed_ms": float(na.knots_to_ms(38.0)),
            "lock_draft": True,
            "lock_speed": True,
        },
    )
    st8 = res8["state"]
    assert float(st8["hydro"]["froude"]) > 1.2
    hm8 = hs_mod.compute_parametric_setup(sess.prj.to_cfg(), p8, tmp_path / "ws_case08_chk", stability_curves=False)["holtrop_mennen"]
    assert "savitsky" in str((hm8.get("notes") or {}).get("regime", "")).lower()
    tourn8 = sess.blade_result.architecture_tournament
    assert (tourn8.get("waterjet_assessment") or {}).get("recommended") is True or tourn8.get("high_speed_regime") == "waterjet_recommended"


def test_case_09_submerged_submarine_72m_pumpjet_and_pendulum_bg(tmp_path: Path) -> None:
    """(9) 72 m Submerged Submarine / Large AUV (A_WP = 0, z_wl > top_z -> single-phase drag, BG > 0, Pumpjet 33)."""
    _, client = _new_client()
    sph9 = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    v9 = sph9.vertices.copy()
    v9[:, 0] *= 72.0
    v9[:, 1] *= 8.4
    v9[:, 2] = v9[:, 2] * 8.4 + 4.2
    m9 = trimesh.Trimesh(vertices=v9, faces=sph9.faces, process=True)
    p9 = tmp_path / "case09_submarine_72m.stl"
    m9.export(str(p9))
    client.post(
        "/api/hull/load",
        json={
            "path": str(p9),
            "work_dir": str(tmp_path / "ws_case09"),
            "topology": "submerged",
            "submerged_mode": True,
            "waterline_z": 45.0,
            "speed_ms": float(na.knots_to_ms(18.0)),
        },
    )
    client.post("/api/hydro/update", json={"kg": 3.75})
    res9 = _run_autopilot_case(client, {"lock_draft": True, "lock_speed": True})
    st9 = res9["state"]
    assert float(st9["hydro"]["z_wl"]) > float(st9["hydro"]["top_z"])
    assert len(st9["hydro"]["curves"]["gz_m"]) >= 5 and max(st9["hydro"]["curves"]["gz_m"]) > 0.05
    g6_9 = np.asarray(st9["fossen"]["matrices_6dof"]["G"], dtype=float)
    assert g6_9[2, 2] == pytest.approx(0.0, abs=1e-3) and g6_9[3, 3] > 0.0 and g6_9[4, 4] > 0.0
    assert "33" in str(st9["blade"]["inputs"]["nozzle_profile"]) or st9["blade"]["realistic_envelope"]["archetype"] == "subsurface_pumpjet"


def test_case_10_polar_class_pc2_icebreaker_110m(tmp_path: Path) -> None:
    """(10) 110 m Polar Class PC2 / IA_Super Icebreaker -> ice-torque scantlings, outer t/c >= 5.2%."""
    sess, client = _new_client()
    m10 = _make_shaped_hull_mesh(110.0, 21.5, 12.0, cb_hint=0.66)
    p10 = tmp_path / "case10_icebreaker_pc2_110m.stl"
    m10.export(str(p10))
    client.post(
        "/api/hull/load",
        json={
            "path": str(p10),
            "work_dir": str(tmp_path / "ws_case10"),
            "draft": 8.2,
            "speed_ms": float(na.knots_to_ms(15.0)),
        },
    )
    sess.blade_inputs["ice_class"] = "IA_Super"
    res10 = _run_autopilot_case(client, {"lock_draft": True, "lock_speed": True})
    st10 = res10["state"]
    assert st10["blade"]["realistic_envelope"]["archetype"] == "ice_polar_vessel"
    g10 = sess.blade_result.geometry_running
    xr10 = np.array([s.r_over_R for s in g10.stations], dtype=float)
    toc10 = np.array([s.t_over_c for s in g10.stations], dtype=float)
    assert float(np.interp(0.90, xr10, toc10)) >= 0.0515
    assert sess.blade_result.strength["scantlings_passed"] is True


def test_case_11_quiet_survey_opv_85m_dnv_silent_r(tmp_path: Path) -> None:
    """(11) 85 m Quiet Survey OPV (DNV SILENT-R)."""
    sess, client = _new_client()
    m11 = _make_shaped_hull_mesh(85.0, 13.6, 7.6, cb_hint=0.55)
    p11 = tmp_path / "case11_survey_opv_85m.stl"
    m11.export(str(p11))
    client.post(
        "/api/hull/load",
        json={
            "path": str(p11),
            "work_dir": str(tmp_path / "ws_case11"),
            "draft": 4.4,
            "speed_ms": float(na.knots_to_ms(14.0)),
        },
    )
    sess.blade_inputs["urn_notation"] = "DNV_SILENT_R"
    res11 = _run_autopilot_case(client, {"lock_draft": True, "lock_speed": True})
    st11 = res11["state"]
    assert st11["blade"]["realistic_envelope"]["archetype"] in ("naval_opv_survey", "naval_combatant")
    assert st11["provenance"]["any_stale"] is False


def test_case_12_dtmb5415_naval_destroyer_showcase_cold_reload() -> None:
    """(12) 142 m DTMB 5415 Naval Destroyer Showcase -> T3_RANS_CERTIFIED, D = 5.14 m, 108.38 RPM intact."""
    _, client_dt = _new_client()
    r_dt = client_dt.post(
        "/api/project/load_benchmark",
        json={"path": "demos/00_naval_dtmb5415_combatant_cpp.yaml", "include_results": True},
    )
    assert r_dt.status_code == 200
    st12 = r_dt.json()
    _assert_finite(st12)
    mj_state = META_JARGON_RE.search(str(st12))
    assert mj_state is None, f"Meta-jargon {mj_state.group(0)!r} leaked into /api/state!"
    assert st12["provenance"]["overall_tier"] == "T3_RANS_CERTIFIED"
    assert st12["provenance"]["any_stale"] is False
    assert float(st12["blade"]["inputs"]["D_m"]) == pytest.approx(5.14, abs=0.03)
    assert float(st12["spiral"]["rpm_pass2"]) == pytest.approx(108.38, abs=0.5)
    _assert_clean_unified_html(str(ROOT / "runs" / "naval_dtmb5415_demo" / "report" / "unified_ship_propulsor_report.html"))
    _assert_three_layer_html_dossier(
        str(ROOT / "runs" / "naval_dtmb5415_demo" / "report" / "naval_dtmb5415_combatant_cpp_report.html"),
        min_svgs=4,
    )
    _assert_three_layer_html_dossier(
        str(ROOT / "runs" / "naval_dtmb5415_demo" / "blade_design" / "propeller_dossier.html"),
        min_svgs=4,
    )
    _assert_three_layer_html_dossier(
        str(ROOT / "runs" / "naval_dtmb5415_demo" / "exported_reports" / "04_CFD_vs_EFD_Validation_Report.html"),
        min_svgs=2,
    )
    exp_dir = ROOT / "runs" / "naval_dtmb5415_demo" / "exported_reports"
    for html_f in sorted(exp_dir.glob("*.html")):
        raw_exp = html_f.read_text(encoding="utf-8", errors="ignore")
        vis_exp = re.sub(r"<style\b[^>]*>.*?</style>|<script\b[^>]*>.*?</script>|<[^>]+>", " ", raw_exp, flags=re.S)
        mj_exp = META_JARGON_RE.search(vis_exp)
        assert mj_exp is None, f"Gimmicky/meta-jargon label {mj_exp.group(0)!r} found in {html_f.name}"


def test_case_13_towing_tank_model_5p72m_lambda_24p824(tmp_path: Path) -> None:
    """(13) 5.72 m 1:24.824 Towing-Tank Model -> proper Froude extrapolation, zero supersonic tip speed."""
    sess, client = _new_client()
    lam13 = 24.824
    m13 = _make_shaped_hull_mesh(142.0 / lam13, 19.06 / lam13, 11.0 / lam13, cb_hint=0.52)
    p13 = tmp_path / "case13_towtank_model_5p72m.stl"
    m13.export(str(p13))
    r_l13 = client.post(
        "/api/hull/load",
        json={
            "path": str(p13),
            "work_dir": str(tmp_path / "ws_case13"),
            "scale_regime": "model",
            "draft": 6.15 / lam13,
            "speed_ms": float(na.knots_to_ms(20.0)) / math.sqrt(lam13),
        },
    )
    assert r_l13.status_code == 200
    client.post("/api/scale/regime", json={"mode": "model", "design_scale_ratio": lam13})
    res13 = _run_autopilot_case(
        client,
        {
            "lock_scale_regime": True,
            "lock_draft": True,
            "lock_speed": True,
            "max_spiral_passes": 2,
        },
    )
    st13 = res13["state"]
    assert st13["commercial"]["scale_regime"]["mode"] == "model"
    assert float(st13["commercial"]["scale_regime"]["ship"]["L_m"]) == pytest.approx(142.0, rel=0.08)
    g13 = sess.blade_result.geometry_running
    rpm13 = float(sess.blade_result.spec.primary_condition.shaft_rpm or st13["blade"]["inputs"]["shaft_rpm"])
    v_tip_13 = math.pi * (rpm13 / 60.0) * float(g13.D_m)
    assert 12.0 <= v_tip_13 <= 75.0, f"Unphysical tip speed {v_tip_13:.2f} m/s in 1:24.824 model regime"


def test_case_14_adversarial_infeasible_user_lock_and_1click_upgrade(tmp_path: Path) -> None:
    """(14) Adversarial Infeasible Lock (140m @ 30kn, locked 1 shaft, D=2.6m, open) -> converged==False -> apply_upgrade -> converged==True."""
    sess, client = _new_client()
    m14 = _make_shaped_hull_mesh(140.0, 19.0, 11.5, cb_hint=0.52)
    p14 = tmp_path / "case14_adversarial_locked_140m_30kn.stl"
    m14.export(str(p14))
    client.post(
        "/api/hull/load",
        json={
            "path": str(p14),
            "work_dir": str(tmp_path / "ws_case14"),
            "draft": 6.0,
            "speed_ms": float(na.knots_to_ms(30.0)),
        },
    )
    sess.blade_inputs.update({
        "n_propellers": 1,
        "arrangement": "single",
        "D_m": 2.6,
        "lock_user_diameter": True,
        "nozzle_profile": "none",
        "thrust_req_kN": 1650.0,
    })
    res14 = _run_autopilot_case(
        client,
        {
            "lock_draft": True,
            "lock_speed": True,
            "lock_arrangement": True,
            "lock_diameter": True,
            "lock_nozzle": True,
        },
    )
    st14 = res14["state"]
    assert res14["converged"] is False or st14["blade"]["converged"] is False
    upg14 = st14["blade"]["recommended_system_upgrade"]
    assert upg14 is not None and upg14.get("available") is True
    assert len(upg14.get("bottleneck_gates") or []) >= 1
    assert isinstance(upg14.get("apply_patch"), dict) and len(upg14["apply_patch"]) >= 1

    patch14 = dict(upg14["apply_patch"])
    patch14.update({"opt_mode": "direct", "export_cad": False})
    r_fix14 = client.post("/api/blade/apply_upgrade", json={"apply_patch": patch14, "resynthesize": True})
    assert r_fix14.status_code == 200, r_fix14.text
    st14_fixed = r_fix14.json()["state"]
    _assert_finite(st14_fixed)
    assert st14_fixed["blade"]["converged"] is True, f"Expected 1-click upgrade to converge, got {st14_fixed['blade'].get('bottleneck_gates')}"
