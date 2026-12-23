"""Theory and CFD side by side (hullres.theory) and the one Holtrop input every estimate is made from."""

import csv
import json
import math

import pytest

from hullres import naval_arch as na
from hullres import theory

HYD = {"LWL": 4.0, "BWL": 0.5, "T": 0.25, "VOLM": 0.35, "CB": 0.70, "CP": 0.75, "CM": 0.93, "CWP": 0.83, "LCB_pct": -1.0, "WSA": 3.4,
       "DISP": 349.4, "AM": 0.116, "VCB": 0.14, "BMT": 0.12, "BML": 5.0, "KMT": 0.26}
FEATS = {"transom": {"present": True, "immersed": True, "area_immersed": 0.03}, "bulb": {"present": False}}


def _hm(V=1.45, feats=FEATS):
    return na.holtrop_resistance(na.holtrop_input(HYD, feats, {"c_stern": 0}, 998.2, 1.0016e-3, 9.81), V,
                                 include_correlation_allowance=False).as_dict()


def _run(tmp_path, wave_lambda=None, L=4.0):
    """A small post-processed run folder: the Holtrop result, the CFD's full-ship values, a wave cut."""
    hm = _hm()
    V = hm["speed"]
    q = 0.5 * 998.2 * V * V
    ct = hm["C_T"] * 0.97
    cf = hm["cf"] * 1.06
    results = {"holtrop_mennen": hm,
               "full_ship": {"rho": 998.2, "wetted_area": 3.4, "R_total": ct * q * 3.4, "C_T": ct, "C_F": cf, "C_F_ittc57": hm["cf"],
                             "R_viscous": cf * q * 3.4, "R_pressure": (ct - cf) * q * 3.4, "P_E": ct * q * 3.4 * V,
                             "one_plus_k": hm["one_plus_k1"], "C_W_estimate": ct - hm["one_plus_k1"] * hm["cf"]},
               "wave_profile": {"z_max": 0.08}, "mesh": {"cell_count": 2.0e6}}
    params = {"speed": {"V": V}, "gravity": 9.81, "hydrostatics": HYD, "fluids": {"water": {"rho": 998.2}},
              "holtrop_mennen": hm, "features": FEATS}
    post = tmp_path / "post"
    post.mkdir(parents=True, exist_ok=True)
    if wave_lambda:
        with (post / "wave_profile_centreline_xl.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["x_over_L_from_stern", "z_over_L"])
            for i in range(300):
                x = -1.0 + i * 0.005
                w.writerow([x, 1e-4 * math.sin(2 * math.pi * x * L / wave_lambda + 0.4) + (2e-3 * math.exp(-((x + 0.05) / 0.06) ** 2))])
    return results, params


def test_one_holtrop_input_carries_the_transom_and_scales():
    hin = na.holtrop_input(HYD, FEATS, {"c_stern": 10}, lam=25.0)
    assert hin.L == pytest.approx(100.0) and hin.vol == pytest.approx(0.35 * 25 ** 3) and hin.S == pytest.approx(3.4 * 625)
    assert hin.a_t == pytest.approx(0.03 * 625) and hin.c_stern == 10
    with_tr, without = _hm(), _hm(feats={})
    assert with_tr["R_TR"] > 0 and without["R_TR"] == 0
    assert with_tr["R_T"] > without["R_T"]                  # (the transom also lowers R_W through c5, so not by R_TR exactly)
    assert with_tr["R_W"] < without["R_W"]


def test_the_sweep_s_holtrop_equals_the_set_up_s(tmp_path):
    from hullres import sweep

    results, params = _run(tmp_path)
    params.update({"reference_values": {}, "fluids": {"water": {"rho": 998.2, "mu": 1.0016e-3}}})
    q = sweep.params_for_speed(params, {"holtrop": {"c_stern": 0, "include_correlation_allowance": False}}, params["speed"]["V"])
    assert q["holtrop_mennen"]["R_TR"] == pytest.approx(results["holtrop_mennen"]["R_TR"])
    assert q["holtrop_mennen"]["R_T"] == pytest.approx(results["holtrop_mennen"]["R_T"])


def test_the_wavelength_is_measured_independently_of_the_guess(tmp_path):
    _run(tmp_path, wave_lambda=1.30)
    for guess in (1.0, 1.35, 1.8):                         # the search window follows the guess, the answer does not
        m = theory.wavelength_behind(tmp_path, 4.0, guess)
        assert m is not None and m["wavelength_m"] == pytest.approx(1.30, rel=0.01)
    (tmp_path / "post" / "wave_profile_centreline_xl.csv").write_text("x_over_L_from_stern,z_over_L\n-0.5,0\n-0.4,0\n", encoding="utf-8")
    assert "too few points" in theory.wavelength_behind(tmp_path, 4.0, 1.3)["why"]
    assert theory.wavelength_behind(tmp_path / "nothing", 4.0, 1.3)["why"] == "this run has no centre-line cut"


def test_the_groups_compare_like_with_like(tmp_path):
    results, params = _run(tmp_path, wave_lambda=2 * math.pi * 1.45 ** 2 / 9.81)
    gs = {g["id"]: g for g in theory.collect(tmp_path, results, params, {})}
    assert {"theory-resistance", "theory-friction", "theory-waves", "theory-hydrostatics"} <= set(gs)
    rows = {r["quantity"]: r for r in gs["theory-resistance"]["rows"]}
    assert rows["Total resistance R_T"]["compare"] == "CFD 3.0 % below"
    # what C_T - (1+k) C_F holds is the wave, transom, bulb and appendage terms together, with the same 1 + k
    hm = results["holtrop_mennen"]
    r = rows["Residuary resistance (wave, transom, bulb, appendages)"]
    assert r["theory"] == theory._force(hm["R_W"] + hm["R_TR"] + hm["R_B"] + hm["R_APP"])
    w = {r["quantity"]: r for r in gs["theory-waves"]["rows"]}["Transverse wavelength"]
    assert w["compare"] in ("the same", "CFD 0.1 % below", "CFD 0.1 % above", "CFD 0.2 % below", "CFD 0.2 % above")
    assert {r["quantity"]: r for r in gs["theory-friction"]["rows"]}["Friction coefficient C_F"]["compare"] == "CFD / theory 1.060"


def test_a_group_that_fails_says_so_and_the_others_stay(tmp_path, monkeypatch):
    results, params = _run(tmp_path)

    def broken(run):
        raise ValueError("no data")

    monkeypatch.setattr(theory, "GROUPS", (theory._resistance, broken))
    gs = theory.collect(tmp_path, results, params, {})
    assert gs[0]["id"] == "theory-resistance" and "Not made: ValueError" in gs[1]["intro"]


def test_the_chapter_and_the_file(tmp_path):
    results, params = _run(tmp_path)
    (tmp_path / "post" / "resistance_results.json").write_text(json.dumps(results), encoding="utf-8")
    (tmp_path / "hydro").mkdir()
    (tmp_path / "hydro" / "hull_params.json").write_text(json.dumps(params), encoding="utf-8")
    p = theory.write(tmp_path)
    assert p and json.loads(p.read_text(encoding="utf-8"))["groups"]
    ch = theory.chapter(tmp_path)
    assert ch[0]["blocks"][0]["kind"] == "p" and ch[0]["blocks"][1]["header"][:3] == ["Quantity", "Theory", "CFD"]
    deck = theory.chapter(tmp_path, deck=True)              # the deck: the introduction is the table's title (the subtitle)
    assert deck[0]["blocks"][0]["kind"] == "table" and deck[0]["blocks"][0]["title"] == ch[0]["blocks"][0]["text"]


def test_the_report_font_has_every_symbol_the_tables_use(tmp_path):
    from pathlib import Path

    from reportlab.pdfbase.ttfonts import TTFontFile

    font = Path(__file__).resolve().parents[1] / "hullres_gui" / "assets" / "fonts" / "Carlito-Regular.ttf"
    if not font.is_file():
        pytest.skip("the report font is not bundled here")
    cmap = TTFontFile(str(font)).charToGlyph
    results, params = _run(tmp_path, wave_lambda=1.3)
    text = theory.INTRO + json.dumps(theory.collect(tmp_path, results, params, {}), ensure_ascii=False)
    missing = sorted({c for c in text if ord(c) > 127 and ord(c) not in cmap})
    assert not missing, missing


def test_the_wave_window_stops_where_the_beach_starts(tmp_path):
    """Up to the beach the cut has the Kelvin wavelength; inside it a shorter, dying wave.  With the beach in the solver's
    record the fit sees only the free water."""
    L, lam, xl_b = 4.0, 1.30, -0.95
    post = tmp_path / "post"
    post.mkdir()
    with (post / "wave_profile_centreline_xl.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_over_L_from_stern", "z_over_L"])
        for i in range(420):
            x = -1.6 + i * 0.005
            z = 1e-4 * math.sin(2 * math.pi * x * L / lam) if x > xl_b else 1e-4 * math.exp((x - xl_b) * 8) * math.sin(2 * math.pi * x * L / 0.7)
            w.writerow([x, z])
    (tmp_path / "solver").mkdir()
    (tmp_path / "solver" / "solver_manifest.json").write_text(json.dumps({"numerical_beach": {"enabled": True, "x_start": 0.5 * L - xl_b * L}}),
                                                             encoding="utf-8")
    assert theory.beach_start_xl(tmp_path, L) == pytest.approx(xl_b)
    m = theory.wavelength_behind(tmp_path, L, 1.35, theory.beach_start_xl(tmp_path, L))
    assert m["beach"] and m["from_xl"] >= xl_b - 1e-9 and m["wavelength_m"] == pytest.approx(lam, rel=0.01)
    # the same cut with the beach nearer the stern: too little free water, and the table says so rather than fit the beach
    short = theory.wavelength_behind(tmp_path, L, 1.35, -0.5)
    assert "wavelength_m" not in short and "before the numerical beach" in short["why"] and "1.5 are needed" in short["why"]
    (tmp_path / "solver" / "solver_manifest.json").write_text(json.dumps({"numerical_beach": {"enabled": False, "x_start": 4.0}}), encoding="utf-8")
    assert theory.beach_start_xl(tmp_path, L) is None        # a beach Fluent did not take damps nothing


def test_a_sweep_gets_holtrop_at_every_speed(tmp_path):
    results, params = _run(tmp_path)
    params["fluids"] = {"water": {"rho": 998.2, "mu": 1.0016e-3}}
    (tmp_path / "sweep").mkdir()
    rows = [{"V_ms": v, "Fn": v / math.sqrt(9.81 * 4.0), "R_T_N": 10.0 * v * v} for v in (1.1, 1.3, 1.45)]
    (tmp_path / "sweep" / "sweep_results.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    g = {x["id"]: x for x in theory.collect(tmp_path, {}, params, {"holtrop": {"include_correlation_allowance": False}})}["theory-sweep"]
    assert len(g["rows"]) == 3
    assert g["rows"][2]["theory"] == theory._force(_hm(1.45)["R_T"])     # with the transom


def test_the_gui_s_holtrop_curve_has_the_transom(tmp_path):
    import time
    from pathlib import Path

    from test_gui_feedback import _project

    root = Path(__file__).resolve().parents[1]
    prj, _m = _project(tmp_path)
    prj.load_hull(str(root / "examples" / "transom" / "transom_half.stl"))
    f = prj.features()
    if not ((f or {}).get("transom") or {}).get("immersed"):
        pytest.skip("the example's transom is not immersed at this waterline")
    vk = na.ms_to_knots(prj.speed_ms)
    t = time.time()
    curve = prj.holtrop_curve(vk, vk * 1.01, n=2)
    assert time.time() - t < 10.0
    bare = na.holtrop_resistance(na.holtrop_input(prj.hyd, None, prj.cfg.get("holtrop"), prj.rho, prj.mu, prj.g), prj.speed_ms,
                                 include_correlation_allowance=bool(prj.cfg.get("holtrop", {}).get("include_correlation_allowance", True)))
    assert curve[0][1] > bare.R_T                             # R_T with the immersed transom's resistance


def test_a_bulb_and_a_ship_s_correlation_allowance(tmp_path):
    """No hull of the design matrix has a bulb, and its ships run without the correlation allowance: both branches here.
    The CFD of a smooth hull is compared with Holtrop's total less R_A, which is shown on its own row."""
    bulb = dict(FEATS, bulb={"present": True, "area": 0.004, "h_B": 0.1})
    hin = na.holtrop_input(HYD, bulb, {}, lam=25.0)
    assert hin.a_bt == pytest.approx(0.004 * 625) and hin.h_b == pytest.approx(2.5)
    ship = na.holtrop_resistance(hin, 1.45 * 5.0, include_correlation_allowance=True).as_dict()
    assert ship["R_B"] > 0 and ship["R_A"] > 0
    q = 0.5 * 1025.87 * ship["speed"] ** 2
    S = hin.S
    RT0 = ship["R_T"] - ship["R_A"]
    results = {"holtrop_mennen": ship, "full_ship": {"rho": 1025.87, "wetted_area": S, "R_total": RT0, "C_T": RT0 / (q * S),
                                                     "P_E": RT0 * ship["speed"], "C_F": ship["cf"], "C_F_ittc57": ship["cf"],
                                                     "one_plus_k": ship["one_plus_k1"], "R_viscous": ship["cf"] * q * S,
                                                     "R_pressure": (RT0 / (q * S) - ship["cf"]) * q * S,
                                                     "C_W_estimate": RT0 / (q * S) - ship["one_plus_k1"] * ship["cf"]}}
    params = {"speed": {"V": ship["speed"]}, "gravity": 9.81, "hydrostatics": dict(HYD, LWL=100.0), "fluids": {"water": {"rho": 1025.87}}}
    (tmp_path / "post").mkdir()
    g = {x["id"]: x for x in theory.collect(tmp_path, results, params, {})}["theory-resistance"]
    rows = {r["quantity"]: r for r in g["rows"]}
    assert rows["Total resistance R_T (without R_A)"]["compare"] == "the same"
    assert rows["Residuary resistance (wave, transom, bulb, appendages)"]["compare"] == "the same"
    assert rows["Bulbous bow R_B"]["theory"] != "0 N" and "kN" in rows["Total resistance R_T (without R_A)"]["theory"]
    assert "in its total R_T" in rows["Correlation allowance R_A"]["source"]
    assert "L 100 m" in g["intro"] and g["title"] == "Resistance at the speed of the run"


def test_the_domain_leaves_room_to_measure_the_waves_before_the_beach():
    """With the beach on, the water behind the stern holds the wave window (from 0.25 L, wave_window_wavelengths long)
    and then the beach, whichever way the beach's length is set; the measurement then finds enough free water."""
    from hullres import autosize as az
    from hullres.solver_pyfluent import beach_extent

    beach = {"enabled": True, "wavelengths": 2.0, "max_share_behind_stern": 0.5}
    for L, Fn in ((4.0, 0.18), (4.0, 0.267), (4.0, 0.40), (100.0, 0.267), (300.0, 0.15)):
        V = Fn * math.sqrt(9.81 * L)
        lam = az.wavelength(V)
        dom = {"upstream_L": 0.5, "downstream_L": 1.0, "depth_T": 5.0, "air_height_T": 1.0, "half_width_L": 1.5}
        out, why = az.domain_extents(dom, L, 0.06 * L, [[-0.5 * L, 0.0, -0.06 * L], [0.5 * L, 0.1 * L, 0.04 * L]], V, beach=beach)
        params = {"domain": out, "hydrostatics": {"LWL": L}, "gravity": 9.81, "speed": {"V": V}, "features": {"x_stern": 0.5 * L}}
        b = beach_extent(params, {"solver": {"numerical_beach": beach}})
        free = (b["x_start"] - 0.5 * L) - az.WAVE_WINDOW_START_L * L
        assert free >= 1.6 * lam * (1 - 1e-9), (L, Fn, free / lam)
        assert out["x_out"] - 0.5 * L >= 1.0 * L - 1e-9          # never shorter than the configured 1 L
        off, _ = az.domain_extents(dict(dom, wave_window_wavelengths=0), L, 0.06 * L, [[-0.5 * L, 0.0, -0.06 * L], [0.5 * L, 0.1 * L, 0.04 * L]], V,
                                   beach=beach)
        assert off["x_out"] <= out["x_out"]
        nob, _ = az.domain_extents(dom, L, 0.06 * L, [[-0.5 * L, 0.0, -0.06 * L], [0.5 * L, 0.1 * L, 0.04 * L]], V, beach={"enabled": False})
        assert nob["x_out"] == off["x_out"]                      # no beach: nothing is damped, the domain stays as it was
