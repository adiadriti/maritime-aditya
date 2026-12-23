"""0.19.0: the numerical beach before the outlet: its extent from the Kelvin wavelength and the water behind the stern,
none when the domain is too short, and the 2026 R1 settings it writes on every fluid zone (a stand-in of
cell_zone_conditions.fluid[z].multiphase with the names of PyFluent's 2026 R1 schema)."""
import math
from types import SimpleNamespace

import pytest

from hullres import scene_words
from hullres import solver_pyfluent as sp

NAMES = ["numerical_beach", "beach_id", "beach_multi_dir", "beach_damp_type", "beach_inlet_bndr", "beach_fs_level",
         "beach_bottom_level", "beach_dir_ni", "beach_dir_nj", "beach_dir_nk", "beach_damp_len_spec", "beach_end_point",
         "beach_wave_len", "beach_len_factor", "beach_start_point", "beach_dir_list", "beach_damp_relative",
         "beach_damp_resist_lin", "beach_damp_resist"]


def _params(V=1.452, x_out=6.0, x_stern=2.0):
    return {"domain": {"x_out": x_out}, "features": {"x_stern": x_stern}, "hydrostatics": {"LWL": 4.0},
            "speed": {"V": V, "sizing_speed": V}, "gravity": 9.81}


def test_the_beach_is_two_wavelengths_or_half_the_water_behind_the_stern():
    lam = 2 * math.pi * 1.452 ** 2 / 9.81
    e = sp.beach_extent(_params(), {})
    assert e["enabled"] and e["x_end"] == 6.0
    assert e["length"] == pytest.approx(min(2 * lam, 0.5 * 4.0))            # 2 m: half of the 4 m behind the stern
    e2 = sp.beach_extent(_params(V=0.8), {})                                 # a slow run: short waves, two of them
    assert e2["length"] == pytest.approx(2 * 2 * math.pi * 0.64 / 9.81)
    off = sp.beach_extent(_params(x_out=2.5), {})                           # 0.5 m behind the stern: no room
    assert not off["enabled"] and "too short" in off["why"]
    assert not sp.beach_extent(_params(), {"solver": {"numerical_beach": {"enabled": False}}})["enabled"]


class _Real(SimpleNamespace):
    pass


def _multiphase():
    mp = SimpleNamespace()
    for n in NAMES:
        setattr(mp, n, None)
    mp.beach_start_point = _Real(value=None)                               # a profile-capable real: option / value
    return mp


class _Active:
    def __init__(self, on):
        self.on = on

    def is_active(self):
        return self.on


def test_the_beach_goes_on_the_mixture_phase_when_the_zone_s_group_is_inactive():
    """Live, Fluent 2026 R1 (14 Nov): cell_zone_conditions.fluid[z].multiphase is inactive in a VOF case; the zone's
    mixture phase takes the beach."""
    zone_mp, mix_mp = _multiphase(), _multiphase()
    zone_mp.numerical_beach = _Active(False)
    mix_mp.numerical_beach = _Active(True)
    fz = SimpleNamespace(multiphase=zone_mp, phase={"mixture": SimpleNamespace(multiphase=mix_mp)})
    solver = SimpleNamespace(settings=SimpleNamespace(setup=SimpleNamespace(cell_zone_conditions=SimpleNamespace(fluid={"fluid_water": fz}))))
    lines = []
    ext = sp.setup_numerical_beach(solver, {"fluid": ["fluid_water"], "inflow": ["inflow"]}, _params(), {}, -1.25, lines.append)
    assert ext["enabled"] and mix_mp.numerical_beach is True and isinstance(zone_mp.numerical_beach, _Active)
    assert any("mixture phase" in ln for ln in lines)


def test_the_beach_settings_on_every_fluid_zone():
    zones = {"fluid": ["fluid", "fluid-boi"], "inflow": ["inflow"]}
    mps = {z: _multiphase() for z in zones["fluid"]}
    solver = SimpleNamespace(settings=SimpleNamespace(setup=SimpleNamespace(cell_zone_conditions=SimpleNamespace(
        fluid={z: SimpleNamespace(multiphase=mps[z]) for z in zones["fluid"]}))))
    lines = []

    def log(msg):
        lines.append(msg)
    ext = sp.setup_numerical_beach(solver, zones, _params(), {}, -1.25, log)
    assert ext["enabled"] and ext["zones"] == zones["fluid"]
    for mp in mps.values():
        assert mp.numerical_beach is True and mp.beach_damp_type == "One Dimensional"
        assert mp.beach_damp_len_spec == "End and Start Points" and mp.beach_inlet_bndr is None
        assert mp.beach_fs_level == 0.0 and mp.beach_bottom_level == -1.25
        assert (mp.beach_dir_ni, mp.beach_dir_nj, mp.beach_dir_nk) == (1.0, 0.0, 0.0)
        assert mp.beach_start_point.value == pytest.approx(4.0) and mp.beach_end_point == 6.0
        assert mp.beach_damp_relative is True
    words = scene_words.beach_words(ext)
    assert "before the outlet" in words and "vertical damping" in words
    assert scene_words.beach_words({"enabled": False, "why": "switched off"}).startswith("none")


def test_the_beach_is_the_same_in_both_length_modes_and_read_back():
    """Live, Fluent 2026 R1 (14 Nov): the length mode stayed 'End Point and Wave Lengths' and Fluent damped 2 x its own
    default wave length (0.59 m) before the end point.  When the levels must come from the inlet, the wave length and
    their number are set as well, for a release that lets them be set."""
    mp = _multiphase()
    mp.beach_damp_len_spec = _Active(False)                    # the mode switch inactive, as live
    mp.beach_damp_len_spec.__call__ = None
    fz = SimpleNamespace(multiphase=mp)
    solver = SimpleNamespace(settings=SimpleNamespace(setup=SimpleNamespace(cell_zone_conditions=SimpleNamespace(fluid={"fluid": fz}))))
    lines = []
    ext = sp.setup_numerical_beach(solver, {"fluid": ["fluid"], "inflow": ["inflow"]}, _params(), {}, -1.25, lines.append)
    assert mp.beach_wave_len == pytest.approx(ext["wavelength"]) and mp.beach_len_factor == pytest.approx(ext["wavelengths"])



def test_the_beach_is_read_from_the_case_file(tmp_path):
    h5py = pytest.importorskip("h5py")
    import numpy as np

    txt = ("((numerical-beach? . #t) (beach-damp-len-spec . 0) (beach-wave-len . 0.593) (beach-len-factor . 2) "
           "(beach-start-point . 5.16) (beach-end-point . 7.861) (beach-dir-list ((ni . 1.) (nj . 0.) (nk . 0.) (xe . 7.861) (len . 1.186)) "
           "((ni . 0.) (nj . 0.) (nk . 1.) (xe . 0.) (len . 0.))))")
    cas = tmp_path / "x_setup.cas.h5"
    with h5py.File(cas, "w") as f:
        f.create_dataset("settings/Thread Variables", data=np.frombuffer(txt.encode("latin1"), dtype="S1"))
    b = sp.beach_from_case(cas)
    assert b["on"] and b["x_start_effective"] == pytest.approx(7.861 - 1.186) and b["len_spec"] == 0
    assert sp.beach_from_case(tmp_path / "missing.cas.h5") is None
