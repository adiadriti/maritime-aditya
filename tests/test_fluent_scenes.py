"""0.19.0: the scenes Fluent renders in the post stage (post_pyfluent.fluent_scenes), driven through a stand-in of the
settings objects it uses: every scene asked for, the pictures written to post/views/, and the views carry them."""
from pathlib import Path
from types import SimpleNamespace

from hullres import post_pyfluent as pp


class _Named(dict):
    """A named-object container of the settings API: create, get_object_names, item get/set."""

    def __init__(self, make):
        super().__init__()
        self._make = make

    def create(self, name):
        self[name] = self._make(name)

    def get_object_names(self):
        return list(self.keys())

    def __setitem__(self, k, v):
        if isinstance(v, dict) and k in self:
            self[k].__dict__.update(v)
        else:
            super().__setitem__(k, v)


class _Obj(SimpleNamespace):
    def __init__(self, name, shown):
        super().__init__(name=name, range_option=SimpleNamespace(set_state=lambda st: None), options=SimpleNamespace())
        self._shown = shown

    def display(self):
        self._shown.append(self.name)


def _solver(tmp_path, shown):
    saved = []

    def save_picture(file_name):
        Path(file_name).write_bytes(b"\x89PNG fake")
        saved.append(Path(file_name).name)
    gr = SimpleNamespace(picture=SimpleNamespace(use_window_resolution=SimpleNamespace(is_active=lambda: False), save_picture=save_picture),
                         views=SimpleNamespace(camera=SimpleNamespace(), auto_scale=lambda: None, mirror_zones=[]),
                         contour=_Named(lambda n: _Obj(n, shown)), pathline=_Named(lambda n: _Obj(n, shown)))
    surf = SimpleNamespace(plane_surface=_Named(lambda n: SimpleNamespace(method=None)), line_surface=_Named(lambda n: SimpleNamespace()))
    return SimpleNamespace(settings=SimpleNamespace(results=SimpleNamespace(graphics=gr, surfaces=surf))), saved


def test_fluent_scenes_are_rendered_and_become_views(tmp_path):
    shown = []
    solver, saved = _solver(tmp_path, shown)
    params = {"hydrostatics": {"LWL": 4.0, "T": 0.25, "BWL": 0.6, "x_mid": 0.0, "x_bow": -2.0, "x_stern": 2.0},
              "domain": {"symmetry": "half"}, "propeller": {"enabled": True, "x": 1.88, "y": 0.17, "z": -0.18, "diameter": 0.124}}
    zones = {"ship": ["ship"], "symmetry": ["midplane", "side"], "fluid": ["fluid_water"]}
    logs = []
    made = pp.fluent_scenes(solver, zones, params, tmp_path / "post", {"post": {}}, logs.append)
    assert set(made) == set(pp.FLUENT_SCENES), (made, logs)
    assert set(saved) == {f"{k}.png" for k in pp.FLUENT_SCENES}
    assert shown.count("scene-hull-cp") == 1 and "scene-paths" in shown
    for k, e in made.items():
        assert Path(e["png"]).parent == tmp_path / "post" / "views" and e["title"] == pp.FLUENT_SCENES[k][0] and e["source"] == "Fluent"
    # a session without graphics: nothing, and no exception
    bad = SimpleNamespace(settings=SimpleNamespace(results=SimpleNamespace(graphics=None)))
    assert pp.fluent_scenes(bad, zones, params, tmp_path / "post2", {"post": {}}, logs.append) == {}
