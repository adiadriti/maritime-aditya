"""0.16.0: the body-force disk alone in uniform flow (plan check L4) — the box mesh in Fluent's file format (every face
turned the way Fluent reads it, every cell of positive volume), and the set-up and the advance-ratio loop on a stand-in
session."""
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from hullres import openwater as ow_mod
from hullres import powering as pw
from hullres import propeller as pr
from test_powering import _Coll, _Sources, _cfg, _params

SMALL = dict(ow_mod.DEFAULTS, upstream_over_D=1.0, downstream_over_D=1.5, half_width_over_D=0.8, growth=1.4, cells_across=2, cells_radius=4)


def _read_msh(path: Path):
    """Nodes and the faces of each zone from a Fluent ASCII mesh (hexadecimal indices)."""
    text = path.read_text(encoding="ascii")
    m = re.search(r"\(10 \(1 1 ([0-9a-f]+) 1 3\)\(\n(.*?)\)\)", text, re.S)
    n = int(m.group(1), 16)
    nodes = np.array([[float(v) for v in ln.split()] for ln in m.group(2).strip().splitlines()])
    assert len(nodes) == n
    zones = {}
    for z in re.finditer(r"\(13 \(([0-9a-f]+) ([0-9a-f]+) ([0-9a-f]+) ([0-9a-f]+) 4\)\(\n(.*?)\)\)", text, re.S):
        rows = np.array([[int(v, 16) for v in ln.split()] for ln in z.group(5).strip().splitlines()], dtype=np.int64)
        assert len(rows) == int(z.group(3), 16) - int(z.group(2), 16) + 1
        zones[int(z.group(1), 16)] = (int(z.group(4), 16), rows)
    nc = int(re.search(r"\(12 \(2 1 ([0-9a-f]+) 1 4\)\)", text).group(1), 16)
    names = dict(re.findall(r"\(45 \((\d+) [a-z-]+ ([a-z-]+)\)\(\)\)", text))
    return nodes, zones, nc, names


def test_the_box_mesh_is_written_the_way_fluent_reads_it(tmp_path):
    g = ow_mod.disk_geometry(0.2, 0.18, 0.05, 0.5)
    xs, ys, zs = ow_mod.grid(g, SMALL)
    # the disk thickness spanned by its cells exactly; the axis on a node; every cell grows by at most the growth
    assert np.isclose(xs, -0.5 * g["thickness"]).any() and np.isclose(xs, 0.5 * g["thickness"]).any() and np.isclose(ys, 0.0).any()
    for a in (xs, ys):
        h = np.diff(a)
        assert (h > 0).all() and (h[1:] / h[:-1]).max() < 1.4 * 1.5 + 1e-9
    out = ow_mod.write_mesh(tmp_path / "ow.msh", xs, ys, zs)
    nodes, zones, nc, names = _read_msh(tmp_path / "ow.msh")
    assert nc == ow_mod.cell_count(xs, ys, zs) == out["cells"] and set(names.values()) == {"water", "interior-water", "inlet", "outlet", "sides"}
    assert {z: bc for z, (bc, _r) in zones.items()} == {3: 0x2, 4: 0xA, 5: 0x5, 6: 0x7}
    # every face as Fluent 2026 R1 reads it (checked live: the opposite order gave every face left-handed): its right-hand
    # normal points into c0, from c1, and into the domain at a boundary; every cell closed and positive
    vol = np.zeros(nc + 1)
    ctr = np.zeros((nc + 1, 3))
    cnt = np.zeros(nc + 1)
    allf = np.vstack([r for _bc, r in zones.values()])
    P = nodes[allf[:, :4] - 1]
    fc = P.mean(axis=1)
    A = 0.5 * (np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]))          # the quad's area vector (right-hand rule)
    c0, c1 = allf[:, 4], allf[:, 5]
    np.add.at(vol, c0, -np.einsum("ij,ij->i", fc, A) / 3.0)          # A points into c0: its outward normal is -A
    np.add.at(vol, c1, np.einsum("ij,ij->i", fc, A) / 3.0)
    for c in (c0, c1):
        np.add.at(ctr, c, fc)
        np.add.at(cnt, c, 1)
    assert (cnt[1:] == 6).all() and (c0 > 0).all()
    ctr[1:] /= cnt[1:, None]
    inner = c1 > 0
    assert (np.einsum("ij,ij->i", A[inner], ctr[c0[inner]] - ctr[c1[inner]]) > 0).all()
    assert (np.einsum("ij,ij->i", A[~inner], ctr[c0[~inner]] - fc[~inner]) > 0).all()
    assert (vol[1:] > 0).all()
    box = (xs[-1] - xs[0]) * (ys[-1] - ys[0]) * (zs[-1] - zs[0])
    assert vol[1:].sum() == pytest.approx(box, rel=1e-9)
    # the inlet faces upstream, the outlet downstream
    for zid, x_end in ((4, xs[0]), (5, xs[-1])):
        q = nodes[zones[zid][1][:, :4] - 1]
        assert np.allclose(q[:, :, 0], x_end)


def _fake_solver(T_seen, V_A, rho, g, share=0.9):
    """A stand-in Fluent session: the named expressions, the fluid zone with its own sources (single phase), the
    reports; everything else accepts what is set."""
    s = MagicMock(name="solver")
    S = s.settings
    S.setup.named_expressions = _Coll()
    zone = SimpleNamespace(phase={}, sources=_Sources(["x-momentum", "y-momentum", "z-momentum"]), general=SimpleNamespace(material=None))
    S.setup.cell_zone_conditions.fluid = {"water": zone}
    rd = SimpleNamespace(single_valued_expression=_Coll())
    S.solution.report_definitions = rd
    S.results.surfaces.plane_surface = _Coll()
    S.setup.materials.fluid.get_object_names.return_value = ["water-liquid", "air"]
    s._zone = zone
    return s


def _run_folder(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["open_water_check"] = {k: v for k, v in SMALL.items() if k != "J"}
    work = tmp_path / "run"
    (work / "hydro").mkdir(parents=True)
    (work / "config_run.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    p = dict(_params(), fluids={"water": {"rho": 998.2, "mu": 1.0e-3}})
    (work / "hydro" / "hull_params.json").write_text(json.dumps(p), encoding="utf-8")
    return work, cfg, p


def test_the_probe_sets_the_case_and_the_disk_up_without_iterating(tmp_path, monkeypatch):
    work, cfg, p = _run_folder(tmp_path)
    s = _fake_solver([], 1.0, 998.2, None)
    s.settings.solution.report_definitions.compute = lambda report_defs: [{report_defs[0]: [0.8]}]
    out = ow_mod.run(work, probe=True, log=lambda *a: None, launch=lambda c, cwd=None: s)
    assert out["disk_setup"]["enabled"] and out["disk_setup"]["zones"] == ["water"] and out["T_applied_for_1N"] == pytest.approx(0.8)
    assert s._zone.sources.enable is True and s._zone.sources.terms["x-momentum"] == [{"option": "value", "value": "prop_src_x"}]
    assert s._zone.general.material == "water-liquid"
    assert out["V_A"] == pytest.approx(1.2 * 0.8) and (work / "open_water" / "open_water.msh").is_file()
    assert not s.settings.solution.run_calculation.iterate.called
    assert json.loads((work / "open_water" / "open_water.json").read_text(encoding="utf-8"))["probe"] is True
    s.exit.assert_called_once()


def test_each_advance_ratio_records_the_share_and_the_recovered_speed(tmp_path, monkeypatch):
    work, cfg, p = _run_folder(tmp_path)
    rho = 998.2
    s = _fake_solver([], 1.0, rho, None)
    V_A = 1.2 * 0.8
    g = ow_mod.disk_geometry(0.1, 0.18, 0.05, 0.5)

    def t_set():
        return float(s.settings.setup.named_expressions["T_prop"]["definition"].split()[0])
    # the disk carries 90 % of its target; the plane reads V_A plus the disk's own induction there
    monkeypatch.setattr(pw, "applied_thrust", lambda solver, names=None: 0.9 * t_set())
    monkeypatch.setattr(pw, "inflow_speed", lambda solver, geo, **k: V_A + pr.induced_annulus_mean(0.9 * t_set(), rho, g["R"], g["hub_ratio"], V_A,
                                                                                                    g["inflow_offset"]))
    out = ow_mod.run(work, J=[0.3, 0.5, 5.0], log=lambda *a: None, launch=lambda c, cwd=None: s)
    recs = out["records"]
    assert [r["J"] for r in recs] == [0.3, 0.5]                          # beyond the curve's zero thrust: left out
    for r in recs:
        assert r["settled"] and r["share"] == pytest.approx(0.9) and r["V_plane_over_V_A"] > 1.0
        assert abs(r["V_A_error_pct"]) < 0.5 and r["rpm"] == pytest.approx(60 * V_A / (r["J"] * 0.1))
    assert out["figure"] and Path(out["figure"]).is_file()


def test_the_dry_run_writes_the_mesh_only(tmp_path):
    work, cfg, p = _run_folder(tmp_path)
    out = ow_mod.run(work, dry=True, log=lambda *a: None, launch=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no Fluent")))
    assert out["mesh"]["cells"] > 1000 and (work / "open_water" / "open_water.msh").is_file()
