from copy import deepcopy

import pytest

from hullres import refine
from hullres.adaptive_grid import config, decision, plan


def settings():
    return dict(auto_extend=True, target_pct=2.0, max_cells=3000000)


def levels(scale=0.2):
    return [
        dict(
            level=name,
            factor=factor,
            settled=True,
            cell_count=round(1e6 / factor**3),
            C_T=0.002 * (1 + scale * factor),
        )
        for name, factor in zip(("coarse", "medium", "fine"), (1.69, 1.3, 1.0))
    ]


def test_conservative_response_for_unusable_trends():
    assert decision(levels(0.001), settings())["action"] == "met"
    assert decision(levels(), settings())["action"] == "extend"
    assert decision(levels(), dict(settings(), auto_extend=False))["action"] == "review"
    assert decision(levels(), dict(settings(), max_cells=1100000))["action"] == "budget"
    for invalid in [
        dict(settled=False),
        dict(C_T=None),
        dict(stopped="save"),
        dict(cell_count=None),
        dict(C_T=0.03),
    ]:
        study = levels()
        study[-1].update(invalid)
        assert decision(study, settings())["action"] == "review"


def test_proposal_fits_and_preserves_yplus(monkeypatch):
    monkeypatch.setattr(refine, "estimate_cells", lambda p, f: 1.0e6 / f**3)
    params = {"mesh_sizes": {"size_factor": 1.0, "hull_prism_layers": 12}}
    proposal = plan(params, 2_000_000, 1.5, True)
    assert proposal["can_apply"]
    assert [r["enabled"] for r in proposal["levels"]] == [True, True, True, False]
    assert max(r["cells"] for r in proposal["levels"]) <= 2000000
    cfg = {"mesh": {"refinement": config(proposal)}}
    mesh = refine.cfg_for_level(cfg, 0.8, params)["mesh"]
    assert mesh["hull_prisms"] == {"layers": 12, "lock_layers": True} and mesh["yplus_factor"] == 1
    monkeypatch.setattr(refine, "estimate_cells", lambda p, f: 1.0e9)
    assert not plan(params, 2_000_000, 1.5, True)["can_apply"]


def _mock(monkeypatch, over=False):
    from hullres import hydrostatics, meshing_pyfluent, post_pyfluent, solver_pyfluent

    calls = []
    monkeypatch.setattr(refine, "estimate_cells", lambda p, f: 1000000 / f**3)
    monkeypatch.setattr(refine, "convergence_figure", lambda *args: None)
    monkeypatch.setattr(hydrostatics, "compute_parametric_setup", lambda *a, **kw: {})

    def mesh(cfg, *a, **kw):
        return dict(
            mesh_file="dummy",
            cell_count=4000000 if over else round(1000000 / cfg["mesh"]["size_factor"] ** 3),
        )

    monkeypatch.setattr(meshing_pyfluent, "mesh_hull_domain", mesh)
    monkeypatch.setattr(solver_pyfluent, "setup_case", lambda *a, **kw: {"_solver": "dummy"})
    monkeypatch.setattr(solver_pyfluent, "_close_session", lambda *a: None)

    def run(cfg, *a, **kw):
        calls.append(cfg["mesh"]["size_factor"])
        return dict(_solver="dummy", report_file="loads", iterations_run=20)

    monkeypatch.setattr(solver_pyfluent, "run_case", run)

    def post(*a, **kw):
        return dict(
            full_ship=dict(C_T=0.002 * (1 + 0.2 * calls[-1])),
            convergence={k: {"converged": True} for k in ("engineering", "numerical")},
        )

    monkeypatch.setattr(post_pyfluent, "post_process", post)
    return calls


@pytest.mark.parametrize("mode", ["extend", "fixed", "stop", "budget"])
def test_scheduler_enforces_budget_and_stop(monkeypatch, tmp_path, mode):
    calls = _mock(monkeypatch, mode == "budget")
    ref = dict(
        levels={"coarse": 1.69, "medium": 1.3, "fine": 1.0},
        adaptive=dict(settings(), auto_extend=mode != "fixed"),
    )
    cfg = {"mesh": {"refinement": ref}, "solver": {}}
    params = {"source_mesh": "local.stl", "mesh_sizes": {"size_factor": 1.0}}

    def execute():
        return refine.run_refinement(
            cfg,
            params,
            "hull",
            tmp_path,
            should_stop=lambda: "stage" if mode == "stop" and len(calls) == 3 else None,
        )

    if mode == "budget":
        with pytest.raises(ValueError, match="Measured"):
            execute()
        assert not calls
    else:
        result = execute()
        assert len(calls) == (4 if mode == "extend" else 3)
        assert result["stopped"] == (mode == "stop")
        assert "adaptive_decision" in result


def test_preview_commit_is_stale_safe(tmp_path):
    from hullres.adaptive_grid import project_plan
    from hullres_api.session import StudioSession
    from hullres_api.studio_router import GridApplication, GridRequest

    sess = StudioSession()
    original = deepcopy(sess.prj.cfg["mesh"])
    req = GridRequest()
    found = project_plan(sess, req)
    assert found["can_apply"] and original == sess.prj.cfg["mesh"]
    commit = GridApplication(token=found["token"])
    sess.prj.cfg["mesh"]["size_factor"] = 1.78
    with pytest.raises(RuntimeError, match="changed"):
        project_plan(sess, commit, apply=True)
    sess.prj.cfg["mesh"] = original
    project_plan(sess, commit, apply=True)
    assert sess.prj.cfg["mesh"]["refinement"]["adaptive"] == settings()
