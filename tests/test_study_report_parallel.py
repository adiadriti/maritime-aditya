"""0.15.0: a study's own report (HTML with the designs in 3-D on one colour scale and linked cameras, a PDF, a deck),
and the designs of a study run several at once, each as a process of the command-line pipeline."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import run_hull_resistance as pipe
from hullres import parallel
from hullres import runqueue as rq
from hullres import studies as st
from hullres import study_report
from test_studies import _cfg, _finish

trimesh = pytest.importorskip("trimesh")


def _surfaces(folder: Path, scale: float) -> None:
    """A small hull (a box) with a pressure field and a free surface, as the post stage exports them."""
    b = trimesh.creation.box((2.0, 0.4, 0.3))
    b.apply_translation((0.0, 0.2, -0.1))
    v, t = np.asarray(b.vertices), np.asarray(b.faces)
    gx, gy = np.meshgrid(np.linspace(-3, 3, 12), np.linspace(0, 2, 6))
    fv = np.column_stack([gx.ravel(), gy.ravel(), 0.002 * scale * np.sin(gx.ravel())])
    ft = []
    for j in range(5):
        for i in range(11):
            a = j * 12 + i
            ft += [[a, a + 1, a + 12], [a + 1, a + 13, a + 12]]
    (folder / "post").mkdir(parents=True, exist_ok=True)
    np.savez(folder / "post" / "surfaces_3d.npz", hull_vertices=v, hull_triangles=t, hull_cp=scale * np.linspace(-0.3, 0.6, len(v)),
             fs_vertices=fv, fs_triangles=np.asarray(ft), meta=json.dumps({"half_model": True}))
    (folder / "report").mkdir(exist_ok=True)
    (folder / "report" / "design_report.pdf").write_bytes(b"%PDF-1.4")


def _study(tmp_path):
    cfg = _cfg(tmp_path)
    s = st.new_study(cfg, "Ferry speeds", "speeds", "single", st.speed_rows([1.0, 1.2, 1.4]))
    sdir = st.study_root(cfg["work_dir"]) / "ferry_speeds"
    st.save(sdir, s)
    q = rq.RunQueue(tmp_path / "queue.json")
    jobs = st.enqueue(sdir, s, q)
    return cfg, s, sdir, q, jobs


def test_the_study_report_puts_the_designs_side_by_side(tmp_path):
    _cfg0, s, sdir, q, jobs = _study(tmp_path)
    for j, R, sc in ((jobs[0], 10.0, 1.0), (jobs[1], 14.0, 2.0)):
        q.start(j["id"])
        q.finish(j["id"], rq.DONE)
        _finish(Path(j["work_dir"]), j["cfg"], R=R)
        _surfaces(Path(j["work_dir"]), sc)
    out = study_report.build(sdir, s, queue=q, plotlyjs="cdn")
    html = Path(out["html"]).read_text(encoding="utf-8")
    assert "window.HR_COMPARE" in html and "plotly_relayout" in html and "design_report.pdf" in html
    cmp = json.loads(html.split("window.HR_COMPARE = ", 1)[1].split(";\n", 1)[0])
    assert [d["n"] for d in cmp["designs"]] == [1, 2]                        # the design that has not run has no 3-D surfaces
    assert cmp["cp"][0] == pytest.approx(-cmp["cp"][1]) and cmp["cp"][1] > 0.6       # one scale for all: the larger field decides
    assert len(cmp["designs"][0]["hull"]["x"]) == 16                        # the half hull mirrored (8 points each side)
    assert Path(out["pdf"]).is_file() and Path(out["pdf"]).read_bytes()[:4] == b"%PDF"
    from pptx import Presentation

    prs = Presentation(out["pptx"])
    titles = [next((sh.text_frame.text for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text), "") for sl in prs.slides]
    assert len(prs.slides) == 6 and any("Design 2" in t for t in titles)       # title, table, curves, one per design
    assert Path(out["csv"]).is_file() and Path(out["png"]).is_file()


class _Proc:
    """A process of the pipeline: it ends with ``code`` after ``after`` polls."""
    started = []

    def __init__(self, cmd, code, after=2):
        self.cmd, self.code, self.after, self.pid = cmd, code, after, 4242
        _Proc.started.append(self)

    def poll(self):
        self.after -= 1
        return self.code if self.after < 0 else None


def test_designs_run_at_once_with_the_cores_shared_out(tmp_path, monkeypatch):
    _cfg0, s, sdir, q, jobs = _study(tmp_path)
    for j in jobs:
        j["cfg"]["solver"]["processor_count"] = 8
        j["cfg"]["mesh"]["processor_count"] = 6
    q.save()
    codes = iter([0, 1, 3])
    _Proc.started = []

    def popen(cmd, **kw):
        assert kw["cwd"] == str(parallel.ROOT) and kw["env"]["PYTHONIOENCODING"] == "utf-8"
        return _Proc(cmd, next(codes))
    pool = parallel.Pool(q, n=2, log=lambda *a: None, popen=popen)
    pool.add([j["id"] for j in jobs])
    assert pool.poll() and len(pool.running) == 2 and len(pool.waiting) == 1            # two at a time
    c1 = yaml.safe_load((Path(jobs[0]["work_dir"]) / "job_config.yaml").read_text(encoding="utf-8"))
    assert c1["solver"]["processor_count"] == 4 and c1["mesh"]["processor_count"] == 3 and c1["work_dir"] == jobs[0]["work_dir"]
    assert _Proc.started[0].cmd[-3:] == ["--stages", ",".join(jobs[0]["stages"]), "--quiet-progress"]
    assert q.get(jobs[0]["id"])["state"] == rq.RUNNING
    for _ in range(12):
        if not pool.poll():
            break
    assert [q.get(j["id"])["state"] for j in jobs] == [rq.DONE, rq.FAILED, rq.STOPPED]
    assert len(_Proc.started) == 3


def test_a_stop_reaches_every_design_running_at_once(tmp_path, monkeypatch):
    _cfg0, s, sdir, q, jobs = _study(tmp_path)
    pool = parallel.Pool(q, n=3, log=lambda *a: None, popen=lambda cmd, **kw: _Proc(cmd, 0, after=10 ** 6))
    pool.add([j["id"] for j in jobs])
    pool.poll()
    assert pool.request_stop("save") == 3
    for j in jobs:
        assert (Path(j["work_dir"]) / pipe.STOP_FILE).read_text(encoding="utf-8") == "save"
    # the command line reads the request between its blocks; an earlier run's request is removed when a run starts
    poll = pipe.file_stop(Path(jobs[0]["work_dir"]))
    assert poll() == "save"
    (Path(jobs[0]["work_dir"]) / pipe.STOP_FILE).write_text("please", encoding="utf-8")
    assert poll() == "stage" and pipe.file_stop(tmp_path)() is None
    # a design stopped with its state kept ends normally: it is recorded as stopped
    for j in jobs:
        (Path(j["work_dir"]) / "pipeline_state.json").write_text(json.dumps({"stopped_by_user": "save"}), encoding="utf-8")
        pool.running[j["id"]]["proc"].after = 0
    pool.poll()
    pool.poll()
    assert [q.get(j["id"])["state"] for j in jobs] == [rq.STOPPED] * 3 and not pool.running
    # Terminate: the process trees are ended
    killed = []
    monkeypatch.setattr(parallel, "_kill_tree", lambda p: (killed.append(p), setattr(p, "after", 0)))
    for j in jobs:
        q.requeue(j["id"])
    pool2 = parallel.Pool(q, n=3, log=lambda *a: None, popen=lambda cmd, **kw: _Proc(cmd, 1, after=10 ** 6))
    pool2.add([j["id"] for j in jobs])
    pool2.poll()
    assert pool2.stop() == 3 and len(killed) == 3 and [q.get(j["id"])["state"] for j in jobs] == [rq.STOPPED] * 3


def test_the_studies_page_runs_designs_at_once_and_writes_the_study_report(tmp_path):
    pytest.importorskip("qtpy.QtWidgets")
    from test_gui_feedback import _project

    from hullres_gui.panels_study import StudiesPanel

    root = Path(__file__).resolve().parents[1]
    prj, _msgs = _project(tmp_path)
    prj.load_hull(str(root / "examples" / "transom" / "transom_half.stl"))
    page = StudiesPanel(prj)
    page.open_files = False
    q = rq.RunQueue(tmp_path / "queue.json")
    page.queue_getter = lambda: q
    page.work_getter = lambda: tmp_path / "runs" / "ferry"
    page.cfg_getter = lambda: pipe.resolve_config_paths(prj.to_cfg(), prj.base_dir)
    page.name.setText("Speeds")
    page.speeds.setText("1.0, 1.2")
    d = page.make()
    page.refresh(select=d)
    asked, queued = [], []
    page.requestParallel.connect(lambda ids, n: asked.append((list(ids), n)))
    page.requestRun.connect(lambda: queued.append(True))
    page.at_once.setValue(2)
    page._run()
    assert asked and asked[0][1] == 2 and len(asked[0][0]) == 2 and not queued
    out = page.build_report()
    assert Path(out["html"]).is_file() and "study_report.html" in page.out_lab.text()
