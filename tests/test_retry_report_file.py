"""18 November, live (the cruiser-stern hull at time-scale factor 0.1): the retry went back to iteration 60 and the solve
recovered, but Fluent does not write over an existing report file: after the state was read back it started
coefficients_61.out on its own, and the post stage read coefficients.out, which ends in the blow-up (-2064 N at
iteration 100).  The rows after a retry now go to coefficients_from_<n>.out and are merged into the report file."""
from pathlib import Path

import pytest

from hullres import solver_pyfluent as sol
from hullres.post_pyfluent import parse_report_file, report_history
from test_divergence_retry import CFG, _blows_up_at_01, _fake_fluent, _manifest

HEAD = ['"coefficients-rfile"', '"Iteration" "cd_drag etc.."', '("Iteration" "cd_drag" "rt_drag_force")']


def _writes_report_files(solver, st, main: Path, honour_name=True):
    """Fluent's report file as seen live: rows go to the file the definition names; after a state is read back the
    writer starts again, and a file that exists already is not written over (``<stem>_<next iteration>.out``)."""
    rfdef = solver.settings.solution.monitor.report_files["coefficients-rfile"]
    rfdef.file_name = str(main)
    st["writer"], st["files"] = None, []
    read, it0 = solver.settings.file.read_data.side_effect, solver.settings.solution.run_calculation.iterate.side_effect

    def read_data(file_name=None):
        read(file_name=file_name)
        st["writer"] = None

    def iterate(iter_count):
        if st["writer"] is None:
            p = Path(str(rfdef.file_name)) if honour_name else main
            if p.exists():
                p = p.with_name(f"{p.stem}_{st['it'] + 1}.out")
            st["writer"] = p
            st["files"].append(p.name)
            p.write_text("\n".join(HEAD) + "\n" + (f"{st['it']} {4.9e-3:.6e} {8.0:.4f}\n" if st["it"] else ""), encoding="utf-8")
        start = st["it"]
        it0(iter_count)
        with open(st["writer"], "a", encoding="utf-8") as fh:
            for it in range(start + 1, st["it"] + 1):
                r = _blows_up_at_01(it, solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method.time_step_size_scale_factor())
                cd = 4.9e-3 if r < 1 else -0.05 * r
                fh.write(f"{it} {cd:.6e} {cd * 1700:.4f}\n")
    solver.settings.file.read_data.side_effect = read_data
    solver.settings.solution.run_calculation.iterate.side_effect = iterate


@pytest.mark.parametrize("honour_name", [True, False])
def test_the_history_after_a_retry_is_in_the_report_file(tmp_path, honour_name):
    out = tmp_path / "s"
    out.mkdir()
    main = out / "coefficients.out"
    solver, st, tsm = _fake_fluent(_blows_up_at_01)
    _writes_report_files(solver, st, main, honour_name)
    man = dict(_manifest(solver), report_file=str(main))
    m = sol.run_case(CFG, man, out)
    assert st["reads"] == [60] and m["iterations_run"] == 200
    # without the fix the post stage would read this file to iteration 100 only, with the blow-up at its end
    assert st["files"][0] == "coefficients.out" and st["files"][1] == ("coefficients_from_60.out" if honour_name else "coefficients_61.out")
    h = parse_report_file(main)
    assert list(h["iteration"]) == list(range(1, 201))                        # 1..59 kept, 60..200 from after the retry
    assert h["cd_drag"].min() > 0 and h["rt_drag_force"][-1] == pytest.approx(4.9e-3 * 1700, rel=1e-3)
    assert any("merged into coefficients.out" in ln for ln in m["log"])
    assert list(report_history(main)["iteration"]) == list(range(1, 201))
    # merging again (a later phase in the same session) changes nothing
    before = main.read_text(encoding="utf-8")
    assert sol.merge_retry_parts(m) > 0 and main.read_text(encoding="utf-8") == before


def test_a_sweep_speed_does_not_take_another_speeds_part(tmp_path):
    a, b = tmp_path / "a.out", tmp_path / "b.out"
    a.write_text("\n".join(HEAD + ["1 1.0 1.0", "2 1.0 1.0"]) + "\n", encoding="utf-8")
    pa = tmp_path / "a_from_2.out"                       # a retry goes back to a kept state after the first iteration
    pa.write_text("\n".join(HEAD + ["2 2.0 2.0", "3 2.0 2.0"]) + "\n", encoding="utf-8")
    m = {"report_file": str(b), "_report_parts": [{"main": str(a), "part": str(pa), "since": 0.0, "iteration": 2}]}
    assert sol.merge_retry_parts(m) == 0 and not b.exists() and len(parse_report_file(a)["iteration"]) == 2
    m["report_file"] = str(a)
    assert sol.merge_retry_parts(m) == 2 and list(parse_report_file(a)["cd_drag"]) == [1.0, 2.0, 2.0]
