"""0.19.0: the native heap abort (0xC0000374) of the scripted GUI run.  With PyVista 0.49 / VTK 9.6, a surface built
without a copy from a temporary NumPy view of another surface's points, when those points wrap a NumPy array
(``pv.PolyData(np.asarray(other.points))``), damages the heap; the next VTK allocation of that size stops the process.
The GUI driver did exactly that through post_pyfluent._write_vtp.  Every surface the program builds now takes its own
copy (deep=True).  Run in a child process, so a fault fails the test instead of ending the test run."""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("pyvista")

ROOT = Path(__file__).resolve().parents[1]

CHILD = textwrap.dedent('''
    import sys
    import numpy as np
    import pyvista as pv
    from vtkmodules.util import numpy_support as ns
    sys.path.insert(0, sys.argv[1])
    from hullres.post_pyfluent import _write_vtp
    from hullres import wake

    def sweep():                                   # hand out many small blocks: a damaged one stops the process here
        keep = []
        for k in range(3000):
            keep.append(ns.numpy_to_vtk(np.random.default_rng(k).random(1 + (k * 7) % 700), deep=True))
            if len(keep) > 200:
                keep.clear()

    hp = pv.merge([pv.Sphere(center=(i, 0, 0)) for i in range(3)]).copy()
    hp.points = hp.points - np.array([0.1, 0.2, 0.3])          # the points now wrap a NumPy array, as in the GUI
    conn = np.asarray(hp.faces)
    sweep()
    for _ in range(3):
        _write_vtp(__import__("pathlib").Path(sys.argv[2]), np.asarray(hp.points), conn, {"y+": np.ones(hp.n_cells)})
        sweep()
    disk = wake.PropellerDisk(x=0.0, y=0.0, z=0.0, diameter=0.2, hub_diameter=0.04) if hasattr(wake, "PropellerDisk") else None
    if disk is not None:
        wake.disk_polydata(disk)
        sweep()
    print("CLEAN")
''')


def test_a_surface_from_a_view_of_another_surfaces_points_leaves_the_heap_sound(tmp_path):
    r = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), str(tmp_path / "s.vtp")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "CLEAN" in r.stdout, f"exit {r.returncode:#x}: {r.stderr[-1500:]}"
