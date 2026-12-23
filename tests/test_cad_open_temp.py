"""18 November, live: a study's two designs at once opened the same STEP file at the same moment.  ansys-geometry-core
zips the file to <temp folder>/<file stem>.zip for the geometry service and deletes the zip afterwards, so the two runs
shared one zip and one deleted it under the other (FileNotFoundError on transom_half.zip): that design failed in the
geometry stage.  Each opening now has a zip folder of its own."""
import tempfile
from pathlib import Path

import pytest

from hullres import geometry_pygeometry as geo

aux = pytest.importorskip("ansys.geometry.core.misc.auxiliary")


class _Modeler:
    """The library's own zipping, as open_file does it; records where the zip went and checks it is there."""

    def __init__(self):
        self.zips = []

    def open_file(self, path):
        z = aux.prepare_file_for_server_upload(Path(path).resolve())
        assert z.exists()
        self.zips.append(z)
        z.unlink()
        return "design"


def test_each_opening_zips_the_file_in_a_folder_of_its_own(tmp_path):
    shared = Path(tempfile.gettempdir()) / "hull_a.zip"          # where the library would put it for every run
    a, b = tmp_path / "one" / "hull_a.step", tmp_path / "two" / "hull_a.step"
    for f in (a, b):
        f.parent.mkdir()
        f.write_text("ISO-10303-21;", encoding="utf-8")
    before = tempfile.tempdir
    m = _Modeler()
    assert geo.open_cad(m, a) == "design" and geo.open_cad(m, b) == "design"
    za, zb = m.zips
    assert za.name == zb.name == "hull_a.zip"                    # the library's name is kept (the design's name with it)
    assert za.parent != zb.parent and shared not in (za, zb)    # but never one zip for two runs
    assert not za.parent.exists() and not zb.parent.exists()      # each folder removed afterwards
    assert tempfile.tempdir == before                            # and the temp folder put back


def test_the_temp_folder_is_put_back_when_the_service_refuses_the_file(tmp_path):
    before = tempfile.tempdir

    class _Refuses:
        def open_file(self, path):
            self.where = tempfile.gettempdir()
            raise RuntimeError("the service could not read the file")

    m = _Refuses()
    with pytest.raises(RuntimeError):
        geo.open_cad(m, tmp_path / "x.step")
    assert tempfile.tempdir == before and not Path(m.where).exists()


def test_every_cad_opening_goes_through_open_cad():
    src = Path(geo.__file__).read_text(encoding="utf-8")
    assert src.count("modeler.open_file(") == 1 and src.count("open_cad(modeler, cad_file)") == 2
