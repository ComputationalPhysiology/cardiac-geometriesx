"""Electrodes in the geometry file, the reader of ``[electrodes]``, and what shows them."""

import json

from mpi4py import MPI

import numpy as np
import pytest
from conftest import make_cube_geometry

from cardiac_geometries.convert import convert
from cardiac_geometries.electrodes import ELECTRODE_KEYS, read_electrodes
from cardiac_geometries.export import export
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.metadata import read_metadata
from cardiac_geometries.summary import format_summary, summarize

comm = MPI.COMM_WORLD
serial_only = pytest.mark.skipif(comm.size > 1, reason="convert and export are serial only")

ELECTRODES = {"V1": [0.1, 0.2, 0.3], "LA": [-1.0, 0.0, 2.5]}


@pytest.mark.parametrize(
    "backend, suffix", [("h5py", ".h5"), ("adios2", ".bp")], ids=["h5py", "adios2"]
)
def test_electrodes_round_trip(tmp_path, backend, suffix):
    folder = comm.bcast(tmp_path, root=0)
    # adios2 cannot read back a field named with "_time", which the cube's activation_time is
    with_electrodes = make_cube_geometry(comm, fields=False)
    with_electrodes.electrodes = dict(ELECTRODES)
    with_electrodes.save(folder / f"with{suffix}")
    assert Geometry.from_file(comm, folder / f"with{suffix}").electrodes == ELECTRODES

    make_cube_geometry(comm, fields=False).save(folder / f"without{suffix}")
    assert Geometry.from_file(comm, folder / f"without{suffix}").electrodes == {}
    document = read_metadata(folder / f"without{suffix}", comm, backend)
    assert document is not None and "electrodes" not in document


def test_electrode_keys():
    assert ELECTRODE_KEYS == ("file", "names", "unit", "positions")


def test_read_electrodes_header_less_in_cm_into_mm(tmp_path):
    (tmp_path / "e.csv").write_text("1.0,2.0,3.0\n-1.5,0.0,4.25\n")
    spec = {"file": "e.csv", "names": ["LA", "RA"], "unit": "cm"}
    result = read_electrodes(spec, tmp_path, "mm")
    assert result == {
        "LA": pytest.approx([10.0, 20.0, 30.0], rel=1e-15),
        "RA": pytest.approx([-15.0, 0.0, 42.5], rel=1e-15),
    }
    assert list(result) == ["LA", "RA"]


def test_read_electrodes_with_a_header(tmp_path):
    (tmp_path / "e.csv").write_text("name,x,y,z\nV1,1,2,3\n")
    assert read_electrodes({"file": "e.csv"}, tmp_path, "mm") == {"V1": [1.0, 2.0, 3.0]}


def test_read_electrodes_inline_positions(tmp_path):
    spec = {"positions": {"V1": [1, 2, 3]}, "unit": "m"}
    assert read_electrodes(spec, tmp_path, "mm") == {
        "V1": pytest.approx([1000.0, 2000.0, 3000.0], rel=1e-15)
    }


def _csv(text):
    def write(folder):
        (folder / "e.csv").write_text(text)

    return write


REFUSALS = {
    "unknown key": ({"positions": {"V1": [1, 2, 3]}, "colour": "red"}, None, "colour"),
    "both": ({"file": "e.csv", "positions": {"V1": [1, 2, 3]}}, "name,x,y,z\n", "exactly one"),
    "neither": ({"unit": "mm"}, None, "exactly one"),
    "names with positions": ({"positions": {"V1": [1, 2, 3]}, "names": ["V1"]}, None, "names"),
    "no names": ({"file": "e.csv"}, "1,2,3\n", "no header"),
    "names length": ({"file": "e.csv", "names": ["A"]}, "1,2,3\n4,5,6\n", "1 names"),
    "bad header": ({"file": "e.csv"}, "id,x,y,z\nV1,1,2,3\n", "header"),
    "short row": ({"file": "e.csv"}, "name,x,y,z\nV1,1,2\n", "V1"),
    "not a number": ({"file": "e.csv"}, "name,x,y,z\nV1,1,2,abc\n", "V1"),
    "not finite": ({"positions": {"V1": [1, float("nan"), 3]}}, None, "V1"),
    "bad position": ({"positions": {"V1": [1, 2]}}, None, "V1"),
    "duplicate": ({"file": "e.csv"}, "name,x,y,z\nV1,1,2,3\nV1,4,5,6\n", "'V1' appears twice"),
    "unit": ({"positions": {"V1": [1, 2, 3]}, "unit": "km"}, None, "'km'"),
}


@pytest.mark.parametrize("case", list(REFUSALS), ids=list(REFUSALS))
def test_read_electrodes_refusals(tmp_path, case):
    spec, text, match = REFUSALS[case]
    if text is not None:
        (tmp_path / "e.csv").write_text(text)
    with pytest.raises(ValueError, match=match):
        read_electrodes(spec, tmp_path, "mm")


@serial_only
def test_convert_reads_electrodes(tmp_path):
    make_cube_geometry(comm, unit="mm").save(tmp_path / "source.h5")
    (tmp_path / "e.csv").write_text("1.0,2.0,3.0\n-1.5,0.0,4.25\n")
    mapping = {
        "unit": "mm",
        "electrodes": {"file": "e.csv", "names": ["LA", "RA"], "unit": "cm"},
    }
    convert(tmp_path / "source.h5", tmp_path / "out.h5", mapping)
    result = Geometry.from_file(comm, tmp_path / "out.h5")
    assert result.electrodes == {
        "LA": pytest.approx([10.0, 20.0, 30.0], rel=1e-15),
        "RA": pytest.approx([-15.0, 0.0, 42.5], rel=1e-15),
    }
    # without [electrodes], the source's are kept
    convert(tmp_path / "out.h5", tmp_path / "again.h5", {})
    assert Geometry.from_file(comm, tmp_path / "again.h5").electrodes == result.electrodes


def test_inspect_shows_electrodes():
    geo = make_cube_geometry(comm)
    geo.electrodes = dict(ELECTRODES)
    s = summarize(geo)
    assert s["electrodes"] == ELECTRODES
    line = [x for x in format_summary(s).splitlines() if x.startswith("electrodes")]
    assert len(line) == 1 and line[0].index("V1") < line[0].index("LA")

    s = summarize(make_cube_geometry(comm))
    assert s["electrodes"] == {}
    assert not any(x.startswith("electrodes") for x in format_summary(s).splitlines())


@serial_only
def test_export_writes_electrodes(tmp_path):
    pv = pytest.importorskip("pyvista")
    geo = make_cube_geometry(comm)
    geo.electrodes = dict(ELECTRODES)
    files = export(geo, tmp_path / "viz")
    assert {"electrodes.vtu", "electrodes.json"} <= {f.name for f in files}
    grid = pv.read(str(tmp_path / "viz" / "electrodes.vtu"))
    assert grid.n_points == 2
    assert list(grid.point_data["electrode"]) == [0, 1]
    assert np.allclose(grid.points, np.array(list(ELECTRODES.values())))
    assert json.loads((tmp_path / "viz" / "electrodes.json").read_text()) == ELECTRODES
