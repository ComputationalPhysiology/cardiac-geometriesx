"""``geox inspect``: what a geometry file holds."""

import json

from mpi4py import MPI

import dolfinx
import pytest
from click.testing import CliRunner
from conftest import make_cube_geometry, write_format0

from cardiac_geometries.cli import app
from cardiac_geometries.convert import convert
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.summary import format_summary, summarize

comm = MPI.COMM_WORLD
serial_only = pytest.mark.skipif(comm.size > 1, reason="serial only")


def test_cube_summary(tmp_path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "cube.h5"
    make_cube_geometry(comm).save(path)
    s = summarize(Geometry.from_file(comm, path), path)
    assert s["cells"] == {"Wall": {"tag": 1, "count": 162}}
    assert s["facets"] == {"EPI": {"tag": 40, "count": 108}}
    assert s["mesh"]["vertices"] == 64
    assert s["mesh"]["cells"] == 162
    assert abs(s["mesh"]["volume"] - 1) < 1e-12
    assert s["fields"]["celltype"]["counts"] == {"endo": 22, "epi": 21, "mid": 21}
    assert s["backend"] == "h5py"
    assert s["format"] == 1
    assert s["problems"] == []
    assert s["exterior_facets"] == 108
    assert s["untagged_exterior_facets"] == 0
    assert set(s["fibres"]) == {"f0", "s0", "n0"}
    text = format_summary(s)
    assert "EPI 40: 108" in text
    assert "cm³" in text


def test_mesh_only():
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    from cardiac_geometries.geometry import Geometry as G

    s = summarize(G(mesh, unit="mm"))
    assert s["backend"] is None
    assert s["facets"] == {}
    assert s["fibres"] == {}
    assert s["fields"] == {}
    format_summary(s)
    json.dumps(s)


def test_cli_inspect_json_parses(tmp_path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "cube.h5"
    make_cube_geometry(comm).save(path)
    result = CliRunner().invoke(app, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    if comm.rank == 0:
        assert json.loads(result.output)["mesh"]["vertices"] == 64
    result = CliRunner().invoke(app, ["inspect", str(path)])
    assert result.exit_code == 0
    if comm.rank == 0:
        assert "format 1" in result.output


def test_format0_file(tmp_path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "old.h5"
    write_format0(path, make_cube_geometry(comm, fields=False))
    s = summarize(Geometry.from_file(comm, path), path)
    assert s["format"] == 0
    assert "C1" in {p["code"] for p in s["problems"]}


@serial_only
def test_rodero_like_valve_counts(rodero_like, tmp_path):
    folder, mapping = rodero_like
    convert(folder, tmp_path / "r.h5", mapping)
    geo = Geometry.from_file(comm, tmp_path / "r.h5")
    s = summarize(geo, tmp_path / "r.h5")
    counts = {n: c["count"] for n, c in s["cells"].items()}
    for name, tag in (
        ("MITRAL_VALVE", 7),
        ("TRICUSPID_VALVE", 8),
        ("AORTIC_VALVE", 9),
        ("PULMONARY_VALVE", 10),
    ):
        assert s["cells"][name]["tag"] == tag
        assert counts[name] == int((geo.cfun.values == tag).sum())
    print(format_summary(s))
