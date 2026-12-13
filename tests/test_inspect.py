"""``geox inspect``: what a geometry file holds."""

import json

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from click.testing import CliRunner
from conftest import make_cube_geometry, write_format0

from cardiac_geometries.cli import app
from cardiac_geometries.convert import convert
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.metadata import FORMAT, write_metadata
from cardiac_geometries.summary import format_summary, summarize

comm = MPI.COMM_WORLD
serial_only = pytest.mark.skipif(comm.size > 1, reason="serial only")


def test_cube_summary(tmp_path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "cube.h5"
    geo = make_cube_geometry(comm)
    geo.info = {"mesh_type": "cube", "nested": {"a": 1}}
    geo.save(path)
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
    assert set(s["fibers"]) == {"f0", "s0", "n0"}
    text = format_summary(s)
    assert "EPI 40: 108" in text
    assert "volume 0.001 cm³" in text
    assert "fibers   f0, s0, n0 on DG0:" in text
    assert "celltype (P1)" in text
    assert "info     mesh_type cube" in text
    assert "nested" not in text


def test_mesh_only():
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    s = summarize(Geometry(mesh, unit="mm"))
    assert s["backend"] is None
    assert s["facets"] == {}
    assert s["fibers"] == {}
    assert s["fields"] == {}
    format_summary(s)
    json.dumps(s)


def test_cli_inspect_json_parses(tmp_path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "cube.h5"
    make_cube_geometry(comm).save(path)
    result = CliRunner().invoke(app, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    expected = json.loads(json.dumps(summarize(Geometry.from_file(comm, path), path), default=str))
    if comm.rank == 0:
        assert json.loads(result.output) == expected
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
    text = format_summary(s)
    for name, tag in (
        ("MITRAL_VALVE", 7),
        ("TRICUSPID_VALVE", 8),
        ("AORTIC_VALVE", 9),
        ("PULMONARY_VALVE", 10),
    ):
        assert f"{name} {tag}: {counts[name]}" in text


def test_higher_format_exits_1(tmp_path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "new.h5"
    make_cube_geometry(comm).save(path)
    write_metadata(path, comm, {"format": FORMAT + 1, "info": {}}, "h5py")
    # rich-click wraps its error box at the terminal's width, which a long path would overrun
    result = CliRunner(env={"COLUMNS": "400"}).invoke(app, ["inspect", str(path)])
    assert result.exit_code == 1
    if comm.rank == 0:
        assert f"format {FORMAT + 1}" in result.output


def test_mesh_tags_field_is_labelled(tmp_path):
    geo = make_cube_geometry(comm)
    tags = geo.ffun
    geo.additional_data["tags"] = tags
    geo.additional_data_info["tags"] = {"description": "some tags"}
    s = summarize(geo)
    assert s["fields"]["tags"]["element"] == "mesh tags"
    assert "mesh tags" in format_summary(s)


@pytest.mark.skipif(comm.size == 1, reason="needs 2 ranks")
def test_a_rank_with_no_cells():
    def everything_to_rank_0(comm_, nparts, graph, *rest):
        return dolfinx.cpp.graph.AdjacencyList_int32(np.zeros(graph.num_nodes, dtype=np.int32))

    if hasattr(dolfinx.mesh, "create_cell_partitioner"):  # dolfinx < 0.12
        part = dolfinx.mesh.create_cell_partitioner(
            everything_to_rank_0, dolfinx.mesh.GhostMode.none, 2
        )
    else:  # dolfinx >= 0.12 takes the graph partitioning function itself
        part = everything_to_rank_0
    mesh = dolfinx.mesh.create_unit_cube(
        comm, 3, 3, 3, ghost_mode=dolfinx.mesh.GhostMode.none, partitioner=part
    )
    if comm.rank > 0:
        assert mesh.topology.index_map(3).size_local == 0
        assert mesh.topology.index_map(0).size_local == 0
    s = summarize(make_cube_geometry(comm, mesh=mesh))
    assert s["problems"] == []
    assert s["cells"] == {"Wall": {"tag": 1, "count": 162}}
    assert s["facets"] == {"EPI": {"tag": 40, "count": 108}}
    assert s["exterior_facets"] == 108
    assert s["untagged_exterior_facets"] == 0
    assert s["fields"]["celltype"]["counts"] == {"endo": 22, "epi": 21, "mid": 21}
    assert s["fields"]["activation_time"]["min"] == 130.0
    assert s["fields"]["activation_time"]["max"] == 140.0
    assert set(s["fibers"]) == {"f0", "s0", "n0"}
    assert s["fibers"]["f0"]["max_norm_error"] < 1e-12
    assert s["mesh"]["cells"] == 162
    assert s["mesh"]["vertices"] == 64
    assert abs(s["mesh"]["volume"] - 1) < 1e-12
    assert s["mesh"]["bounds"] == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


def test_cli_inspect_accepts_an_adios2_directory(tmp_path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "cube.bp"
    make_cube_geometry(comm, fibers=False, fields=False).save(path)
    assert path.is_dir()
    r = CliRunner().invoke(app, ["inspect", str(path)])
    assert r.exit_code == 0, r.output
    assert comm.rank != 0 or "backend adios2" in r.output
