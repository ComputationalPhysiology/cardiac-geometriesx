"""cgx's own steps on hexahedral geometries: saving and reading back, export, inspect, check,
convert, ``geox celltype`` and ``geox fibers``."""

from mpi4py import MPI

import numpy as np
import pytest
from click.testing import CliRunner

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.cli import app
from cardiac_geometries.geometry import Geometry

comm = MPI.COMM_WORLD
HEX = {"cell_type": "hexahedron"}

try:
    import pyvista  # noqa: F401

    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False


def _run(*args):
    return CliRunner(env={"COLUMNS": "400"}).invoke(app, [str(a) for a in args])


def _owned_values(u) -> np.ndarray:
    """All owned values of `u`, on every rank, sorted: independent of the numbering."""
    im = u.function_space.dofmap.index_map
    bs = u.function_space.dofmap.index_map_bs
    values = np.concatenate(comm.allgather(u.x.array[: im.size_local * bs]))
    return np.sort(values)


def _tag_counts(tags) -> dict[int, int]:
    n = tags.topology.index_map(tags.dim).size_local
    owned = tags.values[tags.indices < n]
    local = {int(v): int(np.sum(owned == v)) for v in np.unique(owned)}
    counts: dict[int, int] = {}
    for d in comm.allgather(local):
        for k, v in d.items():
            counts[k] = counts.get(k, 0) + v
    return counts


@pytest.fixture(scope="module", params=["P_1", "Quadrature_2"])
def lv(request, tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("lv-hex"), root=0)
    geo = cgmesh.lv_ellipsoid(path, create_fibers=True, fiber_space=request.param, comm=comm, **HEX)
    return geo, path / "geometry.h5"


@pytest.fixture(scope="module")
def lv_file(tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("lv-hex-p1"), root=0)
    cgmesh.lv_ellipsoid(path, create_fibers=True, comm=comm, **HEX)
    return path / "geometry.h5"


def test_hex_save_load(lv):
    geo, path = lv
    new = Geometry.from_file(comm, path)
    assert new.mesh.topology.cell_name() == "hexahedron"
    assert new.info["cell_type"] == "hexahedron"
    assert {k: tuple(v) for k, v in new.markers.items()} == geo.markers
    assert _tag_counts(new.cfun) == _tag_counts(geo.cfun)
    assert _tag_counts(new.ffun) == _tag_counts(geo.ffun)
    for name in ("f0", "s0", "n0"):
        np.testing.assert_allclose(
            _owned_values(getattr(new, name)), _owned_values(getattr(geo, name)), atol=1e-12
        )


@pytest.mark.skipif(not HAS_PYVISTA, reason="export needs pyvista")
@pytest.mark.skipif(comm.size > 1, reason="export is serial only")
def test_hex_export(lv_file, tmp_path):
    import pyvista as pv

    out = tmp_path / "viz"
    res = _run("export", lv_file, "--outdir", out)
    assert res.exit_code == 0, res.output
    grid = pv.read(out / "volume.vtu")
    assert pv.CellType.HEXAHEDRON in set(grid.celltypes)


def test_hex_summary(lv_file):
    res = _run("inspect", lv_file)
    assert res.exit_code == 0, res.output
    if comm.rank == 0:  # inspect prints on rank 0
        assert "hexahedron" in res.output


def test_hex_check(lv_file):
    res = _run("check", lv_file)
    assert res.exit_code == 0, res.output


@pytest.mark.skipif(comm.size > 1, reason="convert is serial only")
def test_hex_convert(lv_file, tmp_path):
    from cardiac_geometries.convert import convert

    out = tmp_path / "converted.h5"
    convert(lv_file, out, {"unit": "mm"})
    new = Geometry.from_file(comm, out)
    assert new.mesh.topology.cell_name() == "hexahedron"
    assert new.info["source_info"]["cell_type"] == "hexahedron"


def test_hex_celltype(tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("lv-hex-celltype"), root=0)
    cgmesh.lv_ellipsoid(path, create_fibers=False, comm=comm, **HEX)
    file = path / "geometry.h5"
    res = _run("celltype", file)
    assert res.exit_code == 0, res.output
    celltype = Geometry.from_file(comm, file).additional_data["celltype"]
    assert set(np.unique(_owned_values(celltype)).astype(int)) == {0, 1, 2}


def test_hex_fibers_command(tmp_path_factory):
    pytest.importorskip("ldrb")
    path = comm.bcast(tmp_path_factory.mktemp("biv-hex"), root=0)
    cgmesh.biv_ellipsoid(path, create_fibers=False, comm=comm, **HEX)
    file = path / "geometry.h5"
    res = _run("fibers", file)
    assert res.exit_code == 0, res.output
    geo = Geometry.from_file(comm, file)
    assert geo.mesh.topology.cell_name() == "hexahedron"
    values = geo.f0.x.array.reshape(-1, 3)
    assert comm.allreduce(
        bool(np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6)), op=MPI.LAND
    )
