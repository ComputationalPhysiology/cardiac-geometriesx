"""Uniform refinement of hexahedral meshes (:mod:`cardiac_geometries.hexrefine`): each hex into
8, with the cell and facet tags carried, on any number of ranks."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.hexrefine import refine_hexahedra
from cardiac_geometries.refine import refine_geometry

comm = MPI.COMM_WORLD
HEX = {"cell_type": "hexahedron"}


def _cube(n: int = 2):
    mesh = dolfinx.mesh.create_box(
        comm, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], [n, n, n], dolfinx.mesh.CellType.hexahedron
    )
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    found_facets: list[np.ndarray] = []
    found_values: list[np.ndarray] = []
    for tag, (axis, value) in enumerate(
        [(0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0), (2, 0.0), (2, 1.0)], start=1
    ):
        found = dolfinx.mesh.locate_entities_boundary(
            mesh, tdim - 1, lambda x, a=axis, v=value: np.isclose(x[a], v)
        )
        found_facets.append(found)
        found_values.append(np.full_like(found, tag))
    facets, values = np.hstack(found_facets), np.hstack(found_values)
    order = np.argsort(facets)
    ffun = dolfinx.mesh.meshtags(mesh, tdim - 1, facets[order], values[order])
    ffun.name = "Facet tags"
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, cells)
    cfun = dolfinx.mesh.meshtags(
        mesh, tdim, cells, np.where(mid[:, 0] < 0.5, 1, 2).astype(np.int32)
    )
    cfun.name = "Cell tags"
    return mesh, cfun, ffun


def _global_count(tags, value) -> int:
    n = tags.topology.index_map(tags.dim).size_local
    return comm.allreduce(int(np.sum((tags.values == value) & (tags.indices < n))))


def _area(mesh, ffun, tag) -> float:
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=ffun)
    form = dolfinx.fem.form(dolfinx.fem.Constant(mesh, 1.0) * ds(tag))
    return comm.allreduce(dolfinx.fem.assemble_scalar(form))


def _volume(mesh, cfun=None, tag=None) -> float:
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=cfun)
    measure = dx if tag is None else dx(tag)
    form = dolfinx.fem.form(dolfinx.fem.Constant(mesh, 1.0) * measure)
    return comm.allreduce(dolfinx.fem.assemble_scalar(form))


def test_refine_unit_cube():
    mesh, cfun, ffun = _cube()
    new, (new_cfun, new_ffun) = refine_hexahedra(mesh, [cfun, ffun])
    assert new.topology.cell_name() == "hexahedron"
    assert new.topology.index_map(3).size_global == 64
    assert new_ffun.dim == 2 and new_ffun.name == "Facet tags"
    assert new_cfun.dim == 3 and new_cfun.name == "Cell tags"
    for tag in range(1, 7):
        assert _global_count(new_ffun, tag) == 4 * _global_count(ffun, tag) == 16
        assert abs(_area(new, new_ffun, tag) - _area(mesh, ffun, tag)) < 1e-12
    assert _global_count(new_ffun, 0) == 0


def test_refine_cell_tags():
    mesh, cfun, ffun = _cube()
    new, (new_cfun,) = refine_hexahedra(mesh, [cfun])
    for tag in (1, 2):
        assert _global_count(new_cfun, tag) == 8 * _global_count(cfun, tag)
        assert abs(_volume(new, new_cfun, tag) - _volume(mesh, cfun, tag)) < 1e-12


def test_refine_twice_is_consistent():
    mesh, cfun, ffun = _cube(1)
    new, (new_ffun,) = refine_hexahedra(mesh, [ffun])
    newer, (newer_ffun,) = refine_hexahedra(new, [new_ffun])
    assert newer.topology.index_map(3).size_global == 64
    assert _global_count(newer_ffun, 1) == 16


def test_refine_rejects_tets():
    mesh = dolfinx.mesh.create_unit_cube(comm, 1, 1, 1)
    with pytest.raises(ValueError, match="hexahedra"):
        refine_hexahedra(mesh, [])


@pytest.fixture(scope="module")
def lv(tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("lv-hex"), root=0)
    return cgmesh.lv_ellipsoid(path, create_fibers=True, comm=comm, **HEX)


def test_refine_volume_preserved(lv):
    new, (new_cfun, new_ffun) = refine_hexahedra(lv.mesh, [lv.cfun, lv.ffun])
    assert new.topology.index_map(3).size_global == 8 * lv.mesh.topology.index_map(3).size_global
    assert abs(_volume(new) - _volume(lv.mesh)) < 1e-10 * _volume(lv.mesh)
    for name, (tag, dim) in lv.markers.items():
        if dim == 2:
            parent = _area(lv.mesh, lv.ffun, tag)
            assert abs(_area(new, new_ffun, tag) - parent) < 1e-10 * max(parent, 1.0), name


def test_refine_geometry_hex_fields(lv):
    mesh = lv.mesh
    V = dolfinx.fem.functionspace(mesh, ("P", 1))
    u = dolfinx.fem.Function(V, name="x")
    u.interpolate(lambda x: x[0])
    W = dolfinx.fem.functionspace(mesh, ("DG", 0))
    c = dolfinx.fem.Function(W, name="parent")
    im = mesh.topology.index_map(3)
    c.x.array[: im.size_local] = np.arange(im.size_local) + im.local_range[0]
    c.x.scatter_forward()
    geo = Geometry(
        mesh=mesh,
        markers=lv.markers,
        cfun=lv.cfun,
        ffun=lv.ffun,
        unit="mm",
        info=dict(lv.info),
        additional_data={"x": u, "parent": c},
        additional_data_info={"x": {"unit": "mm"}, "parent": {"description": "parent cell"}},
    )
    new = refine_geometry(geo, 1)
    assert new.mesh.topology.cell_name() == "hexahedron"
    x = new.additional_data["x"]
    coords = x.function_space.tabulate_dof_coordinates()[:, 0]
    np.testing.assert_allclose(x.x.array, coords, atol=1e-10)
    # every child cell carries its parent's value: the parent's midpoint lies in the child's
    # parent, so evaluating the old field at the new cell midpoints gives the same values
    parent = new.additional_data["parent"]
    n = new.mesh.topology.index_map(3).size_local
    values = parent.x.array[parent.function_space.dofmap.list[:n, 0]]
    assert np.allclose(values, np.round(values))
    counts = np.bincount(np.concatenate(comm.allgather(values.astype(np.int64))))
    assert set(counts[counts > 0].tolist()) == {8}
    assert new.info["mesh_refinement"]["levels"] == 1


def test_refine_hex_degree_2_raises(tmp_path):
    path = comm.bcast(tmp_path, root=0)
    geo = cgmesh.lv_ellipsoid(path, order=2, comm=comm, **HEX)
    with pytest.raises(ValueError, match="cannot refine a mesh of degree 2"):
        refine_geometry(geo, 1)
    with pytest.raises(ValueError, match="cannot refine a mesh of degree 2"):
        geo.refine()
    with pytest.raises(ValueError, match="degree"):
        refine_hexahedra(geo.mesh, [])


def test_geometry_refine_hex_fibers(lv):
    new = lv.refine()
    assert new.mesh.topology.cell_name() == "hexahedron"
    assert new.mesh.topology.index_map(3).size_global == (
        8 * lv.mesh.topology.index_map(3).size_global
    )
    values = new.f0.x.array.reshape(-1, 3)
    assert comm.allreduce(
        bool(np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6)), op=MPI.LAND
    )


def test_refine_command_hex(lv, tmp_path):
    from click.testing import CliRunner

    from cardiac_geometries.cli import app

    folder = comm.bcast(tmp_path, root=0)
    source = folder / "lv.h5"
    lv.save(source)
    out = folder / "fine.h5"
    res = CliRunner().invoke(app, ["refine", str(source), str(out), "--levels", "1"])
    assert res.exit_code == 0, res.output
    new = Geometry.from_file(comm, out)
    assert new.mesh.topology.cell_name() == "hexahedron"
