from mpi4py import MPI

import basix
import dolfinx
import numpy as np
import pytest

import cardiac_geometries
import cardiac_geometries.geometry


def test_save_load_mesh_only(tmp_path):
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)

    geo = cardiac_geometries.geometry.Geometry(mesh=mesh)

    folder = comm.bcast(tmp_path, root=0)
    path = folder / "geo.bp"
    geo.save(path)
    geo2 = cardiac_geometries.geometry.Geometry.from_file(comm, path)

    # Just assert that they have the same number of cells
    assert geo2.mesh.topology.index_map(3).size_global == geo.mesh.topology.index_map(3).size_global


def test_save_load_mesh_and_tags(tmp_path):
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    # Create some artificial tags
    facet_tags = dolfinx.mesh.meshtags(
        mesh,
        mesh.topology.dim - 1,
        np.array([0, 1, 2, 3], dtype=np.int32),
        1,
    )
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    geo = cardiac_geometries.geometry.Geometry(mesh=mesh, ffun=facet_tags)

    folder = comm.bcast(tmp_path, root=0)
    path = folder / "geo.bp"
    geo.save(path)
    geo2 = cardiac_geometries.geometry.Geometry.from_file(comm, path)

    # Just assert that they have the same number of cells
    assert geo2.mesh.topology.index_map(3).size_global == geo.mesh.topology.index_map(3).size_global
    # A bit hard to compare in parallel, so just check that the ffun is not None
    assert geo.ffun is not None
    assert geo2.ffun is not None


@pytest.mark.xfail(reason="Bug in adios2")
def test_save_load_mesh_and_function(tmp_path):
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    # Create and arbitrary function

    V = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.element(
            family="Lagrange",
            cell=mesh.ufl_cell().cellname(),
            degree=1,
            discontinuous=False,
            shape=(3,),
        ),
    )
    f = dolfinx.fem.Function(V)
    f.interpolate(lambda x: x)
    geo = cardiac_geometries.geometry.Geometry(mesh=mesh, f0=f, markers={"ENDO": [1, 2]})

    folder = comm.bcast(tmp_path, root=0)
    path = folder / "geo.bp"
    geo.save(path)
    geo2 = cardiac_geometries.geometry.Geometry.from_file(comm, path)
    assert geo2.mesh.topology.index_map(3).size_global == geo.mesh.topology.index_map(3).size_global
    assert geo.f0 is not None
    assert geo2.f0 is not None


def test_load_from_folder_mesh_only(tmp_path):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    mesh.name = "Mesh"
    with dolfinx.io.XDMFFile(comm, folder / "mesh.xdmf", "w") as file:
        file.write_mesh(mesh)

    geo = cardiac_geometries.geometry.Geometry.from_folder(comm, folder)
    assert geo.mesh.topology.index_map(3).size_global == mesh.topology.index_map(3).size_global


def test_load_from_folder_mesh_and_tags(tmp_path):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    mesh.name = "Mesh"
    # Create some artificial tags
    facet_tags = dolfinx.mesh.meshtags(
        mesh,
        mesh.topology.dim - 1,
        np.array([0, 1, 2, 3], dtype=np.int32),
        1,
    )
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    facet_tags.name = "Facet tags"

    with dolfinx.io.XDMFFile(comm, folder / "mesh.xdmf", "w") as file:
        file.write_mesh(mesh)
        file.write_meshtags(
            facet_tags,
            mesh.geometry,
            geometry_xpath=f"/Xdmf/Domain/Grid[@Name='{mesh.name}']/Geometry",
        )

    geo = cardiac_geometries.geometry.Geometry.from_folder(comm, folder)
    assert geo.mesh.topology.index_map(3).size_global == mesh.topology.index_map(3).size_global
    assert geo.ffun is not None


def test_load_from_folder_mesh_and_function(tmp_path):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    mesh.name = "Mesh"

    # Create and arbitrary function
    V = dolfinx.fem.functionspace(
        mesh,
        basix.ufl.element(
            family="Lagrange",
            cell=mesh.basix_cell(),
            degree=1,
            discontinuous=False,
            shape=(3,),
        ),
    )
    f = dolfinx.fem.Function(V)
    f.interpolate(lambda x: x)
    f.name = "f0"

    cardiac_geometries.geometry.save_geometry(
        path=folder / "geometry.bp",
        mesh=mesh,
        f0=f,
    )

    geo = cardiac_geometries.geometry.Geometry.from_folder(comm, folder)
    assert geo.mesh.topology.index_map(3).size_global == mesh.topology.index_map(3).size_global
    assert geo.f0 is not None


@pytest.mark.parametrize(
    "backend, suffix", [("adios2", ".bp"), ("h5py", ".h5")], ids=["adios2", "h5py"]
)
def test_save_load_backend(tmp_path, backend, suffix):
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    facet_tags = dolfinx.mesh.meshtags(
        mesh,
        mesh.topology.dim - 1,
        np.array([0, 1, 2, 3], dtype=np.int32),
        1,
    )
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    f0 = dolfinx.fem.Function(V, name="f0")
    f0.interpolate(lambda x: x)
    geo = cardiac_geometries.geometry.Geometry(
        mesh=mesh, ffun=facet_tags, f0=f0, markers={"ENDO": (1, 2)}
    )

    folder = comm.bcast(tmp_path, root=0)
    geo.save_folder(folder, backend=backend)
    path = folder / f"geometry{suffix}"
    assert path.exists()
    assert cardiac_geometries.geometry.infer_io_backend(path) == backend

    for geo2 in (
        cardiac_geometries.geometry.Geometry.from_folder(comm, folder),
        cardiac_geometries.geometry.Geometry.from_file(comm, path),
    ):
        assert (
            geo2.mesh.topology.index_map(3).size_global
            == geo.mesh.topology.index_map(3).size_global
        )
        assert geo2.ffun is not None
        assert geo2.markers == {"ENDO": [1, 2]}
        assert geo2.f0 is not None
        integral = dolfinx.fem.assemble_scalar(dolfinx.fem.form(geo2.f0[0] * geo2.dx))
        assert np.isclose(comm.allreduce(integral, op=MPI.SUM), 0.5)


def test_save_folder_keeps_checkpoint_of_other_backend(tmp_path):
    """A format-1 file needs no JSON files beside it, so the file of the other backend no longer
    has to go; a folder that holds both is read from geometry.h5."""
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    geo = cardiac_geometries.geometry.Geometry(mesh=mesh)
    folder = comm.bcast(tmp_path, root=0)

    with pytest.warns(DeprecationWarning):
        geo.save_folder(folder, backend="adios2")
    assert (folder / "geometry.bp").exists()
    with pytest.warns(DeprecationWarning):
        geo.save_folder(folder, backend="h5py")
    assert (folder / "geometry.h5").exists()
    assert (folder / "geometry.bp").exists()
    assert cardiac_geometries.geometry.find_geometry_file(folder) == folder / "geometry.h5"


def test_save_mesh_to_xdmf_writes_the_names_read_mesh_reads(tmp_path):
    """Tags made with dolfinx's default name all share it, and the mesh is named "mesh": the
    XDMF file still holds every set of tags, each under the name read_mesh looks for, and the
    objects keep their own names."""
    from cardiac_geometries import utils

    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    ft = dolfinx.mesh.meshtags(mesh, tdim - 1, facets, np.full(len(facets), 40, dtype=np.int32))
    num_cells = mesh.topology.index_map(tdim).size_local
    cells = np.arange(num_cells, dtype=np.int32)
    ct = dolfinx.mesh.meshtags(mesh, tdim, cells, np.ones(num_cells, dtype=np.int32))
    assert ct.name == ft.name

    path = comm.bcast(tmp_path, root=0) / "mesh.xdmf"
    utils.save_mesh_to_xdmf(comm, path, mesh, ct, ft, None, None)
    assert (mesh.name, ct.name, ft.name) == ("mesh", "mesh_tags", "mesh_tags")

    new_mesh, tags = utils.read_mesh(comm, path)

    def count(t, value):
        n_owned = new_mesh.topology.index_map(t.dim).size_local
        return comm.allreduce(int(np.sum(t.values[t.indices < n_owned] == value)), op=MPI.SUM)

    assert count(tags["cfun"], 1) == mesh.topology.index_map(tdim).size_global
    exterior = comm.allreduce(
        int(np.sum(facets < mesh.topology.index_map(tdim - 1).size_local)), op=MPI.SUM
    )
    assert count(tags["ffun"], 40) == exterior


def test_invalid_backend(tmp_path):
    with pytest.raises(ValueError, match="Unsupported io backend"):
        cardiac_geometries.geometry.geometry_path(tmp_path, "xdmf")
