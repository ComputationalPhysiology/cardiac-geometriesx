import os
import shutil
from pathlib import Path

from mpi4py import MPI

import basix.ufl
import dolfinx
import numpy as np
import pytest
from conftest import (
    CELLTYPE_VALUES,
    activation_time_value,
    celltype_value,
    make_cube_geometry,
    write_format0,
)

import cardiac_geometries as cg
from cardiac_geometries import geometry, metadata, utils
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.metadata import FormatError

BACKENDS = pytest.mark.parametrize(
    "backend, suffix", [("h5py", ".h5"), ("adios2", ".bp")], ids=["h5py", "adios2"]
)

ADIOS2_TIME_NAME = pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason=(
        "io4dolfinx's adios2 backend (backends/adios2/backend.py, read_function) lists a file's "
        "functions by splitting their variable names on '_time', so a function named "
        "activation_time is listed as 'activation' and reading it raises KeyError"
    ),
)
#: For the tests that read ``activation_time`` back
BACKENDS_READING_ACTIVATION_TIME = pytest.mark.parametrize(
    "backend, suffix",
    [("h5py", ".h5"), pytest.param("adios2", ".bp", marks=ADIOS2_TIME_NAME)],
    ids=["h5py", "adios2"],
)

DESCRIPTION = "LAT in µs·1e3, ø"


def owned(u: dolfinx.fem.Function) -> np.ndarray:
    """The values of `u` at the dofs this rank owns, one row per dof."""
    bs = u.function_space.dofmap.index_map_bs
    n = u.function_space.dofmap.index_map.size_local
    return u.x.array[: n * bs].reshape(-1, bs)


def global_sum(u: dolfinx.fem.Function) -> np.ndarray:
    """The sum over every rank of each component of `u` at its owned dofs."""
    return u.function_space.mesh.comm.allreduce(owned(u).sum(axis=0), op=MPI.SUM)


def num_owned_tagged(geo: Geometry, tags: dolfinx.mesh.MeshTags) -> int:
    """The number of entities tagged on every rank, each counted by the rank owning it."""
    size_local = geo.mesh.topology.index_map(tags.dim).size_local
    return geo.mesh.comm.allreduce(int(np.sum(tags.indices < size_local)), op=MPI.SUM)


def assert_same_fibres(new: Geometry, old: Geometry) -> None:
    """The fibres of `new` are those of `old`: their global sums agree, and every dof of
    ``f0``, ``s0`` and ``n0`` holds ``e_x``, ``e_y`` and ``e_z``."""
    for axis, name in enumerate(("f0", "s0", "n0")):
        u, v = getattr(new, name), getattr(old, name)
        assert u is not None and v is not None
        assert np.allclose(global_sum(u), global_sum(v), rtol=1e-12, atol=1e-12)
        assert np.allclose(global_sum(u), 162 * np.eye(3)[axis], rtol=1e-12, atol=1e-12)
        assert np.array_equal(owned(u), np.tile(np.eye(3)[axis], (len(owned(u)), 1)))


def assert_same_fields(new: Geometry, old: Geometry) -> None:
    """The fields of `new` are those of `old`: their global sums agree, and each P1 field
    equals its formula at the coordinates of its own dofs (which a field read in another dof
    order would not)."""
    for name, formula, total in (
        ("celltype", celltype_value, 21 * 1 + 21 * 2),
        ("activation_time", activation_time_value, 64 * 130 + 10 * 16 * (0 + 1 / 3 + 2 / 3 + 1)),
    ):
        u, v = new.additional_data[name], old.additional_data[name]
        assert isinstance(u, dolfinx.fem.Function) and isinstance(v, dolfinx.fem.Function)
        assert np.allclose(global_sum(u), global_sum(v), rtol=1e-12, atol=1e-12)
        assert np.allclose(global_sum(u), total, rtol=1e-12, atol=1e-12)
        n = u.function_space.dofmap.index_map.size_local
        x = u.function_space.tabulate_dof_coordinates()[:n].T
        assert np.allclose(owned(u)[:, 0], formula(x), rtol=0, atol=1e-12)


@BACKENDS_READING_ACTIVATION_TIME
def test_format1_round_trip(tmp_path, backend, suffix):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / f"geometry{suffix}"
    geo = make_cube_geometry(comm, unit="mm")
    geo.info = {"source": "test"}
    geo.additional_data_info["activation_time"]["description"] = DESCRIPTION
    geo.save(path)
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]  # nothing beside it

    new = Geometry.from_file(comm, path)
    assert new.file_format == 1 and new.unit == "mm" and new.info["source"] == "test"
    assert new.markers == {"EPI": [40, 2], "Wall": [1, 3]}
    assert new.additional_data_info["celltype"]["values"] == CELLTYPE_VALUES
    assert new.additional_data_info["activation_time"] == {"unit": "ms", "description": DESCRIPTION}
    assert_same_fibres(new, geo)
    assert_same_fields(new, geo)
    assert new.cfun is not None and new.ffun is not None
    assert num_owned_tagged(new, new.cfun) == 162 and set(new.cfun.values) <= {1}
    assert num_owned_tagged(new, new.ffun) == 6 * 9 * 2 and set(new.ffun.values) <= {40}


@BACKENDS_READING_ACTIVATION_TIME
def test_moved_and_renamed_file_keeps_its_metadata(tmp_path, backend, suffix):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    path = folder / f"geometry{suffix}"
    geo = make_cube_geometry(comm, unit="cm")
    geo.info = {"source": "test", "outdir": str(folder)}
    geo.additional_data_info["activation_time"]["description"] = DESCRIPTION
    geo.save(path)

    target = folder / "other" / f"renamed{suffix}"
    if comm.rank == 0:
        target.parent.mkdir()
        if backend == "h5py":
            os.replace(path, target)
        else:
            shutil.move(path, target)  # an adios2 file is a folder
    comm.barrier()
    assert sorted(p.name for p in folder.iterdir()) == ["other"]

    new = Geometry.from_file(comm, target)
    assert new.file_format == 1
    assert new.markers == {"EPI": [40, 2], "Wall": [1, 3]}
    assert new.unit == "cm"
    assert new.info == geo.info
    assert new.additional_data_info == {
        "celltype": {"values": CELLTYPE_VALUES},
        "activation_time": {"unit": "ms", "description": DESCRIPTION},
    }
    assert_same_fibres(new, geo)
    assert_same_fields(new, geo)


@BACKENDS
def test_format0_file_still_loads(tmp_path, backend, suffix):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / f"geometry{suffix}"
    geo = make_cube_geometry(comm, fields=False)
    # A 3-vector field, which main's format could describe
    V = dolfinx.fem.functionspace(geo.mesh, ("P", 1, (3,)))
    position = dolfinx.fem.Function(V, name="position")
    position.interpolate(lambda x: x)
    geo.additional_data = {"position": position}
    write_format0(path, geo)

    new = Geometry.from_file(comm, path)
    assert new.file_format == 0
    assert new.unit is None
    assert new.info == {}
    assert new.markers == {"EPI": [40, 2], "Wall": [1, 3]}
    assert new.f0 is not None
    assert_same_fibres(new, geo)
    u = new.additional_data["position"]
    assert isinstance(u, dolfinx.fem.Function)
    n = u.function_space.dofmap.index_map.size_local
    assert np.allclose(owned(u), u.function_space.tabulate_dof_coordinates()[:n], atol=1e-12)
    # Format 0 records no attributes of a field: it is there, and nothing is known about it
    assert new.additional_data_info == {"position": {}}


def test_write_format0_refuses_a_field_that_is_not_a_3_vector(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    with pytest.raises(ValueError, match="'celltype' is not a 3-vector"):
        write_format0(path, make_cube_geometry(comm))
    assert not path.exists()


@BACKENDS
def test_higher_format_is_refused(tmp_path, backend, suffix):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / f"geometry{suffix}"
    make_cube_geometry(comm).save(path)
    metadata.write_metadata(
        path, comm, {"format": 2, "info": {"cardiac_geometry_version": "0.99.0"}}, backend
    )
    with pytest.raises(FormatError, match=r"format 2(.|\n)*0\.99\.0") as excinfo:
        Geometry.from_file(comm, path)
    assert str(path) in str(excinfo.value)
    assert f"format {metadata.FORMAT}" in str(excinfo.value)


def test_higher_format_without_a_version_says_unknown(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    make_cube_geometry(comm).save(path)
    metadata.write_metadata(path, comm, {"format": 2, "info": {}}, "h5py")
    with pytest.raises(FormatError, match="unknown"):
        Geometry.from_file(comm, path)


def test_save_writes_info(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = make_cube_geometry(comm, fibres=False, fields=False)
    geo.info = {"mesh_type": "cube", "nested": {"angles": [60, -60]}, "note": "µ ø"}
    geo.save(path)
    assert Geometry.from_file(comm, path).info == geo.info


def test_mesh_and_unit_only(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = Geometry(mesh=dolfinx.mesh.create_unit_cube(comm, 2, 2, 2), unit="m")
    geo.save(path)
    new = Geometry.from_file(comm, path)
    assert new.file_format == 1 and new.unit == "m"
    assert new.markers == {} and new.info == {} and new.additional_data_info == {}
    assert new.f0 is None and new.cfun is None and new.additional_data == {}


def test_metadata_encoding_round_trips_non_ascii():
    document = {"format": 1, "info": {"description": DESCRIPTION}, "markers": {"EPI": [40, 2]}}
    array = metadata.encode(document)
    assert array.dtype == np.uint8 and array.ndim == 1
    assert metadata.decode(array) == document


@BACKENDS
def test_save_deletes_the_sidecars_of_a_format0_file(tmp_path, backend, suffix):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / f"geometry{suffix}"
    geo = make_cube_geometry(comm, fields=False)
    write_format0(path, geo)
    if comm.rank == 0:
        (path.parent / f"info_{path.stem}.json").write_text("{}")
    comm.barrier()
    geo.save(path)
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]
    assert Geometry.from_file(comm, path).file_format == 1


def test_default_backend_is_h5py():
    assert geometry.DEFAULT_IO_BACKEND == "h5py"
    # The suffix still decides: an adios2 file stays an adios2 file
    assert geometry.infer_io_backend(Path("geometry.bp")) == "adios2"
    assert geometry.infer_io_backend(Path("geometry.h5")) == "h5py"
    assert geometry.geometry_path(Path("out")) == Path("out") / "geometry.h5"


def test_a_bp_file_is_written_and_read_with_adios2(tmp_path):
    """The default backend is h5py, but a ``.bp`` suffix still means adios2, which writes a
    folder, and from_file reads it without being told the backend."""
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.bp"
    geo = make_cube_geometry(comm, fields=False)
    geo.save(path)
    assert path.is_dir()
    new = Geometry.from_file(comm, path)
    assert new.file_format == 1 and new.unit == "mm"
    assert_same_fibres(new, geo)


def test_refine_keeps_unit(tmp_path):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmp_path, root=0) / "lv"
    geo = cg.mesh.lv_ellipsoid(outdir, create_fibers=True, comm=comm)
    geo.unit = "mm"  # by hand: the generators record no unit yet
    refined = geo.refine(1)
    assert refined.unit == "mm"


TET = int(basix.CellType.tetrahedron)
TRIANGLE = int(basix.CellType.triangle)
P = int(basix.ElementFamily.P)


@pytest.mark.parametrize(
    "dim, element, array",
    [
        (3, ("P", 1), [P, TET, 1, 0, 0]),
        (3, ("DG", 0, (3,)), [P, TET, 0, 1, 1, 3]),
        (2, ("P", 1, (2,)), [P, TRIANGLE, 1, 0, 1, 2]),
        (3, "quadrature", [utils.QUADNR, TET, 2, 0, 1, 3]),
    ],
    ids=["scalar-P1", "vector-DG0", "2D-vector-P1", "quadrature-vector"],
)
def test_element_array_round_trip(dim, element, array):
    """The element array is family, cell type, degree, discontinuous, then the value shape's
    rank and extents."""
    comm = MPI.COMM_WORLD
    if dim == 3:
        mesh = dolfinx.mesh.create_unit_cube(comm, 1, 1, 1)
    else:
        mesh = dolfinx.mesh.create_unit_square(comm, 1, 1)
    if element == "quadrature":
        element = basix.ufl.quadrature_element(
            scheme="default", degree=2, value_shape=(3,), cell=mesh.basix_cell()
        )
    el = dolfinx.fem.functionspace(mesh, element).ufl_element()
    arr = utils.element2array(el)
    assert arr.dtype == np.uint8 and arr.tolist() == array
    assert utils.array2element(arr) == el
    assert utils.array2element(tuple(arr.tolist())) == el  # as read back from JSON


def test_an_element_array_of_four_entries_is_a_3_vector():
    """Arrays written before the value shape was recorded (format 0, and the fibres)."""
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    p1 = dolfinx.fem.functionspace(mesh, ("P", 1, (3,))).ufl_element()
    assert utils.array2element((P, TET, 1, 0)) == p1
    quadrature = basix.ufl.quadrature_element(
        scheme="default", degree=2, value_shape=(3,), cell=mesh.basix_cell()
    )
    assert utils.array2element((utils.QUADNR, TET, 2, 0)) == quadrature
