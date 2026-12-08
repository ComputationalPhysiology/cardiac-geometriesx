import dataclasses
import os
import shutil
from pathlib import Path
from typing import Any

from mpi4py import MPI

import basix.ufl
import dolfinx
import numpy as np
import pytest
from conftest import (
    CELLTYPE_VALUES,
    activation_time_value,
    adios2_cannot_read_time_names,  # noqa: F401, used by ADIOS2_TIME_NAME's condition
    celltype_value,
    make_cube_geometry,
    write_format0,
)

import cardiac_geometries as cg
from cardiac_geometries import geometry, metadata, utils
from cardiac_geometries.fibers.utils import save_microstructure
from cardiac_geometries.geometry import Geometry, save_geometry
from cardiac_geometries.metadata import FormatError

BACKENDS = pytest.mark.parametrize(
    "backend, suffix", [("h5py", ".h5"), ("adios2", ".bp")], ids=["h5py", "adios2"]
)

ADIOS2_TIME_NAME = pytest.mark.xfail(
    # a string, so that it is evaluated at the test, and the probe runs once per session
    condition="adios2_cannot_read_time_names()",
    strict=True,
    raises=KeyError,
    reason=(
        "io4dolfinx's adios2 backend (backends/adios2/backend.py, read_function) lists a file's "
        "functions by splitting their variable names on '_time', so a function named "
        "activation_time is listed as 'activation' and reading it raises KeyError"
    ),
)
#: Every field of make_cube_geometry
ALL_FIELDS = ("celltype", "activation_time")
#: For the tests that read the fields back. io4dolfinx's adios2 backend cannot read
#: ``activation_time`` (ADIOS2_TIME_NAME), so adios2 also runs on ``celltype`` alone.
FIELD_CASES = pytest.mark.parametrize(
    "backend, suffix, fields",
    [
        ("h5py", ".h5", ALL_FIELDS),
        pytest.param("adios2", ".bp", ALL_FIELDS, marks=ADIOS2_TIME_NAME),
        ("adios2", ".bp", ("celltype",)),
    ],
    ids=["h5py", "adios2", "adios2-celltype-only"],
)
#: The formula and the global sum of each field of make_cube_geometry
FIELD_VALUES = {
    "celltype": (celltype_value, 21 * 1 + 21 * 2),
    "activation_time": (activation_time_value, 64 * 130 + 10 * 16 * (0 + 1 / 3 + 2 / 3 + 1)),
}

DESCRIPTION = "LAT in µs·1e3, ø"


def cube_with_fields(comm: MPI.Comm, unit: str, fields: tuple[str, ...]) -> Geometry:
    """make_cube_geometry holding only `fields`, each with the non-ASCII DESCRIPTION."""
    geo = make_cube_geometry(comm, unit=unit)
    for name in ALL_FIELDS:
        if name not in fields:
            del geo.additional_data[name]
            del geo.additional_data_info[name]
    for name in fields:
        geo.additional_data_info[name]["description"] = DESCRIPTION
    return geo


def expected_field_info(fields: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """The additional_data_info that cube_with_fields(..., fields) reads back with."""
    info: dict[str, dict[str, Any]] = {
        "celltype": {"values": CELLTYPE_VALUES},
        "activation_time": {"unit": "ms"},
    }
    return {name: {**info[name], "description": DESCRIPTION} for name in fields}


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


def assert_same_fibers(new: Geometry, old: Geometry) -> None:
    """The fibers of `new` are those of `old`: their global sums agree, and every dof of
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
    assert set(new.additional_data) == set(old.additional_data)
    for name in old.additional_data:
        formula, total = FIELD_VALUES[name]
        u, v = new.additional_data[name], old.additional_data[name]
        assert isinstance(u, dolfinx.fem.Function) and isinstance(v, dolfinx.fem.Function)
        assert np.allclose(global_sum(u), global_sum(v), rtol=1e-12, atol=1e-12)
        assert np.allclose(global_sum(u), total, rtol=1e-12, atol=1e-12)
        n = u.function_space.dofmap.index_map.size_local
        x = u.function_space.tabulate_dof_coordinates()[:n].T
        assert np.allclose(owned(u)[:, 0], formula(x), rtol=0, atol=1e-12)


@FIELD_CASES
def test_format1_round_trip(tmp_path, backend, suffix, fields):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / f"geometry{suffix}"
    geo = cube_with_fields(comm, "mm", fields)
    geo.info = {"source": "test"}
    geo.save(path)
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]  # nothing beside it

    new = Geometry.from_file(comm, path)
    assert new.file_format == 1 and new.unit == "mm" and new.info["source"] == "test"
    assert new.markers == {"EPI": [40, 2], "Wall": [1, 3]}
    assert new.additional_data_info == expected_field_info(fields)
    assert_same_fibers(new, geo)
    assert_same_fields(new, geo)
    assert new.cfun is not None and new.ffun is not None
    assert num_owned_tagged(new, new.cfun) == 162 and set(new.cfun.values) <= {1}
    assert num_owned_tagged(new, new.ffun) == 6 * 9 * 2 and set(new.ffun.values) <= {40}


@FIELD_CASES
def test_moved_and_renamed_file_keeps_its_metadata(tmp_path, backend, suffix, fields):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    path = folder / f"geometry{suffix}"
    geo = cube_with_fields(comm, "cm", fields)
    geo.info = {"source": "test", "outdir": str(folder)}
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
    assert new.info == {**geo.info, "cardiac_geometry_version": cg.__version__}
    assert new.additional_data_info == expected_field_info(fields)
    assert_same_fibers(new, geo)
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
    assert_same_fibers(new, geo)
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
    geo = make_cube_geometry(comm, fibers=False, fields=False)
    geo.info = {"mesh_type": "cube", "nested": {"angles": [60, -60]}, "note": "µ ø"}
    geo.save(path)
    new = Geometry.from_file(comm, path)
    assert new.info == {**geo.info, "cardiac_geometry_version": cg.__version__}


def test_save_records_the_version_that_wrote_the_file(tmp_path):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    assert isinstance(cg.__version__, str) and cg.__version__
    geo = make_cube_geometry(comm, fibers=False, fields=False)  # built by hand: no version
    geo.info = {"source": "test"}
    geo.save(folder / "geometry.h5")
    assert geo.info == {"source": "test"}  # the caller's info is not changed
    new = Geometry.from_file(comm, folder / "geometry.h5")
    assert new.info == {"source": "test", "cardiac_geometry_version": cg.__version__}

    # Saved again, the file records the version that wrote it, not the one in its info
    new.info["cardiac_geometry_version"] = "0.1.0"
    new.save(folder / "resaved.h5")
    assert new.info["cardiac_geometry_version"] == "0.1.0"
    resaved = Geometry.from_file(comm, folder / "resaved.h5")
    assert resaved.info["cardiac_geometry_version"] == cg.__version__


def test_mesh_and_unit_only(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = Geometry(mesh=dolfinx.mesh.create_unit_cube(comm, 2, 2, 2), unit="m")
    geo.save(path)
    new = Geometry.from_file(comm, path)
    assert new.file_format == 1 and new.unit == "m"
    assert new.markers == {} and new.additional_data_info == {}
    assert new.info == {"cardiac_geometry_version": cg.__version__}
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


@BACKENDS
def test_fibers_appended_with_save_microstructure_join_the_metadata(tmp_path, backend, suffix):
    """demos/ukb_atlas.py's pattern: save_geometry without fibers, then save_microstructure
    into the same file. The fibers must load, and nothing may be written beside the file."""
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / f"geometry{suffix}"
    geo = make_cube_geometry(comm, fields=False)
    assert geo.f0 is not None and geo.s0 is not None and geo.n0 is not None
    save_geometry(path=path, mesh=geo.mesh, markers=geo.markers, ffun=geo.ffun, unit="mm")
    save_microstructure(mesh=geo.mesh, functions=(geo.f0, geo.s0, geo.n0), path=path, viz=False)
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]  # no sidecar

    new = Geometry.from_file(comm, path)
    assert new.file_format == 1 and new.unit == "mm"
    assert new.markers == {"EPI": [40, 2], "Wall": [1, 3]}
    assert new.ffun is not None
    assert_same_fibers(new, geo)


@BACKENDS
def test_save_microstructure_keeps_the_sidecar_of_a_format0_file(tmp_path, backend, suffix):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / f"geometry{suffix}"
    geo = make_cube_geometry(comm, fields=False)
    assert geo.f0 is not None and geo.s0 is not None and geo.n0 is not None
    write_format0(path, dataclasses.replace(geo, f0=None, s0=None, n0=None))
    save_microstructure(mesh=geo.mesh, functions=(geo.f0, geo.s0, geo.n0), path=path, viz=False)
    assert (path.parent / f"microstructure_{path.stem}.json").is_file()

    new = Geometry.from_file(comm, path)
    assert new.file_format == 0
    assert_same_fibers(new, geo)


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
    assert_same_fibers(new, geo)


def test_refine_keeps_unit(tmp_path):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmp_path, root=0) / "lv"
    geo = cg.mesh.lv_ellipsoid(outdir, create_fibers=True, comm=comm)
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
    """Arrays written before the value shape was recorded (format 0, and the fibers)."""
    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    p1 = dolfinx.fem.functionspace(mesh, ("P", 1, (3,))).ufl_element()
    assert utils.array2element((P, TET, 1, 0)) == p1
    quadrature = basix.ufl.quadrature_element(
        scheme="default", degree=2, value_shape=(3,), cell=mesh.basix_cell()
    )
    assert utils.array2element((utils.QUADNR, TET, 2, 0)) == quadrature


def test_from_folder_is_deprecated_and_reads_format1(tmp_path):
    folder = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    geo = make_cube_geometry(MPI.COMM_WORLD)
    geo.save(folder / "geometry.h5")
    with pytest.warns(DeprecationWarning, match="from_file"):
        new = Geometry.from_folder(MPI.COMM_WORLD, folder)
    assert new.file_format == 1
    assert new.unit == "mm"
    assert new.markers == {"EPI": [40, 2], "Wall": [1, 3]}


def test_save_folder_is_deprecated(tmp_path):
    folder = MPI.COMM_WORLD.bcast(tmp_path, root=0) / "out"
    geo = make_cube_geometry(MPI.COMM_WORLD)
    geo.info = {"mesh_type": "cube"}
    with pytest.warns(DeprecationWarning, match="Geometry.save"):
        geo.save_folder(folder)
    assert (folder / "markers.json").exists()
    assert (folder / "info.json").exists()
    new = Geometry.from_file(MPI.COMM_WORLD, folder / "geometry.h5")
    assert new.file_format == 1
    assert new.unit == "mm"
    assert new.info["mesh_type"] == "cube"
    assert new.additional_data_info["activation_time"] == {"unit": "ms"}


def test_rotate_keeps_unit_and_info_through_the_cli(tmp_path):
    from click.testing import CliRunner

    comm = MPI.COMM_WORLD
    geo = make_cube_geometry(comm, fibers=False, fields=False)
    # the base is the face z = 0
    mesh = geo.mesh
    facets = dolfinx.mesh.locate_entities_boundary(
        mesh, mesh.topology.dim - 1, lambda x: np.isclose(x[2], 0.0)
    )
    geo.ffun = dolfinx.mesh.meshtags(
        mesh, mesh.topology.dim - 1, np.sort(facets), np.full(len(facets), 7, dtype=np.int32)
    )
    geo.markers = {"BASE": (7, 2), "Wall": (1, 3)}
    geo.info = {"mesh_type": "cube"}
    geo.additional_data_info = {}
    tmp_path = comm.bcast(tmp_path, root=0)
    src = tmp_path / "src"
    if comm.rank == 0:
        src.mkdir()
    comm.barrier()
    geo.save(src / "geometry.h5")

    out = comm.bcast(tmp_path, root=0) / "rotated.h5"
    res = CliRunner().invoke(
        cg.cli.rotate,
        [str(src / "geometry.h5"), str(out), "--target-normal", "0.0", "1.0", "0.0"],
    )
    assert res.exit_code == 0, res.output
    assert [p.name for p in out.parent.iterdir() if "rotated" in p.name] == ["rotated.h5"]
    new = Geometry.from_file(comm, out)
    assert new.unit == "mm"
    assert new.info["mesh_type"] == "cube"
    assert "rotation_matrix" in new.info
    assert new.markers["BASE"] == [7, 2]


@pytest.mark.parametrize("name", ["lv_ellipsoid", "slab", "biv_ellipsoid"])
def test_generators_call_nothing_deprecated(name, tmp_path):
    import warnings

    from click.testing import CliRunner

    from cardiac_geometries import cli

    if name == "biv_ellipsoid":
        pytest.importorskip("ldrb")
    out = MPI.COMM_WORLD.bcast(tmp_path, root=0) / "out"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(from_folder|save_folder).*")
        res = CliRunner().invoke(getattr(cli, name), [str(out), "--no-export"])
    assert res.exit_code == 0, res.output
    assert (out / "geometry.h5").exists()


def test_rotate_cli_reads_an_old_folder_without_a_deprecation_warning(tmp_path):
    import json
    import warnings

    from click.testing import CliRunner

    comm = MPI.COMM_WORLD
    geo = make_cube_geometry(comm, fibers=False, fields=False)
    mesh = geo.mesh
    facets = dolfinx.mesh.locate_entities_boundary(
        mesh, mesh.topology.dim - 1, lambda x: np.isclose(x[2], 0.0)
    )
    ffun = dolfinx.mesh.meshtags(
        mesh, mesh.topology.dim - 1, np.sort(facets), np.full(len(facets), 7, dtype=np.int32)
    )
    markers = {"BASE": [7, 2], "Wall": [1, 3]}
    # the names the old fallback reads
    mesh.name = "Mesh"
    geo.cfun.name = "Cell tags"
    ffun.name = "Facet tags"
    tmp_path = comm.bcast(tmp_path, root=0)
    old = tmp_path / "old"
    if comm.rank == 0:
        old.mkdir()
    comm.barrier()
    utils.save_mesh_to_xdmf(
        comm=comm, fname=old / "mesh.xdmf", mesh=mesh, ct=geo.cfun, ft=ffun, et=None, vt=None
    )
    if comm.rank == 0:
        (old / "markers.json").write_text(json.dumps(markers))
        (old / "info.json").write_text(json.dumps({"mesh_type": "cube"}))
    comm.barrier()
    assert not (old / "geometry.h5").exists() and not (old / "geometry.bp").exists()

    out = comm.bcast(tmp_path, root=0) / "rotated.h5"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*(from_folder|save_folder).*")
        res = CliRunner().invoke(
            cg.cli.rotate,
            [str(old), str(out), "--target-normal", "0.0", "1.0", "0.0"],
        )
    assert res.exit_code == 0, res.output
    new = Geometry.from_file(comm, out)
    assert new.markers["BASE"] == [7, 2]
    assert "rotation_matrix" in new.info


@BACKENDS
def test_save_keeps_the_file_of_the_other_backend_and_warns(tmp_path, backend, suffix, caplog):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    other_suffix = ".bp" if suffix == ".h5" else ".h5"
    geo = make_cube_geometry(comm, fields=False)
    geo.save(folder / f"geometry{other_suffix}")
    with caplog.at_level("WARNING", logger="cardiac_geometries"):
        geo.save(folder / f"geometry{suffix}")
    assert (folder / f"geometry{other_suffix}").exists()
    assert (folder / f"geometry{suffix}").exists()
    if comm.rank == 0:
        assert f"geometry{other_suffix}" in caplog.text
        # names the file that find_geometry_file reads
        assert "geometry.h5" in caplog.text and "reads" in caplog.text


@BACKENDS
def test_save_beside_a_format0_file_of_the_other_backend_keeps_its_json_files(
    tmp_path, backend, suffix
):
    """The JSON files of a stem belong to the format-0 file of the other backend, which needs
    them: saving keeps them, and that file still reads with its markers and fibers."""
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    other = folder / f"geometry{'.bp' if suffix == '.h5' else '.h5'}"
    geo = make_cube_geometry(comm, fields=False)
    write_format0(other, geo)
    before = sorted(p.name for p in folder.iterdir())
    geo.save(folder / f"geometry{suffix}")
    assert sorted(p.name for p in folder.iterdir()) == sorted(before + [f"geometry{suffix}"])
    old = Geometry.from_file(comm, other)
    assert old.file_format == 0
    assert old.markers == {"EPI": [40, 2], "Wall": [1, 3]}
    assert old.f0 is not None
    assert Geometry.from_file(comm, folder / f"geometry{suffix}").file_format == 1


def test_save_without_a_file_of_the_other_backend_does_not_warn(tmp_path, caplog):
    comm = MPI.COMM_WORLD
    folder = comm.bcast(tmp_path, root=0)
    geo = make_cube_geometry(comm, fields=False)
    with caplog.at_level("WARNING", logger="cardiac_geometries"):
        geo.save(folder / "geometry.h5")
    assert caplog.text == ""


def test_find_geometry_file(tmp_path):
    assert geometry.find_geometry_file(tmp_path) is None
    (tmp_path / "geometry.bp").mkdir()
    assert geometry.find_geometry_file(tmp_path) == tmp_path / "geometry.bp"
    (tmp_path / "geometry.h5").touch()
    assert geometry.find_geometry_file(tmp_path) == tmp_path / "geometry.h5"


def test_find_geometry_file_warns_when_a_folder_holds_both(tmp_path, caplog):
    (tmp_path / "geometry.bp").mkdir()
    (tmp_path / "geometry.h5").touch()
    with caplog.at_level("WARNING"):
        assert geometry.find_geometry_file(tmp_path) == tmp_path / "geometry.h5"
    assert "geometry.h5" in caplog.text and "geometry.bp" in caplog.text
    caplog.clear()
    (tmp_path / "geometry.h5").unlink()
    with caplog.at_level("WARNING"):
        geometry.find_geometry_file(tmp_path)
    assert caplog.text == ""


def test_json_serial_keeps_numpy_scalars_as_numbers():
    import json

    doc = {
        "a": np.int32(40),
        "b": np.int64(3),
        "c": np.float32(0.5),
        "d": np.bool_(True),
        "e": np.arange(3),
        "f": Path("x"),
    }
    back = json.loads(json.dumps(doc, default=utils.json_serial))
    assert back == {"a": 40, "b": 3, "c": 0.5, "d": True, "e": [0, 1, 2], "f": "x"}
    assert isinstance(back["a"], int) and isinstance(back["d"], bool)


def test_numpy_marker_tags_round_trip_as_ints(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = make_cube_geometry(comm)
    geo.markers = {"EPI": (np.int32(40), np.int32(2)), "Wall": (np.int32(1), np.int32(3))}
    geo.save(path)
    new = Geometry.from_file(comm, path)
    assert new.markers == {"EPI": [40, 2], "Wall": [1, 3]}
    assert all(isinstance(v, int) for tag in new.markers.values() for v in tag)


def test_load_additional_data_reads_a_format1_file(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = make_cube_geometry(comm)
    geo.save(path)
    new = Geometry.from_file(comm, path)
    data = geometry.load_additional_data(path, new.mesh)
    assert set(data) == {"celltype", "activation_time"}
    assert np.allclose(data["celltype"].x.array, new.additional_data["celltype"].x.array)


def test_load_additional_data_reads_a_format0_file(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = make_cube_geometry(comm, fields=False)
    geo.additional_data = {"extra": geo.f0}
    write_format0(path, geo)
    new = Geometry.from_file(comm, path)
    assert new.file_format == 0
    assert set(geometry.load_additional_data(path, new.mesh)) == {"extra"}


def test_save_warns_about_info_without_data(tmp_path, caplog):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = make_cube_geometry(comm)
    geo.additional_data_info["ghost"] = {"unit": "ms"}
    with caplog.at_level("WARNING"):
        geo.save(path)
    assert "ghost" in caplog.text
    assert "ghost" not in Geometry.from_file(comm, path).additional_data_info


def test_a_format1_fiber_that_cannot_be_read_is_an_error(tmp_path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0) / "geometry.h5"
    geo = make_cube_geometry(comm, fields=False)
    geo.save(path)
    document = metadata.read_metadata(path, comm, "h5py")
    assert document is not None and "f0" in document["microstructure"]
    # a file whose metadata lists a fiber that it does not hold
    bare = comm.bcast(tmp_path, root=0) / "bare.h5"
    make_cube_geometry(comm, fibers=False, fields=False).save(bare)
    metadata.write_metadata(bare, comm, document, "h5py")
    with pytest.raises(KeyError):
        Geometry.from_file(comm, bare)


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="rotate works in serial")
def test_rotate_carries_the_scalar_fields(tmp_path, caplog):
    """Scalar fields are carried as they are, with their info, and nothing is dropped."""
    comm = MPI.COMM_WORLD
    geo = make_cube_geometry(comm)
    mesh = geo.mesh
    tdim = mesh.topology.dim
    idx = geo.ffun.indices
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim - 1, idx)
    values = np.where(mid[:, 0] < 1e-9, 41, geo.ffun.values).astype(np.int32)
    geo.ffun = dolfinx.mesh.meshtags(mesh, tdim - 1, idx, values)
    geo.markers["BASE"] = (41, 2)
    before = {n: u.x.array.copy() for n, u in geo.additional_data.items()}
    with caplog.at_level("WARNING"):
        rotated = geo.rotate(target_normal=np.array([0.0, 0.0, 1.0]), base_marker="BASE")
    assert "dropping" not in caplog.text
    assert set(rotated.additional_data) == {"celltype", "activation_time"}
    assert rotated.additional_data_info == geo.additional_data_info
    for name, values in before.items():
        np.testing.assert_array_equal(rotated.additional_data[name].x.array, values)
