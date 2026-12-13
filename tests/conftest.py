"""Helpers shared by the tests: a small geometry holding every kind of data a geometry file
holds, and a writer of the file layout that cardiac-geometriesx wrote before format 1."""

import functools
import json
import shutil
import tempfile
from pathlib import Path

from mpi4py import MPI

import dolfinx
import io4dolfinx
import numpy as np
import pytest

from cardiac_geometries import labelled, utils
from cardiac_geometries.geometry import Geometry, infer_io_backend

CELLTYPE_VALUES = {"endo": 0, "epi": 1, "mid": 2}


@functools.cache
def adios2_cannot_read_time_names() -> bool:
    """Whether io4dolfinx's adios2 backend fails to read back a function whose name contains
    ``_time``: it lists a file's functions by splitting the variable names on ``_time``, so
    ``a_time`` is listed as ``a`` and reading it raises KeyError. The probe writes such a
    function into a temporary ``.bp`` and reads it back, once per session and on every rank,
    which all agree. When io4dolfinx fixes it the strict xfails of the tests that need such a
    name stop applying, instead of turning the suite red."""
    comm = MPI.COMM_WORLD
    folder = Path(comm.bcast(tempfile.mkdtemp() if comm.rank == 0 else None, root=0))
    failed = False
    try:
        path = folder / "probe.bp"
        mesh = dolfinx.mesh.create_unit_cube(comm, 1, 1, 1)
        V = dolfinx.fem.functionspace(mesh, ("P", 1))
        u = dolfinx.fem.Function(V, name="a_time")
        io4dolfinx.write_mesh(mesh=mesh, filename=path, backend="adios2")
        io4dolfinx.write_function(u=u, filename=path, name="a_time", backend="adios2")
        try:
            v = dolfinx.fem.Function(V, name="a_time")
            io4dolfinx.read_function(u=v, filename=path, name="a_time", backend="adios2")
        except KeyError:
            failed = True
    finally:
        comm.barrier()
        if comm.rank == 0:
            shutil.rmtree(folder, ignore_errors=True)
    return bool(comm.allreduce(failed, op=MPI.LOR))


def celltype_value(x: np.ndarray) -> np.ndarray:
    """``(i + 4j + 16k) % 3`` with ``(i, j, k) = round(3x)``: the lexicographic index of a
    vertex of the 3 x 3 x 3 unit cube, taken from its coordinates, so that it is the same on any
    number of ranks. Its 64 vertices are 22 endo (0), 21 epi (1) and 21 mid (2)."""
    i, j, k = (np.rint(3 * x[d]) for d in range(3))
    return (i + 4 * j + 16 * k) % 3


def activation_time_value(x: np.ndarray) -> np.ndarray:
    return 130.0 + 10.0 * x[0]


def _constant_vector(mesh: dolfinx.mesh.Mesh, name: str, axis: int) -> dolfinx.fem.Function:
    V = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))
    u = dolfinx.fem.Function(V, name=name)
    u.x.array.reshape(-1, 3)[:, axis] = 1.0
    return u


def make_cube_geometry(
    comm: MPI.Comm,
    unit: str | None = "mm",
    fibers: bool = True,
    fields: bool = True,
    mesh: dolfinx.mesh.Mesh | None = None,
) -> Geometry:
    """The unit cube cut into 3 x 3 x 3 x 6 = 162 tetrahedra with 64 vertices.

    Every exterior facet is tagged 40 (``EPI``) and every cell 1 (``Wall``). With `fibers`, it
    holds DG0 fibers ``f0 = e_x``, ``s0 = e_y`` and ``n0 = e_z``. With `fields`, it holds two P1
    fields: the categorical ``celltype`` (:func:`celltype_value`), and ``activation_time`` in ms
    (:func:`activation_time_value`). A `mesh` of the unit cube made another way (partitioned
    differently, say) replaces the default one.
    """
    if mesh is None:
        mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)

    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    ffun = dolfinx.mesh.meshtags(mesh, tdim - 1, facets, np.full(len(facets), 40, dtype=np.int32))
    num_cells = mesh.topology.index_map(tdim).size_local + mesh.topology.index_map(tdim).num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)
    cfun = dolfinx.mesh.meshtags(mesh, tdim, cells, np.ones(num_cells, dtype=np.int32))

    geometry = Geometry(
        mesh=mesh,
        markers={"EPI": (40, 2), "Wall": (1, 3)},
        cfun=cfun,
        ffun=ffun,
        unit=unit,
    )
    if fibers:
        geometry.f0 = _constant_vector(mesh, "f0", 0)
        geometry.s0 = _constant_vector(mesh, "s0", 1)
        geometry.n0 = _constant_vector(mesh, "n0", 2)
    if fields:
        V = dolfinx.fem.functionspace(mesh, ("P", 1))
        celltype = dolfinx.fem.Function(V, name="celltype")
        celltype.interpolate(celltype_value)
        activation_time = dolfinx.fem.Function(V, name="activation_time")
        activation_time.interpolate(activation_time_value)
        geometry.additional_data = {"celltype": celltype, "activation_time": activation_time}
        geometry.additional_data_info = {
            "celltype": {"values": dict(CELLTYPE_VALUES)},
            "activation_time": {"unit": "ms"},
        }
    return geometry


def write_format0(path: Path, geometry: Geometry) -> None:
    """Write `geometry` to `path` as cardiac-geometriesx wrote it before format 1 (main at
    0.23.2): the mesh, tags, fibers and functions through io4dolfinx, and beside the file
    ``markers_<stem>.json``, ``microstructure_<stem>.json`` and ``additional_data_<stem>.json``.
    It writes no ``info_<stem>.json`` (the old ``Geometry.save`` dropped ``info``) and no
    attribute.

    Each element is main's array of four entries, which records no value shape and is read as a
    3-vector. Main could not read back any other function, so one that is not a 3-vector is
    refused with ``ValueError``, before anything is written. Only functions are supported in
    ``additional_data``.
    """
    path = Path(path)
    functions = {name: getattr(geometry, name) for name in ("f0", "s0", "n0")}
    fibers = {name: u for name, u in functions.items() if u is not None}
    for name, u in {**fibers, **geometry.additional_data}.items():
        if not isinstance(u, dolfinx.fem.Function):
            raise ValueError(f"write_format0 writes functions only, and {name!r} is not one")
        if tuple(u.ufl_element().reference_value_shape) != (3,):
            raise ValueError(
                f"{name!r} is not a 3-vector, and a format-0 file cannot describe it: "
                "main's element array has no value shape, and is read as a 3-vector"
            )

    backend = infer_io_backend(path)
    mesh = geometry.mesh
    io4dolfinx.write_mesh(mesh=mesh, filename=path, backend=backend)
    for tags, name in (
        (geometry.cfun, "Cell tags"),
        (geometry.ffun, "Facet tags"),
        (geometry.efun, "Edge tags"),
        (geometry.vfun, "Vertex tags"),
    ):
        if tags is not None:
            io4dolfinx.write_meshtags(
                meshtags=tags, mesh=mesh, filename=path, meshtag_name=name, backend=backend
            )

    microstructure = {}
    for name, u in fibers.items():
        io4dolfinx.write_function(u=u, filename=path, name=name, backend=backend)
        microstructure[name] = utils.element2array(u.ufl_element())[:4]

    additional_data = {}
    for name, u in geometry.additional_data.items():
        assert isinstance(u, dolfinx.fem.Function)
        io4dolfinx.write_function(u=u, filename=path, name=name, backend=backend)
        additional_data[name] = {
            "type": "Function",
            "element": utils.element2array(u.ufl_element())[:4],
        }

    if mesh.comm.rank == 0:
        for prefix, content in (
            ("markers", geometry.markers),
            ("microstructure", microstructure),
            ("additional_data", additional_data),
        ):
            (path.parent / f"{prefix}_{path.stem}.json").write_text(
                json.dumps(content, indent=4, default=utils.json_serial)
            )
    mesh.comm.barrier()


#: Two coordinates closer than this are the same (the partitions of two runs round differently).
COORDINATE_TOLERANCE = 1e-10
#: Two function values closer than this are the same: the iterative Laplace solves of the fibers
#: end ~1e-8 apart on different partitions.
FUNCTION_TOLERANCE = 1e-7


def _entity_order(points: np.ndarray, topology: np.ndarray, values=None):
    """The order of the entities `topology` (rows of vertex indices into `points`) by their
    vertices' coordinates, the vertices of each sorted: an order that does not depend on how
    the file numbers its nodes and cells. Ties go by `values`. Returns the order and the
    vertex coordinates of each entity, as written (not sorted), in that order."""
    coordinates = points[topology]  # (entities, vertices, gdim)
    rounded = np.round(coordinates, 8)
    corners = np.sort(rounded.view([("", rounded.dtype)] * rounded.shape[2]), axis=1)
    key = corners.view(rounded.dtype).reshape(len(topology), topology.shape[1] * points.shape[1])
    columns = list(key.T[::-1]) if values is None else [values, *key.T[::-1]]
    order = np.lexsort(columns)
    return order, coordinates[order]


def _partition_free_datasets(datasets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The datasets of an io4dolfinx geometry file in a form that does not depend on how the
    mesh was partitioned when it was written: on more than one rank, each run reads and
    partitions the mesh on its own, and the file's node and cell order follows the partition.

    The nodes are sorted by their coordinates; each cell is its vertices' coordinates, the
    cells in the order of :func:`_entity_order`; a function is the values of each cell's dofs
    in that cell order (each dofmap row holds a cell's dofs, in the cell order of the
    topology); a tag is its entities' vertex coordinates and its values, sorted alike. The
    cell permutations follow the global vertex numbering, which the partition sets, so they
    are left out, as are the dofmaps, whose content the per-cell values replace. Datasets
    outside the mesh are kept as they are."""
    out = dict(datasets)
    points_names = [n for n in datasets if n.startswith("mesh/") and n.endswith("/Points")]
    assert len(points_names) == 1, f"one mesh/<step>/Points expected: {points_names}"
    points = datasets[points_names[0]]
    topology = datasets["mesh/Topology"]
    order, cells = _entity_order(points, topology)
    out[points_names[0]] = points[np.lexsort(np.round(points, 8).T[::-1])]
    out["mesh/Topology"] = cells
    out.pop("mesh/CellPermutations", None)

    for name in [n for n in datasets if n.startswith("mesh/functions/")]:
        function, _, rest = name.removeprefix("mesh/functions/").partition("/")
        prefix = f"mesh/functions/{function}/"
        if rest in ("dofmap", "dofmap_offsets"):
            out.pop(name)
        elif rest.endswith("/array"):
            offsets = datasets[prefix + "dofmap_offsets"]
            per_cell = np.diff(offsets)
            assert len(per_cell) == len(topology) and np.all(per_cell == per_cell[0]), name
            dofs = datasets[prefix + "dofmap"].reshape(len(topology), per_cell[0])
            out[name] = datasets[name][dofs][order]

    for name in [n for n in datasets if n.startswith("mesh/tags/") and n.endswith("/Values")]:
        tag = name.removesuffix("/Values")
        values = datasets[name]
        tag_order, entities = _entity_order(points, datasets[f"{tag}/Topology"], values)
        out[f"{tag}/Topology"] = entities
        out[name] = values[tag_order]
    return out


def _compare_geometry_files(
    a: Path, b: Path, ignore_info: tuple[str, ...], partitioned: bool = False
) -> None:
    """See :func:`assert_same_geometry_files`; `partitioned` compares the mesh datasets with
    :func:`_partition_free_datasets` and the tolerances above instead of exactly."""
    import h5py

    from cardiac_geometries.metadata import GROUP, KEY, decode

    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:

        def contents(f):
            datasets: dict[str, np.ndarray] = {}
            attributes: dict[tuple[str, str], np.ndarray] = {}

            def add_attributes(name, obj):
                for key, value in obj.attrs.items():
                    if (name, key) != (GROUP, KEY):
                        attributes[(name, key)] = np.asarray(value)

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    datasets[name] = obj[()]
                add_attributes(name, obj)

            add_attributes("/", f)
            f.visititems(visit)
            return datasets, attributes

        da, aa = contents(fa)
        db, ab = contents(fb)
        assert sorted(da) == sorted(db), f"datasets differ: {sorted(set(da) ^ set(db))}"
        for name in sorted(da):
            assert da[name].dtype == db[name].dtype, f"{name}: {da[name].dtype} != {db[name].dtype}"
            assert da[name].shape == db[name].shape, f"{name}: {da[name].shape} != {db[name].shape}"
        if partitioned:
            da, db = _partition_free_datasets(da), _partition_free_datasets(db)
        for name in sorted(da):
            if not partitioned or da[name].dtype.kind != "f":
                same = np.array_equal(da[name], db[name])
            else:
                functions = name.startswith("mesh/functions/")
                tolerance = FUNCTION_TOLERANCE if functions else COORDINATE_TOLERANCE
                same = np.allclose(da[name], db[name], rtol=0, atol=tolerance)
            assert same, f"the dataset {name} differs"
        assert sorted(aa) == sorted(ab), f"attributes differ: {sorted(set(aa) ^ set(ab))}"
        for key in sorted(aa):
            assert aa[key].dtype == ab[key].dtype and np.array_equal(aa[key], ab[key]), key
        ma, mb = decode(fa[GROUP].attrs[KEY]), decode(fb[GROUP].attrs[KEY])
    for metadata in (ma, mb):
        for key in ignore_info:
            metadata["info"].pop(key, None)
    tolerance = COORDINATE_TOLERANCE if partitioned else 0.0
    for key in sorted(set(ma) | set(mb)):
        same = _same_metadata(ma.get(key), mb.get(key), tolerance)
        assert same, f"metadata {key!r}: {ma.get(key)} != {mb.get(key)}"


def _same_metadata(a, b, tolerance: float) -> bool:
    """Whether the metadata values `a` and `b` are equal, floats to `tolerance`: on more than
    one rank a value computed from the mesh, such as the rotation matrix from the base normal,
    sums the partition's terms in its own order."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_metadata(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_metadata(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tolerance
    return a == b


def assert_same_geometry_files(
    a: Path, b: Path, ignore_info: tuple[str, ...] = ("recipe", "inputs", "timestamp")
) -> None:
    """Assert that the h5py geometry files `a` and `b` hold the same data: the same dataset
    names, every dataset equal with the same dtype, the same attributes but the metadata
    attribute, and equal metadata documents once the keys `ignore_info` are removed from their
    ``info``. Compared on rank 0, after a barrier; every rank raises if they differ.

    On more than one rank, the files of two runs number their nodes and cells by the
    partition each run made: the mesh datasets are then compared by geometry
    (:func:`_partition_free_datasets`), the coordinates to :data:`COORDINATE_TOLERANCE` and
    the function values to :data:`FUNCTION_TOLERANCE`, without the cell permutations."""
    comm = MPI.COMM_WORLD
    comm.barrier()
    error: str | None = None
    if comm.rank == 0:
        try:
            _compare_geometry_files(Path(a), Path(b), tuple(ignore_info), comm.size > 1)
        except AssertionError as e:
            error = str(e) or "the files differ"
        except Exception as e:  # raised on every rank, so that none waits at the bcast
            error = f"{type(e).__name__}: {e}"
    error = comm.bcast(error, root=0)
    assert error is None, f"{a} and {b} differ: {error}"


def make_shell(path):
    """A tetrahedral shell written as volume.vtu and one .ply per surface (rank 0), with pyvista.

    The volume has point data ``height`` and cell data ``tissue`` (1 where the cell midpoint has
    x < 0, else 2), ``fiber_dir`` (1, 0, 0) and ``sheet_dir`` (0, 1, 0).
    """
    import gmsh
    import pyvista

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("shell")
    outer = gmsh.model.occ.addSphere(0, 0, 0, 2.0)
    inner = gmsh.model.occ.addSphere(0, 0, 0, 1.0)
    shell, _ = gmsh.model.occ.cut([(3, outer)], [(3, inner)])
    top = gmsh.model.occ.addBox(-3, -3, 0.5, 6, 6, 3)
    gmsh.model.occ.cut(shell, [(3, top)])
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.35)
    gmsh.model.mesh.generate(3)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    points = coords.reshape(-1, 3)
    index = np.empty(int(tags.max()) + 1, dtype=np.int64)
    index[tags.astype(np.int64)] = np.arange(len(tags))
    _, nodes = gmsh.model.mesh.getElementsByType(4)
    gmsh.finalize()
    tets = index[nodes.astype(np.int64)].reshape(-1, 4)
    grid = pyvista.UnstructuredGrid({pyvista.CellType.TETRA: tets}, points)
    grid.point_data["height"] = points[:, 2]
    middle = points[tets].mean(axis=1)
    grid.cell_data["tissue"] = np.where(middle[:, 0] < 0, 1, 2).astype(np.int32)
    grid.cell_data["fiber_dir"] = np.tile([1.0, 0.0, 0.0], (len(tets), 1))
    grid.cell_data["sheet_dir"] = np.tile([0.0, 1.0, 0.0], (len(tets), 1))
    grid.save(path / "volume.vtu")
    faces = labelled.boundary_faces(tets)
    centre = points[faces].mean(axis=1)
    radius = np.linalg.norm(centre, axis=1)
    names = np.where(
        np.isclose(centre[:, 2], 0.5, atol=1e-8),
        "BASE",
        np.where(radius < 1.5, "LV_ENDO", "EPI"),
    )
    files = {}
    for name in ("LV_ENDO", "EPI", "BASE"):
        files[name] = path / f"{name.lower()}.ply"
        pyvista.PolyData.from_regular_faces(points, faces[names == name]).save(files[name])
    return path / "volume.vtu", files, {n: int(np.sum(names == n)) for n in files}


@pytest.fixture(scope="module")
def shell(tmp_path_factory):
    path = MPI.COMM_WORLD.bcast(tmp_path_factory.mktemp("shell"), root=0)
    result = make_shell(path) if MPI.COMM_WORLD.rank == 0 else None
    return MPI.COMM_WORLD.bcast(result, root=0)


#: The rodero mapping of the spec, as `convert` reads it.
RODERO_MAPPING = {
    "unit": "m",
    "facets": {"LV": "LV_ENDO", "RV": "RV_ENDO"},
    "cells": {
        1: "LV_WALL",
        2: "RV_WALL",
        7: "MITRAL_VALVE",
        8: "TRICUSPID_VALVE",
        9: "AORTIC_VALVE",
        10: "PULMONARY_VALVE",
    },
    "fields": {
        "celltype": {
            "file": "ep_node_fields.bp",
            "name": "celltype",
            "element": "P_1",
            "values": {"endo": 0, "epi": 1, "mid": 2},
        },
        "activation_time": {
            "file": "ep_node_fields.bp",
            "name": "lat_ms",
            "element": "P_1",
            "unit": "ms",
        },
    },
}


def make_rodero_like(folder: Path) -> dict:
    """A folder in the layout of physcardems' ``rodero_05``: an adios2 geometry of format 0 with
    old facet names, rodero's tags, and the EP fields in a separate file, ``ep_node_fields.bp``.

    Serial only. Returns the mapping that converts it."""
    from cardiac_geometries import mesh as cgmesh

    geo = cgmesh.biv_ellipsoid(folder / "gen", char_length=1.0)
    assert geo.ffun is not None
    mesh = geo.mesh
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(ncells, dtype=np.int32))

    tags = np.where(mid[:, 0] < 0, 1, 2).astype(np.int32)
    top = mid[:, 2] >= mid[:, 2].max() - 0.3
    xbar, ybar = mid[top, 0].mean(), mid[top, 1].mean()
    quadrant = {(True, True): 7, (False, True): 8, (True, False): 9, (False, False): 10}
    for i in np.flatnonzero(top):
        tags[i] = quadrant[(bool(mid[i, 0] < xbar), bool(mid[i, 1] < ybar))]
    for tag in (7, 8, 9, 10):
        assert np.any(tags == tag), f"no cell tagged {tag}"
    cfun = dolfinx.mesh.meshtags(mesh, tdim, np.arange(ncells, dtype=np.int32), tags)

    retag = {geo.markers["LV"][0]: 30, geo.markers["RV"][0]: 20}
    retag[geo.markers["EPI"][0]] = 40
    retag[geo.markers["BASE"][0]] = 10
    ffun = dolfinx.mesh.meshtags(
        mesh,
        tdim - 1,
        geo.ffun.indices,
        np.array([retag[v] for v in geo.ffun.values], dtype=np.int32),
    )

    old = Geometry(
        mesh=mesh,
        markers={"LV": (30, 2), "RV": (20, 2), "EPI": (40, 2), "BASE": (10, 2)},
        cfun=cfun,
        ffun=ffun,
        f0=_constant_vector(mesh, "f0", 0),
        s0=_constant_vector(mesh, "s0", 1),
        n0=_constant_vector(mesh, "n0", 2),
    )
    write_format0(folder / "geometry.bp", old)
    (folder / "markers.json").write_text(json.dumps(old.markers))
    (folder / "info.json").write_text(json.dumps({"mesh_type": "rodero_like", "char_length": 1.0}))

    V = dolfinx.fem.functionspace(mesh, ("P", 1))
    celltype = dolfinx.fem.Function(V, name="celltype")
    lat = dolfinx.fem.Function(V, name="lat_ms")
    celltype.x.array[:] = np.arange(len(celltype.x.array)) % 3
    lat.interpolate(lambda x: 130.0 + 10.0 * x[2])
    for u in (celltype, lat):
        io4dolfinx.write_function(
            u=u, filename=folder / "ep_node_fields.bp", name=u.name, backend="adios2"
        )
    return RODERO_MAPPING


@pytest.fixture(scope="module")
def rodero_like(tmp_path_factory):
    """``(folder, mapping)``: see :func:`make_rodero_like`. Serial only."""
    folder = tmp_path_factory.mktemp("rodero_like")
    return folder, make_rodero_like(folder)
