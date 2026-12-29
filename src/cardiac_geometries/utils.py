import pickle
import tempfile
import typing
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

from mpi4py import MPI

import basix
import dolfinx
import fenicsx_compat
import numpy as np
import numpy.typing as npt
from structlog import get_logger
from ufl.finiteelement import AbstractFiniteElement

logger = get_logger()

quads = ("Quadrature", "Q", "Quad", "quadrature", "q", "quad")
QUADNR = 42

CELL_TYPES = ("tetrahedron", "hexahedron")
CELL_TYPES_2D = CELL_TYPES + ("triangle", "quadrilateral")
MESH_BACKENDS = ("gmsh", "numpy")
MAX_HEX_ORDER = 2


def is_hexahedral(cell_type: str) -> bool:
    """Whether ``cell_type`` names hexahedra (or, in 2D, quadrilaterals)."""
    return cell_type in ("hexahedron", "quadrilateral")


def mesh_options(
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
    order: int = 1,
    tdim: int = 3,
) -> dict[str, str | None]:
    """Check the cell type and mesh backend, and give core's keyword arguments.

    Tetrahedra stay on gmsh unless a backend is named; for hexahedra the backend
    is left to core (``None``).

    Parameters
    ----------
    cell_type : str
        ``"tetrahedron"`` or ``"hexahedron"``. In 2D (``tdim=2``) also
        ``"triangle"`` and ``"quadrilateral"``, which core treats as the same.
    mesh_backend : str | None
        ``"gmsh"``, ``"numpy"`` or ``None``.
    order : int
        The mesh order. Hexahedra go up to order 2.
    tdim : int
        The topological dimension of the generator.

    Returns
    -------
    dict[str, str | None]
        ``{"cell_type": ..., "mesh_backend": ...}`` to pass to core.
    """
    allowed = CELL_TYPES_2D if tdim == 2 else CELL_TYPES
    if cell_type not in allowed:
        raise ValueError(f"cell_type must be one of {allowed}, got {cell_type!r}")
    if mesh_backend is not None and mesh_backend not in MESH_BACKENDS:
        raise ValueError(
            f"mesh_backend must be one of {MESH_BACKENDS} or None, got {mesh_backend!r}"
        )
    hexahedral = is_hexahedral(cell_type)
    if hexahedral and order > MAX_HEX_ORDER:
        raise ValueError(
            f"order {order} is not supported for hexahedra "
            "(core's structured meshes go up to order 2)"
        )
    if mesh_backend is None and not hexahedral:
        mesh_backend = "gmsh"
    return {"cell_type": cell_type, "mesh_backend": mesh_backend}


def parse_element(
    space_string: str, mesh: dolfinx.mesh.Mesh, dim: int, discontinuous: bool = False
) -> basix.ufl._ElementBase:
    """
    Parse a string representation of a basix element family
    """

    family_str, degree_str = space_string.split("_")
    kwargs: dict[str, typing.Any] = {"degree": int(degree_str), "cell": mesh.basix_cell()}
    if dim > 1:
        if family_str in quads:
            kwargs["value_shape"] = (dim,)
        else:
            kwargs["shape"] = (dim,)

    el: basix.ufl._ElementBase
    if family_str in ["Lagrange", "P", "CG"]:
        el = basix.ufl.element(family=basix.ElementFamily.P, discontinuous=discontinuous, **kwargs)
    elif family_str in ["Discontinuous Lagrange", "DG", "dP"]:
        el = basix.ufl.element(family=basix.ElementFamily.P, discontinuous=True, **kwargs)

    elif family_str in quads:
        el = basix.ufl.quadrature_element(scheme="default", **kwargs)
    else:
        families = list(basix.ElementFamily.__members__.keys())
        msg = f"Unknown element family: {family_str!r}, available families: {families}"
        raise ValueError(msg)
    return el


def space_from_string(
    space_string: str, mesh: dolfinx.mesh.Mesh, dim: int, discontinuous: bool = False
) -> dolfinx.fem.FunctionSpace:
    """
    Constructed a finite elements space from a string
    representation of the space

    Arguments
    ---------
    space_string : str
        A string on the form {family}_{degree} which
        determines the space. Example 'Lagrange_1'.
    mesh : df.Mesh
        The mesh
    dim : int
        1 for scalar space, 3 for vector space.
    discontinuous: bool
        If true force element to be discontinuous, by default False
    """
    el = parse_element(space_string, mesh, dim, discontinuous=discontinuous)
    return dolfinx.fem.functionspace(mesh, el)


def as_basix_element(el: AbstractFiniteElement) -> basix.ufl._ElementBase:
    """`el`, typed as the basix element that every element in dolfinx is. UFL declares
    ``ufl_element()`` as its abstract class, which has no family, degree or continuity."""
    return typing.cast(basix.ufl._ElementBase, el)


def element2array(el: AbstractFiniteElement) -> np.ndarray:
    """The element `el` as an array: its family, cell type, degree and whether it is
    discontinuous, then the rank of its value shape and the shape's extents (``0`` for a
    scalar, ``1, 3`` for a 3-vector). :func:`array2element` reads it back."""
    el = as_basix_element(el)
    shape = tuple(int(n) for n in el.reference_value_shape)
    if el.family_name in quads:
        head = [QUADNR, int(el.cell_type), int(el.degree), 0]
    else:
        head = [
            int(el.basix_element.family),
            int(el.cell_type),
            int(el.degree),
            int(el.basix_element.discontinuous),
        ]
    return np.array([*head, len(shape), *shape], dtype=np.uint8)


_E = typing.TypeVar("_E", bound=IntEnum)


def number2Enum(num: int, enum: Iterable[_E]) -> _E:
    for e in enum:
        if int(e) == num:
            return e
    raise ValueError(f"Invalid value {num} for enum {enum}")


def array2element(arr: np.ndarray) -> basix.ufl._ElementBase:
    """The element that :func:`element2array` wrote as `arr`. An array of four entries,
    written before the value shape was recorded, is a 3-vector."""
    cell_type = number2Enum(arr[1], basix.CellType)
    degree = int(arr[2])
    discontinuous = bool(arr[3])
    shape = (3,) if len(arr) == 4 else tuple(int(n) for n in arr[5 : 5 + int(arr[4])])
    if arr[0] == QUADNR:
        return basix.ufl.quadrature_element(
            scheme="default", degree=degree, value_shape=shape, cell=cell_type
        )
    else:
        family = number2Enum(arr[0], basix.ElementFamily)
        return basix.ufl.element(
            family=family,
            cell=cell_type,
            degree=degree,
            discontinuous=discontinuous,
            shape=shape,
            lagrange_variant=basix.LagrangeVariant.unset,
        )


@lru_cache
def array2functionspace(mesh: dolfinx.mesh.Mesh, arr: np.ndarray) -> dolfinx.fem.FunctionSpace:
    el = array2element(arr)
    return dolfinx.fem.functionspace(mesh, el)


def handle_mesh_name(mesh_name: str = "") -> Path:
    if mesh_name == "":
        fd, mesh_name = tempfile.mkstemp(suffix=".msh")
    return Path(mesh_name).with_suffix(".msh")


def json_serial(obj):
    """``default=`` of ``json.dump``: numpy integers, floats and bools stay numbers, arrays
    become lists, and anything else is written as its string."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (np.ndarray)):
        return obj.tolist()
    else:
        try:
            return str(obj)
        except Exception:
            raise TypeError("Type %s not serializable" % type(obj))


class GMshGeometry(NamedTuple):
    mesh: dolfinx.mesh.Mesh
    cfun: dolfinx.mesh.MeshTags | None
    ffun: dolfinx.mesh.MeshTags | None
    efun: dolfinx.mesh.MeshTags | None
    vfun: dolfinx.mesh.MeshTags | None
    markers: dict[str, tuple[int, int]]


def tag_dimensions(tdim: int) -> list[tuple[str, str, int]]:
    """The tags of a mesh of topological dimension `tdim` and the dimension of
    their entities. A mesh of dimension 2 has no edge tags: its edges are its
    facets."""
    tags = [("cfun", "Cell tags", tdim), ("ffun", "Facet tags", tdim - 1)]
    if tdim == 3:
        tags.append(("efun", "Edge tags", 1))
    tags.append(("vfun", "Vertex tags", 0))
    return tags


def read_mesh(
    comm,
    filename: str | Path,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
) -> tuple[dolfinx.mesh.Mesh, dict[str, dolfinx.mesh.MeshTags]]:
    tags = {}
    with dolfinx.io.XDMFFile(comm, filename, "r") as xdmf:
        mesh = xdmf.read_mesh(name="Mesh", ghost_mode=ghost_mode)
        for var, name, dim in tag_dimensions(mesh.topology.dim):
            mesh.topology.create_connectivity(dim, mesh.topology.dim)
            try:
                tags[var] = xdmf.read_meshtags(mesh, name=name)
            except (RuntimeError, IndexError):
                # A missing grid raises RuntimeError in older versions of dolfinx
                # and IndexError in newer ones
                continue

    return mesh, tags


def gmsh2dolfin(
    comm: MPI.Comm,
    msh_file,
    rank: int = 0,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    gdim: int = 3,
    write_xdmf: bool = True,
) -> GMshGeometry:
    logger.debug(f"Convert file {msh_file} to dolfin")
    outdir = Path(msh_file).parent
    outdir.mkdir(parents=True, exist_ok=True)

    import gmsh

    if comm.rank == rank:
        gmsh.initialize()
        gmsh.model.add("Mesh from file")
        gmsh.merge(str(msh_file))
    mesh_data = fenicsx_compat.model_to_mesh(
        gmsh.model, comm, rank, gdim=gdim, ghost_mode=ghost_mode
    )
    if comm.rank == rank:
        gmsh.finalize()

    mesh = mesh_data.mesh
    markers_ = mesh_data.physical_groups
    ct = mesh_data.cell_tags
    tdim = mesh.topology.dim
    if ct is None:
        ct = dolfinx.mesh.meshtags(
            mesh, tdim, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        )

    ft = mesh_data.facet_tags
    if ft is None:
        ft = dolfinx.mesh.meshtags(
            mesh, tdim - 1, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        )

    if hasattr(mesh_data, "edge_tags"):
        ridge_tags = mesh_data.edge_tags  # type: ignore[attr-defined]
    else:
        ridge_tags = mesh_data.ridge_tags
    if hasattr(mesh_data, "vertex_tags"):
        peak_tags = mesh_data.vertex_tags  # type: ignore[attr-defined]
    else:
        peak_tags = mesh_data.peak_tags

    # The ridges are the edges of a 3D mesh but the vertices of a 2D one
    et: dolfinx.mesh.MeshTags | None
    if tdim == 3:
        et, vt = ridge_tags, peak_tags
        if et is None:
            et = dolfinx.mesh.meshtags(
                mesh, 1, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
            )
    else:
        et, vt = None, ridge_tags
    if vt is None:
        vt = dolfinx.mesh.meshtags(
            mesh, 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        )

    markers = {k: (v[1], v[0]) for k, v in markers_.items()}

    mesh.name = "Mesh"
    ct.name = "Cell tags"
    ft.name = "Facet tags"
    if et is not None:
        et.name = "Edge tags"
    vt.name = "Vertex tags"

    if write_xdmf:
        save_mesh_to_xdmf(comm, outdir / "mesh.xdmf", mesh, ct, ft, et, vt)

    return GMshGeometry(mesh, ct, ft, et, vt, markers)


def extract_submesh(
    mesh: dolfinx.mesh.Mesh,
    cfun: dolfinx.mesh.MeshTags,
    ffun: dolfinx.mesh.MeshTags,
    cell_markers: Iterable[int],
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, npt.NDArray[np.int32]]:
    """Create a submesh of the cells tagged with any of `cell_markers`.

    Returns the submesh, the facet tags of `ffun` on the submesh, and the
    parent cell of each (owned and ghost) cell of the submesh.
    """
    tdim = mesh.topology.dim
    fdim = tdim - 1
    cells = np.unique(np.hstack([cfun.find(m) for m in cell_markers])).astype(np.int32)
    submesh, cell_map, vertex_map, _ = dolfinx.mesh.create_submesh(mesh, tdim, cells)

    parent_cells = fenicsx_compat.submesh_to_parent(cell_map)
    parent_vertices = fenicsx_compat.submesh_to_parent(vertex_map)

    # Match the facets of the submesh to the tagged facets of the parent by their vertices
    facet_type = dolfinx.cpp.mesh.cell_entity_type(mesh.topology.cell_type, fdim, 0)
    num_facet_vertices = dolfinx.cpp.mesh.cell_num_vertices(facet_type)
    mesh.topology.create_connectivity(fdim, 0)
    parent_f2v = mesh.topology.connectivity(fdim, 0).array.reshape(-1, num_facet_vertices)
    tagged = np.sort(parent_f2v[ffun.indices], axis=1)
    tag_of = dict(zip(map(tuple, tagged), ffun.values))

    submesh.topology.create_entities(fdim)
    submesh.topology.create_connectivity(fdim, tdim)
    facet_imap = submesh.topology.index_map(fdim)
    num_facets = facet_imap.size_local + facet_imap.num_ghosts
    sub_f2v = submesh.topology.connectivity(fdim, 0).array.reshape(-1, num_facet_vertices)
    sub_facets = np.sort(parent_vertices[sub_f2v[:num_facets]], axis=1)
    values = np.array([tag_of.get(tuple(f), -1) for f in sub_facets], dtype=np.int32)
    indices = np.flatnonzero(values >= 0).astype(np.int32)
    sub_ffun = dolfinx.mesh.meshtags(submesh, fdim, indices, values[indices])
    sub_ffun.name = ffun.name

    return submesh, sub_ffun, parent_cells


def transfer_to_parent(
    u_sub: dolfinx.fem.Function,
    V: dolfinx.fem.FunctionSpace,
    parent_cells: npt.NDArray[np.int32],
) -> dolfinx.fem.Function:
    """Copy a function on a submesh into `V` on the parent mesh, cell by cell.

    `V` must use the same element as the space of `u_sub`, and `parent_cells` is
    the parent cell of each cell of the submesh (see `extract_submesh`). The
    degrees of freedom of the parent outside the submesh are zero. The local
    dofs are copied as is, which is exact for elements whose dofs do not need
    permuting between the meshes, such as Lagrange of degree at most 2 and
    quadrature elements.
    """
    u_sub.x.scatter_forward()
    u = dolfinx.fem.Function(V, name=u_sub.name)
    # Count the number of writes to each dof, as a dof shared between processes
    # may only be written to on some of them
    count = dolfinx.fem.Function(V)
    bs = V.dofmap.bs
    sub_dofs = u_sub.function_space.dofmap.list[: len(parent_cells)]
    parent_dofs = V.dofmap.list[parent_cells]
    for b in range(bs):
        u.x.array[parent_dofs * bs + b] = u_sub.x.array[sub_dofs * bs + b]
        count.x.array[parent_dofs * bs + b] = 1.0
    u.x.scatter_reverse(dolfinx.la.InsertMode.add)
    count.x.scatter_reverse(dolfinx.la.InsertMode.add)
    num_owned = V.dofmap.index_map.size_local * bs
    written = count.x.array[:num_owned] > 0
    u.x.array[:num_owned][written] /= count.x.array[:num_owned][written]
    u.x.scatter_forward()
    return u


@contextmanager
def _named(obj, name: str):
    """`obj` (a mesh or tags) under `name` for the duration, then under its own name again."""
    own = obj.name
    obj.name = name
    try:
        yield obj
    finally:
        obj.name = own


def save_mesh_to_xdmf(
    comm: MPI.Comm,
    fname: Path,
    mesh: dolfinx.mesh.Mesh,
    ct: dolfinx.mesh.MeshTags | None,
    ft: dolfinx.mesh.MeshTags | None,
    et: dolfinx.mesh.MeshTags | None,
    vt: dolfinx.mesh.MeshTags | None,
):
    """Write `mesh` and its tags to the XDMF file `fname`, as :func:`read_mesh` reads them.

    The mesh is written as ``Mesh`` and the tags as ``Cell tags``, ``Facet tags``, ``Edge tags``
    and ``Vertex tags``, whatever their own names, which are kept: tags made with dolfinx's
    default name all share it, and would overwrite each other's data in the file.
    """
    domain = mesh.ufl_domain()
    assert domain is not None
    if as_basix_element(domain.ufl_coordinate_element()).degree > 2:
        # XDMF cannot represent cells of higher order, but they are saved to geometry.bp
        logger.info(f"Skip saving {fname}: XDMF only supports meshes of order at most 2")
        return
    tdim = mesh.topology.dim
    names = {dim: name for _, name, dim in tag_dimensions(tdim)}
    with dolfinx.io.XDMFFile(comm, fname, "w") as xdmf, _named(mesh, "Mesh"):
        xdmf.write_mesh(mesh)
        for tags in (ct, ft, et, vt):
            if tags is None:
                continue
            mesh.topology.create_connectivity(tags.dim, tdim)
            with _named(tags, names[tags.dim]):
                xdmf.write_meshtags(
                    tags, mesh.geometry, geometry_xpath="/Xdmf/Domain/Grid[@Name='Mesh']/Geometry"
                )


def create_xdmf_pointcloud(filename: Path, us: typing.Sequence[dolfinx.fem.Function]) -> None:
    # Adopted from https://gist.github.com/jorgensd/8bae61ad7a0c211570dff0116a68a356
    if len(us) == 0:
        return

    import adios2

    u = us[0]
    points = u.function_space.tabulate_dof_coordinates()
    h5name = filename.with_suffix(".h5")

    bs = u.function_space.dofmap.index_map_bs
    comm = u.function_space.mesh.comm
    num_dofs_global = u.function_space.dofmap.index_map.size_global
    num_dofs_local = u.function_space.dofmap.index_map.size_local
    local_range = np.array(u.function_space.dofmap.index_map.local_range, dtype=np.int64)

    # Write XDMF on rank 0
    if comm.rank == 0:
        xdmf = ET.Element("XDMF")
        xdmf.attrib["Version"] = "3.0"
        xdmf.attrib["xmlns:xi"] = "http://www.w3.org/2001/XInclude"
        domain = ET.SubElement(xdmf, "Domain")
        grid = ET.SubElement(domain, "Grid")
        grid.attrib["GridType"] = "Uniform"
        grid.attrib["Name"] = "Point Cloud"
        topology = ET.SubElement(grid, "Topology")
        topology.attrib["NumberOfElements"] = str(num_dofs_global)
        topology.attrib["TopologyType"] = "PolyVertex"
        topology.attrib["NodesPerElement"] = "1"
        geometry = ET.SubElement(grid, "Geometry")
        geometry.attrib["GeometryType"] = "XY" if points.shape[1] == 2 else "XYZ"
        for u in us:
            it0 = ET.SubElement(geometry, "DataItem")
            it0.attrib["Dimensions"] = f"{num_dofs_global} {points.shape[1]}"
            it0.attrib["Format"] = "HDF"
            it0.text = f"{h5name.name}:/Step0/Points"
            attrib = ET.SubElement(grid, "Attribute")
            attrib.attrib["Name"] = u.name
            if bs == 1:
                attrib.attrib["AttributeType"] = "Scalar"
            else:
                attrib.attrib["AttributeType"] = "Vector"
            attrib.attrib["Center"] = "Node"
            it1 = ET.SubElement(attrib, "DataItem")
            it1.attrib["Dimensions"] = f"{num_dofs_global} {bs}"
            it1.attrib["Format"] = "HDF"
            it1.text = f"{h5name.name}:/Step0/Values_{u.name}"
        text = [
            '<?xml version="1.0"?>\n<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>\n',
            ET.tostring(xdmf, encoding="unicode"),
        ]
        filename.write_text("".join(text))
    # Create ADIOS2 reader
    # start = time.perf_counter()
    adios = adios2.ADIOS(comm)
    io = adios.DeclareIO("Point cloud writer")
    io.SetEngine("HDF5")
    outfile = io.Open(h5name.as_posix(), adios2.Mode.Write)
    points_out = points[:num_dofs_local, :]

    pointvar = io.DefineVariable(
        "Points",
        points_out,
        shape=[num_dofs_global, points.shape[1]],
        start=[local_range[0], 0],
        count=[num_dofs_local, points.shape[1]],
    )
    outfile.Put(pointvar, points_out)
    for u in us:
        data = u.x.array[: num_dofs_local * bs].reshape(-1, bs)

        valuevar = io.DefineVariable(
            f"Values_{u.name}",
            data,
            shape=[num_dofs_global, bs],
            start=[local_range[0], 0],
            count=[num_dofs_local, bs],
        )
        outfile.Put(valuevar, data)
    outfile.PerformPuts()
    outfile.Close()
    assert adios.RemoveIO("Point cloud writer")


class BaseData(NamedTuple):
    centroid: npt.NDArray[np.float64]
    vector: npt.NDArray[np.float64]
    normal: npt.NDArray[np.float64]


def _mesh_centroid(mesh: dolfinx.mesh.Mesh) -> npt.NDArray[np.float64]:
    """The mean of the mesh's geometry nodes, each counted once (on the rank that owns it), so
    the same on any number of ranks."""
    n_owned = mesh.geometry.index_map().size_local
    total = mesh.comm.allreduce(mesh.geometry.x[:n_owned, :3].sum(axis=0), op=MPI.SUM)
    count = mesh.comm.allreduce(n_owned, op=MPI.SUM)
    return np.asarray(total, dtype=np.float64) / count


def compute_base_data(
    mesh: dolfinx.mesh.Mesh,
    facet_tags: dolfinx.mesh.MeshTags,
    marker,
) -> BaseData:
    """Compute the centroid, vector and normal of the base

    The normal is that of the plane fitted through the midpoints of the base facets, and it
    points **into the heart**: from the base centroid towards the mesh's centroid (the mean of
    its nodes). The sign is therefore a property of the geometry, the same on any number of
    ranks. The vector lies in the plane. Collective: every rank must call it.

    Parameters
    ----------
    mesh : dolfinx.mesh.Mesh
        The mesh
    facet_tags : dolfinx.mesh.MeshTags
        The facet tags
    marker : _type_
        Marker for the base

    Returns
    -------
    BaseData
        NamedTuple containing the centroid, vector and normal of the base
    """
    fdim = mesh.topology.dim - 1
    base_facets = facet_tags.find(marker)
    # a facet on the boundary between ranks is in every sharing rank's tags: count it once
    base_facets = base_facets[base_facets < mesh.topology.index_map(fdim).size_local]
    base_midpoints = mesh.comm.gather(
        dolfinx.mesh.compute_midpoints(mesh, fdim, base_facets),
        root=0,
    )
    mesh_centroid = _mesh_centroid(mesh)
    base_vector = np.zeros(3)
    base_centroid = np.zeros(3)
    base_normal = np.zeros(3)
    if mesh.comm.rank == 0:
        assert base_midpoints is not None
        bm = np.concatenate(base_midpoints)
        base_centroid = bm.mean(axis=0)
        base_points_centered = bm - base_centroid
        u, s, vh = np.linalg.svd(base_points_centered)
        base_normal = vh[-1, :]
        # The SVD's sign is arbitrary (and depends on the order of the midpoints, so on the
        # number of ranks): point the normal into the heart
        if (mesh_centroid - base_centroid) @ base_normal < 0:
            base_normal = -base_normal
        # Initialize vector to be used for cross product
        vector_init = np.array([0, 1, 0])

        # If the normal is parallel to the initial vector, change the initial vector
        if np.allclose(np.abs(base_normal), np.abs(vector_init)):
            vector_init = np.array([0, 0, 1])

        # Find two vectors in the plane, orthogonal to the normal
        vector = np.cross(base_normal, vector_init)
        base_vector = np.cross(base_normal, vector)

    base_centroid = mesh.comm.bcast(base_centroid, root=0)
    base_vector = mesh.comm.bcast(base_vector, root=0)
    base_normal = mesh.comm.bcast(base_normal, root=0)
    return BaseData(centroid=base_centroid, vector=base_vector, normal=base_normal)


def _half_turn(normal: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The rotation by 180 degrees about an axis perpendicular to `normal` (a unit vector), which
    takes `normal` to its opposite: ``2 a a^T - I`` with a unit ``a`` perpendicular to it.

    ``a`` is perpendicular to the coordinate axis least aligned with `normal`, the first of
    those within round-off of it, so that a normal along an axis, whose other components are
    round-off, gives the same turn on any number of ranks."""
    magnitude = np.abs(normal)
    axis = np.zeros(3)
    axis[np.flatnonzero(magnitude <= magnitude.min() + 1e-8)[0]] = 1.0
    a = np.cross(normal, axis)
    a /= np.linalg.norm(a)
    return 2.0 * np.outer(a, a) - np.eye(3)


def rotate_geometry_and_fields(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    base_marker: int,
    target_normal: typing.Sequence[float] = tuple((1.0, 0.0, 0.0)),
    fields: typing.Sequence[dolfinx.fem.Function] | None = None,
) -> tuple[dolfinx.mesh.Mesh, np.ndarray, list[dolfinx.fem.Function]]:
    """Rotate the mesh and the vector fields so that the base normal (:func:`compute_base_data`,
    which points into the heart) points along `target_normal`, by default +x.

    The mesh's coordinates and the fields' values are changed in place. Returns the mesh, the
    rotation matrix ``R`` (``x_new = R x``) and the rotated fields (those of block size 3).
    Collective: every rank must call it.
    """
    if fields is None:
        fs: list[dolfinx.fem.Function] = []
    else:
        fs = list(fields)
    # Compute current base normal
    # We use pulse's built-in helper to find the normal of the surface marked as base
    base_data = compute_base_data(mesh, ffun, base_marker)
    current_normal = base_data.normal

    # Create rotation matrix
    R_matrix = np.eye(3)
    target_normal_normalized: np.ndarray = np.array(target_normal) / np.linalg.norm(target_normal)

    # Compute Rotation Matrix
    # We find the rotation that aligns current_normal to target_normal
    if np.allclose(current_normal, target_normal_normalized):
        logger.info("Geometry already aligned.")
        return mesh, R_matrix, fs

    # The formula below is singular for opposite vectors: turn half way round instead
    if np.allclose(current_normal, -target_normal_normalized):
        R_matrix = _half_turn(current_normal)
    else:
        # Calculate cross product and angle
        v = np.cross(current_normal, target_normal_normalized)
        s = np.linalg.norm(v)
        c = np.dot(current_normal, target_normal_normalized)

        if s > 1e-8:
            # Skew-symmetric cross-product matrix of v
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R_matrix = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2))

    new_fields = []
    for f in fs:
        # Ensure it is a vector function
        bs = f.function_space.dofmap.bs
        if bs != 3:
            continue

        # Get underlying array
        values = f.x.array
        # Reshape to (Num_DOFs, 3)
        num_dofs = len(values) // 3
        vectors = values.reshape((num_dofs, 3))

        # Rotate vectors: v_new = R * v_old
        vectors_rotated = vectors @ R_matrix.T

        # Assign back
        f.x.array[:] = vectors_rotated.flatten()
        new_fields.append(f)

    # Rotate Mesh Coordinates
    # geometry.x is N x 3. We apply x_new = R * x_old^T -> x_new^T = x_old * R^T
    coords = mesh.geometry.x[:, :3]

    mesh.geometry.x[:, :3] = coords @ R_matrix.T

    logger.info(f"Rotated geometry. Base normal {current_normal} aligned to {target_normal}")
    logger.debug(f"Rotation matrix:\n{R_matrix}")
    return mesh, R_matrix, new_fields


def _portable(error: BaseException) -> BaseException:
    """`error` if it can be pickled, else a `RuntimeError` naming its type and message."""
    try:
        pickle.dumps(error)
    except Exception:
        return RuntimeError(f"{type(error).__name__}: {error}")
    return error


@contextmanager
def on_rank0(comm: MPI.Comm, cleanup: Callable[[], None] | None = None):
    """Run a block on rank 0 and make every rank learn whether it succeeded.

    Use it as ``with on_rank0(comm) as active:`` and write the body as ``if active: ...``
    (`active` is True on rank 0 only; a ``with`` cannot skip its body). On leaving, every
    rank takes part in one collective. If rank 0's body raised, `cleanup` (if given) runs on
    every rank and the exception is raised on every rank: rank 0 re-raises its own, the
    others a copy. Otherwise it is a barrier. An exception raised in the body on another
    rank is re-raised there after the collective, so it cannot leave the others waiting.
    """
    error: BaseException | None = None
    try:
        yield comm.rank == 0
    except BaseException as e:
        error = e
    portable = _portable(error) if comm.rank == 0 and error is not None else None
    root_error = comm.bcast(portable, root=0)
    if root_error is not None:
        if cleanup is not None:
            cleanup()
        if comm.rank == 0 and portable is error:
            raise error  # type: ignore[misc]
        raise root_error from error
    if error is not None:
        if cleanup is not None:
            cleanup()
        raise error
