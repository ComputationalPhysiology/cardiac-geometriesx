"""Uniform refinement of hexahedral meshes: each hexahedron into 8, with its tags.

:func:`dolfinx.mesh.refine` refines simplices only. Here every parent entity (vertex, edge,
face, cell) gets one new node, at the trilinear map of the entity's centre (the mean of its
vertices, for straight cells), and each parent cell is split into the 8 hexahedra on its
3 x 3 x 3 nodes. The nodes are numbered globally and consistently across ranks: each rank
numbers the entities it owns, in the order vertices, edges, faces, cells, from the total of the
lower ranks, and takes the numbers of its ghosts from their owners. The refined cells then go to
:func:`dolfinx.mesh.create_mesh`, which distributes them, and cell and facet tags follow as lists
of child entities, the way a mesh file's tags are read.
"""

from __future__ import annotations

from collections.abc import Sequence

import dolfinx
import fenicsx_compat.mesh
import numpy as np

# Lattice positions (0 or 2 along x, y, z) of the vertices of a DOLFINx hexahedron, which
# numbers them in tensor order: vertex i is at (i & 1, (i >> 1) & 1, (i >> 2) & 1)
_CORNERS = 2 * np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=np.int64)
# The 8 children: offsets in the lattice, and each child's vertices in tensor order
_OFFSETS = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], dtype=np.int64)


def _global_ids(mesh: dolfinx.mesh.Mesh) -> list[np.ndarray]:
    """The global node number of every local entity of each dimension (owned and ghosts)."""
    comm = mesh.comm
    maps = [mesh.topology.index_map(d) for d in range(4)]
    owned = [m.size_local for m in maps]
    start = int(sum(comm.allgather(sum(owned))[: comm.rank]))
    ids = []
    offset = start
    for d, m in enumerate(maps):
        vector = dolfinx.la.vector(m, 1, dtype=np.int64)
        vector.array[: owned[d]] = offset + np.arange(owned[d], dtype=np.int64)
        vector.scatter_forward()
        ids.append(vector.array.copy())
        offset += owned[d]
    return ids


def _vertex_coordinates(mesh: dolfinx.mesh.Mesh) -> np.ndarray:
    mesh.topology.create_connectivity(0, 3)
    num = mesh.topology.index_map(0).size_local + mesh.topology.index_map(0).num_ghosts
    dofs = dolfinx.mesh.entities_to_geometry(mesh, 0, np.arange(num, dtype=np.int32))
    return mesh.geometry.x[dofs[:, 0]]


def _connectivity(mesh: dolfinx.mesh.Mesh, d0: int, d1: int, width: int) -> np.ndarray:
    mesh.topology.create_connectivity(d0, d1)
    return np.asarray(mesh.topology.connectivity(d0, d1).array, dtype=np.int64).reshape(-1, width)


def _lattices(mesh: dolfinx.mesh.Mesh, ids: list[np.ndarray], cells: np.ndarray) -> np.ndarray:
    """The global node numbers of the 3 x 3 x 3 nodes of each cell in `cells`, (n, 3, 3, 3),
    indexed by lattice position."""
    cv = _connectivity(mesh, 3, 0, 8)[cells]
    lattice = np.empty((len(cells), 3, 3, 3), dtype=np.int64)
    rows = np.arange(len(cells))
    for i in range(8):
        x, y, z = _CORNERS[i]
        lattice[:, x, y, z] = ids[0][cv[:, i]]
    for dim, width in ((1, 12), (2, 6)):
        nv = 2 if dim == 1 else 4
        entities = _connectivity(mesh, 3, dim, width)[cells]
        ev = _connectivity(mesh, dim, 0, nv)
        for k in range(width):
            vertices = ev[entities[:, k]]  # (n, nv)
            # the local number of each of the entity's vertices in its cell
            local = np.argmax(vertices[:, :, None] == cv[:, None, :], axis=2)
            centre = _CORNERS[local].sum(axis=1) // nv
            lattice[rows, centre[:, 0], centre[:, 1], centre[:, 2]] = ids[dim][entities[:, k]]
    lattice[:, 1, 1, 1] = ids[3][cells]
    return lattice


def _children(lattice: np.ndarray) -> np.ndarray:
    """The 8 children of each cell, (n, 8, 8): global node numbers in tensor order."""
    n = len(lattice)
    children = np.empty((n, 8, 8), dtype=np.int64)
    for c, (a, b, d) in enumerate(_OFFSETS):
        for v, (i, j, k) in enumerate(_OFFSETS):
            children[:, c, v] = lattice[:, a + i, b + j, d + k]
    return children


def _face_children(
    mesh: dolfinx.mesh.Mesh, ids: list[np.ndarray], facets: np.ndarray
) -> np.ndarray:
    """The 4 child quadrilaterals of each facet in `facets`, (n, 4, 4): global node numbers in
    tensor order, from the lattice of a local cell of the facet."""
    if len(facets) == 0:
        return np.empty((0, 4, 4), dtype=np.int64)
    mesh.topology.create_connectivity(2, 3)
    f_to_c = mesh.topology.connectivity(2, 3)
    cells = np.array([f_to_c.links(f)[0] for f in facets], dtype=np.int64)
    lattice = _lattices(mesh, ids, cells)
    fv = _connectivity(mesh, 2, 0, 4)[facets]
    cv = _connectivity(mesh, 3, 0, 8)[cells]
    local = np.argmax(fv[:, :, None] == cv[:, None, :], axis=2)  # (n, 4)
    positions = _CORNERS[local]  # (n, 4, 3)
    out = np.empty((len(facets), 4, 4), dtype=np.int64)
    for r in range(len(facets)):
        axis = int(np.flatnonzero(np.all(positions[r] == positions[r][0], axis=0))[0])
        plane = np.take(lattice[r], positions[r][0, axis], axis=axis)  # (3, 3)
        for c, (a, b) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
            out[r, c] = [plane[a, b], plane[a + 1, b], plane[a, b + 1], plane[a + 1, b + 1]]
    return out


def _check(mesh: dolfinx.mesh.Mesh) -> None:
    if mesh.topology.cell_name() != "hexahedron":
        raise ValueError(
            f"refine_hexahedra refines hexahedra, got {mesh.topology.cell_name()} cells"
        )
    degree = int(fenicsx_compat.cmap(mesh).degree)
    if degree > 1:
        raise ValueError(
            f"cannot refine a mesh of degree {degree}: only meshes of degree 1 (straight cells) "
            "are refined. Generate the finer mesh directly instead"
        )


def refine_hexahedra(
    mesh: dolfinx.mesh.Mesh, tags: Sequence[dolfinx.mesh.MeshTags]
) -> tuple[dolfinx.mesh.Mesh, list[dolfinx.mesh.MeshTags]]:
    """Refine a hexahedral mesh uniformly: each cell into 8.

    Parameters
    ----------
    mesh : dolfinx.mesh.Mesh
        A mesh of hexahedra of degree 1.
    tags : Sequence[dolfinx.mesh.MeshTags]
        Cell or facet tags of `mesh`.

    Returns
    -------
    tuple[dolfinx.mesh.Mesh, list[dolfinx.mesh.MeshTags]]
        The refined mesh (same name, and ghosted if `mesh` is), and the tags on it, in the
        order given, with the same names, dimensions and values: a child cell has its parent's
        tag, a child facet its parent facet's.

    Raises
    ------
    ValueError
        If the cells are not hexahedra, the mesh is of degree 2 or more, or a tag is of another
        dimension.
    """
    _check(mesh)
    tdim = 3
    for t in tags:
        if t.dim not in (tdim, tdim - 1):
            raise ValueError(f"refine_hexahedra carries cell and facet tags, not dimension {t.dim}")
    for d in (1, 2):
        mesh.topology.create_entities(d)
    ids = _global_ids(mesh)

    # The coordinates of the new nodes this rank owns, in the order of their numbers
    xv = _vertex_coordinates(mesh)
    owned = [mesh.topology.index_map(d).size_local for d in range(4)]
    x = [xv[: owned[0]]]
    for d, nv in ((1, 2), (2, 4), (3, 8)):
        ev = _connectivity(mesh, d, 0, nv)[: owned[d]]
        x.append(xv[ev].mean(axis=1))
    coordinates = np.vstack(x)[:, : mesh.geometry.dim]

    cells = np.arange(owned[3], dtype=np.int64)
    children = _children(_lattices(mesh, ids, cells))  # (n, 8, 8)
    ghosted = mesh.topology.index_map(tdim).num_ghosts > 0
    domain = mesh.ufl_domain()
    assert domain is not None
    # Through fenicsx-compat: DOLFINx <= 0.11 takes the ghost mode in the partitioner
    new = fenicsx_compat.mesh.create_mesh(
        mesh.comm,
        children.reshape(-1, 8),
        domain.ufl_coordinate_element(),  # a new ufl.Mesh: sharing the parent's mixes them up
        coordinates,
        ghost_mode=dolfinx.mesh.GhostMode.shared_facet if ghosted else dolfinx.mesh.GhostMode.none,
    )
    new.name = mesh.name

    new_tags = []
    for t in tags:
        n = mesh.topology.index_map(t.dim).size_local
        keep = t.indices < n
        indices, values = t.indices[keep], t.values[keep]
        if t.dim == tdim:
            entities = children[indices].reshape(-1, 8)
            child_values = np.repeat(values, 8)
        else:
            entities = _face_children(mesh, ids, indices.astype(np.int64)).reshape(-1, 4)
            child_values = np.repeat(values, 4)
            new.topology.create_entities(t.dim)
            new.topology.create_connectivity(t.dim, tdim)
        local, local_values = dolfinx.io.distribute_entity_data(
            new, t.dim, entities.astype(np.int64), child_values.astype(t.values.dtype)
        )
        tagged = dolfinx.mesh.meshtags_from_entities(
            new,
            t.dim,
            dolfinx.graph.adjacencylist(local),
            local_values,
        )
        tagged.name = t.name
        new_tags.append(tagged)
    return new, new_tags
