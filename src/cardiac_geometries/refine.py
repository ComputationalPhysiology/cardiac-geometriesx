"""Refinement that carries a geometry's tags and fields (``geox refine``).

Each level refines the mesh uniformly (:func:`dolfinx.mesh.refine`, which keeps every child
cell on its parent's rank; for hexahedra :func:`cardiac_geometries.hexrefine.refine_hexahedra`,
each cell into 8) and carries over:

* the cell and facet tags, and any MeshTags of cells or facets in ``additional_data``, with
  :func:`dolfinx.mesh.transfer_meshtag`;
* a continuous P1 field (any block size), interpolated from the parent mesh;
* a DG0 field, each child cell taking its parent's value (on hexahedra, interpolated at the
  child's midpoint, which lies in its parent: the same value).

Anything else is refused unless it is dropped. The fibers and the ventricular coordinates are not
carried (they are computed again on the refined mesh; interpolated, they would differ from that),
and edge and vertex tags are dropped, with their markers.
"""

import logging
from collections.abc import Sequence
from typing import Any

import basix
import dolfinx
import fenicsx_compat
import numpy as np

from . import utils
from .check import describe_data
from .geometry import Geometry

logger = logging.getLogger(__name__)


def _kind(name: str, data: Any, info: dict[str, Any], tdim: int) -> str | None:
    """How a field is carried (``"tags"``, ``"p1"`` or ``"dg0"``), or None with a reason in
    the second place of the raise of the caller."""
    if isinstance(data, dolfinx.mesh.MeshTags):
        return "tags" if data.dim in (tdim, tdim - 1) else None
    if isinstance(data, dolfinx.fem.Function):
        arr = utils.element2array(data.ufl_element())
        family, degree, discontinuous = arr[0], int(arr[2]), bool(arr[3])
        if family == basix.ElementFamily.P:
            if degree == 1 and not discontinuous:
                return "p1"
            if degree == 0:
                return "dg0"
    return None


def _describe(data: Any) -> str:
    if isinstance(data, dolfinx.mesh.MeshTags):
        return f"MeshTags of dimension {data.dim}"
    if isinstance(data, dolfinx.fem.Function):
        return f"a function on {describe_data(data)}"
    return type(data).__name__


def _transfer(tags, new_mesh, parent_cell, parent_facet):
    new = dolfinx.mesh.transfer_meshtag(tags, new_mesh, parent_cell, parent_facet)
    new.name = tags.name
    return new


def refine_geometry(geometry: Geometry, levels: int, drop: Sequence[str] = ()) -> Geometry:
    """Refine `geometry` `levels` times, carrying its tags and fields.

    Parameters
    ----------
    geometry : Geometry
        The geometry to refine; it is not changed.
    levels : int
        The number of uniform refinements, at least 1.
    drop : Sequence[str]
        Names of fields of ``additional_data`` to leave out.

    Returns
    -------
    Geometry
        The refined geometry, with ``info["mesh_refinement"]`` set to the levels and dropped
        fields of every refinement it went through, this one included. Its fibers are None, and
        its info holds no ``"fibers"`` entry.

    Raises
    ------
    ValueError
        If `levels` is below 1, the mesh is of degree 2 or more (curved cells, which
        :func:`dolfinx.mesh.refine` does not refine), a name in `drop` is not a field, or a field
        that is not dropped cannot be carried: a categorical P1 field (its values do not
        interpolate), a field that is neither P1 nor DG0, or MeshTags of another dimension.
    """
    if levels < 1:
        raise ValueError(f"levels must be at least 1, got {levels}")
    mesh = geometry.mesh
    degree = int(fenicsx_compat.cmap(mesh).degree)
    if degree > 1:
        # dolfinx.mesh.refine crashes the process on such a mesh
        raise ValueError(
            f"cannot refine a mesh of degree {degree}: only meshes of degree 1 (straight cells) "
            "are refined. Generate the finer mesh directly instead"
        )
    tdim = mesh.topology.dim
    unknown = [n for n in drop if n not in geometry.additional_data]
    if unknown:
        raise ValueError(
            f"cannot drop {', '.join(map(repr, unknown))}: not a field of the geometry "
            f"(it has {', '.join(map(repr, geometry.additional_data)) or 'no fields'})"
        )
    kinds: dict[str, str] = {}
    for name, data in geometry.additional_data.items():
        if name in drop:
            continue
        info = geometry.additional_data_info.get(name, {})
        kind = _kind(name, data, info, tdim)
        if kind is None:
            raise ValueError(
                f"cannot carry {name!r} ({_describe(data)}) through a refinement: only MeshTags "
                f"of cells or facets, and P1 and DG0 fields, are carried. Pass --drop {name} "
                "to leave it out"
            )
        if kind == "p1" and "values" in info:
            raise ValueError(
                f"{name!r} is a categorical field on P1, whose values would be blended by "
                f"interpolation. Pass --drop {name} to leave it out, or compute it on DG_0 "
                "(`geox celltype --space DG_0`), which a refinement carries"
            )
        kinds[name] = kind

    if geometry.f0 is not None or geometry.s0 is not None or geometry.n0 is not None:
        logger.warning(
            "refinement does not carry the fibers: dropping them. "
            "Compute them again with `geox fibers`"
        )
    if geometry.efun is not None or geometry.vfun is not None:
        logger.warning("refinement does not carry edge and vertex tags: dropping them")
    markers = {name: m for name, m in geometry.markers.items() if int(m[1]) in (tdim - 1, tdim)}
    for name in geometry.markers.keys() - markers.keys():
        logger.warning(f"dropping the marker {name!r}, whose entities are not carried")

    cfun, ffun = geometry.cfun, geometry.ffun
    tags: dict[str, dolfinx.mesh.MeshTags] = {}
    fields: dict[str, dolfinx.fem.Function] = {}
    for n, k in kinds.items():
        d = geometry.additional_data[n]
        if isinstance(d, dolfinx.mesh.MeshTags):
            tags[n] = d
        else:
            assert isinstance(d, dolfinx.fem.Function)
            fields[n] = d
    if mesh.topology.cell_name() == "hexahedron":
        mesh, cfun, ffun, tags, fields = _refine_hexahedra(mesh, cfun, ffun, tags, fields, levels)
        return _refined(geometry, mesh, cfun, ffun, tags, fields, markers, kinds, levels, drop)
    for _ in range(levels):
        mesh.topology.create_entities(1)
        new_mesh, parent_cell, parent_facet = dolfinx.mesh.refine(
            mesh,
            partitioner=None,
            option=dolfinx.mesh.RefinementOption.parent_cell_and_facet,
        )
        assert parent_cell is not None
        new_mesh.name = mesh.name
        new_mesh.topology.create_entities(1)
        new_mesh.topology.create_connectivity(tdim - 1, tdim)
        new_mesh.topology.create_connectivity(tdim, tdim - 1)
        if cfun is not None:
            cfun = _transfer(cfun, new_mesh, parent_cell, parent_facet)
        if ffun is not None:
            ffun = _transfer(ffun, new_mesh, parent_cell, parent_facet)
        tags = {n: _transfer(t, new_mesh, parent_cell, parent_facet) for n, t in tags.items()}
        cell_map = new_mesh.topology.index_map(tdim)
        n_cells = cell_map.size_local
        cells = np.arange(n_cells, dtype=np.int32)
        # `parent_cell` is in the order the cells had before the new mesh reordered them, and
        # `original_cell_index` numbers them globally in that order (each rank kept its own),
        # from the number of cells the lower ranks own: the start of this rank's range
        offset = int(cell_map.local_range[0])
        original = np.asarray(new_mesh.topology.original_cell_index[:n_cells]) - offset
        assert original.min(initial=0) >= 0 and original.max(initial=0) < len(parent_cell)
        parent_of = parent_cell[original]
        new_fields: dict[str, dolfinx.fem.Function] = {}
        for name, f in fields.items():
            V_new = dolfinx.fem.functionspace(new_mesh, f.ufl_element())
            g = dolfinx.fem.Function(V_new, name=name)
            if kinds[name] == "p1":
                pod = dolfinx.fem.create_interpolation_data(V_new, f.function_space, cells)
                g.interpolate_nonmatching(f, cells, interpolation_data=pod)
            else:
                bs = f.function_space.dofmap.bs
                old = f.x.array.reshape(-1, bs)
                new = g.x.array.reshape(-1, bs)
                new[V_new.dofmap.list[:n_cells, 0]] = old[
                    f.function_space.dofmap.list[parent_of, 0]
                ]
            g.x.scatter_forward()
            new_fields[name] = g
        fields = new_fields
        mesh = new_mesh
    return _refined(geometry, mesh, cfun, ffun, tags, fields, markers, kinds, levels, drop)


def _refine_hexahedra(mesh, cfun, ffun, tags, fields, levels):
    """`levels` uniform refinements of a hexahedral mesh, with its tags and fields."""
    from .hexrefine import refine_hexahedra

    names = list(tags)
    for _ in range(levels):
        given = [t for t in (cfun, ffun, *tags.values()) if t is not None]
        new_mesh, carried = refine_hexahedra(mesh, given)
        it = iter(carried)
        cfun = next(it) if cfun is not None else None
        ffun = next(it) if ffun is not None else None
        tags = {n: next(it) for n in names}
        cells = np.arange(
            new_mesh.topology.index_map(new_mesh.topology.dim).size_local, dtype=np.int32
        )
        new_fields: dict[str, dolfinx.fem.Function] = {}
        for name, f in fields.items():
            # P1 is exact at the new nodes (the old field is trilinear on each parent); a DG0
            # child takes the value at its midpoint, which lies in its parent
            V_new = dolfinx.fem.functionspace(new_mesh, f.ufl_element())
            g = dolfinx.fem.Function(V_new, name=name)
            data = dolfinx.fem.create_interpolation_data(V_new, f.function_space, cells)
            g.interpolate_nonmatching(f, cells, interpolation_data=data)
            g.x.scatter_forward()
            new_fields[name] = g
        fields = new_fields
        mesh = new_mesh
    return mesh, cfun, ffun, tags, fields


def _refined(geometry, mesh, cfun, ffun, tags, fields, markers, kinds, levels, drop) -> Geometry:
    """The refined geometry, with the info of the refinement."""
    if geometry.coordinates:
        logger.warning(
            "refine does not carry the ventricular coordinates (compute them again on the "
            f"refined mesh): dropping {', '.join(map(repr, geometry.coordinates))}"
        )
    info = dict(geometry.info)
    info.pop("fibers", None)  # the fibers are not carried, so neither is how they were made
    # A geometry refined before records its levels and drops: the total is recorded
    before = info.get("mesh_refinement") or {}
    dropped = list(before.get("dropped", []))
    dropped += [n for n in drop if n not in dropped]
    info["mesh_refinement"] = {"levels": int(before.get("levels", 0)) + levels, "dropped": dropped}
    additional_data: dict[str, dolfinx.mesh.MeshTags | dolfinx.fem.Function] = {
        n: (tags[n] if k == "tags" else fields[n]) for n, k in kinds.items()
    }
    return Geometry(
        mesh=mesh,
        markers=markers,
        cfun=cfun,
        ffun=ffun,
        info=info,
        unit=geometry.unit,
        additional_data=additional_data,
        additional_data_info={
            n: dict(geometry.additional_data_info[n])
            for n in additional_data
            if n in geometry.additional_data_info
        },
        electrodes=dict(geometry.electrodes),
    )
