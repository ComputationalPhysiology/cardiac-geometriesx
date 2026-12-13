"""Loader of the reference data in ``tests/data/integration`` (made by
``tests/data/make_integration_references.py`` with the released fenicsx-ldrb and
cardiac-geometriesx): ``load(name, comm)`` rebuilds the mesh and the facet tags on any number of
ranks. Expected values are stored by original index: index the cell data with
``mesh.topology.original_cell_index`` and the P1 data with ``mesh.geometry.input_global_indices``
(or use ``Reference.cell_values`` and ``Reference.vertex_values``)."""

import json
from dataclasses import dataclass
from pathlib import Path

import basix.ufl
import dolfinx
import numpy as np
import ufl

DATA = Path(__file__).parent / "data"
NAMES = ("ukb_biv_10", "ukb_biv_clipped_10", "lv_ellipsoid")


@dataclass
class Reference:
    mesh: dolfinx.mesh.Mesh
    ffun: dolfinx.mesh.MeshTags
    markers: dict[str, tuple[int, int]]
    landmarks: dict | None
    expected: dict[str, np.ndarray]
    params: dict
    signatures: dict[str, str]

    def cell_values(self, name: str) -> np.ndarray:
        """Expected cell data of the cells of this rank (``mesh.topology.original_cell_index``)."""
        topology = self.mesh.topology
        n = topology.index_map(topology.dim).size_local
        return self.expected[name][topology.original_cell_index[:n]]

    def vertex_values(self, name: str) -> np.ndarray:
        """Expected P1 data at the geometry nodes of this rank
        (``mesh.geometry.input_global_indices``)."""
        return self.expected[name][self.mesh.geometry.input_global_indices]


def _key(facets: np.ndarray, n: int) -> np.ndarray:
    facets = np.sort(facets, axis=1).astype(np.int64)
    return (facets[:, 0] * n + facets[:, 1]) * n + facets[:, 2]


def load(name: str, comm) -> Reference:
    data = np.load(DATA / f"{name}.npz", allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    points, cells = data["points"], data["cells"]
    n = len(points)
    if comm.rank != 0:  # the cells and points are given on rank 0 only: dolfinx distributes them
        points, cells = points[:0], cells[:0]
    # a UFL domain, so that function spaces can be made on the mesh
    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    mesh = dolfinx.mesh.create_mesh(comm, cells, ufl.Mesh(element), points)

    fdim = mesh.topology.dim - 1
    mesh.topology.create_entities(fdim)
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    nfacets = mesh.topology.index_map(fdim).size_local + mesh.topology.index_map(fdim).num_ghosts
    local = np.arange(nfacets, dtype=np.int32)
    geometry = dolfinx.mesh.entities_to_geometry(mesh, fdim, local)
    keys = _key(mesh.geometry.input_global_indices[geometry], n)
    stored = _key(data["facets"], n)
    pos = np.minimum(np.searchsorted(stored, keys), len(stored) - 1)
    found = stored[pos] == keys
    ffun = dolfinx.mesh.meshtags(mesh, fdim, local[found], data["facet_values"][pos[found]])

    expected = {
        k.removeprefix("expected__"): data[k] for k in data.files if k.startswith("expected__")
    }
    return Reference(
        mesh=mesh,
        ffun=ffun,
        markers={k: tuple(v) for k, v in meta["markers"].items()},
        landmarks=meta["landmarks"],
        expected=expected,
        params=meta["params"],
        signatures=meta["signatures"],
    )
