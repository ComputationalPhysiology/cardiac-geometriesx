"""cardiac-geometriesx generators with ``cell_type="hexahedron"``: core and ukb-atlas build
native hexahedra, and cgx's own steps (fibers, regions, saving) work on them."""

import json
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest

from cardiac_geometries import mesh

GENERATORS_3D = [
    "lv_ellipsoid",
    "biv_ellipsoid",
    "slab",
    "cylinder",
    "cylinder_elliptical",
    "cylinder_racetrack",
    "cylinder_D_shaped",
]


@pytest.fixture
def outdir(tmp_path: Path) -> Path:
    """A folder shared by all ranks (each rank's ``tmp_path`` differs)."""
    comm = MPI.COMM_WORLD
    return Path(comm.bcast(tmp_path.as_posix() if comm.rank == 0 else None, root=0))


def _info(outdir: Path) -> dict:
    return json.loads((outdir / "info.json").read_text())


def _facet_names(geometry) -> set[str]:
    return {name for name, (_, dim) in geometry.markers.items() if dim == 2}


def _assert_unit(f0) -> None:
    values = f0.x.array.reshape(-1, 3)
    ok = bool(
        np.isfinite(values).all() and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6)
    )
    assert MPI.COMM_WORLD.allreduce(ok, op=MPI.LAND)


def _cell_tags(geometry) -> set[int]:
    local = [int(v) for v in np.unique(geometry.cfun.values)]
    return set(sum(MPI.COMM_WORLD.allgather(local), []))


@pytest.mark.parametrize("name", GENERATORS_3D)
def test_generator_hex(name, outdir: Path):
    generator = getattr(mesh, name)
    geometry = generator(outdir / "hex", create_fibers=True, cell_type="hexahedron")
    assert geometry.mesh.topology.cell_name() == "hexahedron"
    _assert_unit(geometry.f0)
    assert _info(outdir / "hex")["cell_type"] == "hexahedron"
    assert geometry.info["cell_type"] == "hexahedron"

    tets = generator(outdir / "tet", create_fibers=False)
    assert tets.mesh.topology.cell_name() == "tetrahedron"
    assert _facet_names(geometry) == _facet_names(tets)


def test_lv_ellipsoid_2D_quadrilateral(outdir: Path):
    geometry = mesh.lv_ellipsoid_2D(outdir, cell_type="hexahedron")
    assert geometry.mesh.topology.cell_name() == "quadrilateral"
    assert _info(outdir)["cell_type"] == "hexahedron"


def test_tet_default_is_gmsh(outdir: Path):
    geometry = mesh.slab(outdir, create_fibers=False)
    info = _info(outdir)
    assert info["mesh_backend"] == "gmsh"
    assert info["cell_type"] == "tetrahedron"
    assert geometry.mesh.topology.cell_name() == "tetrahedron"


def test_hex_named_backend_recorded(outdir: Path):
    mesh.slab(outdir, create_fibers=False, cell_type="hexahedron", mesh_backend="numpy")
    assert _info(outdir)["mesh_backend"] == "numpy"


@pytest.mark.parametrize("space", ["P_1", "P_2", "Quadrature_2"])
def test_hex_fiber_spaces(space, outdir: Path):
    geometry = mesh.lv_ellipsoid(
        outdir, create_fibers=True, fiber_space=space, cell_type="hexahedron"
    )
    _assert_unit(geometry.f0)
    _assert_unit(geometry.s0)


def test_lv_ellipsoid_hex_aha(outdir: Path):
    geometry = mesh.lv_ellipsoid(outdir, aha=True, cell_type="hexahedron")
    assert _cell_tags(geometry) == set(range(1, 18))


def test_lv_ellipsoid_hex_order_2(outdir: Path):
    geometry = mesh.lv_ellipsoid(outdir, order=2, cell_type="hexahedron")
    assert geometry.mesh.topology.cell_name() == "hexahedron"
    assert geometry.mesh.geometry.cmaps[0].degree == 2


def test_hex_order_3_raises(outdir: Path):
    with pytest.raises(ValueError, match="order 3 .* hexahedra"):
        mesh.lv_ellipsoid(outdir, order=3, cell_type="hexahedron")
    assert not outdir.joinpath("lv_ellipsoid.msh").exists()


@pytest.mark.parametrize("name", ["lv_ellipsoid", "biv_ellipsoid"])
def test_hex_coordinates_raise(name, outdir: Path):
    with pytest.raises(ValueError, match="hexahedra need cardiac-coordinates"):
        getattr(mesh, name)(outdir, coordinates=("uvc",), cell_type="hexahedron")
    assert not list(outdir.glob("*.msh"))


def _global_cells(geometry) -> int:
    im = geometry.mesh.topology.index_map(geometry.mesh.topology.dim)
    return im.size_global


def test_slab_dolfinx_hex(outdir: Path):
    geometry = mesh.slab(outdir / "hex", use_dolfinx=True, cell_type="hexahedron", dx=1.0)
    assert geometry.mesh.topology.cell_name() == "hexahedron"
    assert _global_cells(geometry) == 20 * 7 * 3
    _assert_unit(geometry.f0)
    tets = mesh.slab(outdir / "tet", use_dolfinx=True, dx=1.0)
    assert tets.mesh.topology.cell_name() == "tetrahedron"
    assert (
        geometry.markers
        == tets.markers
        == {
            "X0": (1, 2),
            "X1": (2, 2),
            "Y0": (3, 2),
            "Y1": (4, 2),
            "Z0": (5, 2),
            "Z1": (6, 2),
        }
    )
    assert _info(outdir / "hex")["cell_type"] == "hexahedron"
    assert _info(outdir / "hex")["mesh_backend"] is None


def test_slab_dolfinx_mesh_backend_raises(outdir: Path):
    with pytest.raises(ValueError, match="mesh_backend does not apply to use_dolfinx=True"):
        mesh.slab(outdir, use_dolfinx=True, mesh_backend="numpy")
