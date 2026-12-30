"""cardiac-geometriesx generators with ``cell_type="hexahedron"``: core and ukb-atlas build
native hexahedra, and cgx's own steps (fibers, regions, saving) work on them."""

import json
from pathlib import Path

from mpi4py import MPI

import fenicsx_compat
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
    assert fenicsx_compat.cmap(geometry.mesh).degree == 2


def test_hex_order_3_raises(outdir: Path):
    with pytest.raises(ValueError, match="order 3 .* hexahedra"):
        mesh.lv_ellipsoid(outdir, order=3, cell_type="hexahedron")
    assert not outdir.joinpath("lv_ellipsoid.msh").exists()


def _by_position(f) -> np.ndarray:
    """The owned dof values of the P1/Q1 `f` on every rank, ordered by their positions (rounded,
    so that a mesh read back, with its last bits changed, gives the same order)."""
    V = f.function_space
    n = V.dofmap.index_map.size_local
    rows = np.hstack([np.round(V.tabulate_dof_coordinates()[:n], 9), f.x.array[:n, None]])
    rows = np.vstack(V.mesh.comm.allgather(rows))
    return rows[np.lexsort(rows[:, 2::-1].T)][:, 3]


def _range(f) -> tuple[float, float]:
    comm = f.function_space.mesh.comm
    return comm.allreduce(f.x.array.min(), op=MPI.MIN), comm.allreduce(f.x.array.max(), op=MPI.MAX)


def test_lv_ellipsoid_hex_coordinates(outdir: Path):
    pytest.importorskip("cardiac_coordinates")
    from cardiac_geometries.geometry import Geometry, geometry_path

    geometry = mesh.lv_ellipsoid(
        outdir, coordinates=("uvc",), create_fibers=True, cell_type="hexahedron"
    )
    fields = geometry.coordinates["uvc"]
    assert {"z", "rho", "phi"} <= set(fields)
    assert fields["z"].function_space.mesh.topology.cell_name() == "hexahedron"
    lo, hi = _range(fields["z"])
    assert lo >= -1e-10 and hi <= 1 + 1e-10 and hi - lo > 0.9
    lo, hi = _range(fields["rho"])
    assert lo >= -1e-10 and hi <= 1 + 1e-10 and hi - lo > 0.9
    reloaded = Geometry.from_file(MPI.COMM_WORLD, geometry_path(outdir))
    assert set(reloaded.coordinates["uvc"]) == set(fields)
    for name, f in reloaded.coordinates["uvc"].items():
        assert f.function_space.mesh is reloaded.mesh
        assert np.allclose(_by_position(f), _by_position(fields[name]), rtol=0, atol=1e-12), name


@pytest.mark.filterwarnings("ignore:Optimization of lambda failed")  # expected here
def test_biv_ellipsoid_hex_coordinates(outdir: Path):
    pytest.importorskip("cardiac_coordinates")
    pytest.importorskip("ldrb")
    # char_length 0.25: UVC needs a finer BiV than the default 0.5 (on tetrahedra as well)
    geometry = mesh.biv_ellipsoid(
        outdir,
        char_length=0.25,
        coordinates=("cobiveco", "uvc"),
        create_fibers=True,
        cell_type="hexahedron",
    )
    cobiveco, uvc = geometry.coordinates["cobiveco"], geometry.coordinates["uvc"]
    assert {"ab", "rt", "tm", "tv"} <= set(cobiveco) and {"z", "rho", "phi", "nu"} <= set(uvc)
    for f in (cobiveco["ab"], cobiveco["tm"], uvc["z"]):
        lo, hi = _range(f)
        assert lo >= -1e-10 and hi <= 1 + 1e-10 and hi - lo > 0.9, f.name
    assert geometry.f0 is not None


@pytest.mark.parametrize("name", ["lv_ellipsoid", "biv_ellipsoid"])
def test_hex_coordinates_need_cardiac_coordinates_0_5(name, outdir: Path, monkeypatch):
    pytest.importorskip("cardiac_coordinates")
    import importlib.util

    find_spec = importlib.util.find_spec

    def without_cells(fullname, *args, **kwargs):  # cardiac-coordinates before 0.5.0
        return (
            None
            if fullname == "cardiac_coordinates.cells"
            else find_spec(fullname, *args, **kwargs)
        )

    monkeypatch.setattr(importlib.util, "find_spec", without_cells)
    with pytest.raises(ValueError, match=r"cardiac-coordinates >= 0\.5\.0"):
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
