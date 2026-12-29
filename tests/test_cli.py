import json
from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from click.testing import CliRunner

from cardiac_geometries import Geometry, cli, utils

try:
    import ldrb  # noqa: F401

    HAS_LDRB = True
except ImportError:
    HAS_LDRB = False

try:
    import ukb.cli  # noqa: F401

    HAS_UKB = True
except ImportError:
    HAS_UKB = False

try:
    import pyvista  # noqa: F401

    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

MPI_SIZE = MPI.COMM_WORLD.size


@pytest.mark.parametrize(
    "script",
    [
        cli.slab,
        cli.lv_ellipsoid,
        cli.cylinder,
        cli.cylinder_elliptical,
        cli.cylinder_D_shaped,
        cli.cylinder_racetrack,
    ],
    ids=[
        "slab",
        "lv_ellipsoid",
        "cylinder",
        "cylinder_elliptical",
        "cylinder_D_shaped",
        "cylinder_racetrack",
    ],
)
@pytest.mark.parametrize("fiber_space", [None, "P_1", "P_2", "Quadrature_2", "DG_1"])
def test_script(fiber_space, script, tmp_path: Path):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    args = [path.as_posix()]
    if fiber_space is not None:
        args.extend(["--create-fibers", "--fiber-space", fiber_space])

    res = runner.invoke(script, args)
    assert res.exit_code == 0
    assert path.is_dir()
    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert geo.mesh.geometry.dim == 3

    if fiber_space is not None:
        assert geo.f0 is not None


@pytest.mark.parametrize(
    "script",
    [cli.slab, cli.lv_ellipsoid, cli.cylinder_elliptical],
    ids=["slab", "lv_ellipsoid", "cylinder_elliptical"],
)
@pytest.mark.parametrize(
    "io_backend, suffix", [("adios2", ".bp"), ("h5py", ".h5")], ids=["adios2", "h5py"]
)
def test_script_io_backend(io_backend, suffix, script, tmp_path: Path):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    args = [path.as_posix(), "--create-fibers", "--io-backend", io_backend]
    res = runner.invoke(script, args)
    assert res.exit_code == 0, res.output
    assert (path / f"geometry{suffix}").exists()
    other = {".bp": ".h5", ".h5": ".bp"}[suffix]
    assert not (path / f"geometry{other}").exists()

    geo = Geometry.from_file(comm, path / f"geometry{suffix}")
    assert geo.mesh.geometry.dim == 3
    assert geo.ffun is not None
    assert geo.f0 is not None


def test_script_invalid_io_backend(tmp_path: Path):
    res = CliRunner().invoke(cli.slab, [tmp_path.as_posix(), "--io-backend", "xdmf"])
    assert res.exit_code != 0


@pytest.mark.skipif(not HAS_LDRB, reason="LDRB atlas is not installed")
def test_biv_fibers(tmp_path: Path):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    res = runner.invoke(
        cli.biv_ellipsoid,
        [path.as_posix(), "--create-fibers", "--fiber-space", "P_1"],
    )
    assert res.exit_code == 0
    assert path.is_dir()

    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert geo.mesh.geometry.dim == 3


@pytest.mark.parametrize(
    "script",
    [
        cli.slab_in_bath,
        cli.biv_ellipsoid,
    ],
    ids=["slab_in_bath", "biv_ellipsoid"],
)
def test_script_no_fibers(script, tmp_path: Path):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    if script is cli.slab_in_bath:
        with pytest.warns(DeprecationWarning, match="slab_in_bath"):
            res = runner.invoke(script, [path.as_posix()])
    else:
        res = runner.invoke(script, [path.as_posix()])
    assert res.exit_code == 0
    assert path.is_dir()

    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert geo.mesh.geometry.dim == 3


UKB_MARKERS = {
    "biv": {"LV_ENDO", "RV_ENDO", "EPI", "MV", "AV", "TV", "PV", "Wall"},
    "biv-closed": {"LV_ENDO", "RV_ENDO", "EPI", "MV", "AV", "TV", "PV"}
    | {"MV_CAP", "AV_CAP", "TV_CAP", "PV_CAP", "Wall", "LV_CAVITY", "RV_CAVITY"},
    "lv": {"LV_ENDO", "EPI", "RV_SEPTUM", "SEPTAL_BRIDGE", "MV", "AV", "Wall"},
    "lv-closed": {"LV_ENDO", "EPI", "RV_SEPTUM", "SEPTAL_BRIDGE", "MV", "AV"}
    | {"MV_CAP", "AV_CAP", "Wall", "LV_CAVITY"},
}


UKB_CLIPPED_MARKERS = {
    "biv": {"LV_ENDO", "RV_ENDO", "EPI", "BASE", "Wall"},
    "lv": {"LV_ENDO", "EPI", "RV_SEPTUM", "SEPTAL_BRIDGE", "BASE", "Wall"},
}


@pytest.mark.parametrize("geometry", ["biv", "biv-closed", "lv", "lv-closed"])
@pytest.mark.parametrize("clipped", [True, False])
@pytest.mark.parametrize("case", ["ED", "ES"])
@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="Pyvista operations is not parallelized yet")
def test_ukb(tmp_path: Path, case: str, clipped: bool, geometry: str):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    args = [
        path.as_posix(),
        "--case",
        case,
        "--char-length-max",
        "10.0",
        "--char-length-min",
        "10.0",
        "--geometry",
        geometry,
    ]
    if clipped:
        if case == "ES":
            pytest.skip("Clipped case with default values are for ED")
        if geometry not in ("biv", "lv"):
            pytest.skip("Clipping is only supported for the biv and lv geometries")
        args.append("--clipped")

    res = runner.invoke(cli.ukb, args)
    assert res.exit_code == 0
    assert path.is_dir()

    assert not (path / "mesh.xdmf").exists()
    if clipped:
        assert (path / f"{case}_clipped.msh").exists()
    else:
        assert (path / f"{case}.msh").exists()
    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert geo.mesh.geometry.dim == 3
    if clipped:
        assert set(geo.markers) == UKB_CLIPPED_MARKERS[geometry]
    else:
        assert set(geo.markers) == UKB_MARKERS[geometry]


@pytest.mark.parametrize("geometry", ["biv-closed", "lv-closed"])
@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
@pytest.mark.skipif(not HAS_LDRB, reason="ldrb package is not installed")
def test_ukb_closed_fibers_only_in_wall(tmp_path: Path, geometry: str):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    args = [
        path.as_posix(),
        "--char-length-max",
        "10.0",
        "--char-length-min",
        "10.0",
        "--geometry",
        geometry,
        "--create-fibers",
    ]
    res = runner.invoke(cli.ukb, args)
    assert res.exit_code == 0, res.output

    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert geo.f0 is not None
    assert geo.cfun is not None
    V = geo.f0.function_space
    bs = V.dofmap.bs
    num_owned = V.dofmap.index_map.size_local

    # Mark the dofs of the wall cells, also those owned by another process
    wall = dolfinx.fem.Function(V)
    wall_cells = geo.cfun.find(geo.markers["Wall"][0])
    wall.x.array[V.dofmap.list[wall_cells] * bs] = 1.0
    wall.x.scatter_reverse(dolfinx.la.InsertMode.add)
    in_wall = wall.x.array[: num_owned * bs : bs] > 0

    norms = np.linalg.norm(geo.f0.x.array[: num_owned * bs].reshape(-1, bs), axis=1)
    assert np.allclose(norms[in_wall], 1.0)
    assert np.allclose(norms[~in_wall], 0.0)
    assert comm.allreduce(np.sum(~in_wall)) > 0


def test_transform_markers_ukb():
    from cardiac_geometries.mesh import transform_markers

    biv = {"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2)}
    biv |= {"MV": (4, 2), "AV": (5, 2), "TV": (6, 2), "PV": (7, 2), "Wall": (8, 3)}
    assert transform_markers(biv) == {"lv": [1], "rv": [2], "epi": [3], "base": [4, 5, 6, 7]}

    clipped = {"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2), "BASE": (4, 2)}
    assert transform_markers(clipped) == {"lv": [1], "rv": [2], "epi": [3], "base": [4]}

    lv = {"LV_ENDO": (1, 2), "EPI": (2, 2), "RV_SEPTUM": (3, 2), "SEPTAL_BRIDGE": (4, 2)}
    lv |= {"MV": (5, 2), "AV": (6, 2), "MV_CAP": (7, 2), "AV_CAP": (8, 2), "Wall": (9, 3)}
    # The septal bridge closes the LV-only geometry between the RV septum and the epicardium, so
    # it is epicardium too; without it the bridge has no boundary condition and its fibers come
    # out endocardial
    assert transform_markers(lv) == {"lv": [1], "epi": [2, 3, 4], "base": [5, 6]}


@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
def test_ukb_clipped_requires_biv(tmp_path: Path):
    from cardiac_geometries import mesh

    with pytest.raises(ValueError, match="only supported for the 'biv' and 'lv' geometries"):
        mesh.ukb(tmp_path, geometry="biv-closed", clipped=True)


@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
def test_ukb_clipped_does_not_support_doste(tmp_path: Path):
    from cardiac_geometries import mesh

    with pytest.raises(ValueError, match="needs the outflow tracts"):
        mesh.ukb(tmp_path, clipped=True, fiber_method="doste")


@pytest.mark.parametrize("fiber_method", ["doste", "ldrb"])
@pytest.mark.parametrize("geometry", ["biv", "lv"])
@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
@pytest.mark.skipif(not HAS_LDRB, reason="ldrb package is not installed")
def test_ukb_fiber_method(tmp_path: Path, geometry: str, fiber_method: str):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    args = [
        path.as_posix(),
        "--char-length-max",
        "10.0",
        "--char-length-min",
        "10.0",
        "--geometry",
        geometry,
        "--create-fibers",
        "--fiber-method",
        fiber_method,
    ]
    res = runner.invoke(cli.ukb, args)
    assert res.exit_code == 0, res.output

    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert geo.info["fiber_method"] == fiber_method
    assert geo.f0 is not None
    num_owned = geo.f0.function_space.dofmap.index_map.size_local
    f0 = geo.f0.x.array[: 3 * num_owned].reshape(-1, 3)
    assert np.allclose(np.linalg.norm(f0, axis=1), 1.0)


def test_doste_markers():
    from cardiac_geometries.mesh import doste_markers

    biv = {"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2)}
    biv |= {"MV": (4, 2), "AV": (5, 2), "TV": (6, 2), "PV": (7, 2), "Wall": (8, 3)}
    assert doste_markers(biv) == {
        "lv": [1],
        "epi": [3],
        "mv": [4],
        "av": [5],
        "rv": [2],
        "tv": [6],
        "pv": [7],
    }

    lv = {"LV_ENDO": (1, 2), "EPI": (2, 2), "RV_SEPTUM": (3, 2), "SEPTAL_BRIDGE": (4, 2)}
    lv |= {"MV": (5, 2), "AV": (6, 2), "Wall": (7, 3)}
    assert doste_markers(lv) == {"lv": [1], "epi": [2, 3, 4], "mv": [5], "av": [6]}

    clipped = {"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2), "BASE": (4, 2)}
    with pytest.raises(ValueError, match="not clipped"):
        doste_markers(clipped)


def test_lv_aha(tmp_path: Path):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    res = runner.invoke(
        cli.lv_ellipsoid,
        [
            path.as_posix(),
            "--aha",
            "--dmu-factor",
            "0.2",
        ],
    )
    assert res.exit_code == 0
    assert path.is_dir()

    geo = Geometry.from_file(comm, path / "geometry.h5")

    assert geo.cfun is not None
    values = np.hstack(comm.allgather(geo.cfun.values))
    assert len(np.setdiff1d(np.unique(values), np.arange(1, 18))) == 0


@pytest.mark.parametrize(
    "script",
    [
        cli.lv_ellipsoid,
        cli.biv_ellipsoid,
        cli.ukb,
    ],
    ids=["lv_ellipsoid", "biv_ellipsoid", "ukb"],
)
@pytest.mark.parametrize("fiber_space", [None, "P_1"])
def test_rotate(script, fiber_space, tmp_path: Path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)
    path_orig = path / "original"
    args = [path_orig.as_posix()]
    if fiber_space is not None:
        args.extend(["--create-fibers", "--fiber-space", fiber_space])

    if "ukb" in str(script):
        if not HAS_UKB:
            return pytest.skip("UKB atlas package is not installed")
        if not HAS_LDRB:
            return pytest.skip("ldrb package is not installed")
        args.extend(["--clipped"])

    if "biv-ellipsoid" in str(script):
        if not HAS_LDRB:
            return pytest.skip("ldrb package is not installed")

    runner = CliRunner()
    res = runner.invoke(script, args)
    assert res.exit_code == 0
    path_rotated = path / "rotated.h5"
    args_rot = [
        path_orig.as_posix(),
        path_rotated.as_posix(),
        "--target-normal",
        "0.0",
        "1.0",
        "0.0",
    ]
    res = runner.invoke(cli.rotate, args_rot)

    assert res.exit_code == 0
    assert path_rotated.exists()
    geo_rotated = Geometry.from_file(comm, path_rotated)
    assert geo_rotated.mesh.geometry.dim == 3
    if fiber_space is not None:
        assert geo_rotated.f0 is not None


def mesh_order(mesh: dolfinx.mesh.Mesh) -> int:
    domain = mesh.ufl_domain()
    assert domain is not None
    return utils.as_basix_element(domain.ufl_coordinate_element()).degree


@pytest.mark.parametrize(
    "script",
    [
        cli.slab,
        cli.lv_ellipsoid,
        cli.cylinder,
        cli.cylinder_elliptical,
        cli.cylinder_D_shaped,
        cli.cylinder_racetrack,
    ],
    ids=[
        "slab",
        "lv_ellipsoid",
        "cylinder",
        "cylinder_elliptical",
        "cylinder_D_shaped",
        "cylinder_racetrack",
    ],
)
@pytest.mark.parametrize("order", [2, 3])
def test_script_higher_order(order, script, tmp_path: Path):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    res = runner.invoke(script, [path.as_posix(), "--create-fibers", "--order", str(order)])
    assert res.exit_code == 0
    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert mesh_order(geo.mesh) == order
    assert geo.info["order"] == order
    assert geo.f0 is not None
    assert not (path / "mesh.xdmf").exists()
    if MPI_SIZE == 1 and HAS_PYVISTA:
        # The export writes the mesh on its own geometry degree, however high
        assert (path / "viz" / "volume.vtu").exists()


@pytest.mark.skipif(not HAS_LDRB, reason="LDRB atlas is not installed")
def test_biv_fibers_higher_order(tmp_path: Path):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    res = runner.invoke(
        cli.biv_ellipsoid,
        [path.as_posix(), "--create-fibers", "--fiber-space", "P_1", "--order", "2"],
    )
    assert res.exit_code == 0
    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert mesh_order(geo.mesh) == 2
    assert geo.f0 is not None
    assert np.allclose(np.linalg.norm(geo.f0.x.array.reshape(-1, 3), axis=1), 1.0)


@pytest.mark.parametrize("clipped", [False, True])
@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
@pytest.mark.skipif(not HAS_LDRB, reason="ldrb package is not installed")
def test_ukb_higher_order(tmp_path: Path, clipped: bool):
    runner = CliRunner()

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)

    args = [
        path.as_posix(),
        "--char-length-max",
        "10.0",
        "--char-length-min",
        "10.0",
        "--create-fibers",
        "--order",
        "2",
        "--refine",
        "1",
    ]
    if clipped:
        args.append("--clipped")
    res = runner.invoke(cli.ukb, args)
    assert res.exit_code == 0
    geo = Geometry.from_file(comm, path / "geometry.h5")
    assert mesh_order(geo.mesh) == 2
    assert geo.f0 is not None
    assert np.allclose(np.linalg.norm(geo.f0.x.array.reshape(-1, 3), axis=1), 1.0)


def test_slab_dolfinx_higher_order_raises(tmp_path: Path):
    from cardiac_geometries import mesh

    with pytest.raises(ValueError, match="gmsh"):
        mesh.slab(tmp_path, use_dolfinx=True, order=2)


@pytest.mark.parametrize("command", ["check", "inspect", "export", "celltype"])
def test_file_commands_refuse_a_folder(command, tmp_path):
    from conftest import make_cube_geometry

    tmp_path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    with_file = tmp_path / "with_file"
    empty = tmp_path / "empty"
    if MPI.COMM_WORLD.rank == 0:
        with_file.mkdir()
        empty.mkdir()
    MPI.COMM_WORLD.barrier()
    make_cube_geometry(MPI.COMM_WORLD).save(with_file / "geometry.h5")
    runner = CliRunner(env={"COLUMNS": "400"})

    result = runner.invoke(cli.app, [command, str(with_file)])
    assert result.exit_code == 1
    if MPI.COMM_WORLD.rank == 0:
        assert "is a folder" in result.output
        assert str(with_file / "geometry.h5") in result.output

    result = runner.invoke(cli.app, [command, str(empty)])
    assert result.exit_code == 1
    if MPI.COMM_WORLD.rank == 0:
        assert "geox convert" in result.output
    assert not any(empty.iterdir())


@pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="export works in serial")
def test_export_refuses_a_higher_format_with_a_message(tmp_path):
    pytest.importorskip("pyvista")
    from conftest import make_cube_geometry

    from cardiac_geometries.metadata import FORMAT, write_metadata

    path = tmp_path / "new.h5"
    make_cube_geometry(MPI.COMM_WORLD).save(path)
    write_metadata(path, MPI.COMM_WORLD, {"format": FORMAT + 1, "info": {}}, "h5py")
    result = CliRunner(env={"COLUMNS": "400"}).invoke(cli.app, ["export", str(path)])
    assert result.exit_code == 1
    assert f"format {FORMAT + 1}" in result.output
    assert "Traceback" not in result.output


def test_ukb_scale_needs_a_unit(tmp_path: Path):
    from cardiac_geometries import mesh

    with pytest.raises(ValueError, match="unit"):
        mesh.ukb(tmp_path, scale=1e-3)
    with pytest.raises(ValueError, match="unit"):
        mesh.ukb(tmp_path, scale=1e-3, unit="furlong")
    res = CliRunner().invoke(cli.ukb, [tmp_path.as_posix(), "--scale", "0.001"])
    assert res.exit_code != 0


def test_ukb_ldrb_refused_with_fiber_angle_options(tmp_path: Path):
    from cardiac_geometries import mesh

    angles = {"alpha_endo_lv": 60.0}
    with pytest.raises(ValueError, match="fiber_angle"):
        mesh.ukb(tmp_path, fiber_angles=angles, fiber_angle_endo=60)
    with pytest.raises(ValueError, match="fiber_angle"):
        mesh.ukb(tmp_path, fiber_angles=angles, fiber_angle_epi=-60)
    file = tmp_path / "ldrb.toml"
    file.write_text("alpha_endo_lv = 60.0\n")
    for option in ("--fiber-angle-endo", "--fiber-angle-epi"):
        res = CliRunner().invoke(
            cli.ukb, [(tmp_path / "out").as_posix(), "--ldrb", file.as_posix(), option, "60"]
        )
        assert res.exit_code != 0


def test_ukb_ldrb_refused_with_doste(tmp_path: Path):
    from cardiac_geometries import mesh

    with pytest.raises(ValueError, match="doste"):
        mesh.ukb(tmp_path, fiber_angles={"alpha_endo_lv": 60.0}, fiber_method="doste")
    file = tmp_path / "ldrb.toml"
    file.write_text("alpha_endo_lv = 60.0\n")
    res = CliRunner().invoke(
        cli.ukb,
        [(tmp_path / "out").as_posix(), "--ldrb", file.as_posix(), "--fiber-method", "doste"],
    )
    assert res.exit_code != 0


def test_ukb_ldrb_refused_with_no_create_fibers(tmp_path: Path, monkeypatch):
    """fiber_angles are the fibers' angles, so an explicit create_fibers=False is refused, before
    ukb-atlas is imported, rather than overridden."""
    import sys

    from cardiac_geometries import mesh

    monkeypatch.setitem(sys.modules, "ukb", None)
    monkeypatch.setitem(sys.modules, "ukb.cli", None)
    with pytest.raises(ValueError, match="create_fibers"):
        mesh.ukb(tmp_path, fiber_angles={"alpha_endo_lv": 60.0}, create_fibers=False)
    file = tmp_path / "ldrb.toml"
    file.write_text("alpha_endo_lv = 60.0\n")
    res = CliRunner().invoke(
        cli.ukb, [(tmp_path / "out").as_posix(), "--ldrb", file.as_posix(), "--no-create-fibers"]
    )
    assert res.exit_code != 0
    assert isinstance(res.exception, SystemExit)
    assert "create_fibers" in res.output or "create-fibers" in res.output


def test_ukb_command_reports_a_refusal_without_a_traceback(tmp_path: Path):
    res = CliRunner(env={"COLUMNS": "400"}).invoke(
        cli.ukb, [(tmp_path / "out").as_posix(), "--scale", "0.001"]
    )
    assert res.exit_code != 0
    assert isinstance(res.exception, SystemExit)
    assert "scale needs unit" in res.output


def _all_nodes(mesh, scale: float = 1.0) -> np.ndarray:
    """The owned geometry nodes of every rank (times `scale`), sorted lexicographically."""
    n = mesh.geometry.index_map().size_local
    x = np.concatenate(mesh.comm.allgather(scale * mesh.geometry.x[:n]))
    return x[np.lexsort(x.T[::-1])]


@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
def test_ukb_scale_and_unit(tmp_path: Path):
    from cardiac_geometries import mesh

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)
    kwargs: dict[str, Any] = dict(
        clipped=True, char_length_max=10.0, char_length_min=10.0, create_fibers=False
    )
    first = mesh.ukb(path, **kwargs)
    assert first.unit == "mm"
    second = mesh.ukb(path, reuse_mesh=True, scale=1e-3, unit="m", **kwargs)
    assert second.unit == "m"
    assert second.info["scale"] == 1e-3
    # Each call reads and partitions the mesh on its own, so on more than one rank the nodes
    # of a rank may differ: compare all the nodes, sorted
    assert np.array_equal(_all_nodes(second.mesh), _all_nodes(first.mesh, scale=1e-3))
    saved = Geometry.from_file(comm, path / "geometry.h5")
    assert saved.unit == "m"
    # The file is read back in its own node order: compare the extent
    x = saved.mesh.geometry.x
    local = np.array([x.max(), x.min()]) if len(x) else np.array([-np.inf, np.inf])
    top, bottom = comm.allreduce(local[0], op=MPI.MAX), comm.allreduce(local[1], op=MPI.MIN)
    y = second.mesh.geometry.x
    assert top == comm.allreduce(y.max() if len(y) else -np.inf, op=MPI.MAX)
    assert bottom == comm.allreduce(y.min() if len(y) else np.inf, op=MPI.MIN)


@pytest.mark.skipif(not HAS_UKB, reason="UKB atlas is not installed")
@pytest.mark.skipif(not HAS_LDRB, reason="ldrb package is not installed")
def test_ukb_ldrb_angles(tmp_path: Path):
    from cardiac_geometries.fibers.angles import load_ldrb_angles

    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)
    angles_file = path / "ldrb.toml"
    if comm.rank == 0:
        angles_file.write_text(
            "alpha_endo_lv = 60.0\nalpha_epi_lv = -60.0\nalpha_endo_rv = 90.0\n"
            "alpha_epi_rv = -25.0\nbeta_endo_lv = -20.0\nbeta_epi_lv = 20.0\n"
            "beta_endo_rv = 0.0\nbeta_epi_rv = 20.0\n"
        )
    comm.barrier()
    out = path / "out"
    args = [out.as_posix(), "--clipped", "--char-length-max", "10", "--char-length-min", "10"]
    args += ["--ldrb", angles_file.as_posix(), "--no-export"]
    res = CliRunner().invoke(cli.ukb, args)
    assert res.exit_code == 0, res.output
    geo = Geometry.from_file(comm, out / "geometry.h5")
    assert geo.f0 is not None
    assert geo.info["fiber_angles"] == load_ldrb_angles(angles_file)


@pytest.mark.parametrize(
    "script",
    [
        cli.slab,
        cli.lv_ellipsoid,
        cli.lv_ellipsoid_2D,
        cli.biv_ellipsoid,
        cli.cylinder,
        cli.cylinder_elliptical,
        cli.cylinder_D_shaped,
        cli.cylinder_racetrack,
    ],
    ids=[
        "slab",
        "lv_ellipsoid",
        "lv_ellipsoid_2D",
        "biv_ellipsoid",
        "cylinder",
        "cylinder_elliptical",
        "cylinder_D_shaped",
        "cylinder_racetrack",
    ],
)
def test_script_hex(script, tmp_path: Path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)
    res = CliRunner().invoke(script, [path.as_posix(), "--cell-type", "hex"])
    assert res.exit_code == 0, res.output
    geo = Geometry.from_file(comm, path / "geometry.h5")
    expected = "quadrilateral" if script is cli.lv_ellipsoid_2D else "hexahedron"
    assert geo.mesh.topology.cell_name() == expected
    assert json.loads((path / "info.json").read_text())["cell_type"] == "hexahedron"


def test_script_mesh_backend(tmp_path: Path):
    comm = MPI.COMM_WORLD
    path = comm.bcast(tmp_path, root=0)
    res = CliRunner().invoke(cli.slab, [path.as_posix(), "--mesh-backend", "numpy"])
    assert res.exit_code == 0, res.output
    info = json.loads((path / "info.json").read_text())
    assert info["mesh_backend"] == "numpy"
    assert info["cell_type"] == "tetrahedron"


def test_script_hex_order_3(tmp_path: Path):
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    res = CliRunner().invoke(cli.slab, [path.as_posix(), "--cell-type", "hex", "--order", "3"])
    assert res.exit_code != 0
    assert "order 3 is not supported for hexahedra" in str(res.exception)
