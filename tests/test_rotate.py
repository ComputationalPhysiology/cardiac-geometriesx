"""``geox rotate IN OUT``, on any number of ranks."""

import functools

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl
from click.testing import CliRunner
from scipy.spatial import cKDTree

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries import utils
from cardiac_geometries.cli import app
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.steps import fibers_file

comm = MPI.COMM_WORLD
ELECTRODE = [1.0, 2.0, 3.0]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """The geometry files of an LV and a BiV ellipsoid. Rotating moves a mesh in place, so each
    test reads its own copy."""
    files = {}
    for name, make in (
        ("lv", cgmesh.lv_ellipsoid),
        ("biv", functools.partial(cgmesh.biv_ellipsoid, char_length=0.5)),
    ):
        path = comm.bcast(tmp_path_factory.mktemp(name), root=0)
        make(path, create_fibers=False, comm=comm)
        files[name] = path / "geometry.h5"
    return files


@pytest.fixture(scope="module")
def biv(generated):
    return Geometry.from_file(comm, generated["biv"])


@pytest.fixture
def src(biv, tmp_path):
    pytest.importorskip("ldrb")
    folder = comm.bcast(tmp_path, root=0)
    path = folder / "in" / "biv.h5"
    if comm.rank == 0:
        path.parent.mkdir()
    comm.barrier()
    Geometry(mesh=biv.mesh, markers=biv.markers, cfun=biv.cfun, ffun=biv.ffun, unit="cm").save(path)
    fibers_file(path, space="P_1", comm=comm)
    geo = Geometry.from_file(comm, path)
    geo.electrodes = {"A": ELECTRODE}
    geo.save_replacing(path)
    return path


def _rotate(src, out):
    res = CliRunner(env={"COLUMNS": "400"}).invoke(
        app, ["rotate", str(src), str(out), "--target-normal", "1", "0", "0"]
    )
    assert res.exit_code == 0, res.output


def _owned(f):
    n = f.function_space.dofmap.index_map.size_local
    x = f.function_space.tabulate_dof_coordinates()[:n]
    v = f.x.array.reshape(-1, 3)[:n]
    xs = np.concatenate(comm.allgather(x))
    vs = np.concatenate(comm.allgather(v))
    return xs, vs


def test_rotate_aligns_the_base(src, tmp_path):
    out = comm.bcast(tmp_path, root=0) / "out" / "rot.h5"
    if comm.rank == 0:
        out.parent.mkdir()
    comm.barrier()
    _rotate(src, out)
    old = Geometry.from_file(comm, src)
    new = Geometry.from_file(comm, out)
    base = utils.compute_base_data(new.mesh, new.ffun, new.markers["BASE"][0])
    assert base.normal @ np.array([1.0, 0.0, 0.0]) > 1 - 1e-10
    assert new.unit == old.unit == "cm"
    assert new.markers == old.markers
    R = np.array(new.info["rotation_matrix"])
    assert not np.allclose(R, np.eye(3))
    xs_old, f_old = _owned(old.f0)
    xs_new, f_new = _owned(new.f0)
    idx = cKDTree(xs_new).query(xs_old @ R.T)[1]
    np.testing.assert_allclose(xs_new[idx], xs_old @ R.T, atol=1e-10)
    np.testing.assert_allclose(f_new[idx], f_old @ R.T, atol=1e-14)


def test_rotate_rotates_the_electrodes(src, tmp_path):
    out = comm.bcast(tmp_path, root=0) / "out" / "rot.h5"
    if comm.rank == 0:
        out.parent.mkdir()
    comm.barrier()
    _rotate(src, out)
    new = Geometry.from_file(comm, out)
    R = np.array(new.info["rotation_matrix"])
    np.testing.assert_allclose(new.electrodes["A"], R @ ELECTRODE, atol=1e-14)


def test_rotate_writes_nothing_beside_out(src, tmp_path):
    folder = comm.bcast(tmp_path, root=0) / "out"
    if comm.rank == 0:
        folder.mkdir()
    comm.barrier()
    _rotate(src, folder / "rot.h5")
    assert [p.name for p in folder.iterdir()] == ["rot.h5"]


def _centroid(mesh: dolfinx.mesh.Mesh) -> np.ndarray:
    """The volume-weighted centroid of `mesh`, the same on any number of ranks."""
    x = ufl.SpatialCoordinate(mesh)
    dx = ufl.dx(domain=mesh)

    def integral(integrand) -> float:
        local = dolfinx.fem.assemble_scalar(dolfinx.fem.form(integrand * dx))
        return comm.allreduce(local, op=MPI.SUM)

    volume = integral(dolfinx.fem.Constant(mesh, 1.0))
    return np.array([integral(x[i]) for i in range(3)]) / volume


@pytest.mark.parametrize("name", ["lv", "biv"])
def test_the_base_normal_points_into_the_heart(generated, name):
    geo = Geometry.from_file(comm, generated[name])
    base = utils.compute_base_data(geo.mesh, geo.ffun, geo.markers["BASE"][0])
    assert np.isclose(np.linalg.norm(base.normal), 1.0)
    assert (_centroid(geo.mesh) - base.centroid) @ base.normal > 0


@pytest.mark.parametrize("target", [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)])
@pytest.mark.parametrize("name", ["lv", "biv"])
def test_rotate_turns_the_heart_to_the_target_side(generated, name, target):
    """After rotating to `t`, the base normal is `t` (signed), and the heart lies on the side of
    the base that `t` points to: a property of the geometry, so the same on any number of ranks.
    One of the BiV's targets is opposite to its base normal, which has a z component."""
    t = np.array(target)
    geo = Geometry.from_file(comm, generated[name])
    rotated = geo.rotate(target_normal=t, base_marker="BASE")
    base = utils.compute_base_data(rotated.mesh, rotated.ffun, rotated.markers["BASE"][0])
    assert base.normal @ t > 1 - 1e-10
    assert (_centroid(rotated.mesh) - base.centroid) @ t > 0
    R = np.array(rotated.info["rotation_matrix"])
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)


@pytest.mark.parametrize(
    "normal, noises",
    [
        ((1.0, 0.0, 0.0), [(0.0, 6e-18, -5e-18), (0.0, -5e-18, 6e-18), (0.0, 0.0, 0.0)]),
        ((0.0, 0.0, -1.0), [(6e-18, -5e-18, 0.0), (-5e-18, 6e-18, 0.0), (0.0, 0.0, 0.0)]),
    ],
)
def test_the_half_turn_does_not_depend_on_round_off(normal, noises):
    """A normal along an axis, opposite to the target: its other components are round-off,
    whose sizes differ with the number of ranks, and must not choose the axis of the turn."""
    n = np.array(normal)
    turns = [utils._half_turn(n + np.array(noise)) for noise in noises]
    for R in turns:
        np.testing.assert_allclose(R @ n, -n, atol=1e-15)
        np.testing.assert_allclose(R, turns[0], atol=1e-15)


def test_rotate_refuses_a_missing_base_marker(generated, src, tmp_path):
    geo = Geometry.from_file(comm, generated["biv"])
    with pytest.raises(ValueError, match="'NOPE'.*BASE"):
        geo.rotate(target_normal=[1.0, 0.0, 0.0], base_marker="NOPE")
    out = comm.bcast(tmp_path, root=0) / "rot.h5"
    res = CliRunner(env={"COLUMNS": "400"}).invoke(
        app,
        ["rotate", str(src), str(out), "--target-normal", "1", "0", "0", "--base-marker", "NOPE"],
    )
    assert res.exit_code != 0
    assert isinstance(res.exception, SystemExit)
    assert "NOPE" in res.output
    assert not out.exists()


def test_rotate_runs_again_onto_an_existing_bp(src, tmp_path):
    """An adios2 OUT is a folder, which a second run replaces."""
    out = comm.bcast(tmp_path, root=0) / "rot.bp"
    _rotate(src, out)
    assert out.is_dir()
    _rotate(src, out)
    new = Geometry.from_file(comm, out)
    base = utils.compute_base_data(new.mesh, new.ffun, new.markers["BASE"][0])
    assert base.normal @ np.array([1.0, 0.0, 0.0]) > 1 - 1e-10


def test_rotate_refuses_a_folder_as_out(src, tmp_path):
    folder = comm.bcast(tmp_path, root=0) / "kept"
    if comm.rank == 0:
        folder.mkdir()
        (folder / "mine.txt").write_text("x")
    comm.barrier()
    res = CliRunner(env={"COLUMNS": "400"}).invoke(
        app, ["rotate", str(src), str(folder), "--target-normal", "1", "0", "0"]
    )
    assert res.exit_code != 0
    assert "is a folder" in res.output
    assert (folder / "mine.txt").read_text() == "x"
