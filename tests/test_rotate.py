"""``geox rotate IN OUT``, on any number of ranks."""

from mpi4py import MPI

import numpy as np
import pytest
from click.testing import CliRunner
from scipy.spatial import cKDTree

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries import utils
from cardiac_geometries.cli import app
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.steps import fibres_file

comm = MPI.COMM_WORLD
ELECTRODE = [1.0, 2.0, 3.0]


@pytest.fixture(scope="module")
def biv(tmp_path_factory):
    pytest.importorskip("ldrb")
    path = comm.bcast(tmp_path_factory.mktemp("biv"), root=0)
    return cgmesh.biv_ellipsoid(path, char_length=0.5, create_fibers=False, comm=comm)


@pytest.fixture
def src(biv, tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    path = folder / "in" / "biv.h5"
    if comm.rank == 0:
        path.parent.mkdir()
    comm.barrier()
    Geometry(mesh=biv.mesh, markers=biv.markers, cfun=biv.cfun, ffun=biv.ffun, unit="cm").save(path)
    fibres_file(path, space="P_1", comm=comm)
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
    assert abs(base.normal @ np.array([1.0, 0.0, 0.0])) > 1 - 1e-10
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
