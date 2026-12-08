"""A block that fails on rank 0 raises on every rank, and no rank hangs."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

from mpi4py import MPI

import pytest

from cardiac_geometries.utils import on_rank0

comm = MPI.COMM_WORLD


class Unpicklable(Exception):
    def __init__(self, msg):
        super().__init__(msg)
        self.handle = lambda: None  # a lambda cannot be pickled


def test_success_is_a_barrier(tmp_path):
    path = comm.bcast(str(tmp_path), root=0)
    with on_rank0(comm) as active:
        assert active == (comm.rank == 0)
        if active:
            (Path(path) / "written").write_text("x")
    assert (Path(path) / "written").read_text() == "x"


def test_error_on_rank0_is_raised_everywhere():
    with pytest.raises(ValueError, match="bad value 3"):
        with on_rank0(comm) as active:
            if active:
                raise ValueError("bad value 3")


def test_rank0_reraises_its_own_exception():
    err = ValueError("mine")
    with pytest.raises(ValueError) as info:
        with on_rank0(comm) as active:
            if active:
                raise err
    if comm.rank == 0:
        assert info.value is err


def test_cleanup_runs_on_every_rank():
    ran = []
    with pytest.raises(KeyError):
        with on_rank0(comm, cleanup=lambda: ran.append(comm.rank)) as active:
            if active:
                raise KeyError("k")
    assert ran == [comm.rank]


def test_cleanup_does_not_run_on_success():
    ran = []
    with on_rank0(comm, cleanup=lambda: ran.append(1)):
        pass
    assert ran == []


def test_unpicklable_error_becomes_a_runtime_error():
    with pytest.raises(RuntimeError, match="Unpicklable: nope"):
        with on_rank0(comm) as active:
            if active:
                raise Unpicklable("nope")


def test_error_on_another_rank_is_raised_there():
    if comm.size == 1:
        pytest.skip("needs two ranks")
    if comm.rank == 1:
        with pytest.raises(OSError, match="rank one"):
            with on_rank0(comm):
                raise OSError("rank one")
    else:
        with on_rank0(comm):
            pass


def test_generator_failing_on_rank0_raises_everywhere(tmp_path):
    from cardiac_geometries.mesh import biv_ellipsoid

    outdir = Path(comm.bcast(str(tmp_path / "biv"), root=0))
    with pytest.raises(Exception):
        biv_ellipsoid(outdir, char_length=-1.0, create_fibers=False, comm=comm)


def test_build_failing_on_rank0_leaves_nothing(tmp_path):
    from cardiac_geometries.recipe import build

    tmp = Path(comm.bcast(str(tmp_path), root=0))
    recipe = tmp / "r.toml"
    if comm.rank == 0:
        recipe.write_text('[generator]\ntype = "biv_ellipsoid"\nchar_length = -1.0\n')
    comm.barrier()
    out = tmp / "out.h5"
    with pytest.raises(Exception):
        build(recipe, out, comm=comm)
    assert not out.exists()
    assert not list(tmp.glob(".*-build-*"))


def test_two_ranks_do_not_hang(tmp_path):
    """The failing call, in a subprocess on two ranks, with a timeout."""
    if comm.size > 1:
        pytest.skip("starts its own ranks")
    script = tmp_path / "fail.py"
    script.write_text(
        textwrap.dedent(
            f"""
            from mpi4py import MPI
            from cardiac_geometries.mesh import biv_ellipsoid
            try:
                biv_ellipsoid({str(tmp_path / "biv")!r}, char_length=-1.0, create_fibers=False,
                              comm=MPI.COMM_WORLD)
            except Exception as e:
                print("RAISED", MPI.COMM_WORLD.rank, type(e).__name__, flush=True)
            """
        )
    )
    mpirun = subprocess.run(["which", "mpirun"], capture_output=True, text=True).stdout.strip()
    if not mpirun:
        pytest.skip("no mpirun")
    result = subprocess.run(
        [mpirun, "-n", "2", sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ,
    )
    assert result.stdout.count("RAISED") == 2, result.stdout + result.stderr


def _remove_failing_on(monkeypatch, word):
    """Make the removal that save does on rank 0 fail for a path whose name holds `word`."""
    import cardiac_geometries.geometry as geometry

    real = geometry._remove_path

    def remove(path):
        if word in path.name:
            raise OSError(f"cannot remove {path}")
        real(path)

    monkeypatch.setattr(geometry, "_remove_path", remove)


def test_a_save_failing_on_rank0_raises_everywhere(tmp_path, monkeypatch):
    from conftest import make_cube_geometry

    path = Path(comm.bcast(str(tmp_path), root=0)) / "cube.h5"
    geo = make_cube_geometry(comm, fibers=False, fields=False)
    _remove_failing_on(monkeypatch, "cube")
    with pytest.raises(OSError, match="cannot remove"):
        geo.save(path)


BUILD_FAILING_ON_RANK0 = """
import sys
from pathlib import Path

from mpi4py import MPI

sys.path.insert(0, {tests!r})
import cardiac_geometries.geometry as geometry
from conftest import make_cube_geometry
from cardiac_geometries.recipe import build

comm = MPI.COMM_WORLD
tmp = Path({tmp!r})
if comm.rank == 0:
    (tmp / "r.toml").write_text('[source]\\nfile = "cube.h5"\\n[refine]\\nlevels = 1\\n')
comm.barrier()
make_cube_geometry(comm, fibers=False, fields=False).save(tmp / "cube.h5")
real = geometry._remove_path


def remove(path):
    if "refine" in path.name:  # the file of the [refine] step, saved on every rank
        raise OSError(f"cannot remove {{path}}")
    real(path)


geometry._remove_path = remove
try:
    build(tmp / "r.toml", tmp / "out.h5", comm=comm)
except Exception as e:
    print("RAISED", comm.rank, type(e).__name__, flush=True)
"""


def test_a_build_step_failing_on_rank0_does_not_hang(tmp_path):
    """A step's save failing on rank 0 alone, in a build on two ranks in a subprocess, with a
    timeout: every rank raises, and the work folder is removed."""
    if comm.size > 1:
        pytest.skip("starts its own ranks")
    mpirun = subprocess.run(["which", "mpirun"], capture_output=True, text=True).stdout.strip()
    if not mpirun:
        pytest.skip("no mpirun")
    script = tmp_path / "fail.py"
    tests = str(Path(__file__).parent)
    script.write_text(BUILD_FAILING_ON_RANK0.format(tests=tests, tmp=str(tmp_path)))
    result = subprocess.run(
        [mpirun, "-n", "2", sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=os.environ,
    )
    assert result.stdout.count("RAISED") == 2, result.stdout + result.stderr
    assert not (tmp_path / "out.h5").exists()
    assert not list(tmp_path.glob(".*-build-*"))
