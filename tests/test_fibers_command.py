"""``geox fibers``, ``add_ldrb_fibers`` and the LDRB angles file."""

import copy
import inspect
import logging
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest
from click.testing import CliRunner
from scipy.spatial import cKDTree

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.check import check
from cardiac_geometries.cli import app
from cardiac_geometries.fibers.angles import (
    LDRB_ANGLE_KEYS,
    LDRB_LV_DEFAULTS,
    load_ldrb_angles,
    resolve_ldrb_angles,
)
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.steps import fibers_file

comm = MPI.COMM_WORLD


@pytest.fixture(scope="module")
def biv(tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("biv"), root=0)
    return cgmesh.biv_ellipsoid(path, char_length=0.5, create_fibers=False, comm=comm)


@pytest.fixture
def file(biv, tmp_path):
    path = comm.bcast(tmp_path / "biv.h5", root=0)
    Geometry(
        mesh=biv.mesh,
        markers=biv.markers,
        cfun=biv.cfun,
        ffun=biv.ffun,
        unit="cm",
    ).save(path)
    return path


def _run(*args):
    return CliRunner(env={"COLUMNS": "400"}).invoke(app, [str(a) for a in args])


def _angles_file(folder: Path, **angles: float) -> Path:
    path = comm.bcast(folder / "ldrb.toml", root=0)
    if comm.rank == 0:
        path.write_text("".join(f"{k} = {v}\n" for k, v in angles.items()))
    comm.Barrier()
    return path


def _by_position(u) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates and values of every owned dof, on all ranks."""
    n = u.function_space.dofmap.index_map.size_local
    bs = u.function_space.dofmap.index_map_bs
    x = u.function_space.tabulate_dof_coordinates()[:n]
    values = u.x.array[: n * bs].reshape(n, bs)
    xs = np.concatenate(comm.allgather(x))
    vs = np.concatenate(comm.allgather(values))
    return xs, vs


@pytest.mark.parametrize("space", ["P_1", "DG_0", "Quadrature_2"])
def test_fibers_command_writes_unit_fibers(file, space):
    r = _run("fibers", file, "--fiber-space", space)
    assert r.exit_code == 0, r.output
    geo = Geometry.from_file(comm, file)
    assert geo.f0 is not None and geo.s0 is not None and geo.n0 is not None
    expected = {"P_1": "tetrahedron, 1", "DG_0": "tetrahedron, 0", "Quadrature_2": "uadrature"}
    for u in (geo.f0, geo.s0, geo.n0):
        assert expected[space] in str(u.ufl_element())
    assert not [p for p in check(geo) if p.code == "C7"]
    fibers = geo.info["fibers"]
    assert fibers["method"] == "ldrb" and fibers["space"] == space
    assert set(fibers["angles"]) == set(LDRB_ANGLE_KEYS)


@pytest.mark.parametrize("space", ["P1", "Quadrature6", "R_1", "P_x", "P_0"])
def test_a_misspelt_fiber_space_is_refused_by_name(file, space):
    """Before ldrb runs, with a message naming the space, not an unpacking error."""
    from cardiac_geometries.fibers import add_ldrb_fibers

    geo = Geometry.from_file(comm, file)
    with pytest.raises(ValueError, match=f"space.*'{space}'.*family_degree"):
        add_ldrb_fibers(geo, space=space)
    assert geo.f0 is None and "fibers" not in geo.info
    r = _run("fibers", file, "--fiber-space", space)
    assert r.exit_code != 0
    assert "--fiber-space" in r.output and repr(space) in r.output
    assert Geometry.from_file(comm, file).f0 is None


@pytest.mark.parametrize("space", ["Lagrange_1", "CG_2", "DG_1", "dP_0", "Q_2", "Quad_4"])
def test_the_space_check_accepts_the_spaces_ldrb_reads(space):
    from cardiac_geometries.fibers import check_fiber_space

    check_fiber_space(space)


def test_fibers_twice_keeps_one_set(file, tmp_path, caplog):
    assert _run("fibers", file).exit_code == 0
    second = _angles_file(Path(comm.bcast(str(tmp_path), root=0)), alpha_endo_lv=60)
    with caplog.at_level(logging.WARNING):
        r = _run("fibers", file, "--ldrb", second)
    assert r.exit_code == 0, r.output
    assert "replacing the fibers" in caplog.text
    geo = Geometry.from_file(comm, file)
    assert geo.f0 is not None
    assert geo.info["fibers"]["angles"]["alpha_endo_lv"] == 60.0
    assert not [p for p in check(geo) if p.code == "C7"]


def test_fibers_refuses_a_file_without_a_base(biv, tmp_path):
    path = comm.bcast(tmp_path / "nobase.h5", root=0)
    markers = {k: v for k, v in biv.markers.items() if k != "BASE"}
    Geometry(mesh=biv.mesh, markers=markers, cfun=biv.cfun, ffun=biv.ffun, unit="cm").save(path)
    r = _run("fibers", path)
    assert r.exit_code != 0
    assert "a base" in r.output


def test_fibers_reads_old_and_standard_names(biv, tmp_path):
    folder = Path(comm.bcast(str(tmp_path), root=0))
    renamed = {
        {"LV": "LV_ENDO", "RV": "RV_ENDO"}.get(k, k): v
        for k, v in copy.deepcopy(biv.markers).items()
    }
    old, standard = folder / "old.h5", folder / "standard.h5"
    for path, markers in ((old, biv.markers), (standard, renamed)):
        Geometry(mesh=biv.mesh, markers=markers, cfun=biv.cfun, ffun=biv.ffun, unit="cm").save(path)
        fibers_file(path)
    a = Geometry.from_file(comm, old).f0
    b = Geometry.from_file(comm, standard).f0
    assert a is not None and b is not None
    xa, va = _by_position(a)
    xb, vb = _by_position(b)
    distance, index = cKDTree(xb).query(xa)
    assert distance.max() < 1e-9
    # Each file is read and partitioned on its own: on more than one rank the partitions may
    # differ, and the iterative Laplace solves then agree to their tolerance only (~1e-9)
    np.testing.assert_allclose(va, vb[index], atol=1e-7)


def test_angles_refuse_an_unknown_key():
    with pytest.raises(ValueError, match="alpha_endo_lvx") as e:
        resolve_ldrb_angles({"alpha_endo_lvx": 1})
    assert all(key in str(e.value) for key in LDRB_ANGLE_KEYS)


def test_angles_must_be_numbers():
    with pytest.raises(ValueError, match="alpha_endo_lv"):
        resolve_ldrb_angles({"alpha_endo_lv": "60"})
    with pytest.raises(ValueError, match="alpha_endo_lv"):
        resolve_ldrb_angles({"alpha_endo_lv": float("nan")})


def test_missing_angles_take_ldrb_defaults():
    a = resolve_ldrb_angles({"alpha_endo_lv": 60})
    assert list(a) == list(LDRB_ANGLE_KEYS)
    assert all(isinstance(v, float) for v in a.values())
    assert a["alpha_endo_rv"] == a["alpha_endo_sept"] == 60.0
    assert a["alpha_epi_lv"] == -50.0
    assert a["beta_endo_rv"] == -65.0


def test_load_angles_file(tmp_path):
    path = _angles_file(Path(comm.bcast(str(tmp_path), root=0)), beta_endo_rv=0.0)
    a = load_ldrb_angles(path)
    assert a["beta_endo_rv"] == 0.0 and a["beta_endo_sept"] == -65.0


def test_ldrb_defaults_match_fenicsx_ldrb():
    import ldrb

    parameters = inspect.signature(ldrb.dolfinx_ldrb).parameters
    assert LDRB_LV_DEFAULTS == {k: parameters[k].default for k in LDRB_LV_DEFAULTS}


@pytest.mark.xfail(
    strict=True,
    reason="fenicsx-ldrb 0.5.0 replaces an explicit 0 by the LV's angle (x or lv)",
)
def test_an_explicit_zero_angle_reaches_ldrb(biv, tmp_path):
    folder = Path(comm.bcast(str(tmp_path), root=0))
    arrays = []
    for beta in (0.0, -65.0):
        path = folder / f"beta{beta}.h5"
        Geometry(mesh=biv.mesh, markers=biv.markers, cfun=biv.cfun, ffun=biv.ffun, unit="cm").save(
            path
        )
        fibers_file(path, angles={"beta_endo_rv": beta})
        f0 = Geometry.from_file(comm, path).f0
        assert f0 is not None
        arrays.append(_by_position(f0))
    (xa, va), (xb, vb) = arrays
    _, index = cKDTree(xb).query(xa)
    assert not np.allclose(va, vb[index], atol=1e-6)


def test_celltype_command_still_works(file):
    r = _run("celltype", file)
    assert r.exit_code == 0, r.output
    geo = Geometry.from_file(comm, file)
    values = np.unique(geo.additional_data["celltype"].x.array)
    assert set(values) <= {0.0, 1.0, 2.0}
