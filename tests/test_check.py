"""One test per code of ``geox check``, each on the cube with one change."""

from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from click.testing import CliRunner
from conftest import make_cube_geometry

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.check import check, has_errors
from cardiac_geometries.cli import app
from cardiac_geometries.geometry import Geometry

comm = MPI.COMM_WORLD


def codes(problems):
    return {(p.code, p.severity) for p in problems}


def retag(geo, predicate, tag):
    """Retag the exterior facets whose midpoint satisfies `predicate` as `tag`."""
    mesh = geo.mesh
    tdim = mesh.topology.dim
    idx = geo.ffun.indices
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim - 1, idx)
    values = np.where(predicate(mid.T), tag, geo.ffun.values).astype(np.int32)
    geo.ffun = dolfinx.mesh.meshtags(mesh, tdim - 1, idx, values)


def test_clean_cube_has_no_problems():
    assert check(make_cube_geometry(comm)) == []


@pytest.mark.parametrize("fmt", [0, 2])
def test_c1(fmt):
    geo = make_cube_geometry(comm)
    geo.file_format = fmt
    assert ("C1", "error") in codes(check(geo))


def test_c1_not_for_memory():
    geo = make_cube_geometry(comm)
    assert geo.file_format is None
    assert not any(p.code == "C1" for p in check(geo))


@pytest.mark.parametrize("unit", [None, "inch"])
def test_c2(unit):
    geo = make_cube_geometry(comm, unit=None)
    geo.unit = unit
    assert ("C2", "error") in codes(check(geo))


def test_c3_is_per_dimension():
    """Rodero's facet BASE (10) and cell PULMONARY_VALVE (10) share a value."""
    geo = make_cube_geometry(comm)
    geo.markers = {"Wall": (40, 3), "Other": (1, 2)}
    problems = check(geo)
    c3 = [p for p in problems if p.code == "C3"]
    assert len(c3) == 2
    assert any("facet" in p.message and "40" in p.message for p in c3)
    assert any("cell" in p.message and "1" in p.message for p in c3)


def test_c3():
    geo = make_cube_geometry(comm)
    retag(geo, lambda x: x[0] < 1e-9, 41)
    assert ("C3", "error") in codes(check(geo))


def test_c4():
    geo = make_cube_geometry(comm)
    geo.markers["LV_ENDO"] = (40, 3)
    problems = codes(check(geo))
    assert ("C4", "error") in problems
    assert not any(code == "C3" for code, _ in problems)


def test_c5():
    geo = make_cube_geometry(comm)
    geo.markers = {"ENDO": (40, 2), "Wall": (1, 3)}
    problems = check(geo)
    assert ("C5", "warning") in codes(problems)
    assert any("LV_ENDO" in p.message for p in problems if p.code == "C5")


def test_c6_rv_without_lv():
    geo = make_cube_geometry(comm)
    geo.markers["RV_ENDO"] = (40, 2)
    assert ("C6", "error") in codes(check(geo))


def test_c6_lv_without_base():
    geo = make_cube_geometry(comm)
    retag(geo, lambda x: x[0] < 1e-9, 30)
    geo.markers["LV_ENDO"] = (30, 2)
    problems = check(geo)
    assert ("C6", "error") in codes(problems)
    assert any("LV_ENDO without BASE" in p.message for p in problems if p.code == "C6")


def test_c6_lv_without_epi():
    geo = make_cube_geometry(comm)
    retag(geo, lambda x: x[0] < 1e-9, 30)
    geo.markers = {"LV_ENDO": (30, 2), "BASE": (40, 2), "Wall": (1, 3)}
    problems = check(geo)
    messages = [p.message for p in problems if p.code == "C6"]
    assert messages == ["LV_ENDO without EPI"]


def test_c7_missing_s0():
    geo = make_cube_geometry(comm)
    geo.s0 = None
    assert ("C7", "error") in codes(check(geo))


def test_c7_not_unit():
    geo = make_cube_geometry(comm)
    geo.f0.x.array[:] *= 1.1
    assert ("C7", "error") in codes(check(geo))


def test_c7_not_orthogonal():
    geo = make_cube_geometry(comm)
    geo.s0.x.array.reshape(-1, 3)[:, :] = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    assert ("C7", "error") in codes(check(geo))


def test_c8_no_info():
    geo = make_cube_geometry(comm)
    del geo.additional_data_info["activation_time"]
    assert ("C8", "error") in codes(check(geo))


def test_c8_value_outside_legend():
    geo = make_cube_geometry(comm)
    geo.additional_data["celltype"].x.array[:] = 2.5
    assert ("C8", "error") in codes(check(geo))


def test_c8_wrong_unit():
    geo = make_cube_geometry(comm)
    geo.additional_data_info["activation_time"] = {"unit": "s"}
    assert ("C8", "error") in codes(check(geo))


def _celltype_on(geo, family, degree):
    V = dolfinx.fem.functionspace(geo.mesh, (family, degree))
    u = dolfinx.fem.Function(V, name="celltype")
    u.x.array[:] = 1.0
    geo.additional_data["celltype"] = u


def test_c8_celltype_on_p2():
    geo = make_cube_geometry(comm)
    _celltype_on(geo, "P", 2)
    assert ("C8", "error") in codes(check(geo))


def test_c8_activation_time_on_dg0():
    geo = make_cube_geometry(comm)
    V = dolfinx.fem.functionspace(geo.mesh, ("DG", 0))
    geo.additional_data["activation_time"] = dolfinx.fem.Function(V, name="activation_time")
    assert ("C8", "error") in codes(check(geo))


def test_c8_celltype_on_dg0_is_fine():
    geo = make_cube_geometry(comm)
    _celltype_on(geo, "DG", 0)
    assert not any(p.code == "C8" for p in check(geo))


def test_c8_reserved_name_as_meshtags():
    geo = make_cube_geometry(comm)
    geo.additional_data["celltype"] = geo.cfun
    assert ("C8", "error") in codes(check(geo))


def test_c8_empty_legend():
    geo = make_cube_geometry(comm)
    geo.additional_data_info["celltype"] = {"values": {}}
    assert ("C8", "error") in codes(check(geo))


def test_c9():
    geo = make_cube_geometry(comm)
    geo.markers["BASE"] = (99, 2)
    assert ("C9", "warning") in codes(check(geo))


def test_c10():
    geo = make_cube_geometry(comm)
    mesh = geo.mesh
    retag(geo, lambda x: np.zeros(x.shape[1], dtype=bool), 40)
    idx = geo.ffun.indices
    mid = dolfinx.mesh.compute_midpoints(mesh, 2, idx)
    keep = (mid[:, 0] < 1e-9) | (mid[:, 1] < 1e-9) | (mid[:, 2] < 1e-9)
    geo.ffun = dolfinx.mesh.meshtags(mesh, 2, idx[keep], geo.ffun.values[keep])
    problems = check(geo)
    assert ("C10", "warning") in codes(problems)
    assert any("54" in p.message for p in problems if p.code == "C10")


def test_errors_before_warnings():
    geo = make_cube_geometry(comm)
    geo.markers["BASE"] = (99, 2)
    geo.unit = None
    sev = [p.severity for p in check(geo)]
    assert sev == sorted(sev, key=lambda s: s != "error")


def test_mesh_only_geometry():
    cube = make_cube_geometry(comm)
    geo = Geometry(mesh=cube.mesh, unit="mm")
    problems = check(geo)
    assert [p.code for p in problems] == ["C10"]
    assert "108" in problems[0].message


def test_counts_are_global():
    geo = make_cube_geometry(comm)
    geo.ffun = None
    (p,) = [p for p in check(geo) if p.code == "C10"]
    assert "108" in p.message


def test_cli_check_exit_codes(tmp_path: Path):
    tmp_path = comm.bcast(tmp_path, root=0)
    good = tmp_path / "good.h5"
    bad = tmp_path / "bad.h5"
    make_cube_geometry(comm).save(good)
    # a file with no unit
    geo = make_cube_geometry(comm, unit=None)
    geo.save(bad)
    runner = CliRunner()
    res = runner.invoke(app, ["check", str(good)])
    assert res.exit_code == 0
    if comm.rank == 0:
        assert "no problems" in res.output
    res = runner.invoke(app, ["check", str(bad)])
    assert res.exit_code == 1
    if comm.rank == 0:
        assert "C2 error" in res.output


@pytest.mark.parametrize(
    "name",
    [
        "lv_ellipsoid",
        "biv_ellipsoid",
        "lv_ellipsoid_2D",
        "slab",
        "cylinder",
    ],
)
def test_generators_pass_check(name, tmp_path: Path):
    tmp_path = comm.bcast(tmp_path, root=0)
    kwargs = {} if name == "lv_ellipsoid_2D" else {"create_fibers": True}
    getattr(cgmesh, name)(tmp_path, comm=comm, **kwargs)
    # the file the generator wrote, read back
    geo = Geometry.from_file(comm, tmp_path / "geometry.h5")
    problems = check(geo)
    for p in problems:
        print(p)
    assert not has_errors(problems)


def test_cli_check_accepts_an_adios2_directory(tmp_path: Path):
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / "cube.bp"
    make_cube_geometry(comm, fibers=False, fields=False).save(path)
    assert path.is_dir()
    r = CliRunner().invoke(app, ["check", str(path)])
    assert r.exit_code == 0, r.output
    assert comm.rank != 0 or "no problems" in r.output
