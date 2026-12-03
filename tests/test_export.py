import json
import sys

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from click.testing import CliRunner
from conftest import make_cube_geometry, write_format0

from cardiac_geometries import Geometry, cli, mesh, utils
from cardiac_geometries.export import export

comm = MPI.COMM_WORLD
serial_only = pytest.mark.skipif(comm.size > 1, reason="export works in serial.")
pv = pytest.importorskip("pyvista")


def _read(path):
    return pv.read(str(path))


@serial_only
def test_export_cube(tmp_path):
    geo = make_cube_geometry(comm)
    files = export(geo, tmp_path / "viz")
    names = {f.name for f in files}
    assert names == {"volume.vtu", "facets.vtu", "markers.json"}
    volume = _read(tmp_path / "viz" / "volume.vtu")
    assert volume.n_cells == 162
    assert volume.n_points == 64
    assert {"celltype", "activation_time"} <= set(volume.point_data.keys())
    for name in ("Cell tags", "f0", "s0", "n0"):
        assert name in volume.cell_data
    for name in ("f0", "s0", "n0"):
        assert volume.cell_data[name].shape == (162, 3)
    facets = _read(tmp_path / "viz" / "facets.vtu")
    assert facets.n_cells == 108
    assert "Facet tags" in facets.cell_data
    assert json.loads((tmp_path / "viz" / "markers.json").read_text()) == {
        k: list(v) for k, v in geo.markers.items()
    }


@serial_only
@pytest.mark.parametrize("space", ["P_2", "Quadrature_2"])
def test_export_fibres_on_other_spaces(space, tmp_path):
    geo = make_cube_geometry(comm, fibres=False, fields=False)
    V = utils.space_from_string(space, geo.mesh, dim=3)
    f0 = dolfinx.fem.Function(V, name="f0")
    f0.x.array[:] = np.tile([1.0, 0.0, 0.0], f0.x.array.size // 3)
    geo.f0 = f0
    files = {f.name for f in export(geo, tmp_path / "viz")}
    n = V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts
    if space == "P_2":
        assert "f0.vtu" in files
        assert _read(tmp_path / "viz" / "f0.vtu").n_points == n
        assert "f0" not in _read(tmp_path / "viz" / "volume.vtu").point_data
    else:
        assert "f0_points.vtu" in files
        cloud = _read(tmp_path / "viz" / "f0_points.vtu")
        assert cloud.n_points == n
        assert cloud.point_data["f0"].shape == (n, 3)


@serial_only
def test_mesh_only(tmp_path):
    geo = make_cube_geometry(comm, fibres=False, fields=False)
    geo.ffun = None
    geo.cfun = None
    files = export(geo, tmp_path / "viz")
    assert sorted(f.name for f in files) == ["markers.json", "volume.vtu"]
    assert sorted(p.name for p in (tmp_path / "viz").glob("*.vtu")) == ["volume.vtu"]


@serial_only
def test_format0_file(tmp_path):
    geo = make_cube_geometry(comm, fields=False)
    path = tmp_path / "old.h5"
    write_format0(path, geo)
    old = Geometry.from_file(comm, path)
    files = {f.name for f in export(old, tmp_path / "viz")}
    assert "volume.vtu" in files


@serial_only
def test_export_without_pyvista(monkeypatch, tmp_path):
    geo = make_cube_geometry(comm)
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(ImportError, match=r"cardiac-geometriesx\[pyvista\]"):
        export(geo, tmp_path / "viz")


@serial_only
def test_cli_export_default_folder(tmp_path):
    geo = make_cube_geometry(comm)
    geo.save(tmp_path / "geometry.h5")
    res = CliRunner().invoke(cli.app, ["export", str(tmp_path / "geometry.h5")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "geometry-viz" / "volume.vtu").exists()
    out = tmp_path / "other"
    res = CliRunner().invoke(cli.app, ["export", str(tmp_path / "geometry.h5"), "-o", str(out)])
    assert res.exit_code == 0, res.output
    assert (out / "volume.vtu").exists()


@serial_only
def test_cli_export_adios2_file(tmp_path):
    geo = make_cube_geometry(comm, fields=False)
    geo.save(tmp_path / "geometry.bp", backend="adios2")
    res = CliRunner().invoke(cli.app, ["export", str(tmp_path / "geometry.bp")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "geometry-viz" / "volume.vtu").exists()


def _python_generator(name, out):
    if name == "lv_ellipsoid":
        mesh.lv_ellipsoid(out, create_fibers=True, psize_ref=6)
    elif name == "biv_ellipsoid":
        mesh.biv_ellipsoid(out, create_fibers=True)
    elif name == "slab":
        mesh.slab(out, create_fibers=True, dx=1.0)
    elif name == "slab_dolfinx":
        mesh.slab(out, create_fibers=True, dx=1.0, use_dolfinx=True)
    else:
        mesh.cylinder(out, create_fibers=True, r_inner=5, r_outer=10, height=5, char_length=4)


@pytest.mark.parametrize(
    "name", ["lv_ellipsoid", "biv_ellipsoid", "slab", "slab_dolfinx", "cylinder"]
)
def test_python_generators_write_no_visualisation(name, tmp_path):
    if name == "biv_ellipsoid":
        pytest.importorskip("ldrb")
    out = comm.bcast(tmp_path, root=0) / "out"
    _python_generator(name, out)
    comm.barrier()
    files = sorted(p.name for p in out.iterdir())
    assert not [f for f in files if f.endswith((".xdmf", ".bp")) or "-viz" in f], files
    assert [f for f in files if f.startswith("geometry.")] == ["geometry.h5"]


@serial_only
def test_generator_exports_unless_told_not_to(tmp_path):
    out = tmp_path / "a"
    res = CliRunner().invoke(cli.lv_ellipsoid, [str(out), "--psize-ref", "6"])
    assert res.exit_code == 0, res.output
    assert (out / "viz" / "volume.vtu").exists()
    out = tmp_path / "b"
    res = CliRunner().invoke(cli.lv_ellipsoid, [str(out), "--psize-ref", "6", "--no-export"])
    assert res.exit_code == 0, res.output
    assert not (out / "viz").exists()


@serial_only
def test_generator_without_pyvista_warns(monkeypatch, tmp_path, caplog):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    out = tmp_path / "a"
    res = CliRunner().invoke(cli.lv_ellipsoid, [str(out), "--psize-ref", "6"])
    assert res.exit_code == 0, res.output
    assert (out / "geometry.h5").exists()
    assert not (out / "viz").exists()
    assert "pip install cardiac-geometriesx[pyvista]" in caplog.text


@serial_only
def test_a_failing_export_after_a_generator_only_warns(monkeypatch, tmp_path, caplog):
    import cardiac_geometries.export as export_module

    def boom(geo, folder):
        raise RuntimeError("no display")

    monkeypatch.setattr(export_module, "export", boom)
    out = tmp_path / "a"
    res = CliRunner().invoke(cli.lv_ellipsoid, [str(out), "--psize-ref", "6"])
    assert res.exit_code == 0, res.output
    assert (out / "geometry.h5").exists()
    assert str(out / "geometry.h5") in caplog.text
    assert "geox export" in caplog.text and "no display" in caplog.text


@pytest.mark.skipif(comm.size == 1, reason="needs more than one rank")
def test_generator_on_several_ranks_does_not_export(tmp_path, caplog):
    out = comm.bcast(tmp_path, root=0) / "a"
    res = CliRunner().invoke(cli.lv_ellipsoid, [str(out), "--psize-ref", "6"])
    assert res.exit_code == 0, res.output
    assert (out / "geometry.h5").exists()
    assert not (out / "viz").exists()
    if comm.rank == 0:
        assert "geox export" in caplog.text


@serial_only
def test_export_puts_every_value_on_its_own_cell_or_point(tmp_path):
    geo = make_cube_geometry(comm, fibres=False, fields=False)
    mesh_ = geo.mesh
    tdim = mesh_.topology.dim
    ncells = mesh_.topology.index_map(tdim).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh_, tdim, np.arange(ncells, dtype=np.int32))

    def rule(p):
        # not 0.5: the cube's cell midpoints lie exactly there
        return (1 + (p[:, 0] > 0.46) + 2 * (p[:, 1] > 0.46)).astype(np.int32)

    geo.cfun = dolfinx.mesh.meshtags(mesh_, tdim, np.arange(ncells, dtype=np.int32), rule(mid))

    def poly(x):
        return x[0] + 2 * x[1] + 3 * x[2]

    def poly2(x):
        return x[0] ** 2 + x[1] * x[2] + x[2]

    dg0 = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh_, ("DG", 0, (3,))), name="mid")
    # DG0 dof i belongs to cell i here, so look the cells up through the dofmap
    cell_of_dof = np.empty(ncells, dtype=np.int32)
    cell_of_dof[dg0.function_space.dofmap.list[:, 0]] = np.arange(ncells)
    dg0.x.array.reshape(-1, 3)[:] = mid[cell_of_dof]

    p1 = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh_, ("P", 1)), name="lin")
    p1.interpolate(poly)
    p2 = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh_, ("P", 2)), name="quad")
    p2.interpolate(poly2)
    q2 = dolfinx.fem.Function(utils.space_from_string("Quadrature_2", mesh_, dim=1), name="qpts")
    xq = q2.function_space.tabulate_dof_coordinates()
    q2.x.array[:] = poly2(xq.T)
    geo.additional_data = {"mid": dg0, "lin": p1, "quad": p2, "qpts": q2}
    export(geo, tmp_path)

    volume = _read(tmp_path / "volume.vtu")
    np.testing.assert_array_equal(volume.cell_data["Cell tags"], rule(volume.cell_centers().points))
    np.testing.assert_allclose(volume.cell_data["mid"], volume.cell_centers().points, atol=1e-12)
    np.testing.assert_allclose(volume.point_data["lin"], poly(volume.points.T), atol=1e-12)
    quad = _read(tmp_path / "quad.vtu")
    np.testing.assert_allclose(quad.point_data["quad"], poly2(quad.points.T), atol=1e-12)
    qpts = _read(tmp_path / "qpts_points.vtu")
    np.testing.assert_allclose(qpts.point_data["qpts"], poly2(qpts.points.T), atol=1e-12)
