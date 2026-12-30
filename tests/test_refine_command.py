"""``geox refine``: refinement that carries the tags and the fields, on any number of ranks."""

import logging

from mpi4py import MPI

import dolfinx
import fenicsx_compat
import numpy as np
import pytest
import ufl
from click.testing import CliRunner
from scipy.spatial import cKDTree

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.check import check
from cardiac_geometries.cli import app
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.steps import celltype_file, fibers_file, refine_file

comm = MPI.COMM_WORLD
FACETS = ("LV", "RV", "EPI", "BASE")


@pytest.fixture(scope="module")
def biv(tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("biv"), root=0)
    return cgmesh.biv_ellipsoid(path, char_length=0.5, create_fibers=False, comm=comm)


@pytest.fixture
def folder(tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    return folder


def _save(biv, path, **extra):
    if comm.rank == 0:
        path.parent.mkdir(exist_ok=True)
    comm.barrier()
    geo = Geometry(
        mesh=biv.mesh,
        markers=dict(biv.markers),
        cfun=biv.cfun,
        ffun=biv.ffun,
        unit="cm",
        **extra,
    )
    geo.save(path)
    return geo


@pytest.fixture
def src(biv, folder):
    path = folder / "in" / "biv.h5"
    _save(biv, path)
    return path


def _refine(src, out, *args):
    res = CliRunner(env={"COLUMNS": "400"}).invoke(app, ["refine", str(src), str(out), *args])
    return res


def _count_and_area(geo, tag):
    mesh = geo.mesh
    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    n_local = mesh.topology.index_map(tdim - 1).size_local
    count = comm.allreduce(int(np.sum(geo.ffun.values[geo.ffun.indices < n_local] == tag)))
    ds = ufl.Measure("ds", domain=mesh, subdomain_data=geo.ffun)
    area = comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * ds(tag))))
    return count, area


@pytest.mark.parametrize("levels", [1, 2])
def test_refine_keeps_the_facet_tags(src, folder, levels):
    out = folder / "out.h5"
    refine_file(src, out, levels=levels, comm=comm)
    before = Geometry.from_file(comm, src)
    after = Geometry.from_file(comm, out)
    for name in FACETS:
        tag = before.markers[name][0]
        n0, a0 = _count_and_area(before, tag)
        n1, a1 = _count_and_area(after, after.markers[name][0])
        assert n0 > 0
        assert n1 == 4**levels * n0, name
        assert a1 == pytest.approx(a0, rel=1e-12), name
    assert after.markers == before.markers


def test_refine_keeps_the_cell_tags(src, folder):
    out = folder / "out.h5"
    refine_file(src, out, levels=1, comm=comm)
    before = Geometry.from_file(comm, src)
    after = Geometry.from_file(comm, out)

    def count(geo):
        n = geo.mesh.topology.index_map(3).size_local
        tag = geo.markers["Myocardium"][0]
        return comm.allreduce(int(np.sum(geo.cfun.values[geo.cfun.indices < n] == tag)))

    assert count(after) == 8 * count(before) > 0


def _gather_p1(f):
    n = f.function_space.dofmap.index_map.size_local
    x = f.function_space.tabulate_dof_coordinates()[:n]
    return np.concatenate(comm.allgather(x)), np.concatenate(comm.allgather(f.x.array[:n].copy()))


def _edge_midpoints(mesh, f_xs, f_vs):
    """Midpoint and mean end value of every edge of `mesh` (duplicates across ranks)."""
    mesh.topology.create_entities(1)
    mesh.topology.create_connectivity(1, 3)
    im = mesh.topology.index_map(1)
    edges = np.arange(im.size_local + im.num_ghosts, dtype=np.int32)
    geo_nodes = dolfinx.mesh.entities_to_geometry(mesh, 1, edges)
    pts = mesh.geometry.x[geo_nodes]  # (n, 2, 3)
    tree = cKDTree(f_xs)
    d, i = tree.query(pts.reshape(-1, 3))
    assert d.max() < 1e-12
    vals = f_vs[i].reshape(-1, 2)
    mid = pts.mean(axis=1)
    return np.concatenate(comm.allgather(mid)), np.concatenate(comm.allgather(vals.mean(axis=1)))


def test_refine_interpolates_a_p1_field_exactly(biv, folder):
    path = folder / "in" / "p1.h5"
    V = dolfinx.fem.functionspace(biv.mesh, ("Lagrange", 1))
    u = dolfinx.fem.Function(V, name="u")
    rng = np.random.default_rng(1 + comm.rank)
    u.x.array[:] = rng.random(len(u.x.array))
    u.x.scatter_forward()
    _save(biv, path, additional_data={"u": u})
    out = folder / "out.h5"
    refine_file(path, out, levels=1, comm=comm)
    old = Geometry.from_file(comm, path)
    new = Geometry.from_file(comm, out)
    xs0, vs0 = _gather_p1(old.additional_data["u"])
    xs1, vs1 = _gather_p1(new.additional_data["u"])
    tol = 1e-12 * np.abs(vs0).max()
    d, i = cKDTree(xs0).query(xs1)
    original = d < 1e-12
    assert original.sum() == len(xs0)
    assert np.abs(vs1[original] - vs0[i[original]]).max() <= tol
    mids, means = _edge_midpoints(old.mesh, xs0, vs0)
    d, j = cKDTree(mids).query(xs1[~original])
    assert d.max() < 1e-12
    assert np.abs(vs1[~original] - means[j]).max() <= tol


def test_refine_inherits_a_dg0_field_exactly(biv, folder):
    path = folder / "in" / "dg0.h5"
    V = dolfinx.fem.functionspace(biv.mesh, ("DG", 0))
    q = dolfinx.fem.Function(V, name="q")
    im = biv.mesh.topology.index_map(3)
    start = im.local_range[0]
    q.x.array[:] = start + np.arange(len(q.x.array))
    q.x.scatter_forward()
    _save(biv, path, additional_data={"q": q})
    out = folder / "out.h5"
    refine_file(path, out, levels=1, comm=comm)
    old = Geometry.from_file(comm, path)
    new = Geometry.from_file(comm, out)

    def cells(geo, f):
        mesh = geo.mesh
        n = mesh.topology.index_map(3).size_local
        pts = mesh.geometry.x[fenicsx_compat.dofmap(mesh)[:n]]
        vals = f.x.array[f.function_space.dofmap.list[:n, 0]]
        return pts, vals

    old_pts, old_vals = cells(old, old.additional_data["q"])
    new_pts, new_vals = cells(new, new.additional_data["q"])
    old_pts = np.concatenate(comm.allgather(old_pts))
    old_vals = np.concatenate(comm.allgather(old_vals))
    by_value = {int(v): p for v, p in zip(old_vals, old_pts)}
    assert len(by_value) == len(old_vals)
    assert np.array_equal(new_vals, np.round(new_vals))
    assert set(map(int, new_vals)) <= set(by_value)
    for p, v in zip(new_pts, new_vals):
        verts = by_value[int(v)]
        T = (verts[1:] - verts[0]).T
        lam = np.linalg.solve(T, p.mean(axis=0) - verts[0])
        bary = np.concatenate([[1 - lam.sum()], lam])
        assert bary.min() >= -1e-12
    assert comm.allreduce(len(new_vals)) == 8 * len(old_vals)


def test_refine_refuses_a_p1_categorical_field(src, folder):
    celltype_file(src, space="P_1", comm=comm)
    res = _refine(src, folder / "out.h5", "--levels", "1")
    assert res.exit_code != 0
    assert "celltype" in res.output and "--drop" in res.output
    assert not (folder / "out.h5").exists()


def test_refine_drops_it_when_asked(src, folder):
    celltype_file(src, space="P_1", comm=comm)
    out = folder / "out.h5"
    res = _refine(src, out, "--levels", "1", "--drop", "celltype")
    assert res.exit_code == 0, res.output
    assert "celltype" not in Geometry.from_file(comm, out).additional_data


def test_refine_carries_a_dg0_celltype(src, folder):
    celltype_file(src, space="DG_0", comm=comm)
    out = folder / "out.h5"
    refine_file(src, out, levels=1, comm=comm)
    geo = Geometry.from_file(comm, out)
    ct = geo.additional_data["celltype"]
    n = geo.mesh.topology.index_map(3).size_local
    values = np.unique(ct.x.array[ct.function_space.dofmap.list[:n, 0]])
    assert set(values) <= {0, 1, 2}
    assert geo.additional_data_info["celltype"]["values"]


def test_refine_drops_the_fibers_with_a_warning(src, folder, caplog):
    pytest.importorskip("ldrb")
    fibers_file(src, space="P_1", comm=comm)
    out = folder / "out.h5"
    with caplog.at_level(logging.WARNING):
        refine_file(src, out, levels=1, comm=comm)
    assert "geox fibers" in caplog.text
    geo = Geometry.from_file(comm, out)
    assert geo.f0 is None and geo.s0 is None and geo.n0 is None


def test_refine_keeps_unit_electrodes_and_markers(src, folder):
    geo = Geometry.from_file(comm, src)
    geo.electrodes = {"A": [1.0, 2.0, 3.0]}
    geo.info["note"] = "kept"
    geo.save_replacing(src)
    out = folder / "out.h5"
    refine_file(src, out, levels=2, comm=comm)
    new = Geometry.from_file(comm, out)
    assert new.unit == "cm"
    assert new.electrodes == {"A": [1.0, 2.0, 3.0]}
    assert new.markers == geo.markers
    assert new.info["note"] == "kept"
    assert new.info["mesh_refinement"] == {"levels": 2, "dropped": []}
    assert "refine" not in new.info


def test_refine_records_what_was_dropped(src, folder):
    celltype_file(src, space="P_1", comm=comm)
    out = folder / "out.h5"
    refine_file(src, out, levels=1, drop=["celltype"], comm=comm)
    assert Geometry.from_file(comm, out).info["mesh_refinement"] == {
        "levels": 1,
        "dropped": ["celltype"],
    }


def test_refine_carries_meshtags_of_facets(biv, folder):
    path = folder / "in" / "tags.h5"
    tags = dolfinx.mesh.meshtags(
        biv.mesh, 2, biv.ffun.indices, np.asarray(biv.ffun.values, dtype=np.int32)
    )
    _save(biv, path, additional_data={"extra": tags})
    out = folder / "out.h5"
    refine_file(path, out, levels=1, comm=comm)
    new = Geometry.from_file(comm, out)
    assert isinstance(new.additional_data["extra"], dolfinx.mesh.MeshTags)
    assert new.additional_data["extra"].dim == 2


def test_refine_drops_edge_and_vertex_tags(biv, folder, caplog):
    path = folder / "in" / "vtx.h5"
    mesh = biv.mesh
    vfun = dolfinx.mesh.meshtags(
        mesh, 0, np.array([0], dtype=np.int32), np.array([7], dtype=np.int32)
    )
    geo = _save(biv, path, vfun=vfun)
    geo.markers["VTX"] = (7, 0)
    geo.save_replacing(path)
    assert Geometry.from_file(comm, path).vfun is not None
    out = folder / "out.h5"
    with caplog.at_level(logging.WARNING):
        refine_file(path, out, levels=1, comm=comm)
    assert "vertex" in caplog.text
    new = Geometry.from_file(comm, out)
    assert new.vfun is None and "VTX" not in new.markers
    assert not [p for p in check(new) if p.code == "C3"]


def test_refine_refuses_levels_below_one(src, folder):
    with pytest.raises(ValueError, match="levels"):
        refine_file(src, folder / "out.h5", levels=0, comm=comm)
    res = _refine(src, folder / "out.h5", "--levels", "0")
    assert res.exit_code != 0 and "levels" in res.output


def test_refine_refuses_an_unknown_drop_name(src, folder):
    with pytest.raises(ValueError, match="nothing"):
        refine_file(src, folder / "out.h5", levels=1, drop=["nothing"], comm=comm)
    res = _refine(src, folder / "out.h5", "--levels", "1", "--drop", "nothing")
    assert res.exit_code != 0 and "nothing" in res.output


def test_refine_refuses_a_curved_mesh(folder):
    """dolfinx's refine crashes the process on a mesh of degree 2: it is refused first."""
    path = folder / "p2"
    cgmesh.biv_ellipsoid(path, char_length=1.0, create_fibers=False, order=2, comm=comm)
    src = path / "geometry.h5"
    out = folder / "out.h5"
    with pytest.raises(ValueError, match="degree 2"):
        refine_file(src, out, levels=1, comm=comm)
    res = _refine(src, out, "--levels", "1")
    assert res.exit_code != 0 and "degree 2" in res.output
    assert not out.exists()


def test_refine_describes_a_field_it_cannot_carry_briefly():
    """A quadrature field is named by its family and degree, not by its points."""
    import basix.ufl

    from cardiac_geometries.refine import refine_geometry

    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    element = basix.ufl.quadrature_element(mesh.basix_cell(), value_shape=(), degree=2)
    q = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, element), name="q")
    geo = Geometry(mesh=mesh, markers={}, additional_data={"q": q}, unit="mm")
    with pytest.raises(ValueError) as e:
        refine_geometry(geo, 1)
    message = str(e.value)
    assert "'q'" in message and "quadrature2" in message and "--drop q" in message
    assert "array" not in message and "\n" not in message


def test_refining_twice_records_the_total(src, folder):
    """A refined file refined again records every level and every dropped field."""
    celltype_file(src, space="P_1", comm=comm)
    once, thrice = folder / "once.h5", folder / "thrice.h5"
    refine_file(src, once, levels=1, drop=["celltype"], comm=comm)
    refine_file(once, thrice, levels=2, comm=comm)
    assert Geometry.from_file(comm, thrice).info["mesh_refinement"] == {
        "levels": 3,
        "dropped": ["celltype"],
    }


def test_refine_runs_again_onto_an_existing_bp(src, folder):
    """An adios2 OUT is a folder, which a second run replaces."""
    out = folder / "out.bp"
    for _ in range(2):
        res = _refine(src, out, "--levels", "1")
        assert res.exit_code == 0, res.output
    assert out.is_dir()
    assert Geometry.from_file(comm, out).info["mesh_refinement"]["levels"] == 1


def test_refine_drops_the_coordinates_with_a_warning(biv, caplog):
    """The coordinates are computed again on the refined mesh, as the fibers are."""
    from cardiac_geometries.refine import refine_geometry

    geo = Geometry(mesh=biv.mesh, markers=biv.markers, cfun=biv.cfun, ffun=biv.ffun)
    z = dolfinx.fem.Function(dolfinx.fem.functionspace(geo.mesh, ("Lagrange", 1)), name="z")
    geo.coordinates = {"uvc": {"z": z}}
    with caplog.at_level(logging.WARNING):
        refined = refine_geometry(geo, 1)
    assert refined.coordinates == {}
    assert "ventricular coordinates" in caplog.text and "'uvc'" in caplog.text
