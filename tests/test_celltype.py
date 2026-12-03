"""``compute_celltype``, ``add_celltype`` and ``geox celltype``."""

import logging
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from click.testing import CliRunner

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.celltype import add_celltype, compute_celltype
from cardiac_geometries.check import check, has_errors
from cardiac_geometries.cli import app
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.standard import CELLTYPE_VALUES

comm = MPI.COMM_WORLD


def _owned(u: dolfinx.fem.Function) -> np.ndarray:
    return u.x.array[: u.function_space.dofmap.index_map.size_local]


def _by_position(u: dolfinx.fem.Function) -> np.ndarray:
    """Rows (x, y, z, value) of every owned dof, sorted: independent of the partitioning."""
    n = u.function_space.dofmap.index_map.size_local
    x = u.function_space.tabulate_dof_coordinates()[:n]
    rows = np.column_stack([np.round(x, 9), u.x.array[:n]])
    rows = np.concatenate(comm.allgather(rows))
    return rows[np.lexsort(rows.T[::-1])]


def _counts(u: dolfinx.fem.Function) -> dict[int, int]:
    x = _owned(u)
    return {v: int(comm.allreduce(int(np.sum(x == v)), op=MPI.SUM)) for v in (0, 1, 2)}


def _facet_dofs(geo: Geometry, V, tags) -> np.ndarray:
    ffun = geo.ffun
    assert ffun is not None
    facets = np.concatenate([ffun.find(t) for t in tags])
    dofs = dolfinx.fem.locate_dofs_topological(V, ffun.dim, facets)
    return dofs[dofs < V.dofmap.index_map.size_local]


def _tags(geo: Geometry, names):
    return [geo.markers[n][0] for n in names]


@pytest.fixture(scope="module")
def lv(tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("lv"), root=0)
    return cgmesh.lv_ellipsoid(path, comm=comm, psize_ref=3)


@pytest.fixture(scope="module")
def biv(tmp_path_factory):
    path = comm.bcast(tmp_path_factory.mktemp("biv"), root=0)
    return cgmesh.biv_ellipsoid(path, comm=comm, char_length=1.0)


def _all(arrays) -> bool:
    return bool(comm.allreduce(all(arrays), op=MPI.LAND))


def _boundary_values(geo, f, groups):
    """(values on each group's dofs, number of dofs on two groups at once)"""
    V = f.function_space
    dofs = [set(_facet_dofs(geo, V, g).tolist()) for g in groups]
    shared = set.intersection(*dofs) if len(dofs) > 1 else set()
    return [np.array([f.x.array[d] for d in sorted(s - shared)]) for s in dofs], len(shared)


def test_lv_ellipsoid(lv):
    f = compute_celltype(lv)
    counts = _counts(f)
    print("LV counts (endo, epi, mid):", counts)
    assert sum(counts.values()) == comm.allreduce(len(_owned(f)), op=MPI.SUM)
    assert all(c > 0 for c in counts.values())
    (endo, epi), shared = _boundary_values(lv, f, [[lv.markers["ENDO"][0]], [lv.markers["EPI"][0]]])
    print("LV ambiguous nodes:", comm.allreduce(shared, op=MPI.SUM))
    assert _all(endo == 0) and _all(epi == 1)


def test_biv_ellipsoid(biv):
    f = compute_celltype(biv)
    counts = _counts(f)
    print("BiV counts (endo, epi, mid):", counts)
    assert sum(counts.values()) == comm.allreduce(len(_owned(f)), op=MPI.SUM)
    groups = [[biv.markers["LV"][0]], [biv.markers["RV"][0]], [biv.markers["EPI"][0]]]
    V = f.function_space
    sets = [set(_facet_dofs(biv, V, g).tolist()) for g in groups]
    amb = (sets[0] | sets[1]) & sets[2]
    print("BiV ambiguous nodes:", comm.allreduce(len(amb), op=MPI.SUM))
    lvv = np.array([f.x.array[d] for d in sorted(sets[0] - amb)])
    rvv = np.array([f.x.array[d] for d in sorted(sets[1] - amb)])
    epi = np.array([f.x.array[d] for d in sorted(sets[2] - amb)])
    assert _all(lvv == 0) and _all(rvv == 0) and _all(epi == 1)
    assert _all(np.isin(_owned(f), [0, 1, 2]))


def test_recipe_is_recorded(lv):
    geo = Geometry(mesh=lv.mesh, markers=lv.markers, ffun=lv.ffun, cfun=lv.cfun, unit=lv.unit)
    add_celltype(geo, endo=0.2, epi=0.25, space="DG_0")
    info = geo.additional_data_info["celltype"]
    assert info["values"] == CELLTYPE_VALUES
    assert info["recipe"] == {"method": "laplace", "endo": 0.2, "epi": 0.25, "space": "DG_0"}
    assert info["description"] == "Transmural cell type from Laplace solves"
    assert not has_errors([p for p in check(geo) if p.code == "C8"])
    assert not [p for p in check(geo) if p.code == "C8"]


def test_dg0_space(lv):
    f = compute_celltype(lv, space="DG_0")
    n = lv.mesh.topology.index_map(lv.mesh.topology.dim).size_local
    assert len(_owned(f)) == n
    assert _all(np.isin(_owned(f), [0, 1, 2]))


def test_bad_space_is_refused(lv):
    with pytest.raises(ValueError, match="space"):
        compute_celltype(lv, space="P_2")


def test_no_markers_is_refused():
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2)
    with pytest.raises(ValueError, match="lv"):
        compute_celltype(Geometry(mesh=mesh))
    with pytest.raises(ValueError, match="lv"):
        compute_celltype(Geometry(mesh=mesh, markers={"FOO": (1, 2)}))


def _save(lv, tmp_path, suffix=".h5") -> Path:
    tmp_path = comm.bcast(tmp_path, root=0)
    path = tmp_path / f"lv{suffix}"
    geo = Geometry(mesh=lv.mesh, markers=lv.markers, ffun=lv.ffun, cfun=lv.cfun, unit=lv.unit)
    geo.save(path)
    return path


def test_cli_celltype_twice(lv, tmp_path, caplog):
    path = _save(lv, tmp_path)
    runner = CliRunner()
    caplog.set_level(logging.WARNING, logger="cardiac_geometries")
    r = runner.invoke(app, ["celltype", str(path)])
    assert r.exit_code == 0, r.output
    assert "replacing" not in caplog.text
    first = Geometry.from_file(comm, path)
    before = _by_position(first.additional_data["celltype"])
    r = runner.invoke(app, ["celltype", str(path)])
    assert r.exit_code == 0, r.output
    assert "replacing the celltype" in caplog.text
    second = Geometry.from_file(comm, path)
    assert list(second.additional_data) == ["celltype"]
    assert np.array_equal(_by_position(second.additional_data["celltype"]), before)
    assert not [p for p in check(second) if p.code == "C8"]
    assert not list(path.parent.glob(".*save-tmp*"))


@pytest.mark.parametrize("suffix", [".h5", ".bp"])
def test_cli_save_failure_keeps_the_file(lv, tmp_path, monkeypatch, suffix):
    path = _save(lv, tmp_path, suffix)
    snapshot = sorted(str(p.relative_to(path)) for p in path.rglob("*")) if path.is_dir() else None
    original = path.read_bytes() if comm.rank == 0 and path.is_file() else None

    def boom(self, target, backend=None):
        # a partly written output, a directory for adios2
        if comm.rank == 0:
            if str(target).endswith(".bp"):
                Path(target).mkdir()
                (Path(target) / "partial").write_text("x")
            else:
                Path(target).write_text("x")
        raise OSError("disk full")

    monkeypatch.setattr(Geometry, "save", boom)
    r = CliRunner().invoke(app, ["celltype", str(path)])
    assert r.exit_code != 0
    comm.Barrier()
    if comm.rank == 0:
        if original is not None:
            assert path.read_bytes() == original
        else:
            assert sorted(str(p.relative_to(path)) for p in path.rglob("*")) == snapshot
        assert list(tmp_path.iterdir()) == [path]
    monkeypatch.undo()
    assert "celltype" not in Geometry.from_file(comm, path).additional_data


@pytest.mark.parametrize("suffix", [".h5", ".bp"])
def test_cli_failing_swap_fails_on_every_rank_and_keeps_the_file(lv, tmp_path, monkeypatch, suffix):
    """Rank 0 fails to move the new file into place: every rank must raise the same error
    (a rank left at a barrier would hang), and the original must stay."""
    import os

    path = _save(lv, tmp_path, suffix)
    real = os.replace

    def replace(src, dst, *args, **kwargs):
        if "save-tmp" in str(src):
            raise OSError("cannot rename")
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    r = CliRunner(env={"COLUMNS": "400"}).invoke(app, ["celltype", str(path)])
    monkeypatch.undo()
    assert r.exit_code == 1
    assert "cannot rename" in r.output
    comm.Barrier()
    if comm.rank == 0:
        assert list(tmp_path.iterdir()) == [path]
    assert "celltype" not in Geometry.from_file(comm, path).additional_data


def test_cli_celltype_on_a_bp_directory(lv, tmp_path):
    path = _save(lv, tmp_path, ".bp")
    assert path.is_dir()
    r = CliRunner().invoke(app, ["celltype", str(path)])
    assert r.exit_code == 0, r.output
    comm.Barrier()
    assert path.is_dir()
    assert "celltype" in Geometry.from_file(comm, path).additional_data
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("suffix", [".h5", ".bp"])
def test_cli_celltype_refuses_a_format0_file(lv, tmp_path, suffix):
    """A format-0 file has no unit, and its JSON files beside it would be left describing a
    file of format 1: celltype refuses it, and points to geox convert."""
    from conftest import write_format0

    folder = comm.bcast(tmp_path, root=0)
    path = folder / f"geometry{suffix}"
    old = Geometry(mesh=lv.mesh, markers=lv.markers, cfun=lv.cfun, ffun=lv.ffun)
    write_format0(path, old)
    before = sorted(p.name for p in folder.iterdir())
    r = CliRunner(env={"COLUMNS": "400"}).invoke(app, ["celltype", str(path)])
    assert r.exit_code == 1
    assert "format 0" in r.output and "geox convert" in r.output
    comm.Barrier()
    assert sorted(p.name for p in folder.iterdir()) == before
    assert Geometry.from_file(comm, path).file_format == 0


@pytest.mark.parametrize("endo, epi", [(-0.1, 0.3), (0.3, 1.5), (0.6, 0.5)])
def test_overlapping_thresholds_are_refused(lv, endo, epi):
    with pytest.raises(ValueError, match=rf"{endo}.*{epi}|endo.*epi"):
        compute_celltype(lv, endo=endo, epi=epi)
