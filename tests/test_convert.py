"""``convert``: a geometry that exists in an old layout becomes one format-1 file."""

import json
import shutil
from pathlib import Path

from mpi4py import MPI

import dolfinx
import io4dolfinx
import numpy as np
import pytest
from click.testing import CliRunner
from conftest import RODERO_MAPPING

from cardiac_geometries.check import check, has_errors
from cardiac_geometries.cli import app
from cardiac_geometries.convert import convert, load_mapping
from cardiac_geometries.geometry import Geometry

comm = MPI.COMM_WORLD
serial_only = pytest.mark.skipif(comm.size > 1, reason="convert is serial only")


def read_source(folder: Path) -> Geometry:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return Geometry.from_folder(comm, folder)


def read_field(path: Path, name: str, mesh: dolfinx.mesh.Mesh) -> dolfinx.fem.Function:
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("P", 1)), name=name)
    io4dolfinx.read_function(u=u, filename=path, name=name, backend="adios2")
    return u


def by_coordinates(u: dolfinx.fem.Function) -> dict[tuple, float]:
    x = u.function_space.tabulate_dof_coordinates()
    return {tuple(np.round(p, 8)): float(v) for p, v in zip(x, u.x.array)}


def cell_tags_by_midpoint(geo: Geometry) -> dict[int, np.ndarray]:
    assert geo.cfun is not None
    tdim = geo.mesh.topology.dim
    mid = np.round(dolfinx.mesh.compute_midpoints(geo.mesh, tdim, geo.cfun.indices), 9)
    result = {}
    for t in np.unique(geo.cfun.values):
        rows = mid[geo.cfun.values == t]
        # rows stay whole: sort by x, then y, then z
        result[int(t)] = rows[np.lexsort(rows.T[::-1])]
    return result


@serial_only
def test_convert_rodero_like(rodero_like, tmp_path):
    folder, mapping = rodero_like
    geo = convert(folder, tmp_path / "rodero.h5", mapping)
    assert not has_errors(check(geo))
    new = Geometry.from_file(MPI.COMM_WORLD, tmp_path / "rodero.h5")
    assert not has_errors(check(new))
    assert new.file_format == 1
    assert new.unit == "m" and new.markers["LV_ENDO"] == [30, 2] and "LV" not in new.markers
    assert new.markers["RV_ENDO"] == [20, 2] and new.markers["EPI"] == [40, 2]
    assert new.markers["PULMONARY_VALVE"] == [10, 3]
    assert new.markers["LV_WALL"] == [1, 3] and "Myocardium" not in new.markers
    assert new.additional_data_info["celltype"]["values"] == {"endo": 0, "epi": 1, "mid": 2}
    assert new.additional_data_info["activation_time"]["unit"] == "ms"
    assert new.info["mesh_type"] == "converted"
    assert new.info["mapping"] == "inline"
    assert new.info["source"] == folder.name
    # the folder's own info.json is kept, since from_folder does not read it
    assert new.info["source_info"]["char_length"] == 1.0
    assert new.info["source_info"]["mesh_type"] == "rodero_like"

    old = read_source(folder)
    # the values of the fields are the source's, compared by the coordinates of the dofs, since
    # the new mesh numbers its dofs in its own way
    for name, source_name in (("celltype", "celltype"), ("activation_time", "lat_ms")):
        expected = by_coordinates(read_field(folder / "ep_node_fields.bp", source_name, old.mesh))
        got = by_coordinates(new.additional_data[name])
        assert got.keys() == expected.keys()
        np.testing.assert_allclose(
            [got[k] for k in expected], list(expected.values()), rtol=0, atol=1e-12
        )
    assert np.ptp(new.additional_data["activation_time"].x.array) > 1.0
    assert new.mesh.topology.index_map(3).size_global == old.mesh.topology.index_map(3).size_global
    old_tags, new_tags = cell_tags_by_midpoint(old), cell_tags_by_midpoint(new)
    assert old_tags.keys() == new_tags.keys() == {1, 2, 7, 8, 9, 10}
    for tag in old_tags:
        np.testing.assert_allclose(old_tags[tag], new_tags[tag], atol=1e-9)
    for name, axis in (("f0", 0), ("s0", 1), ("n0", 2)):
        a = getattr(new, name).x.array.reshape(-1, 3)
        assert np.allclose(a[:, axis], 1.0) and np.allclose(np.delete(a, axis, 1), 0.0)


@serial_only
def test_convert_refuses_a_field_file_of_another_mesh(rodero_like, tmp_path):
    folder, mapping = rodero_like
    src = tmp_path / "src"
    shutil.copytree(folder, src, ignore=shutil.ignore_patterns("gen", "ep_node_fields.bp"))
    other = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    V = dolfinx.fem.functionspace(other, ("P", 1))
    for name in ("celltype", "lat_ms"):
        u = dolfinx.fem.Function(V, name=name)
        io4dolfinx.write_function(
            u=u, filename=src / "ep_node_fields.bp", name=name, backend="adios2"
        )
    out = tmp_path / "out.h5"
    with pytest.raises(ValueError, match="activation_time|celltype"):
        convert(src, out, mapping)
    assert not out.exists()


@serial_only
def test_convert_refuses_a_field_of_the_same_size_on_other_cells(rodero_like, tmp_path):
    """Same number of dofs, another number of cells: the cell count catches it."""
    folder, mapping = rodero_like
    src = tmp_path / "src"
    shutil.copytree(folder, src, ignore=shutil.ignore_patterns("gen", "ep_node_fields.bp"))
    old = read_source(folder)
    n = old.mesh.topology.index_map(0).size_global
    other = dolfinx.mesh.create_unit_square(comm, 1, 1)  # 4 vertices
    assert n != other.topology.index_map(0).size_global
    V = dolfinx.fem.functionspace(other, ("P", 1))
    u = dolfinx.fem.Function(V, name="lat_ms")
    io4dolfinx.write_function(
        u=u, filename=src / "ep_node_fields.bp", name="lat_ms", backend="adios2"
    )
    with pytest.raises(ValueError, match="activation_time"):
        convert(
            src,
            tmp_path / "out.h5",
            {**mapping, "fields": {"activation_time": mapping["fields"]["activation_time"]}},
        )


@serial_only
def test_convert_refuses_a_unit_that_disagrees(rodero_like, tmp_path):
    folder, mapping = rodero_like
    geo = read_source(folder)
    geo.unit = "mm"
    saved = tmp_path / "mm.h5"
    geo.save(saved)
    with pytest.raises(ValueError, match="unit"):
        convert(saved, tmp_path / "out.h5", {"unit": "m"})
    assert not (tmp_path / "out.h5").exists()


def test_convert_refuses_unknown_mapping_keys(tmp_path):
    path = tmp_path / "m.toml"
    path.write_text('unit = "m"\nunits = "cm"\nfoo = 1\n')
    with pytest.raises(ValueError, match="foo") as e:
        load_mapping(path)
    assert "units" in str(e.value)


@serial_only
def test_convert_refuses_an_unknown_old_facet_name(rodero_like, tmp_path):
    folder, mapping = rodero_like
    bad = {**mapping, "facets": {"NOPE": "LV_ENDO"}}
    with pytest.raises(ValueError, match="NOPE"):
        convert(folder, tmp_path / "out.h5", bad)
    assert not (tmp_path / "out.h5").exists()


@serial_only
def test_convert_refuses_a_result_with_errors(rodero_like, tmp_path):
    folder, mapping = rodero_like
    bad = {**mapping, "cells": {1: "LV_ENDO"}}  # a facet name as a cell name (C4)
    with pytest.raises(ValueError, match="C4"):
        convert(folder, tmp_path / "out.h5", bad)
    assert not (tmp_path / "out.h5").exists()


def toml_of(mapping: dict) -> str:
    lines = [f'unit = "{mapping["unit"]}"', "", "[facets]"]
    lines += [f'{k} = "{v}"' for k, v in mapping["facets"].items()]
    lines += ["", "[cells]"] + [f'{k} = "{v}"' for k, v in mapping["cells"].items()]
    for name, f in mapping["fields"].items():
        lines += ["", f"[fields.{name}]", f'file = "{f["file"]}"', f'name = "{f["name"]}"']
        lines.append(f'element = "{f["element"]}"')
        if "unit" in f:
            lines.append(f'unit = "{f["unit"]}"')
        if "values" in f:
            v = ", ".join(f"{k} = {x}" for k, x in f["values"].items())
            lines.append(f"values = {{ {v} }}")
    return "\n".join(lines) + "\n"


@serial_only
def test_cli_convert(rodero_like, tmp_path):
    folder, mapping = rodero_like
    toml = tmp_path / "rodero.toml"
    toml.write_text(toml_of(mapping))
    out = tmp_path / "rodero.h5"
    result = CliRunner().invoke(app, ["convert", str(folder), str(out), "--mapping", str(toml)])
    assert result.exit_code == 0, result.output
    new = Geometry.from_file(MPI.COMM_WORLD, out)
    assert new.markers["LV_ENDO"] == [30, 2] and new.info["mapping"] == "rodero.toml"
    assert new.info["source"] == folder.name
    assert set(new.additional_data) == {"celltype", "activation_time"}
    assert load_mapping(toml)["cells"] == {
        1: "LV_WALL",
        2: "RV_WALL",
        7: "MITRAL_VALVE",
        8: "TRICUSPID_VALVE",
        9: "AORTIC_VALVE",
        10: "PULMONARY_VALVE",
    }
    assert RODERO_MAPPING["unit"] == "m"
    json.dumps(new.info)


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs 2 ranks")
def test_convert_refuses_more_than_one_rank(tmp_path):
    with pytest.raises(RuntimeError):
        convert(tmp_path / "x", tmp_path / "y.h5", {"unit": "m"})


@serial_only
def test_convert_refuses_a_missing_field_file(rodero_like, tmp_path):
    folder, mapping = rodero_like
    bad = {
        **mapping,
        "fields": {"activation_time": {**mapping["fields"]["activation_time"], "file": "nope.bp"}},
    }
    out = tmp_path / "out.h5"
    with pytest.raises(ValueError, match="activation_time") as e:
        convert(folder, out, bad)
    assert "nope.bp" in str(e.value)
    assert not out.exists()


@serial_only
def test_convert_refuses_a_field_the_file_does_not_hold(rodero_like, tmp_path):
    folder, mapping = rodero_like
    f = {**mapping["fields"]["activation_time"], "name": "absent"}
    out = tmp_path / "out.h5"
    with pytest.raises(ValueError, match="activation_time") as e:
        convert(folder, out, {**mapping, "fields": {"activation_time": f}})
    assert "absent" in str(e.value) and "lat_ms" in str(e.value)
    assert not out.exists()


@serial_only
@pytest.mark.parametrize("backend, suffix", [("adios2", ".bp"), ("h5py", ".h5")])
def test_recorded_sizes_reads_the_layout_of_io4dolfinx(tmp_path, backend, suffix):
    """Pins the layout `recorded_sizes` reads, so that a change in io4dolfinx fails here."""
    from cardiac_geometries.convert import function_names, recorded_sizes

    mesh = dolfinx.mesh.create_unit_cube(comm, 3, 3, 3)
    path = tmp_path / f"f{suffix}"
    for name, element in (("lat_ms", ("P", 1)), ("cells", ("DG", 0))):
        u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, element), name=name)
        io4dolfinx.write_function(u=u, filename=path, name=name, backend=backend)
    assert function_names(path, backend) == ["cells", "lat_ms"]
    assert recorded_sizes(path, "lat_ms", backend) == (64, 162)
    assert recorded_sizes(path, "cells", backend) == (162, 162)
    with pytest.raises(ValueError, match="nope"):
        recorded_sizes(path, "nope", backend, field="nope")


@serial_only
def test_convert_refuses_an_unreadable_layout(rodero_like, tmp_path, monkeypatch):
    """When the layout is not the one read, the size check refuses; it never skips."""
    import adios2

    folder, mapping = rodero_like

    class Reader:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def available_variables(self):
            return {"lat_ms_values": {"Shape": "315"}, "lat_ms_XDofmap": {"Shape": "x"}}

    monkeypatch.setattr(adios2, "FileReader", Reader)
    with pytest.raises(ValueError, match="cannot verify the size of field 'activation_time'"):
        convert(
            folder,
            tmp_path / "out.h5",
            {**mapping, "fields": {"activation_time": mapping["fields"]["activation_time"]}},
        )


@serial_only
def test_convert_refuses_facet_renames_that_collide(rodero_like, tmp_path):
    folder, mapping = rodero_like
    onto_existing = {**mapping, "facets": {"LV": "EPI"}}
    with pytest.raises(ValueError, match="EPI"):
        convert(folder, tmp_path / "a.h5", onto_existing)
    onto_one = {**mapping, "facets": {"LV": "LV_ENDO", "RV": "LV_ENDO"}}
    with pytest.raises(ValueError, match="LV_ENDO"):
        convert(folder, tmp_path / "b.h5", onto_one)
    assert not (tmp_path / "a.h5").exists() and not (tmp_path / "b.h5").exists()


def cube_source(tmp_path: Path, name: str, format: int) -> Path:
    """The cube as a file of the given format, written as `name` (its suffix names the backend)."""
    from conftest import make_cube_geometry, write_format0

    geo = make_cube_geometry(comm, unit="mm" if format else None)
    # io4dolfinx's adios2 backend cannot read a field whose name ends in "_time"
    geo.additional_data.pop("activation_time")
    geo.additional_data_info.pop("activation_time")
    if format == 0:  # a format-0 file holds no scalar field
        geo.additional_data, geo.additional_data_info = {}, {}
    path = tmp_path / name
    if format == 0:
        write_format0(path, geo)
    else:
        geo.save(path)
    return path


@serial_only
@pytest.mark.parametrize("format", [0, 1])
def test_convert_reads_a_bp_file_given_directly(tmp_path, format):
    source = cube_source(tmp_path, "geometry.bp", format)
    assert source.is_dir()
    out = tmp_path / "out" / "converted.h5"
    out.parent.mkdir()
    geo = convert(source, out, {"unit": "mm"})
    assert geo.markers["EPI"] == (40, 2)
    new = Geometry.from_file(comm, out)
    assert new.file_format == 1 and new.markers["Wall"] == [1, 3] and new.unit == "mm"
    assert new.info["source"] == "geometry.bp"
    assert set(new.additional_data) == ({"celltype"} if format else set())


@serial_only
def test_convert_refuses_an_out_that_would_delete_the_source(rodero_like, tmp_path):
    folder, mapping = rodero_like
    case = tmp_path / "case"
    shutil.copytree(folder, case)
    before = sorted(p.name for p in case.iterdir())
    # geometry.h5 beside the folder's geometry.bp shares its stem, and so its JSON files
    with pytest.raises(ValueError, match="geometry.bp"):
        convert(case, case / "geometry.h5", mapping)
    with pytest.raises(ValueError, match="geometry.bp"):
        convert(case / "geometry.bp", case / "geometry.h5", mapping)
    assert sorted(p.name for p in case.iterdir()) == before

    source = cube_source(tmp_path, "g.h5", 1)
    with pytest.raises(ValueError, match="g.h5"):
        convert(source, source, {"unit": "mm"})
    with pytest.raises(ValueError, match="g.h5"):
        convert(source, tmp_path / "g.bp", {"unit": "mm"})
    assert source.exists()
    # another stem in the same folder is fine
    convert(source, tmp_path / "other.h5", {"unit": "mm"})
    assert source.exists()


@serial_only
def test_convert_renames_the_facets_of_a_2d_mesh(tmp_path):
    import cardiac_geometries as cg

    geo = cg.mesh.lv_ellipsoid_2D(outdir=tmp_path / "ell", order=1, create_fibers=False)
    source = tmp_path / "ell" / "geometry.h5"
    assert source.exists()
    out = tmp_path / "ell2.h5"
    result = convert(source, out, {"unit": geo.unit or "mm", "facets": {"ENDO": "LV_ENDO"}})
    assert result.markers["LV_ENDO"] == (geo.markers["ENDO"][0], 1)
    assert "ENDO" not in result.markers
    assert result.markers["APEX"][1] == 1
