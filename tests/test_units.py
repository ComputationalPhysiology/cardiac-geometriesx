"""The generators record the unit of their coordinates, and `from_volume` requires one."""

from mpi4py import MPI

import pytest
from click.testing import CliRunner

from cardiac_geometries import cli
from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.geometry import Geometry


def bcast(path):
    return MPI.COMM_WORLD.bcast(path, root=0)


# Each generator with the arguments that keep it small, and its default unit
GENERATORS = [
    ("lv_ellipsoid", {}, "mm"),
    ("lv_ellipsoid_2D", {}, "mm"),
    ("biv_ellipsoid", {}, "cm"),
    ("slab", {"dx": 2.0}, "mm"),
    ("cylinder", {}, "mm"),
]


@pytest.mark.parametrize("name, kwargs, unit", GENERATORS, ids=[g[0] for g in GENERATORS])
def test_generators_record_their_default_unit(name, kwargs, unit, tmp_path):
    path = bcast(tmp_path)
    geo = getattr(cgmesh, name)(path, **kwargs)
    assert geo.unit == unit
    assert Geometry.from_file(MPI.COMM_WORLD, path / "geometry.h5").unit == unit
    # the unit sits at the top level of the file, not in info
    assert "unit" not in Geometry.from_file(MPI.COMM_WORLD, path / "geometry.h5").info
    assert "unit" not in geo.info


def test_generator_takes_another_unit(tmp_path):
    path = bcast(tmp_path)
    cgmesh.slab(path, dx=2.0, unit="cm")
    assert Geometry.from_file(MPI.COMM_WORLD, path / "geometry.h5").unit == "cm"


def test_generator_refuses_an_unknown_unit(tmp_path):
    with pytest.raises(ValueError, match="furlong"):
        cgmesh.slab(bcast(tmp_path), dx=2.0, unit="furlong")


def test_cli_unit_is_recorded(tmp_path):
    path = bcast(tmp_path)
    res = CliRunner().invoke(cli.app, ["lv-ellipsoid", str(path), "--unit", "cm"])
    assert res.exit_code == 0, res.output
    assert Geometry.from_file(MPI.COMM_WORLD, path / "geometry.h5").unit == "cm"


def test_cli_refuses_an_unknown_unit(tmp_path):
    res = CliRunner().invoke(cli.app, ["slab", str(bcast(tmp_path)), "--unit", "furlong"])
    assert res.exit_code != 0


def test_from_volume_needs_a_unit(shell, tmp_path):
    volume, surfaces, _ = shell
    with pytest.raises(ValueError, match="unit"):
        cgmesh.from_volume(bcast(tmp_path), volume, surfaces=surfaces)


def test_cli_from_volume_needs_a_unit(shell, tmp_path):
    volume, surfaces, _ = shell
    args = [str(bcast(tmp_path) / "out"), str(volume)]
    for name, file in surfaces.items():
        args += ["--surface", f"{name}={file}"]
    res = CliRunner().invoke(cli.app, ["from-volume", *args])
    assert res.exit_code != 0
    assert isinstance(res.exception, ValueError)
    assert "needs unit=" in str(res.exception) and "mm" in str(res.exception)


def test_slab_passes_its_unit_to_slab_dolfinx(tmp_path, monkeypatch):
    seen = {}
    real = cgmesh.slab_dolfinx

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(cgmesh, "slab_dolfinx", spy)
    cgmesh.slab(bcast(tmp_path), dx=2.0, unit="cm", use_dolfinx=True)
    assert seen["unit"] == "cm"
