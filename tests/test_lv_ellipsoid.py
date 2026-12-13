"""The transmural coordinate of the LV ellipsoid's analytic fibers.

The fiber directions of ``lv_ellipsoid`` come from the ellipsoid's parametrization at a
transmural coordinate t, which also sets the fiber angle. By default (``fiber_transmural =
"analytic"``) t is that of the ellipsoid itself, as in the benchmark of Land et al. (2015);
``"laplace"`` takes it from a Laplace problem between ENDO and EPI instead, the only choice
before 0.26. The two differ most near the apex.
"""

import json
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest
from click.testing import CliRunner

from cardiac_geometries import cli, mesh
from cardiac_geometries.fibers import generate_fibers
from cardiac_geometries.fibers.lv_ellipsoid import create_microstructure
from cardiac_geometries.geometry import Geometry

RADII = dict(r_short_endo=7.0, r_short_epi=10.0, r_long_endo=17.0, r_long_epi=20.0)
#: Land et al. (2015), problem 3
ANGLES = dict(fiber_angle_endo=90.0, fiber_angle_epi=-90.0)


def _folder(tmp_path: Path, name: str) -> Path:
    return MPI.COMM_WORLD.bcast(tmp_path / name, root=0)


def _microstructure(geo, transmural: str):
    return create_microstructure(
        mesh=geo.mesh,
        ffun=geo.ffun,
        markers=geo.markers,
        function_space="P_1",
        alpha_endo=ANGLES["fiber_angle_endo"],
        alpha_epi=ANGLES["fiber_angle_epi"],
        transmural=transmural,
        r_short_endo=RADII["r_short_endo"],
        r_short_epi=RADII["r_short_epi"],
        r_long_endo=RADII["r_long_endo"],
        r_long_epi=RADII["r_long_epi"],
    )


def _max_difference(a, b) -> float:
    local = np.abs(a.x.array - b.x.array).max(initial=0.0)
    return MPI.COMM_WORLD.allreduce(local, op=MPI.MAX)


@pytest.fixture(scope="module")
def default_folder(tmp_path_factory):
    return MPI.COMM_WORLD.bcast(tmp_path_factory.mktemp("lv_default"), root=0)


@pytest.fixture(scope="module")
def default_geo(default_folder):
    return mesh.lv_ellipsoid(default_folder, create_fibers=True, psize_ref=3.0, **RADII, **ANGLES)


def test_lv_ellipsoid_fibers_use_the_analytic_transmural_coordinate_by_default(default_geo):
    analytic = _microstructure(default_geo, "analytic")
    laplace = _microstructure(default_geo, "laplace")
    assert _max_difference(default_geo.f0, analytic.f0) < 1e-12
    assert _max_difference(default_geo.n0, analytic.n0) < 1e-12
    # The control: the Laplace coordinate gives other fibers
    assert _max_difference(default_geo.f0, laplace.f0) > 0.1


def test_lv_ellipsoid_records_the_transmural_coordinate(default_geo, default_folder):
    info = json.loads((default_folder / "info.json").read_text())
    assert info["fiber_transmural"] == "analytic"


def test_lv_ellipsoid_laplace_transmural_coordinate(tmp_path):
    folder = _folder(tmp_path, "lv_laplace")
    geo = mesh.lv_ellipsoid(
        folder, create_fibers=True, psize_ref=3.0, fiber_transmural="laplace", **RADII, **ANGLES
    )
    laplace = _microstructure(geo, "laplace")
    assert _max_difference(geo.f0, laplace.f0) < 1e-12
    assert json.loads((folder / "info.json").read_text())["fiber_transmural"] == "laplace"


def test_lv_ellipsoid_refuses_an_unknown_transmural_coordinate(tmp_path):
    folder = _folder(tmp_path, "lv_bad")
    with pytest.raises(ValueError, match="fiber_transmural"):
        mesh.lv_ellipsoid(folder, create_fibers=True, fiber_transmural="harmonic")
    assert not (folder / "lv_ellipsoid.msh").exists()


def test_generate_fibers_passes_the_transmural_coordinate(default_geo):
    """What refining a geometry does with its info: the recorded choice is kept."""
    fibers = generate_fibers(
        "lv_ellipsoid",
        default_geo.mesh,
        ffun=default_geo.ffun,
        markers=default_geo.markers,
        fiber_space="P_1",
        fiber_transmural="laplace",
        **ANGLES,
        **RADII,
    )
    laplace = _microstructure(default_geo, "laplace")
    assert _max_difference(fibers.f0, laplace.f0) < 1e-12


@pytest.mark.parametrize("transmural", ["analytic", "laplace"])
def test_cli_fiber_transmural(transmural, tmp_path):
    folder = _folder(tmp_path, f"lv_cli_{transmural}")
    res = CliRunner().invoke(
        cli.lv_ellipsoid,
        [folder.as_posix(), "--create-fibers", "--fiber-transmural", transmural],
    )
    assert res.exit_code == 0, res.output
    assert json.loads((folder / "info.json").read_text())["fiber_transmural"] == transmural


def test_cli_refuses_an_unknown_transmural_coordinate(tmp_path):
    folder = _folder(tmp_path, "lv_cli_bad")
    res = CliRunner().invoke(
        cli.lv_ellipsoid, [folder.as_posix(), "--create-fibers", "--fiber-transmural", "x"]
    )
    assert res.exit_code != 0
    assert "fiber-transmural" in res.output


@pytest.mark.parametrize("transmural", ["analytic", "laplace"])
def test_refine_keeps_the_recorded_transmural_coordinate(transmural, tmp_path):
    folder = _folder(tmp_path, f"lv_refine_{transmural}")
    mesh.lv_ellipsoid(
        folder, create_fibers=True, psize_ref=3.0, fiber_transmural=transmural, **RADII, **ANGLES
    )
    geo = Geometry.from_file(MPI.COMM_WORLD, folder / "geometry.h5")
    assert geo.info["fiber_transmural"] == transmural
    refined = geo.refine(n=1)
    expected = _microstructure(refined, transmural)
    assert _max_difference(refined.f0, expected.f0) < 1e-12


def test_refine_a_geometry_from_before_the_option_uses_the_laplace_coordinate(tmp_path):
    """A geometry saved before 0.26 records no fiber_transmural: its fibers came from the
    Laplace coordinate, and refining it keeps them so."""
    folder = _folder(tmp_path, "lv_refine_old")
    mesh.lv_ellipsoid(
        folder, create_fibers=True, psize_ref=3.0, fiber_transmural="laplace", **RADII, **ANGLES
    )
    geo = Geometry.from_file(MPI.COMM_WORLD, folder / "geometry.h5")
    del geo.info["fiber_transmural"]
    refined = geo.refine(n=1)
    laplace = _microstructure(refined, "laplace")
    analytic = _microstructure(refined, "analytic")
    assert _max_difference(refined.f0, laplace.f0) < 1e-12
    assert _max_difference(refined.f0, analytic.f0) > 0.1
