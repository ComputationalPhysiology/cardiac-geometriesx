"""``ukb(cell_type="hexahedron")``: ukb-atlas's hexahedral biv and lv meshes (open and
clipped), with LDRB fibers and the BiV regions."""

import json

from mpi4py import MPI

import numpy as np
import pytest

pytest.importorskip("ukb")

from cardiac_geometries import mesh  # noqa: E402

HEX = {"cell_type": "hexahedron"}
CHAR_LENGTH = {"char_length_max": 5.0, "char_length_min": 5.0}


def shared_path(tmp_path):
    return MPI.COMM_WORLD.bcast(tmp_path, root=0)


def _assert_unit(f0) -> None:
    values = f0.x.array.reshape(-1, 3)
    ok = bool(
        np.isfinite(values).all() and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6)
    )
    assert MPI.COMM_WORLD.allreduce(ok, op=MPI.LAND)


def _cell_tags(geometry) -> set[int]:
    local = [int(v) for v in np.unique(geometry.cfun.values)]
    return set(sum(MPI.COMM_WORLD.allgather(local), []))


@pytest.mark.parametrize(
    "geometry, clipped", [("biv", False), ("biv", True), ("lv", False), ("lv", True)], ids=str
)
def test_ukb_hex(geometry, clipped, tmp_path):
    path = shared_path(tmp_path)
    geo = mesh.ukb(
        path, geometry=geometry, clipped=clipped, create_fibers=True, fiber_method="ldrb", **HEX
    )
    assert geo.mesh.topology.cell_name() == "hexahedron"
    _assert_unit(geo.f0)
    info = json.loads((path / "info.json").read_text())
    assert info["cell_type"] == "hexahedron"
    assert geo.info["cell_type"] == "hexahedron"


def test_ukb_hex_aha(tmp_path):
    path = shared_path(tmp_path)
    hexes = mesh.ukb(path / "hex", aha=True, create_fibers=False, **HEX)
    tets = mesh.ukb(path / "tet", aha=True, create_fibers=False, **CHAR_LENGTH)
    assert len(_cell_tags(hexes)) == 19
    assert _cell_tags(hexes) == _cell_tags(tets)
    assert hexes.markers == tets.markers


def test_ukb_hex_closed_raises(tmp_path):
    path = shared_path(tmp_path)
    with pytest.raises(ValueError, match="'biv-closed'"):
        mesh.ukb(path, geometry="biv-closed", create_fibers=False, **HEX)
    assert not list(path.iterdir())


@pytest.mark.filterwarnings("ignore:Optimization of lambda failed")  # expected here
def test_ukb_hex_coordinates(tmp_path):
    pytest.importorskip("cardiac_coordinates")
    pytest.importorskip("ldrb")
    # Doste fibers take their Laplace solutions from the Cobiveco computation
    geometry = mesh.ukb(
        shared_path(tmp_path), coordinates=("cobiveco",), fiber_method="doste", **HEX
    )
    fields = geometry.coordinates["cobiveco"]
    assert {"ab", "rt", "tm", "tv", "bridge"} <= set(fields)
    comm = geometry.mesh.comm
    ab = fields["ab"].x.array
    assert comm.allreduce(ab.min(), op=MPI.MIN) >= -1e-10
    assert comm.allreduce(ab.max(), op=MPI.MAX) <= 1.5 + 1e-10
    assert geometry.f0 is not None


def test_ukb_hex_order_3_raises(tmp_path, monkeypatch):
    import ukb.cli

    def fail(*args, **kwargs):
        raise AssertionError("ukb-atlas was called")

    monkeypatch.setattr(ukb.cli, "main", fail)
    with pytest.raises(ValueError, match="order 3 .* hexahedra"):
        mesh.ukb(shared_path(tmp_path), order=3, **HEX)


def test_ukb_reuse_compares_cell_type(tmp_path):
    path = shared_path(tmp_path)
    mesh.ukb(path, create_fibers=False, **CHAR_LENGTH)
    with pytest.raises(ValueError, match="cell_type: 'tetrahedron' in info.json, 'hexahedron' now"):
        mesh.ukb(path, create_fibers=False, reuse_mesh=True, **CHAR_LENGTH, **HEX)


def test_ukb_reuse_reads_missing_cell_type_as_tetrahedron(tmp_path):
    path = shared_path(tmp_path)
    mesh.ukb(path, create_fibers=False, **CHAR_LENGTH)
    if MPI.COMM_WORLD.rank == 0:
        info = json.loads((path / "info.json").read_text())
        del info["cell_type"]
        (path / "info.json").write_text(json.dumps(info))
    MPI.COMM_WORLD.barrier()
    geo = mesh.ukb(path, create_fibers=False, reuse_mesh=True, **CHAR_LENGTH)
    assert geo.mesh.topology.cell_name() == "tetrahedron"


def test_ukb_hex_doste(tmp_path):
    """The default fiber method of the open biv mesh (doste) works on hexahedra too."""
    geo = mesh.ukb(shared_path(tmp_path), create_fibers=True, **HEX)
    assert geo.info["fiber_method"] == "doste"
    _assert_unit(geo.f0)


def test_cli_ukb_hex(tmp_path):
    from click.testing import CliRunner

    from cardiac_geometries import cli

    path = shared_path(tmp_path)
    res = CliRunner().invoke(cli.ukb, [str(path), "--cell-type", "hex", "--fiber-method", "ldrb"])
    assert res.exit_code == 0, res.output
    assert json.loads((path / "info.json").read_text())["cell_type"] == "hexahedron"


def test_ukb_reuse_hex_mesh_refuses_tet_request(tmp_path):
    path = shared_path(tmp_path)
    mesh.ukb(path, create_fibers=False, **HEX)
    with pytest.raises(ValueError, match="cell_type: 'hexahedron' in info.json, 'tetrahedron' now"):
        mesh.ukb(path, create_fibers=False, reuse_mesh=True, **CHAR_LENGTH)


@pytest.mark.parametrize("cell_type", ["hexahedron", "tetrahedron"])
def test_ukb_clipped_lv(cell_type, tmp_path):
    """The clipped lv is made in both cell types, with the same markers, and gets LDRB fibers."""
    options = HEX if cell_type == "hexahedron" else CHAR_LENGTH
    geo = mesh.ukb(
        shared_path(tmp_path), geometry="lv", clipped=True, create_fibers=True, **options
    )
    assert geo.mesh.topology.cell_name() == cell_type
    assert geo.info["fiber_method"] == "ldrb"
    assert {name: marker[0] for name, marker in geo.markers.items()} == {
        "LV_ENDO": 1,
        "EPI": 2,
        "RV_SEPTUM": 3,
        "SEPTAL_BRIDGE": 4,
        "BASE": 5,
        "Wall": 6,
    }
    _assert_unit(geo.f0)
