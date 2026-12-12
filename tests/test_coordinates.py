"""Coordinates from cardiac-coordinates on the generated meshes: ``coordinates=`` on the mesh
functions, ``Geometry.coordinates`` and ``--coordinates``. Serial and on 2 ranks."""

import logging
import math
import re
import warnings
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
from click.testing import CliRunner
from conftest import make_cube_geometry, write_format0

from cardiac_geometries import cli, mesh
from cardiac_geometries.coordinates import compute_coordinates, coordinate_markers
from cardiac_geometries.geometry import Geometry, geometry_path
from cardiac_geometries.metadata import read_metadata
from cardiac_geometries.utils import extract_submesh

cardiac_coordinates = pytest.importorskip("cardiac_coordinates")

COMM = MPI.COMM_WORLD

try:
    import ukb.cli  # noqa: F401

    HAS_UKB = True
except ImportError:
    HAS_UKB = False

needs_ukb = pytest.mark.skipif(not HAS_UKB, reason="needs ukb-atlas")

#: The package's BiV UVC fails on the UKB mean shape meshed at 4 to 10 mm (its rotational
#: coordinate finds no usable junction curve there), so the BiV case is meshed at 3 mm, the
#: coarsest size at which it runs; `test_biv_uvc_on_coarse_ukb` documents the 10 mm failure.
UKB_CHAR_LENGTH = {"biv": 3.0, "lv": 10.0}
#: The package's errors (cardiac_coordinates/uvc/rotational.py) for BiV UVC on the UKB mean shape
#: at 10 mm and on the default `biv_ellipsoid`; the xfails accept these and no other ValueError.
#: The 10 mm mesh varies between gmsh runs, and so does the step of the rotational coordinate that
#: fails ("no epicardial junction curve", "fewer than 3 points for a PCA plane", ...), so any error
#: of that step is accepted there.
COARSE_UKB_UVC_ERROR = r"UVC rotational: "
BIV_ELLIPSOID_UVC_ERROR = r"UVC rotational: the LV submesh has no interface to the RV"
UKB_METHODS = {"biv": ("cobiveco", "uvc"), "lv": ("uvc",)}
#: Whether the fields are compared with a second, independent call of the package. Serially
#: two calls on the same mesh are identical. On more than one rank the package's Cobiveco
#: ``ab`` differs between calls (by 1e-8 and more on the 3 mm UKB mesh), so there the fields are
#: compared with the package's results from the same `compute_coordinates` call instead.
INDEPENDENT_SOLVE = MPI.COMM_WORLD.size == 1


def _outdir(tmp_path_factory, name: str) -> Path:
    return Path(COMM.bcast(str(tmp_path_factory.mktemp(name)) if COMM.rank == 0 else None, root=0))


def _ukb(outdir: Path, geometry: str, char_length: float, **kwargs) -> Geometry:
    kwargs.setdefault("create_fibers", False)
    return mesh.ukb(
        outdir,
        char_length_max=char_length,
        char_length_min=char_length,
        geometry=geometry,
        **kwargs,
    )


def _package_compute(method: str):
    return {"cobiveco": cardiac_coordinates.compute, "uvc": cardiac_coordinates.uvc.compute}[method]


def _by_position(f: dolfinx.fem.Function, mask: np.ndarray | None = None) -> np.ndarray:
    """The values of the P1 function `f` at the owned vertices of every rank (those where `mask`
    is True, if given), ordered by the vertex coordinates, so that two meshes of the same
    vertices, partitioned or numbered differently, give the same array."""
    V = f.function_space
    n = V.dofmap.index_map.size_local
    x = V.tabulate_dof_coordinates()[:n]
    rows = np.hstack([np.round(x, 9), f.x.array[:n, None]])
    if mask is not None:
        rows = rows[mask[:n]]
    rows = np.vstack(COMM.allgather(rows))
    return rows[np.lexsort(rows[:, 2::-1].T)][:, 3]


def _max_diff(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference of `a` and `b` on any rank. Every assertion on it fails on every
    rank together: a rank that fails alone leaves the others waiting at the next collective."""
    local = float(np.max(np.abs(a - b))) if a.size else 0.0
    return COMM.allreduce(local, op=MPI.MAX)


@pytest.fixture(scope="module", params=["biv", "lv"])
def ukb_coordinates(request, tmp_path_factory):
    pytest.importorskip("ukb")
    geometry = request.param
    outdir = _outdir(tmp_path_factory, f"ukb_{geometry}")
    geo = _ukb(
        outdir,
        geometry,
        UKB_CHAR_LENGTH[geometry],
        coordinates=UKB_METHODS[geometry],
    )
    return geometry, outdir, geo


def test_ukb_coordinates(ukb_coordinates):
    geometry, outdir, geo = ukb_coordinates
    methods = UKB_METHODS[geometry]
    assert list(geo.coordinates) == list(methods)

    if INDEPENDENT_SOLVE:
        # The fields `ukb` returns equal a direct call of the package
        results = {
            method: _package_compute(method)(geo.mesh, geo.ffun, coordinate_markers(geo.markers))
            for method in methods
        }
        coordinates = geo.coordinates
    else:
        # The fields equal the package's results of the same call
        coordinates, results = compute_coordinates(
            geo.mesh, geo.ffun, geo.cfun, geo.markers, methods
        )
    for method in methods:
        expected = results[method].fields()
        assert list(geo.coordinates[method]) == list(expected)
        assert list(coordinates[method]) == list(expected)
        for name, f in coordinates[method].items():
            assert f.function_space.mesh is geo.mesh
            assert f.name == f"{method}_{name}"
            diff = _max_diff(f.x.array, expected[name].x.array)
            assert diff <= 1e-12, (method, name, diff)

    # Saved with the geometry, and read back
    document = read_metadata(geometry_path(outdir), COMM, "h5py")
    assert document is not None
    assert document["coordinates"] == {m: list(geo.coordinates[m]) for m in methods}
    loaded = Geometry.from_file(COMM, geometry_path(outdir))
    with pytest.warns(DeprecationWarning):
        from_folder = Geometry.from_folder(COMM, outdir)
    for other in (loaded, from_folder):
        assert {m: list(c) for m, c in other.coordinates.items()} == document["coordinates"]
        # the coordinates are not additional data as well
        assert not set(other.additional_data) & {
            f"{m}_{n}" for m, c in other.coordinates.items() for n in c
        }
        for method in methods:
            for name, f in other.coordinates[method].items():
                assert f.function_space.mesh is other.mesh
                assert np.allclose(
                    _by_position(f),
                    _by_position(geo.coordinates[method][name]),
                    rtol=0,
                    atol=1e-12,
                ), (method, name)


def test_saving_a_loaded_geometry_keeps_the_coordinates(ukb_coordinates, tmp_path_factory):
    geometry, outdir, geo = ukb_coordinates
    loaded = Geometry.from_file(COMM, geometry_path(outdir))
    path = _outdir(tmp_path_factory, "resaved") / "geometry.h5"
    loaded.save(path)
    again = Geometry.from_file(COMM, path)
    assert {m: list(c) for m, c in again.coordinates.items()} == {
        m: list(c) for m, c in geo.coordinates.items()
    }
    for method, fields in again.coordinates.items():
        for name, f in fields.items():
            assert np.allclose(
                _by_position(f), _by_position(geo.coordinates[method][name]), rtol=0, atol=1e-12
            )


@needs_ukb
def test_biv_uvc_on_coarse_ukb(tmp_path_factory):
    """The package's BiV UVC on the UKB mean shape at 10 mm: an error from the package."""
    outdir = _outdir(tmp_path_factory, "ukb_biv_coarse")
    try:
        geo = _ukb(outdir, "biv", 10.0, coordinates=("uvc",))
    except ValueError as e:
        # Only the package's own error (its rotational coordinate)
        if not re.match(COARSE_UKB_UVC_ERROR, str(e)):
            raise
        pytest.xfail(f"cardiac-coordinates cannot compute BiV UVC on this mesh: {e}")
    assert set(geo.coordinates["uvc"]) >= {"z", "rho", "phi", "nu"}


def test_cobiveco_on_lv_raises(tmp_path_factory):
    outdir = _outdir(tmp_path_factory, "lv_cobiveco")
    with pytest.raises(ValueError, match="Cobiveco needs a biventricular mesh; use 'uvc'"):
        mesh.lv_ellipsoid(outdir, coordinates=("cobiveco",))


def test_unknown_method_raises(tmp_path_factory):
    outdir = _outdir(tmp_path_factory, "unknown")
    with pytest.raises(ValueError, match="'cobivecox'"):
        mesh.lv_ellipsoid(outdir, coordinates=("cobivecox",))
    # Before any meshing
    assert not (outdir / "geometry.h5").exists()
    geo = mesh.lv_ellipsoid(outdir)
    with pytest.raises(ValueError, match="'ldrb'"):
        compute_coordinates(geo.mesh, geo.ffun, geo.cfun, geo.markers, ["ldrb"])


def test_coordinate_markers():
    assert coordinate_markers(
        {"ENDO": (6, 2), "EPI": (7, 2), "BASE": (5, 2), "MYOCARDIUM": (8, 3), "ENDOPT": (1, 0)}
    ) == {"LV_ENDO": (6, 2), "EPI": (7, 2), "BASE": (5, 2)}
    assert coordinate_markers(
        {"ENDO_LV": (1, 2), "ENDO_RV": (2, 2), "EPI": (3, 2), "BASE": (4, 2)}
    ) == {"LV_ENDO": (1, 2), "RV_ENDO": (2, 2), "EPI": (3, 2), "BASE": (4, 2)}
    assert coordinate_markers({"LV": (3, 2), "RV": (4, 2), "EPI": (1, 2), "BASE": (2, 2)}) == {
        "LV_ENDO": (3, 2),
        "RV_ENDO": (4, 2),
        "EPI": (1, 2),
        "BASE": (2, 2),
    }
    ukb_names = {"LV_ENDO": (1, 2), "EPI": (2, 2), "RV_SEPTUM": (3, 2), "MV": (5, 2)}
    assert coordinate_markers(ukb_names | {"Wall": (9, 3)}) == ukb_names
    # A standard name wins over an old one, whatever the order
    assert coordinate_markers({"ENDO": (1, 2), "LV_ENDO": (2, 2)}) == {"LV_ENDO": (2, 2)}


@needs_ukb
def test_closed_coordinates(tmp_path_factory):
    outdir = _outdir(tmp_path_factory, "ukb_biv_closed")
    geo = _ukb(outdir, "biv-closed", 10.0, coordinates=("cobiveco",))
    coordinates, raw = compute_coordinates(geo.mesh, geo.ffun, geo.cfun, geo.markers, ("cobiveco",))
    wall, wall_ffun, parent_cells = extract_submesh(
        geo.mesh, geo.cfun, geo.ffun, [geo.markers["Wall"][0]]
    )
    # The raw result is on the wall submesh
    assert raw["cobiveco"].mesh.topology.index_map(3).size_global == (
        wall.topology.index_map(3).size_global
    )
    direct = (
        cardiac_coordinates.compute(wall, wall_ffun, coordinate_markers(geo.markers))
        if INDEPENDENT_SOLVE
        else None
    )

    V = geo.coordinates["cobiveco"]["ab"].function_space
    tdim = geo.mesh.topology.dim
    num_cells = geo.mesh.topology.index_map(tdim).size_local
    # Each P1 dof of a wall cell: 1 on any rank
    in_wall = dolfinx.fem.Function(V)
    in_wall.x.array[V.dofmap.list[parent_cells].ravel()] = 1.0
    in_wall.x.scatter_reverse(dolfinx.la.InsertMode.add)
    in_wall.x.scatter_forward()
    cavity_cells = np.hstack(
        [geo.cfun.find(v) for k, (v, d) in geo.markers.items() if k.endswith("_CAVITY")]
    )
    cavity_cells = cavity_cells[cavity_cells < num_cells]
    cavity_only = np.setdiff1d(
        V.dofmap.list[cavity_cells].ravel(), np.flatnonzero(in_wall.x.array > 0)
    )
    assert COMM.allreduce(cavity_only.size) > 0

    wall_vertices = in_wall.x.array > 0
    for name, raw_field in raw["cobiveco"].fields().items():
        for f in (geo.coordinates["cobiveco"][name], coordinates["cobiveco"][name]):
            assert f.function_space.mesh is geo.mesh
            assert _max_diff(f.x.array[cavity_only], 0.0 * f.x.array[cavity_only]) == 0.0, name
        if direct is not None:
            # Serially: each wall cell's values equal an independent call on the wall submesh
            expected = direct.fields()[name]
            sub_dofs = expected.function_space.dofmap.list[: len(parent_cells)]
            for f in (geo.coordinates["cobiveco"][name], coordinates["cobiveco"][name]):
                diff = _max_diff(f.x.array[V.dofmap.list[parent_cells]], expected.x.array[sub_dofs])
                assert diff <= 1e-12, (name, diff)
        # On any number of ranks: the wall vertices hold the package's result of the same call
        f = coordinates["cobiveco"][name]
        wall_values = _by_position(f, wall_vertices)
        raw_values = _by_position(raw_field)
        assert wall_values.shape == raw_values.shape, name
        assert np.allclose(wall_values, raw_values, rtol=0, atol=1e-12), name


def _check_ranges(fields: dict[str, dolfinx.fem.Function], ranges: dict[str, tuple]) -> None:
    for name, (lo, hi) in ranges.items():
        values = fields[name].x.array
        vmin = COMM.allreduce(values.min(), op=MPI.MIN)
        vmax = COMM.allreduce(values.max(), op=MPI.MAX)
        assert lo - 1e-8 <= vmin and vmax <= hi + 1e-8, (name, vmin, vmax)


# The package's ranges (``cardiac_coordinates.Coordinates`` and ``uvc.UVC``) on meshes with a
# flat base, where there are no valve bridges
COBIVECO_RANGES = {
    "tv": (0, 1),
    "tm": (0, 1),
    "ab": (0, 1),
    "rt": (0, 1),
    "rtSin": (-1, 1),
    "rtCos": (-1, 1),
}
UVC_RANGES = {
    "z": (0, 1),
    "rho": (0, 1),
    "phi": (-math.pi, math.pi),
    "phi_sin": (-1, 1),
    "phi_cos": (-1, 1),
}


def test_ellipsoid_coordinates(tmp_path_factory):
    geo = mesh.lv_ellipsoid(_outdir(tmp_path_factory, "lv_ellipsoid"), coordinates=("uvc",))
    assert list(geo.coordinates) == ["uvc"]
    _check_ranges(geo.coordinates["uvc"], UVC_RANGES | {"nu": (-1, -1)})

    geo = mesh.biv_ellipsoid(_outdir(tmp_path_factory, "biv_ellipsoid"), coordinates=("cobiveco",))
    assert list(geo.coordinates) == ["cobiveco"]
    _check_ranges(geo.coordinates["cobiveco"], COBIVECO_RANGES)

    outdir = _outdir(tmp_path_factory, "biv_ellipsoid_both")
    try:
        geo = mesh.biv_ellipsoid(outdir, coordinates=("cobiveco", "uvc"))
    except ValueError as e:
        # Only the package's own error (rotational.py)
        if not re.match(BIV_ELLIPSOID_UVC_ERROR, str(e)):
            raise
        pytest.xfail(
            f"cardiac-coordinates cannot compute BiV UVC on the default biv_ellipsoid: {e}"
        )
    _check_ranges(geo.coordinates["cobiveco"], COBIVECO_RANGES)
    _check_ranges(geo.coordinates["uvc"], UVC_RANGES | {"nu": (-1, 1)})


def test_old_folder_has_no_coordinates(tmp_path_factory):
    # A format-0 folder, as cardiac-geometriesx wrote it before format 1
    folder = _outdir(tmp_path_factory, "format0")
    write_format0(geometry_path(folder), make_cube_geometry(COMM, fields=False))
    with pytest.warns(DeprecationWarning):
        geo = Geometry.from_folder(COMM, folder)
    assert geo.file_format == 0
    assert geo.coordinates == {}

    # A format-1 file written without coordinates (cardiac-geometriesx 0.24.0)
    path = _outdir(tmp_path_factory, "format1") / "geometry.h5"
    make_cube_geometry(COMM).save(path)
    document = read_metadata(path, COMM, "h5py")
    assert document is not None and "coordinates" not in document
    geo = Geometry.from_file(COMM, path)
    assert geo.file_format == 1
    assert geo.coordinates == {}
    assert set(geo.additional_data) == {"celltype", "activation_time"}


def test_coordinates_clash_with_additional_data(tmp_path_factory):
    geo = make_cube_geometry(COMM)
    geo.coordinates = {"uvc": {"celltype": geo.additional_data["celltype"]}}
    geo.additional_data["uvc_celltype"] = geo.additional_data["celltype"]
    path = _outdir(tmp_path_factory, "clash") / "geometry.h5"
    with pytest.raises(ValueError, match="uvc_celltype"):
        geo.save(path)


@needs_ukb
def test_reuse_mesh_with_coordinates(tmp_path_factory):
    outdir = _outdir(tmp_path_factory, "ukb_lv_reuse")
    first = _ukb(outdir, "lv", 10.0)
    assert first.coordinates == {}
    assert Geometry.from_file(COMM, geometry_path(outdir)).coordinates == {}

    geo = _ukb(outdir, "lv", 10.0, coordinates=("uvc",), reuse_mesh=True)
    assert list(geo.coordinates) == ["uvc"]
    loaded = Geometry.from_file(COMM, geometry_path(outdir))
    assert list(loaded.coordinates) == ["uvc"]
    assert loaded.mesh.topology.index_map(0).size_global == (
        first.mesh.topology.index_map(0).size_global
    )
    for name, f in geo.coordinates["uvc"].items():
        assert np.allclose(_by_position(loaded.coordinates["uvc"][name]), _by_position(f))


def test_cli_coordinates(tmp_path_factory):
    path = _outdir(tmp_path_factory, "cli")
    res = CliRunner().invoke(
        cli.biv_ellipsoid, [path.as_posix(), "--coordinates", "cobiveco", "--no-export"]
    )
    assert res.exit_code == 0, res.output
    geo = Geometry.from_file(COMM, path / "geometry.h5")
    assert list(geo.coordinates) == ["cobiveco"]
    assert {"tv", "tm", "ab", "rt"} <= set(geo.coordinates["cobiveco"])


def test_cli_coordinates_option_values():
    assert cli.split_coordinates(("cobiveco,uvc",)) == ("cobiveco", "uvc")
    assert cli.split_coordinates(("cobiveco", " uvc ,", "cobiveco")) == ("cobiveco", "uvc")
    assert cli.split_coordinates(()) == ()
    res = CliRunner().invoke(cli.lv_ellipsoid, ["unused", "--coordinates", "uvc,foo"])
    assert res.exit_code == 2
    assert "Unknown coordinate method 'foo'" in res.output


def test_no_coordinates_no_warning(tmp_path_factory):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        geo = mesh.lv_ellipsoid(_outdir(tmp_path_factory, "plain"))
    assert geo.coordinates == {}


def test_export_and_inspect_show_coordinates(tmp_path_factory):
    from cardiac_geometries.summary import summarize

    outdir = _outdir(tmp_path_factory, "lv_export")
    mesh.lv_ellipsoid(outdir, coordinates=("uvc",))
    geo = Geometry.from_file(COMM, geometry_path(outdir))
    fields = summarize(geo)["fields"]
    assert fields["uvc_rho"]["description"].startswith("UVC transmural")
    assert fields["uvc_nu"]["min"] == fields["uvc_nu"]["max"] == -1.0
    if COMM.size > 1:
        return
    pytest.importorskip("pyvista")
    import pyvista

    from cardiac_geometries.export import export

    export(geo, outdir / "viz")
    volume = pyvista.read(outdir / "viz" / "volume.vtu")
    assert {f"uvc_{n}" for n in geo.coordinates["uvc"]} <= set(volume.point_data)


#: The UKB mesh size for CobivecoX with fibers: the open BiV at 10 mm fails in the package (its
#: valve bridges, "the band does not cut the mesh"), 8 mm runs.
REUSE_CHAR_LENGTH = {"biv": 8.0, "biv-closed": 10.0}

#: The fiber method of `ukb` and the function of `cardiac_coordinates.fiber_laplace` that solves
#: its Laplace problems.
FIBER_LAPLACIANS = {"ldrb": "bayer_laplacians", "doste": "doste_laplacians"}


def _count_calls(monkeypatch, name: str) -> list:
    """Record the calls of `cardiac_coordinates.fiber_laplace.<name>` by caller: ``"package"``
    from the Cobiveco computation (`cardiac_coordinates.compute`), ``"ldrb"`` from fenicsx-ldrb.
    Both look it up on that module when they call it (the package with a function-level import
    of ``.fiber_laplace``, fenicsx-ldrb as ``fiber_laplace.<name>``), so one patch sees both."""
    import inspect

    from cardiac_coordinates import fiber_laplace

    original = getattr(fiber_laplace, name)
    calls: list = []

    def spy(*args, **kwargs):
        modules = [frame.frame.f_globals.get("__name__", "") for frame in inspect.stack()[1:]]
        caller = next(m for m in modules if m.startswith(("cardiac_coordinates.", "ldrb.")))
        calls.append("package" if caller.startswith("cardiac_coordinates.") else "ldrb")
        return original(*args, **kwargs)

    monkeypatch.setattr(fiber_laplace, name, spy)
    return calls


def _vector_by_position(f: dolfinx.fem.Function) -> np.ndarray:
    """:func:`_by_position` for each component of the P1 vector function `f`."""
    V = f.function_space
    n, bs = V.dofmap.index_map.size_local, V.dofmap.index_map_bs
    x = V.tabulate_dof_coordinates()[:n]
    rows = np.hstack([np.round(x, 9), f.x.array[: n * bs].reshape(n, bs)])
    rows = np.vstack(COMM.allgather(rows))
    return rows[np.lexsort(rows[:, 2::-1].T)][:, 3:]


@needs_ukb
@pytest.mark.parametrize("geometry", ["biv", "biv-closed"])
@pytest.mark.parametrize("fiber_method", ["ldrb", "doste"])
def test_fibers_reuse_laplace(fiber_method, geometry, tmp_path_factory, monkeypatch, caplog):
    outdir = _outdir(tmp_path_factory, f"ukb_{geometry}_{fiber_method}_reuse")
    kwargs = dict(create_fibers=True, fiber_method=fiber_method)

    calls = _count_calls(monkeypatch, FIBER_LAPLACIANS[fiber_method])
    h = REUSE_CHAR_LENGTH[geometry]
    plain = _ukb(outdir, geometry, h, **kwargs)
    # The spy sees fenicsx-ldrb's own solve
    assert calls == ["ldrb"]

    calls.clear()
    with caplog.at_level("WARNING"):
        geo = _ukb(outdir, geometry, h, coordinates=("cobiveco",), reuse_mesh=True, **kwargs)
    # One solve, in the Cobiveco computation; the fibers take it from there without a warning
    assert calls == ["package"]
    assert not [r for r in caplog.records if "ignored" in r.getMessage()]
    assert list(geo.coordinates) == ["cobiveco"]

    if not INDEPENDENT_SOLVE:
        # Two independent PETSc solves on more than one rank differ by more than round-off
        return
    for f in ("f0", "s0", "n0"):
        diff = _max_diff(
            _vector_by_position(getattr(geo, f)), _vector_by_position(getattr(plain, f))
        )
        assert diff <= 1e-12, (f, diff)


@needs_ukb
def test_doste_without_cobivecox_falls_back(tmp_path_factory, monkeypatch, caplog):
    """Doste needs CobivecoX (all four valves). Where the Cobiveco result lacks Doste's Laplace
    solutions, the fibers solve their own, with no error and no warning. `ukb` cannot get there
    by itself (``clipped=True``, plain Cobiveco, refuses Doste; plain Cobiveco on the UKB mesh
    with outflow tracts fails in the package), so the package's ``compute`` is made to leave
    them out; `test_doste_laplace_needs_cobivecox` checks the plain-Cobiveco case itself."""
    compute = cardiac_coordinates.compute

    def without_fiber_methods(*args, fiber_methods=(), **kwargs):
        return compute(*args, **kwargs)

    monkeypatch.setattr(cardiac_coordinates, "compute", without_fiber_methods)
    calls = _count_calls(monkeypatch, "doste_laplacians")
    with caplog.at_level("WARNING"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        geo = _ukb(
            _outdir(tmp_path_factory, "ukb_biv_doste_fallback"),
            "biv",
            8.0,
            create_fibers=True,
            fiber_method="doste",
            coordinates=("cobiveco",),
        )
    assert calls == ["ldrb"]
    # No warning from the fibers or the geometry (the package's Cobiveco may warn about its own
    # optimisation on this coarse mesh)
    ours = ("ldrb", "cardiac_geometries")
    assert not [w for w in caught if any(f"/{p}/" in w.filename for p in ours)]
    assert not [
        r for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith(ours)
    ]
    assert geo.f0 is not None
    assert list(geo.coordinates) == ["cobiveco"]


@needs_ukb
def test_doste_laplace_needs_cobivecox(tmp_path_factory):
    """`compute_coordinates` asks the package for Doste's Laplace solutions only where it
    computes CobivecoX: on plain Cobiveco (the clipped UKB mesh) the result has the Bayer
    solutions and no Doste ones, and no error."""
    geo = _ukb(_outdir(tmp_path_factory, "ukb_biv_clipped"), "biv", 10.0, clipped=True)
    _, raw = compute_coordinates(
        geo.mesh, geo.ffun, geo.cfun, geo.markers, ("cobiveco",), fiber_methods=("bayer", "doste")
    )
    result = raw["cobiveco"]
    assert result.variant == "cobiveco"
    assert "bayer/lv" in result.laplace
    assert not [k for k in result.laplace if k.startswith("doste/")]


def test_biv_ellipsoid_fibers_reuse_laplace(tmp_path_factory, monkeypatch):
    """`biv_ellipsoid` (plain Cobiveco on a flat base) takes Bayer's Laplace solutions from the
    coordinates too, and gives the fibers it gives without them (serially, to 1e-12)."""
    calls = _count_calls(monkeypatch, "bayer_laplacians")
    plain = mesh.biv_ellipsoid(_outdir(tmp_path_factory, "biv_fibers"), create_fibers=True)
    assert calls == ["ldrb"]
    calls.clear()
    geo = mesh.biv_ellipsoid(
        _outdir(tmp_path_factory, "biv_fibers_reuse"),
        create_fibers=True,
        coordinates=("cobiveco",),
    )
    assert calls == ["package"]
    if not INDEPENDENT_SOLVE:
        return
    for f in ("f0", "s0", "n0"):
        diff = _max_diff(
            _vector_by_position(getattr(geo, f)), _vector_by_position(getattr(plain, f))
        )
        assert diff <= 1e-12, (f, diff)


@needs_ukb
@pytest.mark.parametrize("fiber_method", ["ldrb", "doste"])
def test_ukb_cobiveco_uvc_and_fibers(fiber_method, tmp_path_factory, monkeypatch):
    """Spec §6: ``ukb(..., coordinates=("cobiveco", "uvc"), create_fibers=True)`` saves and loads
    both results and the fibers, and solves each fiber Laplace problem once (in the Cobiveco
    computation; UVC solves none of them). 3 mm: the package's BiV UVC needs it."""
    calls = {name: _count_calls(monkeypatch, name) for name in FIBER_LAPLACIANS.values()}
    outdir = _outdir(tmp_path_factory, f"ukb_biv_all_{fiber_method}")
    geo = _ukb(
        outdir,
        "biv",
        UKB_CHAR_LENGTH["biv"],
        coordinates=("cobiveco", "uvc"),
        create_fibers=True,
        fiber_method=fiber_method,
    )
    used = FIBER_LAPLACIANS[fiber_method]
    assert calls == {name: ["package"] if name == used else [] for name in calls}

    loaded = Geometry.from_file(COMM, geometry_path(outdir))
    assert list(loaded.coordinates) == ["cobiveco", "uvc"]
    for method in ("cobiveco", "uvc"):
        assert set(loaded.coordinates[method]) == set(geo.coordinates[method])
        for name, f in geo.coordinates[method].items():
            diff = _max_diff(_by_position(loaded.coordinates[method][name]), _by_position(f))
            assert diff <= 1e-12, (method, name, diff)
    for f in ("f0", "s0", "n0"):
        diff = _max_diff(
            _vector_by_position(getattr(loaded, f)), _vector_by_position(getattr(geo, f))
        )
        assert diff <= 1e-12, (f, diff)


# --- a fenicsx-ldrb without the coordinates argument (0.5.0 and earlier) ----------------------


def _release_dolfinx_ldrb(monkeypatch) -> list:
    """Replace `ldrb.dolfinx_ldrb` by one with the signature of fenicsx-ldrb 0.5.0 (no
    ``coordinates``, extra keyword arguments swallowed by ``**kwargs``), which records the keyword
    arguments it gets and calls the real function without ``coordinates``."""
    import ldrb

    real = ldrb.dolfinx_ldrb
    received: list = []

    def dolfinx_ldrb(mesh, fiber_space="P_1", ffun=None, markers=None, **kwargs):
        received.append(set(kwargs))
        return real(mesh=mesh, fiber_space=fiber_space, ffun=ffun, markers=markers, **kwargs)

    monkeypatch.setattr(ldrb, "dolfinx_ldrb", dolfinx_ldrb)
    return received


def test_fibers_with_an_ldrb_without_coordinates(tmp_path_factory, monkeypatch, caplog):
    """With a fenicsx-ldrb whose `dolfinx_ldrb` does not take ``coordinates``, `biv_ellipsoid`
    neither passes them nor asks the package for the fibers' Laplace problems: the fibers solve
    their own, as before, without an error, and the log says so (no silent claim of reuse)."""
    received = _release_dolfinx_ldrb(monkeypatch)
    calls = _count_calls(monkeypatch, "bayer_laplacians")
    with caplog.at_level("INFO"):
        geo = mesh.biv_ellipsoid(
            _outdir(tmp_path_factory, "biv_fibers_old_ldrb"),
            create_fibers=True,
            coordinates=("cobiveco",),
        )
    assert received and all("coordinates" not in kwargs for kwargs in received)
    # One solve, fenicsx-ldrb's own; the package did not solve the fiber problems
    assert calls == ["ldrb"]
    assert geo.f0 is not None
    assert list(geo.coordinates) == ["cobiveco"]
    if COMM.rank == 0:
        assert any("does not take coordinates" in r.getMessage() for r in caplog.records)


def test_ldrb_takes_coordinates(monkeypatch):
    """The check reads the signature of the installed functions: this branch's fenicsx-ldrb takes
    ``coordinates`` for both methods; a function without the parameter (0.5.0's
    `dolfinx_doste`, which has no ``**kwargs`` either) does not, and `ldrb_fibers` then calls
    it without them instead of failing with a TypeError."""
    from types import SimpleNamespace

    import ldrb

    from cardiac_geometries.fibers import ldrb_fibers, ldrb_takes_coordinates

    assert ldrb_takes_coordinates("ldrb") and ldrb_takes_coordinates("doste")
    assert not ldrb_takes_coordinates("other")

    received: list = []

    def dolfinx_doste(mesh, ffun, markers, alpha_endo_lv=60.0, fiber_space="P_1"):
        received.append(markers)
        return SimpleNamespace(f0=None, s0=None, n0=None)

    monkeypatch.setattr(ldrb, "dolfinx_doste", dolfinx_doste)
    assert not ldrb_takes_coordinates("doste")
    markers = {"LV_ENDO": (1, 2), "EPI": (2, 2), "MV": (3, 2), "AV": (4, 2)}
    fake_mesh = SimpleNamespace(comm=COMM)
    system, _ = ldrb_fibers(fake_mesh, None, markers, fiber_method="doste", coordinates=object())
    assert received == [{"lv": [1], "epi": [2], "mv": [3], "av": [4]}]


def test_ldrb_fibers_rejects_coordinates_with_cavities(monkeypatch):
    """With meshed cavities the fibers are computed on a wall submesh made inside `ldrb_fibers`,
    so no coordinates can have been computed on it: a ValueError naming the cause, raised before
    the submesh is made."""
    from types import SimpleNamespace

    import cardiac_geometries.coordinates
    import cardiac_geometries.fibers as fibers

    mesh = dolfinx.mesh.create_unit_cube(COMM, 2, 2, 2)
    tdim = mesh.topology.dim
    n = mesh.topology.index_map(tdim).size_local
    mid = dolfinx.mesh.compute_midpoints(mesh, tdim, np.arange(n, dtype=np.int32))
    cfun = dolfinx.mesh.meshtags(
        mesh, tdim, np.arange(n, dtype=np.int32), np.where(mid[:, 0] < 0.5, 2, 1).astype(np.int32)
    )
    empty = np.array([], dtype=np.int32)
    ffun = dolfinx.mesh.meshtags(mesh, tdim - 1, empty, empty)
    markers = {"LV_ENDO": (1, 2), "EPI": (2, 2), "BASE": (3, 2), "Wall": (1, 3)}
    markers["LV_CAVITY"] = (2, 3)

    def no_submesh(*args, **kwargs):
        raise AssertionError("the wall submesh is made before the coordinates are rejected")

    monkeypatch.setattr(cardiac_geometries.coordinates, "extract_submesh", no_submesh)
    with pytest.raises(ValueError, match="meshed cavities"):
        fibers.ldrb_fibers(mesh, ffun, markers, cfun, coordinates=SimpleNamespace(mesh=mesh))
