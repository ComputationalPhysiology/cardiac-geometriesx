"""Patient meshes from a tetrahedral volume mesh and labelled boundary surfaces.

The labelling core (:func:`labelled.label_boundary`) is checked on a structured box whose faces are
known; the mesh-level function (:func:`mesh.from_volume`) on a thick spherical shell made with gmsh.
"""

import itertools

import numpy as np
import pytest

from cardiac_geometries import labelled
from cardiac_geometries import mesh as cgmesh

# Kuhn split of the unit cube into 6 tetrahedra along the main diagonal (conforming across cubes)
KUHN = [
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
]


def box_mesh(n=(4, 2, 2), size=(2.0, 1.0, 1.0)):
    """Structured tetrahedral mesh of [0, size] with n cells per direction."""
    nx, ny, nz = n
    xs = [np.linspace(0, s, k + 1) for s, k in zip(size, n)]
    points = np.array(list(itertools.product(*xs)))

    def node(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
        corners = [node(i + a, j + b, k + c) for a, b, c in itertools.product((0, 1), repeat=3)]
        tets += [[corners[v] for v in t] for t in KUHN]
    return points, np.array(tets)


def boundary_triangles(points, tets):
    faces = np.sort(np.vstack([tets[:, list(f)] for f in itertools.combinations(range(4), 3)]), 1)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    return unique[counts == 1]


@pytest.fixture
def box():
    points, tets = box_mesh()
    tri = boundary_triangles(points, tets)
    x = points[tri][:, :, 0]
    base = np.all(np.isclose(x, 0.0), axis=1)
    epi = np.all(np.isclose(x, 2.0), axis=1)
    surfaces = {
        "BASE": (points, tri[base]),
        "EPI": (points, tri[epi]),
        "LV_ENDO": (points, tri[~base & ~epi]),
    }
    return points, tets, surfaces


def facet_coords(points, tets):
    return points[labelled.boundary_faces(tets)]


def label_counts(names):
    values, n = np.unique(names, return_counts=True)
    return {str(v): int(c) for v, c in zip(values, n)}


def test_label_facets_surfaces_exact(box):
    points, tets, surfaces = box
    names, matched = labelled.label_facets(facet_coords(points, tets), surfaces=surfaces)
    assert label_counts(names) == {k: len(t) for k, (_, t) in surfaces.items()}
    assert matched == {k: len(t) for k, (_, t) in surfaces.items()}


def test_label_facets_rule_with_data(box):
    points, tets, surfaces = box
    coords = facet_coords(points, tets)
    # The rule sees each facet's vertex coordinates and the values of named point data there
    data = {"x": coords[:, :, 0]}

    def rule(c, d):
        x = d["x"]
        return np.where(
            np.all(np.isclose(x, 0.0), axis=1),
            "BASE",
            np.where(np.all(np.isclose(x, 2.0), axis=1), "EPI", "LV_ENDO"),
        )

    by_rule, _ = labelled.label_facets(coords, rule=rule, data=data)
    by_surfaces, _ = labelled.label_facets(coords, surfaces=surfaces)
    assert np.array_equal(by_rule, by_surfaces)


def test_marker_ids():
    markers = labelled.marker_ids({"EPI", "BASE", "LV_ENDO"})
    # Fixed ids: the position in MARKER_ORDER, plus one (other names after, sorted)
    assert markers["LV_ENDO"] == (1, 2) and markers["EPI"] == (3, 2) and markers["BASE"] == (4, 2)
    assert "RV_ENDO" not in markers and markers["Wall"] == (1, 3)
    assert labelled.marker_ids({"EPI", "ZZ", "AA"})["AA"] == (9, 2)
    assert labelled.MARKER_ORDER == ["LV_ENDO", "RV_ENDO", "EPI", "BASE", "MV", "AV", "TV", "PV"]


def test_check_labels_unlabelled(box):
    points, tets, surfaces = box
    p, t = surfaces["EPI"]
    surfaces["EPI"] = (p, t[1:])
    names, matched = labelled.label_facets(facet_coords(points, tets), surfaces=surfaces)
    sizes = {k: len(t) for k, (_, t) in surfaces.items()}
    with pytest.raises(ValueError, match="unlabelled: 1"):
        labelled.check_labels(names, matched, sizes)


def test_label_facets_double_label_errors(box):
    points, tets, surfaces = box
    p, t = surfaces["EPI"]
    surfaces["BASE"] = (p, np.vstack([surfaces["BASE"][1], t[:1]]))
    with pytest.raises(ValueError, match="2 names"):
        labelled.label_facets(facet_coords(points, tets), surfaces=surfaces)


def test_check_labels_rejects_interior_face(box):
    points, tets, surfaces = box
    faces = np.sort(np.vstack([tets[:, list(f)] for f in itertools.combinations(range(4), 3)]), 1)
    unique, n = np.unique(faces, axis=0, return_counts=True)
    interior = unique[n == 2][:1]
    p, t = surfaces["EPI"]
    surfaces["EPI"] = (p, np.vstack([t, interior]))
    names, matched = labelled.label_facets(facet_coords(points, tets), surfaces=surfaces)
    # The interior triangle is never tagged: no boundary facet has its vertices
    assert label_counts(names)["EPI"] == len(t)
    sizes = {k: len(t) for k, (_, t) in surfaces.items()}
    with pytest.raises(ValueError, match="not boundary faces: 1"):
        labelled.check_labels(names, matched, sizes)


def test_label_facets_inexact_needs_tol(box):
    points, tets, surfaces = box
    p, t = surfaces["EPI"]
    surfaces["EPI"] = (
        p + 1e-3,
        t,
    )  # far beyond round-off (the default matches to 1e-6 of the size)
    names, matched = labelled.label_facets(facet_coords(points, tets), surfaces=surfaces)
    sizes = {k: len(t) for k, (_, t) in surfaces.items()}
    with pytest.raises(ValueError, match="tol"):
        labelled.check_labels(names, matched, sizes)


def test_label_facets_tol(box):
    points, tets, surfaces = box
    exact, _ = labelled.label_facets(facet_coords(points, tets), surfaces=surfaces)
    p, t = surfaces["EPI"]
    surfaces["EPI"] = (p + 1e-3, t)
    names, _ = labelled.label_facets(facet_coords(points, tets), surfaces=surfaces, tol=1e-2)
    assert np.array_equal(names, exact)


def test_label_facets_one_of_surfaces_or_rule(box):
    points, tets, surfaces = box
    coords = facet_coords(points, tets)
    with pytest.raises(ValueError, match="one of"):
        labelled.label_facets(coords)
    with pytest.raises(ValueError, match="one of"):
        labelled.label_facets(coords, surfaces=surfaces, rule=lambda c, d: None)


def test_transform_markers_base_and_valves():
    markers = {
        "LV_ENDO": (1, 2),
        "RV_ENDO": (2, 2),
        "EPI": (3, 2),
        "BASE": (4, 2),
        "MV": (5, 2),
        "AV": (6, 2),
        "TV": (7, 2),
        "PV": (8, 2),
    }
    assert cgmesh.transform_markers(markers)["base"] == [4, 5, 6, 7, 8]


@pytest.mark.parametrize(
    "markers, base",
    [
        ({"LV_ENDO": (1, 2), "EPI": (3, 2), "MV": (5, 2), "AV": (6, 2)}, [5, 6]),
        ({"LV_ENDO": (1, 2), "EPI": (3, 2), "BASE": (4, 2)}, [4]),
    ],
)
def test_transform_markers_ukb_unchanged(markers, base):
    assert cgmesh.transform_markers(markers)["base"] == base


# ---------------------------------------------------------------------------
# mesh.from_volume on a thick spherical shell (radii 1 and 2) cut at z = 0.5 (open at the base)
# ---------------------------------------------------------------------------
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from mpi4py import MPI  # noqa: E402

from click.testing import CliRunner  # noqa: E402

from cardiac_geometries import cli  # noqa: E402
from cardiac_geometries.geometry import Geometry  # noqa: E402


def facet_counts(geo):
    out = {}
    for name, (marker, dim) in geo.markers.items():
        if dim != 2:
            continue
        owned = (
            geo.ffun.indices[geo.ffun.values == marker] < geo.mesh.topology.index_map(2).size_local
        )
        local = int(np.sum(owned))
        out[name] = geo.mesh.comm.allreduce(local)
    return out


def test_from_volume_markers(shell, tmp_path):
    volume, surfaces, expected = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0), volume, surfaces=surfaces, unit="mm"
    )
    assert facet_counts(geo) == expected
    assert geo.markers["LV_ENDO"] == (1, 2) and geo.markers["EPI"] == (3, 2)
    assert geo.markers["BASE"] == (4, 2)


def test_from_volume_rule_data(shell, tmp_path):
    # The rule reads the point data "height" (z) through io4dolfinx and labels by it, and by radius
    volume, _, expected = shell

    def rule(coords, data):
        z = data["height"]
        radius = np.linalg.norm(coords.mean(axis=1), axis=1)
        base = np.all(np.isclose(z, 0.5, atol=1e-8), axis=1)
        return np.where(base, "BASE", np.where(radius < 1.5, "LV_ENDO", "EPI"))

    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0), volume, rule=rule, rule_data=["height"], unit="mm"
    )
    assert facet_counts(geo) == expected


def test_from_volume_scale(shell, tmp_path):
    volume, surfaces, _ = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0), volume, surfaces=surfaces, scale=1e-3, unit="mm"
    )
    x = geo.mesh.geometry.x
    top = geo.mesh.comm.allreduce(float(x[:, 2].max()) if len(x) else -np.inf, op=MPI.MAX)
    assert top == pytest.approx(0.5e-3)


def test_from_volume_fibers_bayer(shell, tmp_path):
    volume, surfaces, _ = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0),
        volume,
        surfaces=surfaces,
        unit="mm",
        create_fibers=True,
    )
    f = geo.f0.x.array.reshape(-1, 3)
    assert np.all(np.isfinite(f))
    assert np.allclose(np.linalg.norm(f, axis=1), 1.0, atol=1e-8)


def test_from_volume_doste_needs_valves(shell, tmp_path):
    volume, surfaces, _ = shell
    with pytest.raises(ValueError, match="MV"):
        cgmesh.from_volume(
            MPI.COMM_WORLD.bcast(tmp_path, root=0),
            volume,
            surfaces=surfaces,
            unit="mm",
            create_fibers=True,
            fiber_method="doste",
        )


def test_from_volume_roundtrip(shell, tmp_path):
    volume, surfaces, expected = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    geo = cgmesh.from_volume(path, volume, surfaces=surfaces, unit="mm", create_fibers=True)
    loaded = Geometry.from_file(MPI.COMM_WORLD, path / "geometry.h5")
    assert {k: tuple(v) for k, v in loaded.markers.items()} == {
        k: tuple(v) for k, v in geo.markers.items()
    }
    assert facet_counts(loaded) == expected
    assert loaded.f0 is not None
    info = json.loads((path / "info.json").read_text())
    assert info["mesh_type"] == "from_volume" and info["scale"] == 1.0


def test_from_volume_mpi(shell, tmp_path):
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("launches its own MPI runs")
    volume, surfaces, expected = shell
    script = tmp_path / "counts.py"
    script.write_text(
        f"""
import json, sys
from pathlib import Path
from mpi4py import MPI
import numpy as np
from cardiac_geometries import mesh
out = Path({str(tmp_path)!r}) / f"run{{MPI.COMM_WORLD.size}}"
surfaces = {{k: Path(v) for k, v in {json.dumps({k: str(v) for k, v in surfaces.items()})}.items()}}
geo = mesh.from_volume(out, Path({str(volume)!r}), surfaces=surfaces, unit="mm")
n = geo.mesh.topology.index_map(2).size_local
counts = {{name: geo.mesh.comm.allreduce(int(np.sum(geo.ffun.indices[geo.ffun.values == m] < n)))
          for name, (m, d) in geo.markers.items() if d == 2}}
if MPI.COMM_WORLD.rank == 0:
    (Path({str(tmp_path)!r}) / f"counts{{MPI.COMM_WORLD.size}}.json").write_text(json.dumps(counts))
"""
    )
    for n in (1, 2):
        r = subprocess.run(
            ["mpirun", "-n", str(n), sys.executable, str(script)], capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr[-2000:]
    c1 = json.loads((tmp_path / "counts1.json").read_text())
    c2 = json.loads((tmp_path / "counts2.json").read_text())
    assert c1 == c2 == expected


def test_cli_from_volume(shell, tmp_path):
    volume, surfaces, expected = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    args = [str(path / "out"), str(volume)]
    for name, file in surfaces.items():
        args += ["--surface", f"{name}={file}"]
    res = CliRunner().invoke(cli.app, ["from-volume", *args, "--unit", "mm"])
    assert res.exit_code == 0, res.output
    geo = Geometry.from_file(MPI.COMM_WORLD, path / "out" / "geometry.h5")
    assert facet_counts(geo) == expected


def test_from_volume_needs_pyvista_message(shell, tmp_path, monkeypatch):
    volume, surfaces, _ = shell
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(ImportError, match="cardiac-geometriesx\\[pyvista\\]"):
        cgmesh.from_volume(
            MPI.COMM_WORLD.bcast(tmp_path, root=0), volume, surfaces=surfaces, unit="mm"
        )


def test_from_volume_single_precision_volume(shell, tmp_path):
    # A volume stored in single precision (e.g. legacy VTK in float32) still gives a
    # double-precision mesh, which the fiber methods need
    import pyvista

    volume, surfaces, expected = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    single = path / "volume32.vtu"
    if MPI.COMM_WORLD.rank == 0:
        grid = pyvista.read(volume)
        grid.points = grid.points.astype(np.float32)
        grid.save(single)
    MPI.COMM_WORLD.barrier()
    geo = cgmesh.from_volume(path / "out", single, surfaces=surfaces, unit="mm", create_fibers=True)
    assert geo.mesh.geometry.x.dtype == np.float64
    assert facet_counts(geo) == expected
    assert np.allclose(np.linalg.norm(geo.f0.x.array.reshape(-1, 3), axis=1), 1.0)


def timer_count(name):
    import dolfinx

    try:
        return dolfinx.common.timing(name)[0]
    except RuntimeError:  # never started
        return 0


def test_from_volume_records_stage_timers(shell, tmp_path):
    volume, surfaces, _ = shell
    stages = [name for name in cgmesh.FROM_VOLUME_TIMERS if "point data" not in name]
    before = [timer_count(name) for name in stages]
    cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0),
        volume,
        surfaces=surfaces,
        unit="mm",
        create_fibers=True,
    )
    assert [timer_count(name) - b for name, b in zip(stages, before)] == [1] * len(stages)


def _exhaust_petsc_error(comm):
    """A solve that cannot converge, with ksp_error_if_not_converged: PETSc raises for that option
    only once per process and afterwards returns silently, as after an earlier failing test."""
    from petsc4py import PETSc

    import dolfinx.fem.petsc
    import ufl

    mesh = dolfinx.mesh.create_unit_cube(comm, 4, 4, 4)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    problem = dolfinx.fem.petsc.LinearProblem(
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + u * v * ufl.dx,
        v * ufl.dx,
        petsc_options={
            "ksp_type": "cg",
            "pc_type": "none",
            "ksp_max_it": 1,
            "ksp_error_if_not_converged": True,
        },
        petsc_options_prefix="exhaust_petsc_error_",
    )
    try:
        problem.solve()
    except PETSc.Error:
        pass


@pytest.mark.parametrize("earlier_petsc_error", [False, True])
def test_from_volume_passes_petsc_options(shell, tmp_path, earlier_petsc_error):
    # One unpreconditioned CG iteration cannot converge: the error shows the options reached PETSc.
    # PETSc raises for ksp_error_if_not_converged only once per process, so after an earlier
    # failing solve in the same test run the solve returns and the package raises SolveError
    # (a RuntimeError) from the convergence reason instead.
    from petsc4py import PETSc

    volume, surfaces, _ = shell
    if earlier_petsc_error:
        _exhaust_petsc_error(MPI.COMM_WORLD)
    impossible = {
        "ksp_type": "cg",
        "pc_type": "none",
        "ksp_max_it": 1,
        "ksp_error_if_not_converged": True,
    }
    with pytest.raises((PETSc.Error, RuntimeError)) as error:
        cgmesh.from_volume(
            MPI.COMM_WORLD.bcast(tmp_path, root=0),
            volume,
            surfaces=surfaces,
            unit="mm",
            create_fibers=True,
            petsc_options=impossible,
        )
    if not isinstance(error.value, PETSc.Error):
        assert "did not converge" in str(error.value)


# --- cell regions, fibers and fields from the volume's own data (Task 9) ---


def tissue_counts(volume):
    """Cells with midpoint x < 0 and the rest, from the file itself (every rank reads it)."""
    import pyvista

    grid = pyvista.read(volume)
    tissue = np.asarray(grid.cell_data["tissue"])
    return {1: int(np.sum(tissue == 1)), 2: int(np.sum(tissue == 2))}


def cell_counts(geo):
    n = geo.mesh.topology.index_map(3).size_local
    owned = geo.cfun.indices < n
    return {
        int(tag): geo.mesh.comm.allreduce(int(np.sum(owned & (geo.cfun.values == tag))))
        for tag in (1, 2)
    }


def test_from_volume_cell_regions(shell, tmp_path):
    volume, surfaces, expected = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0),
        volume,
        surfaces=surfaces,
        unit="mm",
        cell_tags="tissue",
        cell_names={1: "LV_WALL", 2: "RV_WALL"},
    )
    assert geo.markers["LV_WALL"] == (1, 3)
    assert geo.markers["RV_WALL"] == (2, 3)
    assert "Wall" not in geo.markers
    assert cell_counts(geo) == tissue_counts(volume)
    assert facet_counts(geo) == expected
    reread = Geometry.from_file(MPI.COMM_WORLD, geo_path(tmp_path))
    assert cell_counts(reread) == tissue_counts(volume)


def geo_path(tmp_path):
    return MPI.COMM_WORLD.bcast(tmp_path, root=0) / "geometry.h5"


def test_from_volume_reads_fibers(shell, tmp_path):
    from cardiac_geometries.check import check, has_errors

    volume, surfaces, _ = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0),
        volume,
        surfaces=surfaces,
        unit="mm",
        fibers={"f0": "fiber_dir", "s0": "sheet_dir"},
    )
    for name, axis in (("f0", 0), ("s0", 1)):
        u = getattr(geo, name)
        assert u.function_space.element.basix_element.family.name == "P"
        assert u.function_space.ufl_element().degree == 0
        n = geo.mesh.topology.index_map(3).size_local
        values = u.x.array.reshape(-1, 3)[:n]
        expected = np.zeros(3)
        expected[axis] = 1.0
        assert np.allclose(values, expected)
    assert geo.n0 is None
    problems = check(geo)
    assert not has_errors(problems), [str(p) for p in problems]
    reread = Geometry.from_file(MPI.COMM_WORLD, geo_path(tmp_path))
    assert reread.f0 is not None and reread.s0 is not None


def test_from_volume_fibers_as_point_data_stay_p1(shell, tmp_path):
    import pyvista

    volume, surfaces, _ = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    with_points = path / "points.vtu"
    if MPI.COMM_WORLD.rank == 0:
        grid = pyvista.read(volume)
        grid.point_data["pf"] = np.tile([0.0, 0.0, 1.0], (grid.n_points, 1))
        grid.save(with_points)
    MPI.COMM_WORLD.barrier()
    geo = cgmesh.from_volume(
        path / "out", with_points, surfaces=surfaces, unit="mm", fibers={"f0": "pf"}
    )
    assert geo.f0.function_space.ufl_element().degree == 1
    assert np.allclose(geo.f0.x.array.reshape(-1, 3), [0, 0, 1])


def test_from_volume_fields(shell, tmp_path):
    from cardiac_geometries.check import check, has_errors

    volume, surfaces, _ = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0),
        volume,
        surfaces=surfaces,
        unit="mm",
        fields={"height": {"array": "height", "unit": "mm"}},
    )
    f = geo.additional_data["height"]
    assert f.function_space.ufl_element().degree == 1
    x = f.function_space.tabulate_dof_coordinates()
    assert np.allclose(f.x.array, x[:, 2])
    assert geo.additional_data_info["height"] == {"unit": "mm"}
    assert not has_errors(check(geo))
    reread = Geometry.from_file(MPI.COMM_WORLD, geo_path(tmp_path))
    assert reread.additional_data_info["height"]["unit"] == "mm"


def test_from_volume_data_survives_scale(shell, tmp_path):
    # The data go by the file's ordering, so scaling the coordinates cannot move them
    volume, surfaces, _ = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0),
        volume,
        surfaces=surfaces,
        unit="m",
        scale=1e-3,
        cell_tags="tissue",
        cell_names={1: "LV_WALL", 2: "RV_WALL"},
        fields={"height": {"array": "height", "unit": "mm"}},
    )
    assert cell_counts(geo) == tissue_counts(volume)
    f = geo.additional_data["height"]
    assert np.allclose(f.x.array, f.function_space.tabulate_dof_coordinates()[:, 2] * 1e3)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"cell_tags": "tissue", "cell_names": {1: "LV_WALL"}}, "no name for the tag"),
        ({"cell_tags": "tissue"}, "no name for the tag"),
        ({"fibers": {"f0": "fiber_dir"}, "create_fibers": True}, "create_fibers"),
        ({"cell_tags": "nonesuch", "cell_names": {1: "A"}}, "nonesuch"),
        ({"fields": {"h": {"array": "height"}}}, "field 'h' needs one of"),
        ({"fibers": {"q0": "fiber_dir"}}, "fibers has 'q0'"),
        ({"fibers": {"f0": "height"}}, "fibers\\[f0\\].*shape.*3 components"),
        ({"fibers": {"f0": "tissue"}}, "fibers\\[f0\\].*shape.*3 components"),
    ],
)
def test_from_volume_refusals(shell, tmp_path, kwargs, message):
    volume, surfaces, _ = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    with pytest.raises(ValueError, match=message):
        cgmesh.from_volume(path / "out", volume, surfaces=surfaces, unit="mm", **kwargs)
    assert not (path / "out" / "geometry.h5").exists()


def test_from_volume_refuses_non_integer_tags(shell, tmp_path):
    volume, surfaces, _ = shell
    with pytest.raises(ValueError, match="integer"):
        cgmesh.from_volume(
            MPI.COMM_WORLD.bcast(tmp_path, root=0),
            volume,
            surfaces=surfaces,
            unit="mm",
            cell_tags="fiber_dir",
            cell_names={1: "A"},
        )


def test_cli_from_volume_data_file(shell, tmp_path):
    volume, surfaces, expected = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    if MPI.COMM_WORLD.rank == 0:
        (path / "data.toml").write_text(
            'cell_tags = "tissue"\n'
            '[cells]\n1 = "LV_WALL"\n2 = "RV_WALL"\n'
            '[fibers]\nf0 = "fiber_dir"\ns0 = "sheet_dir"\n'
            '[fields.height]\narray = "height"\nunit = "mm"\n'
        )
    MPI.COMM_WORLD.barrier()
    args = [str(path / "out"), str(volume), "--data", str(path / "data.toml")]
    for name, file in surfaces.items():
        args += ["--surface", f"{name}={file}"]
    res = CliRunner().invoke(cli.app, ["from-volume", *args, "--unit", "mm"])
    assert res.exit_code == 0, res.output
    geo = Geometry.from_file(MPI.COMM_WORLD, path / "out" / "geometry.h5")
    assert tuple(geo.markers["LV_WALL"]) == (1, 3)
    assert tuple(geo.markers["RV_WALL"]) == (2, 3)
    assert cell_counts(geo) == tissue_counts(volume)
    assert geo.f0 is not None and geo.s0 is not None
    assert geo.additional_data_info["height"]["unit"] == "mm"


def test_cli_from_volume_data_file_unknown_key(shell, tmp_path):
    volume, surfaces, _ = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    if MPI.COMM_WORLD.rank == 0:
        (path / "data.toml").write_text('cell_tag = "tissue"\n')
    MPI.COMM_WORLD.barrier()
    args = [str(path / "out"), str(volume), "--data", str(path / "data.toml")]
    for name, file in surfaces.items():
        args += ["--surface", f"{name}={file}"]
    res = CliRunner().invoke(cli.app, ["from-volume", *args, "--unit", "mm"])
    assert res.exit_code != 0
    assert "cell_tag" in res.output


def test_from_volume_tags_sit_on_the_right_cells(shell, tmp_path):
    # Per-tag counts survive any permutation of the cells; the tag of each cell must not
    from dolfinx.mesh import compute_midpoints

    volume, surfaces, _ = shell
    geo = cgmesh.from_volume(
        MPI.COMM_WORLD.bcast(tmp_path, root=0),
        volume,
        surfaces=surfaces,
        unit="m",
        scale=1e-3,
        cell_tags="tissue",
        cell_names={1: "LV_WALL", 2: "RV_WALL"},
        fields={"tissue_field": {"array": "tissue", "description": "the tissue tag as data"}},
    )
    mesh = geo.mesh
    n = mesh.topology.index_map(3).size_local
    cells = np.arange(n, dtype=np.int32)
    x = compute_midpoints(mesh, 3, cells)[:, 0]
    expected = np.where(x < 0, 1, 2)
    tag = np.zeros(n, dtype=np.int64)
    tag[geo.cfun.indices[geo.cfun.indices < n]] = geo.cfun.values[geo.cfun.indices < n]
    field = np.rint(geo.additional_data["tissue_field"].x.array[:n]).astype(np.int64)
    away = np.abs(x) > 1e-12
    assert away.sum() > 0.9 * n
    assert np.array_equal(tag[away], expected[away])
    assert np.array_equal(field[away], expected[away])


@pytest.mark.parametrize(
    "text, message",
    [
        ("[fibers]\nf0 = 3\n", "fibers"),
        ('fibers = "f0"\n', "fibers"),
        ('[fields]\nheight = "height"\n', "fields.height"),
        ('[fields.height]\narray = "height"\nunit = "mm"\nfile = "x"\n', "fields.height"),
        ("cell_tags = 3\n", "cell_tags"),
        ('[cells]\nabc = "A"\n', "not an integer"),
    ],
)
def test_cli_from_volume_malformed_data_file(shell, tmp_path, text, message):
    from cardiac_geometries.convert import load_volume_data

    volume, surfaces, _ = shell
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    if MPI.COMM_WORLD.rank == 0:
        (path / "data.toml").write_text(text)
    MPI.COMM_WORLD.barrier()
    with pytest.raises(ValueError, match=message):
        load_volume_data(path / "data.toml")
    args = [str(path / "out"), str(volume), "--data", str(path / "data.toml")]
    for name, file in surfaces.items():
        args += ["--surface", f"{name}={file}"]
    res = CliRunner().invoke(cli.app, ["from-volume", *args, "--unit", "mm"])
    assert res.exit_code != 0
    assert not isinstance(res.exception, (AttributeError, TypeError))
    assert message in res.output.replace("\n", " ").replace("│", "")


# Two unit hexahedra side by side along x, in VTK ordering
HEX_POINTS = np.array(
    [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)], dtype=float
)


def _hex(i):
    # nodes (x, y, z) -> x + 3y + 6z
    def n(x, y, z):
        return x + 3 * y + 6 * z

    return [
        n(i, 0, 0), n(i + 1, 0, 0), n(i + 1, 1, 0), n(i, 1, 0),
        n(i, 0, 1), n(i + 1, 0, 1), n(i + 1, 1, 1), n(i, 1, 1),
    ]  # fmt: skip


HEXES = np.array([_hex(0), _hex(1)])


def test_boundary_faces_hex():
    faces = labelled.boundary_faces(HEXES)
    assert faces.shape == (10, 4)
    shared = tuple(sorted([1, 4, 7, 10]))  # the x = 1 face
    assert shared not in {tuple(f) for f in faces.tolist()}
    assert np.all(np.diff(faces, axis=1) > 0)  # sorted node tuples


def test_boundary_faces_rejects_other_cells():
    with pytest.raises(ValueError, match="4 .*or 8"):
        labelled.boundary_faces(np.zeros((2, 6), dtype=int))


def test_label_facets_quads():
    faces = labelled.boundary_faces(HEXES)
    coords = HEX_POINTS[faces]
    x = coords[:, :, 0]
    base = np.all(np.isclose(x, 0.0), axis=1)
    surfaces = {"BASE": (HEX_POINTS, faces[base]), "EPI": (HEX_POINTS, faces[~base])}
    names, matched = labelled.label_facets(coords, surfaces=surfaces)
    assert list(names[base]) == ["BASE"] and set(names[~base]) == {"EPI"}
    assert matched == {"BASE": 1, "EPI": 9}


def test_label_facets_quads_need_quad_surfaces():
    faces = labelled.boundary_faces(HEXES)
    triangles = np.array([[0, 1, 4]])
    with pytest.raises(ValueError, match="EPI.*3 vertices.*4"):
        labelled.label_facets(HEX_POINTS[faces], surfaces={"EPI": (HEX_POINTS, triangles)})


def _hex_volume(path):
    """A 3 x 2 x 2 block of hexahedra (volume.vtu), its x = 0 face as base.vtp and the rest of
    its boundary as epi.vtp, both quad surfaces (pyvista reads PLY files as triangles), and the
    same surfaces triangulated."""
    import pyvista as pv

    grid = pv.ImageData(dimensions=(4, 3, 3)).cast_to_structured_grid()
    grid = grid.cast_to_unstructured_grid()
    grid.save(path / "volume.vtu")
    surface = grid.extract_surface(algorithm="dataset_surface")
    base = np.isclose(surface.cell_centers().points[:, 0], 0.0)
    files = {}
    for name, cells in (("BASE", base), ("EPI", ~base)):
        part = surface.extract_cells(np.flatnonzero(cells)).extract_surface(
            algorithm="dataset_surface"
        )
        files[name] = path / f"{name.lower()}.vtp"
        part.save(files[name])
        part.triangulate().save(path / f"{name.lower()}_tri.vtp")
    return path / "volume.vtu", files


@pytest.fixture
def hex_volume(tmp_path):
    pytest.importorskip("pyvista")
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    result = _hex_volume(path) if MPI.COMM_WORLD.rank == 0 else None
    return MPI.COMM_WORLD.bcast(result, root=0)


def test_from_volume_hex(hex_volume):
    volume, surfaces = hex_volume
    geo = cgmesh.from_volume(volume.parent / "out", volume, surfaces=surfaces, unit="mm")
    assert geo.mesh.topology.cell_name() == "hexahedron"
    assert facet_counts(geo) == {"BASE": 4, "EPI": 28}
    assert geo.markers["BASE"] == (4, 2) and geo.markers["EPI"] == (3, 2)


def test_from_volume_hex_triangle_surface_raises(hex_volume, shell):
    volume, surfaces = hex_volume
    triangles = {k: v.with_name(v.stem + "_tri.vtp") for k, v in surfaces.items()}
    with pytest.raises(ValueError, match="'BASE'.*quadrilateral"):
        cgmesh.from_volume(volume.parent / "out", volume, surfaces=triangles, unit="mm")
    # and quads on a tetrahedral volume
    tet_volume = shell[0]
    with pytest.raises(ValueError, match="'BASE'.*triangle"):
        cgmesh.from_volume(volume.parent / "out2", tet_volume, surfaces=surfaces, unit="mm")


def test_from_volume_hex_coordinates_raise(hex_volume):
    volume, surfaces = hex_volume
    with pytest.raises(ValueError, match="hexahedra need cardiac-coordinates"):
        cgmesh.from_volume(
            volume.parent / "out", volume, surfaces=surfaces, unit="mm", coordinates=("uvc",)
        )


def test_from_volume_mixed_raises(tmp_path):
    pv = pytest.importorskip("pyvista")
    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    volume = path / "mixed.vtu"
    if MPI.COMM_WORLD.rank == 0:
        points = np.vstack([HEX_POINTS[:, :], [[0.5, 0.5, 2.0]]])
        grid = pv.UnstructuredGrid(
            {pv.CellType.HEXAHEDRON: HEXES[:1], pv.CellType.TETRA: np.array([[6, 7, 9, 12]])},
            points,
        )
        grid.save(volume)
    MPI.COMM_WORLD.barrier()
    # io4dolfinx's pyvista backend refuses it before cardiac-geometriesx sees the mesh
    with pytest.raises(NotImplementedError, match="several cell types"):
        cgmesh.from_volume(path / "out", volume, rule=lambda c, d: ["EPI"] * len(c), unit="mm")


def test_from_volume_hex_ply(hex_volume):
    """Some VTK versions read a PLY file of quads as triangles: then the error says what to use
    instead; the others read the quads, and the facets are labelled as from VTP."""
    import pyvista as pv

    volume, surfaces = hex_volume
    ply: dict = {}
    triangulated = None
    if MPI.COMM_WORLD.rank == 0:
        for name, path in surfaces.items():
            ply[name] = path.with_suffix(".ply")
            pv.read(path).save(ply[name])
        triangulated = pv.read(ply["BASE"]).is_all_triangles
    ply, triangulated = MPI.COMM_WORLD.bcast((ply, triangulated), root=0)
    if triangulated:
        with pytest.raises(ValueError, match="PLY.*VTP"):
            cgmesh.from_volume(volume.parent / "out", volume, surfaces=ply, unit="mm")
    else:
        geo = cgmesh.from_volume(volume.parent / "out", volume, surfaces=ply, unit="mm")
        assert facet_counts(geo) == {"BASE": 4, "EPI": 28}
