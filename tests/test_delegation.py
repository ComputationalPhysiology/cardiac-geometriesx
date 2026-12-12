"""Regions and the analytic-fiber Laplace solve come from cardiac-coordinates; the old functions
in ``cardiac_geometries.aha`` and ``cardiac_geometries.fibers.utils`` are deprecation wrappers.
The reference data in ``tests/data`` are tags and values made with cardiac-geometriesx 0.23.2."""

import inspect
import re
import warnings

from mpi4py import MPI

import integration_reference as ref
import numpy as np
import pytest
from deprecation import deprecated, messages

from cardiac_geometries import aha as old_aha
from cardiac_geometries.aha import _aha as new_aha  # cardiac-coordinates, or the fallback
from cardiac_geometries.fibers import utils

# a thick cylinder about z with vertical insertion lines at 80 and -60 degrees
APEX = np.zeros(3)
BASE = np.array([0.0, 0.0, 30.0])
_t = np.radians([80.0, 80.0, -60.0, -60.0])
INSERTION = np.column_stack([12.5 * np.cos(_t), 12.5 * np.sin(_t), [-1.0, 31.0, 31.0, -1.0]])

CELLS = ("ukb_biv_10", "lv_ellipsoid")


def _tags(tags, mesh):
    n = mesh.topology.index_map(mesh.topology.dim).size_local
    values = np.zeros(n, dtype=np.int32)
    values[tags.indices] = tags.values
    return values


def _sig(obj_or_str) -> str:
    """A signature as a string, without the ``typing.`` prefixes: Python 3.14 drops them inside
    unions (``dict[str, Any] | None``) while earlier versions keep them."""
    s = obj_or_str if isinstance(obj_or_str, str) else str(inspect.signature(obj_or_str))
    return re.sub(r"\btyping\.", "", s)


def _signatures():
    out = {}
    for name in CELLS:
        out.update(ref.load(name, MPI.COMM_SELF).signatures)
    return out


def _signatures_names():
    return [k.rsplit(".", 1)[1] for k in _signatures() if k.startswith("cardiac_geometries.aha.")]


def _calls():
    """Arguments for every function of the old aha module (name -> callable of the module)."""
    ukb = ref.load("ukb_biv_10", MPI.COMM_WORLD)
    lv = ref.load("lv_ellipsoid", MPI.COMM_WORLD)
    x = np.linspace(0.5, 2.0, 5)
    pts = np.random.default_rng(0).uniform(-12, 12, size=(30, 3)) + [0, 0, 15]
    kw = lv.params["lv_aha_kwargs"]
    return {
        "focal": lambda m: m.focal(17.0, 7.0),
        "full_arctangent": lambda m: m.full_arctangent(x, x[::-1]),
        "cartesian_to_prolate_ellipsoidal": lambda m: m.cartesian_to_prolate_ellipsoidal(
            x, x[::-1], x, 3.0
        ),
        "get_level": lambda m: m.get_level(1, x - 2.0, -1.0, 0.3),
        "get_sector": lambda m: m.get_sector(1, x),
        "find_region_entities": lambda m: m.find_region_entities(x - 2.0, x, -1.0, 1, 0.3),
        "lv_aha": lambda m: _tags(m.lv_aha(lv.mesh, **kw)[0], lv.mesh),
        "aha_markers": lambda m: m.aha_markers(),
        "aha_segments": lambda m: m.aha_segments(
            pts,
            APEX,
            BASE,
            INSERTION,
            np.array([0.0, 20.0, 30.0]),
            septum_ref=np.array([20.0, 4.0, 15.0]),
        ),
        "rv_segments": None,  # needs many geometric inputs: checked by the warning only
        "lv_long_axis": lambda m: m.lv_long_axis(ukb.mesh, ukb.ffun, ukb.markers),
        "biv_aha": lambda m: _tags(
            m.biv_aha(ukb.mesh, ukb.ffun, ukb.markers, ukb.landmarks)[0], ukb.mesh
        ),
        "transventricular": lambda m: m.transventricular(ukb.mesh, ukb.ffun, ukb.markers).x.array,
        "biv_region_markers": lambda m: m.biv_region_markers(),
        "biv_regions": lambda m: _tags(
            m.biv_regions(ukb.mesh, ukb.ffun, ukb.markers, ukb.landmarks)[0], ukb.mesh
        ),
    }


def _same(a, b):
    if isinstance(a, tuple):
        return all(_same(u, v) for u, v in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a == b or all(_same(a[k], b[k]) for k in a)
    a, b = np.asarray(a), np.asarray(b)
    if MPI.COMM_WORLD.size == 1 or not np.issubdtype(a.dtype, np.floating):
        return np.array_equal(a, b)
    # Independent parallel solves agree only to round-off (not reproducible bit for bit).
    return a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", sorted(_signatures_names()))
def test_wrappers_warn_and_match(name):
    old, new = getattr(old_aha, name), getattr(new_aha, name)
    expected = (
        f"cardiac_geometries.aha.{name} is deprecated and will be removed in the next major "
        f"release; use cardiac_coordinates.aha.{name}"
    )
    # the recorded signature of the released function
    recorded = _signatures()[f"cardiac_geometries.aha.{name}"]
    assert _sig(old) == _sig(recorded)
    assert _sig(old) == _sig(new)

    call = _calls()[name]
    if call is None:
        with deprecated() as w:
            with pytest.raises(Exception):
                old()  # arguments missing: the warning comes first
        got_messages, expected_messages = messages(w, expected)
        assert got_messages == expected_messages
        return
    with deprecated() as w:
        got = call(old_aha)
    got_messages, expected_messages = messages(w, expected)
    assert got_messages == expected_messages
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert _same(got, call(new_aha))


def test_constants_are_reexported():
    for name in (
        "SECTOR_NAMES",
        "LEVEL_NAMES",
        "RV_TAG",
        "LVOT_TAG",
        "NUM_LEVELS",
        "RV_REGION_NAMES",
        "RV_REGION_OFFSET",
        "LVOT_TAG_RV_REGIONS",
        "TRANSVENTRICULAR_PETSC_OPTIONS",
    ):
        assert getattr(old_aha, name) is getattr(new_aha, name)


def test_laplace_wrapper_warns_and_matches():
    lv = ref.load("lv_ellipsoid", MPI.COMM_WORLD)
    kw = {
        "endo_marker": lv.markers["ENDO"][0],
        "epi_marker": lv.markers["EPI"][0],
        "function_space": "P_1",
    }
    assert _sig(utils.laplace) == _sig(_signatures()["cardiac_geometries.fibers.utils.laplace"])
    with deprecated() as w:
        old = utils.laplace(lv.mesh, lv.ffun, **kw)
    got_messages, expected_messages = messages(
        w,
        "cardiac_geometries.fibers.utils.laplace is deprecated and will be removed in the next "
        "major release; use cardiac_coordinates.fiber_laplace.endo_epi_laplace",
    )
    assert got_messages == expected_messages
    new = utils.endo_epi_laplace(lv.mesh, lv.ffun, **kw)
    assert np.array_equal(old.x.array, new.x.array)


def test_regions_match_release_ukb():
    r = ref.load("ukb_biv_10", MPI.COMM_WORLD)
    got = _tags(new_aha.biv_aha(r.mesh, r.ffun, r.markers, r.landmarks)[0], r.mesh)
    assert np.array_equal(got, r.cell_values("biv_aha"))
    for case, fraction in (("half", 0.5), ("third", 1 / 3)):
        tags = new_aha.biv_regions(r.mesh, r.ffun, r.markers, r.landmarks, fraction)[0]
        assert np.array_equal(_tags(tags, r.mesh), r.cell_values(f"biv_regions_{case}"))


def test_regions_match_release_lv_ellipsoid():
    r = ref.load("lv_ellipsoid", MPI.COMM_WORLD)
    tags = new_aha.lv_aha(r.mesh, **r.params["lv_aha_kwargs"])[0]
    assert np.array_equal(_tags(tags, r.mesh), r.cell_values("lv_aha"))


def test_laplace_matches_release():
    r = ref.load("lv_ellipsoid", MPI.COMM_WORLD)
    t = utils.endo_epi_laplace(r.mesh, r.ffun, r.markers["ENDO"][0], r.markers["EPI"][0], "P_1")
    assert np.allclose(t.x.array, r.vertex_values("laplace_endo_epi"), atol=1e-6)


def test_ukb_and_lv_ellipsoid_no_deprecation_warning(tmp_path):
    from cardiac_geometries import mesh

    path = MPI.COMM_WORLD.bcast(tmp_path, root=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        mesh.lv_ellipsoid(path / "lv", aha=True, create_fibers=True)
        pytest.importorskip("ukb")
        mesh.ukb(
            path / "ukb",
            char_length_max=10.0,
            char_length_min=10.0,
            create_fibers=False,
            aha=True,
            rv_regions=True,
        )
