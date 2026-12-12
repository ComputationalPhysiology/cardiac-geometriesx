"""The fallback for cardiac-coordinates (``cardiac_geometries._fallback``): used when
cardiac-coordinates is not installed, and equal to cardiac-coordinates' functions when it is,
also on several ranks (``mpirun -n 2 python -m pytest tests/test_fallback.py``)."""

import inspect
import subprocess
import sys

from mpi4py import MPI

import integration_reference as ref
import numpy as np
import pytest

from cardiac_geometries import _fallback

WITHOUT = """
import sys
sys.modules["cardiac_coordinates"] = None  # import cardiac_coordinates raises ImportError
import cardiac_geometries, cardiac_geometries.aha, cardiac_geometries.fibers.utils as fu
from cardiac_geometries import coordinates
assert cardiac_geometries.aha._aha.__name__ == "cardiac_geometries._fallback"
assert fu.endo_epi_laplace.__module__ == "cardiac_geometries._fallback"
assert cardiac_geometries.aha.FALLBACK and fu.FALLBACK
# the deprecation wrappers are silent: their replacements are in cardiac-coordinates
import warnings
warnings.simplefilter("error", DeprecationWarning)
cardiac_geometries.aha.aha_markers()
try:
    coordinates._compute_method("cobiveco", None, None, {}, {}, ())
except ImportError as e:
    assert "cardiac-geometriesx[coordinates]" in str(e), e
else:
    raise AssertionError("no ImportError")
"""


def test_without_cardiac_coordinates_the_fallback_is_used():
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("a serial subprocess (it cannot initialise MPI inside mpirun)")
    subprocess.run([sys.executable, "-c", WITHOUT], check=True)


def test_with_cardiac_coordinates_it_is_used():
    pytest.importorskip("cardiac_coordinates")
    import cardiac_geometries.aha
    import cardiac_geometries.fibers.utils

    assert cardiac_geometries.aha._aha.__name__ == "cardiac_coordinates.aha"
    assert (
        cardiac_geometries.fibers.utils.endo_epi_laplace.__module__
        == "cardiac_coordinates.fiber_laplace"
    )


def _parameters(f):
    """Names, kinds and defaults (annotations are strings in one module and not the other)."""
    return [(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values()]


def test_same_names_and_signatures():
    aha = pytest.importorskip("cardiac_coordinates.aha")
    fiber_laplace = pytest.importorskip("cardiac_coordinates.fiber_laplace")
    for name in _fallback.__all__:
        new = getattr(fiber_laplace if name == "endo_epi_laplace" else aha, name)
        old = getattr(_fallback, name)
        if callable(new):
            assert _parameters(old) == _parameters(new), name
        else:
            assert old == new, name


def _same(a, b):
    """Bit for bit on one rank; on several ranks to 1e-12 (independent parallel solves are not
    bit-reproducible). Tags exactly."""
    if isinstance(a, tuple):
        for x, y in zip(a, b, strict=True):
            _same(x, y)
        return
    if isinstance(a, dict):
        assert a == b
        return
    if hasattr(a, "values") and hasattr(a, "indices"):  # MeshTags
        assert np.array_equal(a.indices, b.indices)
        assert np.array_equal(a.values, b.values)
        return
    if hasattr(a, "x"):
        a, b = a.x.array, b.x.array
    if MPI.COMM_WORLD.size == 1 or not np.issubdtype(np.asarray(a).dtype, np.floating):
        assert np.array_equal(a, b)
    else:
        assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_equal_to_cardiac_coordinates():
    aha = pytest.importorskip("cardiac_coordinates.aha")
    fiber_laplace = pytest.importorskip("cardiac_coordinates.fiber_laplace")
    r = ref.load("ukb_biv_10", MPI.COMM_WORLD)
    args = (r.mesh, r.ffun, r.markers, r.landmarks)
    _same(_fallback.biv_aha(*args), aha.biv_aha(*args))
    _same(_fallback.biv_regions(*args, 1 / 3), aha.biv_regions(*args, 1 / 3))

    lv = ref.load("lv_ellipsoid", MPI.COMM_WORLD)
    kw = lv.params["lv_aha_kwargs"]
    _same(_fallback.lv_aha(lv.mesh, **kw), aha.lv_aha(lv.mesh, **kw))
    endo, epi = lv.markers["ENDO"][0], lv.markers["EPI"][0]
    for space in ("P_1", "Quadrature_4"):
        _same(
            _fallback.endo_epi_laplace(lv.mesh, lv.ffun, endo, epi, space),
            fiber_laplace.endo_epi_laplace(lv.mesh, lv.ffun, endo, epi, space),
        )
