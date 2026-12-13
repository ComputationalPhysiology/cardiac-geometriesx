"""The deprecation wrappers of the functions that moved to cardiac-coordinates warn when it is
installed and are silent with the fallback (``cardiac_geometries.aha.FALLBACK``)."""

import contextlib
import warnings

import pytest

from cardiac_geometries.aha import FALLBACK


@contextlib.contextmanager
def deprecated():
    """``pytest.warns(DeprecationWarning)`` with cardiac-coordinates, yielding the record; with the
    fallback, no DeprecationWarning (an error), yielding an empty record."""
    if FALLBACK:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            yield []
    else:
        with pytest.warns(DeprecationWarning) as w:
            yield w


def messages(w, expected: str) -> tuple[list[str], list[str]]:
    """The DeprecationWarning messages in the record ``w``, and those expected: ``[expected]``
    with cardiac-coordinates, none with the fallback."""
    got = [str(x.message) for x in w if x.category is DeprecationWarning]
    return got, ([] if FALLBACK else [expected])
