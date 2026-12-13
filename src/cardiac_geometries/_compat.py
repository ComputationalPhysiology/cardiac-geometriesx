"""What cardiac-coordinates provides, or the copy in :mod:`cardiac_geometries._fallback` when it
is not installed (an optional dependency until it is on conda-forge). The one place that chooses;
to be removed with the fallback once cardiac-coordinates is a required dependency."""

try:
    from cardiac_coordinates import aha
    from cardiac_coordinates.fiber_laplace import endo_epi_laplace

    #: whether the fallback is used (cardiac-coordinates is not installed)
    FALLBACK = False
except ImportError:
    from . import _fallback as aha  # type: ignore[no-redef]
    from ._fallback import endo_epi_laplace  # type: ignore[no-redef]

    FALLBACK = True

__all__ = ["FALLBACK", "aha", "endo_epi_laplace"]
