"""Deprecated: the regions of the myocardium (the AHA segments, the RV regions and the
transventricular coordinate) moved to :mod:`cardiac_coordinates.aha`. The functions here keep
their signatures and results and warn with a :class:`DeprecationWarning`; they will be removed in
the next major release. The constants are re-exported unchanged (a constant cannot warn).

Without cardiac-coordinates (`FALLBACK`) the functions are those of
:mod:`cardiac_geometries._fallback` and do not warn: the deprecation starts once
cardiac-coordinates is on conda-forge."""

import functools
import warnings

# cardiac-coordinates computes the regions; without it (an optional dependency until it is on
# conda-forge) a copy of its functions, from cardiac-coordinates 0.1.0.
try:
    from cardiac_coordinates import aha as _aha

    #: whether the fallback is used (cardiac-coordinates is not installed)
    FALLBACK = False
except ImportError:
    from . import _fallback as _aha  # type: ignore[no-redef]

    FALLBACK = True

LEVEL_NAMES = _aha.LEVEL_NAMES
LVOT_TAG = _aha.LVOT_TAG
LVOT_TAG_RV_REGIONS = _aha.LVOT_TAG_RV_REGIONS
NUM_LEVELS = _aha.NUM_LEVELS
RV_REGION_NAMES = _aha.RV_REGION_NAMES
RV_REGION_OFFSET = _aha.RV_REGION_OFFSET
RV_TAG = _aha.RV_TAG
SECTOR_NAMES = _aha.SECTOR_NAMES
TRANSVENTRICULAR_PETSC_OPTIONS = _aha.TRANSVENTRICULAR_PETSC_OPTIONS


def _deprecated(name: str):
    new = f"cardiac_coordinates.aha.{name}"
    message = (
        f"cardiac_geometries.aha.{name} is deprecated and will be removed in the next major "
        f"release; use {new}"
    )

    @functools.wraps(getattr(_aha, name))
    def wrapper(*args, **kwargs):
        if not FALLBACK:
            warnings.warn(message, DeprecationWarning, stacklevel=2)
        return getattr(_aha, name)(*args, **kwargs)

    return wrapper


focal = _deprecated("focal")
full_arctangent = _deprecated("full_arctangent")
cartesian_to_prolate_ellipsoidal = _deprecated("cartesian_to_prolate_ellipsoidal")
get_level = _deprecated("get_level")
get_sector = _deprecated("get_sector")
find_region_entities = _deprecated("find_region_entities")
lv_aha = _deprecated("lv_aha")
aha_markers = _deprecated("aha_markers")
aha_segments = _deprecated("aha_segments")
rv_segments = _deprecated("rv_segments")
lv_long_axis = _deprecated("lv_long_axis")
biv_aha = _deprecated("biv_aha")
transventricular = _deprecated("transventricular")
biv_region_markers = _deprecated("biv_region_markers")
biv_regions = _deprecated("biv_regions")
