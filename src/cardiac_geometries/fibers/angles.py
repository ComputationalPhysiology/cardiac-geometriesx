"""The twelve fiber angles of fenicsx-ldrb, and the TOML file that holds them."""

import math
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LDRB_ANGLE_KEYS: tuple[str, ...] = (
    "alpha_endo_lv",
    "alpha_epi_lv",
    "alpha_endo_rv",
    "alpha_epi_rv",
    "alpha_endo_sept",
    "alpha_epi_sept",
    "beta_endo_lv",
    "beta_epi_lv",
    "beta_endo_rv",
    "beta_epi_rv",
    "beta_endo_sept",
    "beta_epi_sept",
)

#: The defaults of `ldrb.dolfinx_ldrb` for the LV. A missing RV or septum angle takes the LV's.
LDRB_LV_DEFAULTS: dict[str, float] = {
    "alpha_endo_lv": 40,
    "alpha_epi_lv": -50,
    "beta_endo_lv": -65,
    "beta_epi_lv": 25,
}


def resolve_ldrb_angles(angles: Mapping[str, Any] | None) -> dict[str, float]:
    """All twelve angles (degrees) as floats: the LV's from `angles` or the defaults, and
    each missing RV or septum angle equal to the LV's resolved value (an explicit 0 is kept)."""
    angles = dict(angles or {})
    unknown = sorted(set(angles) - set(LDRB_ANGLE_KEYS))
    if unknown:
        raise ValueError(
            f"unknown fiber angle {unknown[0]!r}; the angles are {', '.join(LDRB_ANGLE_KEYS)}"
        )
    for key, value in angles.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"the angle {key} must be a finite number, not {value!r}")
    resolved: dict[str, float] = {}
    for key in LDRB_ANGLE_KEYS:
        if key.endswith("_lv"):
            resolved[key] = float(angles.get(key, LDRB_LV_DEFAULTS[key]))
    for key in LDRB_ANGLE_KEYS:
        if key not in resolved:
            lv = key.rsplit("_", 1)[0] + "_lv"
            resolved[key] = float(angles.get(key, resolved[lv]))
    return {key: resolved[key] for key in LDRB_ANGLE_KEYS}


def load_ldrb_angles(path: Path) -> dict[str, float]:
    """Read the angles file `path` (TOML) and resolve it (:func:`resolve_ldrb_angles`)."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return resolve_ldrb_angles(data)
