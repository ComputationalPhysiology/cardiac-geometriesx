"""Electrode positions: the reader shared by ``geox convert`` and by anything that reads an
``[electrodes]`` table.

A table has one of three forms, each with an optional ``unit`` (default: the geometry's):

- ``file``: a CSV file with the header ``name,x,y,z``;
- ``file`` and ``names``: a CSV file of rows ``x,y,z`` without a header, named in order;
- ``positions``: a table of ``name = [x, y, z]``.
"""

import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .metadata import UNITS
from .summary import UNIT_TO_CM

ELECTRODE_KEYS = ("file", "names", "unit", "positions")
HEADER = ["name", "x", "y", "z"]


def _point(name: str, values: Sequence[Any], where: str) -> list[float]:
    try:
        point = [float(v) for v in values]
    except (TypeError, ValueError):
        raise ValueError(f"The electrode {name!r} in {where} is not three numbers: {values!r}")
    if len(point) != 3 or not all(math.isfinite(v) for v in point):
        raise ValueError(
            f"The electrode {name!r} in {where} is not three finite numbers: {values!r}"
        )
    return point


def _is_numbers(row: Sequence[str]) -> bool:
    try:
        [float(v) for v in row]
    except ValueError:
        return False
    return True


def _read_csv(path: Path, names: Sequence[str] | None) -> dict[str, list[float]]:
    with open(path, newline="") as f:
        rows = [[c.strip() for c in row] for row in csv.reader(f) if any(c.strip() for c in row)]
    where = str(path)
    if not rows:
        raise ValueError(f"The electrodes file {where} is empty")
    if _is_numbers(rows[0]):
        if names is None:
            raise ValueError(
                f"The electrodes file {where} has no header, so [electrodes] must give names"
            )
        if len(names) != len(rows):
            raise ValueError(
                f"[electrodes] gives {len(names)} names for the {len(rows)} rows of {where}"
            )
        return _collect(zip(names, rows), where)
    if rows[0] != HEADER:
        raise ValueError(
            f"The header of {where} is {','.join(rows[0])!r}, not {','.join(HEADER)!r}"
        )
    if names is not None:
        raise ValueError(f"[electrodes] gives names, but {where} has a header with them")
    return _collect(((row[0], row[1:]) for row in rows[1:]), where)


def _collect(items: Any, where: str) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for name, values in items:
        if name in result:
            raise ValueError(f"The electrode {name!r} appears twice in {where}")
        result[name] = _point(name, values, where)
    return result


def read_electrodes(spec: Mapping[str, Any], base: Path, unit: str) -> dict[str, list[float]]:
    """Read the ``[electrodes]`` table `spec` as ``{name: [x, y, z]}`` in `unit`.

    A relative ``file`` is read from the folder `base`. Positions are given in ``spec["unit"]``
    (default `unit`) and converted to `unit`.

    Raises
    ------
    ValueError
        For an unknown key, both or neither of ``file`` and ``positions``, ``names`` with
        ``positions``, a header-less file without ``names``, ``names`` of another length than
        the rows, a header other than ``name,x,y,z``, a row or position that is not three finite
        numbers, a duplicate name, or a unit that is not one of
        :data:`~cardiac_geometries.metadata.UNITS`.
    """
    unknown = sorted(set(spec) - set(ELECTRODE_KEYS))
    if unknown:
        raise ValueError(
            f"Unknown keys in [electrodes]: {', '.join(map(repr, unknown))}. "
            f"It has {', '.join(ELECTRODE_KEYS)}."
        )
    if ("file" in spec) == ("positions" in spec):
        raise ValueError("[electrodes] needs exactly one of file and positions")
    if "names" in spec and "positions" in spec:
        raise ValueError("[electrodes] gives names with positions, which carry their own names")
    source_unit = spec.get("unit", unit)
    for u in (source_unit, unit):
        if u not in UNITS:
            raise ValueError(f"The electrodes' unit {u!r} is not one of {', '.join(UNITS)}")

    if "positions" in spec:
        positions = spec["positions"]
        if not isinstance(positions, Mapping):
            raise ValueError(f"positions must be a table of name = [x, y, z], got {positions!r}")
        points = _collect(positions.items(), "positions")
    else:
        path = Path(spec["file"])
        if not path.is_absolute():
            path = Path(base) / path
        if not path.exists():
            raise ValueError(f"The electrodes file {path} does not exist")
        points = _read_csv(path, spec.get("names"))

    if source_unit == unit:
        return points
    factor = UNIT_TO_CM[source_unit] / UNIT_TO_CM[unit]
    return {name: [v * factor for v in point] for name, point in points.items()}
