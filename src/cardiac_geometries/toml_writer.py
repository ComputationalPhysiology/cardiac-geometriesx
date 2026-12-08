"""A small TOML writer for the documents this package records (a recipe, say), which the
standard library's :mod:`tomllib` reads back unchanged.

It writes tables, strings, booleans, integers, floats (``inf`` and ``nan`` too) and arrays of
them, with a table inside an array written inline. It does not write dates or times, and None,
which TOML has no value for, is refused.
"""

import json
import math
import re
from collections.abc import Mapping
from typing import Any

_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def dumps(document: Mapping[str, Any]) -> str:
    """`document` as TOML text, such that ``tomllib.loads(dumps(document)) == document``.

    Raises
    ------
    TypeError
        If a value is of a type TOML cannot hold (None, say), or a key is not a string.
    """
    lines: list[str] = []
    _table(document, (), lines)
    return "\n".join(lines) + "\n" if lines else ""


def _table(table: Mapping[str, Any], path: tuple[str, ...], lines: list[str]) -> None:
    subtables = {k: v for k, v in table.items() if isinstance(v, Mapping)}
    values = {k: v for k, v in table.items() if not isinstance(v, Mapping)}
    if path and (values or not subtables):
        if lines:
            lines.append("")
        lines.append(f"[{'.'.join(_key(k) for k in path)}]")
    for key, value in values.items():
        lines.append(f"{_key(key)} = {_value(value)}")
    for key, value in subtables.items():
        _table(value, (*path, key), lines)


def _key(key: Any) -> str:
    if not isinstance(key, str):
        raise TypeError(f"A TOML key is a string, not {key!r}")
    return key if _BARE_KEY.fullmatch(key) else _string(key)


def _string(text: str) -> str:
    # JSON's escapes are TOML's, but TOML does not allow a raw DEL in a basic string
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return _string(value)
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{_key(k)} = {_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    raise TypeError(f"TOML cannot hold {value!r} (of type {type(value).__name__})")
