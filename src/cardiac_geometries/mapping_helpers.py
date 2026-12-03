"""What `convert`'s mapping files and `from_volume`'s data files share: the keys of a field and
the reading of tables of tags. (Its own module, since `mesh` and `convert` import each other's
package.)"""

from collections.abc import Mapping
from typing import Any

#: What a field says about itself; a field needs at least one of them.
FIELD_INFO_KEYS = ("unit", "values", "description")
FIELD_KEYS = ("file", "name", "element", *FIELD_INFO_KEYS)
DATA_FIELD_KEYS = ("array", *FIELD_INFO_KEYS)


def tag_map(cells: Any, table: str = "[cells]") -> dict[int, str]:
    """``{tag: name}`` from a TOML table whose keys are strings; a tag that is not an integer
    raises ValueError naming `table`."""
    if not isinstance(cells, Mapping):
        raise ValueError(f"{table} must be a table of tag = name, got {cells!r}")
    try:
        return {int(tag): str(name) for tag, name in cells.items()}
    except ValueError as e:
        raise ValueError(f"A tag in {table} is not an integer: {e}") from e


def check_field_keys(name: str, field: Any, allowed: tuple[str, ...], table: str) -> None:
    """Refuse a field entry that is not a table, or has a key outside `allowed`."""
    if not isinstance(field, Mapping):
        raise ValueError(f"[{table}.{name}] must be a table, got {field!r}")
    unknown = sorted(set(field) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown keys in [{table}.{name}]: {', '.join(map(repr, unknown))}")
