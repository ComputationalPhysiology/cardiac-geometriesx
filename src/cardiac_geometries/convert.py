"""Convert an existing geometry into one file of format 1, through a mapping (``geox convert``)."""

import json
import tomllib
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import io4dolfinx

from . import __version__, utils
from .check import check, has_errors
from .geometry import Geometry, infer_io_backend
from .metadata import UNITS

MAPPING_KEYS = ("unit", "facets", "cells", "fields", "info")
FIELD_KEYS = ("file", "name", "element", "unit", "values", "description")


def load_mapping(path: Path) -> dict[str, Any]:
    """Read a mapping from the TOML file `path`. The tags of ``[cells]`` become integers."""
    with open(path, "rb") as f:
        return _validate(tomllib.load(f))


def _validate(mapping: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(mapping) - set(MAPPING_KEYS))
    if unknown:
        raise ValueError(
            f"Unknown keys in the mapping: {', '.join(map(repr, unknown))}. "
            f"A mapping has {', '.join(MAPPING_KEYS)}."
        )
    result = dict(mapping)
    try:
        result["cells"] = {int(tag): str(name) for tag, name in mapping.get("cells", {}).items()}
    except ValueError as e:
        raise ValueError(f"A tag in [cells] is not an integer: {e}") from e
    for name, field in mapping.get("fields", {}).items():
        unknown = sorted(set(field) - set(FIELD_KEYS))
        if unknown:
            raise ValueError(f"Unknown keys in [fields.{name}]: {', '.join(map(repr, unknown))}")
        missing = [k for k in ("file", "name", "element") if k not in field]
        if missing:
            raise ValueError(f"[fields.{name}] lacks {', '.join(missing)}")
    return result


def recorded_sizes(path: Path, name: str, backend: str) -> tuple[int, int] | None:
    """The number of values and of cells that the io4dolfinx file `path` records for the
    function `name`, or None if the layout of this backend is not known.

    adios2 records the global shapes of the variables ``<name>_values`` and ``<name>_XDofmap``
    (the cells plus one), h5py the datasets ``mesh/functions/<name>/<time>/array`` and
    ``dofmap_offsets`` (again the cells plus one).
    """
    if backend == "adios2":
        import adios2

        with adios2.FileReader(str(path)) as reader:
            variables = reader.available_variables()
            try:
                values = int(variables[f"{name}_values"]["Shape"])
                cells = int(variables[f"{name}_XDofmap"]["Shape"]) - 1
            except KeyError:
                raise KeyError(name) from None
        return values, cells
    if backend == "h5py":
        import h5py

        with h5py.File(path, "r") as f:
            group = f.get(f"mesh/functions/{name}")
            if group is None:
                raise KeyError(name)
            times = [k for k in group if k != "dofmap" and k != "dofmap_offsets"]
            if not times:
                return None
            return int(group[times[0]]["array"].shape[0]), int(group["dofmap_offsets"].shape[0]) - 1
    return None


def read_field(
    path: Path, mesh: dolfinx.mesh.Mesh, name: str, source_name: str, element: str
) -> dolfinx.fem.Function:
    """Read the field `source_name` of the io4dolfinx file `path` as `name` on `element`.

    Raises ValueError, naming `name`, if the file does not hold the field, or holds one of
    another size than the mesh and the element: the number of values and of cells are compared
    before anything is read."""
    where = f"field {name!r} ({source_name!r} in {path})"
    V = utils.space_from_string(element, mesh, dim=1)
    backend = infer_io_backend(path)
    try:
        sizes = recorded_sizes(path, source_name, backend)
    except KeyError:
        raise ValueError(f"The {where} is not in the file") from None
    if sizes is not None:
        values, cells = sizes
        expected_values = V.dofmap.index_map.size_global * V.dofmap.index_map_bs
        expected_cells = mesh.topology.index_map(mesh.topology.dim).size_global
        if (values, cells) != (expected_values, expected_cells):
            raise ValueError(
                f"The {where} does not belong to this mesh: the file holds {values} values on "
                f"{cells} cells, and {element} on the mesh needs {expected_values} values on "
                f"{expected_cells} cells"
            )
    u = dolfinx.fem.Function(V, name=name)
    try:
        io4dolfinx.read_function(u=u, filename=path, name=source_name, backend=backend)
    except Exception as e:
        raise ValueError(f"The {where} could not be read: {type(e).__name__}: {e}") from e
    return u


def convert(
    source: Path,
    out: Path,
    mapping: Path | Mapping[str, Any],
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> Geometry:
    """Convert the geometry `source`, a file of any format or an old folder, into the file `out`
    of format 1, through `mapping` (a TOML file or the dict it reads as).

    The result is checked before anything is written; any error raises ValueError.
    """
    if comm.size > 1:
        raise RuntimeError("convert runs on one rank; run it without mpirun")
    source, out = Path(source), Path(out)
    if isinstance(mapping, Mapping):
        spec, mapping_name = _validate(mapping), "inline"
    else:
        spec, mapping_name = load_mapping(Path(mapping)), Path(mapping).name

    if source.is_dir():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            geo = Geometry.from_folder(comm, source)
        folder = source
        info_file = source / "info.json"
        # from_folder reads the geometry file, which holds no info of the folder's own
        folder_info = json.loads(info_file.read_text()) if info_file.exists() else {}
        source_info = {**folder_info, **geo.info}
    else:
        geo = Geometry.from_file(comm, source)
        folder = source.parent
        source_info = dict(geo.info)

    unit = spec.get("unit")
    if unit is not None and unit not in UNITS:
        raise ValueError(f"The mapping's unit {unit!r} is not one of {', '.join(UNITS)}")
    if geo.unit is not None and unit is not None and geo.unit != unit:
        raise ValueError(
            f"The mapping's unit {unit!r} disagrees with the source's unit {geo.unit!r}"
        )
    unit = unit or geo.unit
    if unit is None:
        raise ValueError(
            f"The source records no unit, so the mapping must give one: unit = {' | '.join(UNITS)}"
        )

    markers = {name: (int(tag), int(dim)) for name, (tag, dim) in geo.markers.items()}
    facets = spec.get("facets", {})
    for old in facets:
        if old not in markers or markers[old][1] != 2:
            known = sorted(n for n, (_, d) in markers.items() if d == 2)
            raise ValueError(
                f"[facets] renames {old!r}, which is not a facet marker of the source "
                f"(its facet markers are {', '.join(known) or 'none'})"
            )
    markers = {facets.get(name, name): (tag, dim) for name, (tag, dim) in markers.items()}
    if "cells" in spec and spec["cells"]:
        markers = {n: td for n, td in markers.items() if td[1] != 3}
        markers.update({name: (tag, 3) for tag, name in spec["cells"].items()})

    additional_data: dict[str, Any] = dict(geo.additional_data)
    additional_data_info: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in geo.additional_data_info.items()
    }
    for name, field in spec.get("fields", {}).items():
        additional_data[name] = read_field(
            folder / field["file"], geo.mesh, name, field["name"], field["element"]
        )
        additional_data_info[name] = {
            k: field[k] for k in ("unit", "values", "description") if k in field
        }

    info = {
        "mesh_type": "converted",
        "source": str(source),
        "mapping": mapping_name,
        "source_info": source_info,
        "cardiac_geometry_version": __version__,
        **spec.get("info", {}),
    }
    result = Geometry(
        mesh=geo.mesh,
        markers=markers,
        cfun=geo.cfun,
        ffun=geo.ffun,
        efun=geo.efun,
        vfun=geo.vfun,
        f0=geo.f0,
        s0=geo.s0,
        n0=geo.n0,
        info=info,
        additional_data=additional_data,
        additional_data_info=additional_data_info,
        unit=unit,
    )
    problems = check(result)
    if has_errors(problems):
        listing = "\n".join(str(p) for p in problems)
        raise ValueError(f"The converted geometry does not conform to the standard:\n{listing}")
    result.save(out)
    return result
