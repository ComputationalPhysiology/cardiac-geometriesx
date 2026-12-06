"""Geometry recipes: a TOML file describing how one geometry file is built (``geox build``).

A recipe has exactly one of ``[generator]`` (one of :data:`GENERATORS`, with its options as
keys) and ``[source]`` (an existing geometry file), and any of the steps ``[rotate]``,
``[refine]``, ``[fibres]`` and ``[celltype]``. The steps run in the order of
:data:`STEP_ORDER`, whatever their order in the file, so the fibres and cell types are computed
on the refined mesh. Relative paths are read from the recipe's folder.

:func:`build` calls the same file functions as the single commands (:mod:`.steps`), through
files in a work folder beside the result, so a built file equals the one the commands give by
hand, dataset for dataset. The built file records the resolved recipe (:func:`resolve`: every
default filled in, the angles inlined) in ``info["recipe"]``, and the sha256 of every file it
read in ``info["inputs"]`` (the path as written to its hex digest). :func:`up_to_date` compares
those with the recipe now.
"""

import copy
import hashlib
import inspect
import logging
import math
import os
import pickle
import shutil
import tempfile
import tomllib
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

from mpi4py import MPI

import dolfinx

from . import mesh
from .fibers import check_fiber_space
from .fibers.angles import load_ldrb_angles, resolve_ldrb_angles
from .geometry import (
    IO_BACKEND_SUFFIXES,
    Geometry,
    find_geometry_file,
    geometry_path,
    infer_io_backend,
)
from .metadata import FORMAT, read_metadata, write_metadata
from .standard import CELLTYPE_SPACES
from .steps import celltype_file, fibres_file, read_for_update, refine_file, rotate_file

logger = logging.getLogger(__name__)

#: The tables of a recipe.
RECIPE_TABLES: tuple[str, ...] = ("generator", "source", "rotate", "refine", "fibres", "celltype")
#: The order the steps run in, whatever their order in the file.
STEP_ORDER: tuple[str, ...] = ("rotate", "refine", "fibres", "celltype")
#: The generators a recipe's ``[generator]`` names by its ``type``.
GENERATORS: dict[str, Callable[..., Geometry]] = {
    "ukb": mesh.ukb,
    "biv_ellipsoid": mesh.biv_ellipsoid,
    "lv_ellipsoid": mesh.lv_ellipsoid,
    "lv_ellipsoid_2D": mesh.lv_ellipsoid_2D,
    "slab": mesh.slab,
    "cylinder": mesh.cylinder,
    "cylinder_elliptical": mesh.cylinder_elliptical,
    "cylinder_racetrack": mesh.cylinder_racetrack,
    "cylinder_D_shaped": mesh.cylinder_D_shaped,
    "from_volume": mesh.from_volume,
}
#: The fibre options of a generator, which a ``[fibres]`` table replaces.
GENERATOR_FIBRE_KEYS: tuple[str, ...] = (
    "create_fibers",
    "fiber_angle_endo",
    "fiber_angle_epi",
    "fiber_space",
    "fiber_method",
    "fiber_angles",
)
#: The parameters of a generator that :func:`build` sets, which a recipe does not give.
BUILD_KEYS: tuple[str, ...] = ("outdir", "comm", "io_backend", "verbose", "reuse_mesh")
#: Parameters that a TOML file cannot give: ``rule`` is a Python callable, and ``rule_data``
#: names the arrays it reads. A recipe labels a volume's facets with ``surfaces``.
NOT_IN_RECIPES: dict[str, tuple[str, ...]] = {"from_volume": ("rule", "rule_data")}
#: Keys of ``[generator]`` that are not parameters of the generator: ``from_volume``'s ``data``
#: is a TOML file read with :func:`~cardiac_geometries.convert.load_volume_data`.
EXTRA_KEYS: dict[str, tuple[str, ...]] = {"from_volume": ("data",)}
#: Keys that a generator needs although its function has a default.
REQUIRED_KEYS: dict[str, tuple[str, ...]] = {"from_volume": ("surfaces",)}
#: Keys of ``[generator]`` that are paths, read from the recipe's folder and hashed.
PATH_KEYS: dict[str, tuple[str, ...]] = {"from_volume": ("volume", "data"), "ukb": ("burns_path",)}
#: Keys of ``[generator]`` that are tables of paths (name to path), read and hashed alike.
PATH_TABLE_KEYS: dict[str, tuple[str, ...]] = {"from_volume": ("surfaces",)}
#: The keyword arguments of ``from_volume`` that its ``data`` file gives.
DATA_FILE_KEYS: tuple[str, ...] = ("cell_tags", "cell_names", "fibers", "fields")
#: Keys of a generator, beside :data:`GENERATOR_FIBRE_KEYS`, that give its fibres (here read
#: from its input), which a ``[fibres]`` table replaces too. ``from_volume``'s ``data`` file
#: may give ``fibers`` as well, which :func:`resolve` refuses beside ``[fibres]``.
GENERATOR_FIBRE_DATA_KEYS: dict[str, tuple[str, ...]] = {"from_volume": ("fibers",)}

#: The keys of each table but ``[generator]``.
TABLE_KEYS: dict[str, tuple[str, ...]] = {
    "source": ("file",),
    "rotate": ("target_normal", "base_marker"),
    "refine": ("levels", "drop"),
    "fibres": ("method", "space", "angles"),
    "celltype": ("endo", "epi", "space"),
}
#: The keys each table needs.
TABLE_REQUIRED: dict[str, tuple[str, ...]] = {
    "source": ("file",),
    "rotate": ("target_normal",),
    "refine": ("levels",),
}


class Resolved(NamedTuple):
    """A recipe with every default filled in (``recipe``), and the sha256 of each file it reads,
    keyed by the path as written (``inputs``)."""

    recipe: dict[str, Any]
    inputs: dict[str, str]


T = TypeVar("T")

#: The defaults that a resolved recipe leaves out: None (TOML has no null), and none at all.
_NO_DEFAULT = (None, inspect.Parameter.empty)


def _on_rank0(comm: MPI.Comm, fn: Callable[[], T]) -> T:
    """``fn()`` on rank 0, its result sent to every rank. If it raises, every rank raises."""
    result: T | None = None
    error: BaseException | None = None
    if comm.rank == 0:
        try:
            result = fn()
        except Exception as e:
            try:
                pickle.dumps(e)
                error = e
            except Exception:
                error = RuntimeError(f"{type(e).__name__}: {e}")
    error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    return comm.bcast(result, root=0)  # type: ignore[return-value]


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _refuse_unknown(
    entries: Mapping[str, Any], allowed: tuple[str, ...], where: str, what: str | None = None
) -> None:
    """Refuse a key of the table `where` that is not in `allowed`, naming it and them."""
    unknown = [key for key in entries if key not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown key {unknown[0]!r} in {where}; {what or where} has {', '.join(allowed)}"
        )


def generator_keys(name: str) -> tuple[str, ...]:
    """The keys of ``[generator]`` (besides ``type``) for the generator `name`: the parameters
    of its function, but those :func:`build` sets and those TOML cannot give, and its
    :data:`EXTRA_KEYS`."""
    parameters = inspect.signature(GENERATORS[name]).parameters
    skipped = (*BUILD_KEYS, *NOT_IN_RECIPES.get(name, ()))
    return (*(k for k in parameters if k not in skipped), *EXTRA_KEYS.get(name, ()))


def _without_none(annotation: Any) -> Any:
    """``X`` for ``X | None`` (TOML cannot write None); any other annotation as it is."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return args[0] if len(args) == 1 else Any
    return annotation


def _kind(annotation: Any) -> tuple[str, Any] | None:
    """``(kind, item)`` of the value an annotation asks for: ``"bool"``, ``"int"``,
    ``"float"`` or ``"str"`` (item None), ``"array"`` (item: the annotation of each item) or
    ``"table"`` (item: the annotation of each value); None for a kind not checked."""
    annotation = _without_none(annotation)
    for simple in (bool, int, float, str):
        if annotation is simple:
            return simple.__name__, None
    origin = typing.get_origin(annotation) or annotation
    args = typing.get_args(annotation)
    if origin in (list, tuple, Sequence):
        return "array", args[0] if args else Any
    if origin in (dict, Mapping):
        return "table", args[1] if len(args) == 2 else Any
    return None


def _describe(annotation: Any) -> str:
    """The kind `annotation` asks for (:func:`_kind`, which must not be None), in words."""
    name, item = _kind(annotation) or ("", None)
    simple = {"bool": "true or false", "int": "an integer", "float": "a number", "str": "a string"}
    if name in simple:
        return simple[name]
    noun, part = ("an array", "items") if name == "array" else ("a table", "values")
    if _kind(item) is None:
        return noun
    return f"{noun} whose {part} are each {_describe(item)}"


def _is_of_kind(value: Any, annotation: Any) -> bool:
    """Whether the TOML value `value` is of the kind `annotation` asks for (:func:`_kind`): an
    integer is a number, a boolean is neither an integer nor a number."""
    kind = _kind(annotation)
    if kind is None:
        return True
    name, item = kind
    if name == "bool":
        return isinstance(value, bool)
    if name == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "float":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if name == "str":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list) and all(_is_of_kind(v, item) for v in value)
    return isinstance(value, Mapping) and all(_is_of_kind(v, item) for v in value.values())


def _check_generator_values(generator: Mapping[str, Any], name: str, where: str) -> None:
    """Refuse a value of `generator` whose kind differs from its parameter's: the parameter's
    annotation, else its default's type. The keys checked on their own (``ghost_mode``, the
    paths and ``fiber_angles``) are left to those checks."""
    function = GENERATORS[name]
    hints = typing.get_type_hints(function)
    parameters = inspect.signature(function).parameters
    special = (
        "type",
        "ghost_mode",
        "fiber_angles",
        *PATH_KEYS.get(name, ()),
        *PATH_TABLE_KEYS.get(name, ()),
    )
    for key, value in generator.items():
        if key in special or key not in parameters:
            continue
        annotation = hints.get(key)
        if annotation is None and parameters[key].default not in _NO_DEFAULT:
            annotation = type(parameters[key].default)
        if not _is_of_kind(value, annotation):
            raise ValueError(f"{key} in {where} is {_describe(annotation)}, not {value!r}")


def _check_generator(generator: Mapping[str, Any], has_fibres: bool) -> None:
    if "type" not in generator:
        raise ValueError(f"[generator] needs type, one of {', '.join(GENERATORS)}")
    name = generator["type"]
    if not isinstance(name, str) or name not in GENERATORS:
        raise ValueError(f"Unknown generator {name!r}; the generators are {', '.join(GENERATORS)}")
    where = f"[generator] of type {name!r}"
    _refuse_unknown(generator, ("type", *generator_keys(name)), "[generator]", where)
    parameters = inspect.signature(GENERATORS[name]).parameters
    required = [
        k
        for k, p in parameters.items()
        if p.default is inspect.Parameter.empty and k not in BUILD_KEYS
    ]
    for key in (*required, *REQUIRED_KEYS.get(name, ())):
        if key not in generator:
            raise ValueError(f"{where} needs {key}")
    if has_fibres:
        for key in (*GENERATOR_FIBRE_KEYS, *GENERATOR_FIBRE_DATA_KEYS.get(name, ())):
            if key in generator and not (key == "create_fibers" and generator[key] is False):
                raise ValueError(
                    f"[fibres] replaces the generator's fibre options, so {where} cannot also "
                    f"give {key} (only create_fibers = false)"
                )
    _check_generator_values(generator, name, where)
    if "ghost_mode" in generator:
        modes = list(dolfinx.mesh.GhostMode.__members__)
        if generator["ghost_mode"] not in modes:
            raise ValueError(
                f"ghost_mode in {where} is one of {', '.join(modes)}, "
                f"not {generator['ghost_mode']!r}"
            )
    for key in PATH_KEYS.get(name, ()):
        if key in generator and not isinstance(generator[key], str):
            raise ValueError(f"{key} in {where} is a path, not {generator[key]!r}")
    for key in PATH_TABLE_KEYS.get(name, ()):
        table = generator.get(key, {})
        if not isinstance(table, Mapping) or not all(isinstance(v, str) for v in table.values()):
            raise ValueError(f"{key} in {where} is a table of name = path, not {table!r}")
    if "data" in generator:
        both = [k for k in DATA_FILE_KEYS if k in generator]
        if both:
            raise ValueError(f"{where} gives {both[0]} and data, whose file gives it too")
    if "fiber_angles" in generator:
        if not isinstance(generator["fiber_angles"], Mapping):
            raise ValueError(f"fiber_angles in {where} is a table of angles")
        resolve_ldrb_angles(generator["fiber_angles"])


def _check_steps(recipe: Mapping[str, Any]) -> None:
    for table, keys in TABLE_KEYS.items():
        if table not in recipe:
            continue
        entries = recipe[table]
        _refuse_unknown(entries, keys, f"[{table}]")
        for key in TABLE_REQUIRED.get(table, ()):
            if key not in entries:
                raise ValueError(f"[{table}] needs {key}")

    if "source" in recipe and not isinstance(recipe["source"]["file"], str):
        raise ValueError(f"file in [source] is a path, not {recipe['source']['file']!r}")
    if "rotate" in recipe:
        normal = recipe["rotate"]["target_normal"]
        if not (isinstance(normal, list) and len(normal) == 3 and all(map(_is_number, normal))):
            raise ValueError(f"target_normal in [rotate] is three numbers, not {normal!r}")
        if not isinstance(recipe["rotate"].get("base_marker", ""), str):
            raise ValueError("base_marker in [rotate] is the name of a facet marker")
    if "refine" in recipe:
        levels = recipe["refine"]["levels"]
        if not (isinstance(levels, int) and not isinstance(levels, bool) and levels >= 1):
            raise ValueError(f"levels in [refine] is an integer of at least 1, not {levels!r}")
        drop = recipe["refine"].get("drop", [])
        if not (isinstance(drop, list) and all(isinstance(name, str) for name in drop)):
            raise ValueError(f"drop in [refine] is a list of field names, not {drop!r}")
    if "fibres" in recipe:
        fibres = recipe["fibres"]
        if fibres.get("method", "ldrb") != "ldrb":
            raise ValueError(f"method in [fibres] is 'ldrb', not {fibres['method']!r}")
        check_fiber_space(fibres.get("space", "P_1"), "space in [fibres]")
        angles = fibres.get("angles", {})
        if isinstance(angles, Mapping):
            resolve_ldrb_angles(angles)
        elif not isinstance(angles, str):
            raise ValueError(
                f"angles in [fibres] is the path of an angles file or a table, not {angles!r}"
            )
    if "celltype" in recipe:
        celltype = recipe["celltype"]
        for key in ("endo", "epi"):
            if key in celltype and not _is_number(celltype[key]):
                raise ValueError(f"{key} in [celltype] is a number, not {celltype[key]!r}")
        space = celltype.get("space", "P_1")
        if not isinstance(space, str) or space not in CELLTYPE_SPACES:
            raise ValueError(
                f"space in [celltype] is one of {', '.join(CELLTYPE_SPACES)}, not {space!r}"
            )


def load_recipe(path: Path) -> dict[str, Any]:
    """Read the recipe `path` (TOML) and check its structure.

    Raises
    ------
    ValueError
        If the file is not TOML, or the recipe has not exactly one of ``[generator]`` and
        ``[source]``, an unknown table or key (named, with the allowed ones), an unknown
        generator, a generator fibre option beside ``[fibres]``, or a value of the wrong kind.
    """
    path = Path(path)
    try:
        with open(path, "rb") as f:
            recipe = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"The recipe {path} is not valid TOML: {e}") from e
    unknown = [key for key in recipe if key not in RECIPE_TABLES]
    if unknown:
        raise ValueError(
            f"Unknown table {unknown[0]!r} in the recipe {path.name}; a recipe has "
            f"{', '.join(RECIPE_TABLES)}"
        )
    for table, entries in recipe.items():
        if not isinstance(entries, Mapping):
            raise ValueError(f"[{table}] must be a table, got {entries!r}")
    if ("generator" in recipe) == ("source" in recipe):
        raise ValueError(f"A recipe has exactly one of [generator] and [source] ({path.name})")
    if "generator" in recipe:
        _check_generator(recipe["generator"], "fibres" in recipe)
    _check_steps(recipe)
    return recipe


def sha256_of(path: Path) -> str:
    """The sha256 hex digest of the file `path`'s bytes. A directory (an adios2 ``.bp``) hashes
    its files in sorted relative order, each preceded by its relative path and its size."""
    path = Path(path)
    digest = hashlib.sha256()

    def add(file: Path) -> None:
        with open(file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)

    if path.is_dir():
        files = sorted((p.relative_to(path).as_posix(), p) for p in path.rglob("*") if p.is_file())
        for relative, file in files:
            digest.update(f"{relative}\0{file.stat().st_size}\0".encode())
            add(file)
    else:
        add(path)
    return digest.hexdigest()


def source_file(path: Path) -> Path:
    """The geometry file that the ``[source]`` path `path` names: `path` itself, or the
    geometry file inside it when it is a folder (but an adios2 ``.bp`` directory).

    Raises
    ------
    ValueError
        If `path` is a folder holding no ``geometry.h5`` or ``geometry.bp``.
    """
    path = Path(path)
    if not path.is_dir() or path.suffix.lower() == ".bp":
        return path
    inside = find_geometry_file(path)
    if inside is None:
        raise ValueError(
            f"The [source] {path} is a folder with no geometry.h5 or geometry.bp. If it holds a "
            "geometry in an older layout, convert it into a file with `geox convert` first"
        )
    return inside


def _check_source_format(written: str, file: Path) -> None:
    """Refuse a ``[source]`` file that is not of format 1: no step writes into a file of format
    0 (it has no unit), and a later format is not read. Called on one rank."""
    try:
        metadata = read_metadata(file, MPI.COMM_SELF, infer_io_backend(file))
    except (OSError, RuntimeError) as e:
        raise ValueError(f"The [source] {written} is not a geometry file: {e}") from e
    found = 0 if metadata is None else metadata.get("format")
    if found == 0:
        raise ValueError(
            f"The [source] {written} is a geometry file of format 0: convert it into format "
            f"{FORMAT} with `geox convert` first, and build from the result"
        )
    if found != FORMAT:
        raise ValueError(
            f"The [source] {written} is a geometry file of format {found}, and this version of "
            f"cardiac-geometriesx builds from format {FORMAT}"
        )


def _resolve_generator(
    generator: Mapping[str, Any], has_fibres: bool, read: Callable[[str], Path]
) -> dict[str, Any]:
    name = generator["type"]
    parameters = inspect.signature(GENERATORS[name]).parameters
    resolved: dict[str, Any] = {"type": name}
    for key in generator_keys(name):
        if has_fibres and key == "create_fibers":
            value: Any = False
        elif has_fibres and key in GENERATOR_FIBRE_KEYS:
            continue
        elif key in generator:
            value = copy.deepcopy(generator[key])
        elif key in parameters and parameters[key].default not in _NO_DEFAULT:
            value = parameters[key].default
            value = value.name if isinstance(value, dolfinx.mesh.GhostMode) else value
        else:
            continue
        if key == "fiber_angles":
            value = resolve_ldrb_angles(value)
        resolved[key] = value
    files = {key: read(resolved[key]) for key in PATH_KEYS.get(name, ()) if key in resolved}
    for key in PATH_TABLE_KEYS.get(name, ()):
        for path in resolved.get(key, {}).values():
            read(path)
    if has_fibres and "data" in files:
        from .convert import load_volume_data

        if "fibers" in load_volume_data(files["data"]):
            raise ValueError(
                f"[fibres] replaces the generator's fibre options, so the data file "
                f"{resolved['data']} of [generator] of type {name!r} cannot also give [fibers]"
            )
    return resolved


def _resolve(path: Path) -> Resolved:
    raw = load_recipe(path)
    folder = path.parent
    inputs: dict[str, str] = {}

    def read(written: str, geometry: bool = False) -> Path:
        file = folder / written
        if not file.exists():
            raise FileNotFoundError(
                f"The recipe {path.name} reads {written}, and {file} is missing"
            )
        if geometry:
            file = source_file(file)
        inputs[written] = sha256_of(file)
        return file

    recipe: dict[str, Any] = {}
    if "generator" in raw:
        recipe["generator"] = _resolve_generator(raw["generator"], "fibres" in raw, read)
    source: Path | None = None
    if "source" in raw:
        source = read(raw["source"]["file"], geometry=True)
        recipe["source"] = {"file": raw["source"]["file"]}
    if "rotate" in raw:
        recipe["rotate"] = {
            "target_normal": [float(x) for x in raw["rotate"]["target_normal"]],
            "base_marker": raw["rotate"].get("base_marker", "BASE"),
        }
    if "refine" in raw:
        recipe["refine"] = {
            "levels": raw["refine"]["levels"],
            "drop": list(raw["refine"].get("drop", [])),
        }
    if "fibres" in raw:
        angles = raw["fibres"].get("angles")
        if isinstance(angles, str):
            read(angles)
            try:
                resolved_angles = load_ldrb_angles(folder / angles)
            except ValueError as e:
                raise ValueError(f"The angles file {angles}: {e}") from e
        else:
            resolved_angles = resolve_ldrb_angles(angles)
        recipe["fibres"] = {
            "method": raw["fibres"].get("method", "ldrb"),
            "space": raw["fibres"].get("space", "P_1"),
            "angles": resolved_angles,
        }
    if "celltype" in raw:
        recipe["celltype"] = {
            "endo": float(raw["celltype"].get("endo", 0.3)),
            "epi": float(raw["celltype"].get("epi", 0.3)),
            "space": raw["celltype"].get("space", "P_1"),
        }
    if source is not None:
        # once every input is known to exist, so that a missing one is named first
        _check_source_format(raw["source"]["file"], source)
    return Resolved(recipe=recipe, inputs=inputs)


def resolve(recipe: Path | str, comm: MPI.Comm = MPI.COMM_WORLD) -> Resolved:
    """The recipe in the file `recipe` with every default filled in, and the sha256 of each file
    it reads.

    - A default that is None is left out, since TOML has no null; an enum is recorded by its
      name (``ghost_mode = "none"``).
    - Paths are recorded as written, and ``inputs`` is keyed by them. A ``[source]`` that is
      a folder is read, and hashed, through the geometry file inside it (:func:`source_file`).
    - The ``[fibres]`` angles are inlined as fenicsx-ldrb's twelve (from the angles file, the
      table, or ldrb's defaults). With ``[fibres]``, the generator records
      ``create_fibers = false`` and none of its other fibre options.

    Read on rank 0 and sent to every rank.

    Raises
    ------
    ValueError
        If the recipe is malformed (:func:`load_recipe`), or its ``[source]`` is a folder
        holding no geometry file, or a file that is not a geometry file of format 1 (convert a
        file of format 0 with ``geox convert`` first).
    FileNotFoundError
        If a file it reads is missing, naming it.
    """
    path = Path(recipe).absolute()
    return _on_rank0(comm, lambda: _resolve(path))


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _copy(src: Path, dst: Path) -> None:
    try:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)
    except OSError as e:
        raise RuntimeError(f"Could not copy {src} to {dst}: {e}") from e


def _copy_geometry(src: Path, dst: Path, comm: MPI.Comm) -> None:
    """Copy the geometry file `src` to `dst`: its bytes, or, when the suffix of `dst` picks
    another backend, the geometry read and saved again. Either way `src` is of format 1."""
    if infer_io_backend(src) == infer_io_backend(dst):
        metadata = read_metadata(src, comm, infer_io_backend(src))
        if metadata is None or metadata.get("format") != FORMAT:
            read_for_update(src, comm)  # raises, naming the format
        _on_rank0(comm, lambda: _copy(src, dst))
    else:
        read_for_update(src, comm).save(dst)


def _refuse_out(recipe_path: Path, resolved: Resolved, out: Path) -> None:
    """Refuse an OUT that would replace the recipe or a file it reads, or that is a folder."""
    target = out.resolve()
    if target == recipe_path.resolve():
        raise ValueError(f"OUT {out} is the recipe itself: write the geometry under another name")
    source = resolved.recipe.get("source", {}).get("file")
    for written in resolved.inputs:
        read = recipe_path.parent / written
        if written == source:
            read = source_file(read)
        if read.resolve() == target:
            raise ValueError(
                f"OUT {out} is the recipe's input {written}, which building would replace: "
                "write the result under another name"
            )
    if out.is_dir() and out.suffix.lower() != ".bp":
        raise ValueError(f"OUT {out} is a folder; give the geometry file to write")


def _generator_kwargs(generator: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    from .convert import load_volume_data
    from .input_tables import tag_map

    name = generator["type"]
    kwargs = {k: copy.deepcopy(v) for k, v in generator.items() if k != "type"}
    if "ghost_mode" in kwargs:
        kwargs["ghost_mode"] = dolfinx.mesh.GhostMode[kwargs["ghost_mode"]]
    for key in PATH_KEYS.get(name, ()):
        if key in kwargs:
            kwargs[key] = folder / kwargs[key]
    for key in PATH_TABLE_KEYS.get(name, ()):
        if key in kwargs:
            kwargs[key] = {n: folder / p for n, p in kwargs[key].items()}
    if "cell_names" in kwargs:
        kwargs["cell_names"] = tag_map(kwargs["cell_names"], "cell_names in [generator]")
    if "data" in kwargs:
        kwargs.update(load_volume_data(kwargs.pop("data")))
    parameters = inspect.signature(GENERATORS[name]).parameters
    for key in ("verbose", "reuse_mesh"):
        if key in parameters:
            kwargs[key] = False
    return kwargs


def _run_steps(
    recipe: Mapping[str, Any], folder: Path, work: Path, backend: str, comm: MPI.Comm
) -> Path:
    """Run the generator (or take the source) and each step of the recipe, every one writing a
    new file in `work`. The path of the last file."""
    suffix = IO_BACKEND_SUFFIXES[backend]
    if "generator" in recipe:
        generator = recipe["generator"]
        outdir = work / "generator"
        _on_rank0(comm, lambda: outdir.mkdir())
        _log(comm, f"generator: {generator['type']}")
        GENERATORS[generator["type"]](
            outdir=outdir, comm=comm, io_backend=backend, **_generator_kwargs(generator, folder)
        )
        current = geometry_path(outdir, backend)
    else:
        current = source_file(folder / recipe["source"]["file"])

    def copy_of(step: str) -> Path:
        dst = work / f"{step}{suffix}"
        _copy_geometry(current, dst, comm)
        return dst

    for step in STEP_ORDER:
        if step not in recipe:
            continue
        options = recipe[step]
        _log(comm, f"{step}: {options}")
        if step == "rotate":
            dst = work / f"rotate{suffix}"
            rotate_file(
                current,
                dst,
                target_normal=options["target_normal"],
                base_marker=options["base_marker"],
                comm=comm,
            )
        elif step == "refine":
            dst = work / f"refine{suffix}"
            refine_file(current, dst, levels=options["levels"], drop=options["drop"], comm=comm)
        elif step == "fibres":
            dst = copy_of(step)
            fibres_file(dst, angles=options["angles"], space=options["space"], comm=comm)
        else:
            dst = copy_of(step)
            celltype_file(
                dst, endo=options["endo"], epi=options["epi"], space=options["space"], comm=comm
            )
        current = dst
    return current


def _log(comm: MPI.Comm, message: str) -> None:
    if comm.rank == 0:
        logger.info(message)


def build(recipe: Path | str, out: Path | str, comm: MPI.Comm = MPI.COMM_WORLD) -> Geometry:
    """Build the geometry file `out` from the recipe `recipe`, and read it back.

    The generator (or the source) and the steps run in :data:`STEP_ORDER` through files in a
    work folder beside `out`, ``.<stem of out>-build-<random>``, made by rank 0 and removed
    afterwards, on failure too; the intermediate files use `out`'s backend, and a step never
    writes to the source. The last file is copied to `out`, and only its metadata is rewritten,
    with ``info["recipe"]`` and ``info["inputs"]`` (:func:`resolve`). `out` is only replaced
    once the build succeeded.

    Raises
    ------
    ValueError
        If the recipe is malformed, `out` is the recipe, one of its inputs (its ``[source]``,
        say) or a folder, all before anything is written, or a step refuses the geometry.
    FileNotFoundError
        If a file the recipe reads is missing.
    RuntimeError
        If a file cannot be copied or moved.
    """
    recipe_path = Path(recipe).absolute()
    out = Path(out).absolute()
    resolved = resolve(recipe_path, comm)
    _refuse_out(recipe_path, resolved, out)
    backend = infer_io_backend(out)

    def make_work() -> Path:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            return Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.stem}-build-"))
        except OSError as e:
            raise RuntimeError(f"Could not make a work folder beside {out}: {e}") from e

    work = _on_rank0(comm, make_work)
    try:
        current = _run_steps(resolved.recipe, recipe_path.parent, work, backend, comm)
        final = work / f"out{IO_BACKEND_SUFFIXES[backend]}"
        _copy_geometry(current, final, comm)
        metadata = read_metadata(final, comm, backend)
        if metadata is None:  # _copy_geometry copies format 1 only
            raise ValueError(f"{current} holds no metadata")
        info = dict(metadata.get("info") or {})
        info["recipe"] = resolved.recipe
        info["inputs"] = resolved.inputs
        write_metadata(final, comm, {**metadata, "info": info}, backend)
        comm.barrier()

        def replace() -> None:
            try:
                if out.is_dir() and not out.is_symlink():
                    # an adios2 OUT is a folder, which os.replace cannot replace; a plain file
                    # is replaced in one move, so a failed move leaves the previous OUT
                    _remove(out)
                os.replace(final, out)
            except OSError as e:
                raise RuntimeError(f"Could not move the built geometry to {out}: {e}") from e

        _on_rank0(comm, replace)
    finally:
        comm.barrier()
        if comm.rank == 0:
            shutil.rmtree(work, ignore_errors=True)
        comm.barrier()
    _log(comm, f"Built {out} from {recipe_path}")
    return Geometry.from_file(comm, out)


def up_to_date(recipe: Path | str, out: Path | str, comm: MPI.Comm = MPI.COMM_WORLD) -> bool:
    """Whether the geometry file `out` was built from `recipe` as it is now: False when `out`
    is missing, records no recipe, or its ``info["recipe"]`` or ``info["inputs"]`` differ from
    :func:`resolve` of `recipe` (so a changed input file counts).

    Raises what :func:`resolve` raises for the recipe.
    """
    resolved = resolve(recipe, comm)
    out = Path(out)
    if not _on_rank0(comm, out.exists):
        return False
    metadata = read_metadata(out, comm, infer_io_backend(out))
    info = (metadata or {}).get("info") or {}
    if "recipe" not in info:
        return False
    return info["recipe"] == resolved.recipe and info.get("inputs") == resolved.inputs
