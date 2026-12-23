"""Geometry recipes and ``geox build``: a built file equals the one the commands give by hand,
records its resolved recipe and the hash of each file it read, and a failed or refused build
leaves nothing behind."""

import enum
import hashlib
import inspect
import os
import shutil
from pathlib import Path

from mpi4py import MPI

import pytest
from click.testing import CliRunner
from conftest import assert_same_geometry_files

from cardiac_geometries import mesh as cgmesh
from cardiac_geometries.cli import app
from cardiac_geometries.fibers.angles import LDRB_ANGLE_KEYS, resolve_ldrb_angles
from cardiac_geometries.geometry import Geometry
from cardiac_geometries.recipe import (
    GENERATOR_FIBER_KEYS,
    GENERATORS,
    RECIPE_TABLES,
    STEP_ORDER,
    build,
    load_recipe,
    resolve,
    sha256_of,
    up_to_date,
)

try:
    import ldrb  # noqa: F401

    HAS_LDRB = True
except ImportError:
    HAS_LDRB = False

try:
    import ukb.cli  # noqa: F401

    HAS_UKB = True
except ImportError:
    HAS_UKB = False

comm = MPI.COMM_WORLD
needs_ldrb = pytest.mark.skipif(not HAS_LDRB, reason="fenicsx-ldrb is not installed")

#: The spec's ldrb.toml.
ANGLES = """\
alpha_endo_lv = 60.0
alpha_epi_lv = -60.0
alpha_endo_rv = 90.0
alpha_epi_rv = -25.0
beta_endo_lv = -20.0
beta_epi_lv = 20.0
beta_endo_rv = 0.0
beta_epi_rv = 20.0
"""

MECHANICS = """\
[generator]
type = "biv_ellipsoid"
char_length = 0.5

[rotate]
target_normal = [1, 0, 0]

[fibers]
space = "Quadrature_2"
angles = "ldrb.toml"
"""

EP_TABLES = {
    "source": '[source]\nfile = "biv.h5"\n',
    "refine": "[refine]\nlevels = 1\n",
    "fibers": '[fibers]\nspace = "DG_0"\nangles = "ldrb.toml"\n',
    "celltype": "[celltype]\nendo = 0.3\nepi = 0.3\n",
}
EP = "\n".join(EP_TABLES[t] for t in ("source", "refine", "fibers", "celltype"))

#: The keys `build` sets, which a recipe does not hold.
BUILD_SETS = ("outdir", "comm", "io_backend", "verbose", "reuse_mesh")


def _write(path: Path, text: str) -> Path:
    if comm.rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    comm.barrier()
    return path


def _write_recipes(folder: Path) -> tuple[Path, Path]:
    _write(folder / "ldrb.toml", ANGLES)
    return _write(folder / "geometry.toml", MECHANICS), _write(folder / "geometry_ep.toml", EP)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run(*args):
    return CliRunner(env={"COLUMNS": "400"}).invoke(app, [str(a) for a in args])


def _work_folders(out: Path) -> list[Path]:
    return sorted(out.parent.glob(f".{out.stem}-build-*"))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A folder with the recipes and ldrb.toml, and biv.h5 and biv_ep.h5 built from them."""
    pytest.importorskip("ldrb")
    folder = comm.bcast(tmp_path_factory.mktemp("recipes"), root=0)
    mechanics, ep = _write_recipes(folder)
    build(mechanics, folder / "biv.h5", comm=comm)
    build(ep, folder / "biv_ep.h5", comm=comm)
    return folder


def test_build_equals_the_commands_by_hand(built, tmp_path):
    hand = comm.bcast(tmp_path, root=0)
    cgmesh.biv_ellipsoid(hand / "gen", char_length=0.5, create_fibers=False, comm=comm)
    rotated = hand / "rotated.h5"
    r = _run("rotate", hand / "gen" / "geometry.h5", rotated, "--target-normal", 1, 0, 0)
    assert r.exit_code == 0, r.output
    r = _run("fibers", rotated, "--ldrb", built / "ldrb.toml", "--fiber-space", "Quadrature_2")
    assert r.exit_code == 0, r.output
    assert_same_geometry_files(built / "biv.h5", rotated)

    ep = hand / "ep.h5"
    r = _run("refine", built / "biv.h5", ep, "--levels", 1)
    assert r.exit_code == 0, r.output
    r = _run("fibers", ep, "--ldrb", built / "ldrb.toml", "--fiber-space", "DG_0")
    assert r.exit_code == 0, r.output
    r = _run("celltype", ep, "--endo", 0.3, "--epi", 0.3)
    assert r.exit_code == 0, r.output
    assert_same_geometry_files(built / "biv_ep.h5", ep)


def test_assert_same_geometry_files_sees_a_difference(built, tmp_path):
    import h5py

    from cardiac_geometries.metadata import read_metadata, write_metadata

    folder = comm.bcast(tmp_path, root=0)
    with pytest.raises(AssertionError, match="datasets differ"):
        assert_same_geometry_files(built / "biv.h5", built / "biv_ep.h5")

    copy = folder / "copy.h5"

    def changed(key, value):
        if comm.rank == 0:
            shutil.copyfile(built / "biv.h5", copy)
        comm.barrier()
        metadata = read_metadata(copy, comm, "h5py")
        assert metadata is not None
        metadata["info"][key] = value
        write_metadata(copy, comm, metadata, "h5py")
        comm.barrier()

    changed("recipe", {})
    assert_same_geometry_files(built / "biv.h5", copy)
    changed("char_length", 1.0)
    with pytest.raises(AssertionError, match="metadata 'info'"):
        assert_same_geometry_files(built / "biv.h5", copy)

    if comm.rank == 0:
        shutil.copyfile(built / "biv.h5", copy)
        with h5py.File(copy, "r+") as f:
            names: list[str] = []
            f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
            name = next(n for n in names if "f0" in n and f[n].dtype.kind == "f")
            f[name][0] += 1.0
    with pytest.raises(AssertionError, match="differs"):
        assert_same_geometry_files(built / "biv.h5", copy)


def test_the_step_order_is_fixed(built, tmp_path):
    reversed_ep = "\n".join(EP_TABLES[t] for t in ("celltype", "fibers", "refine", "source"))
    recipe = _write(built / "geometry_ep_reversed.toml", reversed_ep)
    out = comm.bcast(tmp_path, root=0) / "ep_reversed.h5"
    build(recipe, out, comm=comm)
    assert_same_geometry_files(built / "biv_ep.h5", out)
    assert resolve(recipe).recipe == resolve(built / "geometry_ep.toml").recipe
    assert list(resolve(recipe).recipe) == ["source", "refine", "fibers", "celltype"]


def _nulls(value, where=""):
    """The places in `value` that hold None, which TOML cannot write."""
    if value is None:
        return [where]
    if isinstance(value, dict):
        return [n for k, v in value.items() for n in _nulls(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [n for i, v in enumerate(value) for n in _nulls(v, f"{where}[{i}]")]
    return []


def test_recipe_records_itself(built):
    for name, out, inputs in (
        ("geometry.toml", "biv.h5", ["ldrb.toml"]),
        ("geometry_ep.toml", "biv_ep.h5", ["ldrb.toml", "biv.h5"]),
    ):
        geo = Geometry.from_file(comm, built / out)
        resolved = resolve(built / name)
        assert geo.info["recipe"] == resolved.recipe
        assert geo.info["inputs"] == resolved.inputs
        assert resolved.inputs == {p: _sha256(built / p) for p in inputs}
        assert not _nulls(resolved.recipe)

    recipe = resolve(built / "geometry.toml").recipe
    assert list(recipe) == ["generator", "rotate", "fibers"]
    assert recipe["fibers"] == {
        "method": "ldrb",
        "space": "Quadrature_2",
        "angles": resolve_ldrb_angles(
            {
                "alpha_endo_lv": 60.0,
                "alpha_epi_lv": -60.0,
                "alpha_endo_rv": 90.0,
                "alpha_epi_rv": -25.0,
                "beta_endo_lv": -20.0,
                "beta_epi_lv": 20.0,
                "beta_endo_rv": 0.0,
                "beta_epi_rv": 20.0,
            }
        ),
    }
    assert list(recipe["fibers"]["angles"]) == list(LDRB_ANGLE_KEYS)
    assert recipe["fibers"]["angles"]["beta_endo_rv"] == 0.0
    assert recipe["rotate"] == {"target_normal": [1.0, 0.0, 0.0], "base_marker": "BASE"}

    generator = recipe["generator"]
    assert generator["type"] == "biv_ellipsoid"
    assert generator["char_length"] == 0.5
    assert generator["create_fibers"] is False
    # [fibers] replaces the generator's own fiber options, so they are not recorded, and the
    # recipe the file records loads again
    assert not set(generator) & set(GENERATOR_FIBER_KEYS[1:])
    parameters = inspect.signature(cgmesh.biv_ellipsoid).parameters
    for key, p in parameters.items():
        if key in BUILD_SETS or key in GENERATOR_FIBER_KEYS or p.default is None:
            continue
        default = p.default.name if isinstance(p.default, enum.Enum) else p.default
        if key != "char_length":
            assert generator[key] == default, key
    assert generator["ghost_mode"] == "none"
    assert set(generator) == {"type"} | {
        k
        for k, p in parameters.items()
        if k not in BUILD_SETS and k not in GENERATOR_FIBER_KEYS[1:] and p.default is not None
    }

    ep = resolve(built / "geometry_ep.toml").recipe
    assert ep == {
        "source": {"file": "biv.h5"},
        "refine": {"levels": 1, "drop": []},
        "fibers": {"method": "ldrb", "space": "DG_0", "angles": recipe["fibers"]["angles"]},
        "celltype": {"endo": 0.3, "epi": 0.3, "space": "P_1"},
    }


def test_a_recorded_recipe_resolves_to_itself(built, tmp_path):
    toml = pytest.importorskip("toml")
    folder = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        shutil.copy(built / "biv.h5", folder / "biv.h5")
    for name in ("geometry.toml", "geometry_ep.toml"):
        recorded = resolve(built / name).recipe
        again = _write(folder / name, toml.dumps(recorded))
        assert resolve(again).recipe == recorded


def test_relative_paths_from_the_recipes_folder(built, tmp_path, monkeypatch):
    elsewhere = comm.bcast(tmp_path, root=0) / "elsewhere"
    if comm.rank == 0:
        elsewhere.mkdir()
    comm.barrier()
    monkeypatch.chdir(elsewhere)
    recipe = os.path.relpath(built / "geometry_ep.toml", elsewhere)
    r = _run("build", recipe, "ep.h5")
    assert r.exit_code == 0, r.output
    geo = Geometry.from_file(comm, elsewhere / "ep.h5")
    assert geo.info["inputs"] == {
        "ldrb.toml": _sha256(built / "ldrb.toml"),
        "biv.h5": _sha256(built / "biv.h5"),
    }
    assert geo.info["recipe"]["source"] == {"file": "biv.h5"}
    assert not (elsewhere / "biv.h5").exists() and not (elsewhere / "ldrb.toml").exists()
    assert not _work_folders(elsewhere / "ep.h5")


def test_build_refuses_its_source_as_out(built):
    source = built / "biv.h5"
    before = _sha256(source)
    for out in (source, built / "sub" / ".." / "biv.h5"):
        with pytest.raises(ValueError, match="biv.h5"):
            build(built / "geometry_ep.toml", out, comm=comm)
    r = _run("build", built / "geometry_ep.toml", source)
    assert r.exit_code != 0
    assert "biv.h5" in r.output
    assert _sha256(source) == before
    assert not _work_folders(source)
    assert not (built / "sub").exists()


def test_a_failed_build_leaves_nothing(built, tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    geo = Geometry.from_file(comm, built / "biv.h5")
    markers = {k: v for k, v in geo.markers.items() if k != "BASE"}
    Geometry(mesh=geo.mesh, markers=markers, cfun=geo.cfun, ffun=geo.ffun, unit="cm").save(
        folder / "nobase.h5"
    )
    recipe = _write(folder / "recipe.toml", '[source]\nfile = "nobase.h5"\n\n[fibers]\n')
    out = folder / "out.h5"
    with pytest.raises(ValueError, match="base"):
        build(recipe, out, comm=comm)
    comm.barrier()
    assert not out.exists()
    assert not _work_folders(out)
    r = _run("build", recipe, out)
    assert r.exit_code != 0
    assert "base" in r.output
    assert not out.exists()
    assert not _work_folders(out)


GENERATOR = '[generator]\ntype = "biv_ellipsoid"\n'
UKB = '[generator]\ntype = "ukb"\n'
SOURCE = '[source]\nfile = "biv.h5"\n'

REFUSALS = {
    "both": (GENERATOR + SOURCE, r"exactly one of \[generator\] and \[source\]"),
    "neither": ("[refine]\nlevels = 1\n", r"exactly one of \[generator\] and \[source\]"),
    "unknown table": (
        SOURCE + "[rotation]\n",
        r"'rotation'.*generator, source, rotate, refine, fibers, celltype",
    ),
    "a table that is not one": ("refine = 1\n" + SOURCE, r"\[refine\] must be a table"),
    "unknown step key": (
        SOURCE + "[rotate]\ntarget_normal = [1, 0, 0]\nnormal = [1, 0, 0]\n",
        r"'normal'.*target_normal, base_marker",
    ),
    "unknown source key": (SOURCE + 'path = "x.h5"\n', r"'path'.*\[source\] has file"),
    "source without file": ("[source]\n", r"\[source\] needs file"),
    "source file not a path": ("[source]\nfile = 1\n", "file"),
    "generator without type": ("[generator]\nchar_length = 1.0\n", r"\[generator\] needs type"),
    "unknown generator": ('[generator]\ntype = "biv"\n', r"'biv'.*biv_ellipsoid"),
    "unknown generator key": (GENERATOR + "char_lenght = 1.0\n", r"'char_lenght'.*char_length"),
    "a key build sets": (GENERATOR + 'outdir = "x"\n', "'outdir'"),
    "unknown ghost mode": (GENERATOR + 'ghost_mode = "all"\n', "ghost_mode"),
    "from_volume without volume": (
        '[generator]\ntype = "from_volume"\nunit = "mm"\n[generator.surfaces]\nEPI = "a.ply"\n',
        "volume",
    ),
    "from_volume rule": (
        '[generator]\ntype = "from_volume"\nvolume = "v.vtu"\nrule = "x"\n',
        "'rule'",
    ),
    "from_volume data and cell_tags": (
        '[generator]\ntype = "from_volume"\nvolume = "v.vtu"\ndata = "d.toml"\n'
        'cell_tags = "tissue"\n[generator.surfaces]\nEPI = "a.ply"\n',
        "cell_tags",
    ),
    "target_normal missing": (SOURCE + "[rotate]\n", r"\[rotate\] needs target_normal"),
    "target_normal of two": (SOURCE + "[rotate]\ntarget_normal = [1, 0]\n", "target_normal"),
    "target_normal of strings": (
        SOURCE + '[rotate]\ntarget_normal = ["1", "0", "0"]\n',
        "target_normal",
    ),
    "target_normal of booleans": (
        SOURCE + "[rotate]\ntarget_normal = [true, false, false]\n",
        "target_normal",
    ),
    "base_marker not a string": (
        SOURCE + "[rotate]\ntarget_normal = [1, 0, 0]\nbase_marker = 1\n",
        "base_marker",
    ),
    "levels missing": (SOURCE + "[refine]\n", r"\[refine\] needs levels"),
    "levels 0": (SOURCE + "[refine]\nlevels = 0\n", "levels"),
    "levels not an integer": (SOURCE + "[refine]\nlevels = 1.5\n", "levels"),
    "levels a boolean": (SOURCE + "[refine]\nlevels = true\n", "levels"),
    "drop a string": (SOURCE + '[refine]\nlevels = 1\ndrop = "celltype"\n', "drop"),
    "drop of numbers": (SOURCE + "[refine]\nlevels = 1\ndrop = [1]\n", "drop"),
    "fibers method": (SOURCE + '[fibers]\nmethod = "doste"\n', "method"),
    "fibers space": (SOURCE + "[fibers]\nspace = 1\n", "space"),
    "fibers space without a degree": (SOURCE + '[fibers]\nspace = "P1"\n', "space.*'P1'"),
    "fibers space without an underscore": (
        SOURCE + '[fibers]\nspace = "Quadrature6"\n',
        "space.*'Quadrature6'",
    ),
    "fibers space of an unknown family": (SOURCE + '[fibers]\nspace = "R_1"\n', "space.*'R_1'"),
    "fibers space of a degree that is not one": (
        SOURCE + '[fibers]\nspace = "P_one"\n',
        "space.*'P_one'",
    ),
    "fibers space continuous of degree 0": (SOURCE + '[fibers]\nspace = "P_0"\n', "space.*'P_0'"),
    "fibers angles a number": (SOURCE + "[fibers]\nangles = 1\n", "angles"),
    "fibers angles an unknown key": (
        SOURCE + "[fibers.angles]\nalpha_endo_lvx = 1.0\n",
        "alpha_endo_lvx",
    ),
    "celltype space": (SOURCE + '[celltype]\nspace = "P_2"\n', "space"),
    "celltype endo": (SOURCE + '[celltype]\nendo = "a"\n', "endo"),
    "not TOML": ("[source\n", "TOML"),
    "a string for a float": (GENERATOR + 'char_length = "0.5"\n', "char_length"),
    "a boolean for a float": (GENERATOR + "char_length = true\n", "char_length"),
    "a string for an integer": (GENERATOR + 'order = "1"\n', "order"),
    "a float for an integer": (GENERATOR + "order = 1.5\n", "order"),
    "a boolean for an integer": (GENERATOR + "order = true\n", "order"),
    "a number for a string": (GENERATOR + "unit = 1\n", "unit"),
    "a string for a boolean": (GENERATOR + 'create_fibers = "yes"\n', "create_fibers"),
    "a string for an optional float": (UKB + 'rv_septum_fraction = "half"\n', "rv_septum_fraction"),
    "a number for an array": (UKB + "score = 1.0\n", "score"),
    "an array of strings for an array of numbers": (UKB + 'score = ["a"]\n', "score"),
    "a number for a table": (
        '[generator]\ntype = "from_volume"\nvolume = "v.vtu"\nfibers = 1\n'
        '[generator.surfaces]\nEPI = "a.ply"\n',
        "fibers",
    ),
    "a table of numbers for a table of strings": (
        '[generator]\ntype = "from_volume"\nvolume = "v.vtu"\n[generator.fibers]\nf0 = 1\n'
        '[generator.surfaces]\nEPI = "a.ply"\n',
        "fibers",
    ),
}
REFUSALS["[fibers] with from_volume's fibers"] = (
    '[generator]\ntype = "from_volume"\nvolume = "v.vtu"\n[generator.fibers]\nf0 = "fiber_dir"\n'
    '[generator.surfaces]\nEPI = "a.ply"\n[fibers]\n',
    r"\[fibers\].*fibers",
)
for _key in GENERATOR_FIBER_KEYS:
    _value = {"create_fibers": "true", "fiber_angles": "{}"}.get(_key, "1")
    REFUSALS[f"[fibers] with {_key}"] = (UKB + f"{_key} = {_value}\n[fibers]\n", _key)


@pytest.mark.parametrize("text, match", REFUSALS.values(), ids=REFUSALS.keys())
def test_recipe_refusals(tmp_path, text, match):
    path = tmp_path / "recipe.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        load_recipe(path)


def test_values_of_the_right_kind_load(tmp_path):
    path = tmp_path / "recipe.toml"
    path.write_text(GENERATOR + 'char_length = 1\nbase_cut_z = 1.5\norder = 1\nunit = "mm"\n')
    assert load_recipe(path)["generator"]["char_length"] == 1
    path.write_text(UKB + "score = [1, -0.5]\nrv_septum_fraction = 0\nclipped = true\n")
    assert load_recipe(path)["generator"]["score"] == [1, -0.5]


def test_every_default_passes_the_kind_check(tmp_path):
    """A resolved recipe holds the generator's defaults, so each must pass its own check."""
    for name, function in GENERATORS.items():
        parameters = inspect.signature(function).parameters
        defaults = {
            k: (p.default.name if isinstance(p.default, enum.Enum) else p.default)
            for k, p in parameters.items()
            if k not in BUILD_SETS and p.default not in (None, inspect.Parameter.empty)
        }
        path = tmp_path / f"{name}.toml"
        required = {"from_volume": 'volume = "v.vtu"\n[generator.surfaces]\nEPI = "a.ply"\n'}
        body = "".join(f"{k} = {_toml_value(v)}\n" for k, v in defaults.items())
        path.write_text(f'[generator]\ntype = "{name}"\n{body}{required.get(name, "")}')
        load_recipe(path)


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return repr(value)


def test_a_value_of_the_wrong_kind_fails_before_any_work(tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    recipe = _write(folder / "bad.toml", GENERATOR + 'char_length = "0.5"\n')
    out = folder / "out.h5"
    with pytest.raises(ValueError, match="char_length"):
        build(recipe, out, comm=comm)
    comm.barrier()
    assert not out.exists()
    assert not _work_folders(out)
    r = _run("build", recipe, out)
    assert r.exit_code != 0
    assert "char_length" in r.output
    assert not out.exists()
    assert not _work_folders(out)


def test_the_names(tmp_path):
    assert RECIPE_TABLES == ("generator", "source", "rotate", "refine", "fibers", "celltype")
    assert STEP_ORDER == ("rotate", "refine", "fibers", "celltype")
    assert GENERATOR_FIBER_KEYS == (
        "create_fibers",
        "fiber_angle_endo",
        "fiber_angle_epi",
        "fiber_space",
        "fiber_method",
        "fiber_angles",
        "fiber_transmural",
    )
    assert set(GENERATORS) == {
        "ukb",
        "biv_ellipsoid",
        "lv_ellipsoid",
        "lv_ellipsoid_2D",
        "slab",
        "cylinder",
        "cylinder_elliptical",
        "cylinder_racetrack",
        "cylinder_D_shaped",
        "from_volume",
    }
    assert GENERATORS["biv_ellipsoid"] is cgmesh.biv_ellipsoid
    path = tmp_path / "recipe.toml"
    path.write_text(GENERATOR + "[generator.extra]\n")
    with pytest.raises(ValueError, match="'extra'"):
        load_recipe(path)


def test_resolve_names_a_missing_input(tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    recipe = _write(folder / "recipe.toml", SOURCE + '[fibers]\nangles = "angles/ldrb.toml"\n')
    with pytest.raises(FileNotFoundError, match="biv.h5"):
        resolve(recipe)
    _write(folder / "biv.h5", "not a geometry")
    with pytest.raises(FileNotFoundError, match="angles/ldrb.toml"):
        resolve(recipe)
    r = _run("build", recipe, folder / "out.h5")
    assert r.exit_code != 0 and "angles/ldrb.toml" in r.output


def test_sha256_of(tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        (folder / "a.bp" / "sub").mkdir(parents=True)
        (folder / "a.bp" / "data.0").write_bytes(b"one")
        (folder / "a.bp" / "sub" / "md.idx").write_bytes(b"two")
        shutil.copytree(folder / "a.bp", folder / "b.bp")
        (folder / "file").write_bytes(b"three")
    comm.barrier()
    assert sha256_of(folder / "file") == hashlib.sha256(b"three").hexdigest()
    a = sha256_of(folder / "a.bp")
    assert a == sha256_of(folder / "b.bp")
    expected = hashlib.sha256()
    for rel, content in (("data.0", b"one"), ("sub/md.idx", b"two")):
        expected.update(rel.encode() + b"\0" + str(len(content)).encode() + b"\0" + content)
    assert a == expected.hexdigest()
    comm.barrier()
    if comm.rank == 0:
        (folder / "b.bp" / "sub" / "md.idx").rename(folder / "b.bp" / "sub" / "md.idy")
    comm.barrier()
    assert sha256_of(folder / "b.bp") != a


@needs_ldrb
def test_up_to_date(tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    mechanics, ep = _write_recipes(folder)
    biv, biv_ep = folder / "biv.h5", folder / "biv_ep.h5"
    assert not up_to_date(mechanics, biv, comm=comm)
    build(mechanics, biv, comm=comm)
    assert up_to_date(mechanics, biv, comm=comm)
    # The file records another recipe
    assert not up_to_date(ep, biv, comm=comm)
    # A file without a recorded recipe
    plain = cgmesh.biv_ellipsoid(folder / "plain", char_length=0.5, comm=comm)
    assert plain.info.get("recipe") is None
    assert not up_to_date(mechanics, folder / "plain" / "geometry.h5", comm=comm)

    build(ep, biv_ep, comm=comm)
    assert up_to_date(ep, biv_ep, comm=comm)
    build(mechanics, biv, comm=comm)  # the source is rebuilt
    assert up_to_date(mechanics, biv, comm=comm)
    assert not up_to_date(ep, biv_ep, comm=comm)

    _write(folder / "ldrb.toml", ANGLES.replace("alpha_endo_lv = 60.0", "alpha_endo_lv = 50.0"))
    assert not up_to_date(mechanics, biv, comm=comm)


def _copy_built(built: Path, folder: Path, *names: str) -> None:
    if comm.rank == 0:
        for name in names:
            shutil.copy(built / name, folder / name)
    comm.barrier()


def test_a_step_on_a_built_file_makes_it_out_of_date(built, tmp_path):
    """A step changes the file, so the recipe the file recorded no longer describes it: the
    step leaves the recipe out, and ``up_to_date`` is false."""
    folder = comm.bcast(tmp_path, root=0)
    _copy_built(built, folder, "geometry.toml", "ldrb.toml", "biv.h5")
    _write(folder / "other.toml", "alpha_endo_lv = 10.0\n")
    recipe, biv, fine = folder / "geometry.toml", folder / "biv.h5", folder / "fine.h5"
    assert up_to_date(recipe, biv, comm=comm)

    r = _run("refine", biv, fine, "--levels", 1)
    assert r.exit_code == 0, r.output
    assert not up_to_date(recipe, fine, comm=comm)
    # the fibers are dropped, so what the file said of them goes too
    assert not {"recipe", "inputs", "fibers"} & set(Geometry.from_file(comm, fine).info)
    r = _run("inspect", fine, "--recipe")
    assert r.exit_code != 0 and "no recipe" in r.output

    r = _run("fibers", biv, "--ldrb", folder / "other.toml")
    assert r.exit_code == 0, r.output
    assert not up_to_date(recipe, biv, comm=comm)
    info = Geometry.from_file(comm, biv).info
    assert "recipe" not in info and "inputs" not in info
    assert info["fibers"]["angles"]["alpha_endo_lv"] == 10.0


@pytest.mark.parametrize("step", STEP_ORDER)
def test_each_step_leaves_the_recorded_recipe_out(built, tmp_path, step):
    from cardiac_geometries.steps import celltype_file, fibers_file, refine_file, rotate_file

    folder = comm.bcast(tmp_path, root=0)
    _copy_built(built, folder, "biv.h5")
    path, out = folder / "biv.h5", folder / "out.h5"
    if step == "rotate":
        rotate_file(path, out, target_normal=[0.0, 0.0, 1.0], comm=comm)
    elif step == "refine":
        refine_file(path, out, levels=1, comm=comm)
    elif step == "fibers":
        fibers_file(path, space="P_1", comm=comm)
        out = path
    else:
        celltype_file(path, comm=comm)
        out = path
    info = Geometry.from_file(comm, out).info
    assert "recipe" not in info and "inputs" not in info
    assert info["char_length"] == 0.5  # the rest of the info is kept


def test_a_folder_source_builds(built, tmp_path):
    """A [source] that is a folder reads the geometry file inside it. The recipe records the
    path as written, and the hash of the file read."""
    folder = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        (folder / "biv").mkdir()
        shutil.copy(built / "biv.h5", folder / "biv" / "geometry.h5")
    comm.barrier()
    expected = {"biv": _sha256(folder / "biv" / "geometry.h5")}
    for name, steps in (("nosteps", ""), ("celltype", '[celltype]\nspace = "DG_0"\n')):
        recipe = _write(folder / f"{name}.toml", '[source]\nfile = "biv"\n' + steps)
        geo = build(recipe, folder / f"{name}.h5", comm=comm)
        assert geo.info["recipe"]["source"] == {"file": "biv"}
        assert geo.info["inputs"] == expected
        assert up_to_date(recipe, folder / f"{name}.h5", comm=comm)
    assert "celltype" in geo.additional_data
    # the file inside the folder is the input, which building would replace
    with pytest.raises(ValueError, match="input"):
        build(folder / "nosteps.toml", folder / "biv" / "geometry.h5", comm=comm)
    assert _sha256(folder / "biv" / "geometry.h5") == expected["biv"]


def test_a_source_folder_without_a_geometry_file_is_refused(tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        (folder / "old").mkdir()
        (folder / "old" / "mesh.xdmf").write_text("")
    comm.barrier()
    recipe = _write(folder / "recipe.toml", '[source]\nfile = "old"\n')
    with pytest.raises(ValueError, match="geox convert"):
        resolve(recipe)


@pytest.mark.parametrize("suffix", [".h5", ".bp"])
def test_a_format0_source_is_refused_before_any_work(built, tmp_path, suffix):
    from conftest import write_format0

    folder = comm.bcast(tmp_path, root=0)
    geo = Geometry.from_file(comm, built / "biv.h5")
    write_format0(
        folder / f"old{suffix}",
        Geometry(mesh=geo.mesh, markers=geo.markers, cfun=geo.cfun, ffun=geo.ffun),
    )
    recipe = _write(folder / "recipe.toml", f'[source]\nfile = "old{suffix}"\n[celltype]\n')
    out = folder / "out.h5"
    # resolve, which runs before the work folder is made, refuses it
    with pytest.raises(ValueError, match="format 0.*geox convert"):
        resolve(recipe, comm=comm)
    with pytest.raises(ValueError, match="format 0.*geox convert"):
        build(recipe, out, comm=comm)
    comm.barrier()
    assert not out.exists() and not _work_folders(out)
    r = _run("build", recipe, out)
    assert r.exit_code != 0 and "geox convert" in r.output
    assert not out.exists() and not _work_folders(out)


@pytest.mark.parametrize("step", STEP_ORDER)
def test_a_step_refuses_a_format0_file_naming_no_other_step(built, tmp_path, step):
    from conftest import write_format0

    from cardiac_geometries.steps import celltype_file, fibers_file, refine_file, rotate_file

    folder = comm.bcast(tmp_path, root=0)
    geo = Geometry.from_file(comm, built / "biv.h5")
    old = folder / "old.h5"
    write_format0(old, Geometry(mesh=geo.mesh, markers=geo.markers, cfun=geo.cfun, ffun=geo.ffun))
    run = {
        "rotate": lambda: rotate_file(old, folder / "out.h5", target_normal=[1, 0, 0], comm=comm),
        "refine": lambda: refine_file(old, folder / "out.h5", levels=1, comm=comm),
        "fibers": lambda: fibers_file(old, comm=comm),
        "celltype": lambda: celltype_file(old, comm=comm),
    }[step]
    with pytest.raises(ValueError) as e:
        run()
    message = str(e.value).replace(str(old), "OLD")
    assert "format 0" in message and "geox convert" in message
    assert not [other for other in STEP_ORDER if other in message]


def test_a_plain_out_is_replaced_atomically(built, tmp_path, monkeypatch):
    """A built OUT that is a file is replaced in one move, so a move that fails leaves the
    previous OUT in place (an adios2 OUT, a folder, must be removed first)."""
    folder = comm.bcast(tmp_path, root=0)
    _copy_built(built, folder, "biv.h5")
    recipe = _write(folder / "recipe.toml", '[source]\nfile = "biv.h5"\n[celltype]\n')
    out = folder / "out.h5"
    build(recipe, out, comm=comm)
    before = _sha256(out) if comm.rank == 0 else None
    real_replace = os.replace

    def replace(src, dst, *args, **kwargs):
        if Path(dst) == out:
            raise OSError("the move failed")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    _write(folder / "recipe.toml", '[source]\nfile = "biv.h5"\n[celltype]\nspace = "DG_0"\n')
    with pytest.raises(RuntimeError, match="the move failed"):
        build(recipe, out, comm=comm)
    comm.barrier()
    assert out.exists()
    if comm.rank == 0:
        assert _sha256(out) == before
    assert not _work_folders(out)


def test_from_volume_fibers_in_its_data_file_are_refused_beside_fibers(tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    for name in ("v.vtu", "a.ply"):
        _write(folder / name, "")
    _write(folder / "data.toml", '[fibers]\nf0 = "fiber_dir"\n')
    recipe = _write(
        folder / "recipe.toml",
        '[generator]\ntype = "from_volume"\nvolume = "v.vtu"\nunit = "mm"\ndata = "data.toml"\n'
        '[generator.surfaces]\nEPI = "a.ply"\n[fibers]\n',
    )
    with pytest.raises(ValueError, match=r"\[fibers\].*data.toml.*fibers"):
        resolve(recipe, comm=comm)
    out = folder / "out.h5"
    r = _run("build", recipe, out)
    assert r.exit_code != 0 and "fibers" in r.output
    assert not out.exists() and not _work_folders(out)


def test_build_into_an_adios2_file(built, tmp_path):
    folder = comm.bcast(tmp_path, root=0)
    source = built / "biv.h5"
    recipe = _write(
        folder / "recipe.toml", f'[source]\nfile = "{source}"\n\n[celltype]\nspace = "DG_0"\n'
    )
    out = folder / "biv_celltype.bp"
    geo = build(recipe, out, comm=comm)
    assert out.is_dir()
    assert geo.info["recipe"]["source"] == {"file": str(source)}
    assert geo.info["inputs"] == {str(source): _sha256(source)}
    assert "celltype" in geo.additional_data
    assert geo.f0 is not None
    assert not _work_folders(out)
    # A second build replaces the first
    build(recipe, out, comm=comm)
    assert up_to_date(recipe, out, comm=comm)


def test_build_from_volume(shell, tmp_path):
    volume, surfaces, expected = shell
    folder = comm.bcast(tmp_path, root=0)
    if comm.rank == 0:
        (folder / "case" / "surfaces").mkdir(parents=True)
        shutil.copy(volume, folder / "case" / "volume.vtu")
        for path in surfaces.values():
            shutil.copy(path, folder / "case" / "surfaces" / Path(path).name)
    comm.barrier()
    written = {name: f"surfaces/{Path(path).name}" for name, path in surfaces.items()}
    _write(
        folder / "case" / "data.toml",
        'cell_tags = "tissue"\n[cells]\n1 = "LV_WALL"\n2 = "RV_WALL"\n',
    )
    recipe = _write(
        folder / "case" / "recipe.toml",
        '[generator]\ntype = "from_volume"\nvolume = "volume.vtu"\nunit = "mm"\n'
        'data = "data.toml"\n[generator.surfaces]\n'
        + "".join(f'{name} = "{path}"\n' for name, path in written.items()),
    )
    out = folder / "out" / "patient.h5"
    geo = build(recipe, out, comm=comm)
    assert list(geo.markers["LV_WALL"]) == [1, 3] and list(geo.markers["RV_WALL"]) == [2, 3]
    assert set(geo.markers) >= set(expected)
    assert geo.info["recipe"]["generator"]["surfaces"] == written
    assert geo.info["recipe"]["generator"]["data"] == "data.toml"
    paths = ["volume.vtu", "data.toml", *written.values()]
    assert geo.info["inputs"] == {p: _sha256(folder / "case" / p) for p in paths}


@needs_ldrb
@pytest.mark.skipif(not HAS_UKB, reason="ukb-atlas is not installed")
@pytest.mark.skipif(comm.size > 1, reason="ukb-atlas meshes on one process")
def test_build_ukb_recipe(tmp_path):
    _write(tmp_path / "ldrb.toml", ANGLES)
    recipe = _write(
        tmp_path / "geometry.toml",
        """\
[generator]
type = "ukb"
mode = -1
std = 0.0
case = "ED"
clipped = true
char_length_max = 10.0
char_length_min = 10.0
scale = 1e-3
unit = "m"

[rotate]
target_normal = [1.0, 0.0, 0.0]

[fibers]
method = "ldrb"
space = "P_1"
angles = "ldrb.toml"
""",
    )
    geo = build(recipe, tmp_path / "biv.h5", comm=comm)
    assert geo.unit == "m"
    assert geo.f0 is not None and geo.s0 is not None and geo.n0 is not None
    generator = geo.info["recipe"]["generator"]
    assert generator["create_fibers"] is False and generator["scale"] == 1e-3
    assert "fiber_method" not in generator
    assert geo.info["fibers"]["space"] == "P_1"


def test_inspect_prints_the_recipe(built):
    r = _run("inspect", built / "biv_ep.h5")
    assert r.exit_code == 0, r.output
    # only rank 0 prints
    lines = comm.bcast(r.output, root=0).splitlines()
    (recipe,) = [ln for ln in lines if ln.startswith("recipe")]
    assert recipe.split(None, 1)[1] == "source biv.h5, refine 1, fibers ldrb DG_0, celltype"
    (inputs,) = [ln for ln in lines if ln.startswith("inputs")]
    for path in ("ldrb.toml", "biv.h5"):
        assert f"{path} {_sha256(built / path)[:12]}" in inputs
    out = comm.bcast(_run("inspect", built / "biv.h5").output, root=0)
    (mech,) = [ln for ln in out.splitlines() if ln.startswith("recipe")]
    # a Quadrature fiber space is described too, not a crash
    assert mech.split(None, 1)[1] == "generator biv_ellipsoid, rotate, fibers ldrb Quadrature_2"


def test_a_file_rebuilds_from_its_printed_recipe(built, tmp_path):
    import tomllib

    folder = comm.bcast(tmp_path, root=0)
    for name, out, source in (
        ("geometry.toml", "biv.h5", None),
        ("geometry_ep.toml", "biv_ep.h5", "biv.h5"),
    ):
        r = _run("inspect", built / out, "--recipe")
        assert r.exit_code == 0, r.output
        text = comm.bcast(r.output, root=0)
        printed = built / f"printed_{name}"
        _write(printed, text)
        info = Geometry.from_file(comm, built / out).info
        assert tomllib.loads(text) == info["recipe"]
        again = folder / out
        build(printed, again, comm=comm)
        assert_same_geometry_files(built / out, again)


def test_inspect_recipe_without_one(tmp_path):
    from conftest import make_cube_geometry

    path = comm.bcast(tmp_path, root=0) / "cube.h5"
    make_cube_geometry(comm).save(path)
    r = _run("inspect", path, "--recipe")
    assert r.exit_code != 0
    assert "no recipe" in r.output
    assert "recipe" not in comm.bcast(_run("inspect", path).output, root=0)


def test_recipe_cell_type(tmp_path):
    from cardiac_geometries.recipe import generator_keys

    for name in ("lv_ellipsoid", "slab", "cylinder"):
        assert {"cell_type", "mesh_backend"} <= set(generator_keys(name))
    assert "cell_type" in generator_keys("ukb")
    folder = comm.bcast(tmp_path, root=0)
    recipe = folder / "hex.toml"
    if comm.rank == 0:
        recipe.write_text(
            '[generator]\ntype = "slab"\ncell_type = "hexahedron"\nmesh_backend = "numpy"\n'
        )
    comm.barrier()
    geo = build(recipe, folder / "hex.h5", comm=comm)
    assert geo.mesh.topology.cell_name() == "hexahedron"
    assert geo.info["mesh_backend"] == "numpy"
