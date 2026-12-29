"""The agent skill in plugins/cardiac-geometriesx: manifests, portability, that every function,
argument and command it names exists, that its examples run, and that the behaviour it warns
about is still there."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
from pathlib import Path
from typing import Any

from mpi4py import MPI

import pytest

import cardiac_geometries

# Every test here checks the agent skill: deselect them all with `pytest -m "not agent_skill"`.
pytestmark = [
    pytest.mark.agent_skill,
    # The files are the same on every rank, and the examples write into the working directory
    pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="checked in serial"),
]

ROOT = Path(__file__).resolve().parents[1]
REPO = "cardiac-geometriesx"
SKILL_NAME = "cardiac-geometries"
PLUGIN_DIR = ROOT / "plugins" / REPO
SKILL_DIR = PLUGIN_DIR / "skills" / SKILL_NAME
IMPORT_NAME = "cardiac_geometries"
CLI_PROG = "geox"

# The names the skill's code uses for the package and its modules
NAMESPACE: dict[str, Any] = {
    "cardiac_geometries": cardiac_geometries,
    "cg": cardiac_geometries,
    "cg.mesh": cardiac_geometries.mesh,
    "Geometry": cardiac_geometries.geometry.Geometry,
    "recipe": cardiac_geometries.recipe,
}

# The skills of the related packages, by repository: the skill has to point to each of them
RELATED = {
    "ComputationalPhysiology/cardiac-geometries-core": "cardiac-geometries-core-meshing",
    "finsberg/fenicsx-ldrb": "ldrb-fibers",
    "ComputationalPhysiology/ukb-atlas": "ukb-atlas-meshing",
    "ComputationalPhysiology/fenicsx-warp": "mesh-warping",
    "ComputationalPhysiology/cardiac-coordinates": "ventricular-coordinates",
}

# Tool names of one agent, which the skill should not depend on
FORBIDDEN_TOOL_NAMES = ("AskUserQuestion", "TodoWrite", "WebFetch", "WebSearch", "Claude Code")


def _read(name: str) -> str:
    return (SKILL_DIR / name).read_text(encoding="utf-8")


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(SKILL_DIR.glob("*.md")))


def _prose(text: str) -> str:
    return re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)


def _blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"^```{language}\n(.*?)^```", text, flags=re.M | re.S)


def _inline_code(text: str) -> list[str]:
    return re.findall(r"`([^`\n]+)`", _prose(text))


def _code(text: str) -> list[str]:
    return [*_blocks(text, "python"), *_blocks(text, "bash"), *_inline_code(text)]


# --- Manifests and portability ---------------------------------------------------------------


def test_manifests():
    """The marketplace lists the plugin. Neither has a version, so that installs follow the
    repository's commits."""
    marketplace = json.loads(
        (ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8")
    )
    plugin = json.loads((PLUGIN_DIR / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    (entry,) = marketplace["plugins"]
    assert marketplace["name"] == entry["name"] == plugin["name"] == REPO
    assert marketplace["owner"]["name"]
    assert entry["source"] == f"./plugins/{REPO}"
    assert "version" not in entry and "version" not in plugin


def test_frontmatter_is_portable():
    text = _read("SKILL.md")
    assert text.startswith("---\n")
    lines = text.split("---\n", 2)[1].splitlines()
    meta = {k.strip(): v.strip() for k, _, v in (line.partition(":") for line in lines)}
    assert set(meta) == {"name", "description"}
    assert meta["name"] == SKILL_NAME
    assert 0 < len(meta["description"]) <= 1024
    # An unquoted YAML value cannot hold these
    assert ": " not in meta["description"] and " #" not in meta["description"]
    assert len(text.splitlines()) < 500


def test_no_agent_specific_names():
    text = _skill_text()
    hits = [name for name in FORBIDDEN_TOOL_NAMES if name in text]
    assert not hits, f"names of one agent in the skill: {hits}"


def test_relative_links_resolve():
    for path in SKILL_DIR.glob("*.md"):
        for target in re.findall(r"\]\(([^)\s#]+)", _prose(path.read_text(encoding="utf-8"))):
            if not re.match(r"[a-z]+:", target):
                assert (path.parent / target).exists(), f"{path.name}: broken link {target}"


def test_points_to_the_related_skills():
    section = _read("SKILL.md").split("\n## Related skills\n", 1)[1].split("\n## ", 1)[0]
    for repository, skill in RELATED.items():
        assert repository in section and f"**{skill}**" in section, f"{skill} is missing"


# --- Names -----------------------------------------------------------------------------------


def test_package_names_exist():
    """Every dotted name of the package in the skill exists."""
    heads = "|".join(sorted(NAMESPACE, key=len, reverse=True))
    pattern = rf"(?<![\w/.-])({heads})((?:\.[A-Za-z_]\w*)+)(?![\w/])"
    names = {m for span in _code(_skill_text()) for m in re.findall(pattern, span)}
    assert names, f"the skill should name functions of {IMPORT_NAME}"
    bad = []
    for head, rest in sorted(names):
        obj = NAMESPACE[head]
        for attribute in rest[1:].split("."):
            if inspect.ismodule(obj) and not hasattr(obj, attribute):
                try:
                    importlib.import_module(f"{obj.__name__}.{attribute}")
                except ImportError:
                    pass
            if not hasattr(obj, attribute):
                bad.append(head + rest)
                break
            obj = getattr(obj, attribute)
    assert not bad, f"names that do not exist: {bad}"


def _lookup(node: ast.AST, names: dict[str, Any]) -> Any:
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        return getattr(_lookup(node.value, names), node.attr, None)
    return None


def test_python_calls_match_the_signatures():
    """Every call into the package in the Python examples binds to the function's signature."""
    checked, bad = 0, []
    for block in _blocks(_skill_text(), "python"):
        tree = ast.parse(block)
        names = dict(NAMESPACE)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == IMPORT_NAME:
                    module = importlib.import_module(node.module)
                    names.update({a.asname or a.name: getattr(module, a.name) for a in node.names})
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = _lookup(node.func, names)
            if not callable(function):
                continue
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                k.arg is None for k in node.keywords
            ):
                continue
            checked += 1
            keywords = {str(k.arg): None for k in node.keywords}
            signature = inspect.signature(function)
            try:
                signature.bind(*node.args, **keywords)
            except TypeError as e:
                bad.append(f"{ast.unparse(node.func)}: {e}")
            # A **kwargs would hide a misspelt argument
            unknown = keywords.keys() - signature.parameters.keys()
            bad += [f"{ast.unparse(node.func)}: no argument {k}" for k in unknown]
    assert checked, "the skill should show calls into the package"
    assert not bad, bad


def _functions() -> list[Any]:
    out = []
    for obj in NAMESPACE.values():
        members = vars(obj).values() if inspect.ismodule(obj) else [obj]
        for member in members:
            if inspect.isclass(member):
                out += [f for f in vars(member).values() if inspect.isfunction(f)]
            elif inspect.isfunction(member):
                out.append(member)
    return out


def test_inline_arguments_exist():
    """Every argument in the text (`order=2`) is an argument of a function of the package."""
    known = {name for f in _functions() for name in inspect.signature(f).parameters}
    text = _prose(_skill_text())
    used = set(re.findall(r"`([a-z]\w*)=[^`\n]*`", text))
    unknown = used - known
    assert not unknown, f"arguments that do not exist: {sorted(unknown)}"


def _commands() -> dict[str, set[str]]:
    """The options of each command of the command line ("" when it has no subcommands)."""
    app = importlib.import_module("cardiac_geometries.cli").app
    return {
        name: {o for p in command.params for o in (*p.opts, *p.secondary_opts)}
        for name, command in app.commands.items()
    }


def test_docker_entry_point():
    """The `docker run` lines give the image a command of the command line, without its name."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.findall(r"^ENTRYPOINT (.*)$", dockerfile, flags=re.M) == [f'["{CLI_PROG}"]']
    assert not re.search(rf"{REPO}:latest {CLI_PROG}\b", _skill_text())


def test_command_lines_exist():
    commands = _commands()
    calls = []
    for span in _code(_skill_text()):
        for line in span.replace("\\\n", " ").splitlines():
            line = line.split(" #", 1)[0]
            # The entry point of the Docker image is the command line
            match = re.search(rf"(?:^|\s){CLI_PROG}((?:\s+\S+)+)", line) or re.search(
                rf"/{REPO}:[\w.]+((?:\s+\S+)+)", line
            )
            if match:
                calls.append(match.group(1).split())
    assert calls, f"the skill should show {CLI_PROG} commands"
    bad = []
    for tokens in calls:
        command = "" if "" in commands else tokens[0]
        if command.startswith("-"):
            continue
        if command not in commands:
            bad.append(f"no command {command}")
            continue
        options = {t.split("=", 1)[0] for t in tokens if re.match(r"--?[a-zA-Z]", t)}
        bad += [f"{command} {o}" for o in options - commands[command] - {"--help"}]
    every = set().union(*commands.values()) | {"--help", "--skill"}
    inline = {s.split()[0] for s in _inline_code(_skill_text()) if re.match(r"--\w", s)}
    bad += sorted(inline - every)
    assert not bad, f"commands or options that do not exist: {bad}"


# --- Behaviour -------------------------------------------------------------------------------


def test_example_runs(tmp_path, monkeypatch):
    """The first Python example of SKILL.md runs as it is written."""
    monkeypatch.chdir(tmp_path)
    exec(compile(_blocks(_read("SKILL.md"), "python")[0], "SKILL.md", "exec"), {})


def test_command_line_angles_differ_from_python():
    """gotchas.md warns about these defaults: update it when they change."""
    app = importlib.import_module("cardiac_geometries.cli").app
    for command, function in (
        ("lv-ellipsoid", cardiac_geometries.mesh.lv_ellipsoid),
        ("lv-ellipsoid-2d", cardiac_geometries.mesh.lv_ellipsoid_2D),
        ("biv-ellipsoid", cardiac_geometries.mesh.biv_ellipsoid),
        ("slab", cardiac_geometries.mesh.slab),
        ("cylinder", cardiac_geometries.mesh.cylinder),
    ):
        cli = {p.name: p.default for p in app.commands[command].params}
        python = inspect.signature(function).parameters
        for name, angle in (("fiber_angle_endo", 60), ("fiber_angle_epi", -60)):
            assert cli[name] == -angle and python[name].default == angle


def test_order_two_is_not_refined(tmp_path):
    geo = cardiac_geometries.mesh.slab(tmp_path / "slab", dx=3.0, order=2, create_fibers=False)
    with pytest.raises(ValueError, match="degree 2"):
        geo.refine(1)
