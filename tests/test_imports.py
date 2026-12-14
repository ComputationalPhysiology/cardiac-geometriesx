"""The package imports on every supported Python (requires-python >= 3.12).

0.26.0 failed to import on Python 3.12: ``fibers/__init__.py`` imported ``Coordinates`` under
``if TYPE_CHECKING:`` and used it in a function annotation, which Python before 3.14 evaluates
when the function is defined. Python 3.14 defers annotations (PEP 649), so a CI on 3.14 alone
does not see it.
"""

import ast
import subprocess
import sys
from pathlib import Path

from mpi4py import MPI

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "cardiac_geometries"


@pytest.mark.skipif(
    MPI.COMM_WORLD.size > 1,
    reason="a child process inherits the MPI launcher's environment and fails in MPI_Init; "
    "test_type_checking_names_are_not_evaluated_at_runtime covers the import under MPI",
)
def test_package_imports_in_a_fresh_interpreter():
    """Catches the failure on Python 3.12 and 3.13 (a fresh process, so nothing is imported yet)."""
    code = (
        "import importlib, pkgutil, cardiac_geometries as cg\n"
        "for m in pkgutil.walk_packages(cg.__path__, 'cardiac_geometries.'):\n"
        "    if 'gui' not in m.name:\n"  # the GUI needs streamlit, an optional dependency
        "        importlib.import_module(m.name)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def _type_checking_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) in (
            "TYPE_CHECKING",
            "typing.TYPE_CHECKING",
        ):
            for stmt in ast.walk(node):
                if isinstance(stmt, ast.Import | ast.ImportFrom):
                    names.update((alias.asname or alias.name).split(".")[0] for alias in stmt.names)
    return names


def _has_postponed_annotations(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )


def _annotation_names(tree: ast.Module) -> set[str]:
    """Names in the annotations evaluated at definition before Python 3.14 (strings excluded)."""
    annotations: list[ast.expr | None] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            args = node.args
            every = args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]
            annotations += [
                a.annotation for a in every if a is not None and a.annotation is not None
            ]
            annotations.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            annotations.append(node.annotation)
    return {
        n.id for a in annotations if a is not None for n in ast.walk(a) if isinstance(n, ast.Name)
    }


def test_type_checking_names_are_not_evaluated_at_runtime():
    """Catches the failure on any Python: a name imported only for type checking may appear in an
    annotation only if the module postpones its annotations (or quotes the name)."""
    offenders = {}
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if _has_postponed_annotations(tree):
            continue
        used = _type_checking_names(tree) & _annotation_names(tree)
        if used:
            offenders[str(path.relative_to(SRC))] = sorted(used)
    assert offenders == {}
