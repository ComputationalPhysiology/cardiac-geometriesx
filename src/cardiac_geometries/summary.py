"""What a geometry file holds: :func:`summarize` measures it, :func:`format_summary` prints it."""

from pathlib import Path
from typing import Any

from mpi4py import MPI

import dolfinx
import numpy as np
import ufl

from . import check as _check
from .coordinates import description, field_name
from .geometry import IO_BACKEND_SUFFIXES, Geometry
from .standard import FIBER_NAMES
from .utils import as_basix_element

UNIT_TO_CM = {"m": 1e2, "cm": 1.0, "mm": 1e-1}


def _owned_entities(mesh: dolfinx.mesh.Mesh, dim: int) -> int:
    mesh.topology.create_entities(dim)
    return int(mesh.comm.allreduce(mesh.topology.index_map(dim).size_local))


def _tag_counts(
    geometry: Geometry, tags: dolfinx.mesh.MeshTags | None, dim: int
) -> dict[str, dict[str, int]]:
    """``{name: {"tag", "count"}}`` of the markers of dimension `dim`; counts are global."""
    mesh = geometry.mesh
    mesh.topology.create_entities(dim)
    n_owned = mesh.topology.index_map(dim).size_local
    # Any integer dtype: dolfinx nightly types MeshTags.values wider than int32
    values: np.ndarray = np.empty(0, dtype=np.int32)
    if tags is not None:
        values = tags.values[tags.indices < n_owned]
    out = {}
    for name, (tag, d) in geometry.markers.items():
        if int(d) == dim:
            count = int(mesh.comm.allreduce(int(np.sum(values == int(tag)))))
            out[name] = {"tag": int(tag), "count": count}
    return out


def _field(comm: MPI.Comm, data: Any, info: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {"element": _check.describe_data(data), **info}
    if isinstance(data, dolfinx.fem.Function):
        x = _check._owned(data).ravel()
        entry["min"] = float(comm.allreduce(float(x.min()) if x.size else np.inf, op=MPI.MIN))
        entry["max"] = float(comm.allreduce(float(x.max()) if x.size else -np.inf, op=MPI.MAX))
        values = info.get("values")
        if values:
            counts = {}
            for name, value in values.items():
                n = int(np.sum(np.abs(x - float(value)) <= _check.VALUE_TOL))
                counts[name] = int(comm.allreduce(n))
            entry["counts"] = counts
    return entry


def _degree(mesh: dolfinx.mesh.Mesh) -> int:
    domain = mesh.ufl_domain()
    assert domain is not None
    return int(as_basix_element(domain.ufl_coordinate_element()).degree)


def summarize(geometry: Geometry, path: Path | None = None) -> dict[str, Any]:
    """Measure `geometry`. Every count is global; every rank must call it."""
    mesh = geometry.mesh
    comm = mesh.comm
    tdim = mesh.topology.dim
    info = dict(geometry.info or {})

    volume = float(
        comm.allreduce(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form(dolfinx.fem.Constant(mesh, 1.0) * ufl.dx(domain=mesh))
            )
        )
    )
    x = mesh.geometry.x[:, :tdim]
    lo_local = x.min(axis=0) if len(x) else np.full(tdim, np.inf)
    hi_local = x.max(axis=0) if len(x) else np.full(tdim, -np.inf)
    lo = np.min(comm.allgather(lo_local.tolist()), axis=0).tolist()
    hi = np.max(comm.allgather(hi_local.tolist()), axis=0).tolist()

    fibers: dict[str, Any] = {}
    arrays = {n: getattr(geometry, n) for n in FIBER_NAMES}
    arrays = {n: u for n, u in arrays.items() if u is not None}
    owned = {n: _check._owned(u) for n, u in arrays.items()}
    names = list(owned)
    for n in names:
        other = [m for m in names if m != n]
        dots = [
            _check.max_dot(comm, owned[n], owned[m])
            for m in other
            if owned[n].shape == owned[m].shape
        ]
        fibers[n] = {
            "element": _check.describe_data(arrays[n]),
            "max_norm_error": _check.max_norm_error(comm, owned[n]),
            "max_dot": max(dots) if dots else None,
        }

    total, untagged = _check._untagged_exterior_facets(geometry)
    fields = {
        name: _field(comm, data, geometry.additional_data_info.get(name, {}))
        for name, data in geometry.additional_data.items()
    }
    # The coordinates, under their saved names
    fields |= {
        field_name(method, name): _field(comm, f, {"description": description(method, name)})
        for method, coordinate_fields in geometry.coordinates.items()
        for name, f in coordinate_fields.items()
    }
    suffix = Path(path).suffix if path is not None else None
    backend = {v: k for k, v in IO_BACKEND_SUFFIXES.items()}.get(suffix) if suffix else None
    return {
        "path": None if path is None else str(path),
        "backend": backend,
        "format": geometry.file_format,
        "unit": geometry.unit,
        "written_by": info.get("cardiac_geometry_version"),
        "mesh": {
            "cell_type": mesh.topology.cell_type.name,
            "degree": _degree(mesh),
            "cells": _owned_entities(mesh, tdim),
            "vertices": _owned_entities(mesh, 0),
            "volume": volume,
            "bounds": [lo, hi],
        },
        "facets": _tag_counts(geometry, geometry.ffun, tdim - 1),
        "cells": _tag_counts(geometry, geometry.cfun, tdim),
        "exterior_facets": total,
        "untagged_exterior_facets": untagged,
        "fibers": fibers,
        "fields": fields,
        "electrodes": dict(geometry.electrodes),
        "info": info,
        "problems": [
            {"code": p.code, "severity": p.severity, "message": p.message}
            for p in _check.check(geometry)
        ],
    }


def _number(x: float) -> str:
    """`x` to four significant digits."""
    return f"{x:.4g}"


def _tags(entries: dict[str, dict[str, int]]) -> list[str]:
    return [f"{n} {e['tag']}: {e['count']}" for n, e in entries.items()]


def _labelled_rows(label: str, cells: list[str], per_row: int = 4) -> list[str]:
    """`cells` in rows of `per_row`, the first row headed by `label`."""
    if not cells:
        return [f"{label:<8} none"]
    lines = []
    for i in range(0, len(cells), per_row):
        head = label if i == 0 else ""
        lines.append(f"{head:<8} " + "   ".join(cells[i : i + per_row]))
    return lines


def _recipe_steps(recipe: dict[str, Any]) -> list[str]:
    """One short phrase per table of a recorded recipe, in its order."""
    steps = []
    for table, values in recipe.items():
        if table == "generator":
            steps.append(f"generator {values.get('type', '')}".rstrip())
        elif table == "source":
            steps.append(f"source {values.get('file', '')}".rstrip())
        elif table == "refine":
            steps.append(f"refine {values.get('levels', '')}".rstrip())
        elif table == "fibers":
            steps.append(f"fibers {values.get('method', '')} {values.get('space', '')}".rstrip())
        else:
            steps.append(table)
    return steps


def format_summary(summary: dict[str, Any]) -> str:
    """The text of `summary`, in the layout of the spec."""
    s = summary
    unit = s["unit"]
    head = [
        Path(s["path"]).name if s["path"] else "geometry",
        f"format {s['format']}" if s["format"] is not None else "in memory",
        f"unit {unit}" if unit else "no unit",
    ]
    if s["written_by"]:
        head.append(f"written by cardiac-geometriesx {s['written_by']}")
    if s["backend"]:
        head.append(f"backend {s['backend']}")
    lines = ["  ".join(head)]

    m = s["mesh"]
    if unit in UNIT_TO_CM:
        volume = f"{_number(m['volume'] * UNIT_TO_CM[unit] ** 3)} cm³"
    else:
        volume = f"{_number(m['volume'])} <no unit>³"
    lines.append(
        f"mesh     {m['cell_type']}, degree {m['degree']}: {m['cells']} cells, "
        f"{m['vertices']} vertices, volume {volume}"
    )
    lo, hi = m["bounds"]
    u = f" {unit}" if unit else ""
    low, high = (", ".join(_number(v) for v in corner) for corner in (lo, hi))
    lines.append(f"         bounds [{low}] to [{high}]{u}")
    lines += _labelled_rows("facets", _tags(s["facets"]))
    total, untagged = s["exterior_facets"], s["untagged_exterior_facets"]
    tagged = "all tagged" if untagged == 0 else f"{untagged} untagged"
    lines.append(f"         {total} exterior facets, {tagged}")
    lines += _labelled_rows("cells", _tags(s["cells"]), per_row=4)

    if s["fibers"]:
        f = s["fibers"]
        elements = sorted({v["element"] for v in f.values()})
        err = max(v["max_norm_error"] for v in f.values())
        dots = [v["max_dot"] for v in f.values() if v["max_dot"] is not None]
        text = f"{', '.join(f)} on {' and '.join(elements)}: |f| - 1 at most {err:.1e}"
        if dots:
            text += f", dot product at most {max(dots):.1e}"
        lines.append(f"fibers   {text}")
    else:
        lines.append("fibers   none")

    if s["fields"]:
        for i, (name, fld) in enumerate(s["fields"].items()):
            label = f"{name} ({fld['element']})"
            if "counts" in fld:
                what = ", ".join(f"{k} {v}" for k, v in fld["counts"].items())
            elif "min" in fld:
                fu = f" {fld['unit']}" if fld.get("unit") else ""
                what = f"{_number(fld['min'])} to {_number(fld['max'])}{fu}"
            else:
                what = fld.get("description", "")
            lines.append(f"{'fields' if i == 0 else '':<8} {label:<26}{what}")
    else:
        lines.append("fields   none")

    if s.get("electrodes"):
        lines.append("electrodes " + ", ".join(s["electrodes"]))

    recipe = s["info"].get("recipe")
    if isinstance(recipe, dict):
        lines.append("recipe   " + ", ".join(_recipe_steps(recipe)))
        inputs = s["info"].get("inputs")
        if inputs:
            lines.append(
                "inputs   " + ", ".join(f"{path} {digest[:12]}" for path, digest in inputs.items())
            )

    scalars = {
        k: v
        for k, v in s["info"].items()
        if k != "cardiac_geometry_version" and isinstance(v, (str, int, float, bool))
    }
    if scalars:
        lines.append("info     " + ", ".join(f"{k} {v}" for k, v in scalars.items()))
    problems = s["problems"]
    if problems:
        for i, p in enumerate(problems):
            lines.append(
                f"{'check' if i == 0 else '':<8} {p['code']} {p['severity']}: {p['message']}"
            )
    else:
        lines.append("check    no problems")
    return "\n".join(lines)
