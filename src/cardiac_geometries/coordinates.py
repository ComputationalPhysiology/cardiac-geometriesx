"""Ventricular coordinates of a geometry, computed with cardiac-coordinates.

Two methods: ``"cobiveco"``, the package's automatic variant of Cobiveco (CobivecoX on a mesh
with the four valve planes, Cobiveco on a flat base; :func:`cardiac_coordinates.compute`), and
``"uvc"``, the Universal Ventricular Coordinates of Bayer et al. (2018), biventricular or LV-only
(:func:`cardiac_coordinates.uvc.compute`). Each gives P1 fields on the mesh under the package's
output names, e.g. ``ab``, ``rt``, ``tm``, ``tv`` (Cobiveco) and ``z``, ``rho``, ``phi``, ``nu``
(UVC). A geometry saves them as ``<method>_<field>`` and lists them in its metadata under
``coordinates`` (see :func:`cardiac_geometries.geometry.save_geometry`).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, NamedTuple

import dolfinx
import numpy as np
import numpy.typing as npt

from .standard import OLD_FACET_NAMES
from .utils import extract_submesh, transfer_to_parent

logger = logging.getLogger(__name__)

#: The coordinate methods, in the order of the documentation.
METHODS: tuple[str, ...] = ("cobiveco", "uvc")

#: What each coordinate field is, for the ``description`` of the saved field; the package's
#: documentation (``cardiac_coordinates.Coordinates`` and ``cardiac_coordinates.uvc.UVC``) has
#: the conventions in full.
DESCRIPTIONS: dict[str, dict[str, str]] = {
    "cobiveco": {
        "tv": "Cobiveco transventricular coordinate: 0 LV, 1 RV",
        "tm": "Cobiveco transmural coordinate: 0 epicardium and septum, 1 endocardium",
        "ab": "Cobiveco apicobasal coordinate: 0 apex, 1 base (to 1.5 on the valve bridges)",
        "rt": "Cobiveco rotational coordinate, in [0, 1] (to 1.5 on the valve bridges)",
        "rtSin": "Sine of the Cobiveco rotational coordinate",
        "rtCos": "Cosine of the Cobiveco rotational coordinate",
        "bridge": "Cobiveco valve bridges: 0 ventricles, 1 LV bridge, 2 RV bridge",
    },
    "uvc": {
        "z": "UVC apicobasal coordinate: 0 apex, 1 base (to 1.25 on the valve bridges)",
        "rho": "UVC transmural coordinate: 0 endocardium, 1 epicardium",
        "phi": "UVC rotational coordinate, in [-pi, pi]",
        "nu": "UVC transventricular coordinate: -1 LV, +1 RV",
        "phi_sin": "Sine of the UVC rotational coordinate",
        "phi_cos": "Cosine of the UVC rotational coordinate",
        "bridge": "UVC valve bridges: 0 ventricles, 1 LV bridge, 2 RV bridge",
    },
}


def field_name(method: str, name: str) -> str:
    """The name under which the field `name` of `method` is saved: ``<method>_<name>``."""
    return f"{method}_{name}"


def description(method: str, name: str) -> str:
    """What the field `name` of `method` is, from :data:`DESCRIPTIONS`."""
    return DESCRIPTIONS.get(method, {}).get(
        name, f"The {name!r} field of the {method} coordinates (cardiac-coordinates)"
    )


def check_methods(methods: Sequence[str] | None) -> tuple[str, ...]:
    """`methods` without repeats, in their order (None: none); `ValueError` for one not in
    :data:`METHODS`."""
    if methods is None:
        return ()
    if isinstance(methods, str):
        methods = (methods,)
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(
            f"Unknown coordinate method {unknown[0]!r}; expected one of {', '.join(METHODS)}"
        )
    return tuple(dict.fromkeys(methods))


def coordinate_markers(markers: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """The facet markers of `markers` (dimension 2) under the names cardiac-coordinates reads.

    The old names of the generators get their standard name
    (:data:`~cardiac_geometries.standard.OLD_FACET_NAMES`): ``ENDO`` (the LV ellipsoid) and
    ``ENDO_LV``, ``LV`` become ``LV_ENDO``; ``ENDO_RV`` and ``RV`` become ``RV_ENDO``. The UKB
    names (``LV_ENDO``, ``RV_ENDO``, ``EPI``, ``MV``, ``AV``, ``TV``, ``PV``, ``RV_SEPTUM``,
    ``SEPTAL_BRIDGE``, ...) are kept. A standard name present in `markers` wins over an old
    name for it. Cell, edge and vertex markers are left out.
    """
    facets = {name: (int(tag), int(dim)) for name, (tag, dim) in markers.items() if int(dim) == 2}
    out = {name: value for name, value in facets.items() if name not in OLD_FACET_NAMES}
    for name, value in facets.items():
        if name in OLD_FACET_NAMES:
            out.setdefault(OLD_FACET_NAMES[name], value)
    return out


def is_closed(markers: dict[str, tuple[int, int]]) -> bool:
    """Whether the geometry meshes its cavities (a ``*_CAVITY`` marker): the closed UKB
    geometries, whose myocardium is ``Wall``."""
    return any(name.endswith("_CAVITY") for name in markers)


class Domain(NamedTuple):
    """The mesh the coordinates and the rule-based fibers of a geometry are computed on: the
    geometry's mesh itself, or the ``Wall`` submesh of a closed geometry."""

    #: the mesh
    mesh: dolfinx.mesh.Mesh
    #: its facet tags
    ffun: dolfinx.mesh.MeshTags | None
    #: for a submesh, the parent cell of each of its cells; None for the geometry's mesh
    parent_cells: npt.NDArray[np.int32] | None


def _geometry_domain(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags | None,
    cfun: dolfinx.mesh.MeshTags | None,
    markers: dict[str, tuple[int, int]],
) -> Domain:
    """The mesh the coordinates and the rule-based fibers of a geometry are computed on.
    Collective.

    On a closed geometry (:func:`is_closed`) the ``Wall`` submesh
    (:func:`cardiac_geometries.utils.extract_submesh`): its mesh, facet tags and the parent cell
    of each of its cells. Otherwise `mesh` and `ffun` themselves, and None. Passing the same
    domain to :func:`_compute_coordinates` and :func:`cardiac_geometries.fibers._ldrb_fibers`
    lets the fibers take their Laplace solutions from the coordinates (the same mesh object).

    Raises
    ------
    ValueError
        For a closed geometry without cell tags or a ``Wall`` marker.
    """
    if not is_closed(markers):
        return Domain(mesh, ffun, None)
    if cfun is None or ffun is None or "Wall" not in markers:
        raise ValueError(
            "A closed geometry (with *_CAVITY markers) needs the cell tags, the facet tags and "
            "a 'Wall' marker"
        )
    return Domain(*extract_submesh(mesh, cfun, ffun, [markers["Wall"][0]]))


def _cobiveco_fiber_methods(
    markers: dict[str, tuple[int, int]], options: dict[str, Any], fiber_methods: Sequence[str]
) -> tuple[str, ...]:
    """`fiber_methods` without ``"doste"`` where the package computes plain Cobiveco: Doste's
    Laplace solutions need CobivecoX (all four valves), and the package refuses them
    otherwise. The variant is the package's own choice (:func:`cardiac_coordinates.markers.
    detect_variant`, from the markers, ``names`` and ``variant`` of the options)."""
    from cardiac_coordinates.markers import boundaries_from_markers, detect_variant

    fiber_methods = tuple(fiber_methods)
    if "doste" not in fiber_methods:
        return fiber_methods
    boundaries = boundaries_from_markers(markers, options.get("names"))
    if detect_variant(boundaries, options.get("variant")) == "cobivecox":
        return fiber_methods
    return tuple(m for m in fiber_methods if m != "doste")


def _compute_method(
    method: str,
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, tuple[int, int]],
    options: dict[str, Any],
    fiber_methods: Sequence[str],
):
    try:
        import cardiac_coordinates
    except ImportError as e:
        raise ImportError(
            f"The {method!r} coordinates are computed by cardiac-coordinates, which is not "
            "installed; install it with `pip install cardiac-geometriesx[coordinates]` (or "
            "`pip install cardiac-coordinates`)"
        ) from e

    options = dict(options)
    markers = options.pop("markers", markers)
    if method == "cobiveco":
        fiber_methods = _cobiveco_fiber_methods(markers, options, fiber_methods)
        return cardiac_coordinates.compute(
            mesh, ffun, markers, fiber_methods=fiber_methods, **options
        )
    return cardiac_coordinates.uvc.compute(mesh, ffun, markers, **options)


def compute_coordinates(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    cfun: dolfinx.mesh.MeshTags | None,
    markers: dict[str, tuple[int, int]],
    methods: Sequence[str],
    options: dict[str, dict] | None = None,
    fiber_methods: Sequence[str] = (),
) -> tuple[dict[str, dict[str, dolfinx.fem.Function]], dict[str, Any]]:
    """Compute the coordinates `methods` of a geometry with cardiac-coordinates. Collective.

    Parameters
    ----------
    mesh, ffun, cfun, markers
        The geometry: its mesh, facet tags, cell tags and markers (``name -> (tag, dim)``).
        The facet markers are renamed for the package by :func:`coordinate_markers`.
    methods
        ``"cobiveco"`` (the package's automatic variant: CobivecoX with the four valve planes,
        Cobiveco otherwise) and/or ``"uvc"`` (biventricular, or LV-only on a mesh without
        ``RV_ENDO``).
    options
        Per method, keyword arguments of its ``compute``
        (:func:`cardiac_coordinates.compute`, :func:`cardiac_coordinates.uvc.compute`), e.g.
        ``{"uvc": {"septum_point": [0, 1, 0]}}``. A ``"markers"`` entry replaces the markers
        given to that method (in the package's names).
    fiber_methods
        Passed to the Cobiveco computation, whose result then holds the Laplace solutions of
        these fiber methods (``"bayer"``, ``"doste"``); not used by UVC. ``"doste"`` needs
        CobivecoX and is left out where the package computes plain Cobiveco: that result then
        lacks Doste's solutions.

    Returns
    -------
    fields
        Per method, its fields under the package's output names (``result.fields()``), as P1
        Functions on `mesh` named ``<method>_<field>``.
    results
        Per method, the package's result object. On a closed geometry (a ``*_CAVITY`` marker)
        it is on the ``Wall`` submesh (:func:`cardiac_geometries.utils.extract_submesh`).

    On a closed geometry the coordinates are computed on the ``Wall`` submesh and copied to
    `mesh` cell by cell (:func:`cardiac_geometries.utils.transfer_to_parent`): the vertices
    of the cavity cells only (strictly inside a cavity) get 0.

    Raises
    ------
    ValueError
        For a method not in :data:`METHODS`, ``"cobiveco"`` on an LV-only mesh (no
        ``RV_ENDO``), or an error of the package (missing markers, a mesh it cannot handle).
    """
    return _compute_coordinates(
        mesh,
        ffun,
        cfun,
        markers,
        methods,
        options,
        fiber_methods,
        _geometry_domain(mesh, ffun, cfun, markers),
    )


def _compute_coordinates(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    cfun: dolfinx.mesh.MeshTags | None,
    markers: dict[str, tuple[int, int]],
    methods: Sequence[str],
    options: dict[str, dict] | None,
    fiber_methods: Sequence[str],
    domain: Domain,
) -> tuple[dict[str, dict[str, dolfinx.fem.Function]], dict[str, Any]]:
    """:func:`compute_coordinates` on `domain`, from :func:`_geometry_domain`, so that the
    fibers can be computed on the same mesh object (`cardiac_geometries.mesh`)."""
    methods = check_methods(methods)
    options = dict(options or {})
    unknown = sorted(set(options) - set(METHODS))
    if unknown:
        raise ValueError(
            f"Options for unknown coordinate method {unknown[0]!r}; "
            f"expected one of {', '.join(METHODS)}"
        )
    package_markers = coordinate_markers(markers)
    if "cobiveco" in methods:
        cobiveco_options = options.get("cobiveco", {})
        rv_endo = (cobiveco_options.get("names") or {}).get("rv_endo", "RV_ENDO")
        if rv_endo not in cobiveco_options.get("markers", package_markers):
            raise ValueError("Cobiveco needs a biventricular mesh; use 'uvc'")

    parent_cells = domain.parent_cells
    assert domain.ffun is not None  # the facet tags of a geometry with coordinates

    fields: dict[str, dict[str, dolfinx.fem.Function]] = {}
    results: dict[str, Any] = {}
    for method in methods:
        result = _compute_method(
            method,
            domain.mesh,
            domain.ffun,
            package_markers,
            options.get(method, {}),
            fiber_methods if method == "cobiveco" else (),
        )
        results[method] = result
        fields[method] = {}
        for name, f in result.fields().items():
            if parent_cells is not None:
                V = dolfinx.fem.functionspace(mesh, f.function_space.ufl_element())
                u = transfer_to_parent(f, V, parent_cells)
            else:
                # A copy, so that the package's result keeps its own names
                u = dolfinx.fem.Function(f.function_space)
                u.x.array[:] = f.x.array
            u.name = field_name(method, name)
            fields[method][name] = u
    return fields, results
