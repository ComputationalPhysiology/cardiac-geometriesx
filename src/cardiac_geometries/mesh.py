from __future__ import annotations

import datetime
import json
import math
import typing
import warnings
from collections.abc import Mapping
from importlib.metadata import metadata
from pathlib import Path
from typing import Any

from mpi4py import MPI

import cardiac_geometries_core as cgc
import dolfinx
import numpy as np
from structlog import get_logger

from . import utils
from .coordinates import (
    Domain,
    _compute_coordinates,
    _geometry_domain,
    check_methods,
    compute_coordinates,
)
from .geometry import DEFAULT_IO_BACKEND, Geometry, geometry_path, save_geometry
from .input_tables import DATA_FIELD_KEYS, check_field_keys
from .metadata import UNITS
from .standard import FIBER_NAMES, FIELD_INFO_KEYS
from .utils import on_rank0

meta = metadata("cardiac-geometriesx")
__version__ = meta["Version"]

logger = get_logger()

UKB_GEOMETRIES = ("biv", "biv-closed", "lv", "lv-closed")
UKB_HEX_GEOMETRIES = ("biv", "lv")

# Names of the dolfinx timers around the stages of ukb and from_volume (see
# dolfinx.common.timing); the fibers stage contains fenicsx-ldrb's own timers
TIMER_MESH = "cardiac_geometries: mesh"
TIMER_READ_MESH = "cardiac_geometries: read mesh"
TIMER_REGIONS = "cardiac_geometries: regions"
TIMER_READ_SURFACES = "cardiac_geometries: read surfaces"
TIMER_READ_VOLUME = "cardiac_geometries: read volume"
TIMER_READ_POINT_DATA = "cardiac_geometries: read point data"
TIMER_LABEL_FACETS = "cardiac_geometries: label facets"
TIMER_FIBERS = "cardiac_geometries: fibers"
TIMER_SAVE = "cardiac_geometries: save"
UKB_TIMERS = (TIMER_MESH, TIMER_READ_MESH, TIMER_REGIONS, TIMER_FIBERS, TIMER_SAVE)
FROM_VOLUME_TIMERS = (
    TIMER_READ_SURFACES,
    TIMER_READ_VOLUME,
    TIMER_READ_POINT_DATA,
    TIMER_LABEL_FACETS,
    TIMER_FIBERS,
    TIMER_SAVE,
)


def transform_markers(
    markers: dict[str, tuple[int, int]], clipped: bool = False
) -> dict[str, list[int]]:
    if "LV_ENDO" in markers:
        # UKB geometries from ukb-atlas >= 2.0
        epi = [markers["EPI"][0]]
        # The LV-only geometries are closed on the RV side by the RV septum and the septal
        # bridge (between the RV insertion line and the epicardium); both are epicardium
        epi += [markers[name][0] for name in ("RV_SEPTUM", "SEPTAL_BRIDGE") if name in markers]
        # The base is the basal cap (BASE, e.g. a patient mesh) and the valves, whichever exist:
        # clipped UKB geometries have BASE only, the ones with outflow tracts the valves only
        valves = [markers[valve][0] for valve in ("MV", "AV", "TV", "PV") if valve in markers]
        base = ([markers["BASE"][0]] if "BASE" in markers else []) + valves
        transformed = {"lv": [markers["LV_ENDO"][0]], "epi": epi, "base": base}
        if "RV_ENDO" in markers:
            transformed["rv"] = [markers["RV_ENDO"][0]]
        return transformed
    elif "ENDO_RV" in markers:
        return {
            "lv": [markers["ENDO_LV"][0]],
            "rv": [markers["ENDO_RV"][0]],
            "epi": [markers["EPI"][0]],
            "base": [markers["BASE"][0]],
        }
    elif "PV" in markers:
        return {
            "lv": [markers["LV"][0]],
            "rv": [markers["RV"][0]],
            "epi": [markers["EPI"][0]],
            "base": [
                markers["PV"][0],
                markers["TV"][0],
                markers["AV"][0],
                markers["MV"][0],
            ],
        }
    elif "ENDO_LV" in markers:
        return {
            "lv": [markers["ENDO_LV"][0]],
            "epi": [markers["EPI"][0]],
            "base": [markers["BASE"][0]],
        }
    elif "LV_ENDO_FW" in markers:
        return {
            "base": [markers["BASE"][0]],
            "lv": [markers["LV_ENDO_FW"][0], markers["LV_SEPTUM"][0]],
            "rv": [markers["RV_ENDO_FW"][0], markers["RV_SEPTUM"][0]],
            "epi": [markers["LV_EPI_FW"][0], markers["RV_EPI_FW"][0]],
        }
    elif "ENDO" in markers:
        return {
            "lv": [markers["ENDO"][0]],
            "epi": [markers["EPI"][0]],
            "base": [markers["BASE"][0]],
        }
    elif "BASE" in markers:
        return {
            "lv": [markers["LV"][0]],
            "rv": [markers["RV"][0]],
            "epi": [markers["EPI"][0]],
            "base": [markers["BASE"][0]],
        }

    else:
        # Assume they are already transformed
        return {k: [v[0]] for k, v in markers.items()}


def doste_markers(markers: dict[str, tuple[int, int]]) -> dict[str, list[int]]:
    """Markers for the method of Doste et al. (`ldrb.dolfinx_doste`) from the
    markers of the UKB geometries (ukb-atlas >= 2.0), which need the valves."""
    missing = {"LV_ENDO", "EPI", "MV", "AV"} - set(markers)
    if missing:
        raise ValueError(
            f"The method of Doste et al. needs the markers {sorted(missing)}, which are only "
            "in the UKB geometries with outflow tracts (not clipped)"
        )
    epi = [markers["EPI"][0]]
    # The LV-only geometries are closed on the RV side by the RV septum and the septal bridge
    epi += [markers[name][0] for name in ("RV_SEPTUM", "SEPTAL_BRIDGE") if name in markers]
    transformed = {
        "lv": [markers["LV_ENDO"][0]],
        "epi": epi,
        "mv": [markers["MV"][0]],
        "av": [markers["AV"][0]],
    }
    if "RV_ENDO" in markers:
        transformed |= {
            "rv": [markers["RV_ENDO"][0]],
            "tv": [markers["TV"][0]],
            "pv": [markers["PV"][0]],
        }
    return transformed


# The info.json entries that must match for ukb(reuse_mesh=True) to read an earlier mesh
REUSE_KEYS = (
    "mode",
    "std",
    "case",
    "clipped",
    "char_length_max",
    "char_length_min",
    "refine",
    "order",
    "geometry",
    "use_burns",
    "score",
    "cell_type",
)
# The value of a REUSE_KEYS entry that an older info.json does not have
REUSE_DEFAULTS = {"cell_type": "tetrahedron"}


def _coordinates(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags | None,
    cfun: dolfinx.mesh.MeshTags | None,
    markers: dict[str, tuple[int, int]],
    methods: typing.Sequence[str],
    options: dict[str, dict] | None,
) -> dict[str, dict[str, dolfinx.fem.Function]]:
    """The fields of the coordinate `methods` (:func:`compute_coordinates`), {} for none."""
    if not methods:
        return {}
    if ffun is None:
        raise ValueError("Coordinates need the facet tags of the mesh")
    return compute_coordinates(mesh, ffun, cfun, markers, methods, options)[0]


def _ldrb_fibers_and_coordinates(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags | None,
    cfun: dolfinx.mesh.MeshTags | None,
    markers: dict[str, tuple[int, int]],
    methods: typing.Sequence[str],
    options: dict[str, dict] | None,
    create_fibers: bool,
    fiber_method: str,
    **fiber_kwargs,
) -> tuple[dict[str, dolfinx.fem.Function], dict[str, dict[str, dolfinx.fem.Function]]]:
    """The rule-based fibers of fenicsx-ldrb (:func:`~cardiac_geometries.fibers.ldrb_fibers`,
    if `create_fibers`) and the fields of the coordinate `methods` (:func:`compute_coordinates`).

    No Laplace problem is solved twice: with ``"cobiveco"`` in `methods`, the Cobiveco
    computation also solves the fiber method's Laplace problems (``fiber_methods``, see
    :data:`~cardiac_geometries.fibers.FIBER_METHODS`), on the same mesh object as the
    fibers (the ``Wall`` submesh of a closed geometry, `_geometry_domain`), and the fibers take
    them from its result. Where the result lacks them (Doste needs CobivecoX, which plain
    Cobiveco is not), or where the installed fenicsx-ldrb does not take ``coordinates`` (its
    releases before that argument), the fibers solve their own.
    """
    fibers: dict[str, dolfinx.fem.Function] = {}
    fields: dict[str, dict[str, dolfinx.fem.Function]] = {}
    results: dict[str, typing.Any] = {}
    domain: Domain | None = None
    if create_fibers:
        from .fibers import check_fiber_method

        laplace = check_fiber_method(fiber_method).laplace
    if methods:
        if ffun is None:
            raise ValueError("Coordinates need the facet tags of the mesh")
        fiber_methods: tuple[str, ...] = ()
        if create_fibers and "cobiveco" in methods:
            from .fibers import _log_no_coordinates, ldrb_takes_coordinates

            if ldrb_takes_coordinates(fiber_method):
                fiber_methods = (laplace,)
            else:
                _log_no_coordinates(mesh.comm)
        domain = _geometry_domain(mesh, ffun, cfun, markers)
        fields, results = _compute_coordinates(
            mesh, ffun, cfun, markers, methods, options, fiber_methods, domain
        )
    if create_fibers:
        from .fibers import _ldrb_fibers

        coordinates = results.get("cobiveco")
        if coordinates is not None and not any(
            k.startswith(f"{laplace}/") for k in coordinates.laplace
        ):
            coordinates = None
        with dolfinx.common.Timer(TIMER_FIBERS):
            _, microstructure = _ldrb_fibers(
                mesh,
                ffun,
                markers,
                cfun,
                fiber_kwargs.pop("clipped", False),
                fiber_method,
                coordinates,
                domain if coordinates is not None else None,
                **fiber_kwargs,
            )
        fibers = microstructure._asdict()
    return fibers, fields


def _check_unit(unit: str | None) -> None:
    """Raise `ValueError` for a unit that is given and not one of :data:`UNITS`."""
    if unit is not None and unit not in UNITS:
        raise ValueError(f"unit must be one of {', '.join(UNITS)}, got {unit!r}")


def _check_hex_options(cell_type: str, coordinates: typing.Sequence[str] | None) -> None:
    """Raise, before any mesh is made, for coordinates on hexahedra with a cardiac-coordinates
    older than 0.5.0, the first release that computes them on hexahedra.

    The release is recognised by its module ``cardiac_coordinates.cells`` (new in 0.5.0), not
    by its version number, which a source checkout does not report. Without cardiac-coordinates
    at all, the coordinates raise their own `ImportError` later, as on tetrahedra."""
    import importlib.util

    if not (utils.is_hexahedral(cell_type) and coordinates):
        return
    if importlib.util.find_spec("cardiac_coordinates") is None:
        return
    if importlib.util.find_spec("cardiac_coordinates.cells") is None:
        raise ValueError(
            f"coordinates={tuple(coordinates)!r} on hexahedral meshes needs "
            "cardiac-coordinates >= 0.5.0; upgrade it with `pip install -U cardiac-coordinates`"
        )


def _check_reuse(outdir: Path, expected: dict, aha: bool, comm: MPI.Comm) -> None:
    """Check on rank 0 that `outdir` holds a mesh made with `expected`; every rank raises if not."""
    error = None
    with on_rank0(comm) as active:
        if active:
            error = _reuse_error(outdir, expected, aha)
    error = comm.bcast(error, root=0)
    if error is not None:
        kind, msg = error
        raise {"missing": FileNotFoundError, "mismatch": ValueError}[kind](msg)


def _reuse_error(outdir: Path, expected: dict, aha: bool) -> tuple[str, str] | None:
    case = expected["case"]
    msh = outdir / (f"{case}_clipped.msh" if expected["clipped"] else f"{case}.msh")
    needed = [msh, outdir / "info.json"]
    if aha:
        needed.append(outdir / f"landmarks_{case}.json")
    for path in needed:
        if not path.exists():
            return (
                "missing",
                f"reuse_mesh=True needs {path}; run ukb() once on {outdir} without reuse_mesh",
            )
    info = json.loads((outdir / "info.json").read_text())
    differ = [
        f"{key}: {info.get(key, REUSE_DEFAULTS.get(key))!r} in info.json, {expected[key]!r} now"
        for key in REUSE_KEYS
        if info.get(key, REUSE_DEFAULTS.get(key)) != expected[key]
    ]
    if differ:
        return (
            "mismatch",
            f"The mesh in {outdir} was made with other parameters ({'; '.join(differ)}); "
            "call ukb() without reuse_mesh to make a new one",
        )
    return None


def _ukb_regions(gmsh_geometry, outdir: Path, case: str, rv_regions: bool, rv_septum_fraction):
    """The AHA (and RV) region cell tags of a UKB BiV mesh, and the markers with them."""
    from .aha import _aha

    biv_aha = _aha.biv_aha

    if gmsh_geometry.ffun is None:
        raise ValueError("AHA segments need the facet tags of the mesh")
    landmarks_file = outdir / f"landmarks_{case}.json"
    if not landmarks_file.exists():
        raise ValueError(
            f"AHA segments need the landmarks in {landmarks_file}, "
            "written by ukb-atlas >= 2.2 (ukb-atlas surf)"
        )
    landmarks = json.loads(landmarks_file.read_text())
    if rv_regions:
        from .aha import _aha

        biv_regions = _aha.biv_regions

        assert rv_septum_fraction is not None
        cfun, aha_markers = biv_regions(
            gmsh_geometry.mesh,
            gmsh_geometry.ffun,
            gmsh_geometry.markers,
            landmarks,
            rv_septum_fraction=rv_septum_fraction,
        )
    else:
        cfun, aha_markers = biv_aha(
            gmsh_geometry.mesh, gmsh_geometry.ffun, gmsh_geometry.markers, landmarks
        )
    # The AHA tags replace the cell tags
    markers = {k: v for k, v in gmsh_geometry.markers.items() if v[1] != 3} | aha_markers
    return cfun, markers


def ukb(
    outdir: str | Path,
    mode: int = -1,
    std: float = 1.5,
    case: str = "ED",
    char_length_max: float = 5.0,
    char_length_min: float = 5.0,
    fiber_angle_endo: float | None = None,
    fiber_angle_epi: float | None = None,
    create_fibers: bool = True,
    fiber_space: str = "P_1",
    clipped: bool = False,
    use_burns: bool = False,
    burns_path: Path | None = None,
    refine: int = 0,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    geometry: str = "biv",
    fiber_method: str | None = None,
    io_backend: str = DEFAULT_IO_BACKEND,
    aha: bool = False,
    rv_regions: bool = False,
    rv_septum_fraction: float | None = None,
    reuse_mesh: bool = False,
    score: typing.Sequence[float] | None = None,
    coordinates: typing.Sequence[str] | None = None,
    coordinates_options: dict[str, dict] | None = None,
    scale: float = 1.0,
    unit: str | None = None,
    fiber_angles: Mapping[str, Any] | None = None,
    cell_type: str = "tetrahedron",
) -> Geometry:
    """Create a mesh from the UK-Biobank atlas using
    the ukb-atlas package.

    Parameters
    ----------
    outdir : str | Path
        Directory where to save the results.
    mode : int, optional
        Mode for the UKB mesh, by default -1
    std : float, optional
        Standard deviation for the UKB mesh, by default 1.5
    case : str, optional
        Case for the UKB mesh (either "ED" or "ES"), by default "ED"
    char_length_max : float, optional
        Maximum characteristic length of the mesh, by default 2.0
    char_length_min : float, optional
        Minimum characteristic length of the mesh, by default 2.0
    fiber_angle_endo : float | None, optional
        Fiber angle for the endocardium, by default None, meaning 60
    fiber_angle_epi : float | None, optional
        Fiber angle for the epicardium, by default None, meaning -60
    create_fibers : bool, optional
        If True create rule-based fibers, by default True
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    clipped : bool, optional
        If True create a clipped mesh: the base cut flat below the valves. For the "biv" and
        "lv" geometries, in tetrahedra and hexahedra. By default False
    use_burns : bool
        If true, use the atlas from Richard Burns to generate the surfaces.
        This will override the `all` parameter and use the burns atlas instead.
    burns_path : Path | None
        Path to the burns atlas file. This will be a .mat file which will be loaded
        using scipy.io.loadmat. This needs to be specified if `use_burns`.
    refine : int, optional
        Number of times to refine the surfaces of the atlas before meshing,
        placing the new nodes on smooth surfaces through the nodes of the atlas.
        This makes meshes of higher order more accurate, by default 0
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are ukb-atlas's native hexahedral meshes,
        for the "biv" and "lv" geometries (also clipped), up to order 2; see
        ``docs/hexahedral.md`` for what works on them. `char_length_max` and
        `char_length_min` apply to tetrahedra only. By default "tetrahedron"
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    geometry : str, optional
        Which geometry to create: biventricular ("biv") or LV only ("lv"), with
        open valves, or with the valves closed by caps ("biv-closed", "lv-closed").
        The closed geometries also mesh the cavities, which are marked as
        "LV_CAVITY" and "RV_CAVITY" in the cell tags, while the myocardium is
        marked as "Wall". Fibers are only created in the wall. By default "biv".
    fiber_method : str | None, optional
        Rule-based method for the fibers: "doste" for the method of Doste et al.
        (2019), which handles the outflow tracts, or "ldrb" for the method of
        Bayer et al. (2012). With "doste", `fiber_angle_endo` and
        `fiber_angle_epi` are the angles in the LV, while the RV and outflow
        tracts get the angles from the paper. By default "doste", or "ldrb" for
        clipped meshes, which have no outflow tracts.
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    aha : bool, optional
        If True, the cell tags are the 17 AHA segments of the LV, the RV free wall
        ("RV") and the LV above the mitral plane ("LVOT"), see
        :func:`cardiac_coordinates.aha.biv_aha`. Only for the "biv" geometry (not
        clipped), and it needs ukb-atlas >= 2.2 for the landmarks. By default False
    rv_regions : bool, optional
        If True (with `aha`), the RV is divided into the 15 regions of Zhong et al.
        (2012) (tags 18-32) and the septum is split between the LV and the RV by a
        transventricular Laplace solution; the LV above the mitral plane is 33. See
        :func:`cardiac_coordinates.aha.biv_regions`. By default False
    rv_septum_fraction : float | None, optional
        With `rv_regions`, the share of the septum, in the transventricular coordinate
        from the RV side, that belongs to the RV, in [0, 1]: 0 gives the whole septum to
        the LV, 1 to the RV, 0.5 splits it at the middle (Cobiveco) and 1/3 approximates
        Doste et al. (2019). Only allowed with `rv_regions`. By default None, meaning 0.5
    reuse_mesh : bool, optional
        If True, do not run ukb-atlas but read the mesh (and the landmarks) that an
        earlier call wrote to `outdir`. The earlier call's ``info.json`` must have the
        same `mode`, `std`, `case`, `clipped`, `char_length_max`, `char_length_min`,
        `refine`, `order`, `geometry`, `use_burns` and `score`, otherwise a ValueError is raised;
        a missing file raises a FileNotFoundError. The fiber and region arguments may
        differ. By default False (always make a new mesh)
    score : Sequence[float] | None, optional
        PCA scores of the shape, in standard deviations, one per mode from mode 0 (passed to
        ukb-atlas as ``--score``). When given they replace `mode` and `std`, so shapes that
        combine several modes can be made. By default None
    coordinates : Sequence[str], optional
        Ventricular coordinates to compute with cardiac-coordinates and save with the
        geometry (``Geometry.coordinates``): ``"cobiveco"`` (CobivecoX with the four valve
        planes, Cobiveco on a flat base; biventricular meshes only) and/or ``"uvc"`` (UVC,
        biventricular or LV-only). On a closed geometry they are computed on the wall and are
        0 inside the cavities. See :mod:`cardiac_geometries.coordinates`. By default none
    coordinates_options : dict[str, dict] | None, optional
        Per method, keyword arguments of its ``compute`` in cardiac-coordinates, e.g.
        ``{"uvc": {"septum_point": [0, 1, 0]}}``; ``"markers"`` replaces the markers. By
        default None
    scale : float, optional
        Factor that every coordinate is multiplied by, applied last (after the regions, whose
        landmarks are in mm, and the fibers, which a uniform scaling does not change). Needs
        `unit` when it is not 1. Recorded as ``info["scale"]``. By default 1.0
    unit : str | None, optional
        Unit of the coordinates after scaling, one of "m", "cm" or "mm", which the geometry
        file records. By default None, meaning "mm" (the atlas's), and required when `scale`
        is not 1
    fiber_angles : Mapping[str, Any] | None, optional
        The twelve angles of fenicsx-ldrb in degrees (see
        :func:`cardiac_geometries.fibers.angles.resolve_ldrb_angles`; a missing one takes
        its default). It implies the "ldrb" method, and is refused with
        ``create_fibers=False``, `fiber_angle_endo`, `fiber_angle_epi` and
        ``fiber_method="doste"``. The resolved
        angles are recorded as ``info["fiber_angles"]``. By default None

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    Notes
    -----
    The stages are timed with the dolfinx timers in ``UKB_TIMERS``: meshing with
    ukb-atlas, reading the mesh, the regions (only with `aha`), the fibers (which
    contain fenicsx-ldrb's own timers) and saving every file written after the fibers.

    """
    _check_unit(unit)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be a positive number, got {scale!r}")
    if scale != 1.0 and unit is None:
        raise ValueError("scale needs unit= (one of " + ", ".join(UNITS) + ")")
    unit = "mm" if unit is None else unit
    resolved_angles = None
    if fiber_angles is not None:
        if not create_fibers:
            raise ValueError(
                "fiber_angles are the angles of the fibers, so they cannot be given with "
                "create_fibers=False"
            )
        if fiber_angle_endo is not None or fiber_angle_epi is not None:
            raise ValueError("fiber_angles cannot be combined with fiber_angle_endo or _epi")
        if fiber_method == "doste":
            raise ValueError("fiber_angles are the angles of the 'ldrb' method, not 'doste'")
        from .fibers.angles import resolve_ldrb_angles

        resolved_angles = resolve_ldrb_angles(fiber_angles)
        fiber_method = "ldrb"
    fiber_angle_endo = 60 if fiber_angle_endo is None else fiber_angle_endo
    fiber_angle_epi = -60 if fiber_angle_epi is None else fiber_angle_epi
    if geometry not in UKB_GEOMETRIES:
        raise ValueError(f"Unknown geometry {geometry!r}, expected one of {UKB_GEOMETRIES}")
    coordinates = check_methods(coordinates)
    utils.mesh_options(cell_type, order=order)
    _check_hex_options(cell_type, coordinates)
    if utils.is_hexahedral(cell_type) and geometry not in UKB_HEX_GEOMETRIES:
        raise ValueError(
            "hexahedral meshes are supported for the 'biv' and 'lv' geometries (also clipped), "
            f"not {geometry!r}"
        )
    if clipped and geometry not in ("biv", "lv"):
        raise ValueError("Clipping is only supported for the 'biv' and 'lv' geometries")
    if fiber_method is None:
        fiber_method = "ldrb" if clipped else "doste"
    from .fibers import check_fiber_method

    check_fiber_method(fiber_method)
    if clipped and fiber_method == "doste":
        raise ValueError("The 'doste' fiber method needs the outflow tracts, use 'ldrb'")
    if aha and (geometry != "biv" or clipped):
        raise ValueError("AHA segments are only supported for the 'biv' geometry (not clipped)")
    if rv_regions and not aha:
        raise ValueError("rv_regions needs aha=True")
    if rv_septum_fraction is not None and not rv_regions:
        raise ValueError("rv_septum_fraction is only used with rv_regions=True")
    if rv_regions:
        rv_septum_fraction = 0.5 if rv_septum_fraction is None else float(rv_septum_fraction)
        if not 0.0 <= rv_septum_fraction <= 1.0:
            raise ValueError(f"rv_septum_fraction must be in [0, 1], got {rv_septum_fraction}")

    try:
        import ukb.cli
    except ImportError as e:
        msg = (
            "To create the UKB mesh you need to install the ukb package "
            "which you can install with pip install ukb-atlas"
        )
        raise ImportError(msg) from e

    if score is not None:
        score = [float(s) for s in score]

    if reuse_mesh:
        _check_reuse(
            Path(outdir),
            dict(
                mode=mode,
                std=std,
                case=case,
                clipped=clipped,
                char_length_max=char_length_max,
                char_length_min=char_length_min,
                refine=refine,
                order=order,
                geometry=geometry,
                use_burns=use_burns,
                score=score,
                cell_type=cell_type,
            ),
            aha=aha,
            comm=comm,
        )
    else:
        with dolfinx.common.Timer(TIMER_MESH):
            with on_rank0(comm) as active:
                if active:
                    surf_args = [
                        "surf",
                        str(outdir),
                        "--mode",
                        str(mode),
                        "--std",
                        str(std),
                        "--case",
                        case,
                        "--geometry",
                        geometry,
                        "--refine",
                        str(refine),
                    ]
                    if use_burns:
                        surf_args.extend(["--use-burns", "--burns-path", str(burns_path)])
                    if score is not None:
                        surf_args.extend(["--score", *map(str, score)])

                    ukb.cli.main(surf_args)
                    mesh_args = [
                        "mesh",
                        str(outdir),
                        "--case",
                        case,
                        "--char_length_max",
                        str(char_length_max),
                        "--char_length_min",
                        str(char_length_min),
                        "--order",
                        str(order),
                    ]
                    if clipped:
                        ukb.cli.main(["clip", str(outdir), "--case", case, "--smooth"])
                        mesh_args.append("--clipped")
                    if utils.is_hexahedral(cell_type):
                        mesh_args.extend(["--cell-type", "hex"])

                    ukb.cli.main(mesh_args)
    outdir = Path(outdir)
    if clipped:
        mesh_name = outdir / f"{case}_clipped.msh"
    else:
        mesh_name = outdir / f"{case}.msh"

    with dolfinx.common.Timer(TIMER_READ_MESH):
        gmsh_geometry = utils.gmsh2dolfin(
            comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
        )
    info = {
        "mode": mode,
        "std": std,
        "case": case,
        "char_length_max": char_length_max,
        "char_length_min": char_length_min,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "cardiac_geometry_version": __version__,
        "mesh_type": "ukb",
        "order": order,
        "cell_type": cell_type,
        "geometry": geometry,
        "fiber_method": fiber_method,
        "refine": refine,
        "clipped": clipped,
        "timestamp": datetime.datetime.now().isoformat(),
        "use_burns": use_burns,
        "score": score,
        "ghost_mode": ghost_mode.name,
        "aha": aha,
        "rv_regions": rv_regions,
        "rv_septum_fraction": rv_septum_fraction,
        "scale": scale,
    }
    if resolved_angles is not None:
        info["fiber_angles"] = resolved_angles
    cfun, markers = gmsh_geometry.cfun, gmsh_geometry.markers
    if aha:
        with dolfinx.common.Timer(TIMER_REGIONS):
            cfun, markers = _ukb_regions(
                gmsh_geometry, outdir, case, rv_regions, rv_septum_fraction
            )

    if resolved_angles is not None:
        angles: dict[str, Any] = dict(resolved_angles)
    else:
        angles = {"alpha_endo_lv": fiber_angle_endo, "alpha_epi_lv": fiber_angle_epi}
        if fiber_method == "ldrb":
            angles |= {"beta_endo_lv": 0, "beta_epi_lv": 0}
    fibers, coordinate_fields = _ldrb_fibers_and_coordinates(
        gmsh_geometry.mesh,
        gmsh_geometry.ffun,
        gmsh_geometry.cfun,
        gmsh_geometry.markers,
        coordinates,
        coordinates_options,
        create_fibers=create_fibers,
        fiber_method=fiber_method,
        clipped=clipped,
        fiber_space=fiber_space,
        **angles,
    )

    if scale != 1.0:
        gmsh_geometry.mesh.geometry.x[:] *= scale
    with dolfinx.common.Timer(TIMER_SAVE):
        save_geometry(
            unit=unit,
            path=geometry_path(outdir, io_backend),
            mesh=gmsh_geometry.mesh,
            markers=markers,
            info=info,
            cfun=cfun,
            ffun=gmsh_geometry.ffun,
            efun=gmsh_geometry.efun,
            vfun=gmsh_geometry.vfun,
            f0=fibers.get("f0", None),
            s0=fibers.get("s0", None),
            n0=fibers.get("n0", None),
            coordinates=coordinate_fields,
        )
        # Written last, so a folder with info.json holds a complete result (see reuse_mesh)
        with on_rank0(comm) as active:
            if active:
                (outdir / "markers.json").write_text(json.dumps(markers, default=utils.json_serial))
                (outdir / "info.json").write_text(json.dumps(info, default=utils.json_serial))
    # geo = Geometry.from_folder(comm=comm, folder=outdir, ghost_mode=ghost_mode)
    # return geo
    return Geometry(
        unit=unit,
        mesh=gmsh_geometry.mesh,
        markers=markers,
        cfun=cfun,
        ffun=gmsh_geometry.ffun,
        efun=gmsh_geometry.efun,
        vfun=gmsh_geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
        info=info,
        coordinates=coordinate_fields,
    )


def biv_ellipsoid(
    outdir: str | Path,
    char_length: float = 0.5,
    base_cut_z: float = 1.0,
    box_size: float = 20.0,  # Size of the cutting box
    rv_wall_thickness: float = 0.4,  # cm
    lv_wall_thickness: float = 0.5,  # cm
    rv_offset_x: float = 1.0,
    lv_radius_x: float = 2.2,
    lv_radius_y: float = 2.2,
    lv_radius_z: float = 4.5,
    rv_radius_x: float = 3.2,
    rv_radius_y: float = 2.3,
    rv_radius_z: float = 4.3,
    create_fibers: bool = False,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "cm",
    io_backend: str = DEFAULT_IO_BACKEND,
    coordinates: typing.Sequence[str] | None = None,
    coordinates_options: dict[str, dict] | None = None,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create BiV ellipsoidal geometry

    Parameters
    ----------
    outdir : str | Path
        Directory where to save the results.
    char_length : float, optional
        Characteristic length of mesh, by default 0.5
    box_size : float, optional
        Size of the cutting box, by default 20.0
    lv_radius_x : float, optional
        Radius of the left ventricle in the x-direction, by default 2.2
    lv_radius_y : float, optional
        Radius of the left ventricle in the y-direction, by default 2.2
    lv_radius_z : float, optional
        Radius of the left ventricle in the z-direction, by default 4.5
    rv_radius_x : float, optional
        Radius of the right ventricle in the x-direction, by default 3.2
    rv_radius_y : float, optional
        Radius of the right ventricle in the y-direction, by default 2.3
    rv_radius_z : float, optional
        Radius of the right ventricle in the z-direction, by default 4.3
    create_fibers : bool, optional
        If True create rule-based fibers with fenicsx-ldrb (the method of Bayer et al. 2012),
        by default False
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are native structured
        meshes from cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on
        them. By default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "cm"
    coordinates : Sequence[str], optional
        Ventricular coordinates to compute with cardiac-coordinates and save with the
        geometry (``Geometry.coordinates``): ``"cobiveco"`` (CobivecoX with the four valve
        planes, Cobiveco on a flat base; biventricular meshes only) and/or ``"uvc"`` (UVC,
        biventricular or LV-only). On a closed geometry they are computed on the wall and are
        0 inside the cavities. See :mod:`cardiac_geometries.coordinates`. By default none
    coordinates_options : dict[str, dict] | None, optional
        Per method, keyword arguments of its ``compute`` in cardiac-coordinates, e.g.
        ``{"uvc": {"septum_point": [0, 1, 0]}}``; ``"markers"`` replaces the markers. By
        default None

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=3)
    coordinates = check_methods(coordinates)
    _check_hex_options(cell_type, coordinates)
    outdir = Path(outdir)
    mesh_name = outdir / "biv_ellipsoid.msh"
    info = {
        "char_length": char_length,
        "base_cut_z": base_cut_z,
        "box_size": box_size,
        "rv_wall_thickness": rv_wall_thickness,
        "lv_wall_thickness": lv_wall_thickness,
        "rv_offset_x": rv_offset_x,
        "lv_radius_x": lv_radius_x,
        "lv_radius_y": lv_radius_y,
        "lv_radius_z": lv_radius_z,
        "rv_radius_x": rv_radius_x,
        "rv_radius_y": rv_radius_y,
        "rv_radius_z": rv_radius_z,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "mesh_type": "biv_ellipsoid",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            cgc.biv_ellipsoid(
                mesh_name=mesh_name.as_posix(),
                char_length=char_length,
                base_cut_z=base_cut_z,
                box_size=box_size,
                rv_wall_thickness=rv_wall_thickness,
                lv_wall_thickness=lv_wall_thickness,
                rv_offset_x=rv_offset_x,
                lv_radius_x=lv_radius_x,
                lv_radius_y=lv_radius_y,
                lv_radius_z=lv_radius_z,
                rv_radius_x=rv_radius_x,
                rv_radius_y=rv_radius_y,
                rv_radius_z=rv_radius_z,
                verbose=verbose,
                order=order,
                **opts,
            )
    geometry = utils.gmsh2dolfin(
        comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
    )

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)
    fibers, coordinate_fields = _ldrb_fibers_and_coordinates(
        geometry.mesh,
        geometry.ffun,
        geometry.cfun,
        geometry.markers,
        coordinates,
        coordinates_options,
        create_fibers=create_fibers,
        fiber_method="ldrb",
        alpha_endo_lv=fiber_angle_endo,
        alpha_epi_lv=fiber_angle_epi,
        beta_endo_lv=0,
        beta_epi_lv=0,
        fiber_space=fiber_space,
    )

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        info=info,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
        coordinates=coordinate_fields,
    )

    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
        info=info,
        coordinates=coordinate_fields,
    )


def lv_ellipsoid(
    outdir: Path | str,
    r_short_endo: float = 7.0,
    r_short_epi: float = 10.0,
    r_long_endo: float = 17.0,
    r_long_epi: float = 20.0,
    psize_ref: float = 3,
    mu_apex_endo: float = -math.pi,
    mu_base_endo: float = -math.acos(5 / 17),
    mu_apex_epi: float = -math.pi,
    mu_base_epi: float = -math.acos(5 / 20),
    create_fibers: bool = False,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    fiber_transmural: str = "analytic",
    aha: bool = False,
    dmu_factor: float = 1 / 4,
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    coordinates: typing.Sequence[str] | None = None,
    coordinates_options: dict[str, dict] | None = None,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create an LV ellipsoidal geometry

    Parameters
    ----------
    outdir : Optional[Path], optional
        Directory where to save the results.
    r_short_endo : float, optional
        Shortest radius on the endocardium layer, by default 7.0
    r_short_epi : float, optional
       Shortest radius on the epicardium layer, by default 10.0
    r_long_endo : float, optional
        Longest radius on the endocardium layer, by default 17.0
    r_long_epi : float, optional
        Longest radius on the epicardium layer, by default 20.0
    psize_ref : float, optional
        The reference point size (smaller values yield as finer mesh, by default 3
    mu_apex_endo : float, optional
        Angle for the endocardial apex, by default -math.pi
    mu_base_endo : float, optional
        Angle for the endocardial base, by default -math.acos(5 / 17)
    mu_apex_epi : float, optional
        Angle for the epicardial apex, by default -math.pi
    mu_base_epi : float, optional
        Angle for the epicardial apex, by default -math.acos(5 / 20)
    create_fibers : bool, optional
        If True create analytic fibers, by default False
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    fiber_transmural : str, optional
        The transmural coordinate the fiber angle varies linearly in: "analytic",
        the coordinate of the ellipsoid itself, as in the benchmark of Land et al.
        (2015), or "laplace", the solution of a Laplace problem between ENDO and EPI
        (the only choice before 0.26). See
        `cardiac_geometries.fibers.lv_ellipsoid.create_microstructure`. By default
        "analytic"
    aha : bool, optional
        If True create 17-segment AHA regions
    dmu_factor : float, optional
        Factor to determine the aha segmentation width, by default 1/4
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are native structured
        meshes from cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on
        them. By default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "mm"
    coordinates : Sequence[str], optional
        Ventricular coordinates to compute with cardiac-coordinates and save with the
        geometry (``Geometry.coordinates``): ``"cobiveco"`` (CobivecoX with the four valve
        planes, Cobiveco on a flat base; biventricular meshes only) and/or ``"uvc"`` (UVC,
        biventricular or LV-only). On a closed geometry they are computed on the wall and are
        0 inside the cavities. See :mod:`cardiac_geometries.coordinates`. By default none
    coordinates_options : dict[str, dict] | None, optional
        Per method, keyword arguments of its ``compute`` in cardiac-coordinates, e.g.
        ``{"uvc": {"septum_point": [0, 1, 0]}}``; ``"markers"`` replaces the markers. By
        default None

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=3)
    if fiber_transmural not in ("analytic", "laplace"):
        raise ValueError(
            f"Unknown fiber_transmural {fiber_transmural!r}, expected 'analytic' or 'laplace'"
        )
    coordinates = check_methods(coordinates)
    _check_hex_options(cell_type, coordinates)

    outdir = Path(outdir)
    mesh_name = outdir / "lv_ellipsoid.msh"
    info = {
        "r_short_endo": r_short_endo,
        "r_short_epi": r_short_epi,
        "r_long_endo": r_long_endo,
        "r_long_epi": r_long_epi,
        "psize_ref": psize_ref,
        "mu_apex_endo": mu_apex_endo,
        "mu_base_endo": mu_base_endo,
        "mu_apex_epi": mu_apex_epi,
        "mu_base_epi": mu_base_epi,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "fiber_transmural": fiber_transmural,
        "aha": aha,
        "dmu_factor": dmu_factor,
        "mesh_type": "lv_ellipsoid",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            cgc.lv_ellipsoid(
                mesh_name=mesh_name.as_posix(),
                r_short_endo=r_short_endo,
                r_short_epi=r_short_epi,
                r_long_endo=r_long_endo,
                r_long_epi=r_long_epi,
                mu_base_endo=mu_base_endo,
                mu_base_epi=mu_base_epi,
                mu_apex_endo=mu_apex_endo,
                mu_apex_epi=mu_apex_epi,
                psize_ref=psize_ref,
                verbose=verbose,
                order=order,
                **opts,
            )

    geometry = utils.gmsh2dolfin(
        comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
    )

    kwargs: dict[str, dolfinx.mesh.MeshTags | dolfinx.fem.Function | None] = {"cfun": geometry.cfun}
    if aha:
        from .aha import _aha

        lv_aha = _aha.lv_aha

        aha_func, markers = lv_aha(
            mesh=geometry.mesh,
            r_long_endo=r_long_endo,
            r_short_endo=r_short_endo,
            mu_base=mu_base_endo,
            dmu_factor=dmu_factor,
        )
        aha_func.name = "Cell tags"

        kwargs["cfun"] = aha_func

        for k, v in geometry.markers.items():
            # Add all markers except the volume markers
            if v[0] != 3:
                markers[k] = v

    else:
        markers = geometry.markers

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(markers, f, default=utils.json_serial)

    if create_fibers:
        from .fibers.lv_ellipsoid import create_microstructure

        system = create_microstructure(
            mesh=geometry.mesh,
            ffun=geometry.ffun,
            markers=geometry.markers,
            function_space=fiber_space,
            r_short_endo=r_short_endo,
            r_short_epi=r_short_epi,
            r_long_endo=r_long_endo,
            r_long_epi=r_long_epi,
            alpha_endo=fiber_angle_endo,
            alpha_epi=fiber_angle_epi,
            transmural=fiber_transmural,
        )
        kwargs["f0"] = system.f0
        kwargs["s0"] = system.s0
        kwargs["n0"] = system.n0

    cfun = kwargs.get("cfun", None)
    assert cfun is None or isinstance(cfun, dolfinx.mesh.MeshTags)
    f0 = kwargs.get("f0", None)
    assert f0 is None or isinstance(f0, dolfinx.fem.Function)
    s0 = kwargs.get("s0", None)
    assert s0 is None or isinstance(s0, dolfinx.fem.Function)
    n0 = kwargs.get("n0", None)
    assert n0 is None or isinstance(n0, dolfinx.fem.Function)

    coordinate_fields = _coordinates(
        geometry.mesh,
        geometry.ffun,
        geometry.cfun,
        geometry.markers,
        coordinates,
        coordinates_options,
    )

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=markers,
        info=info,
        cfun=cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=f0,
        s0=s0,
        n0=n0,
        coordinates=coordinate_fields,
    )
    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=f0,
        s0=s0,
        n0=n0,
        info=info,
        coordinates=coordinate_fields,
    )


def lv_ellipsoid_2D(
    outdir: Path | str,
    r_short_endo: float = 7.0,
    r_short_epi: float = 10.0,
    r_long_endo: float = 17.0,
    r_long_epi: float = 20.0,
    psize_ref: float = 3,
    mu_apex_endo: float = math.pi,
    mu_base_endo: float = math.acos(5 / 17),
    mu_apex_epi: float = math.pi,
    mu_base_epi: float = math.acos(5 / 20),
    create_fibers: bool = False,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create the meridian of an LV ellipsoid, for axisymmetric problems

    The mesh lies in the plane z = 0, with the long axis along x and the radial
    direction along y, and has geometric dimension 2. The angles mu must be in
    [0, pi] so that y = r_short sin(mu) >= 0: unlike `lv_ellipsoid`, whose
    default angles are negative, the defaults here give the same ellipsoid
    with the meridian in the upper half plane. ``APEX`` marks
    the segment of the axis between the two apices, where an axisymmetric
    problem needs its symmetry condition.

    The fibers have three components: the axial, the radial and the
    circumferential one. The fiber angle varies linearly in the transmural
    coordinate of the ellipsoid itself (see
    `cardiac_geometries.fibers.lv_ellipsoid.transmural_coordinate`), as a
    planar Laplace problem on the meridian is not the axisymmetric one.

    Parameters
    ----------
    outdir : Optional[Path], optional
        Directory where to save the results.
    r_short_endo : float, optional
        Shortest radius on the endocardium layer, by default 7.0
    r_short_epi : float, optional
       Shortest radius on the epicardium layer, by default 10.0
    r_long_endo : float, optional
        Longest radius on the endocardium layer, by default 17.0
    r_long_epi : float, optional
        Longest radius on the epicardium layer, by default 20.0
    psize_ref : float, optional
        The reference point size (smaller values yield as finer mesh, by default 3
    mu_apex_endo : float, optional
        Angle for the endocardial apex, by default math.pi
    mu_base_endo : float, optional
        Angle for the endocardial base, by default math.acos(5 / 17)
    mu_apex_epi : float, optional
        Angle for the epicardial apex, by default math.pi
    mu_base_epi : float, optional
        Angle for the epicardial base, by default math.acos(5 / 20)
    create_fibers : bool, optional
        If True create analytic fibers, by default False
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" (triangles) or "hexahedron" (quadrilaterals); "triangle" and
        "quadrilateral" are accepted too. Quadrilaterals are native structured meshes from
        cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on them. By
        default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "mm"

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=2)

    for name, mu in [
        ("mu_apex_endo", mu_apex_endo),
        ("mu_base_endo", mu_base_endo),
        ("mu_apex_epi", mu_apex_epi),
        ("mu_base_epi", mu_base_epi),
    ]:
        if not 0.0 <= mu <= math.pi:
            raise ValueError(
                f"{name} = {mu} is not in [0, pi], so the meridian would not be at y >= 0"
            )

    outdir = Path(outdir)
    mesh_name = outdir / "lv_ellipsoid_2D.msh"
    info = {
        "r_short_endo": r_short_endo,
        "r_short_epi": r_short_epi,
        "r_long_endo": r_long_endo,
        "r_long_epi": r_long_epi,
        "psize_ref": psize_ref,
        "mu_apex_endo": mu_apex_endo,
        "mu_base_endo": mu_base_endo,
        "mu_apex_epi": mu_apex_epi,
        "mu_base_epi": mu_base_epi,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "mesh_type": "lv_ellipsoid_2D",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            cgc.lv_ellipsoid_2D(
                mesh_name=mesh_name.as_posix(),
                r_short_endo=r_short_endo,
                r_short_epi=r_short_epi,
                r_long_endo=r_long_endo,
                r_long_epi=r_long_epi,
                mu_base_endo=mu_base_endo,
                mu_base_epi=mu_base_epi,
                mu_apex_endo=mu_apex_endo,
                mu_apex_epi=mu_apex_epi,
                psize_ref=psize_ref,
                verbose=verbose,
                order=order,
                **opts,
            )

    geometry = utils.gmsh2dolfin(
        comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, gdim=2, write_xdmf=False
    )

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)

    f0 = s0 = n0 = None
    if create_fibers:
        from .fibers.lv_ellipsoid import create_microstructure

        system = create_microstructure(
            mesh=geometry.mesh,
            ffun=geometry.ffun,
            markers=geometry.markers,
            function_space=fiber_space,
            r_short_endo=r_short_endo,
            r_short_epi=r_short_epi,
            r_long_endo=r_long_endo,
            r_long_epi=r_long_epi,
            alpha_endo=fiber_angle_endo,
            alpha_epi=fiber_angle_epi,
            transmural="analytic",
        )
        f0, s0, n0 = system.f0, system.s0, system.n0

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=geometry.markers,
        info=info,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        vfun=geometry.vfun,
        f0=f0,
        s0=s0,
        n0=n0,
    )
    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        vfun=geometry.vfun,
        f0=f0,
        s0=s0,
        n0=n0,
        info=info,
    )


def slab_dolfinx(
    comm,
    outdir: Path,
    lx: float = 20.0,
    ly: float = 7.0,
    lz: float = 3.0,
    dx: float = 1.0,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    cell_type: str = "tetrahedron",
) -> utils.GMshGeometry:
    _check_unit(unit)
    utils.mesh_options(cell_type)
    mesh = dolfinx.mesh.create_box(
        comm,
        [[0.0, 0.0, 0.0], [lx, ly, lz]],
        [int(lx / dx), int(ly / dx), int(lz / dx)],
        dolfinx.mesh.CellType[cell_type],
        ghost_mode=ghost_mode,
    )
    mesh.name = "Mesh"
    fdim = mesh.topology.dim - 1
    x0_facets = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[0], 0))
    x1_facets = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[0], lx))
    y0_facets = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[1], 0))
    y1_facets = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[1], ly))
    z0_facets = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[2], 0))
    z1_facets = dolfinx.mesh.locate_entities_boundary(mesh, fdim, lambda x: np.isclose(x[2], lz))

    # Concatenate and sort the arrays based on facet indices.
    # Left facets marked with 1, right facets with two
    marked_facets = np.hstack([x0_facets, x1_facets, y0_facets, y1_facets, z0_facets, z1_facets])

    marked_values = np.hstack(
        [
            np.full_like(x0_facets, 1),
            np.full_like(x1_facets, 2),
            np.full_like(y0_facets, 3),
            np.full_like(y1_facets, 4),
            np.full_like(z0_facets, 5),
            np.full_like(z1_facets, 6),
        ],
    )
    sorted_facets = np.argsort(marked_facets)
    ft = dolfinx.mesh.meshtags(
        mesh,
        fdim,
        marked_facets[sorted_facets],
        marked_values[sorted_facets],
    )
    ft.name = "Facet tags"
    markers = {
        "X0": (1, 2),
        "X1": (2, 2),
        "Y0": (3, 2),
        "Y1": (4, 2),
        "Z0": (5, 2),
        "Z1": (6, 2),
    }

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=mesh,
        markers=markers,
        cfun=None,
        ffun=ft,
        efun=None,
        vfun=None,
    )

    return utils.GMshGeometry(
        mesh=mesh,
        markers=markers,
        cfun=None,
        ffun=ft,
        efun=None,
        vfun=None,
    )


def slab(
    outdir: Path | str,
    lx: float = 20.0,
    ly: float = 7.0,
    lz: float = 3.0,
    dx: float = 1.0,
    create_fibers: bool = True,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    verbose: bool = False,
    use_dolfinx: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create slab geometry

    Parameters
    ----------
    outdir : Optional[Path], optional
        Directory where to save the results.
    lx : float, optional
        Length of slab the x-direction, by default 20.0
    ly : float, optional
        Length of slab the x-direction, by default 7.0
    lz : float, optional
        Length of slab the z-direction, by default 3.0
    dx : float, optional
        Element size, by default 1.0
    create_fibers : bool, optional
        If True create analytic fibers, by default True
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    verbose : bool, optional
        If True print information from gmsh, by default False
    use_dolfinx : bool, optional
        If True use dolfinx to create the mesh, by default False (gmsh)
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are native structured
        meshes from cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on
        them. By default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "mm"

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=3)
    if use_dolfinx and order != 1:
        raise ValueError("Meshes of higher order are only supported with gmsh (use_dolfinx=False)")
    if use_dolfinx:
        if mesh_backend is not None:
            raise ValueError("mesh_backend does not apply to use_dolfinx=True")
        opts["mesh_backend"] = None

    outdir = Path(outdir)
    mesh_name = outdir / "slab.msh"
    info = {
        "Lx": lx,
        "Ly": ly,
        "Lz": lz,
        "dx": dx,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "mesh_type": "slab",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            if not use_dolfinx:
                cgc.slab(
                    mesh_name=mesh_name.as_posix(),
                    lx=lx,
                    ly=ly,
                    lz=lz,
                    dx=dx,
                    verbose=verbose,
                    order=order,
                    **opts,
                )

    if use_dolfinx:
        geometry = slab_dolfinx(
            comm=comm,
            outdir=outdir,
            lx=lx,
            ly=ly,
            lz=lz,
            dx=dx,
            ghost_mode=ghost_mode,
            io_backend=io_backend,
            unit=unit,
            cell_type=cell_type,
        )

    else:
        geometry = utils.gmsh2dolfin(
            comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
        )

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)

    fibers = {}
    if create_fibers:
        from .fibers.slab import create_microstructure

        assert geometry.ffun is not None
        system = create_microstructure(
            mesh=geometry.mesh,
            ffun=geometry.ffun,
            markers=geometry.markers,
            function_space=fiber_space,
            alpha_endo=fiber_angle_endo,
            alpha_epi=fiber_angle_epi,
        )
        fibers = {"f0": system.f0, "s0": system.s0, "n0": system.n0}

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=geometry.markers,
        info=info,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
    )
    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
        info=info,
    )


def slab_in_bath(
    outdir: Path | str,
    lx: float = 1.0,
    ly: float = 0.01,
    lz: float = 0.5,
    bx: float = 0.0,
    by: float = 0.0,
    bz: float = 0.1,
    dx: float = 0.001,
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str | None = None,
    io_backend: str = DEFAULT_IO_BACKEND,
) -> Geometry:
    """Create slab geometry

    Parameters
    ----------
    outdir : Path
        Directory where to save the results.
    lx : float, optional
        Length of slab the x-direction, by default 1.0
    ly : float, optional
        Length of slab the x-direction, by default 0.5
    lz : float, optional
        Length of slab the z-direction, by default 0.01
    bx : float, optional
        Thickness of bath the x-direction, by default 0.0
    by : float, optional
        Thickness of bath the x-direction, by default 0.0
    bz : float, optional
        Thickness of bath the z-direction, by default 0.1
    dx : float, optional
        Element size, by default 0.001
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str | None, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default None: no unit is recorded, and ``geox check`` reports that

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    warnings.warn(
        "slab_in_bath is deprecated and will be removed", DeprecationWarning, stacklevel=2
    )
    _check_unit(unit)

    outdir = Path(outdir)
    mesh_name = outdir / "slab_in_bath.msh"
    info = {
        "lx": lx,
        "ly": ly,
        "lz": lz,
        "bx": bx,
        "by": by,
        "bz": bz,
        "dx": dx,
        "mesh_type": "slab-bath",
        "order": order,
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            cgc.slab_in_bath(
                mesh_name=mesh_name.as_posix(),
                lx=lx,
                ly=ly,
                lz=lz,
                bx=bx,
                by=by,
                bz=bz,
                dx=dx,
                verbose=verbose,
                order=order,
            )

    geometry = utils.gmsh2dolfin(
        comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
    )

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=geometry.markers,
        info=info,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
    )
    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        info=info,
    )


def cylinder(
    outdir: Path | str,
    r_inner: float = 10.0,
    r_outer: float = 15.0,
    height: float = 40.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 5.0,
    create_fibers: bool = False,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    aha: bool = False,
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create a cylindrical geometry

    Parameters
    ----------
    outdir : Optional[Path], optional
        Directory where to save the results.
    r_inner : float, optional
        Radius on the endocardium layer, by default 10.0
    r_outer : float, optional
       Radius on the epicardium layer, by default 15.0
    height : float, optional
        Longest radius on the endocardium layer, by default 40.0
    floor_thickness : float, optional
        Thickness of the floor, by default 0.0
    roof_thickness : float, optional
        Thickness of the roof, by default 0.0
    char_length : float, optional
        Characteristic length of mesh, by default 5.0
    create_fibers : bool, optional
        If True create analytic fibers, by default False
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    aha : bool, optional
        If True create 17-segment AHA regions
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are native structured
        meshes from cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on
        them. By default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "mm"

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=3)

    outdir = Path(outdir)
    mesh_name = outdir / "cylinder.msh"
    info = {
        "r_inner": r_inner,
        "r_outer": r_outer,
        "height": height,
        "floor_thickness": floor_thickness,
        "roof_thickness": roof_thickness,
        "char_length": char_length,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "aha": aha,
        "mesh_type": "cylinder",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            cgc.cylinder(
                inner_radius=r_inner,
                outer_radius=r_outer,
                height=height,
                floor_thickness=floor_thickness,
                roof_thickness=roof_thickness,
                mesh_name=mesh_name.as_posix(),
                char_length=char_length,
                verbose=verbose,
                order=order,
                **opts,
            )

    geometry = utils.gmsh2dolfin(
        comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
    )

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)

    fibers = {}
    if create_fibers:
        from .fibers.cylinder import create_microstructure

        system = create_microstructure(
            mesh=geometry.mesh,
            function_space=fiber_space,
            r_inner=r_inner,
            r_outer=r_outer,
            alpha_endo=fiber_angle_endo,
            alpha_epi=fiber_angle_epi,
        )
        fibers = {"f0": system.f0, "s0": system.s0, "n0": system.n0}

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=geometry.markers,
        info=info,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
    )

    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
        info=info,
    )


def cylinder_elliptical(
    outdir: Path | str,
    r_inner_x: float = 10.0,
    r_inner_y: float = 10.0,
    r_outer_x: float = 20.0,
    r_outer_y: float = 20.0,
    height: float = 40.0,
    char_length: float = 10.0,
    create_fibers: bool = False,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    aha: bool = False,
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create a cylindrical geometry

    Parameters
    ----------
    outdir : Optional[Path], optional
        Directory where to save the results.
    r_inner_x : float, optional
        Radius on the endocardium layer along the x-axis, by default 10.0
    r_inner_y : float, optional
        Radius on the endocardium layer along the y-axis, by default 10.0
    r_outer_x : float, optional
       Radius on the epicardium layer along the x-axis, by default 20.0
    r_outer_y : float, optional
       Radius on the epicardium layer along the y-axis, by default 20.0
    height : float, optional
        Longest radius on the endocardium layer, by default 10.0
    char_length : float, optional
        Characteristic length of mesh, by default 10.0
    create_fibers : bool, optional
        If True create analytic fibers, by default False
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    aha : bool, optional
        If True create 17-segment AHA regions
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are native structured
        meshes from cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on
        them. By default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "mm"

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=3)

    outdir = Path(outdir)
    mesh_name = outdir / "cylinder.msh"
    info = {
        "r_inner_x": r_inner_x,
        "r_inner_y": r_inner_y,
        "r_outer_x": r_outer_x,
        "r_outer_y": r_outer_y,
        "height": height,
        "char_length": char_length,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "aha": aha,
        "mesh_type": "cylinder_elliptical",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            cgc.cylinder_elliptical(
                inner_radius_x=r_inner_x,
                inner_radius_y=r_inner_y,
                outer_radius_x=r_outer_x,
                outer_radius_y=r_outer_y,
                height=height,
                mesh_name=mesh_name.as_posix(),
                char_length=char_length,
                verbose=verbose,
                order=order,
                **opts,
            )

    geometry = utils.gmsh2dolfin(comm=comm, msh_file=mesh_name, write_xdmf=False)

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)

    fibers = {}
    if create_fibers:
        from .fibers.cylinder_elliptical import create_microstructure

        system = create_microstructure(
            mesh=geometry.mesh,
            function_space=fiber_space,
            r_inner_x=r_inner_x,
            r_inner_y=r_inner_y,
            r_outer_x=r_outer_x,
            r_outer_y=r_outer_y,
            alpha_endo=fiber_angle_endo,
            alpha_epi=fiber_angle_epi,
        )

        fibers = {"f0": system.f0, "s0": system.s0, "n0": system.n0}

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=geometry.markers,
        info=info,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
    )

    geo = Geometry.from_file(comm=comm, path=geometry_path(outdir, io_backend))

    return geo


def cylinder_racetrack(
    outdir: Path | str,
    r_inner: float = 13.0,
    r_outer: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 10.0,
    outer_flat_face_distance: float = 17.0,
    char_length: float = 10.0,
    create_fibers: bool = False,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    aha: bool = False,
    fillet_radius: float | None = None,
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create a racetrack-shaped thick cylindrical shell mesh using GMSH.

    Both the inner and outer surfaces have two flat faces on opposite sides.

    Parameters
    ----------
    outdir : Optional[Path], optional
        Directory where to save the results.
    r_inner : float, optional
        Radius on the endocardium layer, by default 13.0
    r_outer : float, optional
       Radius on the epicardium layer, by default 20.0
    height : float, optional
        Longest radius on the endocardium layer, by default 10.0
    inner_flat_face_distance : float
        The distance of the inner flat face from the center (along the x-axis).
        This value must be less than inner_radius. Default is 10.0.
    outer_flat_face_distance : float
        The distance of the outer flat face from the center (along the x-axis).
        This value must be less than outer_radius. Default is 17.0.
    char_length : float, optional
        Characteristic length of mesh, by default 10.0
    create_fibers : bool, optional
        If True create analytic fibers, by default False
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    aha : bool, optional
        If True create 17-segment AHA regions
    fillet_radius : float | None, optional
        Radius for the fillet on the flat faces. If None no fillet is created.
        By default None.
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are native structured
        meshes from cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on
        them. By default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "mm"

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=3)

    outdir = Path(outdir)
    mesh_name = outdir / "cylinder_racetrack.msh"
    info = {
        "r_inner": r_inner,
        "r_outer": r_outer,
        "height": height,
        "inner_flat_face_distance": inner_flat_face_distance,
        "outer_flat_face_distance": outer_flat_face_distance,
        "char_length": char_length,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "aha": aha,
        "fillet_radius": fillet_radius,
        "mesh_type": "cylinder_racetrack",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            cgc.cylinder_cut(
                inner_radius=r_inner,
                outer_radius=r_outer,
                inner_flat_face_distance=inner_flat_face_distance,
                outer_flat_face_distance=outer_flat_face_distance,
                height=height,
                mesh_name=mesh_name.as_posix(),
                char_length=char_length,
                verbose=verbose,
                order=order,
                **opts,
                mode="racetrack",
                fillet_radius=fillet_radius,
            )

    geometry = utils.gmsh2dolfin(
        comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
    )

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)

    fibers = {}
    if create_fibers:
        from .fibers.cylinder import create_microstructure

        system = create_microstructure(
            mesh=geometry.mesh,
            function_space=fiber_space,
            r_inner=r_inner,
            r_outer=r_outer,
            alpha_endo=fiber_angle_endo,
            alpha_epi=fiber_angle_epi,
        )

        fibers = {"f0": system.f0, "s0": system.s0, "n0": system.n0}

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=geometry.markers,
        info=info,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
    )

    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
        info=info,
    )


def cylinder_D_shaped(
    outdir: Path | str,
    r_inner: float = 13.0,
    r_outer: float = 20.0,
    height: float = 40.0,
    inner_flat_face_distance: float = 10.0,
    outer_flat_face_distance: float = 17.0,
    floor_thickness: float = 0.0,
    roof_thickness: float = 0.0,
    char_length: float = 10.0,
    create_fibers: bool = False,
    fiber_angle_endo: float = 60,
    fiber_angle_epi: float = -60,
    fiber_space: str = "P_1",
    aha: bool = False,
    fillet_radius: float | None = None,
    verbose: bool = False,
    order: int = 1,
    comm: MPI.Comm = MPI.COMM_WORLD,
    ghost_mode: dolfinx.mesh.GhostMode = dolfinx.mesh.GhostMode.none,
    unit: str = "mm",
    io_backend: str = DEFAULT_IO_BACKEND,
    cell_type: str = "tetrahedron",
    mesh_backend: str | None = None,
) -> Geometry:
    """Create a D-shaped thick cylindrical shell mesh using GMSH.

    Both the inner and outer surfaces have two flat faces on opposite sides.

    Parameters
    ----------
    outdir : Optional[Path], optional
        Directory where to save the results.
    r_inner : float, optional
        Radius on the endocardium layer, by default 13.0
    r_outer : float, optional
       Radius on the epicardium layer, by default 20.0
    height : float, optional
        Longest radius on the endocardium layer, by default 10.0
    inner_flat_face_distance : float
        The distance of the inner flat face from the center (along the x-axis).
        This value must be less than inner_radius. Default is 10.0.
    outer_flat_face_distance : float
        The distance of the outer flat face from the center (along the x-axis).
        This value must be less than outer_radius. Default is 17.0.
    floor_thickness : float, optional
        Thickness of the floor, by default 0.0
    roof_thickness : float, optional
        Thickness of the roof, by default 0.0
    char_length : float, optional
        Characteristic length of mesh, by default 10.0
    create_fibers : bool, optional
        If True create analytic fibers, by default False
    fiber_angle_endo : float, optional
        Angle for the endocardium, by default 60
    fiber_angle_epi : float, optional
        Angle for the epicardium, by default -60
    fiber_space : str, optional
        Function space for fibers of the form family_degree, by default "P_1"
    aha : bool, optional
        If True create 17-segment AHA regions
    fillet_radius : float | None, optional
        Radius for the fillet on the flat faces. If None no fillet is created.
        By default None.
    verbose : bool, optional
        If True print information from gmsh, by default False
    order : int, optional
        Order of the mesh elements. With order higher than one the elements
        are curved to follow the boundaries, by default 1
    cell_type : str, optional
        "tetrahedron" or "hexahedron". Hexahedra are native structured
        meshes from cardiac-geometries-core; see ``docs/hexahedral.md`` for what works on
        them. By default "tetrahedron"
    mesh_backend : str | None, optional
        Mesh generator in cardiac-geometries-core, "gmsh" or "numpy". By default None:
        gmsh for tetrahedra, core's choice for hexahedra
    comm : MPI.Comm, optional
        MPI communicator, by default MPI.COMM_WORLD
    ghost_mode : dolfinx.mesh.GhostMode, optional
        Ghost mode for the dolfinx mesh, by default dolfinx.mesh.GhostMode.none
    io_backend : str, optional
        io4dolfinx backend used to write the geometry, "h5py" (``geometry.h5``)
        or "adios2" (``geometry.bp``), by default "h5py"
    unit : str, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default "mm"

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        A Geometry with the mesh, markers, markers functions and fibers.

    """
    _check_unit(unit)
    opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=3)

    outdir = Path(outdir)
    mesh_name = outdir / "cylinder_D_shaped.msh"
    info = {
        "r_inner": r_inner,
        "r_outer": r_outer,
        "height": height,
        "inner_flat_face_distance": inner_flat_face_distance,
        "outer_flat_face_distance": outer_flat_face_distance,
        "floor_thickness": floor_thickness,
        "roof_thickness": roof_thickness,
        "char_length": char_length,
        "create_fibers": create_fibers,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "fiber_space": fiber_space,
        "aha": aha,
        "fillet_radius": fillet_radius,
        "mesh_type": "cylinder_D_shaped",
        "order": order,
        "cell_type": cell_type,
        "mesh_backend": opts["mesh_backend"],
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
        "ghost_mode": ghost_mode.name,
    }
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(exist_ok=True, parents=True)

            with open(outdir / "info.json", "w") as f:
                json.dump(
                    info,
                    f,
                    indent=2,
                    default=utils.json_serial,
                )

            if fillet_radius is not None and np.isclose(fillet_radius, 0.0):
                cgc.cylinder_D_shaped(
                    inner_radius=r_inner,
                    outer_radius=r_outer,
                    inner_flat_face_distance=inner_flat_face_distance,
                    outer_flat_face_distance=outer_flat_face_distance,
                    floor_thickness=floor_thickness,
                    roof_thickness=roof_thickness,
                    height=height,
                    mesh_name=mesh_name.as_posix(),
                    char_length=char_length,
                    verbose=verbose,
                    order=order,
                    **opts,
                )
            else:
                cgc.cylinder_cut(
                    inner_radius=r_inner,
                    outer_radius=r_outer,
                    inner_flat_face_distance=inner_flat_face_distance,
                    outer_flat_face_distance=outer_flat_face_distance,
                    floor_thickness=floor_thickness,
                    roof_thickness=roof_thickness,
                    height=height,
                    mesh_name=mesh_name.as_posix(),
                    char_length=char_length,
                    verbose=verbose,
                    order=order,
                    **opts,
                    mode="d_shaped",
                    fillet_radius=fillet_radius,
                )

    geometry = utils.gmsh2dolfin(
        comm=comm, msh_file=mesh_name, ghost_mode=ghost_mode, write_xdmf=False
    )

    with on_rank0(comm) as active:
        if active:
            with open(outdir / "markers.json", "w") as f:
                json.dump(geometry.markers, f, default=utils.json_serial)

    fibers = {}
    if create_fibers:
        from .fibers.cylinder import create_microstructure

        system = create_microstructure(
            mesh=geometry.mesh,
            function_space=fiber_space,
            r_inner=r_inner,
            r_outer=r_outer,
            alpha_endo=fiber_angle_endo,
            alpha_epi=fiber_angle_epi,
        )

        fibers = {"f0": system.f0, "s0": system.s0, "n0": system.n0}

    save_geometry(
        unit=unit,
        path=geometry_path(outdir, io_backend),
        mesh=geometry.mesh,
        markers=geometry.markers,
        info=info,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
    )

    return Geometry(
        unit=unit,
        mesh=geometry.mesh,
        markers=geometry.markers,
        cfun=geometry.cfun,
        ffun=geometry.ffun,
        efun=geometry.efun,
        vfun=geometry.vfun,
        f0=fibers.get("f0", None),
        s0=fibers.get("s0", None),
        n0=fibers.get("n0", None),
        info=info,
    )


# The facets of a volume's cells: their name and number of vertices
FACET_KINDS = {"tetrahedron": ("triangle", 3), "hexahedron": ("quadrilateral", 4)}


def _read_surfaces(
    surfaces: dict, scale: float, faces: int = 3
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read triangle (``faces=3``) or quadrilateral (``faces=4``) surfaces (any format pyvista
    reads, e.g. PLY, VTP, STL) as (points, faces)."""
    try:
        import pyvista
    except ImportError as e:
        raise ImportError(
            "Reading surfaces needs pyvista: pip install cardiac-geometriesx[pyvista]"
        ) from e
    out = {}
    for name, source in surfaces.items():
        surface = pyvista.read(source)
        if not isinstance(surface, pyvista.PolyData):
            surface = surface.extract_surface()
        kind = {3: "triangle", 4: "quadrilateral"}[faces]
        volume = {3: "tetrahedral", 4: "hexahedral"}[faces]
        if faces == 3:
            ok = surface.is_all_triangles
        else:
            sizes = [len(f) for f in surface.irregular_faces]
            ok = not (surface.n_lines or surface.n_verts or surface.n_strips) and all(
                n == faces for n in sizes
            )
        if not ok:
            hint = (
                " (some VTK versions read PLY files as triangles: write quadrilaterals as VTP "
                "or VTK)"
                if faces == 4 and Path(source).suffix.lower() == ".ply"
                else ""
            )
            raise ValueError(
                f"Surface {name!r} ({source}) is not a {kind} surface, which a {volume} volume "
                f"needs{hint}"
            )
        out[name] = (
            np.asarray(surface.points, dtype=float) * scale,
            np.asarray(surface.regular_faces, dtype=np.int64),
        )
    return out


def _cell_regions(
    volume: Path,
    cell_tags: str,
    cell_names: Mapping[int, str] | None,
    mesh: dolfinx.mesh.Mesh,
    arrays: tuple[list[str], list[str]],
    markers: dict[str, tuple[int, int]],
) -> np.ndarray:
    """The tag of each owned cell from the cell-data array `cell_tags`; adds the names of the
    tags to `markers` (replacing ``Wall``)."""
    comm = mesh.comm
    if cell_tags not in arrays[1]:
        raise ValueError(
            f"cell_tags: {cell_tags!r} is not cell data of the volume. Its cell data are "
            f"{', '.join(arrays[1]) or 'none'}"
        )
    f = _read_array(volume, cell_tags, mesh, arrays, "cell_tags")
    if f.function_space.value_size != 1:
        raise ValueError(f"cell_tags: {cell_tags!r} has several components; tags are one integer")
    n = mesh.topology.index_map(mesh.topology.dim).size_local
    raw = np.asarray(f.x.array[:n], dtype=float)
    if comm.allreduce(bool(np.any(raw != np.round(raw))), op=MPI.LOR):
        raise ValueError(f"cell_tags: {cell_tags!r} holds values that are not integer")
    values = np.round(raw).astype(np.int32)
    present = sorted(set().union(*comm.allgather(set(values.tolist()))))
    names = {int(t): str(n) for t, n in (cell_names or {}).items()}
    unnamed = [t for t in present if t not in names]
    if unnamed or not cell_names:
        raise ValueError(
            f"cell_names has no name for the tag(s) {', '.join(map(str, unnamed))} of "
            f"{cell_tags!r}; the tags are {', '.join(map(str, present))}"
        )
    taken = {n for n, (_, dim) in markers.items() if dim == 2}
    clash = sorted(set(names.values()) & taken)
    if clash or len(set(names.values())) != len(names):
        raise ValueError(f"cell_names {names} repeat a name or use a facet marker {clash}")
    for name in [k for k, (_, dim) in markers.items() if dim == 3]:
        del markers[name]
    markers.update({name: (tag, 3) for tag, name in names.items()})
    return values


def _array_names(volume: Path, comm: MPI.Comm) -> tuple[list[str], list[str]]:
    """The names of the point data and of the cell data in `volume`, read on rank 0."""
    import pyvista

    names: tuple[list[str], list[str]] | None = None
    with on_rank0(comm) as active:
        if active:
            grid = pyvista.read(volume)
            names = (list(grid.point_data), list(grid.cell_data))
    names = comm.bcast(names, root=0)
    assert names is not None
    return names


def _no_array(what: str, name: str, arrays: tuple[list[str], list[str]]) -> ValueError:
    return ValueError(
        f"{what}: the volume has no array {name!r}. Its point data are "
        f"{', '.join(arrays[0]) or 'none'}; its cell data are {', '.join(arrays[1]) or 'none'}"
    )


def _read_array(
    volume: Path,
    name: str,
    mesh: dolfinx.mesh.Mesh,
    arrays: tuple[list[str], list[str]],
    what: str,
) -> dolfinx.fem.Function:
    """The point data (P1) or cell data (DG0) `name` of `volume` as a Function on `mesh`.

    Both go by the file's own ordering of its points and cells, which `scale` does not change.
    """
    import io4dolfinx

    if name in arrays[0]:
        reader = io4dolfinx.read_point_data
    elif name in arrays[1]:
        reader = io4dolfinx.read_cell_data
    else:
        raise _no_array(what, name, arrays)
    return reader(Path(volume), name, mesh, backend="pyvista")


def _check_volume_data(
    cell_tags: str | None,
    cell_names: Mapping[int, str] | None,
    fibers: Mapping[str, str] | None,
    fields: Mapping[str, Mapping[str, Any]] | None,
    create_fibers: bool,
) -> None:
    """The refusals that need no file."""
    if cell_names and cell_tags is None:
        raise ValueError("cell_names needs cell_tags, the cell-data array holding the tags")
    if fibers and create_fibers:
        raise ValueError("Give either fibers (read from the volume) or create_fibers, not both")
    unknown = sorted(set(fibers or {}) - set(FIBER_NAMES))
    if unknown:
        raise ValueError(
            f"fibers has {', '.join(map(repr, unknown))}; the names are {', '.join(FIBER_NAMES)}"
        )
    for name, entry in (fields or {}).items():
        check_field_keys(name, entry, DATA_FIELD_KEYS, "fields")
        if "array" not in entry:
            raise ValueError(f"field {name!r} lacks array")
        if not any(k in entry for k in FIELD_INFO_KEYS):
            raise ValueError(f"field {name!r} needs one of {', '.join(FIELD_INFO_KEYS)}")


def from_volume(
    outdir: str | Path,
    volume,
    surfaces: dict | None = None,
    rule=None,
    rule_data: list[str] | None = None,
    scale: float = 1.0,
    tol: float | None = None,
    comm: MPI.Comm = MPI.COMM_WORLD,
    create_fibers: bool = False,
    fiber_method: str = "ldrb",
    fiber_space: str = "P_1",
    fiber_angle_endo: float = 60.0,
    fiber_angle_epi: float = -60.0,
    unit: str | None = None,
    io_backend: str = DEFAULT_IO_BACKEND,
    petsc_options: dict | None = None,
    cell_tags: str | None = None,
    cell_names: Mapping[int, str] | None = None,
    fibers: Mapping[str, str] | None = None,
    fields: Mapping[str, Mapping[str, Any]] | None = None,
    coordinates: typing.Sequence[str] | None = None,
    coordinates_options: dict[str, dict] | None = None,
) -> Geometry:
    """A geometry from a tetrahedral or hexahedral volume mesh and labelled boundary surfaces,
    e.g. a patient mesh made with another tool.

    The volume is read with io4dolfinx's pyvista backend, already distributed, and every
    boundary facet gets exactly one marker, either from the surface meshes in ``surfaces``
    (marker name to a file pyvista reads, e.g. PLY; a facet gets the name of the surface with a
    triangle on its three vertices, or for hexahedra a quadrilateral on its four: write those as
    VTP or VTK, since some VTK versions read PLY files as triangles) or from ``rule`` (see
    :func:`cardiac_geometries.labelled.label_facets`). Use the marker names of the UKB
    geometries (``LV_ENDO``, ``RV_ENDO``, ``EPI``, ``BASE``, ``MV``, ``AV``, ``TV``, ``PV``) so
    the fiber methods find their boundaries: Bayer's base is ``BASE`` plus the valves, and the
    method of Doste et al. needs the valves.

    Parameters
    ----------
    outdir : str | Path
        Folder for the markers and the saved geometry
    volume : str | Path
        The volume mesh (linear tetrahedra or linear hexahedra, one cell type), a file
        io4dolfinx's pyvista backend reads (e.g. VTU, VTK)
    surfaces : dict | None
        Marker name to a surface file: triangles for a tetrahedral volume, quadrilaterals for a
        hexahedral one
    rule : Callable | None
        ``rule(coords, data)`` returns the marker name of each boundary facet, from its vertex
        coordinates (F, k, 3, scaled; k = 3 for tetrahedra, 4 for hexahedra) and ``data``: the
        point data named in ``rule_data`` at those vertices, each (F, k)
    rule_data : list[str] | None
        Names of point data in the volume file that the rule needs
    scale : float
        Multiplies all coordinates (volume and surfaces), e.g. 1e-3 from micrometres to mm.
        Never guessed
    tol : float | None
        Distance within which a surface point matches a facet vertex (after scaling); by default
        round-off (1e-6 of the surfaces' size)
    comm : MPI.Comm
        The communicator
    create_fibers, fiber_method, fiber_space, fiber_angle_endo, fiber_angle_epi
        As in :func:`ukb`: fibers by the method of Bayer et al. ("ldrb") or Doste et al. ("doste")
    io_backend : str
        io4dolfinx backend for the saved geometry
    petsc_options : dict, optional
        PETSc options for the Laplace solves of the fiber method (fenicsx-ldrb's default if None)
    cell_tags : str | None
        A cell-data array of integer tags. Without it every cell is ``Wall`` (1)
    cell_names : Mapping[int, str] | None
        The name of each tag in ``cell_tags``; every tag in the data needs one. Use the names of
        the cell regions of the standard (``LV_WALL``, ``MITRAL_VALVE``, ``Bath``, …)
    fibers : Mapping[str, str] | None
        ``{"f0": array, "s0": array, "n0": array}``, names of arrays in the volume read instead of
        computed (``check`` wants ``f0`` and ``s0`` together). Point data stay on P1 and cell
        data on DG0; they are not normalised, so :func:`cardiac_geometries.check.check` reports
        a deviation. Excludes ``create_fibers``
    fields : Mapping[str, Mapping[str, Any]] | None
        ``{name: {"array": array, "unit": ..., "values": ..., "description": ...}}``: arrays
        copied in as fields, at least one of ``unit``, ``values`` and ``description`` each

    The arrays of the volume are matched to the mesh by the file's own point and cell order, so
    ``scale`` cannot move them.
    unit : str | None, optional
        Unit of the coordinates, one of "m", "cm" or "mm", which the geometry file
        records, by default None: no unit is recorded, and ``geox check`` reports that
    coordinates : Sequence[str], optional
        Ventricular coordinates to compute with cardiac-coordinates and save with the
        geometry (``Geometry.coordinates``): ``"cobiveco"`` (CobivecoX with the four valve
        planes, Cobiveco on a flat base; biventricular meshes only) and/or ``"uvc"`` (UVC,
        biventricular or LV-only). On a closed geometry they are computed on the wall and are
        0 inside the cavities. See :mod:`cardiac_geometries.coordinates`. By default none
    coordinates_options : dict[str, dict] | None, optional
        Per method, keyword arguments of its ``compute`` in cardiac-coordinates, e.g.
        ``{"uvc": {"septum_point": [0, 1, 0]}}``; ``"markers"`` replaces the markers. By
        default None

    Returns
    -------
    cardiac_geometries.geometry.Geometry
        The mesh, markers, facet tags and (optionally) fibers

    The stages are timed with the dolfinx timers in ``FROM_VOLUME_TIMERS``.
    """
    if unit is None:
        raise ValueError(f"from_volume needs unit= (one of {', '.join(UNITS)})")
    _check_unit(unit)
    import io4dolfinx

    from .labelled import check_labels, label_facets, marker_ids

    if (surfaces is None) == (rule is None):
        raise ValueError("Give exactly one of surfaces and rule")
    _check_volume_data(cell_tags, cell_names, fibers, fields, create_fibers)
    coordinates = check_methods(coordinates)
    outdir = Path(outdir)
    with on_rank0(comm) as active:
        if active:
            outdir.mkdir(parents=True, exist_ok=True)

    try:
        import pyvista  # noqa: F401  (io4dolfinx's pyvista backend needs it)
    except ImportError as e:
        raise ImportError(
            "Reading the volume needs pyvista: pip install cardiac-geometriesx[pyvista]"
        ) from e
    arrays = _array_names(Path(volume), comm)
    wanted = (
        ([("cell_tags", cell_tags)] if cell_tags else [])
        + [(f"fibers[{k}]", v) for k, v in (fibers or {}).items()]
        + [(f"fields[{k}]", v["array"]) for k, v in (fields or {}).items()]
        + [("rule_data", n) for n in (rule_data or [])]
    )
    for what, name in wanted:
        if name not in arrays[0] and name not in arrays[1]:
            raise _no_array(what, name, arrays)
    # Double precision whatever the file stores (e.g. legacy VTK in float32): the fiber methods
    # need it
    with dolfinx.common.Timer(TIMER_READ_VOLUME):
        mesh = io4dolfinx.read_mesh(
            Path(volume), comm, backend="pyvista", backend_args={"dtype": np.float64}
        )
    cell_name = mesh.topology.cell_name()
    if cell_name not in FACET_KINDS:
        raise ValueError(f"The volume must be a tetrahedral or hexahedral mesh, got {cell_name}")
    _check_hex_options(cell_name, coordinates)
    facet_vertices = FACET_KINDS[cell_name][1]
    mesh.geometry.x[:] *= scale

    # Surfaces are read on rank 0 (so a reading error is raised on every rank) and sent to all
    surface_data: dict | None = None
    if surfaces is not None:
        with dolfinx.common.Timer(TIMER_READ_SURFACES):
            with on_rank0(comm) as active:
                if active:
                    surface_data = _read_surfaces(surfaces, scale, facet_vertices)
            surface_data = comm.bcast(surface_data, root=0)

    microstructure_fibers: dict = {}
    if fibers:
        with dolfinx.common.Timer(TIMER_READ_POINT_DATA):
            microstructure_fibers = {
                k: _read_array(volume, name, mesh, arrays, f"fibers[{k}]")
                for k, name in fibers.items()
            }
        for k, f in microstructure_fibers.items():
            if f.function_space.value_size != 3:
                raise ValueError(
                    f"fibers[{k}]: {fibers[k]!r} has shape {tuple(f.function_space.value_shape)}, "
                    "a fiber needs 3 components"
                )
    additional_data: dict[str, dolfinx.mesh.MeshTags | dolfinx.fem.Function] = {}
    additional_data_info: dict[str, dict[str, Any]] = {}
    for name, entry in (fields or {}).items():
        additional_data[name] = _read_array(volume, entry["array"], mesh, arrays, f"fields[{name}]")
        additional_data_info[name] = {k: entry[k] for k in FIELD_INFO_KEYS if k in entry}

    tdim = mesh.topology.dim
    mesh.topology.create_connectivity(tdim - 1, tdim)
    num_owned = mesh.topology.index_map(tdim - 1).size_local
    facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
    facets = facets[facets < num_owned].astype(np.int32)
    geometry_dofs = dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, facets)
    coords = mesh.geometry.x[geometry_dofs]

    data: dict[str, np.ndarray] = {}
    if rule_data:
        from scipy.spatial import cKDTree

        with dolfinx.common.Timer(TIMER_READ_POINT_DATA):
            for name in rule_data:
                f = io4dolfinx.read_point_data(Path(volume), name, mesh, backend="pyvista")
                x = f.function_space.tabulate_dof_coordinates()
                _, dof = cKDTree(x).query(coords.reshape(-1, 3))
                data[name] = np.asarray(f.x.array, dtype=float)[dof].reshape(-1, facet_vertices)

    with dolfinx.common.Timer(TIMER_LABEL_FACETS):
        names, matched = label_facets(coords, surfaces=surface_data, rule=rule, data=data, tol=tol)
        sizes = {k: len(t) for k, (_, t) in surface_data.items()} if surface_data else {}
        check_labels(names, matched, sizes, comm=comm)
    all_names = set().union(*comm.allgather(set(names.tolist())))
    markers = marker_ids(all_names)

    values = np.array([markers[n][0] for n in names], dtype=np.int32)
    order = np.argsort(facets)
    ffun = dolfinx.mesh.meshtags(mesh, tdim - 1, facets[order], values[order])
    cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
    if cell_tags is None:
        cell_values = np.full(len(cells), markers["Wall"][0], np.int32)
    else:
        cell_values = _cell_regions(volume, cell_tags, cell_names, mesh, arrays, markers)
    cfun = dolfinx.mesh.meshtags(mesh, tdim, cells, cell_values)
    ffun.name, cfun.name = "Facet tags", "Cell tags"
    info = {
        "mesh_type": "from_volume",
        "volume": str(volume),
        "rule_data": list(rule_data or []),
        "scale": scale,
        "tol": tol,
        "cell_tags": cell_tags,
        "fibers": dict(fibers) if fibers else None,
        "fields": {k: v["array"] for k, v in (fields or {}).items()} or None,
        "fiber_method": fiber_method if create_fibers else None,
        "fiber_space": fiber_space,
        "fiber_angle_endo": fiber_angle_endo,
        "fiber_angle_epi": fiber_angle_epi,
        "cardiac_geometry_version": __version__,
        "timestamp": datetime.datetime.now().isoformat(),
    }
    with on_rank0(comm) as active:
        if active:
            (outdir / "markers.json").write_text(json.dumps(markers, default=utils.json_serial))
            (outdir / "info.json").write_text(json.dumps(info, default=utils.json_serial))

    if create_fibers and fiber_method == "doste":
        doste_markers(markers)  # a clear error without the valves
    angles: dict[str, typing.Any] = {
        "alpha_endo_lv": fiber_angle_endo,
        "alpha_epi_lv": fiber_angle_epi,
    }
    if fiber_method == "ldrb":
        angles |= {"beta_endo_lv": 0, "beta_epi_lv": 0}
    created, coordinate_fields = _ldrb_fibers_and_coordinates(
        mesh,
        ffun,
        cfun,
        markers,
        coordinates,
        coordinates_options,
        create_fibers=create_fibers,
        fiber_method=fiber_method,
        fiber_space=fiber_space,
        petsc_options=petsc_options,
        **angles,
    )
    if create_fibers:
        microstructure_fibers = created

    with dolfinx.common.Timer(TIMER_SAVE):
        save_geometry(
            unit=unit,
            path=geometry_path(outdir, io_backend),
            mesh=mesh,
            markers=markers,
            info=info,
            cfun=cfun,
            ffun=ffun,
            efun=None,
            vfun=None,
            f0=microstructure_fibers.get("f0", None),
            s0=microstructure_fibers.get("s0", None),
            n0=microstructure_fibers.get("n0", None),
            additional_data=additional_data,
            additional_data_info=additional_data_info,
            coordinates=coordinate_fields,
        )
    return Geometry(
        unit=unit,
        mesh=mesh,
        markers=markers,
        cfun=cfun,
        ffun=ffun,
        efun=None,
        vfun=None,
        f0=microstructure_fibers.get("f0", None),
        s0=microstructure_fibers.get("s0", None),
        n0=microstructure_fibers.get("n0", None),
        info=info,
        additional_data=additional_data,
        additional_data_info=additional_data_info,
        coordinates=coordinate_fields,
    )
