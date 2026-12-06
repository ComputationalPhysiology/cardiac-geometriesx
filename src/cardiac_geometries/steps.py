"""The steps of a geometry recipe as file functions: each reads a geometry file, applies one
operation and writes the file again (format 1). The ``geox`` commands wrap them.

A step changes the geometry, so the file it writes no longer holds the recipe that
``geox build`` recorded (``info["recipe"]`` and ``info["inputs"]``): ``build`` records its
own recipe once its last step has run.
"""

import logging
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mpi4py import MPI

from .geometry import Geometry
from .metadata import FormatError

logger = logging.getLogger(__name__)

#: The keys of ``info`` that ``geox build`` writes, which a step leaves out.
RECIPE_RECORD: tuple[str, ...] = ("recipe", "inputs")


def _forget_the_recipe(geo: Geometry) -> Geometry:
    """`geo` without the recipe a build recorded in its info, which no longer describes it."""
    for key in RECIPE_RECORD:
        geo.info.pop(key, None)
    return geo


def read_for_update(path: Path, comm: MPI.Comm) -> Geometry:
    """The geometry in `path`, for a step that writes it back.

    Raises
    ------
    ValueError
        If the file is of format 0 (it has no unit, and the JSON files beside it would be left
        describing a format-1 file) or of a format that is too new.
    """
    try:
        geo = Geometry.from_file(comm=comm, path=path)
    except FormatError as e:
        raise ValueError(str(e)) from e
    if geo.file_format == 0:
        raise ValueError(
            f"{path} is a geometry file of format 0. Convert it into format 1 with "
            "`geox convert` first, and run this step on the result"
        )
    return geo


def fibres_file(
    path: Path,
    *,
    angles: Mapping[str, Any] | None = None,
    space: str = "P_1",
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """Compute LDRB fibres into the geometry file `path`, in place."""
    from .fibers import add_ldrb_fibers

    geo = _forget_the_recipe(read_for_update(path, comm))
    add_ldrb_fibers(geo, angles=angles, space=space)
    geo.save_replacing(path)


def celltype_file(
    path: Path,
    *,
    endo: float = 0.3,
    epi: float = 0.3,
    space: str = "P_1",
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """Compute the transmural cell type into the geometry file `path`, in place."""
    from .celltype import add_celltype

    geo = _forget_the_recipe(read_for_update(path, comm))
    add_celltype(geo, endo=endo, epi=epi, space=space)
    geo.save_replacing(path)


def rotate_file(
    src: Path,
    dst: Path,
    *,
    target_normal: Sequence[float],
    base_marker: str = "BASE",
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """Rotate the geometry in `src` so that the normal of its base points along
    `target_normal`, and write it to the file `dst` (its suffix picks the backend).

    `src` is a geometry file, a folder holding one, or a folder of the older layout
    (``mesh.xdmf`` and the microstructure files). Nothing is written beside `dst`.
    """
    from .geometry import find_geometry_file

    src = Path(src)
    path = src if src.is_file() or src.suffix.lower() == ".bp" else find_geometry_file(src)
    if path is not None:
        geo = read_for_update(path, comm)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            geo = Geometry.from_folder(comm=comm, folder=src)
    rotated = geo.rotate(target_normal=target_normal, base_marker=base_marker)
    _forget_the_recipe(rotated).save(Path(dst))


def refine_file(
    src: Path,
    dst: Path,
    *,
    levels: int,
    drop: Sequence[str] = (),
    comm: MPI.Comm = MPI.COMM_WORLD,
) -> None:
    """Refine the geometry in the file `src` `levels` times, carrying its tags and fields
    (:func:`~cardiac_geometries.refine.refine_geometry`), and write it to the file `dst`."""
    from .refine import refine_geometry

    geo = read_for_update(Path(src), comm)
    _forget_the_recipe(refine_geometry(geo, levels, drop)).save(Path(dst))
