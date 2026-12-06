"""The steps of a geometry recipe as file functions: each reads a geometry file, applies one
operation and writes the file again (format 1). The ``geox`` commands wrap them."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mpi4py import MPI

from .geometry import Geometry
from .metadata import FormatError

logger = logging.getLogger(__name__)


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
            "`geox convert` first, and run celltype on the result"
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

    geo = read_for_update(path, comm)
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

    geo = read_for_update(path, comm)
    add_celltype(geo, endo=endo, epi=epi, space=space)
    geo.save_replacing(path)
