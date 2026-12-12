"""The metadata of a geometry file, stored inside the file (format 1).

A geometry file is an io4dolfinx file holding the mesh, its tags, the fibers and the fields.
Since format 1 it also holds one attribute group, :data:`GROUP`, with one attribute,
:data:`KEY`: a JSON document whose top-level keys are ``format``, ``unit``, ``markers``,
``microstructure``, ``additional_data`` and ``info``, and, optionally, ``coordinates`` (which
fields of ``additional_data`` are ventricular coordinates, see
:mod:`cardiac_geometries.coordinates`). The document is stored as its UTF-8 bytes
in a ``uint8`` array, since that is the form both the h5py and the adios2 backends store (adios2
refuses a string attribute).

A file without the group is format 0: its metadata, if any, sits in JSON files beside it.
"""

import json
from pathlib import Path
from typing import Any

from mpi4py import MPI

import io4dolfinx
import numpy as np

from . import utils

#: The version of the file standard that this version of cardiac-geometriesx writes, and the
#: highest it reads.
FORMAT: int = 1
#: The attribute group holding the metadata.
GROUP = "cardiac_geometries"
#: The attribute holding the metadata in :data:`GROUP`.
KEY = "metadata"
#: The units a geometry's coordinates may be in.
UNITS = ("m", "cm", "mm")


class FormatError(ValueError):
    """A geometry file of a format that this version of cardiac-geometriesx cannot read."""


def encode(metadata: dict[str, Any]) -> np.ndarray:
    """The JSON document `metadata` as a ``uint8`` array of its UTF-8 bytes."""
    return np.frombuffer(json.dumps(metadata, default=utils.json_serial).encode(), np.uint8).copy()


def decode(array: np.ndarray) -> dict[str, Any]:
    """The JSON document stored by :func:`encode` in `array`."""
    return json.loads(np.asarray(array, dtype=np.uint8).tobytes().decode("utf-8"))


def write_metadata(path: Path, comm: MPI.Comm, metadata: dict[str, Any], backend: str) -> None:
    """Write `metadata` into the geometry file `path`, replacing any metadata it holds.

    Every rank must call it. Rank 0's document is written, so that every rank writes the
    same bytes.
    """
    array = comm.bcast(encode(metadata), root=0)
    io4dolfinx.write_attributes(
        filename=path, comm=comm, name=GROUP, attributes={KEY: array}, backend=backend
    )


def read_metadata(path: Path, comm: MPI.Comm, backend: str) -> dict[str, Any] | None:
    """The metadata of the geometry file `path`, or None if it has none (format 0).

    Every rank must call it.
    """
    try:
        attributes = io4dolfinx.read_attributes(
            filename=path, comm=comm, name=GROUP, backend=backend
        )
    except KeyError:
        # h5py: the file has no such group
        return None
    if KEY not in attributes:
        # adios2 raises nothing for a missing group: it returns the attributes it found, none
        return None
    return decode(attributes[KEY])
