import json
import shutil
import warnings
from pathlib import Path
from typing import NamedTuple, Sequence

import dolfinx
import io4dolfinx
import numpy as np

from ..utils import element2array, json_serial

# cardiac-coordinates solves the Laplace problem; without it (an optional dependency until it is
# on conda-forge) a copy of its function, from cardiac-coordinates 0.1.0.
try:
    from cardiac_coordinates.fiber_laplace import endo_epi_laplace

    #: whether the fallback is used (cardiac-coordinates is not installed)
    FALLBACK = False
except ImportError:
    from .._fallback import endo_epi_laplace  # type: ignore[no-redef]

    FALLBACK = True


class Microstructure(NamedTuple):
    f0: dolfinx.fem.Function
    s0: dolfinx.fem.Function
    n0: dolfinx.fem.Function


def save_microstructure(
    mesh: dolfinx.mesh.Mesh,
    functions: Sequence[dolfinx.fem.Function],
    path: Path,
    viz_path: Path | None = None,
    viz: bool = True,
    checkpoint: bool = True,
    backend: str | None = None,
) -> None:
    """Save the fibers `functions` (``f0``, ``s0`` and ``n0``, in that order).

    With `viz`, they are written for visualisation beside `path`. With `checkpoint`, they are
    written into the io4dolfinx file `path`, and their elements are recorded: in the file's
    metadata if it has format-1 metadata (:mod:`cardiac_geometries.metadata`), which they join,
    or else in ``microstructure_<stem>.json`` beside it (format 0).
    """
    if len(functions) == 0:
        return
    # Save for paraview visualization

    if viz:
        if functions[0].function_space.ufl_element().family_name == "quadrature":
            from scifem.xdmf import XDMFFile

            if viz_path is None:
                viz_path = path.parent / "microstructure-viz.xdmf"

            viz_path = viz_path.with_suffix(".xdmf")
            viz_path.unlink(missing_ok=True)
            viz_path.with_suffix(".h5").unlink(missing_ok=True)

            with XDMFFile(viz_path, functions) as xdmf:
                xdmf.write(0.0)

        else:
            if viz_path is None:
                viz_path = path.parent / "microstructure-viz.bp"
            viz_path = viz_path.with_suffix(".bp")
            shutil.rmtree(viz_path, ignore_errors=True)
            try:
                with dolfinx.io.VTXWriter(
                    mesh.comm, viz_path, list(functions), engine="BP4"
                ) as file:
                    file.write(0.0)
            except (RuntimeError, ValueError) as ex:
                print(f"Failed to write microstructure: {ex}")

    # Save with proper function space

    if checkpoint:
        from ..geometry import infer_io_backend, microstructure_path
        from ..metadata import read_metadata, write_metadata
        from ..standard import FIBER_NAMES

        comm = mesh.comm
        path = Path(path)
        backend = backend or infer_io_backend(path)
        named = dict(zip(FIBER_NAMES, functions))
        # Keyed by the names the functions are written under, which from_file reads
        elements = {name: element2array(u.ufl_element()) for name, u in named.items()}
        exists = comm.bcast(path.exists() if comm.rank == 0 else None, root=0)
        document = read_metadata(path, comm, backend) if exists else None
        for name, u in named.items():
            io4dolfinx.write_function(u=u, filename=path, name=name, backend=backend)
        if document is not None:
            # A format-1 file: from_file reads the fibers from its metadata, never a sidecar
            document["microstructure"].update(elements)
            write_metadata(path, comm, document, backend)
        elif comm.rank == 0:
            microstructure_path(path).write_text(
                json.dumps(elements, indent=4, default=json_serial)
            )
        comm.barrier()


def normalize(u):
    return u / np.linalg.norm(u, axis=0)


# Conjugate gradients with algebraic multigrid: faster than a direct solver in serial and in
# parallel; a solve that does not converge raises an error
LAPLACE_PETSC_OPTIONS = {
    "ksp_type": "cg",
    "pc_type": "gamg",
    "ksp_rtol": 1e-10,
    "ksp_error_if_not_converged": True,
}


def laplace(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    endo_marker: int,
    epi_marker: int,
    function_space: str,
):
    """Deprecated: use :func:`cardiac_coordinates.fiber_laplace.endo_epi_laplace`. Silent without
    cardiac-coordinates (`FALLBACK`): the deprecation starts once it is on conda-forge."""
    if not FALLBACK:
        warnings.warn(
            "cardiac_geometries.fibers.utils.laplace is deprecated and will be removed in the next "
            "major release; use cardiac_coordinates.fiber_laplace.endo_epi_laplace",
            DeprecationWarning,
            stacklevel=2,
        )
    return endo_epi_laplace(mesh, ffun, endo_marker, epi_marker, function_space)
