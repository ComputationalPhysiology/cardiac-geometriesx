FROM ghcr.io/fenics/dolfinx/lab:stable

ENV PYVISTA_JUPYTER_BACKEND="html"

# The h5py wheels are built without MPI: build h5py against the MPI HDF5 of the image
RUN python3 -m pip install --no-cache-dir pkgconfig && \
    CC=mpicc HDF5_MPI=ON HDF5_DIR=${HDF5_ROOT:-/usr/local} \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-binary=h5py h5py

COPY . /repo
WORKDIR /repo

# scifem is compiled against the DOLFINx of the image, so without build isolation
RUN python3 -m pip install --no-cache-dir --group build && \
    python3 -m pip install --no-cache-dir --no-build-isolation scifem
RUN python3 -m pip install --no-cache-dir ".[docs]"

ENTRYPOINT ["geox"]
