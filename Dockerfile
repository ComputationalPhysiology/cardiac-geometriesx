# We choose ubuntu 22.04 as our base docker image
FROM ghcr.io/fenics/dolfinx/lab:stable

ENV PYVISTA_JUPYTER_BACKEND="html"

COPY . /repo
WORKDIR /repo

RUN python3 -m pip install pkgconfig
RUN HDF5_MPI=ON HDF5_PKGCONFIG_NAME="hdf5" python3 -m pip install h5py --no-build-isolation --no-binary=h5py

RUN python3 -m pip install --group build
RUN python3 -m pip install scifem --no-build-isolation
RUN python3 -m pip install ".[docs]"
ENTRYPOINT ["/bin/bash"]
