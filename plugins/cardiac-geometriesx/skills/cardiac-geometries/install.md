# Installing cardiac-geometriesx

It needs DOLFINx 0.10 or newer and Python 3.12 or newer. pip cannot install DOLFINx itself, so
start from conda or a DOLFINx image. Ask before installing anything.

```bash
conda install -c conda-forge cardiac-geometriesx     # brings DOLFINx
python3 -m pip install cardiac-geometriesx           # DOLFINx is already installed
```

Docker, without installing anything (the entry point of the image is `geox`):

```bash
docker run --rm -v "$PWD":/home/shared -w /home/shared ghcr.io/computationalphysiology/cardiac-geometriesx:latest lv-ellipsoid lv --create-fibers --fiber-angle-endo 60 --fiber-angle-epi -60
```

## What each feature needs

| Feature | Install as well |
|---|---|
| `cardiac_geometries.mesh.ukb` | `ukb-atlas`; the first call downloads the atlas to `~/.ukb` |
| rule-based fibers (`cardiac_geometries.mesh.biv_ellipsoid`, `cardiac_geometries.mesh.ukb`, `geox fibers`) | `fenicsx-ldrb` |
| `coordinates=("cobiveco",)` or `coordinates=("uvc",)` | `cardiac-geometriesx[coordinates]` (cardiac-coordinates 0.5 or newer) |
| `cardiac_geometries.mesh.from_volume`, plots | `cardiac-geometriesx[pyvista]` |
| `geox gui` | `cardiac-geometriesx[gui]` |

The analytic fibers of `cardiac_geometries.mesh.lv_ellipsoid`, `cardiac_geometries.mesh.slab` and
the cylinders need nothing extra. cardiac-coordinates is not on conda-forge yet: install it with
pip, also in a conda environment.
