![_](docs/_static/logo.png)

[![Create and publish a Docker image](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/docker-image.yml/badge.svg)](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/docker-image.yml)
[![Test package](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/test.yml/badge.svg)](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/test.yml)
[![Test package MPI](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/test-mpi.yml/badge.svg)](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/test-mpi.yml)
[![Pre-commit](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/ComputationalPhysiology/cardiac-geometriesx/actions/workflows/pre-commit.yml)
[![PyPI version](https://badge.fury.io/py/cardiac-geometriesx.svg)](https://badge.fury.io/py/cardiac-geometriesx)

# Cardiac geometries

Cardiac geometries is a software package built on top of [`cariac-geometries-core`](https://github.com/ComputationalPhysiology/cardiac-geometries-core) that adds support for creating idealized cardiac geometries for dolfinx.

There are two ways you can use `cardiac-geomtries`, either using the command line interface, e.g
```
geox lv-ellipsoid --create-fibers lv-mesh --fiber-space P_2
```

or using the python API e.g
```python
geo = cardiac_geometries.mesh.lv_ellipsoid(outdir="lv-mesh", create_fibers=True, fiber_space="P_2")
```

The geometry is saved with [`io4dolfinx`](https://github.com/jorgensd/io4dolfinx) to `geometry.h5` using the `h5py` backend. Pass `--io-backend adios2` (or `io_backend="adios2"` in the python API) to instead write `geometry.bp` using the `adios2` backend. `Geometry.from_file` reads either file.

The file is self-describing: it holds the mesh, the tags, the fibers and the fields, and records the unit, the names of the tags and what each field means. Geometries made before this (an io4dolfinx file with JSON files beside it) still load, and `geox convert` turns them into one file. The standard is described in the [documentation](https://computationalphysiology.github.io/cardiac-geometriesx/docs/geometry_file.html). These commands work on the file:

```
geox convert OLD_FOLDER new.h5 --mapping mapping.toml   # an old geometry into one file of the standard
geox celltype geometry.h5                               # compute the transmural cell type into the file
geox inspect geometry.h5                                # print what the file holds, then check it
geox check geometry.h5                                  # check it against the standard, exit 1 on an error
geox export geometry.h5                                 # write VTU files for ParaView
geox rotate geometry.h5 rotated.h5 --target-normal 1 0 0  # align the base normal with a target
geox refine geometry.h5 fine.h5 --levels 1 --drop celltype  # refine, carrying the tags and fields
geox fibers geometry.h5 --ldrb ldrb.toml                # compute LDRB fibers into the file
geox build recipe.toml geometry.h5                      # build a file from a recipe
```

A recipe is a TOML file that describes how a file is built, from a generator or an existing file through rotate, refine, fibers and cell types; see [Geometry recipes](https://computationalphysiology.github.io/cardiac-geometriesx/docs/recipes.html).

The generators write ParaView files into `OUTDIR/viz/` too (pass `--no-export` to skip it).

Every generator except `slab_in_bath` can also build its mesh in hexahedra: pass `--cell-type hex` (or
`cell_type="hexahedron"`). Tetrahedra stay the default. Fibers, the AHA regions, the ventricular
coordinates (with cardiac-coordinates >= 0.5.0), saving, `from_volume` and refinement work on hexahedra. See
[Hexahedral meshes](https://computationalphysiology.github.io/cardiac-geometriesx/docs/hexahedral.html).

## Install

To install the package you can use `pip`
```
python3 -m pip install cardiac-geometriesx
```
however, this assumes that you already have `dolfinx` pre-installed. You can also use `conda`
```
conda install -c conda-forge cardiac-geometriesx
```
or the provided docker image
```
docker pull ghcr.io/computationalphysiology/cardiac-geometriesx:latest
```
To start a new container interactive you can do
```
docker run --name geox -v $PWD:/home/shared -w /home/shared -it --entrypoint /bin/bash ghcr.io/computationalphysiology/cardiac-geometriesx:latest
```
or if you just want to create a mesh and exit you can run the command line interface directly (the entry point of the image is `geox`) e.g
```
docker run --rm -v $PWD:/home/shared -w /home/shared -it ghcr.io/computationalphysiology/cardiac-geometriesx:latest lv-ellipsoid --create-fibers lv-mesh --fiber-space P_2
```

### AI agent skill

cardiac-geometriesx ships an [agent skill](https://agentskills.io) that helps you make a cardiac
geometry for dolfinx: it checks your environment, asks what the geometry is for, proposes the
generator (idealised, UK Biobank atlas or patient mesh), fibers, regions and coordinates, and builds
and checks the geometry file. It also knows the related packages and hands over to their skills.

- **Claude Code:** `/plugin marketplace add ComputationalPhysiology/cardiac-geometriesx` then
  `/plugin install cardiac-geometriesx@cardiac-geometriesx`
- **Other agents** (Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode, ...):
  `npx skills add ComputationalPhysiology/cardiac-geometriesx --skill cardiac-geometries`
- **Manually:** copy [`plugins/cardiac-geometriesx/skills/cardiac-geometries`](https://github.com/ComputationalPhysiology/cardiac-geometriesx/tree/main/plugins/cardiac-geometriesx/skills/cardiac-geometries)
  into your agent's skills directory (e.g. `~/.claude/skills/`).

Then ask for what you want in plain words, for example

> Make a biventricular mesh with fibers that I can use in dolfinx

and the agent loads the skill on its own; or invoke it explicitly (`/cardiac-geometriesx:cardiac-geometries` in Claude Code,
`/cardiac-geometries` if you copied the folder). Update it with `/plugin marketplace update cardiac-geometriesx` or
`npx skills update`.

## Breaking changes

Since 0.26, the fibers of `lv_ellipsoid` vary the fiber angle in the ellipsoid's own transmural coordinate,
as in the benchmark of Land et al. (2015), rather than in a Laplace solution between ENDO and EPI. The fibers
differ from those of earlier versions, most near the apex. To get the earlier fibers, pass
`fiber_transmural="laplace"` (`--fiber-transmural laplace` on the command line). The choice is recorded in the
geometry's info, and `Geometry.refine` keeps it. A geometry saved by an earlier version records no choice, and
refining it keeps its Laplace fibers.

## Deprecations

The regions of the myocardium (the AHA segments, the RV regions and the transventricular coordinate) and the
transmural Laplace solution now come from [cardiac-coordinates](https://github.com/ComputationalPhysiology/cardiac-coordinates).
It is an optional dependency until it is on conda-forge (`pip install cardiac-geometriesx[coordinates]`): without it,
cardiac-geometriesx uses a copy of the functions it needs (`cardiac_geometries._fallback`, from cardiac-coordinates
0.1.0, with the same results), and the ventricular coordinates (`coordinates=`) are not available.
`cardiac_geometries.aha.*` and `cardiac_geometries.fibers.utils.laplace` keep working
and, when cardiac-coordinates is installed, raise a `DeprecationWarning` naming the replacement (`cardiac_coordinates.aha.*`,
`cardiac_coordinates.fiber_laplace.endo_epi_laplace`); they will be removed in the next major release.
`ukb(aha=True)` and `lv_ellipsoid(aha=True)` give the same cell tags as before.

## Authors
Henrik Finsberg (henriknf@simula.no)

## License
MIT

## Contributing
