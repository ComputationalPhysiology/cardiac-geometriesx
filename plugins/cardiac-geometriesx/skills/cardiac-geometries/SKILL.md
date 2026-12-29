---
name: cardiac-geometries
description: Make cardiac geometries for dolfinx/FEniCSx with cardiac-geometriesx (Python or the geox command line) - LV and BiV ellipsoids, slabs, cylinders, UK Biobank atlas hearts and patient meshes, in tetrahedra or hexahedra, with boundary markers, rule-based fibers, AHA regions and ventricular coordinates in one geometry file. Use when the user needs a heart mesh or geometry for a dolfinx simulation, wants to convert, check, refine, rotate or add fibers to a geometry file, or does not know which of the cardiac geometry packages (cardiac-geometries-core, ukb-atlas, fenicsx-ldrb, cardiac-coordinates, fenicsx-warp) to use.
---

# Cardiac geometries for dolfinx with cardiac-geometriesx

cardiac-geometriesx makes a `Geometry`: a dolfinx mesh with facet and cell tags, named markers,
fibers, fields and a unit, saved in one self-describing file. It calls the other packages of the
family, so most tasks that involve several of them start here:

| Step | Package that does it | From cardiac-geometriesx |
|---|---|---|
| idealised shapes | cardiac-geometries-core | `cardiac_geometries.mesh.lv_ellipsoid`, `cardiac_geometries.mesh.biv_ellipsoid`, ... |
| atlas shapes | ukb-atlas | `cardiac_geometries.mesh.ukb` |
| rule-based fibers | fenicsx-ldrb | `create_fibers=True`, `geox fibers` |
| coordinates and regions | cardiac-coordinates | `coordinates=("cobiveco",)`, `aha=True` |
| many shapes from one template mesh | fenicsx-warp | not called from here: use its skill |

Work through the five steps in order. Ask one question at a time.

Reference files (read when a step needs them):
- [install.md](install.md): pip, conda and Docker, and which extra each feature needs
- [generators.md](generators.md): every generator, its unit, markers, fibers, hexahedra and regions
- [files.md](files.md): the geometry file, the `geox` file commands, recipes and patient meshes
- [gotchas.md](gotchas.md): settings that fail or silently give something else than intended

## Step 1: Check the environment

```bash
python3 -c "import dolfinx, importlib.metadata as m; print(dolfinx.__version__, m.version('cardiac-geometriesx'))"
```

This skill describes cardiac-geometriesx 0.28. If the import fails, or a feature needs a package
that is missing, go to [install.md](install.md). Ask before you install anything.

## Step 2: Interview the user

Skip a topic when the answer is clear or would not change what you build.

1. **What the geometry is for**: electrophysiology, mechanics, a benchmark, a figure. If their
   solver does not use dolfinx, hand over to **cardiac-geometries-core-meshing** (idealised) or
   **ukb-atlas-meshing** (atlas), which write `.msh` files.
2. **The shape**: idealised LV or BiV, slab, cylinder, a UK Biobank heart (mean or a given shape,
   with valves or clipped flat), or their own mesh.
3. **The dimensions, unit and resolution.** The generators have different units
   ([generators.md](generators.md)).
4. **Fibers**: none, analytic or rule-based; the angles; and the function space, which should be
   the one their solver evaluates fibers in (often a quadrature space).
5. **Regions or coordinates**: AHA segments, RV regions, Cobiveco or UVC.
6. **Cell type and order**: tetrahedra (default) or hexahedra, linear or quadratic.
7. **How it is run**: a Python script, one `geox` command, or a recipe that rebuilds the file.

## Step 3: Propose alternatives

Propose 2 or 3 options with trade-offs, recommend one, and wait for a yes. The choices that matter:

- **Idealised or atlas.** Ellipsoids are smooth, fast and fully parametrised. `cardiac_geometries.mesh.ukb`
  gives realistic anatomy, but downloads the atlas once and has fixed shapes (modes or PCA scores).
- **Clipped or with valves** (`cardiac_geometries.mesh.ukb`). `clipped=True` gives a flat `BASE`, which mechanics
  usually wants. The full geometry has four valve rims and no `BASE`, and allows Doste fibers.
- **Script or recipe.** `geox build` with a TOML recipe records how the file was made and can tell
  whether it is out of date; prefer it when others must reproduce the geometry.

## Step 4: Build

Pass every dimension, the mesh size and the angles explicitly. A BiV with fibers:

```python
from pathlib import Path

import cardiac_geometries

geo = cardiac_geometries.mesh.biv_ellipsoid(
    outdir=Path("biv"),
    char_length=0.5,  # cm, like all lengths of this generator
    create_fibers=True,
    fiber_angle_endo=60,
    fiber_angle_epi=-60,
    fiber_space="P_1",
)
print(geo.unit, geo.markers, geo.mesh.topology.index_map(3).size_global)
```

The same from the command line, where the angles must be given, since the defaults have the
opposite sign ([gotchas.md](gotchas.md)):

```bash
geox biv-ellipsoid biv --char-length 0.5 --rv-wall-thickness 0.4 --create-fibers --fiber-angle-endo 60 --fiber-angle-epi -60
```

Read it in the simulation with `Geometry.from_file`:

```python
from mpi4py import MPI

import cardiac_geometries

geo = cardiac_geometries.geometry.Geometry.from_file(MPI.COMM_WORLD, "biv/geometry.h5")
mesh, facet_tags, f0 = geo.mesh, geo.ffun, geo.f0
```

## Step 5: Check, then hand over

1. Run `geox check biv/geometry.h5` (exit code 1 on an error) and `geox inspect biv/geometry.h5`.
   Warnings `C5` about old facet names are expected for the ellipsoids.
2. Confirm that every marker the user's boundary conditions need is in `geo.markers`, and that the
   bounding box fits the dimensions **in the unit of the geometry**.
3. Look at the fibers: `geox export biv/geometry.h5` writes VTU files for ParaView.

Hand over the file, its unit, the markers, the fiber angles and space, and the script, command or
recipe that remakes it.

## Related skills

These packages are made to work together, and each has a skill of its own. Hand over to it when the
task moves there.

| Skill | Repository | Use it when |
|---|---|---|
| **cardiac-geometries-core-meshing** | `ComputationalPhysiology/cardiac-geometries-core` | an idealised shape is wanted as a gmsh `.msh` file, for a solver other than dolfinx; or what an ellipsoid or cylinder parameter means |
| **ldrb-fibers** | `finsberg/fenicsx-ldrb` | fibers are needed on a dolfinx mesh that already exists, or with control over the method and all angles |
| **ukb-atlas-meshing** | `ComputationalPhysiology/ukb-atlas` | an anatomical heart from the UK Biobank atlas is wanted as surfaces, a `.msh` file or corresponding points, without dolfinx |
| **mesh-warping** | `ComputationalPhysiology/fenicsx-warp` | many shapes with the same mesh topology are wanted, or an extreme shape cannot be meshed directly |
| **ventricular-coordinates** | `ComputationalPhysiology/cardiac-coordinates` | apicobasal, transmural or rotational coordinates, or AHA and RV regions, are needed on a BiV or LV mesh |

If a skill is not installed, offer the user its install command,
`npx skills add REPOSITORY --skill SKILL`, or read it at
`https://raw.githubusercontent.com/REPOSITORY/main/plugins/PACKAGE/skills/SKILL/SKILL.md`, where
`PACKAGE` is the last part of `REPOSITORY`.

For electrophysiology simulations on the finished mesh, `finsberg/fenicsx-beat` has the skill
**beat-simulation**.

## Ground rules

- Take functions, arguments and options from the installed package
  (`python3 -c "import cardiac_geometries as cg; help(cg.mesh.ukb)"`, `geox ukb --help`).
- State the unit of every length.
- Name markers through `geo.markers`: the tag numbers differ between generators.
- Compute fibers last. Refining, warping or replacing the mesh makes earlier fibers invalid.
