# Geometry files, recipes and patient meshes

## The file

`geometry.h5` (or `geometry.bp`, with `io_backend="adios2"`) holds the mesh, the tags, the
fibers, the fields, the unit and the marker names. It is all a simulation needs; the other files in
`outdir` are by-products.

| Command | What it does |
|---|---|
| `geox inspect FILE` | prints what the file holds, then checks it |
| `geox check FILE` | checks it against the standard, exit code 1 on an error |
| `geox export FILE` | writes VTU files for ParaView |
| `geox fibers FILE --ldrb angles.toml --fiber-space Quadrature_6` | computes Bayer fibers into the file, replacing earlier ones |
| `geox celltype FILE` | computes the transmural cell type into the file |
| `geox rotate IN OUT --target-normal 1 0 0` | turns the base normal, which points into the heart, to a direction |
| `geox refine IN OUT --levels 1` | refines, carrying tags and fields but not fibers; a `celltype` field is carried if it was made with `geox celltype FILE --space DG_0`; on the default `P_1`, drop it with `--drop celltype` and compute it again |
| `geox convert OLD_FOLDER OUT --mapping mapping.toml` | turns an older geometry into one file |
| `geox build RECIPE OUT` | builds a file from a recipe |

In Python, `Geometry.refine` differs from `geox refine`: it computes the fibers again.

## Recipes

A recipe has `[generator]` or `[source]` (an existing file), then any of `[rotate]`, `[refine]`,
`[fibers]` and `[celltype]`, which always run in that order.

```toml
[generator]
type = "biv_ellipsoid"     # the name of the Python function, and its arguments
char_length = 0.8

[fibers]
method = "ldrb"
space = "P_1"

[fibers.angles]            # degrees; or angles = "ldrb.toml" under [fibers]
alpha_endo_lv = 60.0
alpha_epi_lv = -60.0
beta_endo_lv = 0.0
beta_epi_lv = 0.0
```

```bash
geox build biv.toml biv.h5
```

`recipe.up_to_date("biv.toml", "biv.h5")` (from `cardiac_geometries import recipe`) tells whether
the file is still the one the recipe describes. Angles left out take fenicsx-ldrb's defaults (40,
-50, -65, 25), so give all four LV angles.

## Patient meshes

`cardiac_geometries.mesh.from_volume` reads a linear tetrahedral or hexahedral volume (VTU, VTK)
and labels its boundary, either from one surface file per marker or with a rule:

```python
import cardiac_geometries

geo = cardiac_geometries.mesh.from_volume(
    "patient",
    "volume.vtu",
    surfaces={"LV_ENDO": "lv.ply", "RV_ENDO": "rv.ply", "EPI": "epi.ply", "BASE": "base.ply"},
    scale=1e-3,  # micrometres to mm
    unit="mm",
    create_fibers=True,
    fiber_method="ldrb",
)
```

- Every boundary facet must lie on exactly one surface, whose points are those of the volume
  (`tol` allows a distance).
- Use the marker names above (and `MV`, `AV`, `TV`, `PV` for valves), so that the fiber methods and
  the coordinates find their boundaries.
- For hexahedra write the surfaces as VTP or VTK, not PLY.
