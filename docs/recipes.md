# Geometry recipes

A **recipe** is a TOML file that describes how one geometry file is built: a generator, or an
existing geometry file, and then the steps that rotate it, refine it, and compute its fibers and
cell types. `geox build` reads the recipe and writes the file. The file records the recipe it was
built from, so a simulator can tell whether the file is still the one the recipe describes.

```{contents}
:local:
:depth: 2
```

## geox build

```
geox build RECIPE OUT
```

`OUT` is the geometry file to write, and its suffix picks the backend (`.h5` for `h5py`, `.bp`
for `adios2`). `build` writes the file and nothing beside it. It refuses, before anything is
written, an `OUT` that is the recipe itself, one of the files the recipe reads (its `[source]`,
say) or a folder. `OUT` is replaced only once the build has succeeded.

`build` is a loop over the same file functions as the single commands (`cardiac_geometries.steps`),
through files in a work folder `.<stem of OUT>-build-<random>` beside `OUT`. The folder is removed
afterwards, on failure too. A built file therefore equals the one that the commands give when run
by hand in the same order. In Python:

```python
from cardiac_geometries.recipe import build, up_to_date

geo = build("geometry.toml", "biv.h5")
```

## The recipe

A recipe has exactly one of `[generator]` and `[source]`, and any of the steps `[rotate]`,
`[refine]`, `[fibers]` and `[celltype]`. The steps run in a fixed order, whatever their order in
the file:

1. generate, or read the source file;
2. `[rotate]`;
3. `[refine]`;
4. `[fibers]`;
5. `[celltype]`.

The fibers and the cell types are therefore computed on the refined mesh. Relative paths are read
from the recipe's folder, not from the working directory.

The first example is the UK Biobank atlas mean at end diastole, in metres, rotated, with
fenicsx-ldrb fibers on quadrature points:

```toml
# geometry.toml:  geox build geometry.toml biv.h5
[generator]
type = "ukb"
mode = -1
std = 0.0
case = "ED"
clipped = true
char_length_max = 10.0
char_length_min = 10.0
scale = 1e-3
unit = "m"

[rotate]
target_normal = [1.0, 0.0, 0.0]

[fibers]
method = "ldrb"
space = "Quadrature_6"
angles = "ldrb.toml"           # or inline, as [fibers.angles]
```

The second starts from that file instead, refines it twice and computes fibers on the finer mesh,
with cell types:

```toml
# geometry_ep.toml:  geox build geometry_ep.toml biv_ep.h5
[source]                       # instead of [generator]: an existing geometry file
file = "biv.h5"

[refine]
levels = 2

[fibers]
method = "ldrb"
space = "DG_0"
angles = "ldrb.toml"

[celltype]
endo = 0.3
epi = 0.3
```

### The tables

| Table | Keys | Same as |
|---|---|---|
| `[generator]` | `type`, one of `ukb`, `biv_ellipsoid`, `lv_ellipsoid`, `lv_ellipsoid_2D`, `slab`, `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`, `cylinder_D_shaped` and `from_volume`, and the parameters of that generator's Python function | `geox <generator>` |
| `[source]` | `file`, a geometry file of format 1 (a file, or a folder holding one). Convert a file of format 0 with `geox convert` first | |
| `[rotate]` | `target_normal` (three numbers, required), `base_marker` (default `BASE`). The base normal, which points into the heart, is turned to `target_normal` | `geox rotate` |
| `[refine]` | `levels` (an integer of at least 1, required), `drop` (a list of field names) | `geox refine` |
| `[fibers]` | `method` (`"ldrb"`), `space` (`family_degree`, such as `"P_1"`, `"DG_0"` or `"Quadrature_6"`; default `"P_1"`), `angles` (a path, or an inline table) | `geox fibers` |
| `[celltype]` | `endo`, `epi` (default 0.3 each), `space` (default `"P_1"`) | `geox celltype` |

A key of `[generator]` is a parameter of the Python function of that name. `build` sets `outdir`,
`comm`, `io_backend`, `verbose` and `reuse_mesh` itself, so they are not keys. `slab_in_bath` is
deprecated and not a recipe generator. `from_volume`'s `volume` and `data`, and the paths in its
`surfaces` table (name to path), are read from the recipe's folder; `data` is the TOML file that
`geox from-volume --data` reads, and `rule` is not available since it is a Python function.

The base normal that `[rotate]` (and `geox rotate`) turns is the normal of the plane through the
base facets, pointing **into the heart**: from the base's centroid towards the mesh's. So with
`target_normal = [1.0, 0.0, 0.0]` the heart lies on the +x side of its base, and the result is
the same on any number of ranks.

### What a recipe refuses

`load_recipe` refuses a recipe, naming the problem, when:

- it has both or neither of `[generator]` and `[source]`;
- it has a table or a key it does not know;
- a value is of the wrong kind (a string for `levels`, a path for a number);
- a generator is unknown, or lacks a required key;
- `[fibers]` is given together with a generator's own fiber options (`fiber_angle_endo`,
  `fiber_space`, `fiber_method`, `fiber_angles`, `from_volume`'s `fibers`, or
  `create_fibers = true`). A `[fibers]` table replaces them. The exception is
  `create_fibers = false`, which says the same thing and is accepted;
- a fiber `space` is not of the form `family_degree` (`"P1"`, say, for `"P_1"`).

`resolve`, which `build` calls before it makes its work folder, also refuses a `[source]` that is
of format 0 or a folder with no geometry file in it, and a `from_volume` data file that gives
`[fibers]` beside a `[fibers]` table. A file the recipe reads that is missing raises
`FileNotFoundError`, naming it.

(geometry-recipes-angles)=
## The angles file

`[fibers]` takes fenicsx-ldrb's angles, in degrees, either as a path to a TOML file or inline as
`[fibers.angles]`. The keys are the twelve `alpha` and `beta` angles of `endo` and `epi` in the
`lv`, `rv` and `sept`:

```toml
# ldrb.toml: fenicsx-ldrb's angle keywords, in degrees
alpha_endo_lv = 60.0
alpha_epi_lv = -60.0
alpha_endo_rv = 90.0
alpha_epi_rv = -25.0
beta_endo_lv = -20.0
beta_epi_lv = 20.0
beta_endo_rv = 0.0
beta_epi_rv = 20.0
```

An unknown key is refused. A missing one takes the default: `alpha_endo_lv` 40, `alpha_epi_lv`
−50, `beta_endo_lv` −65 and `beta_epi_lv` 25, and a missing RV or septum angle takes the value of
the LV's. So `ldrb.toml` above leaves `alpha_endo_sept` at 60. One file can be shared by several
recipes, and by `geox ukb --ldrb` and `geox fibers --ldrb`, which read the same format.

All twelve angles are passed to fenicsx-ldrb explicitly. **An explicit zero is nevertheless
replaced:** in fenicsx-ldrb 0.5.0, `compute_fiber_sheet_system` does `beta_endo_rv = beta_endo_rv
or beta_endo_lv`, so an RV or septum angle of `0.0`, such as `beta_endo_rv = 0.0` above, becomes the
LV's angle. The test `test_an_explicit_zero_angle_reaches_ldrb` pins this as a known failure until
fenicsx-ldrb tests for `None` instead.

## The step commands

Each step is also a command, and each writes format 1.

| Command | What it does |
|---|---|
| `geox rotate IN OUT --target-normal X Y Z [--base-marker BASE]` | Rotates the geometry so that its base normal, which points into the heart, is the target. `OUT` is a file (an existing adios2 `.bp` folder is replaced). `IN` is a geometry file of format 1, a folder holding one, or a folder of the older `mesh.xdmf` layout; a file of format 0 is refused (convert it with `geox convert` first). Runs on any number of ranks, with the same result. The electrodes, the fibers, and the fields of 3-vectors and 3 x 3 tensors are rotated with the mesh; tags and scalar fields are carried as they are, and any other field is dropped with a warning |
| `geox refine IN OUT --levels N [--drop NAME]...` | Refines uniformly `N` times (at least 1), carrying the tags and fields. A mesh of degree 2 or more is refused |
| `geox fibers FILE [--ldrb ANGLES.toml] [--fiber-space SPACE]` | Computes LDRB fibers into the file (default space `P_1`, `family_degree`; fenicsx-ldrb's defaults without `--ldrb`). Fibers already in the file are replaced, with a warning. Records `info["fibers"]` |
| `geox celltype FILE [--endo 0.3] [--epi 0.3] [--space P_1]` | Computes `celltype` into the file |
| `geox ukb OUTDIR --scale S --unit U --ldrb ANGLES.toml` | The atlas generator with scaling and angles. `--unit` defaults to mm and is required when `--scale` is not 1; `--ldrb` implies `--create-fibers`, and is refused with `--no-create-fibers`, `--fiber-angle-endo`, `--fiber-angle-epi` and `--fiber-method doste` |

(geometry-recipes-refine)=
### Refinement

`geox refine` follows these rules (`cardiac_geometries.refine`):

- a mesh of degree 2 or more (curved cells) is refused, since dolfinx refines straight cells
  only. Generate the finer mesh directly instead;
- a P1 field is interpolated, and a DG0 field is inherited by the children of each cell;
- a categorical P1 field (`celltype`, say) cannot be interpolated, and is refused unless it is
  dropped with `--drop`. Recompute it on the refined mesh with `geox celltype`, or a `[celltype]`
  step;
- cell and facet tags are carried;
- edge and vertex tags, and their markers, are dropped with a warning;
- any other field (not P1 or DG0, or tags of another dimension) is refused unless dropped;
- the fibers are not carried: a P1 fiber field interpolated to a midpoint is shorter than unit
  length, and a quadrature field cannot be interpolated. Compute them on the refined mesh with
  `geox fibers`, or a `[fibers]` step;
- the file records `info["mesh_refinement"] = {"levels": n, "dropped": [...]}`, the totals of
  every refinement the geometry went through (a file refined once, then twice more, records 3). The key
  `info["refine"]` is ukb's atlas-surface refinement, so it is not used.

`Geometry.refine` is unchanged: it regenerates the fibers from `info`.

## What a built file records

`info["recipe"]` holds the **resolved** recipe: every default filled in, the angles inlined, an
enum by its name (`ghost_mode = "none"`), and a default of `None` left out, since TOML has no null.
A recipe with `[fibers]` records `create_fibers = false` in its generator. Paths are recorded as
written.

`info["inputs"]` holds the sha256 of each file the build read (the angles file, a source geometry
file, a volume), keyed by the path as written. A `[source]` folder is hashed through the geometry
file inside it.

The resolved recipe holds the generator defaults of the installed cardiac-geometriesx. An
upgrade that adds a generator parameter, or changes a default, therefore changes the resolved
recipe, and makes the files built before it out of date.

A step command run on a built file changes it, so the file it writes leaves out `recipe` and
`inputs`: it is no longer the file the recipe describes. `geox refine` also leaves out
`info["fibers"]`, since it drops the fibers.

### inspect --recipe

```
geox inspect biv_ep.h5 --recipe > recipe_again.toml
```

prints the recorded recipe as TOML, which `geox build` builds again, so the file can be rebuilt
from itself. The paths in it are those of the original recipe, and, as in any recipe, they are read
from the folder of the recipe file being built, not from the working directory. So save the
printed recipe in the original recipe's folder, or edit its paths.

### up_to_date

```python
from cardiac_geometries.recipe import up_to_date

if not up_to_date("geometry.toml", "biv.h5"):
    build("geometry.toml", "biv.h5")
```

`up_to_date(recipe, out)` is false when `out` is missing, records no recipe, or its recorded
recipe or inputs differ from the recipe now, so a changed angles file or source file counts. It is
the test that a simulator makes before it builds a geometry again.
