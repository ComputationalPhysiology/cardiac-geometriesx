# Hexahedral meshes in cardiac-geometriesx (piece 1)

## Why

Henrik wants hexahedral meshes supported natively across the cardiac toolchain:
- the paper should not have to list "no hexahedra" as a limitation;
- users ask for them.

This is piece 1 of 5. The pieces done so far:
- piece 0 (core): `cardiac-geometries-core` 2.3.0 builds every generator in hexahedra;
- piece 4 (ukb-atlas): builds open and clipped biv and lv hexahedral meshes.

This piece makes cardiac-geometriesx (cgx) pass a cell type through to them. Everything cgx then does with the mesh has to work on hexahedra, or say clearly that it doesn't yet. Two later pieces finish the downstream work:
- piece 2: fenicsx-ldrb fibers on hexahedra;
- piece 3: cardiac-coordinates (UVC, Cobiveco, AHA) on hexahedra.

## Goals

- **The switch.** Every generator except `slab_in_bath` takes `cell_type`:
  - values `"tetrahedron"` (the default) and `"hexahedron"`;
  - for `lv_ellipsoid_2D` these mean triangles and quadrilaterals, as in core, which also accepts `"triangle"` and `"quadrilateral"` (cgx passes them on);
  - the CLI takes `--cell-type tet|hex`, as core's CLI does, the 2D LV included.

  The generators are `lv_ellipsoid`, `lv_ellipsoid_2D`, `biv_ellipsoid`, `slab`, `slab_dolfinx`, `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`, `cylinder_D_shaped` and `ukb`.
- **`mesh_backend`** (`"gmsh"`, `"numpy"` or None, as in core; `--mesh-backend`) goes through to core on the generators core meshes. cgx already has an unrelated `io_backend`; keep both names as they are.
- **Hexahedra are native:** core's structured meshes and ukb-atlas's hex meshes. Nothing is split or converted.
- **`ukb`** passes `--cell-type hex` to `ukb-atlas mesh`, with or without `clipped`, for the `biv` and `lv` geometries. `biv-closed` and `lv-closed` with hexahedra raise before anything is generated; ukb-atlas has no closed hex mesh.
- **`info.json` records `cell_type` and `mesh_backend`**, so `Geometry.refine`, reuse checks and recipes see them. Recipes (`geox build`) take both keys automatically, because recipes read the generator signatures.
- **Downstream on hexahedra, tested on at least one hex geometry each, in serial and on 2 ranks:**
  - the analytic fibers (`fibers/*.py`) of `lv_ellipsoid` (both `fiber_transmural` options), `slab` and all four cylinders. Checked 2026-12-22 by forcing core to hexahedra under cgx's own generators: unit, finite fibers in `P_1`, `P_2` and `Quadrature_2`, serial and 2 ranks;
  - `lv_ellipsoid(aha=True)`: the analytic AHA segments (`lv_aha`) give all 17 tags on hexahedra, as on tetrahedra. (On the cylinders `aha=True` gives only the volume tag on both cell types today; that stays as it is.)
  - `Geometry.save` / `from_file`, `export`, `summary`, `check`, `convert`;
  - `geox celltype`: its Laplace solves are generic, so test them.
- **Refinement on hexahedra:** `Geometry.refine` and `geox refine` (`refine.py`) refine hex meshes uniformly with our own code. DOLFINx refines only simplices.
  - Each hex becomes 8.
  - Cell and facet tags are carried over.
  - P1 and DG0 fields are carried the way `refine.py` already carries them.
  - Fibers are computed again from `info`, as for tetrahedra today.

  It must work on 2 ranks, and give the same tags as in serial.
- **`from_volume` accepts hexahedral volumes** (linear hexahedra). The boundary surfaces must then be quadrilateral surfaces: a facet gets a surface's name if that surface has a quad with the same four vertices. A volume mixing tets and hexes raises. Triangle surfaces with a hex volume (or quads with a tet volume) raise, naming the mismatch.

## Non-goals

- `slab_in_bath`: deprecated, unchanged.
- Mixed tet/hex meshes.
- Splitting tetrahedra into hexahedra, or hexahedra into tetrahedra, inside cgx. (Core already builds its numpy tets by splitting hexes; that is core's business.)
- UVC, Cobiveco, the BiV regions and LDRB fibers on hexahedra beyond the clear errors below, unless the first task finds they already work (pieces 2 and 3).
- Paper changes: they need Henrik's separate approval.

## Anti-goals

- **A tetrahedral user notices nothing.** Tetrahedral meshes, marker names and ids, and results stay as cgx 0.26 makes them. The exception is the one marker change that core 2.x forces on the cylinders (below), which the changelog states.
- **A hex request never silently becomes a tet mesh**, or vice versa.
- **No hex geometry is written with fields that are wrong for it.** A step that cannot run on hexahedra raises before writing; it never writes zeros or interpolated stand-ins.

## Constraints and decisions

- **Dependencies:**
  - `cardiac-geometries-core[gmsh]>=2.3`, because gmsh is now an optional extra in core and cgx's tet defaults need it;
  - `ukb-atlas>=2.3.0`, the first release with the clipped biv hex mesh (checked: `build_clipped_biv` is in tag v2.3.0, which is on PyPI).
- **Tet defaults stay on gmsh (Henrik, 2026-12-22).** For tetrahedra, cgx passes `mesh_backend="gmsh"` to core unless the user names a backend. This includes slab and the cylinders, where core 2.x's own default is numpy.
  - This keeps today's meshes.
  - It also keeps order 3 working: on core 2.3 with core's defaults, the 5 order-3 slab/cylinder CLI tests fail, because numpy stops at order 2.
  - For `cell_type="hexahedron"` with no backend, core picks numpy (the only hex backend for these shapes); cgx passes None.
- **Cylinder markers:** core 2.x splits the old `INSIDE` into `INSIDE`, `INSIDE_TOP` and `INSIDE_BOTTOM` (and the outside likewise), with fixed ids, for both backends. cgx takes core's markers as they are; it has no mapping of its own today, and its suite passes on core 2.3 apart from the order-3 tests. The changelog says that cavity loads on a cylinder must cover the three inside markers.
- **`slab_dolfinx`** takes `cell_type` and passes `CellType.hexahedron` to `dolfinx.mesh.create_box`, with markers identical to the tet version.
- **Clear errors on hexahedra:**
  - **UVC and Cobiveco** (`coordinates=...` on `lv_ellipsoid`, `biv_ellipsoid`, `ukb`, `from_volume`): raise a `ValueError` that names the option and says hexahedra need cardiac-coordinates support (piece 3). It is raised at argument checking, before any mesh is generated.
  - **The BiV regions of `ukb(aha=True)`** (`biv_aha`, `biv_regions`): the first task checks whether they work on the UKB hex mesh. If they do, they are allowed and tested; if not, they raise like the coordinates. This is the same rule as for LDRB below. `lv_ellipsoid(aha=True)` is analytic and works (above).
  - **LDRB fibers** (`biv_ellipsoid`, `ukb`, `from_volume` with `fiber_method="ldrb"`, `geox fibers`): first check whether fenicsx-ldrb 0.6 already gives valid fibers on the hex BiV and the UKB hex mesh. If it does, test it and allow it. If not, raise like the coordinates, naming LDRB and piece 2. The plan's first task settles this and records the outcome.
- **Higher order with hexahedra:**
  - `order=2` works where core and ukb-atlas build it;
  - `order=3` with hexahedra raises at argument checking (core's numpy backend stops at 2);
  - refinement of order-2 hex meshes: refine the order-1 corners and place the new nodes on the order-2 geometry map, or raise if that is out of reach. That is the builder's call, recorded in the plan.
- **Naming:** `Q_2` keeps the toolchain's meaning of a quadrature space (`utils.quads`), also on hexahedra; the docs state this next to the hex section.
- **Behaviour of existing arguments:** keyword-only additions with today's defaults; no renames.
- **Version:** a minor release of cgx (0.27.0). The tet defaults are unchanged, but the core 2.x cylinder markers are a visible change, and the changelog says so.

## Approaches considered

- **Native pass-through (chosen).** Hand `cell_type` to core and ukb-atlas, which now build hexahedra natively, and make cgx's own steps cell-type aware. It is simple, and the mesh is exactly what core and ukb-atlas test.
- **Split tetrahedra into hexahedra in cgx (dropped).** This was the earlier plan for shapes core could not mesh in hexahedra. Core 2.3 now meshes them all, so it would only add worse-quality cells.
- **Accept core 2.x's numpy default for tets (rejected by Henrik).** It would match core, but it would change existing slab and cylinder meshes and break order 3.

## Left to the builder

- How the uniform hex refinement is written, provided it meets the goals: e.g. build the refined topology on the original cells and let DOLFINx distribute it, or refine per rank with consistent new-node numbering.
- Where the hex checks live (one helper, e.g. in `utils`, is expected).
- Test sizes. Keep hex tests coarse; the CI runs serial and `mpirun -n 2`.
- The docs: a short "Hexahedral meshes" section in the docs and README, with what works and what raises, and a gallery or demo entry if one fits.

## Testing

- Every generator with `cell_type="hexahedron"`: the cell type, the markers (same names and ids as tets, except where core differs), and fibers where `create_fibers` is set. Serial and 2 ranks.
- The default (tet) path: today's tests keep passing unchanged. The 5 order-3 tests pass again, because tets stay on gmsh.
- `from_volume` with a hex volume plus quad surfaces; mismatch errors.
- Refinement: hex tags and cell counts (8×), serial equals 2 ranks.
- Every clear error is tested by its message.
