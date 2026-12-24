# Hexahedral meshes

Every generator except `slab_in_bath` can build its mesh in hexahedra instead of tetrahedra.
The hexahedra are native structured meshes: [cardiac-geometries-core](https://github.com/ComputationalPhysiology/cardiac-geometries-core)
builds them for the idealised shapes, and [ukb-atlas](https://github.com/ComputationalPhysiology/ukb-atlas)
for the UK Biobank shapes. Nothing is split or converted.

## The switch

Pass `cell_type="hexahedron"` in Python, or `--cell-type hex` on the command line:

```python
geo = cardiac_geometries.mesh.lv_ellipsoid(
    outdir="lv-hex", create_fibers=True, cell_type="hexahedron"
)
```

```
geox lv-ellipsoid lv-hex --create-fibers --cell-type hex
```

Tetrahedra stay the default, and they are made as before: with gmsh. The mesh generator in
cardiac-geometries-core is chosen with `mesh_backend` (`--mesh-backend`): `"gmsh"` or `"numpy"`.
By default tetrahedra use gmsh, and hexahedra use core's choice (numpy, the only hexahedral
backend for these shapes). `geometry.info` records both `cell_type` and `mesh_backend`, and a
recipe takes both as keys of its `[generator]` table.

The generators are `lv_ellipsoid`, `lv_ellipsoid_2D` (where hexahedra mean quadrilaterals; the
names `"triangle"` and `"quadrilateral"` are accepted too), `biv_ellipsoid`, `slab` (also with
`use_dolfinx=True`), `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`,
`cylinder_D_shaped` and `ukb` (the `biv` and `lv` geometries, open or clipped).

## What works on hexahedra

| Step | Hexahedra |
| --- | --- |
| Analytic fibers (`lv_ellipsoid`, `slab`, the cylinders) | yes, in `P_1`, `P_2` and `Quadrature_2` |
| LDRB fibers (`biv_ellipsoid`, `ukb`, `geox fibers`) | yes |
| Doste fibers (`ukb`) | yes |
| `aha=True` on `lv_ellipsoid` (17 segments) and `ukb` (the BiV regions) | yes |
| Ventricular coordinates (`coordinates=("cobiveco",)`, `("uvc",)`) | yes, with cardiac-coordinates >= 0.5.0 (below) |
| `Geometry.save` / `from_file`, `geox export`, `inspect`, `check`, `convert` | yes |
| `geox celltype` | yes |
| `from_volume` | yes, with quadrilateral surfaces (below) |
| `geox refine` and `Geometry.refine` | yes, for meshes of degree 1: each hexahedron into 8 |
| Order 2 (`order=2`) | yes |

`from_volume` takes a hexahedral volume (linear hexahedra, one cell type) with quadrilateral
surfaces: a boundary facet gets a surface's name if that surface has a quadrilateral on the
same four vertices. Write the surfaces as VTP or VTK: some VTK versions read PLY files as
triangles.
Triangle surfaces on a hexahedral volume, or quadrilateral surfaces on a tetrahedral one, raise
an error that names the surface.

## Ventricular coordinates

cardiac-coordinates (>= 0.5.0) computes Cobiveco, CobivecoX and UVC natively on hexahedra: the
fields are `Q_1` on the mesh, saved and read back like the tetrahedral ones, and LDRB and Doste
fibers take their Laplace solutions from the Cobiveco computation as on tetrahedra. Its
documentation compares them with the same meshes split into tetrahedra.

UVC needs a finer BiV ellipsoid than the default `char_length=0.5`, on tetrahedra as well:
use `char_length=0.25` or finer.

## What raises

These raise a `ValueError` before anything is generated:

- The ventricular coordinates with a cardiac-coordinates older than 0.5.0, the first release
  that computes them on hexahedra.
- `order=3`: core's structured meshes go up to order 2.
- The closed UKB geometries (`biv-closed`, `lv-closed`): ukb-atlas has no closed hexahedral
  mesh.
- Refining a mesh of order 2 (as for tetrahedra): generate the finer mesh directly instead.

## A note on `Q_2`

`fiber_space="Quadrature_2"` (or `Q_2`) means a quadrature space of degree 2 throughout the
toolchain, on hexahedra too: it is not the Lagrange space on hexahedra that the letter Q often
names.

## Changes for tetrahedral meshes

cardiac-geometries-core 2.x marks the cavity's roof and floor of a cylinder with a floor or roof
(`floor_thickness` or `roof_thickness` above 0) as `INSIDE_TOP` (6) and `INSIDE_BOTTOM` (7),
apart from the side wall `INSIDE` (1). This holds for tetrahedra and hexahedra alike. A load on
the cavity of such a cylinder must cover all three markers. Cylinders without a floor and roof
keep `INSIDE`, `OUTSIDE`, `TOP` and `BOTTOM`.
