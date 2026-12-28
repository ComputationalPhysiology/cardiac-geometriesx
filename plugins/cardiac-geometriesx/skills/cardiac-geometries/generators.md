# Generators

All are in `cardiac_geometries.mesh`, take `outdir` first and return a `Geometry`. They write
`geometry.h5` into `outdir`.

| Function | Command | Unit | Facet markers | Fibers |
|---|---|---|---|---|
| `cg.mesh.lv_ellipsoid` | `geox lv-ellipsoid` | mm | `ENDO`, `EPI`, `BASE` | analytic |
| `cg.mesh.lv_ellipsoid_2D` | `geox lv-ellipsoid-2d` | mm | `ENDO`, `EPI`, `BASE` (curves) | analytic |
| `cg.mesh.biv_ellipsoid` | `geox biv-ellipsoid` | cm | `LV`, `RV`, `EPI`, `BASE` | Bayer (LDRB) |
| `cg.mesh.ukb` | `geox ukb` | mm | `LV_ENDO`, `RV_ENDO`, `EPI`, and `MV`, `AV`, `TV`, `PV`, or `BASE` when clipped | Doste, or Bayer when clipped |
| `cg.mesh.slab` | `geox slab` | mm | `X0`, `X1`, `Y0`, `Y1`, `Z0`, `Z1` | analytic |
| `cg.mesh.cylinder` (also `cg.mesh.cylinder_elliptical`, `cg.mesh.cylinder_racetrack`, `cg.mesh.cylinder_D_shaped`) | `geox cylinder` | mm | `INSIDE`, `OUTSIDE`, `TOP`, `BOTTOM` | analytic |
| `cg.mesh.from_volume` | `geox from-volume` | yours, `unit=` is required | the names you give | Bayer or Doste |

`cg` is `import cardiac_geometries as cg`. For what the ellipsoid and cylinder parameters mean, see
the skill **cardiac-geometries-core-meshing**.

## UK Biobank hearts

- **Shape:** `mode=-1` is the mean shape (and then `std` has no effect). Otherwise `mode` and `std`
  move along one PCA mode, or `score=[...]` gives one score per mode, in standard deviations, and
  replaces both. `case="ED"` or `case="ES"`.
- **Geometry:** `geometry="biv"`, `geometry="lv"`, or `geometry="biv-closed"` and
  `geometry="lv-closed"`, which also mesh the cavities. `clipped=True` works for the first two.
- **Resolution:** `char_length_max` and `char_length_min`, for tetrahedra only.
- **Fibers:** `fiber_method="doste"` (needs the valves) or `fiber_method="ldrb"`. `fiber_angles`
  sets any of the twelve angles of the Bayer method.
- `reuse_mesh=True` keeps the mesh in `outdir` and recomputes fibers, regions or coordinates.

## Function space of the fibers

`fiber_space` is `family_degree` with an underscore: `P_1`, `P_2`, `DG_0`, `DG_1`, `Quadrature_6`.
`Q_2` means a *quadrature* space of degree 2, not the Lagrange space on hexahedra.

## Hexahedra

`cell_type="hexahedron"` (`--cell-type hex`) works for every generator except
`cg.mesh.slab_in_bath`, up to `order=2`. For `cg.mesh.ukb` it works with the `biv` and `lv`
geometries, open or clipped. Fibers, `aha=True`, coordinates and refinement all work on hexahedra.

## Regions and coordinates

- `aha=True` replaces the cell tags with the 17 AHA segments on `cg.mesh.lv_ellipsoid` and
  `cg.mesh.ukb` (the unclipped `biv` geometry only, which also gets `RV` and `LVOT`).
  `rv_regions=True` adds the 15 RV regions of Zhong et al.
- `coordinates=("cobiveco", "uvc")` computes coordinates into `geo.coordinates[method][field]`.
  Cobiveco needs a BiV; UVC also takes an LV, but needs a finer BiV mesh. For their conventions,
  mesh size limits and regions on any BiV, see the skill **ventricular-coordinates**.
