# Gotchas

Checked with DOLFINx 0.12 and the cardiac-geometriesx version named in [SKILL.md](SKILL.md).

## The command line's fiber angles have the opposite sign

`geox lv-ellipsoid`, `geox lv-ellipsoid-2d`, `geox biv-ellipsoid`, `geox slab` and the
`geox cylinder` commands default to -60 (endocardium) and 60 (epicardium). The Python functions default to 60 and -60, as does
`geox ukb`. Pass `--fiber-angle-endo` and `--fiber-angle-epi` always.

## Other defaults that differ between Python and the command line

| Generator | Python | `geox` |
|---|---|---|
| `cg.mesh.ukb`: `char_length_max`, `char_length_min` | 5.0 | 2.0 |
| `cg.mesh.ukb`: `create_fibers` | on | off |
| `cg.mesh.biv_ellipsoid`: `char_length`, `rv_wall_thickness` | 0.5, 0.4 | 0.4, 0.3 |
| `cg.mesh.slab`: `lz`, `create_fibers` | 3.0, on | 1.0, off |

## Units differ between generators

`cg.mesh.biv_ellipsoid` is in cm, the others are in mm. `unit=` on the idealised generators only
records a name: it does not rescale. `cg.mesh.ukb` rescales with `scale=1e-3, unit="m"`.

## Marker names and numbers differ between generators

The LV endocardium is `ENDO` (LV ellipsoid), `LV` (BiV ellipsoid) or `LV_ENDO` (atlas, patient
meshes). `geox check` warns about the old names (`C5`). A facet marker and a cell marker can share a
number, so use the dimension too: `geo.markers[name]` is `(tag, dim)`.

## An explicit angle of 0 for the RV or septum is ignored

fenicsx-ldrb's Bayer method treats 0 as "not given" and uses the LV angle. Pass a tiny number such
as `1e-6` instead.

## Coordinates fail on coarse meshes

UVC fails on the default `cg.mesh.biv_ellipsoid` (use `char_length=0.25`) and on atlas meshes
coarser than about 3.5 mm. Cobiveco runs on the default BiV, but fails on the open atlas BiV at
10 mm. The message comes from cardiac-coordinates and rarely mentions the mesh size.

## Quadratic meshes cannot be refined

`Geometry.refine` and `geox refine` raise for `order=2`. Generate the finer mesh directly.

## Closed geometries mesh the blood too

In `biv-closed` and `lv-closed` the cavities are cells (`LV_CAVITY`, `RV_CAVITY`). Integrate over
the wall only: `geo.cfun.find(geo.markers["Wall"][0])`. Coordinates are 0 inside the cavities.

## `aha=True` does nothing on cylinders

The cylinder functions accept `aha` and record it, but make no segments. Tag them from the cell
midpoints instead.
