# Coordinates

A generator can compute ventricular coordinates for the mesh it makes and save them in the
geometry file, so that a simulation can place regions, fibres or measurements by position in
the heart rather than by position in space. The coordinates come from
[cardiac-coordinates](https://github.com/ComputationalPhysiology/cardiac-coordinates); cardiac-geometriesx calls
it on the mesh it has just made and keeps the result on that mesh, the one you simulate on. It is an optional
dependency: install it with `pip install cardiac-geometriesx[coordinates]`.

```python
import cardiac_geometries as cg

geo = cg.mesh.ukb("ukb-mesh", coordinates=("cobiveco", "uvc"))
geo.coordinates["uvc"]["z"]  # a P1 Function on geo.mesh
geo.coordinates["cobiveco"]["tm"]
```

```
geox ukb ukb-mesh --coordinates cobiveco,uvc
```

`ukb`, `biv_ellipsoid`, `lv_ellipsoid` and `from_volume` take `coordinates=`, and the commands
`ukb`, `biv-ellipsoid`, `lv-ellipsoid` and `from-volume` take `--coordinates` (comma-separated,
or repeated). `Geometry.from_file` reads them back into `Geometry.coordinates`.

```{contents}
:local:
:depth: 2
```

## What each method gives

`Geometry.coordinates` is a dictionary from method to a dictionary from field name to a P1
Function on `Geometry.mesh`. The field names are the package's own.

**`"cobiveco"`** is the package's automatic variant of Cobiveco (Schuler et al. 2021):
CobivecoX, with valve bridges, on a mesh with the four valve planes (`MV`, `AV`, `TV`, `PV`;
the UKB geometries), and Cobiveco on a flat base (`BASE`; `biv_ellipsoid`, clipped UKB). It
needs a biventricular mesh.

| Field | Meaning |
|---|---|
| `tv` | Transventricular: 0 LV, 1 RV |
| `tm` | Transmural: 0 epicardium and septum, 1 endocardium |
| `ab` | Apicobasal: 0 apex, 1 base; up to 1.5 on the valve bridges (CobivecoX) |
| `rt` | Rotational, in [0, 1]; up to 1.5 on the valve bridges (CobivecoX) |
| `rtSin`, `rtCos` | The sine and cosine of the rotational coordinate |
| `bridge` | CobivecoX only: 0 ventricles, 1 LV bridge, 2 RV bridge |

**`"uvc"`** is the Universal Ventricular Coordinates of Bayer et al. (2018), with the valve
bridges of their §2.9.2 on a mesh with valve planes.

| Field | Meaning |
|---|---|
| `z` | Apicobasal: 0 apex, 1 base; 1.25 on the septal ring of a valve bridge |
| `rho` | Transmural: 0 endocardium, 1 epicardium |
| `phi` | Rotational, in [-π, π] |
| `nu` | Ventricle: -1 LV, +1 RV (-1 everywhere on an LV mesh) |
| `phi_sin`, `phi_cos` | The sine and cosine of `phi` |
| `bridge` | With valve bridges: 0 ventricles, 1 LV bridge, 2 RV bridge |

The package's documentation has the conventions in full, including how each field behaves on
the valve bridges.

## LV and BiV meshes

The mesh is LV-only when it has no RV endocardium (`RV_ENDO`): `lv_ellipsoid`, and `ukb` with
`geometry="lv"` or `"lv-closed"`. On such a mesh `"uvc"` gives the LV-only UVC (on the UKB LV
geometries `phi = 0` points at the RV septum) and `"cobiveco"` raises
`ValueError("Cobiveco needs a biventricular mesh; use 'uvc'")`.

The generators' old facet names are renamed for the package (`ENDO`, `ENDO_LV` and `LV` to
`LV_ENDO`; `ENDO_RV` and `RV` to `RV_ENDO`, see
`cardiac_geometries.coordinates.coordinate_markers`). `coordinates_options` passes keyword
arguments to each method's `compute`, for example a point that sets the direction of `phi = 0`
on an LV mesh, or other markers:

```python
geo = cg.mesh.lv_ellipsoid(
    "lv", coordinates=("uvc",), coordinates_options={"uvc": {"septum_point": [0.0, 10.0, 0.0]}}
)
```

**Coarse meshes.** The package's biventricular UVC needs a mesh fine enough to find the
junctions between the ventricles: on the UKB mean shape it needs `char_length` 3.5 mm or finer
(it runs at 3 mm and fails at 4 to 10 mm; see cardiac-coordinates' `docs/uvc.md`), and it fails
on the default `biv_ellipsoid`. Cobiveco is less demanding, but not everywhere: on the open UKB
BiV (with valves, so CobivecoX) it runs at 3 and 8 mm and fails at 10 mm ("the band does not cut
the mesh"); on the clipped UKB BiV, on the wall of the closed UKB BiV and on the default
`biv_ellipsoid` it runs at 10 mm. In each case the error is the package's, and the generator
raises it.

## Closed geometries

The closed UKB geometries (`biv-closed`, `lv-closed`) mesh the cavities too, as `LV_CAVITY` and
`RV_CAVITY`, with the myocardium marked `Wall`. The coordinates are computed on the wall only
and copied onto the full mesh cell by cell, as the fibres are. A vertex of the wall, including
one on the endocardium, has its coordinates; **a vertex strictly inside a cavity has 0** in
every field. Read the fields on the wall cells only (`geo.cfun.find(geo.markers["Wall"][0])`).

To work on the wall mesh itself, extract it and copy results back:

```python
from cardiac_geometries.utils import extract_submesh, transfer_to_parent

wall, wall_ffun, parent_cells = extract_submesh(
    geo.mesh, geo.cfun, geo.ffun, [geo.markers["Wall"][0]]
)
# ... compute u_wall on `wall` ...
u = transfer_to_parent(u_wall, V, parent_cells)  # V on geo.mesh, the same element as u_wall
```

`cardiac_geometries.coordinates.compute_coordinates` returns, besides the full-mesh fields,
the package's result objects, which on a closed geometry are on such a wall submesh.

## With fibres

The rule-based fibres (fenicsx-ldrb's methods of Bayer et al. and Doste et al.) and Cobiveco
solve some of the same Laplace problems, so with `create_fibers=True` and `"cobiveco"` requested
(`ukb`, `biv_ellipsoid`, `from_volume`) they are solved once: the Cobiveco computation also
solves the fibre method's problems (`fiber_methods=("bayer",)` for `fiber_method="ldrb"`,
`("doste",)` for `"doste"`), on the same mesh as the fibres (the wall of a closed geometry), and
the fibres take them from its result. The fibres equal those you get without coordinates, up to
the solver's round-off. Doste's problems need CobivecoX (the four valve planes); where the
package computes plain Cobiveco, the fibres solve their own, without an error or a warning.
Options given to Cobiveco in `coordinates_options` (other markers, `petsc_options`) then apply
to the fibres' Laplace problems too, and `from_volume`'s `petsc_options` do not (fenicsx-ldrb
warns). UVC and the analytic fibres of `lv_ellipsoid` keep their own solves.

With a fenicsx-ldrb that does not take `coordinates` yet (0.5.0 and earlier), the Cobiveco
computation leaves the fibre problems out and the fibres solve their own, as before (logged).

## In the geometry file

Each field is saved as a field of the file named `<method>_<field>` (`uvc_z`,
`cobiveco_tm`, ...), with a `description`, and the metadata lists them under `coordinates`:

```json
"coordinates": {"cobiveco": ["tv", "tm", "ab", "rt", "rtSin", "rtCos", "bridge"],
                "uvc": ["z", "rho", "phi", "nu", "phi_sin", "phi_cos", "bridge"]}
```

`Geometry.from_file` moves the listed fields out of `additional_data` into
`Geometry.coordinates`. A file without the key, of format 0 or written before coordinates
existed, gives `Geometry.coordinates == {}`. A reader that does not know the key sees the
fields as ordinary fields of the file. `geox inspect` lists them with the other fields, and
`geox export` writes them as point data of `volume.vtu`.

`ukb(..., reuse_mesh=True, coordinates=...)` computes the coordinates for the earlier mesh:
they do not take part in the check of whether the mesh fits.
