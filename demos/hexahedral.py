# # Hexahedral meshes
# Every generator can build its mesh in hexahedra: pass `cell_type="hexahedron"`
# (`--cell-type hex` on the command line). See [Hexahedral meshes](../docs/hexahedral.md) for
# what works on them. Here we make an LV ellipsoid with fibers and a slab, both in hexahedra.

from pathlib import Path
from mpi4py import MPI
import pyvista
import dolfinx
import numpy as np
import cardiac_geometries
from cardiac_geometries.refine import refine_geometry

# We disable plotting if running in a non-interactive environment, which is typical for
# automated documentation builds (e.g., Jupyter Book).
if not getattr(pyvista, "OFF_SCREEN", True):
    pyvista.OFF_SCREEN = False

comm = MPI.COMM_WORLD

# ## An LV ellipsoid in hexahedra
# The analytic fibers and the AHA segments work as on tetrahedra.

geodir_lv = Path("lv_ellipsoid_hex")
if not geodir_lv.exists():
    cardiac_geometries.mesh.lv_ellipsoid(
        outdir=geodir_lv,
        create_fibers=True,
        fiber_space="P_1",
        cell_type="hexahedron",
    )

geo_lv = cardiac_geometries.geometry.Geometry.from_file(comm, geodir_lv / "geometry.h5")
print(geo_lv.mesh.topology.cell_name(), geo_lv.info["cell_type"], geo_lv.info["mesh_backend"])
print(geo_lv.markers)

vtk_mesh = dolfinx.plot.vtk_mesh(geo_lv.mesh, geo_lv.mesh.topology.dim)
grid = pyvista.UnstructuredGrid(*vtk_mesh)
plotter = pyvista.Plotter()
plotter.add_mesh(grid, show_edges=True)
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    plotter.screenshot("lv_ellipsoid_hex_mesh.png")

# The fibers

assert geo_lv.f0 is not None
topology, cell_types, geometry = dolfinx.plot.vtk_mesh(geo_lv.f0.function_space)
values = np.zeros((geometry.shape[0], 3), dtype=np.float64)
values[:, : len(geo_lv.f0)] = geo_lv.f0.x.array.real.reshape((geometry.shape[0], len(geo_lv.f0)))
function_grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)
function_grid["u"] = values
glyphs = function_grid.glyph(orient="u", factor=1.0)
plotter = pyvista.Plotter()
plotter.add_mesh(grid, style="wireframe", color="r")
plotter.add_mesh(glyphs)
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    plotter.screenshot("lv_ellipsoid_hex_fiber.png")

# ## A slab in hexahedra
# Refining a hexahedral mesh splits each hexahedron into 8 and keeps the facet tags.

geodir_slab = Path("slab_hex")
if not geodir_slab.exists():
    cardiac_geometries.mesh.slab(outdir=geodir_slab, dx=2.0, cell_type="hexahedron")

geo_slab = cardiac_geometries.geometry.Geometry.from_file(comm, geodir_slab / "geometry.h5")
fine = refine_geometry(geo_slab, 1)
cells = [g.mesh.topology.index_map(3).size_global for g in (geo_slab, fine)]
print(f"{cells[0]} hexahedra, refined into {cells[1]}")

assert fine.ffun is not None
vtk_bmesh = dolfinx.plot.vtk_mesh(fine.mesh, fine.ffun.dim, fine.ffun.indices)
bgrid = pyvista.UnstructuredGrid(*vtk_bmesh)
bgrid.cell_data["Facet tags"] = fine.ffun.values
bgrid.set_active_scalars("Facet tags")
plotter = pyvista.Plotter()
plotter.add_mesh(bgrid, show_edges=True)
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    plotter.screenshot("slab_hex_facet_tags.png")
