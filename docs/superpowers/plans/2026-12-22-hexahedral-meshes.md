# Hexahedral meshes in cardiac-geometriesx: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every cgx generator (except `slab_in_bath`) takes `cell_type` and `mesh_backend`, and passes them to core and ukb-atlas, which build native hexahedra. cgx's own steps work on hexahedra: fibers, regions, save/load, `from_volume` and refinement.

**Architecture:**
- One helper turns `cell_type` / `mesh_backend` / `order` into core's keyword arguments, and keeps tetrahedra on gmsh.
- Each generator passes the result through and records it in `info.json`.
- `ukb()` adds `--cell-type hex` to the ukb-atlas `mesh` call.
- Two new pieces of cgx code: quad-face matching in `labelled.py` (for hex `from_volume`), and a uniform hex refinement module (`hexrefine.py`) used by `geox refine` and `Geometry.refine`.

**Tech Stack:**
- Python 3.12+, DOLFINx 0.11 (`dolfinx.mesh.create_mesh`, `dolfinx.io.distribute_entity_data`);
- cardiac-geometries-core 2.3.0, ukb-atlas 2.3.0, fenicsx-ldrb 0.6;
- pyvista and io4dolfinx (for `from_volume`), click, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-hexahedral-meshes-design.md`

## Global Constraints

- **Values.** `cell_type` is `"tetrahedron"` (the default) or `"hexahedron"`.
  - `lv_ellipsoid_2D` also accepts `"triangle"` / `"quadrilateral"`, which core treats as the same.
  - The CLI takes `--cell-type tet|hex` (default `tet`), and `--mesh-backend gmsh|numpy` (default: none given).
- **Tets stay on gmsh.** For tetrahedra with `mesh_backend=None`, cgx passes `mesh_backend="gmsh"` to core. For hexahedra with `mesh_backend=None`, cgx passes None.
- **Order 3 with hexahedra** raises `ValueError` before anything is generated.
- **Dependencies:** `cardiac-geometries-core[gmsh]>=2.3` and `ukb-atlas>=2.3.0` (both extras that list ukb-atlas).
- **No tetrahedral user sees a change**, other than core 2.x's cylinder markers (`INSIDE` / `INSIDE_TOP` / `INSIDE_BOTTOM`). No existing argument is renamed; new arguments are keyword arguments with these defaults.
- **No silent cell-type change.** A hex request never yields tets, or the reverse. `ukb(reuse_mesh=True)` compares `cell_type`.
- **No wrong fields.** A step that cannot run on hexahedra raises before writing.
- **UVC and Cobiveco** (`coordinates=...`) on hexahedra raise `ValueError` at argument checking. The message names the option and says that hexahedra need cardiac-coordinates support.
- **Allowed on hexahedra and tested:**
  - LDRB fibers;
  - `ukb(aha=True)` regions;
  - `lv_ellipsoid(aha=True)`;
  - the analytic fibers.
- **`Q_2` keeps its meaning** (quadrature) on hexahedra.
- **Pre-commit (ruff, mypy):** clean on every commit. Run it twice and gate on the second run's exit status.
- **Test command** (the shared env has older core and ukb; extend `PYTHONPATH`, never replace it):
  `PYTHONPATH=/home/shared/sandbox/deps-hex:$PYTHONPATH /dolfinx-env/bin/python -m pytest --no-cov -q`.
  - The deps folder holds `cardiac-geometries-core==2.3.0` and `ukb-atlas==2.3.0` (`pip install --no-deps --target`).
  - The CI also runs `mpirun -n 2 python3 -m pytest`. Run it for every task's tests, and for the whole suite at the end.
- **Git:** commit on `feat/hexahedral-meshes`. Never push without Henrik's OK. No paper changes.

## Review Focus

1. **`ukb(reuse_mesh=True)` with a tet mesh in `outdir`, now asked for hex** (or the reverse): it must raise the "made with other parameters" mismatch, never reuse the mesh. (Test in Task 4.)
2. **Hex refinement on 2 ranks:** the same number of cells per tag, and the same tagged facet areas, as in serial. A facet on a rank boundary is tagged exactly once. (Test in Task 8.)
3. **`order=3` with `cell_type="hexahedron"`** raises before core or ukb-atlas is called, from Python and from the CLI. `order=2` hex builds. (Tests in Tasks 1 and 5.)
4. **`from_volume` with triangle surfaces on a hex volume, or quad surfaces on a tet volume:** raises naming the mismatch. It never ends in a "facets unlabelled" count. (Test in Task 7.)
5. **A hex geometry with `fiber_space="Quadrature_2"` saved and read back** (`Geometry.save` / `from_file`): the cell type, markers and fibers survive. (Test in Task 6.)

---

### Task 1: Dependencies and the mesh-options helper

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/cardiac_geometries/utils.py`
- Test: `tests/test_mesh_options.py` (new)

**Interfaces:**
- Produces:
  - `utils.CELL_TYPES = ("tetrahedron", "hexahedron")` and `utils.MESH_BACKENDS = ("gmsh", "numpy")`;
  - `utils.mesh_options(cell_type: str = "tetrahedron", mesh_backend: str | None = None, order: int = 1, tdim: int = 3) -> dict[str, str | None]`, which returns `{"cell_type": <core name>, "mesh_backend": <backend or None>}`;
  - `utils.is_hexahedral(cell_type: str) -> bool` (True for `"hexahedron"` and `"quadrilateral"`).

- [ ] **Step 1: Install the deps folder** (if missing): `/dolfinx-env/bin/python -m pip install -q --no-deps --target /home/shared/sandbox/deps-hex "cardiac-geometries-core==2.3.0" "ukb-atlas==2.3.0"`.
  Expected: importing with the test `PYTHONPATH` reports both at 2.3.0.

- [ ] **Step 2: Write the failing tests** in `tests/test_mesh_options.py`:

```python
import pytest
from cardiac_geometries import utils


def test_tets_default_to_gmsh():
    assert utils.mesh_options() == {"cell_type": "tetrahedron", "mesh_backend": "gmsh"}


def test_hex_leaves_the_backend_to_core():
    assert utils.mesh_options("hexahedron") == {"cell_type": "hexahedron", "mesh_backend": None}


def test_named_backend_passes_through():
    assert utils.mesh_options("tetrahedron", "numpy")["mesh_backend"] == "numpy"


def test_2d_names():
    assert utils.mesh_options("quadrilateral", tdim=2)["cell_type"] == "quadrilateral"
    assert utils.mesh_options("hexahedron", tdim=2)["cell_type"] == "hexahedron"


@pytest.mark.parametrize("bad", ["prism", "tet", "quadrilateral"])
def test_unknown_cell_type_raises(bad):  # "quadrilateral" only in 2D
    with pytest.raises(ValueError, match="cell_type must be one of"):
        utils.mesh_options(bad)


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="mesh_backend must be one of"):
        utils.mesh_options("hexahedron", "occ")


def test_hex_order_3_raises():
    with pytest.raises(ValueError, match="order 3 .* hexahedra"):
        utils.mesh_options("hexahedron", order=3)


def test_tet_order_3_allowed():
    assert utils.mesh_options(order=3)["mesh_backend"] == "gmsh"
```

- [ ] **Step 3: Run them.** `<test command> tests/test_mesh_options.py`. Expected: FAIL (`AttributeError: ... mesh_options`).

- [ ] **Step 4: Implement** `mesh_options` and `is_hexahedral` in `utils.py`.
  - The error messages list the allowed values.
  - The order-3 message is: `"order 3 is not supported for hexahedra (core's structured meshes go up to order 2)"`.

  Also update `pyproject.toml`:
  - `"cardiac-geometries-core>=1.6.0"` → `"cardiac-geometries-core[gmsh]>=2.3"`;
  - both `ukb-atlas>=2.2.1` entries → `>=2.3.0`.

- [ ] **Step 5: Run them.** Expected: PASS.

- [ ] **Step 6: Commit:** `git commit -m "utils: mesh_options (tets on gmsh, hex order <= 2); require core[gmsh]>=2.3, ukb-atlas>=2.3"`.

### Task 2: Core generators take `cell_type` and `mesh_backend`

**Files:**
- Modify: `src/cardiac_geometries/mesh.py`: `lv_ellipsoid`, `lv_ellipsoid_2D`, `biv_ellipsoid`, `slab` (gmsh path), `cylinder`, `cylinder_elliptical`, `cylinder_racetrack`, `cylinder_D_shaped`
- Test: `tests/test_hexahedral.py` (new)

**Interfaces:**
- Consumes: `utils.mesh_options`, `utils.is_hexahedral` (Task 1).
- Produces:
  - each generator gains `cell_type: str = "tetrahedron"` and `mesh_backend: str | None = None` (keyword, after `order`);
  - `info.json` gains `"cell_type"` (the name given) and `"mesh_backend"` (as passed to core);
  - `mesh._check_hex_options(cell_type, coordinates) -> None` raises for UVC/Cobiveco on hexahedra. Task 4 reuses it.

- [ ] **Step 1: Write the failing tests** in `tests/test_hexahedral.py`. Use coarse sizes; under `mpirun -n 2` the same tests run on 2 ranks.
  - `test_generator_hex[name]`, parametrized over the 7 3D generators (`lv_ellipsoid`, `biv_ellipsoid`, `slab`, and the 4 cylinders), with `create_fibers=True` and `cell_type="hexahedron"`. Assert:
    - `geometry.mesh.topology.cell_name() == "hexahedron"`;
    - the facet markers (dim 2) have the same names as the tet geometry of the same generator. Edge and point markers may differ: core's numpy LV rings are not gmsh's meridian curves;
    - `f0` is finite with unit norm (`atol=1e-6`);
    - `info.json` has `cell_type == "hexahedron"`.
  - `test_lv_ellipsoid_2D_quadrilateral`: `cell_type="hexahedron"` gives `cell_name() == "quadrilateral"`.
  - `test_tet_default_is_gmsh`: `slab(create_fibers=False)` → `info["mesh_backend"] == "gmsh"`, and the tets equal the gmsh mesh (`cell_name() == "tetrahedron"`).
  - `test_hex_fiber_spaces[space]`: `lv_ellipsoid` hex with `fiber_space` in `P_1`, `P_2`, `Quadrature_2` gives unit fibers.
  - `test_lv_ellipsoid_hex_aha`: `aha=True` gives cell tags 1 to 17.
  - `test_lv_ellipsoid_hex_order_2`: `order=2` builds; `mesh.geometry.cmap.degree == 2`.
  - `test_hex_coordinates_raise[name]`, for `lv_ellipsoid` and `biv_ellipsoid` with `coordinates=("uvc",)`: `pytest.raises(ValueError, match="hexahedra need cardiac-coordinates")`, and no `.msh` file in `outdir`.

- [ ] **Step 2: Run them.** Expected: FAIL (`unexpected keyword argument 'cell_type'`).

- [ ] **Step 3: Implement.** In each generator:
  - call `opts = utils.mesh_options(cell_type, mesh_backend, order, tdim=…)` first, so it validates before any work;
  - call `_check_hex_options(cell_type, coordinates)` where the generator has `coordinates`;
  - pass `**opts` to the `cgc.*` call;
  - record `cell_type` and `opts["mesh_backend"]` in `info`.

  Docstrings: add both parameters, and refer to `docs/hexahedral.md` for what works on hexahedra.

- [ ] **Step 4: Run** `tests/test_hexahedral.py`, then the 5 `tests/test_cli.py::test_script_higher_order[3-…]` cases. Expected: PASS. The order-3 cases fail on core 2.3 before this change, and pass because tets now go to gmsh.

- [ ] **Step 5: Run the whole suite**, serial. Expected: everything that passed on core 2.3 still passes, plus the 5 order-3 cases.

- [ ] **Step 6: Commit:** `"mesh: cell_type and mesh_backend on the core generators (tets stay on gmsh)"`.

### Task 3: `slab_dolfinx` and `slab(use_dolfinx=True)` in hexahedra

**Files:**
- Modify: `src/cardiac_geometries/mesh.py` (`slab_dolfinx`, and `slab`'s `use_dolfinx` branch)
- Test: `tests/test_hexahedral.py`

**Interfaces:**
- Consumes: `utils.mesh_options`.
- Produces: `slab_dolfinx(..., cell_type="tetrahedron")`.

- [ ] **Step 1: Write the failing test.** `test_slab_dolfinx_hex`: `slab(use_dolfinx=True, cell_type="hexahedron", dx=1.0)` gives:
  - `cell_name() == "hexahedron"`;
  - the global number of cells is `20*7*3`;
  - markers equal the tet version (`X0` … `Z1`, ids 1 to 6);
  - unit fibers.

- [ ] **Step 2: Run it.** Expected: FAIL.

- [ ] **Step 3: Implement.**
  - Map the cell type to `dolfinx.mesh.CellType.hexahedron` / `.tetrahedron` in `create_box`.
  - `mesh_backend` must be None on this path; any other value raises `ValueError("mesh_backend does not apply to use_dolfinx=True")`.

- [ ] **Step 4: Run.** Expected: PASS.

- [ ] **Step 5: Commit:** `"mesh: slab_dolfinx in hexahedra"`.

### Task 4: `ukb()` in hexahedra

**Files:**
- Modify: `src/cardiac_geometries/mesh.py` (`ukb`, `REUSE_KEYS`)
- Test: `tests/test_hexahedral.py` (uses the atlas: mark the tests like the existing ukb tests in `tests/test_ukb_score.py`)

**Interfaces:**
- Consumes: `utils.mesh_options`, `mesh._check_hex_options`.
- Produces: `ukb(..., cell_type="tetrahedron")`. `"cell_type"` is in `REUSE_KEYS` and in the `expected` dict of `_check_reuse`.

- [ ] **Step 1: Write the failing tests:**
  - `test_ukb_hex[geometry, clipped]` for `("biv", False)`, `("biv", True)` and `("lv", False)`, with `create_fibers=True` (LDRB) and `cell_type="hexahedron"`: hex cells, unit fibers, `info["cell_type"] == "hexahedron"`.
  - `test_ukb_hex_aha`: `geometry="biv", aha=True` gives the same set of region tags as the tet mesh (19 tags).
  - `test_ukb_hex_closed_raises`: `geometry="biv-closed"` → `ValueError` mentioning `"biv-closed"`, raised before any file is written.
  - `test_ukb_hex_coordinates_raise`: `coordinates=("uvc",)` → the coordinates error.
  - `test_ukb_reuse_compares_cell_type`: build tet, then call `reuse_mesh=True, cell_type="hexahedron"` → `ValueError` matching `"cell_type: 'tetrahedron' in info.json, 'hexahedron' now"`. (Review Focus 1.)
  - `test_ukb_hex_order_3_raises`: raises before `ukb.cli.main` is called (monkeypatch it to fail).

- [ ] **Step 2: Run them.** Expected: FAIL.

- [ ] **Step 3: Implement.**
  - Validate the options first.
  - Raise for hexahedra with a closed geometry: `"hexahedral meshes are supported for the 'biv' and 'lv' geometries (also clipped), not {geometry!r}"`.
  - Append `["--cell-type", "hex"]` to `mesh_args` for hexahedra.
  - Write `cell_type` to `info.json`, and add it to `REUSE_KEYS`.
  - A missing `cell_type` key in an old `info.json` reads as `"tetrahedron"`.

- [ ] **Step 4: Run** the new tests and `tests/test_ukb_*.py`. Expected: PASS.

- [ ] **Step 5: Commit:** `"mesh: ukb in hexahedra (biv, lv, clipped); reuse compares cell_type"`.

### Task 5: CLI options and recipes

**Files:**
- Modify: `src/cardiac_geometries/cli.py`
- Test: `tests/test_cli.py`, `tests/test_recipe.py`

**Interfaces:**
- Consumes: the generator parameters from Tasks 2–4.
- Produces:
  - `cli.cell_type_option`: `--cell-type`, `click.Choice(["tet", "hex"])`, default `tet`, mapped to `"tetrahedron"` / `"hexahedron"`;
  - `cli.mesh_backend_option`: `--mesh-backend`, `click.Choice(["gmsh", "numpy"])`, default None.

  Both go on `lv-ellipsoid`, `lv-ellipsoid-2D`, `biv-ellipsoid`, `slab`, the four cylinder commands and `ukb`. `ukb` gets only `--cell-type`.

- [ ] **Step 1: Write the failing tests:**
  - `test_script_hex[script]`, parametrized like `test_script_higher_order`: `geox <script> <dir> --cell-type hex` exits 0, and `info.json` has `cell_type == "hexahedron"`.
  - `test_script_hex_order_3`: `geox slab <dir> --cell-type hex --order 3` exits non-zero with the order-3 message.
  - `test_recipe_cell_type`: a recipe whose generator has `cell_type: hexahedron` builds hexahedra. `generator_keys` includes `cell_type` and `mesh_backend` without any change to `recipe.py`.

- [ ] **Step 2: Run them.** Expected: FAIL (`no such option`).

- [ ] **Step 3: Implement** the two option decorators next to `unit_option`, and add them to the commands.

- [ ] **Step 4: Run.** Expected: PASS.

- [ ] **Step 5: Commit:** `"cli: --cell-type and --mesh-backend on the generators"`.

### Task 6: cgx's own steps on hexahedra

**Files:**
- Test: `tests/test_hexahedral.py`
- Modify only what a test shows broken (each fix is ledgered).

**Interfaces:**
- Consumes: hex geometries from Task 2.

- [ ] **Step 1: Write the tests.** Use a module fixture: a coarse hex `lv_ellipsoid` with fibers, saved.
  - `test_hex_save_load[space]` for `P_1` and `Quadrature_2`: after `Geometry.from_file`, the cell type is hexahedron, markers and tags are equal, and fibers are equal to 1e-12. (Review Focus 5.)
  - `test_hex_export`, `test_hex_summary`, `test_hex_check`: `geox export`, `geox inspect`, `geox check` exit 0 on the hex file.
  - `test_hex_convert`: convert the hex file with an identity mapping (as in `tests/test_convert.py`); the cell type survives.
  - `test_hex_celltype`: `geox celltype` on the hex file stores `celltype` with values in {0, 1, 2}, and all three occur.
  - `test_hex_fibers_command`: `geox fibers` (LDRB) on a hex `biv_ellipsoid` file writes unit fibers.

- [ ] **Step 2: Run them.**
  - Expected: PASS (the spec lists these as probably generic).
  - Any failure is a finding: fix it at its cause, then rerun.
  - If a fix is out of reach, make that step raise a clear hex error instead, and ledger a ruling.

- [ ] **Step 3: Commit:** `"tests: save/load, export, check, convert, celltype and fibers on hexahedra"`, plus any fixes.

### Task 7: `from_volume` with hexahedral volumes

**Files:**
- Modify: `src/cardiac_geometries/labelled.py` (`boundary_faces`, `label_facets`), `src/cardiac_geometries/mesh.py` (`_read_surfaces`, `from_volume`)
- Test: `tests/test_labelled.py`, `tests/test_hexahedral.py`

**Interfaces:**
- Produces:
  - `labelled.boundary_faces(cells: np.ndarray) -> np.ndarray`: sorted node tuples, triples for tetrahedra (4 columns) and quads for hexahedra (8 columns, VTK ordering);
  - `label_facets(coords (F, k, 3), surfaces with faces (T, k), ...)`, with k = 3 or 4;
  - `_read_surfaces(surfaces, scale, faces: int)` returns `(points, faces)` and requires `faces`-gons.

- [ ] **Step 1: Write the failing tests:**
  - `test_boundary_faces_hex` (in `test_labelled.py`): a 2×1×1 block of two hexes has 10 boundary quads, and the shared quad is not among them.
  - `test_label_facets_quads`: quads match surfaces by their four vertices.
  - `test_from_volume_hex`: in `tmp_path`, write a hex volume with pyvista: `pv.ImageData(dimensions=(4,3,3)).cast_to_unstructured_grid()`, saved as `.vtu`. Write two quad surfaces as `.ply` (the `x=0` face as `"BASE"`, the rest as `"EPI"`; `extract_surface` keeps quads). Then `from_volume(..., create_fibers=False)` gives hex cells, every boundary facet labelled, and both markers.
  - `test_from_volume_hex_triangle_surface_raises`: a triangulated surface on a hex volume → `ValueError` naming the surface and `"quadrilateral"`. Likewise a quad surface on a tet volume → `"triangle"`. (Review Focus 4.)
  - `test_from_volume_mixed_raises`: a volume with one tetra and one hexahedron → `ValueError` matching `"one cell type"` (if io4dolfinx refuses it first, assert on that error instead and ledger it).

- [ ] **Step 2: Run them.** Expected: FAIL.

- [ ] **Step 3: Implement.**
  - The facet arity follows from `mesh.topology.cell_name()`: tetrahedron → 3, hexahedron → 4; anything else raises.
  - `entities_to_geometry` already gives 4 nodes per quad facet, so `coords` becomes (F, 4, 3).
  - The surface reader checks `is_all_triangles`, or for quads that every face has 4 points.
  - Update the docstrings ("tetrahedral" → "tetrahedral or hexahedral").

- [ ] **Step 4: Run** the new tests, `tests/test_labelled.py` and the existing `from_volume` tests. Expected: PASS.

- [ ] **Step 5: Commit:** `"from_volume: hexahedral volumes with quadrilateral surfaces"`.

### Task 8: Uniform hexahedral refinement

**Files:**
- Create: `src/cardiac_geometries/hexrefine.py`
- Modify: `src/cardiac_geometries/refine.py` (`refine_geometry`), `src/cardiac_geometries/geometry.py` (`Geometry.refine`)
- Test: `tests/test_hexrefine.py` (new)

**Interfaces:**
- Produces: `hexrefine.refine_hexahedra(mesh: dolfinx.mesh.Mesh, tags: Sequence[dolfinx.mesh.MeshTags]) -> tuple[dolfinx.mesh.Mesh, list[dolfinx.mesh.MeshTags]]`.
  - The input is degree-1 hexahedra; `tags` are cell or facet tags.
  - The output is the mesh with each hex split into 8, plus the tags carried over (same names, dims and values).
  - It raises `ValueError` for another cell type, or degree > 1.
- `refine_geometry` and `Geometry.refine` call it for hexahedra. They carry P1 *and* DG0 fields with `interpolate_nonmatching`: a child cell's midpoint lies in its parent, so DG0 values are exact.
- `Geometry.refine` gets the degree check that `refine_geometry` has.

- [ ] **Step 1: Write the failing tests** (serial and, through the CI's `mpirun -n 2` run, on 2 ranks):
  - `test_refine_unit_cube`: `create_box(2×2×2, hexahedron)` with facet tags 1 to 6 → 64 cells globally. Each tag's facet count is 4× the parent's, and the tagged facet area is unchanged (`assemble_scalar(1*ds(tag))` to 1e-12).
  - `test_refine_cell_tags`: cell tags 1 and 2 on the two halves → refined tag volumes equal the parent volumes.
  - `test_refine_volume_preserved`: on a hex `lv_ellipsoid`, the total volume and each facet tag's area equal the parents' to 1e-10. A trilinear split keeps the geometry of degree-1 cells.
  - `test_refine_geometry_hex_fields`: `refine_geometry` on a hex geometry with a P1 field `x[0]` and a DG0 field (cell index of the parent). P1 matches `x[0]` at the new nodes; DG0 matches the parent's value.
  - `test_refine_hex_degree_2_raises` for both entry points: the "cannot refine a mesh of degree 2" message.
  - `test_geometry_refine_hex_fibers`: `Geometry.refine` on a hex `lv_ellipsoid` with `info` recomputes unit fibers.

- [ ] **Step 2: Run them.** Expected: FAIL (`No module named ... hexrefine`).

- [ ] **Step 3: Implement `refine_hexahedra`.** The algorithm is fixed; the code is yours.

```text
# New nodes, one per parent entity: vertices, edges, faces, cells. Global node ids are
# contiguous per rank, in the order: owned vertices, owned edges, owned faces, owned cells.
create entities 1 and 2; for d in 0..3: im[d] = topology.index_map(d)
start = exclusive scan over ranks of sum_d im[d].size_local
offset_d on this rank = start + sum of size_local of the lower d
id_d[owned e] = offset_d + e; ghosts get the owner's id by a scatter_forward of an int64
  dolfinx.la.vector on im[d]
x of an owned entity = mean of its vertices' coordinates (geometry dofs of the vertices).
  For degree 1 this is the trilinear map at the entity's centre
children of an owned cell: the 8 sub-hexes on the 27 nodes (vertex, edge, face, cell ids),
  in DOLFINx hexahedron vertex order (tensor ordering) for each child
new mesh = dolfinx.mesh.create_mesh(comm, child cells (global ids), x of owned nodes,
  coordinate element of the parent)
carry tags with dolfinx.io.distribute_entity_data + dolfinx.mesh.meshtags_from_entities:
  cell tag of a parent  -> its 8 children (node ids)
  facet tag of a parent face (owned facets only, so a shared facet is tagged once)
    -> its 4 child quads (node ids)
```

  Then branch on `cell_name() == "hexahedron"` in `refine_geometry` and `Geometry.refine`, and update the docstring of `refine.py`. Keep the tet path unchanged.

- [ ] **Step 4: Run** `tests/test_hexrefine.py`, `tests/test_refinement.py` and `tests/test_refine_command.py`, serial and with `mpirun -n 2`. Expected: PASS. With 2 ranks the counts and areas equal serial. (Review Focus 2.)

- [ ] **Step 5: Commit:** `"refine: uniform hexahedral refinement (each hex into 8, tags and fields carried)"`.

### Task 9: Docs

**Files:**
- Create: `docs/hexahedral.md`, `demos/hexahedral.py`
- Modify: `_toc.yml`, `README.md`

- [ ] **Step 1: Write `docs/hexahedral.md`.** It covers:
  - the switch (`cell_type`, `--cell-type`, `mesh_backend`; tets stay on gmsh);
  - the shapes;
  - a table of what works on hexahedra: analytic and LDRB fibers, `aha=True` on `lv_ellipsoid` and `ukb`, save/load, export, `celltype`, `from_volume` (quad surfaces), refinement (degree 1);
  - what raises: UVC and Cobiveco (piece 3), order 3, closed UKB geometries, refining order 2;
  - a "Changes for tetrahedral meshes" note: the core 2.x cylinder markers `INSIDE_TOP` / `INSIDE_BOTTOM`, and that cavity loads must cover all three;
  - the `Q_2` note: quadrature, also on hexahedra.

  Write `demos/hexahedral.py` (jupytext, like `demos/cylinders.py`): a hex `lv_ellipsoid` with fibers, and a hex `slab`, at coarse sizes. Link both in `_toc.yml` after `demos/higher_order.py`. Add one README paragraph with a link.

- [ ] **Step 2: Run** `PYTHONPATH=… /dolfinx-env/bin/python demos/hexahedral.py`. Expected: exit 0.

- [ ] **Step 3: Run the whole suite**, serial and with `mpirun -n 2`, and pre-commit on all changed files. Expected: green. Ledger the summary lines.

- [ ] **Step 4: Commit:** `"docs: hexahedral meshes"`.
