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
    assert utils.mesh_options("triangle", tdim=2)["mesh_backend"] == "gmsh"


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


def test_quadrilateral_order_3_raises():
    with pytest.raises(ValueError, match="order 3 .* hexahedra"):
        utils.mesh_options("quadrilateral", order=3, tdim=2)


def test_tet_order_3_allowed():
    assert utils.mesh_options(order=3)["mesh_backend"] == "gmsh"


@pytest.mark.parametrize(
    "name, expected",
    [("hexahedron", True), ("quadrilateral", True), ("tetrahedron", False), ("triangle", False)],
)
def test_is_hexahedral(name, expected):
    assert utils.is_hexahedral(name) is expected
