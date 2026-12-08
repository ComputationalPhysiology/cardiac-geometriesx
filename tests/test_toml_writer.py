"""The TOML writer that ``geox inspect --recipe`` prints with: tomllib reads back what it wrote."""

import math
import tomllib

import pytest

from cardiac_geometries.toml_writer import dumps


@pytest.mark.parametrize(
    "document",
    [
        {},
        {"a": 1, "b": -2.5, "c": True, "d": "text"},
        {"generator": {"type": "ukb", "scale": 1e-3, "clipped": True, "mode": -1}},
        {"rotate": {"target_normal": [1.0, 0.0, 0.0]}, "refine": {"levels": 2, "drop": []}},
        {"fibers": {"method": "ldrb", "angles": {"alpha_endo_lv": 60.0, "beta_epi_rv": 0.0}}},
        {"source": {"file": "biv.h5"}, "empty": {}},
        {"fields": {"celltype": {"values": {"endo": 0, "epi": 1, "mid": 2}}}},
        {"tables": [{"a": 1}, {"b": [1, 2]}], "nested": [[1, 2], ["x"]]},
        {"big": 1e300, "small": 5e-324, "int": 2**62, "neg": -0.0},
        {'quote"key': 'a "quoted" \\ path\twith\nlines', "dotted.key": "ü ☃ 😀 \x7f \x00"},
        {"with space": {"inner key": "v"}},
    ],
)
def test_round_trip(document):
    assert tomllib.loads(dumps(document)) == document


def test_infinity_and_nan():
    back = tomllib.loads(dumps({"inf": math.inf, "minf": -math.inf, "nan": math.nan}))
    assert back["inf"] == math.inf and back["minf"] == -math.inf and math.isnan(back["nan"])


def test_a_bool_is_not_an_int():
    assert dumps({"flag": True}) == "flag = true\n"


@pytest.mark.parametrize("document", [{"a": None}, {"a": [None]}, {"a": object()}, {1: 2}])
def test_refuses_what_toml_cannot_hold(document):
    with pytest.raises(TypeError):
        dumps(document)
