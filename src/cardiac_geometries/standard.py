"""The names that the geometry standard reserves, and what they mean."""

from . import labelled

#: The facet names of the standard.
FACET_NAMES: tuple[str, ...] = tuple(labelled.MARKER_ORDER)
#: The cell names of the valve regions.
VALVE_REGIONS: tuple[str, ...] = (
    "MITRAL_VALVE",
    "AORTIC_VALVE",
    "TRICUSPID_VALVE",
    "PULMONARY_VALVE",
)
#: The cell names of what is not myocardium.
NON_MYOCARDIUM: tuple[str, ...] = VALVE_REGIONS + ("Bath",)
#: The facet names of the valve planes.
VALVE_PLANES: tuple[str, ...] = ("MV", "AV", "TV", "PV")
#: Old facet names and the standard name each stands for. They apply to facet markers only,
#: since the AHA ``RV`` is a cell marker.
OLD_FACET_NAMES: dict[str, str] = {
    "ENDO": "LV_ENDO",
    "ENDO_LV": "LV_ENDO",
    "ENDO_RV": "RV_ENDO",
    "LV": "LV_ENDO",
    "RV": "RV_ENDO",
}
#: The names of the fiber fields: fiber, sheet and sheet-normal directions.
FIBER_NAMES: tuple[str, ...] = ("f0", "s0", "n0")
#: What a field says about itself; a field needs at least one of them (rule C8).
FIELD_INFO_KEYS: tuple[str, ...] = ("unit", "values", "description")
#: The legend of the field ``celltype``.
CELLTYPE_VALUES: dict[str, int] = {"endo": 0, "epi": 1, "mid": 2}
#: What a reserved field must declare in its info.
RESERVED_FIELDS: dict[str, dict] = {
    "celltype": {
        "values": CELLTYPE_VALUES,
        "elements": {("P", 1, False), ("P", 0, True)},
    },
    "activation_time": {"unit": "ms", "elements": {("P", 1, False)}},
}
#: The spaces ``geox celltype`` computes the field ``celltype`` in, by their CLI name: each
#: is one of the ``elements`` of ``celltype`` in :data:`RESERVED_FIELDS`.
CELLTYPE_SPACES: dict[str, tuple[str, int]] = {"P_1": ("P", 1), "DG_0": ("DG", 0)}
#: The key of :data:`RESERVED_FIELDS` that is about the field's element, not its info. Each
#: element is ``(family, degree, discontinuous)`` of a scalar field; ``("P", 0, True)`` is DG0.
ELEMENTS_KEY = "elements"
