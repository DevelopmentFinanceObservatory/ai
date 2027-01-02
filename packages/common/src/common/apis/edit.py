"""The edit of a stored `/v2` dataset, the body `LiveApisClient.post_dataset_edit` posts
to route 5 (`POST /v2/datasets`).

`DatasetEdit` holds route 5's own keys and nothing else: `base`, `options`, `set` and
`clear`, each member closed to keys the contract does not name (the `Edit` and
`DefinitionSet` schemas of dfo-apis' `/v2` openapi). A wrong key, such as a frame
column's `measurementMethod` where the contract's facet key is `measurement_method`,
fails where the edit is built, before route 5 sees it. A whole goes through
`post_dataset_whole`.

Route 5 merges `set.roles`, `set.slots`, and `set.facets` by key. Each named binding is
replaced and every other one kept. Route 5 replaces `window`, `unit`, and `open_roles`
whole. `clear` returns the roles, open roles, or facet axes it names to unstated. A
role the base leaves open is closed by `clear: ["open_roles.<role>"]` beside its
`set.roles`, or route 5 answers 400 `request_invalid`.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

# A node id, as a definition binds one.
type Node = Annotated[str, StringConstraints(min_length=1)]

# A role noun a definition keys its places under. The axis names a frame or an
# identity keys them under are not role nouns.
type RoleName = Annotated[
    str, StringConstraints(min_length=1, max_length=1024, pattern=r"^[^:\s]+$")
]

_AXIS_NAMES = frozenset({"origin", "destination", "observationAbout"})

# EditClear excludes control, format and surrogate characters from role names.
# A compiled Python pattern supports the contract's strict end assertion and
# surrogate range. A facet axis keeps its narrower ASCII grammar.
_ROLE_CLEAR = re.compile(
    r"^(roles|open_roles)\.[^:\s\u0000-\u001f\u007f-\u009f\u00ad\u0600-\u0605\u061c"
    r"\u06dd\u070f\u0890-\u0891\u08e2\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064"
    r"\u2066-\u206f\ud800-\udfff\ufeff\ufff9-\ufffb"
    "\U000110bd\U000110cd\U00013430-\U0001343f\U0001bca0-\U0001bca3"
    "\U0001d173-\U0001d17a\U000e0001\U000e0020-\U000e007f"
    r"]{1,1024}(?![\s\S])"
)
type ClearPath = (
    Annotated[str, StringConstraints(pattern=r"^facets\.[A-Za-z0-9_]+$")]
    | Annotated[str, StringConstraints(pattern=_ROLE_CLEAR)]
)

# A scope option id route 4 offers, such as `flow_scope:inclusive`.
type ScopeOption = Annotated[
    str,
    StringConstraints(
        max_length=128,
        pattern=r"^(sector|region|measure_basis|flow_scope|donor|recipient):[A-Za-z0-9_+]+$",
    ),
]


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class NodeSet(_Closed):
    """A facet bound to any of several nodes."""

    set: list[Node] = Field(min_length=1, max_length=1024)


class CurrencyRole(_Closed):
    """A currency, or a unit facet, named by the role whose national currency it is."""

    role: Literal["provider", "recipient", "place"]


class NationalCurrency(_Closed):
    """A unit facet bound to a role's national currency."""

    national_currency: CurrencyRole


# A facet binding: a node, any of several, or `None`, which binds the axis to no value.
type Binding = Node | NodeSet | None


class EditFacets(_Closed):
    """The facets an edit binds, by the contract's axis keys. A key left unset is
    left as the base binds it; one set to `None` binds the axis to no value."""

    provenance: Binding = Field(default=None, description="The provenance node.")
    measurement_method: Binding = Field(default=None, description="The measurement method node.")
    unit: Binding | NationalCurrency = Field(default=None, description="The unit node.")


class EditWindow(_Closed):
    """A definition's window: every year (`all`), the latest (`latest`), or a range
    from `from` to `to`, either end open, with the held-back years it serves."""

    kind: Literal["all", "latest", "range"]
    from_: int | None = Field(default=None, alias="from")
    to: int | None = None
    include: list[Literal["partial", "projected"]] | None = Field(
        default=None,
        description="The held-back years served: partial for partly reported years the user "
        "named, projected for a question about what comes next.",
    )

    @model_validator(mode="after")
    def _ends(self) -> Self:
        if self.kind == "range" and self.from_ is None and self.to is None:
            raise ValueError("a range window states `from`, `to` or both")
        if self.kind != "range" and (self.from_ is not None or self.to is not None):
            raise ValueError(f"a {self.kind} window states no `from` or `to`")
        return self


class EditUnit(_Closed):
    """A definition's unit: a currency, or the role whose national currency it is, at
    current or constant prices, constant prices with their base year."""

    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | CurrencyRole
    prices: Literal["current", "constant"]
    base_year: int | None = None

    @model_validator(mode="after")
    def _base_year(self) -> Self:
        if (self.prices == "constant") != (self.base_year is not None):
            raise ValueError("constant prices state a base_year, current prices none")
        return self


class EditSet(_Closed):
    """An edit merges `roles`, `slots`, and `facets` by key. It replaces `window`,
    `unit`, and `open_roles` whole."""

    roles: dict[RoleName, list[Node]] | None = Field(
        default=None,
        max_length=16,
        description='Role -> place node ids, e.g. {"recipient": ["country/GHA"]}. '
        "Each role named is replaced whole; every other role stays.",
    )
    slots: Annotated[dict[str, Node], Field(min_length=1, max_length=64)] | SkipJsonSchema[None] = (
        Field(
            default_factory=lambda: None,
            exclude_if=lambda slots: slots is None,
            description="One code per constraint property. Other slots keep their bindings.",
        )
    )
    open_roles: list[RoleName] | None = Field(
        default=None,
        max_length=16,
        description="The roles listed member by member; replaces the base's whole.",
    )
    window: EditWindow | None = Field(
        default=None,
        description="The years, replacing the base's whole, e.g. "
        '{"kind": "range", "from": 2015, "to": 2024}.',
    )
    unit: EditUnit | None = Field(default=None, description="The unit, replacing the base's.")
    facets: EditFacets | None = Field(
        default=None,
        description="Facet axis -> node id; each axis named is replaced, the rest stay.",
    )
    party_totals: Literal["left_out", "kept"] | None = Field(
        default=None, description="Whether a group's published totals are kept."
    )

    @field_validator("slots")
    @classmethod
    def _stated_slots(cls, slots: dict[str, str] | None) -> dict[str, str]:
        # None is the omitted default. An explicit null cannot set a slot.
        if slots is None:
            raise ValueError("slots must name a code for each property")
        return slots

    @model_validator(mode="after")
    def _role_nouns(self) -> Self:
        named = [*(self.roles or {}), *(self.open_roles or ())]
        if axes := sorted(_AXIS_NAMES.intersection(named)):
            raise ValueError(
                f"{', '.join(axes)} names an axis, not a role; a definition names its roles "
                "provider, recipient, place or the noun its dataset states"
            )
        for refs in (self.roles or {}).values():
            if not 1 <= len(refs) <= 1024:
                raise ValueError("a role binds 1 to 1024 places")
        return self


class DatasetEdit(_Closed):
    """An edit of the stored dataset `base`: `options` switch scope options on, then
    `set` and `clear` apply to the result. At least one of the three is stated."""

    base: Node
    options: list[ScopeOption] | None = Field(default=None, min_length=1, max_length=6)
    set: EditSet | None = None
    clear: list[ClearPath] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _states_a_change(self) -> Self:
        if not (self.options or (self.set is not None and self.set.model_fields_set) or self.clear):
            raise ValueError("an edit states options, set or clear")
        return self

    def body(self) -> dict[str, Any]:
        """The edit as route 5's request body: every member stated, by its contract
        name, a facet bound to no value kept as `null`."""
        return self.model_dump(mode="json", by_alias=True, exclude_unset=True)
