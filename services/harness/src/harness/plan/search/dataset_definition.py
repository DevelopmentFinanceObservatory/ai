"""Reads a `/v2` dataset's stored definition, and the currencies it converts to, from dfo-apis.

A route 4 answer names a part's dataset by id and states no definition. The
definition is dfo-apis' own record of the dataset, read from its route 6
(`GET /v2/datasets/{id}`) through the process's dfo-apis client
(`common.materialisation.records.record_lookup.record_lookup_client`), the one other
reads of dfo-apis by the process share. A version 1 dataset's definition is the one
dfo-apis' import gives it (`import_definition`, route 5's `{"import": ...}`), and the
currencies a dataset converts to are route 7's `axis=currency` options
(`read_currency_offer`).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

from common.apis.errors import LiveApisError
from common.materialisation.records.record_lookup import record_lookup_client
from common.mcp.refusal import fenced_detail
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES
from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

# The code a failed route 7 read of a dataset's currencies is logged under: the read
# goes on with no conversion offer for that dataset.
CURRENCY_OFFER_UNREAD: Final = "currency_offer_unread"

# The role noun a `/v2` definition names the places on each axis under, as dfo-apis
# writes a stored definition's `roles` from an identity's entity keys.
DEFINITION_ROLES: Final = MappingProxyType(
    {"origin": "provider", "destination": "recipient", "place": "place"}
)


def definition_role(role: str) -> str:
    """The role a `/v2` definition's `roles`, and route 5's `set.roles`, name the places
    of `role`, a card's or an identity's role key, under: `provider` on the origin
    axis, `recipient` on the destination axis, `place` for the place a measure is
    about, and any other role as it is named."""
    axis = IDENTITY_KEY_AXES.get(role)
    return DEFINITION_ROLES[axis] if axis is not None else role


# The code a read of dfo-apis fails under when the process holds no dfo-apis client.
APIS_UNAVAILABLE = "apis_unavailable"


class DefinitionNotReadError(Exception):
    """Route 6 served no definition of a dataset: `code` is dfo-apis' refusal's code
    (`dataset_unknown`, `route_group_absent`, `response_invalid`, ...), `None` where no
    answer arrived, or `APIS_UNAVAILABLE` where the process holds no dfo-apis client,
    and `retryable` whether the same read can succeed later."""

    def __init__(self, detail: str, *, code: str | None, retryable: bool) -> None:
        super().__init__(detail)
        self.code = code
        self.retryable = retryable


async def stored_definition(dataset_id: str) -> dict[str, Any]:
    """The definition dfo-apis stores for the `/v2` dataset `dataset_id`, which states
    `"identity_version": 2`, read from route 6.

    Raises:
        DefinitionNotReadError: If the process holds no dfo-apis client, or dfo-apis
            refused the read, failed to answer, or answered outside the contract.
    """
    client = record_lookup_client()
    if client is None:
        raise DefinitionNotReadError(
            "no dfo-apis client is installed", code=APIS_UNAVAILABLE, retryable=False
        )
    try:
        return await client.read_dataset_definition(dataset_id=dataset_id)
    except LiveApisError as exc:
        detail = fenced_detail(exc.detail) if exc.detail and exc.action is not None else exc.detail
        raise DefinitionNotReadError(
            f"dfo-apis did not serve the definition of {dataset_id}: "
            f"{detail or exc.code or 'no answer'}",
            code=exc.code,
            retryable=exc.retryable,
        ) from exc


async def read_dataset_definition(dataset_id: str) -> dict[str, Any] | None:
    """The definition dfo-apis stores for the `/v2` dataset `dataset_id`, which states
    `"identity_version": 2` (`stored_definition`).

    `None` when the process holds no dfo-apis client, or dfo-apis refused the read or
    answered outside the contract, each logged as a warning: the dataset then has no
    definition on record, as a resolve block with no identity has none, and no plan can
    read it.
    """
    try:
        return await stored_definition(dataset_id)
    except DefinitionNotReadError as exc:
        logger.warning("%s (%s): %s", exc, exc.code, dataset_id)
        return None


async def import_definition(spec_id: str, identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """The link of the version 1 dataset `spec_id`, whose identity is `identity`, to the
    identity version 2 dataset dfo-apis imports it to (`LiveApisClient.import_dataset`):
    the one its id map holds for it, else its cutover importer's, which route 5 stores.

    The link is `{"dataset_id", "definition"}`, the imported dataset's id and
    definition, or `{"refused": code}` where the importer itself refused the definition
    (`importer_refused`), so a stored conversation's conversion keeps either and asks
    no more (`harness.turn.conversation.store.convert`).

    `None` when the process holds no dfo-apis client, or the import failed any other
    way: no answer, a 5xx, or a 4xx naming the route or the call rather than the
    definition (such as 404 `dataset_unknown`), or an answer outside the contract, so a
    misconfiguration mends once fixed. Each failure is logged as a warning with the
    problem.
    """
    client = record_lookup_client()
    if client is None:
        return None
    try:
        dataset = await client.import_dataset(definition=identity)
    except LiveApisError as exc:
        logger.warning("dfo-apis did not import %s: %r", spec_id, exc)
        return {"refused": exc.code} if importer_refused(exc) and exc.code else None
    return {"dataset_id": str(dataset["id"]), "definition": dataset["definition"]}


# The codes route 5 refuses an import with for the definition itself, which no later
# ask mends: its importer's reasons, answered 422.
IMPORTER_REFUSALS = frozenset(
    {"no_family", "pinned_variable", "placement_error", "merge_unverified"}
)


def importer_refused(exc: LiveApisError) -> bool:
    """Whether `exc`, route 5's refusal of an import, refuses the definition itself: a
    422 with one of its importer's reasons (`IMPORTER_REFUSALS`), or a 400
    `request_invalid` pointing at `/import`, a definition the identity rules refuse."""
    if exc.status == 422 and exc.code in IMPORTER_REFUSALS:
        return True
    pointer = exc.pointer or ""
    return (
        exc.status == 400
        and exc.code == "request_invalid"
        and (pointer == "/import" or pointer.startswith("/import/"))
    )


# The codes route 7, and routes 4 and 5 for a unit asked of a dataset, refuse a dataset
# with for what the engine cannot serve, answered 422 with a `detail` written for a reader.
# A `rate_coverage_gap`'s names the base years that convert, or says none does.
ENGINE_REFUSALS: Final = frozenset(
    {
        "rate_coverage_gap",
        "recipe_not_declared",
        "facet_not_available",
        "facet_binding_unsupported",
        "requested_option_unavailable",
    }
)


def engine_reason(code: object, detail: object) -> str | None:
    """dfo-apis' own reason, `detail`, for a refusal under one of `ENGINE_REFUSALS`, on
    one line and capped (`fenced_detail`), without the fence, since a reader is told it.
    `None` for any other refusal, or one stating no reason."""
    if code not in ENGINE_REFUSALS or not isinstance(detail, str):
        return None
    return fenced_detail(detail).strip("«»").strip() or None


class YearSpan(BaseModel):
    """The first and last years of a span, as route 7 states them."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    start: int = Field(alias="from")
    end: int = Field(alias="to")


class ConversionPrices(BaseModel):
    """One price basis a currency converts a dataset at: the years a request at it shows
    (`coverage`), at constant prices the base years it converts at (`base_years`, spans
    earliest first, a year between two of them converting at none) and
    the one a request naming none completes to (`base_year`), the route 5 edit
    stating it (`edit`), absent where route 5 refuses it, as it refuses the unit in
    force, and whether it is the unit in force (`active`)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    coverage: YearSpan
    base_years: tuple[YearSpan, ...] | None = None
    base_year: int | None = None
    edit: dict[str, Any] | None = None
    active: bool = False


class CurrencyOption(BaseModel):
    """A currency route 7 lists for a dataset (`axis=currency`): `id`, its ISO 4217 code,
    `label`, its plural noun, `roles`, the roles whose one bound entity has it as
    national currency, and its conversion at `current` and `constant` prices, each
    absent where none converts."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str
    label: str
    roles: tuple[str, ...] = ()
    current: ConversionPrices | None = None
    constant: ConversionPrices | None = None


async def read_currency_offer(dataset_id: str) -> tuple[CurrencyOption, ...] | None:
    """Each currency dfo-apis converts the `/v2` dataset `dataset_id` to, read from
    route 7 (`LiveApisClient.read_currency_options`), in its order.

    `None` when the process holds no dfo-apis client, or dfo-apis refused the read,
    failed to answer, could not check whether the figures were withdrawn or answered
    outside the contract, each logged as a warning under `CURRENCY_OFFER_UNREAD`: the
    dataset then has no conversion offer on record, and a later turn reads it again.
    """
    client = record_lookup_client()
    if client is None:
        return None
    try:
        items = await client.read_currency_options(dataset_id=dataset_id)
        return tuple(CurrencyOption.model_validate(item) for item in items)
    except LiveApisError as exc:
        logger.warning(
            "%s: dfo-apis did not list the currencies of %s: %r",
            CURRENCY_OFFER_UNREAD,
            dataset_id,
            exc,
            extra={"code": CURRENCY_OFFER_UNREAD, "dataset_id": dataset_id},
        )
    except ValidationError as exc:
        logger.warning(
            "%s: dfo-apis listed the currencies of %s unreadably: %s",
            CURRENCY_OFFER_UNREAD,
            dataset_id,
            exc,
            extra={"code": CURRENCY_OFFER_UNREAD, "dataset_id": dataset_id},
        )
    return None


type HeldCurrencies = Mapping[str, Mapping[str, CurrencyOption]]
"""The currencies dfo-apis converts each dataset of a conversation to, route 7's
`axis=currency` items, by the dataset's spec_id and then by currency code in route 7's
order (`held_currency_map`)."""

NO_HELD_CURRENCIES: Final[HeldCurrencies] = MappingProxyType({})


def held_currency_map(held: Mapping[str, Any]) -> dict[str, dict[str, CurrencyOption]]:
    """`held`, route 7's currency items as JSON by dataset id, as a `HeldCurrencies`. An
    item that does not read as a `CurrencyOption`, or a dataset holding no list, is
    left out and logged."""
    currencies: dict[str, dict[str, CurrencyOption]] = {}
    for dataset_id, items in held.items():
        if not isinstance(items, Sequence) or isinstance(items, str):
            logger.warning("held currencies of %s are no list", dataset_id)
            continue
        options: dict[str, CurrencyOption] = {}
        for item in items:
            try:
                option = CurrencyOption.model_validate(item)
            except ValidationError as error:
                logger.warning("held currency %r of %s left out: %s", item, dataset_id, error)
                continue
            options[option.id] = option
        currencies[str(dataset_id)] = options
    return currencies


async def read_base_year_edit(
    dataset_id: str, currency: str, base_year: int
) -> dict[str, Any] | None:
    """The route 5 edit stating constant prices in `currency` at `base_year` for the `/v2`
    dataset `dataset_id`, as route 7 lists it among the base years of `currency`
    (`LiveApisClient.read_base_year_options`).

    `None` when the process holds no dfo-apis client, route 7 lists no edit at that
    base year, or dfo-apis refused the read or answered outside the contract, each
    refusal logged as a warning.
    """
    client = record_lookup_client()
    if client is None:
        return None
    try:
        items = await client.read_base_year_options(dataset_id=dataset_id, currency=currency)
    except LiveApisError as exc:
        logger.warning(
            "dfo-apis did not list the %s base years of %s: %r", currency, dataset_id, exc
        )
        return None
    year = str(base_year)
    edit = next((item.get("edit") for item in items if item.get("id") == year), None)
    return dict(edit) if isinstance(edit, Mapping) else None


class PartRecords(BaseModel):
    """What dfo-apis stores for the datasets of a `/v2` answer's definite parts, by
    dataset id: each one's definition (`read_dataset_definition`) and the currencies it
    converts to (`read_currency_offer`), each left out where dfo-apis served none."""

    model_config = ConfigDict(frozen=True)

    definitions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    currencies: dict[str, tuple[CurrencyOption, ...]] = Field(default_factory=dict)

    def currencies_json(self) -> dict[str, list[dict[str, Any]]]:
        """`currencies` as route 7 states them, each item as JSON (`currency_items`)."""
        return {key: currency_items(items) for key, items in self.currencies.items()}


def currency_items(options: Sequence[CurrencyOption]) -> list[dict[str, Any]]:
    """`options` as route 7 states them, each item as JSON."""
    return [item.model_dump(mode="json", by_alias=True, exclude_none=True) for item in options]


async def read_part_records(
    parts: Sequence[Mapping[str, Any]], *, held: PartRecords | None = None
) -> PartRecords:
    """`PartRecords` of the `definite` parts among `parts`, `/v2` parts, each dataset read
    once, every read at once: route 6 for each dataset with no definition in `held`, and
    route 7 for each with no currencies in `held`, so a caller holding either does not read it
    again. `held`'s records of those datasets are kept beside what is read."""
    held = held or PartRecords()
    ids = list(
        dict.fromkeys(
            str(dataset["id"])
            for part in parts
            if part.get("status") == "definite"
            and isinstance(dataset := part.get("dataset"), Mapping)
            and isinstance(dataset.get("id"), str)
            and dataset["id"]
        )
    )
    unread = [one for one in ids if one not in held.definitions]
    unlisted = [one for one in ids if one not in held.currencies]
    definitions, offers = await asyncio.gather(
        asyncio.gather(*(read_dataset_definition(one) for one in unread)),
        asyncio.gather(*(read_currency_offer(one) for one in unlisted)),
    )
    return PartRecords(
        definitions={
            **{one: held.definitions[one] for one in ids if one in held.definitions},
            **{
                one: definition
                for one, definition in zip(unread, definitions, strict=True)
                if definition is not None
            },
        },
        currencies={
            **{one: held.currencies[one] for one in ids if one in held.currencies},
            **{
                one: offer for one, offer in zip(unlisted, offers, strict=True) if offer is not None
            },
        },
    )
