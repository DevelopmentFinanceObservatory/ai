"""Converts a conversation's stored records from version 1 datasets to `/v2` datasets.

A conversation stored before Studio read `/v2` holds version 1 spec blocks, identities
and spec ids in its turn records, its open turn's draft and its cards. `converted`
rewrites them once, durably, so every turn after it reads `/v2` parts only: for each
version 1 dataset whose identity the records hold, it asks dfo-apis' route 5 for the
dataset it imports the identity to (`import_definition`). For one whose part the records
use (`_used_in_full`), it then asks route 4 to describe that dataset (`described_answer`),
and route 7 for the currencies it converts to (`read_currency_offer`), which dfo-apis reads
off the part it has just described. A dataset the records hold by its identity alone, as
most of those a plan offered and did not use, keeps its definition alone, and a later turn
that pins it has it described then. Each is asked once per conversation, at most `REMOTE_CONCURRENCY` calls in flight across the
process and `CONVERSATION_CONCURRENCY` of them for one conversation, so a large history
leaves the other permits to the conversations loading beside it. The currencies are read
under permits of their own (`_CurrencyReads`), so no import or describe waits for one. A
caller that serves no reader passes `converted` permits of its own in place of the
process's.

The sweep (`python -m harness.db.price_key_rewrite --apply`) is the primary path that
runs it, at the `/v2` turn-on; a load runs it on a conversation the sweep has not
stamped, within `harness.turn.conversation.store.store.CONVERSION_DEADLINE_S`, and
answers `conversation_converting` past it. `harness.db.conversion_restore` puts a
converted conversation back for a rollback.

The currencies are held on the newest turn's record (`currencies`), as a turn that read
them holds them, so a converted card offers every unit dfo-apis converts its dataset to
(`harness.turn.conversation.state.ConversationState.earlier_currencies`). Where route 7
fails, or has not answered `CURRENCY_OFFER_DEADLINE_S` after the conversion started and
the rest of it is done, the conversation converts without them: the failure is logged,
the card offers the units its described part lists, and a later turn's search or plan
that reads the dataset reads them again.

The described part is the dataset as stored, which no words of the planner's chose: it
has no word roles and marks no axis as the planner's, as a dataset handed over from
Search does. Each version 1 block becomes that part's block
(`harness.plan.search.answer.spec_block_view`), keeping the old block's record of the
search that served it (`harness.plan.state.standing.SHOWING_KEYS`); each version 1
identity becomes the imported definition; and every structured occurrence of the
version 1 id, as a value or a map key, becomes the `/v2` id, except in a frame pair.
Free text keeps the ids it names. The conversation records `aliases`, each version 1
id to its `/v2` id, and its stamp (`KEY_CONVERTED`), so a second run changes nothing.

Every version 1 shape a stored record can hold is rewritten here, so no reader after
the load reads one. A search reading's version 1 scope record (`scope`), on a reading
or on a plan source's `aligned_basis`, becomes the scope alternatives of the part its
dataset was imported to (`scope_options`,
`harness.plan.search.alternatives.settled_alternatives`), which name the `/v2`
dataset's own options. Each axis the record's choices settled by the user's words, a
carried choice or a switch stays settled that way (`_stored_options`), so a later
search carries it (`harness.plan.search.alternatives.carried_entries`). The record's
wording, its dropped entries and its served-figure corrections go with it; a closed
turn keeps the lines it showed as text (`basis_line`, its chips). A record of a
dataset that was not imported is dropped. A choice id (`"<dataset>:<axis>"`), as an
applied chip's record holds one, moves with its dataset, so a chip offered before the
conversion, its ids moved at ingress (`canonical_id`), applies to the converted
reading.

A stored card's version 1 `get_data` scope (`unit_card.scope`: `entities` by role,
each place `dcid:`-marked, a `window`, `facets` by frame column) becomes the dataset it
draws (`harness.cards.units.card.UnitCard.dataset_id`): the dataset route 5 stores for
the edit of the card's `/v2` dataset that reads it there (`_scope_set`, every member
the scope replaced whole written as route 5's `set` and `clear` over the imported
definition), with the places it binds (`UnitCard.places`), and the definition route 6
stores for that copy recorded on the newest turn, as a fetched copy's is. A scope that
names a place by anything but its node, or a facet column with no contract key, or
that route 5 refuses for good, leaves the card with no `unit_card`, so it offers no
change; route 5 or 6 failing any other way converts nothing, as a failed import does.
A reading's stored `fetch` arguments (`FetchReading.args`) holding a version 1 `scope`
hold its edit instead (`edit`, `_scope_set`), so a chip's fetch of a converted reading
validates; a scope that cannot be written so is dropped from them, and the chip reads
the dataset as stored.

A stored frame or version keeps the pair it was minted as, a `spec_id` with a
`content_version` beside it, its version 1 id included: dfo-apis' version routes read a
version by its own row, so the version 1 pair is the one they serve it at. Each card's
stored lineage (`conversation_card_lineage`) moves too: a member holding a version 1
`get_data` manifest holds instead the version result of that stored version
(`harness.db.version_1.version_result`), so every reader of a lineage reads a version
result (`harness.pipeline.surface.retrieved.Retrieved`), and the dataset the card's
retrieval asked for (`requested_spec_id`) becomes the `/v2` dataset it was imported
to. A lineage holding a member that cannot move, its dataset refused say, is deleted
(`_Moves.lineage`).

A dataset dfo-apis refuses to import (`harness.plan.search.dataset_definition.importer_refused`)
leaves history only: its blocks and identities are dropped, and each turn's reading of
it becomes a history stub (`HISTORY_STUBS_KEY`: its sentence, its version 1 id and the
refusal's code), so the prior ledger's `spec_ids` leave it out and it cannot be pinned,
fetched or offered a price choice. The before-image of the rows, kept by the job that
writes them (`harness.db.price_key_rewrite`), is the one place its block survives.

A dataset described here whose describe dfo-apis refuses for a reason that holds for it
(`DESCRIBE_REFUSALS`: `dataset_unknown`, a describe naming no one definite part,
`describe_not_definite`, or one of the importer's own reasons) is refused the same
way, under that code. An import or describe that failed any other way (no answer, a
5xx, a 429, a route group not mounted, an answer outside the contract, a 401 or 403,
a 4xx with no problem code, no dfo-apis client) converts nothing and stamps nothing
(`ConversionOutcome.TRANSIENT`), so a fix on the dfo-apis side mends it, and the load
that ran it refuses its request (`ConversionPendingError`).

A refused dataset is history wherever the records would name it: its readings
become stubs, and every structured field of a turn record or the turn state that
names it (a map keyed by it, a plan source or candidate naming it, an id in a list)
leaves it out. Cards keep it. An open turn whose cursor holds a
version 1 dataset is closed `abandoned` before the conversion, as `begin_turn` closes
a turn left open: converting its pins would change a plan awaiting approval. The
datasets of its blocks (`StoredValues.open_turn`) are imported with the rest, so the
readings its closing record keeps name `/v2` datasets.

`canonical_in` is the one reader of `aliases` and the history stubs, called where an
id enters from outside the harness's state: a client request (`canonical_id`), and a
pin or fetch the model writes, through the ids the turn opens with
(`conversation_ids`, `harness.turn.slots.keys.CONVERSATION_IDS_SLOT`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import weakref
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Final, TypeGuard

from common.apis.edit import DatasetEdit
from common.apis.errors import LiveApisError
from common.apis.identity_view import identity_window
from common.apis.scope_names import scope_axis, scope_option
from common.materialisation.records.record_lookup import record_lookup_client
from common.mcp.refusal import render_validation_errors_without_input
from pydantic import ValidationError

from harness.db import version_1
from harness.db.conversion import (
    Conversion,
    ConversionOutcome,
    StoredValues,
    collect,
)
from harness.pipeline.evidence.named_prices import NamedPrices, prices_for_data
from harness.pipeline.surface.retrieved import RetrievedError, parse_retrieved, with_dataset_ref
from harness.plan.search.alternatives import (
    RULE_AXES,
    SETTLED_AXES_BLOCK_KEY,
    SWITCHED,
    settled_alternatives,
)
from harness.plan.search.answer import ANSWER_ENTRY_KEY, spec_block_view
from harness.plan.search.dataset_definition import (
    APIS_UNAVAILABLE,
    CURRENCY_OFFER_UNREAD,
    IMPORTER_REFUSALS,
    CurrencyOption,
    DefinitionNotReadError,
    currency_items,
    definition_role,
    import_definition,
    read_currency_offer,
    stored_definition,
)
from harness.plan.search.dataset_edit import (
    DESCRIBE_NOT_DEFINITE,
    EditNotAppliedError,
    described_answer,
)
from harness.plan.state.plan_slots import dataset_window
from harness.plan.state.standing import SHOWING_KEYS
from harness.turn.conversation.state import ConversationState, cut_words
from harness.turn.conversation.store.serialize import (
    COMPONENT_ITEM_PREFIX,
    KEY_ALIASES,
    KEY_CONVERTED,
    KEY_TURN_READINGS,
    TURN_ITEM_PREFIX,
    apply_delta,
    serialize_durable,
    stored_in,
)

logger = logging.getLogger(__name__)

# A turn record's history stubs: each reading of a dataset dfo-apis refused to import,
# as `{"sentence", "spec_id", "refused"}`.
HISTORY_STUBS_KEY: Final = "history_stubs"
# The code an id that names a history stub is refused with at ingress.
HISTORY_ONLY: Final = "dataset_history_only"
# The codes a request on a conversation its load could not convert is refused with:
# retryable, and not (`ConversionPendingError`).
CONVERSION_PENDING: Final = "conversation_converting"
CONVERSION_REFUSED: Final = "conversation_unconvertible"
# The code a conversion fails under when no answer to an import arrived.
IMPORT_UNAVAILABLE: Final = "import_unavailable"
# The codes a describe of an imported dataset is refused with that hold for the
# dataset itself, which no later ask mends: the dataset unknown, a describe naming no
# one definite part, or one of the importer's own reasons. Any other failure (no
# answer, a 5xx, a 429, a route group not mounted, an answer outside the contract, a
# 401 or 403, a 4xx with no problem code, no client installed) leaves the
# conversation unconverted.
DESCRIBE_REFUSALS: Final = frozenset({"dataset_unknown", DESCRIBE_NOT_DEFINITE, *IMPORTER_REFUSALS})
# The import links a release that recorded them kept in a turn record and in the open
# turn's state, which the aliases replace.
_IMPORTED: Final = "imported"
# The key a turn record keeps the user's own words under
# (`ConversationState.earlier_user_words`), and the keys that mark a turn whose message
# the harness wrote: a chip, a change to a card, a line shown in the message's place.
_USER_WORDS: Final = "user_words"
_WRITTEN_BY_HARNESS: Final = ("applied_choice", "card_change", "user_display")
_TURN_IMPORTED: Final = "turn_imported"
# The key a search reading and a plan source's `aligned_basis` held a version 1 scope
# record under, and the key its `/v2` scope alternatives take.
_V1_SCOPE: Final = "scope"
_SCOPE_OPTIONS: Final = "scope_options"
# The `get_data` arguments a card entry stores for the next turn's model
# (`harness.studio.edit.reads.FETCHED_KEY`), whose version 1 scope moves as a reading's
# fetch arguments do (`_fetch_args_moved`).
_FETCHED_WITH: Final = "fetched_with"
# The axes a choice id (`"<dataset>:<axis>"`) names: a rule axis, or a count choice's
# (`harness.cards.records.chips.count_choice_id`).
_CHOICE_AXES: Final = frozenset({*RULE_AXES, "count"})
# What settled a version 1 scope choice (its `provenance`), as a `/v2` part states it
# (`harness.plan.search.alternatives.SettledBy`).
_SETTLED_BY_PROVENANCE: Final[Mapping[str, str]] = {
    "explicit": "asked",
    "carried": "carried",
    "default": "assumed",
}


@dataclass(frozen=True)
class _Imported:
    """A version 1 dataset's import: the `/v2` dataset's id, its definition and the
    route 4 part describing it, `None` for a dataset no record uses in full
    (`_used_in_full`)."""

    dataset_id: str
    definition: Mapping[str, Any]
    part: Mapping[str, Any] | None

    def described(self) -> Mapping[str, Any]:
        """The part.

        Raises:
            LookupError: the dataset was not described.
        """
        if self.part is None:
            raise LookupError(f"{self.dataset_id} was imported and not described")
        return self.part


@dataclass(frozen=True)
class _Refused:
    code: str


@dataclass(frozen=True)
class _Failed:
    code: str


@dataclass(frozen=True, slots=True)
class _CardsFailed:
    """The cards whose copy route 5 or route 6 failed to give, as component key to
    code."""

    codes: dict[str, str]


async def converted(
    values: StoredValues,
    *,
    currency_deadline_s: float | None = None,
    remote_permits: asyncio.Semaphore | None = None,
    currency_permits: asyncio.Semaphore | None = None,
) -> Conversion:
    """`values`, a conversation's stored values, converted to `/v2` datasets and stamped;
    `values` as they are when stamped already, or when an import or describe failed
    for a reason a later run can mend (`ConversionOutcome.TRANSIENT`). The currencies are
    waited for until `currency_deadline_s`, or `CURRENCY_OFFER_DEADLINE_S`, after the
    start. Route 7 reads take `currency_permits` and the other calls `remote_permits`,
    each the process's own (`CURRENCY_CONCURRENCY`, `REMOTE_CONCURRENCY`) when not given;
    the conversation holds `CONVERSATION_CONCURRENCY` of either at most."""
    if values.turn_state.get(KEY_CONVERTED) is True:
        return Conversion(ConversionOutcome.STAMPED, values)
    wait_s = CURRENCY_OFFER_DEADLINE_S if currency_deadline_s is None else currency_deadline_s
    own = _Share(asyncio.Semaphore(CONVERSATION_CONCURRENCY), remote_permits or _remote_permits())
    async with _currency_reads(wait_s, currency_permits or _currency_permits()) as reads:
        return await _converted(values, own, reads)


async def _converted(values: StoredValues, own: _Share, reads: _CurrencyReads) -> Conversion:
    """`converted` for `values` not stamped yet, each call under a permit of `own` and the
    currencies of each dataset imported read through `reads`."""
    stored = [
        values.turn_state,
        *values.turns,
        *values.components.values(),
        *values.lineages.values(),
        # The open turn's blocks: a turn they make close `abandoned` keeps its
        # readings, which name their datasets by these blocks' ids.
        *values.open_turn,
    ]
    identities = version_1_identities(stored)
    used = _used_in_full(stored)
    asked = list(identities)
    answers = await asyncio.gather(
        *(_import(one, identities[one], own, reads, describe=one in used) for one in asked)
    )
    imported: dict[str, _Imported] = {}
    refused: dict[str, str] = {}
    transient: dict[str, str] = {}
    for spec_id, answer in zip(asked, answers, strict=True):
        match answer:
            case _Imported():
                imported[spec_id] = answer
            case _Refused(code=code):
                refused[spec_id] = code
            case _Failed(code=code):
                transient[spec_id] = code
    aliases = {spec_id: one.dataset_id for spec_id, one in imported.items()}
    if transient:
        return Conversion(
            ConversionOutcome.TRANSIENT, values, aliases, refused, transient=transient
        )
    abandoned = _holds_version_1(values.open_turn, {*aliases, *refused})
    held = _abandoned(values) if abandoned else values
    moves = _Moves(imported, refused)
    turn_state = moves.draft(held.turn_state)
    turn_state[KEY_ALIASES] = {**(held.turn_state.get(KEY_ALIASES) or {}), **aliases}
    turn_state[KEY_CONVERTED] = True
    words = [_user_words(record) for record in held.turns]
    turns = [
        moves.record(record, [*filter(None, words[:index]), words[index]])
        for index, record in enumerate(held.turns)
    ]
    components = {key: moves.value(entry) for key, entry in held.components.items()}
    definitions = {one.dataset_id: one.definition for one in imported.values()}
    cards = await _drawn_cards(components, definitions, own)
    if isinstance(cards, _CardsFailed):
        return Conversion(
            ConversionOutcome.TRANSIENT, values, aliases, refused, transient=cards.codes
        )
    components, copies = cards
    offers = {
        dataset_id: currency_items(currencies)
        for dataset_id, currencies in (
            await reads.listed(one.dataset_id for one in imported.values() if one.part is not None)
        ).items()
    }
    if offers and turns:
        turns[-1] = {
            **turns[-1],
            "currencies": {**(turns[-1].get("currencies") or {}), **offers},
        }
    if copies and turns:
        newest = dict(turns[-1])
        newest["identities"] = {
            **(newest.get("identities") or {}),
            **{copy: {"identity": dict(one)} for copy, one in copies.items()},
        }
        turns[-1] = newest
    return Conversion(
        ConversionOutcome.CONVERTED,
        StoredValues(
            turn_state=turn_state,
            turns=tuple(turns),
            components=components,
            open_turn=held.open_turn,
            lineages={
                key: moved
                for key, entry in held.lineages.items()
                if (moved := moves.lineage(entry)) is not None
            },
        ),
        aliases,
        refused,
        abandoned=abandoned,
    )


# The key a stored card entry keeps its `harness.cards.units.card.UnitCard` under
# (`CARD_UNIT_KEY`), and the key a version 1 one held its `get_data` scope under.
_CARD_UNIT: Final = "unit_card"
# The contract's facet key of each frame column a version 1 scope bound a facet by.
_FACET_KEYS: Final = {
    "provenance": "provenance",
    "measurementMethod": "measurement_method",
    "measurement_method": "measurement_method",
    "unit": "unit",
}
# The statuses route 5 refuses an edit with for good.
_REFUSED_STATUSES: Final = frozenset({400, 404, 409, 422})


def _scope_set(scope: Mapping[str, Any], definition: Mapping[str, Any]) -> dict[str, Any] | None:
    """The route 5 `set` and `clear` that read the dataset whose `/v2` definition is
    `definition` under `scope`, a version 1 `get_data` scope, each of whose members
    replaced that member whole: roles by the noun the definition names them under
    (`definition_role`), each place's `dcid:` mark dropped, every role the scope leaves
    out and the definition binds cleared, and a role the definition holds open closed;
    facets by the contract's keys (`_FACET_KEYS`), every axis the scope leaves out
    cleared; the window as a definition states one (`dataset_window`). `None` where
    the scope restates the definition.

    Raises:
        ValueError: If the scope names a place by anything but its `dcid:`-marked node,
            or binds a facet on a column with no contract key.
    """
    edit_set: dict[str, Any] = {}
    clear: list[str] = []
    entities = scope.get("entities")
    if isinstance(entities, Mapping):
        roles: dict[str, list[str]] = {}
        for role, refs in entities.items():
            if not all(isinstance(ref, str) and ref.startswith("dcid:") for ref in refs):
                raise ValueError("the scope names a place by no node")
            roles[definition_role(str(role))] = [ref.removeprefix("dcid:") for ref in refs]
        bound = definition.get("roles") or {}
        if {r: sorted(v) for r, v in roles.items()} != {r: sorted(v) for r, v in bound.items()}:
            if roles:
                edit_set["roles"] = roles
            clear += [f"roles.{role}" for role in bound if role not in roles]
            clear += [
                f"open_roles.{role}" for role in definition.get("open_roles") or () if role in roles
            ]
    facets = scope.get("facets")
    if isinstance(facets, Mapping):
        nodes: dict[str, Any] = {}
        for axis, binding in facets.items():
            if axis not in _FACET_KEYS:
                raise ValueError("no definition facet is bound by a column of the scope")
            ref = binding.get("ref") if isinstance(binding, Mapping) else binding
            nodes[_FACET_KEYS[axis]] = ref.removeprefix("dcid:") if isinstance(ref, str) else ref
        stated = definition.get("facets") or {}
        if nodes != dict(stated):
            if nodes:
                edit_set["facets"] = nodes
            clear += [f"facets.{axis}" for axis in stated if axis not in nodes]
    window = scope.get("window")
    if isinstance(window, Mapping) and identity_window(definition) != dict(window):
        edit_set["window"] = dataset_window(window)
    if not edit_set and not clear:
        return None
    return {**({"set": edit_set} if edit_set else {}), **({"clear": clear} if clear else {})}


def _fetch_args_moved(args: object, definition: Mapping[str, Any] | None) -> object:
    """`args`, a reading's stored `fetch` arguments (`FetchReading.args`), each one
    holding a version 1 `scope` holding its edit (`_scope_set`) over `definition`, the
    `/v2` definition of the reading's dataset, instead. A scope that cannot be written
    so, or with no definition, is dropped."""
    if not isinstance(args, list):
        return args
    moved: list[Any] = []
    for one in args:
        if not isinstance(one, Mapping) or "scope" not in one:
            moved.append(one)
            continue
        kept = {key: value for key, value in one.items() if key != "scope"}
        scope = one["scope"]
        try:
            edit = (
                _scope_set(scope, definition)
                if isinstance(scope, Mapping) and definition is not None
                else None
            )
        except ValueError as exc:
            logger.info("a stored fetch's version 1 scope is dropped: %s", exc)
            edit = None
        if edit is not None:
            kept["edit"] = edit
        moved.append(kept)
    return moved


async def _drawn_cards(
    components: Mapping[str, Any],
    definitions: Mapping[str, Mapping[str, Any]],
    own: _Share,
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]] | _CardsFailed:
    """`components`, the moved card entries, each card whose `unit_card` holds a
    version 1 `scope` drawing the dataset route 5 stores for it (`_drawn_card`) over
    `definitions`, the `/v2` definition of each imported dataset by its id, with the
    route 6 definition of each copy by its id; `_CardsFailed`, each failed card's
    component key with its code, where route 5 or 6 failed for a reason a later run
    can mend. `own` is the conversation's share of the remote permits (`_permit`)."""
    held = {
        key: entry
        for key, entry in components.items()
        if isinstance(entry, Mapping)
        and isinstance(entry.get(_CARD_UNIT), Mapping)
        and entry[_CARD_UNIT].get("scope")
    }
    drawn = await asyncio.gather(
        *(_drawn_card(entry[_CARD_UNIT], definitions, own) for entry in held.values())
    )
    moved = dict(components)
    copies: dict[str, Mapping[str, Any]] = {}
    if failed := {
        key: card.code for key, card in zip(held, drawn, strict=True) if isinstance(card, _Failed)
    }:
        return _CardsFailed(failed)
    for key, card in zip(held, drawn, strict=True):
        assert not isinstance(card, _Failed)
        entry = {k: v for k, v in held[key].items() if k != _CARD_UNIT}
        if card is not None:
            unit, copy, definition = card
            entry[_CARD_UNIT] = unit
            copies[copy] = definition
        moved[key] = entry
    return moved, copies


async def _drawn_card(  # noqa: PLR0911 -- one outcome per way a card draws no copy
    unit: Mapping[str, Any],
    definitions: Mapping[str, Mapping[str, Any]],
    own: _Share,
) -> tuple[dict[str, Any], str, Mapping[str, Any]] | _Failed | None:
    """`unit`, a stored `UnitCard` holding a version 1 `scope`, drawing the dataset
    route 5 stores for that scope's edit of its `/v2` dataset (`_scope_set`), with the
    copy's id and its route 6 definition; `None` where the card cannot draw one (its
    dataset not imported, a scope `_scope_set` cannot write, or one route 5 refuses for
    good); `_Failed` where route 5 or 6 failed otherwise."""
    spec_id, scope = unit.get("spec_id"), unit["scope"]
    kept = {k: v for k, v in unit.items() if k != "scope"}
    definition = definitions.get(spec_id) if isinstance(spec_id, str) else None
    if definition is None or not isinstance(scope, Mapping):
        logger.info("a converted card of %s keeps no change: its dataset was not imported", spec_id)
        return None
    try:
        edit_body = _scope_set(scope, definition)
        if edit_body is None:
            return kept, str(spec_id), definition
        edit = DatasetEdit.model_validate({"base": spec_id, **edit_body})
    except ValueError as exc:
        why = (
            render_validation_errors_without_input(exc, DatasetEdit)
            if isinstance(exc, ValidationError)
            else exc
        )
        logger.info("a converted card of %s keeps no change: %s", spec_id, why)
        return None
    client = record_lookup_client()
    if client is None:
        return _Failed(APIS_UNAVAILABLE)
    try:
        async with _permit(own):
            copy = str((await client.post_dataset_edit(edit=edit))["id"])
            copied = await stored_definition(copy)
    except LiveApisError as exc:
        if exc.status in _REFUSED_STATUSES and not exc.retryable:
            logger.info("a converted card of %s keeps no change: route 5 refused %s", spec_id, exc)
            return None
        return _Failed(exc.code or IMPORT_UNAVAILABLE)
    except DefinitionNotReadError as exc:
        return _Failed(exc.code or IMPORT_UNAVAILABLE)
    entities = scope.get("entities")
    places = (
        {
            str(role): [str(ref).removeprefix("dcid:") for ref in refs]
            for role, refs in entities.items()
        }
        if isinstance(entities, Mapping)
        else None
    )
    moved = {**kept, "dataset_id": copy, **({"places": places} if places else {})}
    # A card drawing a copy keeps its arguments under `scoped`, as `UnitCard.as_json`
    # writes it.
    if "args" in moved and "summed" not in moved:
        moved["scoped"] = {"args": moved.pop("args")}
    return moved, copy, copied


def version_1_identities(values: Iterable[object]) -> dict[str, Mapping[str, Any]]:
    """The version 1 identity of each dataset `values` holds one for, by its id: a
    recorded or plan source's identity, or a spec block's, stating a `shape` and no
    `"identity_version": 2`."""
    found: dict[str, Mapping[str, Any]] = {}
    for spec_id, recorded in collect(values).items():
        stated = [
            *recorded.definitions,
            *(version_1.block_identity(block) for block in recorded.blocks),
        ]
        identity = next((one for one in stated if version_1.is_identity(one)), None)
        if identity is not None:
            found[spec_id] = identity
    return found


def _used_in_full(values: Iterable[object]) -> set[str]:
    """The id of each dataset whose part the rewrite of `values` reads: one with a version 1
    block, under its `spec_id` or the key the map holds it by, one a reading or an aligned basis
    holding a version 1 scope record read, or was based on, and one a card draws and offers
    changes of."""
    used: set[object] = set()
    left: list[tuple[object, object]] = [(None, value) for value in values]
    while left:
        key, value = left.pop()
        if isinstance(value, Mapping):
            if version_1.is_block(value):
                used.add(value.get("spec_id") or key)
            if _is_v1_scope(scope := value.get(_V1_SCOPE)):
                used.add(value.get("spec_id") or scope.get("id"))
            if isinstance(card := value.get(_CARD_UNIT), Mapping):
                used.add(card.get("spec_id"))
            left.extend(value.items())
        elif isinstance(value, list | tuple):
            left.extend((None, member) for member in value)
    return {one for one in used if isinstance(one, str)}


# The most dfo-apis calls the conversions a process's loads run have in flight at once: each
# dataset's import and its describe, and each card's route 5 copy and
# route 6 read, each hold one permit (`_remote_permits`), so a large history waits its
# turn within the load's deadline rather than sending every import at once.
REMOTE_CONCURRENCY: Final = 8
# The most of those permits one conversation holds at once. A large history then
# leaves the rest to the conversations loading beside it, which convert within their
# own deadlines while it runs.
CONVERSATION_CONCURRENCY: Final = 2
# How long after a conversion starts it still waits for route 7 to list currencies: one
# deadline for every dataset of the conversation, retries included, well under a load's
# (`harness.turn.conversation.store.store.CONVERSION_DEADLINE_S`). A conversation converts
# without the currencies not read by then.
CURRENCY_OFFER_DEADLINE_S: Final = 10.0
# The most route 7 reads the conversions a process's loads run have in flight at once, beside
# the `REMOTE_CONCURRENCY` other calls; one conversation holds `CONVERSATION_CONCURRENCY`.
CURRENCY_CONCURRENCY: Final = 8
type _LoopPermits = weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]
_REMOTE_PERMITS: Final[_LoopPermits] = weakref.WeakKeyDictionary()
_CURRENCY_PERMITS: Final[_LoopPermits] = weakref.WeakKeyDictionary()


def _on_loop(permits: _LoopPermits, size: int) -> asyncio.Semaphore:
    """The running loop's semaphore in `permits`, made with `size` permits on first use."""
    loop = asyncio.get_running_loop()
    if (held := permits.get(loop)) is None:
        held = permits[loop] = asyncio.Semaphore(size)
    return held


def _remote_permits() -> asyncio.Semaphore:
    """The running loop's permits for the conversions' imports, describes and card reads."""
    return _on_loop(_REMOTE_PERMITS, REMOTE_CONCURRENCY)


def _currency_permits() -> asyncio.Semaphore:
    """The running loop's permits for the conversions' route 7 reads."""
    return _on_loop(_CURRENCY_PERMITS, CURRENCY_CONCURRENCY)


@dataclass(frozen=True)
class _Share:
    """One conversation's permits (`own`), and those it shares with the conversations
    converting beside it (`shared`)."""

    own: asyncio.Semaphore
    shared: asyncio.Semaphore


@asynccontextmanager
async def _permit(share: _Share) -> AsyncGenerator[None]:
    """One of the conversation's permits, then one of the shared ones, each waited for in
    turn. A conversation at its share waits on its own permits, so it never queues more
    than its share for the others."""
    async with share.own, share.shared:
        yield


class _CurrencyReads:
    """The route 7 reads of one conversion: each dataset's started once it is described
    (`start`), under permits no other call takes, and collected once the rest of
    the conversion is done (`listed`)."""

    def __init__(self, deadline_s: float, permits: asyncio.Semaphore) -> None:
        self._deadline_s = deadline_s
        self._permits = permits
        self._ends = asyncio.get_running_loop().time() + deadline_s
        self._own = asyncio.Semaphore(CONVERSATION_CONCURRENCY)
        self._reads: dict[str, asyncio.Task[tuple[CurrencyOption, ...] | None]] = {}
        self._stopped = False

    def start(self, dataset_id: str) -> None:
        """Read the currencies of `dataset_id` (`read_currency_offer`), once. Nothing after
        `stop`: a describe that outlives a conversion another one failed starts no read."""
        if not self._stopped and dataset_id not in self._reads:
            self._reads[dataset_id] = asyncio.create_task(self._read(dataset_id))

    async def _read(self, dataset_id: str) -> tuple[CurrencyOption, ...] | None:
        async with self._own, self._permits:
            return await read_currency_offer(dataset_id)

    async def listed(self, dataset_ids: Iterable[str]) -> dict[str, tuple[CurrencyOption, ...]]:
        """The currencies route 7 lists for each of `dataset_ids`, all started, by id. One
        whose read failed is left out, as is one not read by the deadline
        after the conversion started, logged as a failed read is."""
        reads = {one: self._reads[one] for one in dataset_ids}
        if not reads:
            return {}
        left = self._ends - asyncio.get_running_loop().time()
        done, _ = await asyncio.wait(reads.values(), timeout=max(0.0, left))
        currencies: dict[str, tuple[CurrencyOption, ...]] = {}
        for dataset_id, read in reads.items():
            if read not in done:
                logger.warning(
                    "%s: dfo-apis did not list the currencies of %s within %s s",
                    CURRENCY_OFFER_UNREAD,
                    dataset_id,
                    self._deadline_s,
                    extra={"code": CURRENCY_OFFER_UNREAD, "dataset_id": dataset_id},
                )
            elif (items := read.result()) is not None:
                currencies[dataset_id] = items
        return currencies

    async def stop(self) -> None:
        """Cancel every read still running, wait for each to end, and start no more."""
        self._stopped = True
        for read in self._reads.values():
            read.cancel()
        await asyncio.gather(*self._reads.values(), return_exceptions=True)


@asynccontextmanager
async def _currency_reads(
    deadline_s: float, permits: asyncio.Semaphore
) -> AsyncGenerator[_CurrencyReads]:
    """A conversion's `_CurrencyReads`, none left running when it ends."""
    reads = _CurrencyReads(deadline_s, permits)
    try:
        yield reads
    finally:
        await reads.stop()


async def _import(
    spec_id: str,
    identity: Mapping[str, Any],
    own: _Share,
    reads: _CurrencyReads,
    *,
    describe: bool,
) -> _Imported | _Refused | _Failed:
    """The `/v2` dataset dfo-apis imports `spec_id` to and, with `describe`, its describe, or
    why not, each call under a permit of its own (`_permit`). `reads` lists the dataset's currencies
    once it is described: route 7 answers from the described part dfo-apis keeps, and
    asked beside the describe it computes that part a second time."""
    async with _permit(own):
        link = await import_definition(spec_id, identity)
    if link is None:
        return _Failed(IMPORT_UNAVAILABLE)
    if isinstance(code := link.get("refused"), str):
        return _Refused(code)
    dataset_id, definition = str(link["dataset_id"]), dict(link["definition"])
    if not describe:
        return _Imported(dataset_id, definition, None)
    part = await _described_part(spec_id, dataset_id, definition, own)
    if isinstance(part, _Refused | _Failed):
        return part
    reads.start(dataset_id)
    return _Imported(dataset_id, definition, part)


async def _described_part(
    spec_id: str, dataset_id: str, definition: Mapping[str, Any], own: _Share
) -> dict[str, Any] | _Refused | _Failed:
    """The route 4 part describing `dataset_id`, imported from `spec_id`, or why not."""
    try:
        async with _permit(own):
            described = await described_answer(dataset_id, definition=definition)
    except EditNotAppliedError as exc:
        logger.warning(
            "dfo-apis did not describe %s, imported from %s: %s", dataset_id, spec_id, exc
        )
        if exc.code in DESCRIBE_REFUSALS:
            return _Refused(exc.code)
        return _Failed(exc.code)
    return dict(described.answer["parts"][0])


def _is_frame_pair(value: Mapping[str, Any]) -> bool:
    """Whether `value` names a stored frame or version by its pair, a `spec_id` with a
    `content_version` beside it, which keeps the version 1 id it was stored under:
    dfo-apis serves a stored version at the pair it was minted as."""
    return isinstance(value.get("spec_id"), str) and isinstance(value.get("content_version"), str)


def _holds_version_1(values: Iterable[object], ids: set[str]) -> bool:
    """Whether `values` hold a version 1 identity, or name any of `ids` as a value or
    a map key, a JSON document held as a string included, as a turn's state holds
    its plan (`harness.plan.state.plan_slots.PLAN_SLOT`)."""
    values = list(values)
    if version_1_identities(values):
        return True

    def names(value: object) -> bool:
        if isinstance(value, str):
            return value in ids or (value[:1] in ("{", "[") and names(_decoded(value)))
        if isinstance(value, Mapping):
            return any(key in ids or names(member) for key, member in value.items())
        if isinstance(value, list):
            return any(names(member) for member in value)
        return False

    return any(names(value) for value in values)


def _decoded(text: str) -> object:
    """The JSON document `text` holds, `None` where it holds none."""
    try:
        return json.loads(text)
    except ValueError:
        return None


def _abandoned(values: StoredValues) -> StoredValues:
    """`values` with the open turn closed `abandoned`, as `ConversationState.begin_turn`
    closes a turn left open: its record appended, and the turn state's keys the close
    changes."""
    flat: dict[str, Any] = {
        **values.turn_state,
        **{f"{TURN_ITEM_PREFIX}{index}": record for index, record in enumerate(values.turns)},
        **{f"{COMPONENT_ITEM_PREFIX}{key}": entry for key, entry in values.components.items()},
    }
    state = ConversationState(conversation_id="")
    apply_delta(state, flat)
    before = serialize_durable(state)
    state.close_turn(final_text=state.turn.final_text, error="abandoned")
    after = serialize_durable(state)
    places = stored_in()
    turn_state = {
        **values.turn_state,
        **{
            key: value
            for key, value in after.items()
            if places.get(key) == "turn_state" and value != before.get(key)
        },
    }
    record = after[f"{TURN_ITEM_PREFIX}{len(values.turns)}"]
    return StoredValues(
        turn_state=turn_state,
        turns=(*values.turns, record),
        components=values.components,
        open_turn=values.open_turn,
        lineages=values.lineages,
    )


class _Moves:
    """The rewrite of stored values: each imported dataset's blocks, identities and ids
    moved to its `/v2` dataset, and each refused dataset's blocks and identities
    dropped."""

    def __init__(self, imported: Mapping[str, _Imported], refused: Mapping[str, str]) -> None:
        self.imported = imported
        self.refused = refused
        self.aliases = {spec_id: one.dataset_id for spec_id, one in imported.items()}
        self.definitions = {one.dataset_id: one.definition for one in imported.values()}

    def record(self, record: Mapping[str, Any], turns: Sequence[str]) -> dict[str, Any]:
        """A turn record moved, each reading of a refused dataset a history stub, and
        the definition of each imported dataset whose block it holds recorded as its
        identity, which its price decisions are keyed by. `turns` are the user's words
        (`_user_words`) of each turn up to this one. The record keeps its own, so prices the
        user named in it still hold for a later question, and a dataset whose version 1 search
        named its prices is held in them where the user's words name them too
        (`_prices_asked`): the model writes the words of a search."""
        readings, stubs = self._stubbed(record.get("readings"))
        held = {k: v for k, v in record.items() if k != _IMPORTED}
        if stubs:
            held["readings"] = readings
            held[HISTORY_STUBS_KEY] = [*(held.get(HISTORY_STUBS_KEY) or ()), *stubs]
        moved = self.value(held, history=True)
        if turns[-1]:
            moved[_USER_WORDS] = turns[-1]
        specs = moved.get("specs")
        for spec_id, block in (record.get("specs") or {}).items():
            one = self.imported.get(spec_id)
            if one is not None and version_1.is_block(block) and version_1.prices_bound(block):
                specs[one.dataset_id] = _prices_asked(specs[one.dataset_id], prices_for_data(turns))
        if held := [
            one
            for one in self.imported.values()
            if isinstance(specs, Mapping) and one.dataset_id in specs
        ]:
            identities = dict(moved.get("identities") or {})
            for one in held:
                identities.setdefault(one.dataset_id, {"identity": dict(one.definition)})
            moved["identities"] = identities
        return moved

    def draft(self, turn_state: Mapping[str, Any]) -> dict[str, Any]:
        """The turn state moved, its import links dropped and its readings of a refused
        dataset left out."""
        held = {k: v for k, v in turn_state.items() if k != _TURN_IMPORTED}
        readings, stubs = self._stubbed(held.get(KEY_TURN_READINGS))
        if stubs:
            held[KEY_TURN_READINGS] = readings
        return self.value(held, history=True)

    def _stubbed(self, readings: object) -> tuple[list[Any], list[dict[str, Any]]]:
        if not isinstance(readings, list):
            return [], []
        kept: list[Any] = []
        stubs: list[dict[str, Any]] = []
        for reading in readings:
            spec_id = reading.get("spec_id") if isinstance(reading, Mapping) else None
            if isinstance(spec_id, str) and spec_id in self.refused:
                stubs.append(
                    {
                        "sentence": reading.get("sentence") or reading.get("text"),
                        "spec_id": spec_id,
                        "refused": self.refused[spec_id],
                    }
                )
            else:
                kept.append(reading)
        return kept, stubs

    def value(self, value: Any, owner: str | None = None, *, history: bool = False) -> Any:
        """`value` moved. `owner` is the dataset the map holding `value` keys it by.

        With `history`, in a turn record or the turn state, a refused dataset is
        history wherever an imported one would be moved: a map entry keyed by its
        id, a list member that is its id or a map naming it as `spec_id` (a plan
        source, a candidate, a held block), and a map entry whose value is either,
        are left out, so no reader can pin, fetch or offer it. The history stubs
        keep it. A card keeps it (`history` false), and the client's request naming
        it is refused at ingress (`canonical_id`)."""
        if isinstance(value, str):
            return self._alias_id(value)
        if isinstance(value, list):
            moved: list[Any] = []
            # A list naming a dataset by two ids, version 1 ids imported to one
            # dataset or one beside that dataset's own id, names it once.
            named = {self.aliases[m] for m in value if isinstance(m, str) and m in self.aliases}
            for member in value:
                if history and self._names_refused(member):
                    continue
                one = self.value(member, history=history)
                if isinstance(one, str) and one in named and one in moved:
                    continue
                moved.append(one)
            return moved
        if not isinstance(value, Mapping):
            return value
        value = version_1.scope_record(value)
        if _is_v1_scope(value.get(_V1_SCOPE)):
            value = self._scope_moved(value)
        spec_id = value.get("spec_id")
        named = spec_id if isinstance(spec_id, str) else owner
        imported = self.imported.get(named) if named is not None else None
        if named is not None and imported is not None and version_1.is_block(value):
            return self._block(named, value)
        out: dict[str, Any] = {}
        for key, member in value.items():
            if key == HISTORY_STUBS_KEY:
                out[key] = member
                continue
            if key in self.refused and (history or isinstance(member, Mapping)):
                continue
            if history and self._names_refused(member):
                continue
            if key == "spec_id" and _is_frame_pair(value):
                out[key] = member
                continue
            moved_key = self._alias_id(key)
            # The entry the map holds under the `/v2` id, or the first of two version 1
            # ids imported to one dataset, is the one kept.
            if moved_key != key and (moved_key in value or moved_key in out):
                continue
            if key == "identity" and imported is not None and version_1.is_identity(member):
                out[key] = dict(imported.definition)
                continue
            out[moved_key] = self.value(
                member, key if key in self.imported else None, history=history
            )
        fetch = out.get("fetch")
        if isinstance(fetch, Mapping) and isinstance(fetch.get("args"), list):
            reading = out.get("spec_id")
            definition = self.definitions.get(reading) if isinstance(reading, str) else None
            out["fetch"] = {**fetch, "args": _fetch_args_moved(fetch["args"], definition)}
        fetched = out.get(_FETCHED_WITH)
        if isinstance(fetched, Mapping) and isinstance(drawn := fetched.get("spec_id"), str):
            moved = _fetch_args_moved([fetched], self.definitions.get(drawn))
            assert isinstance(moved, list)
            (out[_FETCHED_WITH],) = moved
        return out

    def _scope_moved(self, holder: Mapping[str, Any]) -> dict[str, Any]:
        """`holder`, a reading or an aligned basis holding a version 1 scope record,
        with the record replaced by the scope alternatives of the part its dataset was
        imported to (`_stored_options`), or dropped where that dataset was not. Its
        dataset is the one it read (`spec_id`), the dataset its record's choices compiled
        to, else the record's base (`id`): the options active there are the ones shown."""
        scope = holder[_V1_SCOPE]
        moved = {key: member for key, member in holder.items() if key != _V1_SCOPE}
        own = holder.get("spec_id")
        imported = self.imported.get(own if isinstance(own, str) else str(scope.get("id")))
        options = _stored_options(imported.described(), scope) if imported is not None else None
        if options is not None:
            moved[_SCOPE_OPTIONS] = options
        # A reading's choice ids named the record's base (`"<base>:<axis>"`); where that
        # is another dataset than the reading's own, the reading keeps it as the base
        # its choice ids name (`SearchReading.choice_base`), aliased as every id is.
        base = scope.get("id")
        if "status" in holder and isinstance(base, str) and base != holder.get("spec_id"):
            moved.setdefault("choice_base", base)
        return moved

    def lineage(self, entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """A card's stored lineage (`StoredValues.lineages`) with each version 1 member
        moved: its frame key and the row's pair kept, the dataset it asked for
        (`requested_spec_id`) becoming the `/v2` dataset that dataset was imported to,
        and its manifest the version result of the stored version
        (`version_1.version_result`). `entry` itself when it
        holds no version 1 member.

        `None`, which deletes the row, when a member is neither a version result nor
        a version 1 manifest that converts: its dataset refused or never imported, or
        its manifest missing a fact a version result needs. The card keeps its place
        on the canvas, and an edit of it, which finds no lineage, is withheld
        `provenance_unavailable` (`harness.studio.clients.executor.McpExecutor`); the
        row's before-image is kept (`harness.db.price_key_rewrite`)."""
        members = entry.get("members")
        if not isinstance(members, list):
            return None
        manifests = [
            member.get("manifest") if isinstance(member, Mapping) else None for member in members
        ]
        if not any(version_1.is_manifest(manifest) for manifest in manifests):
            return entry
        moved = [self._member(member) for member in members]
        if any(member is None for member in moved):
            return None
        # The row's frame pairs (`spec_id`, `requested_spec_id`, each beside its
        # content version column) keep the version 1 ids they were stored under.
        return {
            "spec_id": entry.get("spec_id"),
            "requested_spec_id": entry.get("requested_spec_id"),
            "members": moved,
        }

    def _member(self, member: object) -> dict[str, Any] | None:
        """A lineage member moved (`lineage`), `None` where it cannot be."""
        if not isinstance(member, Mapping) or not isinstance(member.get("manifest"), Mapping):
            return None
        manifest = member["manifest"]
        if version_1.is_manifest(manifest):
            imported = self.imported.get(version_1.manifest_spec_id(manifest) or "")
            if imported is None:
                return None
            try:
                manifest = version_1.version_result(manifest)
            except ValueError:
                logger.warning(
                    "a stored lineage manifest of %s does not convert",
                    version_1.manifest_spec_id(member["manifest"]),
                    exc_info=True,
                )
                return None
        manifest = with_dataset_ref(manifest)
        try:
            parse_retrieved(manifest)
        except RetrievedError:
            return None
        return {
            **member,
            "manifest": manifest,
            **(
                {"requested_spec_id": self._alias(member["requested_spec_id"])}
                if member.get("requested_spec_id") is not None
                else {}
            ),
        }

    def _alias_id(self, text: str) -> str:
        """`text` moved: an imported dataset's id becomes its `/v2` id, and so does the
        dataset a choice id (`"<dataset>:<axis>"`) names, as a chip or an applied
        choice holds one. A scope option's id takes the `/v2` name of its axis."""
        if (moved := self.aliases.get(text)) is not None:
            return moved
        head, sep, axis = text.rpartition(":")
        axis = scope_axis(axis)
        if sep and axis in _CHOICE_AXES and (dataset := self.aliases.get(head)) is not None:
            return f"{dataset}:{axis}"
        return scope_option(text)

    def _alias(self, spec_id: object) -> object:
        """`spec_id` moved to its `/v2` dataset where it names an imported one."""
        return self.aliases.get(spec_id, spec_id) if isinstance(spec_id, str) else spec_id

    def _names_refused(self, value: object) -> bool:
        """Whether `value` is a refused dataset's id, or a map naming one as its
        `spec_id`."""
        if isinstance(value, str):
            return value in self.refused
        return isinstance(value, Mapping) and value.get("spec_id") in self.refused

    def _block(self, spec_id: str, block: Mapping[str, Any]) -> dict[str, Any]:
        """The block of the part `spec_id` was imported to, keeping `block`'s record of
        the search that served it."""
        view = spec_block_view(self.imported[spec_id].described())
        shown = version_1.scope_record(block)
        kept = {key: self.value(shown[key]) for key in SHOWING_KEYS if key in shown}
        return {**view, **kept}


def _user_words(record: Mapping[str, Any]) -> str:
    """The user's own words of the turn `record`, empty for a turn whose message the harness wrote.
    A record of a release that kept no `user_words` takes them from the message it stored."""
    if stored := record.get(_USER_WORDS):
        return str(stored)
    if any(record.get(key) for key in _WRITTEN_BY_HARNESS):
        return ""
    return cut_words(record.get("user") or "")


def _prices_asked(block: Mapping[str, Any], named: NamedPrices | None) -> dict[str, Any]:
    """`block`, a described part's, with the unit it is served in `settled_by` `asked`
    (`harness.plan.search.part_reads.prices_bound`) where `named`, the prices of the user's words,
    are its prices. A described part states its unit `held`, which leaves the prices open to the
    harness's default."""
    part = block[ANSWER_ENTRY_KEY]

    def is_asked(option: Mapping[str, Any]) -> bool:
        if named is None or option.get("axis") != "unit" or option.get("active") is not True:
            return False
        unit = (option.get("params") or {}).get("unit") or {}
        return named.names(unit.get("prices"), unit.get("base_year") if named.said.years else None)

    options = [
        {**option, "settled_by": "asked"} if is_asked(option) else option
        for option in part.get("alternatives") or ()
    ]
    return {**block, ANSWER_ENTRY_KEY: {**part, "alternatives": options}}


def _is_v1_scope(value: object) -> TypeGuard[Mapping[str, Any]]:
    """Whether `value` is a version 1 scope record a stored reading held: its choices
    and the identity they compiled to."""
    return isinstance(value, Mapping) and {"choices", "compiled", "base"} <= value.keys()


def _stored_options(part: Mapping[str, Any], scope: Mapping[str, Any]) -> dict[str, Any] | None:
    """The scope alternatives a reading of `part`, the `/v2` part a dataset was imported
    to, keeps (`settled_alternatives`), each axis the version 1 record `scope` settled
    by the user's words or a carried choice settled the same way (`asked`, `carried`)
    and each axis its ledger switched read as a switch (`SWITCHED`): a described part
    states every axis `held`, which no later search carries. `None` where the part
    lists no alternatives."""
    settled = {
        scope_axis(str(choice["axis"])): how
        for choice in scope.get("choices") or ()
        if isinstance(choice, Mapping)
        and (how := _SETTLED_BY_PROVENANCE.get(str(choice.get("provenance")))) is not None
    }
    for step in scope.get("ledger") or ():
        if isinstance(step, Mapping) and isinstance(step.get("axis"), str):
            settled[scope_axis(step["axis"])] = SWITCHED
    options = settled_alternatives({**spec_block_view(part), SETTLED_AXES_BLOCK_KEY: settled})
    return options.model_dump(mode="json", exclude_none=True) if options is not None else None


class HistoryOnlyError(Exception):
    """An id naming a dataset the conversation holds as history only: dfo-apis refused
    to import it (`code`, `HISTORY_ONLY`), so it cannot be pinned, fetched or changed;
    search again."""

    code = HISTORY_ONLY

    def __init__(self, spec_id: str, refused: str) -> None:
        super().__init__(f"{spec_id} is history only: dfo-apis refused it ({refused})")
        self.spec_id = spec_id
        self.refused = refused


def history_only(conversation: ConversationState) -> dict[str, str]:
    """Each dataset `conversation`'s turn records hold as a history stub, by id, to the
    code dfo-apis refused it with."""
    return {
        str(stub["spec_id"]): str(stub.get("refused"))
        for record in conversation.turns
        for stub in record.get(HISTORY_STUBS_KEY) or ()
        if isinstance(stub, Mapping) and isinstance(stub.get("spec_id"), str)
    }


def conversation_ids(conversation: ConversationState) -> dict[str, Any] | None:
    """What `canonical_in` reads of `conversation`, as the turn's state holds it
    (`harness.turn.slots.keys.CONVERSATION_IDS_SLOT`): its `aliases` and its
    `history_only` datasets. `None` when it holds neither."""
    aliases, refused = dict(conversation.aliases), history_only(conversation)
    if not (aliases or refused):
        return None
    return {"aliases": aliases, "history_only": refused}


def canonical_in(ids: Mapping[str, Any], spec_id: str) -> str:
    """The dataset `spec_id`, an id from outside the harness's state, names in the
    conversation whose ids are `ids` (`conversation_ids`): the `/v2` dataset a
    version 1 id was converted to, else `spec_id` itself, a `/v2` id or one the
    conversation does not hold.

    Raises:
        HistoryOnlyError: If `spec_id` names a history stub.
    """
    if isinstance(moved := (ids.get("aliases") or {}).get(spec_id), str):
        return moved
    if (refused := (ids.get("history_only") or {}).get(spec_id)) is not None:
        raise HistoryOnlyError(spec_id, str(refused))
    return spec_id


def canonical_id(conversation: ConversationState, spec_id: str) -> str:
    """`canonical_in` over `conversation`'s ids.

    Raises:
        HistoryOnlyError: If `spec_id` names a history stub.
    """
    return canonical_in(conversation_ids(conversation) or {}, spec_id)


def canonical_choice(
    conversation: ConversationState, choice_id: str, option_id: str
) -> tuple[str, str]:
    """The choice and option a chip names, as `conversation` holds them: a chip offered before
    the conversion names a version 1 dataset, axis and option.

    Raises:
        HistoryOnlyError: If either names a history stub.
    """
    head, sep, axis = choice_id.partition(":")
    choice = f"{canonical_id(conversation, head)}{sep}{scope_axis(axis)}"
    return choice, scope_option(canonical_id(conversation, option_id))


class ConversionPendingError(Exception):
    """A conversation stored before Studio read `/v2` datasets that its load could not
    convert (`harness.turn.conversation.store.store.StudioStore.load`), so it is
    served to no request. `retryable` when a later load can convert it
    (`CONVERSION_PENDING`): an import or describe that failed for a reason that can
    pass, a live lease, the database. Else its price decisions' keys collide
    (`CONVERSION_REFUSED`), which only the sweep's report settles."""

    def __init__(self, conversation: int, outcome: str, *, retryable: bool) -> None:
        super().__init__(f"conversation {conversation} is not converted ({outcome})")
        self.conversation = conversation
        self.outcome = outcome
        self.retryable = retryable
        self.code = CONVERSION_PENDING if retryable else CONVERSION_REFUSED
