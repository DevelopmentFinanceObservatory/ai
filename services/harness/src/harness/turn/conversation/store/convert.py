"""Converts a conversation's stored records from version 1 datasets to `/v2` datasets.

The rewrite is durable and leaves no version 1 shape for a reader after the load, except that a
stored frame or version keeps its `spec_id` with its `content_version`, because dfo-apis serves a
stored version at the pair it was minted as. Free text keeps the ids it names.

A dataset dfo-apis refuses for good becomes history, which cannot be pinned, fetched or offered a
price choice. Any other failure of an import, a describe or a card's copy converts and stamps
nothing, so that a later run can mend it. Unread currencies do not stop a conversion.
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
from harness.plan.search.answer import ANSWER_ENTRY_KEY, entry_block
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

# A turn record's readings of datasets dfo-apis refused to import, as `{"sentence", "spec_id",
# "refused"}`.
HISTORY_STUBS_KEY: Final = "history_stubs"
HISTORY_ONLY: Final = "dataset_history_only"
# A retryable refusal, and one only the sweep's report settles.
CONVERSION_PENDING: Final = "conversation_converting"
CONVERSION_REFUSED: Final = "conversation_unconvertible"
IMPORT_UNAVAILABLE: Final = "import_unavailable"
# The describe refusals that hold for the dataset itself, which no later ask mends. Any other
# failure leaves the conversation unconverted.
DESCRIBE_REFUSALS: Final = frozenset({"dataset_unknown", DESCRIBE_NOT_DEFINITE, *IMPORTER_REFUSALS})
# Import links an earlier release kept, which the aliases replace.
_IMPORTED: Final = "imported"
_USER_WORDS: Final = "user_words"
_WRITTEN_BY_HARNESS: Final = ("applied_choice", "card_change", "user_display")
_TURN_IMPORTED: Final = "turn_imported"
_V1_SCOPE: Final = "scope"
_SCOPE_OPTIONS: Final = "scope_options"
_FETCHED_WITH: Final = "fetched_with"
_CHOICE_AXES: Final = frozenset({*RULE_AXES, "count"})
# A version 1 scope choice's `provenance`, as a `/v2` part states it.
_SETTLED_BY_PROVENANCE: Final[Mapping[str, str]] = {
    "explicit": "asked",
    "carried": "carried",
    "default": "assumed",
}


@dataclass(frozen=True)
class _Imported:
    dataset_id: str
    definition: Mapping[str, Any]
    part: Mapping[str, Any] | None

    def described(self) -> Mapping[str, Any]:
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
    codes: dict[str, str]


async def converted(
    values: StoredValues,
    *,
    currency_deadline_s: float | None = None,
    remote_permits: asyncio.Semaphore | None = None,
    currency_permits: asyncio.Semaphore | None = None,
) -> Conversion:
    """`values` converted and stamped, or unchanged when they are stamped already or an import, a
    describe or a card's copy failed for a reason a later run can mend
    (`ConversionOutcome.TRANSIENT`).

    A caller that serves no reader passes its permits, so that it takes none of the process's.
    """
    if values.turn_state.get(KEY_CONVERTED) is True:
        return Conversion(ConversionOutcome.STAMPED, values)
    wait_s = CURRENCY_OFFER_DEADLINE_S if currency_deadline_s is None else currency_deadline_s
    own = _Share(asyncio.Semaphore(CONVERSATION_CONCURRENCY), remote_permits or _remote_permits())
    async with _currency_reads(wait_s, currency_permits or _currency_permits()) as reads:
        return await _converted(values, own, reads)


async def _converted(values: StoredValues, own: _Share, reads: _CurrencyReads) -> Conversion:
    stored = [
        values.turn_state,
        *values.turns,
        *values.components.values(),
        *values.lineages.values(),
        # A turn these blocks close as `abandoned` keeps its readings, which name their datasets by
        # the blocks' ids.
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


_CARD_UNIT: Final = "unit_card"
# The contract's facet key of each frame column a version 1 scope bound.
_FACET_KEYS: Final = {
    "provenance": "provenance",
    "measurementMethod": "measurement_method",
    "measurement_method": "measurement_method",
    "unit": "unit",
}
_REFUSED_STATUSES: Final = frozenset({400, 404, 409, 422})


def _scope_set(scope: Mapping[str, Any], definition: Mapping[str, Any]) -> dict[str, Any] | None:
    """The route 5 `set` and `clear` that read the dataset of `definition` under `scope`, a version
    1 `get_data` scope, or `None` where the scope restates the definition. Each member of a
    version 1 scope replaced that member whole, so what the scope leaves out is cleared.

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
    """A reading's stored `fetch` arguments with each version 1 `scope` replaced by its edit. A
    scope that cannot be written as an edit is dropped.
    """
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
    """The moved card entries, each with a version 1 `scope` drawing a stored copy instead, and each
    copy's definition by its id. `_CardsFailed` where route 5 or 6 failed for a reason a later
    run can mend.
    """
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
    """The unit drawing the dataset route 5 stores for its scope's edit, with that dataset's id and
    definition. `None` where the card cannot draw one for good: it then offers no change.
    """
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
    # `UnitCard.as_json` writes the arguments of a card that draws a copy under `scoped`.
    if "args" in moved and "summed" not in moved:
        moved["scoped"] = {"args": moved.pop("args")}
    return moved, copy, copied


def version_1_identities(values: Iterable[object]) -> dict[str, Mapping[str, Any]]:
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
    """The ids of the datasets whose part the rewrite reads. Only these are described: a dataset
    named by its identity alone is described when a later turn pins it.
    """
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


# The most dfo-apis calls a process's loads have in flight for conversions, so that a large history
# does not send every import at once.
REMOTE_CONCURRENCY: Final = 8
# The most permits one conversation takes, so that a large history leaves the rest to the
# conversations converting beside it, each within its load's deadline.
CONVERSATION_CONCURRENCY: Final = 2
# How long after its start a conversion waits for currencies, for all its datasets and with retries.
# It stays well under a load's `CONVERSION_DEADLINE_S`. Without them, the card offers the units its
# described part lists.
CURRENCY_OFFER_DEADLINE_S: Final = 10.0
# The most route 7 reads in flight, beside the `REMOTE_CONCURRENCY` other calls.
CURRENCY_CONCURRENCY: Final = 8
type _LoopPermits = weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]
_REMOTE_PERMITS: Final[_LoopPermits] = weakref.WeakKeyDictionary()
_CURRENCY_PERMITS: Final[_LoopPermits] = weakref.WeakKeyDictionary()


def _on_loop(permits: _LoopPermits, size: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if (held := permits.get(loop)) is None:
        held = permits[loop] = asyncio.Semaphore(size)
    return held


def _remote_permits() -> asyncio.Semaphore:
    return _on_loop(_REMOTE_PERMITS, REMOTE_CONCURRENCY)


def _currency_permits() -> asyncio.Semaphore:
    return _on_loop(_CURRENCY_PERMITS, CURRENCY_CONCURRENCY)


@dataclass(frozen=True)
class _Share:
    """One conversation's permits, and those it shares with the conversations converting beside it."""

    own: asyncio.Semaphore
    shared: asyncio.Semaphore


@asynccontextmanager
async def _permit(share: _Share) -> AsyncGenerator[None]:
    """The conversation's permit is taken first, so a conversation at its share never queues for
    more of the shared ones.
    """
    async with share.own, share.shared:
        yield


class _CurrencyReads:
    """The route 7 reads of one conversion, under separate permits so that no import or describe
    waits for one.
    """

    def __init__(self, deadline_s: float, permits: asyncio.Semaphore) -> None:
        self._deadline_s = deadline_s
        self._permits = permits
        self._ends = asyncio.get_running_loop().time() + deadline_s
        self._own = asyncio.Semaphore(CONVERSATION_CONCURRENCY)
        self._reads: dict[str, asyncio.Task[tuple[CurrencyOption, ...] | None]] = {}
        self._stopped = False

    def start(self, dataset_id: str) -> None:
        """Start reading the currencies of `dataset_id`, once. After `stop` it does nothing, since a
        describe can outlive the conversion that another one failed.
        """
        if not self._stopped and dataset_id not in self._reads:
            self._reads[dataset_id] = asyncio.create_task(self._read(dataset_id))

    async def _read(self, dataset_id: str) -> tuple[CurrencyOption, ...] | None:
        async with self._own, self._permits:
            return await read_currency_offer(dataset_id)

    async def listed(self, dataset_ids: Iterable[str]) -> dict[str, tuple[CurrencyOption, ...]]:
        """The currencies of each of `dataset_ids`, all of which were started. One that failed or
        was not read by the deadline is left out.
        """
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
        self._stopped = True
        for read in self._reads.values():
            read.cancel()
        await asyncio.gather(*self._reads.values(), return_exceptions=True)


@asynccontextmanager
async def _currency_reads(
    deadline_s: float, permits: asyncio.Semaphore
) -> AsyncGenerator[_CurrencyReads]:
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
    """The `/v2` dataset dfo-apis imports `spec_id` to, or why not.

    The currencies are read after the describe: route 7 answers from the described part dfo-apis
    keeps, and asked beside the describe it computes that part a second time.
    """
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
    """Whether `value` names a stored frame or version, which keeps its version 1 id because
    dfo-apis serves it at the pair it was minted as.
    """
    return isinstance(value.get("spec_id"), str) and isinstance(value.get("content_version"), str)


def _holds_version_1(values: Iterable[object], ids: set[str]) -> bool:
    """Whether `values` have a version 1 identity or name any of `ids`, also inside a JSON document
    stored as a string, as a turn's state stores its plan.
    """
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
    try:
        return json.loads(text)
    except ValueError:
        return None


def _abandoned(values: StoredValues) -> StoredValues:
    """`values` with the open turn closed as `ConversationState.begin_turn` closes a turn left open.
    Converting its pins would change a plan awaiting approval.
    """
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
    def __init__(self, imported: Mapping[str, _Imported], refused: Mapping[str, str]) -> None:
        self.imported = imported
        self.refused = refused
        self.aliases = {spec_id: one.dataset_id for spec_id, one in imported.items()}
        self.definitions = {one.dataset_id: one.definition for one in imported.values()}

    def record(self, record: Mapping[str, Any], turns: Sequence[str]) -> dict[str, Any]:
        """A turn record moved.

        `turns` are the user's words of each turn up to this one. A dataset whose version 1 search
        named its prices is marked as asked for in them only where the user's words name them too,
        because the model writes the words of a search.
        """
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
        """`value` moved. `owner` is the dataset the map with `value` keys it by.

        With `history`, in a turn record or the turn state, every entry and list member that names a
        refused dataset is left out, so that no reader can pin, fetch or offer it. A card keeps it,
        and `canonical_id` refuses a client's request that names it.
        """
        if isinstance(value, str):
            return self._alias_id(value)
        if isinstance(value, list):
            moved: list[Any] = []
            # Two version 1 ids can import to one dataset, which the list then names once.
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
            # The entry under the `/v2` id, or the first of two version 1 ids imported to one
            # dataset, is kept.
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
        """`holder` with its version 1 scope record replaced by the scope alternatives of the
        imported part, or dropped where there is none. The part is that of `spec_id`, the dataset
        the record's choices compiled to, because the options active there are the ones shown.
        """
        scope = holder[_V1_SCOPE]
        moved = {key: member for key, member in holder.items() if key != _V1_SCOPE}
        own = holder.get("spec_id")
        imported = self.imported.get(own if isinstance(own, str) else str(scope.get("id")))
        options = _stored_options(imported.described(), scope) if imported is not None else None
        if options is not None:
            moved[_SCOPE_OPTIONS] = options
        # A reading's choice ids name the record's base, which is kept where the reading's dataset
        # is another one.
        base = scope.get("id")
        if "status" in holder and isinstance(base, str) and base != holder.get("spec_id"):
            moved.setdefault("choice_base", base)
        return moved

    def lineage(self, entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """A card's stored lineage with each version 1 manifest replaced by a version result.

        `None`, which deletes the row, when a member cannot move. The card stays on the canvas, and
        an edit of it is withheld as `provenance_unavailable`.
        """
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
        # These are frame pairs, which keep the version 1 ids they were stored under.
        return {
            "spec_id": entry.get("spec_id"),
            "requested_spec_id": entry.get("requested_spec_id"),
            "members": moved,
        }

    def _member(self, member: object) -> dict[str, Any] | None:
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
        """`text` moved, also where it is a choice id (`"<dataset>:<axis>"`) or a scope option's id."""
        if (moved := self.aliases.get(text)) is not None:
            return moved
        head, sep, axis = text.rpartition(":")
        axis = scope_axis(axis)
        if sep and axis in _CHOICE_AXES and (dataset := self.aliases.get(head)) is not None:
            return f"{dataset}:{axis}"
        return scope_option(text)

    def _alias(self, spec_id: object) -> object:
        return self.aliases.get(spec_id, spec_id) if isinstance(spec_id, str) else spec_id

    def _names_refused(self, value: object) -> bool:
        if isinstance(value, str):
            return value in self.refused
        return isinstance(value, Mapping) and value.get("spec_id") in self.refused

    def _block(self, spec_id: str, block: Mapping[str, Any]) -> dict[str, Any]:
        """The imported part's block, with `block`'s record of the search that served it."""
        view = entry_block(self.imported[spec_id].described())
        shown = version_1.scope_record(block)
        kept = {key: self.value(shown[key]) for key in SHOWING_KEYS if key in shown}
        return {**view, **kept}


def _user_words(record: Mapping[str, Any]) -> str:
    if stored := record.get(_USER_WORDS):
        return str(stored)
    if any(record.get(key) for key in _WRITTEN_BY_HARNESS):
        return ""
    return cut_words(record.get("user") or "")


def _prices_asked(block: Mapping[str, Any], named: NamedPrices | None) -> dict[str, Any]:
    """`block` with its active unit `settled_by` `asked` where the user's words name its prices. A
    described part states its unit as `held`, which leaves the prices open to the harness's
    default.
    """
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
    return isinstance(value, Mapping) and {"choices", "compiled", "base"} <= value.keys()


def _stored_options(part: Mapping[str, Any], scope: Mapping[str, Any]) -> dict[str, Any] | None:
    """The scope alternatives a reading of `part` keeps, each axis settled as the version 1 record
    `scope` settled it. A described part states every axis as `held`, which no later search
    carries. `None` where the part lists no alternatives.
    """
    settled = {
        scope_axis(str(choice["axis"])): how
        for choice in scope.get("choices") or ()
        if isinstance(choice, Mapping)
        and (how := _SETTLED_BY_PROVENANCE.get(str(choice.get("provenance")))) is not None
    }
    for step in scope.get("ledger") or ():
        if isinstance(step, Mapping) and isinstance(step.get("axis"), str):
            settled[scope_axis(step["axis"])] = SWITCHED
    options = settled_alternatives({**entry_block(part), SETTLED_AXES_BLOCK_KEY: settled})
    return options.model_dump(mode="json", exclude_none=True) if options is not None else None


class HistoryOnlyError(Exception):
    """An id of a dataset dfo-apis refused to import, which cannot be pinned, fetched or changed.
    The remedy is a new search.
    """

    code = HISTORY_ONLY

    def __init__(self, spec_id: str, refused: str) -> None:
        super().__init__(f"{spec_id} is history only: dfo-apis refused it ({refused})")
        self.spec_id = spec_id
        self.refused = refused


def history_only(conversation: ConversationState) -> dict[str, str]:
    return {
        str(stub["spec_id"]): str(stub.get("refused"))
        for record in conversation.turns
        for stub in record.get(HISTORY_STUBS_KEY) or ()
        if isinstance(stub, Mapping) and isinstance(stub.get("spec_id"), str)
    }


def conversation_ids(conversation: ConversationState) -> dict[str, Any] | None:
    aliases, refused = dict(conversation.aliases), history_only(conversation)
    if not (aliases or refused):
        return None
    return {"aliases": aliases, "history_only": refused}


def canonical_in(ids: Mapping[str, Any], spec_id: str) -> str:
    """The dataset `spec_id` names in the conversation of `ids` (`conversation_ids`). Every id from
    outside the harness's state, in a client's request or written by the model, goes through
    here.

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
    """A chip's choice and option as `conversation` names them, since a chip offered before the
    conversion names a version 1 dataset, axis and option.

    Raises:
        HistoryOnlyError: If either names a history stub.
    """
    head, sep, axis = choice_id.partition(":")
    choice = f"{canonical_id(conversation, head)}{sep}{scope_axis(axis)}"
    return choice, scope_option(canonical_id(conversation, option_id))


class ConversionPendingError(Exception):
    """A conversation its load could not convert, which is served to no request.

    It is `retryable` when a later load can convert it. Otherwise its price decisions' keys collide,
    which only the sweep's report settles.
    """

    def __init__(self, conversation: int, outcome: str, *, retryable: bool) -> None:
        super().__init__(f"conversation {conversation} is not converted ({outcome})")
        self.conversation = conversation
        self.outcome = outcome
        self.retryable = retryable
        self.code = CONVERSION_PENDING if retryable else CONVERSION_REFUSED
