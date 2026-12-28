"""The places of the same kind a card's role can change to, read from dfo-apis' route 7.

A card offers a change of places for each role it binds
(`harness.cards.units.changes.card_changes`), and the places a role can change to are
read only when asked: by `GET /api/studio/places`, when the page opens a
role's picker, and once more when a change of places is applied, to check
every place it names is listed and to take their labels. Nothing is read
when a card is drawn, and nothing is stored.

Route 7 (`GET /v2/datasets/{id}/options?axis=`, read through
`common.apis.client.LiveApisClient.read_place_options`) lists, for a role the dataset
binds, the places of the same type with data over the dataset's window, each with its
coverage and the route 5 edit that picks it. It is read for the dataset the card draws
(`harness.cards.units.card.UnitCard.drawn`), or, for a card showing one year of it or
facets its definition leaves unstated, for the dataset route 5 stores for that one
edit (`drawn_dataset`, `harness.cards.units.changes.drawn_set`). The role is asked
under the noun the dataset's definition names it by (`definition_role`). It reads no
model.
`read_role_places` waits at most `PLACE_OPTIONS_DEADLINE_S` and keeps at most
`PLACE_OPTIONS_CAP` places, sorted by label. `ApisPlaceOptions` keeps a
role's places for `PLACE_OPTIONS_TTL_S`, so a picker's read and the change
applied from it make one call; a list route 7 marks `partial` is served and not kept,
so the next read asks again. A pick posts the edit route 7 wrote for the place picked
as written, and a pick of several places one edit holding every listed edit's places
on the role (`picked_edit`); the change reads route 5's copy of the dataset under it
(`harness.pipeline.window_copy.read_as_stored`). A route 5 answer of
`route_group_absent` to `drawn_dataset`, or a process with no dfo-apis client, raises
`PlacesNotServedError` as route 7's does.

Route 7 refuses a role the dataset does not take with a 400 `request_invalid`, and a
derived dataset, which lists no options, with a 404 `not_found`; `read_role_places`
raises either as `PlacesRefusedError`. Asking again gets the same answer.

Places are offered only where dfo-apis mounts the `/v2` datasets routes, learnt when
route 7 is read: a 404 `route_group_absent` stops the offers for
`PLACE_OPTIONS_TTL_S` (`ApisPlaceOptions.offering`), after which the next read tries
again. Nothing is read at startup, so an apis that cannot be reached then costs
nothing once it is back.
"""

from __future__ import annotations

import asyncio
import logging
import time
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.edit import DatasetEdit
from common.apis.errors import ROUTE_GROUP_ABSENT, LiveApisError
from common.materialisation.records.record_lookup import record_lookup_client
from common.service.caller import shared_work_context
from common.service.flight import FlightClosedError, SingleFlight
from common.service.lifecycle import LIFECYCLE
from pydantic import ValidationError

from harness.plan.search.dataset_definition import (
    APIS_UNAVAILABLE,
    definition_role,
    engine_reason,
)

logger = logging.getLogger(__name__)

# How long a places read waits for route 7.
PLACE_OPTIONS_DEADLINE_S = 2.0
# The most places one role lists; a longer list is cut and marked `truncated`.
PLACE_OPTIONS_CAP = 300
# How long `ApisPlaceOptions` keeps a role's places.
PLACE_OPTIONS_TTL_S = 60.0
# The statuses of route 7's refusals of a dataset and role, `request_invalid` for a
# role the dataset does not take and `not_found` for a derived dataset, which asking
# again cannot change.
_REFUSED_STATUSES = frozenset({400, 404, 422})


# A place route 7 lists: its node, its label and the route 5 edit that picks it.
type PlaceItem = tuple[str, str, dict[str, Any]]


class PlaceOptionsReader(Protocol):
    """Reads the places the dataset `dataset_id` can bind on role `role`, a card's role
    key, each as `(ref, label, edit)`, and whether more were listed."""

    async def __call__(
        self, *, dataset_id: str, role: str
    ) -> tuple[tuple[PlaceItem, ...], bool]: ...


class PlacesUnavailableError(Exception):
    """Route 7 failed or missed `PLACE_OPTIONS_DEADLINE_S`, or the reader had
    closed."""


class PlacesNotServedError(PlacesUnavailableError):
    """apis answered route 7 `route_group_absent`: it mounts no `/v2` datasets routes."""


class PlacesRefusedError(Exception):
    """Route 7 refused the dataset and role it was asked for with a 400, 404 or 422,
    which it answers again for the same request. `told` is what the reader is told, with
    the engine's reason where `refusal` states one (`engine_reason`)."""

    def __init__(self, asked: str, refusal: LiveApisError | None = None) -> None:
        super().__init__(asked)
        why = engine_reason(refusal.code, refusal.detail) if refusal is not None else None
        self.told = f"The places of this card cannot change.{f' {why}' if why else ''}"


@dataclass(frozen=True)
class RolePlaces:
    """The places a role can change to: `(ref, label)` in label order, case
    and accents ignored, ties by ref, at most `PLACE_OPTIONS_CAP`, and
    whether more were listed (`truncated`), with the route 5 edit route 7 wrote for
    each, by ref (`edits`), each naming the dataset the places were listed for as
    its base."""

    places: tuple[tuple[str, str], ...]
    truncated: bool
    edits: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


class ApisPlaceOptions:
    """The `PlaceOptionsReader` of dfo-apis at `base_url` (`DFO_APIS_URL`),
    with the Cloud Run ID token `common.apis.auth.apis_auth_provider` mints. An answer is
    kept for every visitor, so the calls are first-party, this service's own.
    Build it once for the process and close it at shutdown (`aclose`).

    Each answer but a `partial` one is kept for `PLACE_OPTIONS_TTL_S` by the dataset and
    the role, read by `clock`. Reads of one key while its lookup runs wait on that
    lookup, so concurrent reads make one call; a lookup that fails is kept for no one
    and raises its failure in every read waiting on it. An apis that mounts no `/v2`
    datasets routes stops the offers for `PLACE_OPTIONS_TTL_S` (`offering`)."""

    def __init__(
        self,
        *,
        base_url: str,
        client: LiveApisClient | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or LiveApisClient(
            base_url=base_url,
            first_party=True,
            auth=apis_auth_provider(base_url=base_url),
            read_timeout_s=PLACE_OPTIONS_DEADLINE_S,
            max_attempts=1,
        )
        self._clock = clock
        # Until when the routes count as not served, on `clock`.
        self._unserved_until = float("-inf")
        self._kept: dict[tuple[str, str], tuple[float, tuple[tuple[PlaceItem, ...], bool]]] = {}
        # The lookup running for each key, which every read of the key awaits. A lookup
        # leaves it in the step that ends it, before any callback runs, so a read
        # arriving after it ends, however it ended, starts a lookup of its own.
        self._running: SingleFlight[tuple[str, str], tuple[tuple[PlaceItem, ...], bool]] = (
            SingleFlight(on_failure=None)
        )

    async def __call__(self, *, dataset_id: str, role: str) -> tuple[tuple[PlaceItem, ...], bool]:
        """The places the dataset `dataset_id` can bind on `role`, and whether more were
        listed.

        Raises:
            PlacesUnavailableError: The process lifecycle's gate is shut, checked before
                any kept answer is read, or the lookup failed or was ended.
            PlacesNotServedError: apis mounts no `/v2` datasets routes.
        """
        if not LIFECYCLE.admitting:
            logger.warning("places not read: role=%s: the place reader is closed", role)
            raise PlacesUnavailableError(role)
        key = (dataset_id, definition_role(role))
        kept = self._kept.get(key)
        if kept is not None and self._clock() < kept[0]:
            return kept[1]
        if not self.offering():
            raise PlacesNotServedError(role)
        # Reads of every conversation join the lookup, so it holds nothing of the
        # read that started it (`common.service.caller.shared_work_context`). A read
        # that gives up, at its deadline say, leaves the lookup to the reads still
        # waiting on it, and a failure no read waits on any longer is read as it ends,
        # so it is not reported as never retrieved.
        try:
            return await self._running.join(
                key,
                lambda: self._read(key),
                context=lambda: shared_work_context(surface=None),
            )
        except FlightClosedError:
            # The gate shut, and the client closes next: no lookup starts, and one the
            # shutdown ended under this read gives no places.
            logger.warning("places not read: role=%s: the place reader is closed", role)
            raise PlacesUnavailableError(role) from None

    async def _read(self, key: tuple[str, str]) -> tuple[tuple[PlaceItem, ...], bool]:
        """Read the places of `key`, a dataset and a definition role, from route 7 and
        keep them under `key`, unless a read behind the list was cut (`partial`)."""
        now = self._clock()
        dataset_id, role = key
        try:
            listing = await self._client.read_place_options(
                dataset_id=dataset_id, role=role, limit=PLACE_OPTIONS_CAP
            )
        except LiveApisError as exc:
            if exc.code == ROUTE_GROUP_ABSENT:
                self._unserved_until = self._clock() + PLACE_OPTIONS_TTL_S
                logger.error(
                    "studio place options not served: apis mounts no /v2 datasets routes; "
                    "cards offer no places for %.0f s",
                    PLACE_OPTIONS_TTL_S,
                )
                raise PlacesNotServedError(role) from exc
            raise
        answer = (_listed(listing.items), listing.more)
        if listing.partial:
            return answer
        self._kept = {k: v for k, v in self._kept.items() if now < v[0]}
        self._kept[key] = (now + PLACE_OPTIONS_TTL_S, answer)
        return answer

    def offering(self) -> bool:
        """Whether cards offer places: false for `PLACE_OPTIONS_TTL_S` after a
        read learnt apis mounts no `/v2` datasets routes."""
        return self._clock() >= self._unserved_until

    async def aclose(self) -> None:
        """Close the client the lookups read through. The process lifecycle's shutdown
        ends every lookup first, and a read after its gate shut, or one still waiting on
        a lookup it ended, raises `PlacesUnavailableError`."""
        await self._client.aclose()


def _listed(items: list[dict[str, Any]]) -> tuple[PlaceItem, ...]:
    """Each route 7 item with a `set` edit as `(ref, label, edit)`, in the order listed.
    An item with no such edit offers no pick and is left out. One naming no node, with a
    label that is no text, or with no list of `edits` is outside the contract and is left
    out, logged, so one bad item leaves the rest of the list readable."""
    listed: list[PlaceItem] = []
    for index, item in enumerate(items):
        ref, label, edits = item.get("id"), item.get("label"), item.get("edits")
        if (
            not isinstance(ref, str)
            or not ref
            or not isinstance(label, str | None)
            or not isinstance(edits, list)
        ):
            logger.warning(
                "options item %d is outside the contract and is left out: %.200r", index, item
            )
            continue
        edit = next(
            (
                one.get("edit")
                for one in edits
                if isinstance(one, Mapping) and one.get("change") == "set"
            ),
            None,
        )
        if isinstance(edit, Mapping):
            listed.append((ref, label or ref, dict(edit)))
    return tuple(listed)


async def drawn_dataset(
    dataset_id: str,
    pinned: Mapping[str, Any],
    *,
    conversation_id: str = "",
    component_id: str = "",
) -> str:
    """The dataset a card drawing `dataset_id` lists its places for: `dataset_id`
    itself, or, where `pinned` (`harness.cards.units.changes.drawn_set`) pins what the
    card shows and its definition leaves unstated, the dataset route 5 stores for that
    edit, posted under `PLACE_OPTIONS_DEADLINE_S`.

    Raises:
        PlacesNotServedError: apis mounts no `/v2` datasets routes, or the process
            holds no dfo-apis client.
        PlacesRefusedError: route 5 refused the edit for good (a 400, 404 or 422), or
            the edit is outside route 5's contract.
        PlacesUnavailableError: route 5 failed or missed the deadline.
    """
    if not pinned:
        return dataset_id
    try:
        edit = DatasetEdit.model_validate({"base": dataset_id, "set": dict(pinned)})
    except ValidationError as exc:
        logger.warning(
            "places refused: conversation=%s component=%s: the drawn edit is outside "
            "route 5's contract: %s",
            conversation_id,
            component_id,
            exc,
        )
        raise PlacesRefusedError(dataset_id) from exc
    client = record_lookup_client()
    if client is None:
        logger.error(
            "places not served: conversation=%s component=%s code=%s",
            conversation_id,
            component_id,
            APIS_UNAVAILABLE,
        )
        raise PlacesNotServedError(dataset_id)
    try:
        async with asyncio.timeout(PLACE_OPTIONS_DEADLINE_S):
            stored = await client.post_dataset_edit(edit=edit)
    except LiveApisError as exc:
        if exc.code == ROUTE_GROUP_ABSENT:
            logger.error(
                "places not served: conversation=%s component=%s code=%s",
                conversation_id,
                component_id,
                exc.code,
            )
            raise PlacesNotServedError(dataset_id) from exc
        if exc.status in _REFUSED_STATUSES:
            logger.warning(
                "places refused: conversation=%s component=%s: route 5 status=%s code=%s",
                conversation_id,
                component_id,
                exc.status,
                exc.code,
            )
            raise PlacesRefusedError(dataset_id, exc) from exc
        logger.warning(
            "places not read: conversation=%s component=%s: route 5: %r",
            conversation_id,
            component_id,
            exc,
        )
        raise PlacesUnavailableError(dataset_id) from exc
    except (OSError, TimeoutError) as exc:
        logger.warning(
            "places not read: conversation=%s component=%s: route 5: %r",
            conversation_id,
            component_id,
            exc,
        )
        raise PlacesUnavailableError(dataset_id) from exc
    return str(stored["id"])


async def read_role_places(
    reader: PlaceOptionsReader,
    *,
    dataset_id: str,
    role: str,
    conversation_id: str = "",
    component_id: str = "",
) -> RolePlaces:
    """The places role `role` of the dataset `dataset_id` can change to, read from route
    7 under `PLACE_OPTIONS_DEADLINE_S`, each with the route 5 edit route 7 wrote for
    it. Nothing is posted. A failed read logs the conversation and the card it was read
    for.

    Raises:
        PlacesNotServedError: apis mounts no `/v2` datasets routes (`ApisPlaceOptions`).
        PlacesRefusedError: route 7 refused the dataset and role for good.
        PlacesUnavailableError: route 7 failed or missed the deadline, or the reader
            had closed.
    """
    started = time.monotonic()
    try:
        async with asyncio.timeout(PLACE_OPTIONS_DEADLINE_S):
            listed, truncated = await reader(dataset_id=dataset_id, role=role)
    except (LiveApisError, OSError, TimeoutError) as exc:
        code = exc.code if isinstance(exc, LiveApisError) else None
        if code == ROUTE_GROUP_ABSENT:
            logger.error(
                "places not served: conversation=%s component=%s role=%s code=%s",
                conversation_id,
                component_id,
                role,
                code,
            )
            raise PlacesNotServedError(role) from exc
        if isinstance(exc, LiveApisError) and exc.status in _REFUSED_STATUSES:
            logger.warning(
                "places refused: conversation=%s component=%s role=%s status=%s code=%s: %s",
                conversation_id,
                component_id,
                role,
                exc.status,
                code,
                exc,
            )
            raise PlacesRefusedError(role, exc) from exc
        logger.warning(
            "places not read: conversation=%s component=%s role=%s: %r",
            conversation_id,
            component_id,
            role,
            exc,
        )
        raise PlacesUnavailableError(role) from exc
    logger.info(
        "places for role %s read in %.0f ms (%d listed)",
        role,
        (time.monotonic() - started) * 1000,
        len(listed),
    )
    ordered = sorted(listed, key=lambda place: (_label_key(place[1]), place[0]))[:PLACE_OPTIONS_CAP]
    return RolePlaces(
        places=tuple((ref, label) for ref, label, _ in ordered),
        truncated=truncated or len(listed) > PLACE_OPTIONS_CAP,
        edits={ref: edit for ref, _, edit in ordered},
    )


def picked_edit(listed: RolePlaces, picked: list[str]) -> DatasetEdit:
    """The route 5 edit a pick of `picked`, places `listed` lists, posts: the edit
    route 7 wrote for the one place picked, as written; for several, that edit of the
    first with the places every picked edit sets on each role, in pick order, and every
    path any of them clears.

    Raises:
        KeyError: If a place picked has no edit listed.
        ValueError: If the edit is outside route 5's contract.
    """
    edits = [listed.edits[ref] for ref in picked]
    if len(edits) == 1:
        return DatasetEdit.model_validate(edits[0])
    first = dict(edits[0])
    roles: dict[str, list[str]] = {}
    clear: list[str] = []
    for edit in edits:
        for role, refs in ((edit.get("set") or {}).get("roles") or {}).items():
            held = roles.setdefault(str(role), [])
            held += [str(ref) for ref in refs if ref not in held]
        clear += [str(path) for path in edit.get("clear") or () if path not in clear]
    merged: dict[str, Any] = {**first, "set": {**(first.get("set") or {}), "roles": roles}}
    if clear:
        merged["clear"] = clear
    return DatasetEdit.model_validate(merged)


def _label_key(label: str) -> str:
    """`label` as a reader alphabetises it: case and accents ignored, so
    "Côte d'Ivoire" sorts among the Cs."""
    decomposed = unicodedata.normalize("NFKD", label)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def places_offered(reader: PlaceOptionsReader | None) -> bool:
    """Whether cards offer a change of places through `reader`: one is set,
    and, for `ApisPlaceOptions`, apis has not been learnt to mount no `/v2` datasets
    routes."""
    if reader is None:
        return False
    return not isinstance(reader, ApisPlaceOptions) or reader.offering()
