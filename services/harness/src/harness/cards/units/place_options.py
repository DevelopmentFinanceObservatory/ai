"""The places of the same kind a card's role can change to, read from dfo-apis' route 7 when a
picker opens and again when a change is applied. Nothing is read when a card is drawn, and
nothing is stored.

Places are offered only where dfo-apis mounts the `/v2` datasets routes, which a read learns: a 404
`route_group_absent` stops the offers for `PLACE_OPTIONS_TTL_S`. Nothing is read at startup, so an
apis that was out of reach then costs nothing once it is back.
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

PLACE_OPTIONS_DEADLINE_S = 2.0
# A longer list is cut and marked `truncated`.
PLACE_OPTIONS_CAP = 300
PLACE_OPTIONS_TTL_S = 60.0
# Asking again cannot change these: `request_invalid` for a role the dataset does not take, and
# `not_found` for a derived dataset.
_REFUSED_STATUSES = frozenset({400, 404, 422})


# A place's node, its label and the route 5 edit that picks it.
type PlaceItem = tuple[str, str, dict[str, Any]]


class PlaceOptionsReader(Protocol):
    """Gives the places a dataset can bind on `role`, and whether more were listed."""

    async def __call__(
        self, *, dataset_id: str, role: str
    ) -> tuple[tuple[PlaceItem, ...], bool]: ...


class PlacesUnavailableError(Exception):
    """Route 7 failed or missed `PLACE_OPTIONS_DEADLINE_S`, or the reader had closed."""


class PlacesNotServedError(PlacesUnavailableError):
    """apis mounts no `/v2` datasets routes."""


class PlacesRefusedError(Exception):
    """Route 7 answers the same again. `told` is what the reader is told."""

    def __init__(self, asked: str, refusal: LiveApisError | None = None) -> None:
        super().__init__(asked)
        why = engine_reason(refusal.code, refusal.detail) if refusal is not None else None
        self.told = f"The places of this card cannot change.{f' {why}' if why else ''}"


@dataclass(frozen=True)
class RolePlaces:
    """In label order. Each edit's base is the dataset the places were listed for."""

    places: tuple[tuple[str, str], ...]
    truncated: bool
    edits: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


class ApisPlaceOptions:
    """Build it once for the process and close it at shutdown. An answer is kept for every visitor,
    so the calls are first-party. A failed lookup raises in every read waiting on it and is not
    kept.
    """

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
        # A lookup leaves this in the step that ends it, before any callback runs, so a read
        # arriving after it ends starts another.
        self._running: SingleFlight[tuple[str, str], tuple[tuple[PlaceItem, ...], bool]] = (
            SingleFlight(on_failure=None)
        )

    async def __call__(self, *, dataset_id: str, role: str) -> tuple[tuple[PlaceItem, ...], bool]:
        """Raises `PlacesUnavailableError`, also at shutdown, and `PlacesNotServedError`."""
        if not LIFECYCLE.admitting:
            logger.warning("places not read: role=%s: the place reader is closed", role)
            raise PlacesUnavailableError(role)
        key = (dataset_id, definition_role(role))
        kept = self._kept.get(key)
        if kept is not None and self._clock() < kept[0]:
            return kept[1]
        if not self.offering():
            raise PlacesNotServedError(role)
        # Reads of every conversation join the lookup, so it has nothing of the read that started
        # it. A read that gives up leaves the lookup to the others.
        try:
            return await self._running.join(
                key,
                lambda: self._read(key),
                context=lambda: shared_work_context(surface=None),
            )
        except FlightClosedError:
            # The client closes next, so no lookup starts, and one the shutdown ended gives no
            # places.
            logger.warning("places not read: role=%s: the place reader is closed", role)
            raise PlacesUnavailableError(role) from None

    async def _read(self, key: tuple[str, str]) -> tuple[tuple[PlaceItem, ...], bool]:
        """A `partial` list, cut by a read behind it, is not kept."""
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
        """False for `PLACE_OPTIONS_TTL_S` after a read learnt places are not served."""
        return self._clock() >= self._unserved_until

    async def aclose(self) -> None:
        """Close the client. The process lifecycle's shutdown ends every lookup first."""
        await self._client.aclose()


def _listed(items: list[dict[str, Any]]) -> tuple[PlaceItem, ...]:
    """An item outside the contract is left out, so the rest of the list stays readable."""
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
    """The dataset a card lists its places for: `dataset_id`, or the one route 5 stores for
    `pinned`, what the card shows and its definition leaves unstated (`drawn_set`).

    Raises `PlacesNotServedError`, `PlacesRefusedError` for an edit refused for good, and
    `PlacesUnavailableError` for a failure or a missed deadline.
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
    """Raises `PlacesNotServedError`, `PlacesRefusedError` for a dataset and role refused for good,
    and `PlacesUnavailableError` for a failure or a missed deadline.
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
    """The route 5 edit a pick of several listed places posts: the first's edit, with what every
    other sets and clears. One place's edit is posted as route 7 wrote it.

    Raises `KeyError` for a place with no edit listed, and `ValueError` for an edit outside route
    5's contract.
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
    """Case and accents are ignored, so "Côte d'Ivoire" sorts among the Cs."""
    decomposed = unicodedata.normalize("NFKD", label)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def places_offered(reader: PlaceOptionsReader | None) -> bool:
    if reader is None:
        return False
    return not isinstance(reader, ApisPlaceOptions) or reader.offering()
