"""Studio's and `/mcp`'s chart paths, each run end to end in process on frames dfo-apis minted.

`Surfaces` holds what the harness server builds (`harness.server.create_app`): Studio's
`McpExecutor`, which calls its tools in process, behind the orchestrator's `fetch` and
`make_charts`; and the combined `/mcp/` server, driven through an MCP client, whose
lifespan mounts the child servers' tools. Every request either sends dfo-apis is
answered by `chart_parity_platform`, so only dfo-apis' replies are recorded.

A frame is fetched once per test through Studio's `fetch` (`Surfaces.fetched`), and
`/mcp` charts the pair Studio's frame is served under. A derived frame is made by
analysis-mcp's verbs on that fetch (`Surfaces.growth`).

Two steps of production are stood in for, not run:

- A plan's analysis step and `harness.graph.answer.link_evidence_to_terminal_frames`:
  Studio registers a plan step's frame from its `describe_frame` view and links its
  lineage to the retrievals it rests on. `Surfaces.derived` calls `register_frames` and
  `ProvenanceStore.alias` with Studio's own view and the one retrieval.
- `/mcp`'s own `get_data`: it mints another rendering of the spec, so `/mcp` would chart
  another pair. It charts Studio's.

Both run as they are deployed: frames are read as version drawings under `/internal/` and
cards stored through `POST /v2/components` (`V2_PRESENTATION_ENABLED`,
`V2_COMPONENTS_ENABLED`), for one website visitor with no sign-in, whom `/mcp`
names as its caller and Studio as the caller its conversation serves.

A chart's outcome (`Outcome`) is what dfo-apis was asked to store: the body of the one
`POST /v2/components` the platform accepted, compared on source, kind, select (`canonical`),
window, order and change, or the code the surface refused with.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import re
import secrets
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from typing import Any

import pytest
from analysis_mcp.runner import verbs
from common.materialisation.records.record_lookup import (
    aclose_record_lookup,
    install_record_lookup,
)
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.service.caller import (
    STUDIO_SURFACE,
    set_supplied_caller,
    set_supplied_end_caller,
    set_supplied_turn,
    supplied_caller,
)
from common.service.settings import reset_settings
from fastmcp import Client
from harness.cards.frames.provenance import ProvenanceStore
from harness.cards.rolling.cards import RollingCards
from harness.pipeline.surface.context import (
    current_conversation_caller,
    current_conversation_id,
    current_turn_id,
)
from harness.public_mcp.combined import build_combined_mcp
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.tools.charts import Chart
from harness.tools.fetch import FetchEdit, FetchSet
from harness.turn.slots.frames import frame_as_held, frame_id_for, register_frames
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_SLOT
from mcp.types import TextContent

from .chart_parity_platform import Exchange, Platform

# The `/v2` datasets route 5 imports the parity rows' version 1 identities to.
# DAC2a net ODA to Kenya from every provider over 2015 to 2022, the window its
# definition states; fetched over every year, it reads route 5's copy over every year.
KENYA_BY_DONOR = "spec_0b64f10a976ac8da64ef99607f42221d"
# Commitments by donor over every year.
COMMITMENTS_BY_DONOR = "spec_5f1973deba513a335a36788de1c166ae"
# Export credits by donor over every year, the same shape.
EXPORT_CREDITS_BY_DONOR = "spec_24814e19149ab217a81cf55cf2c6fbc8"
# Life expectancy by place over every year, at country and Eurostat NUTS levels.
LIFE_EXPECTANCY_BY_PLACE = "spec_999860e798252a3368e08288150a61bc"

_COMPONENTS = "/v2/components"
_VERSION_1_COMPONENTS = "/api/presentation/components"
# The periods a rolling growth spans, counted back from the latest.
_ROLLING_SPAN = 3


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """What one surface had dfo-apis store: `code` is `None` for a written card, whose
    body the other members give, and the refusal's code otherwise."""

    code: str | None
    source: Mapping[str, Any] | None = None
    kind: str | None = None
    select: Mapping[str, Any] | None = None
    window: Mapping[str, Any] | None = None
    order: Mapping[str, Any] | None = None
    change: Mapping[str, Any] | None = None
    # Every other member of the body and its intent but the title, which each surface
    # words itself.
    others: Mapping[str, Any] | None = None
    # The cut the surface's answer states (`stated_cut`), which the stored body leaves out.
    cut: Mapping[str, Any] | None = None

    def get(self, field: str) -> Any:
        value = getattr(self, field)
        return json.loads(json.dumps(value)) if isinstance(value, Mapping) else value


def canonical(
    select: Mapping[str, Any], view: Mapping[str, Any], *, ordered: bool
) -> dict[str, Any]:
    """`select` as the series it draws: each dimension the view holds several values
    for, with the values it binds there as a list, sorted when the intent states an
    `order` (`ordered`), which then decides how they are drawn, and in the select's own
    order otherwise. A dimension left unbound draws every value and is left out, as is
    one bound to every value of a view that lists them all. A dimension the view holds
    one value for must be bound to that value, which narrows nothing, and is left out
    too. A dimension the view does not hold is kept under its own name, so it differs
    from any select that does not name it."""
    dimensions = {d["name"]: d for d in view["dimensions"]}
    drawn: dict[str, Any] = {}
    for name, value in select.items():
        dimension = dimensions.get(name)
        if dimension is None:
            drawn[name] = value
            continue
        values = list(value) if isinstance(value, list) else [value]
        if dimension["total_count"] > 1:
            every = not dimension["truncated"] and sorted(values) == sorted(dimension["values"])
            if not every:
                drawn[name] = sorted(values) if ordered else values
        else:
            assert values == dimension["values"], (name, value)
    return drawn


# How both surfaces state that a card draws some of a frame's members. Each names the
# members in its own noun.
_CUT = re.compile(r"the ([\d,]+) ([a-z, ]+) of the ([\d,]+) [\w ]+ with a value in ([\d/-]+)")


def stated_cut(text: str) -> dict[str, str] | None:
    """The members drawn, how they rank, the members with a value and the period of the one cut `text`
    states, or None when it states none."""
    stated = _CUT.findall(text)
    assert len(stated) <= 1, text
    return (
        dict(zip(("drawn", "ranking", "with_a_value", "period"), stated[0], strict=True))
        if stated
        else None
    )


_COMPARED = frozenset({"select", "window", "order", "change"})


def outcome(
    writes: list[Exchange], view: Mapping[str, Any], refused: str | None, *, said: str
) -> Outcome:
    """The surface's `Outcome` from the component writes it sent dfo-apis, `writes`, the
    code it refused with, `refused`, and the words it answered with, `said`. No card is revised, none is written to the
    version 1 route, at most one create is accepted, and a surface that refused stored
    nothing. A create names its source by version, so both surfaces' cards are held to one
    frame."""
    revised = [w for w in writes if w.method == "PATCH"]
    assert not revised, revised
    assert not [w for w in writes if w.path != _COMPONENTS], writes
    accepted = [w for w in writes if w.status < 300]
    assert len(accepted) <= 1, accepted
    if refused is not None:
        assert not accepted, (refused, accepted)
        return Outcome(code=refused)
    assert accepted, writes
    body = dict(accepted[0].body)
    source, kind, chosen = body.pop("source"), body.pop("kind"), dict(body.pop("select"))
    body.pop("title", None)
    assert source.keys() == {"dataset", "version"}, source
    intent = chosen.pop("intent")
    others = {k: v for k, v in intent.items() if k not in _COMPARED}
    assert not (others.keys() | chosen.keys()) & body.keys(), accepted
    return Outcome(
        code=None,
        source=source,
        kind=kind,
        select=canonical(intent.get("select") or {}, view, ordered="order" in intent),
        window=intent.get("window"),
        order=intent.get("order"),
        change=intent.get("change"),
        others={**body, **chosen, **others},
        cut=stated_cut(said),
    )


@dataclass(frozen=True, kw_only=True)
class Held:
    """A frame both surfaces chart: Studio's id for it, the pair it is served under,
    and its `describe_frame` view."""

    frame: str
    ref: dict[str, str]
    view: dict[str, Any]


@dataclass
class Surfaces:
    platform: Platform
    provenance: ProvenanceStore
    studio: McpExecutor
    client: Client[Any]
    # The context a `/mcp` call runs in: the visitor's own, with no Studio conversation.
    visiting: contextvars.Context
    call: OrchestratorCall
    tools: dict[str, Any]

    def _registered(self, frame: str) -> Held:
        entry = ORCHESTRATOR_FRAMES_SLOT.read(self.call.state)[frame]
        view = dict(frame_as_held(entry)["view"])
        return Held(frame=frame, ref=dict(entry["ref"]), view=view)

    async def fetched(self, spec_id: str, *, every_year: bool = False) -> Held:
        """Studio's `fetch` of `spec_id`, over every year where `every_year` says."""
        edit = FetchEdit(set=FetchSet(window={"kind": "all"})) if every_year else None
        fetched = await self.tools["fetch"](spec_id, self.call, edit=edit)
        assert "frames" in fetched, fetched
        [frame] = fetched["frames"]
        return self._registered(frame["frame"])

    async def derived(self, ref: Mapping[str, str], *, root: Held) -> Held:
        """The derived frame `ref`, registered with Studio from Studio's own
        `describe_frame` of it, its lineage the retrieval `root` it rests on, as a
        plan's terminal frame is linked to its evidence
        (`harness.graph.answer.link_evidence_to_terminal_frames`)."""
        linked = self.provenance.alias(
            conversation=current_conversation_id.get(),
            spec_id=ref["spec_id"],
            content_version=ref["content_version"],
            sources=[(root.ref["spec_id"], root.ref["content_version"])],
            stat_var_count=1,
        )
        assert linked, ref
        described = await self.studio(tool="describe_frame", args={"frame_ref": dict(ref)})
        assert described["outcome"] == "ok", described
        register_frames(self.call.state, [(dict(ref), described["view"], None)])
        return self._registered(frame_id_for(dict(ref)))

    async def growth(self, root: Held, *, rolling: bool) -> Held:
        """The growth of each provider in `root`: over the three periods to the latest
        where `rolling` says, else from 2019 to 2022."""
        latest = {"anchor": "latest", "offset": 0}
        grown = await verbs.growth(
            frame_ref=root.ref,
            window_start={**latest, "offset": -_ROLLING_SPAN} if rolling else "2019",
            window_end=latest if rolling else "2022",
            entity_by=("financingProvider",),
        )
        content = grown.structured_content
        assert not grown.is_error and content is not None, grown.content
        ref = {"spec_id": content["spec_id"], "content_version": content["content_version"]}
        return await self.derived(ref, root=root)

    async def share(self, root: Held) -> Held:
        """Each provider's aid in `root` as a per cent of every provider's in `root`, in
        `Percent`, a year at a time."""
        return await self._divided(root, operation="share")

    async def ratio(self, root: Held) -> Held:
        """Each provider's aid in `root` over the United States', a year at a time. No
        provider's aid is part of another's, so it is a quotient and no share."""
        return await self._divided(
            root, operation="quotient", denominator_entity={"financingProvider": "country/USA"}
        )

    async def _divided(self, root: Held, **asked: Any) -> Held:
        """`root` divided per provider as `asked`, over `root` fetched again with its
        parties' kinds, which telling a party from a group total needs."""
        kinds = await self.studio(
            tool="get_data", args={"spec_id": root.ref["spec_id"], "place_types": True}
        )
        assert kinds["outcome"] == "ok", kinds
        [typed] = kinds["store_refs"]
        divided = await verbs.share_of(frame_ref=typed, numerator_by=["financingProvider"], **asked)
        content = divided.structured_content
        assert not divided.is_error and content is not None, divided.content
        ref = {"spec_id": content["spec_id"], "content_version": content["content_version"]}
        return await self.derived(ref, root=root)

    def _writes(self, start: int) -> list[Exchange]:
        routes = (_COMPONENTS, _VERSION_1_COMPONENTS)
        return [
            e
            for e in self.platform.exchanges[start:]
            if (e.method == "POST" and e.path in routes)
            or (e.method == "PATCH" and e.path.startswith(tuple(f"{r}/" for r in routes)))
        ]

    async def studio_chart(self, held: Held, chart: Mapping[str, Any]) -> Outcome:
        """Studio's `make_charts` of `chart` on `held`. A card Studio reports drawn
        carries what it holds; a refused one its code."""
        start = len(self.platform.exchanges)
        asked = Chart.model_validate({"frame": held.frame, **chart})
        drawn = await self.tools["make_charts"]([asked], self.call)
        [entry] = drawn["charts"]
        refused = entry.get("code")
        if refused is None:
            assert entry.get("holds"), entry
        return outcome(self._writes(start), held.view, refused, said=entry.get("note", ""))

    async def mcp_chart(self, held: Held, arguments: Mapping[str, Any]) -> Outcome:
        """`/mcp`'s `chart` tool on `held`'s pair with `arguments`."""
        start = len(self.platform.exchanges)
        result = await asyncio.create_task(
            self.client.call_tool(
                "chart", {"frame_ref": held.ref, **arguments}, raise_on_error=False
            ),
            # A copy, so nothing one call sets reaches the next.
            context=self.visiting.copy(),
        )
        # `/mcp` carries a refusal's envelope in `_meta` and its message as the text.
        envelope = (result.meta or {}).get(REFUSAL_META_KEY) or {}
        refused = envelope.get("code") if result.is_error else None
        if result.is_error:
            assert refused is not None, result.content
        said = "\n".join(part.text for part in result.content if isinstance(part, TextContent))
        return outcome(self._writes(start), held.view, refused, said=said)


# The flags the deployed assistant sets, which read frames and store cards through `/v2`.
_DEPLOYED_FLAGS = ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED")
# The secrets those flags' requests carry, each read from the environment by a recording,
# which refuses without one, and given a stand-in by a replay, which sends nothing.
PRINCIPALS = ("LIVE_REFRESH_PRINCIPAL", "DFO_CALLER_PRINCIPAL")


def deployed_environment(platform: Platform) -> dict[str, str]:
    """The variables both surfaces' servers read as deployed: `_DEPLOYED_FLAGS` on, and
    `PRINCIPALS`, the environment's own while `platform` records.

    Raises:
        KeyError: `platform` records and the environment lacks a principal.
    """
    principals = {
        name: os.environ[name] if platform.record else f"test-{name.lower()}" for name in PRINCIPALS
    }
    return {**dict.fromkeys(_DEPLOYED_FLAGS, "true"), **principals}


@contextlib.asynccontextmanager
async def surfaces(platform: Platform) -> AsyncGenerator[Surfaces]:
    """Both surfaces as the harness server builds them and the environment deploys them
    (`deployed_environment`), under one conversation of one website visitor,
    with the process's dfo-apis lookup client installed as data-mcp installs it."""
    with pytest.MonkeyPatch.context() as environment:
        for name, value in deployed_environment(platform).items():
            environment.setenv(name, value)
        # Settings read before this, by a fixture or a client, hold no flag.
        reset_settings()
        async with _built(platform) as built:
            yield built


@contextlib.asynccontextmanager
async def _built(platform: Platform) -> AsyncGenerator[Surfaces]:
    # A visitor and a turn of the recording's own, so dfo-apis answers a create repeated by a
    # later recording with a new component, not the one it stored before.
    drawn = secrets.token_hex(16) if platform.record else "0" * 32
    visitor, turn = f"ip:{drawn}", f"tr_{drawn[:16]}"
    settings = Settings()
    provenance = ProvenanceStore()
    studio = McpExecutor(
        settings=settings,
        provenance=provenance,
        rolling_cards=RollingCards(surface=STUDIO_SURFACE),
    )

    async def no_search(**_: Any) -> dict[str, Any]:
        raise AssertionError("the parity rows search nothing")

    tools = {
        fn.__name__: fn for fn in build_orchestrator_tools(resolver=no_search, executor=studio)
    }
    # The harness's own reads of dfo-apis (a dataset's definition, a route 5 copy) go
    # through the lookup client a service holding a frame store installs.
    install_record_lookup(base_url=settings.dfo_apis_url, names_frames=True)
    async with contextlib.AsyncExitStack() as closers:
        closers.push_async_callback(aclose_record_lookup)
        # `/mcp` takes its caller from the context its client connects and calls in, so
        # both hold the visitor, and Studio's conversation is named after.
        with supplied_caller(visitor):
            visiting = contextvars.copy_context()
            client = await closers.enter_async_context(
                Client(build_combined_mcp(settings=settings))
            )
        current_conversation_id.set(platform.conversation)
        set_supplied_caller(current_conversation_caller())
        set_supplied_end_caller(visitor)
        current_turn_id.set(turn)
        set_supplied_turn(turn)
        yield Surfaces(
            platform=platform,
            provenance=provenance,
            studio=studio,
            client=client,
            visiting=visiting,
            call=OrchestratorCall(state={"surface": "studio"}, turn_id=turn),
            tools=tools,
        )
