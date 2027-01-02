"""Studio's and `/mcp`'s chart paths, each run end to end in process on recorded dfo-apis replies.

Two production steps are stood in for:

- A plan's analysis step, which registers and links a derived frame. `Surfaces.derived` does both
  with Studio's view and the one retrieval.
- `/mcp`'s `get_data`, which mints another rendering of the spec. `/mcp` charts the pair Studio's
  frame is served under.

Both surfaces act for one website visitor with no sign-in.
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

# The `/v2` datasets route 5 imports the parity rows' version 1 identities to. This one is DAC2a net
# ODA to Kenya from every provider over 2015 to 2022, and a fetch over every year reads route 5's
# copy.
KENYA_BY_DONOR = "spec_0b64f10a976ac8da64ef99607f42221d"
COMMITMENTS_BY_DONOR = "spec_5f1973deba513a335a36788de1c166ae"
EXPORT_CREDITS_BY_DONOR = "spec_24814e19149ab217a81cf55cf2c6fbc8"
LIFE_EXPECTANCY_BY_PLACE = "spec_999860e798252a3368e08288150a61bc"

_COMPONENTS = "/v2/components"
_VERSION_1_COMPONENTS = "/api/presentation/components"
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
    # Every other member of the body and its intent but the title, which each surface words itself.
    others: Mapping[str, Any] | None = None
    cut: Mapping[str, Any] | None = None

    def get(self, field: str) -> Any:
        value = getattr(self, field)
        return json.loads(json.dumps(value)) if isinstance(value, Mapping) else value


def canonical(
    select: Mapping[str, Any], view: Mapping[str, Any], *, ordered: bool
) -> dict[str, Any]:
    """`select` reduced to the series it draws, so two selects drawing the same series compare
    equal.

    Values are sorted when the intent states an `order`, which then decides how they are drawn. A
    dimension unbound, or bound to all its values, is left out, as is a one-value dimension bound to
    that value. A dimension the view lacks is kept, so it differs from any select that does not name
    it.
    """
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


# How both surfaces state that a card draws some of a frame's members. Each names the members in a
# different noun.
_CUT = re.compile(r"the ([\d,]+) ([a-z, ]+) of the ([\d,]+) [\w ]+ with a value in ([\d/-]+)")


def stated_cut(text: str) -> dict[str, str] | None:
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
    """The surface's `Outcome` from its component writes, refusal code and answer.

    It asserts that no card is revised, none goes to the version 1 route, at most one create is
    accepted, and a surface that refused stored nothing. A create names its source by version, so
    both surfaces' cards are compared on one frame.
    """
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
    visiting: contextvars.Context
    call: OrchestratorCall
    tools: dict[str, Any]

    def _registered(self, frame: str) -> Held:
        entry = ORCHESTRATOR_FRAMES_SLOT.read(self.call.state)[frame]
        view = dict(frame_as_held(entry)["view"])
        return Held(frame=frame, ref=dict(entry["ref"]), view=view)

    async def fetched(self, spec_id: str, *, every_year: bool = False) -> Held:
        edit = FetchEdit(set=FetchSet(window={"kind": "all"})) if every_year else None
        fetched = await self.tools["fetch"](spec_id, self.call, edit=edit)
        assert "frames" in fetched, fetched
        [frame] = fetched["frames"]
        return self._registered(frame["frame"])

    async def derived(self, ref: Mapping[str, str], *, root: Held) -> Held:
        """The derived frame `ref`, registered from Studio's `describe_frame` view and linked to the
        retrieval `root`, as a plan's terminal frame is linked to its evidence.
        """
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
        return await self._divided(root, operation="share")

    async def ratio(self, root: Held) -> Held:
        """Each provider's aid over the United States'. No provider's aid is part of another's, so
        it is a quotient, not a share.
        """
        return await self._divided(
            root, operation="quotient", denominator_entity={"financingProvider": "country/USA"}
        )

    async def _divided(self, root: Held, **asked: Any) -> Held:
        """`root` divided per provider as `asked`. `root` is fetched again with its parties' kinds,
        which telling a party from a group total needs.
        """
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
        start = len(self.platform.exchanges)
        asked = Chart.model_validate({"frame": held.frame, **chart})
        drawn = await self.tools["make_charts"]([asked], self.call)
        [entry] = drawn["charts"]
        refused = entry.get("code")
        if refused is None:
            assert entry.get("holds"), entry
        return outcome(self._writes(start), held.view, refused, said=entry.get("note", ""))

    async def mcp_chart(self, held: Held, arguments: Mapping[str, Any]) -> Outcome:
        start = len(self.platform.exchanges)
        result = await asyncio.create_task(
            self.client.call_tool(
                "chart", {"frame_ref": held.ref, **arguments}, raise_on_error=False
            ),
            context=self.visiting.copy(),
        )
        envelope = (result.meta or {}).get(REFUSAL_META_KEY) or {}
        refused = envelope.get("code") if result.is_error else None
        if result.is_error:
            assert refused is not None, result.content
        said = "\n".join(part.text for part in result.content if isinstance(part, TextContent))
        return outcome(self._writes(start), held.view, refused, said=said)


# Secrets the servers' requests send. A recording reads each from the environment, and a replay,
# which sends nothing, uses a stand-in.
PRINCIPALS = ("LIVE_REFRESH_PRINCIPAL", "DFO_CALLER_PRINCIPAL")


def deployed_environment(platform: Platform) -> dict[str, str]:
    return {
        # The servers read a blank one as unset, and refuse it unless a token stands in.
        name: os.environ.get(name, "") if platform.record else f"test-{name.lower()}"
        for name in PRINCIPALS
    }


@contextlib.asynccontextmanager
async def surfaces(platform: Platform) -> AsyncGenerator[Surfaces]:
    """Both surfaces as the harness server builds them, under one conversation of one website
    visitor, with the process's dfo-apis lookup client installed.
    """
    with pytest.MonkeyPatch.context() as environment:
        for name, value in deployed_environment(platform).items():
            environment.setenv(name, value)
        reset_settings()
        async with _built(platform) as built:
            yield built


@contextlib.asynccontextmanager
async def _built(platform: Platform) -> AsyncGenerator[Surfaces]:
    # A fresh visitor and turn for each recording, so dfo-apis answers a repeated create with a new
    # component, not one stored before.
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
    # The harness's reads of dfo-apis go through the lookup client a service with a frame store
    # installs.
    install_record_lookup(base_url=settings.dfo_apis_url, names_frames=True)
    async with contextlib.AsyncExitStack() as closers:
        closers.push_async_callback(aclose_record_lookup)
        # `/mcp` takes its caller from the context its client connects and calls in, so both must
        # run under the visitor.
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
