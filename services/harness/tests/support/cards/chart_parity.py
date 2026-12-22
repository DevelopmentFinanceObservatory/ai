"""Studio's and `/mcp`'s chart paths, each run end to end in process on frames dfo-apis minted.

`Surfaces` holds what the harness server builds (`harness.server.create_app`): one
`LiveRefresh`, whose replay both surfaces share; Studio's `McpExecutor`, which calls its
tools in process, behind the orchestrator's `fetch` and `make_charts`; and the combined `/mcp/` server, driven through an MCP client, whose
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

A chart's outcome (`Outcome`) is what dfo-apis was asked to store: the intent of the one
`write_component` the platform accepted, compared on type, select (`canonical`), window,
order and change, or the code the surface refused with.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

from analysis_mcp.runner import verbs
from common.materialisation.records.record_lookup import (
    aclose_record_lookup,
    install_record_lookup,
)
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.service.caller import MCP_SURFACE, STUDIO_SURFACE
from fastmcp import Client
from harness.cards.frames.provenance import ProvenanceStore
from harness.pipeline.surface.context import current_conversation_id
from harness.public_mcp.combined import build_combined_mcp
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.studio.refresh import build_live_refresh
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.tools.charts import Chart
from harness.tools.fetch import FetchEdit, FetchSet
from harness.turn.slots.frames import frame_id_for, register_frames
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_SLOT
from presentation_mcp.settings import Settings as PresentationSettings
from presentation_mcp.settings import settings as presentation_settings
from pydantic import SecretStr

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

_COMPONENTS = "/api/presentation/components"
# The periods a rolling growth spans, counted back from the latest.
_ROLLING_SPAN = 3


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """What one surface had dfo-apis store: `code` is `None` for a written card, whose
    intent the other members give, and the refusal's code otherwise."""

    code: str | None
    frame_ref: Mapping[str, Any] | None = None
    type: str | None = None
    select: Mapping[str, Any] | None = None
    window: Mapping[str, Any] | None = None
    order: Mapping[str, Any] | None = None
    change: Mapping[str, Any] | None = None
    # Every other member of the intent but its title, which each surface words itself.
    others: Mapping[str, Any] | None = None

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


_COMPARED = frozenset({"frame_ref", "type", "select", "window", "order", "change", "title"})


def outcome(writes: list[Exchange], view: Mapping[str, Any], refused: str | None) -> Outcome:
    """The surface's `Outcome` from the `write_component` requests it sent dfo-apis,
    `writes`, and the code it refused with, `refused`. No card is revised, at most one
    create is accepted, and a surface that refused stored nothing."""
    revised = [w for w in writes if w.method == "PATCH"]
    assert not revised, revised
    accepted = [w for w in writes if w.status < 300]
    assert len(accepted) <= 1, accepted
    if refused is not None:
        assert not accepted, (refused, accepted)
        return Outcome(code=refused)
    assert accepted, writes
    intent = accepted[0].body["intent"]
    return Outcome(
        code=None,
        frame_ref=intent.get("frame_ref"),
        type=intent.get("type"),
        select=canonical(intent.get("select") or {}, view, ordered="order" in intent),
        window=intent.get("window"),
        order=intent.get("order"),
        change=intent.get("change"),
        others={k: v for k, v in intent.items() if k not in _COMPARED},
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
    call: OrchestratorCall
    tools: dict[str, Any]

    def _registered(self, frame: str) -> Held:
        entry = ORCHESTRATOR_FRAMES_SLOT.read(self.call.state)[frame]
        return Held(frame=frame, ref=dict(entry["ref"]), view=dict(entry["view"]))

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
        if not rolling:
            grown = await verbs.growth(
                frame_ref=root.ref,
                window_start="2019",
                window_end="2022",
                entity_by=("financingProvider",),
            )
        else:
            populations = [{"spec_id": root.ref["spec_id"], "bindings": {}}]
            anchor = await verbs.resolve_anchor(populations=populations, roots=[root.ref])
            assert anchor.structured_content is not None, anchor.content
            latest = int(anchor.structured_content["period"])
            grown = await verbs.growth(
                frame_ref=root.ref,
                window_start=str(latest - _ROLLING_SPAN),
                window_end=str(latest),
                entity_by=("financingProvider",),
                rolling={
                    "window_start": {"anchor": "latest", "offset": -_ROLLING_SPAN, "rule": "half1"},
                    "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
                    "population": populations,
                },
                anchor_key=anchor.structured_content["anchor_key"],
            )
        content = grown.structured_content
        assert not grown.is_error and content is not None, grown.content
        ref = {"spec_id": content["spec_id"], "content_version": content["content_version"]}
        return await self.derived(ref, root=root)

    async def share(self, root: Held) -> Held:
        """Each provider's aid in `root` as a per cent of the United States', in
        `Percent`, a year at a time, over `root` fetched again with its parties' kinds,
        which telling a party from a group total needs."""
        kinds = await self.studio(
            tool="get_data", args={"spec_id": root.ref["spec_id"], "place_types": True}
        )
        assert kinds["outcome"] == "ok", kinds
        [typed] = kinds["store_refs"]
        shared = await verbs.share_of(
            frame_ref=typed,
            numerator_by=["financingProvider"],
            denominator_entity={"financingProvider": "country/USA"},
        )
        content = shared.structured_content
        assert not shared.is_error and content is not None, shared.content
        ref = {"spec_id": content["spec_id"], "content_version": content["content_version"]}
        return await self.derived(ref, root=root)

    def _writes(self, start: int) -> list[Exchange]:
        return [
            e
            for e in self.platform.exchanges[start:]
            if (e.method == "POST" and e.path == _COMPONENTS)
            or (e.method == "PATCH" and e.path.startswith(f"{_COMPONENTS}/"))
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
        return outcome(self._writes(start), held.view, refused)

    async def mcp_chart(self, held: Held, arguments: Mapping[str, Any]) -> Outcome:
        """`/mcp`'s `chart` tool on `held`'s pair with `arguments`."""
        start = len(self.platform.exchanges)
        result = await self.client.call_tool(
            "chart", {"frame_ref": held.ref, **arguments}, raise_on_error=False
        )
        # `/mcp` carries a refusal's envelope in `_meta` and its message as the text.
        envelope = (result.meta or {}).get(REFUSAL_META_KEY) or {}
        refused = envelope.get("code") if result.is_error else None
        if result.is_error:
            assert refused is not None, result.content
        return outcome(self._writes(start), held.view, refused)


# The `DFO_CALLER_PRINCIPAL` `/mcp`'s content-keyed chart creates derive their write
# token from (`presentation_mcp.assembler.content_key`); without it they refuse to run.
# Only presentation-mcp's settings hold it: set in the environment, the other servers
# would send it to dfo-apis, and the recorded requests carry none.
_CHART_PRINCIPAL = "test-chart-principal"


@contextlib.asynccontextmanager
async def surfaces(platform: Platform) -> AsyncIterator[Surfaces]:
    """Both surfaces as the harness server builds them, under one conversation, with
    the process's dfo-apis lookup client installed as data-mcp installs it, and the
    principal `/mcp`'s chart keys its creates on set in presentation-mcp's settings
    (`_CHART_PRINCIPAL`)."""
    current_conversation_id.set(platform.conversation)
    presentation_settings.set(
        PresentationSettings(dfo_caller_principal=SecretStr(_CHART_PRINCIPAL))
    )
    settings = Settings()
    refresh = build_live_refresh(settings=settings)
    provenance = ProvenanceStore()
    studio = McpExecutor(
        settings=settings,
        provenance=provenance,
        rolling_cards=refresh.rolling_cards(surface=STUDIO_SURFACE),
    )

    async def no_search(**_: Any) -> dict[str, Any]:
        raise AssertionError("the parity rows search nothing")

    tools = {
        fn.__name__: fn for fn in build_orchestrator_tools(resolver=no_search, executor=studio)
    }
    public = refresh.rolling_cards(
        surface=MCP_SURFACE, max_replays=settings.live_refresh_max_in_flight
    )
    # The harness's own reads of dfo-apis (a dataset's definition, a route 5 copy) go
    # through the lookup client a service holding a frame store installs.
    install_record_lookup(base_url=settings.dfo_apis_url)
    async with (
        contextlib.AsyncExitStack() as closers,
        Client(build_combined_mcp(settings=settings, rolling_cards=public)) as client,
    ):
        closers.push_async_callback(aclose_record_lookup)
        yield Surfaces(
            platform=platform,
            provenance=provenance,
            studio=studio,
            client=client,
            call=OrchestratorCall(state={"surface": "studio"}, turn_id="turn-1"),
            tools=tools,
        )
