"""Env-driven settings for the harness service."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from common.service.settings import BaseServiceSettings, blank_is_unset
from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import NoDecode

# Where `harness.server.create_app` serves presentation-mcp's theme stylesheet,
# which a view's iframe loads (`PRESENTATION_PUBLIC_URL` names it).
PRESENTATION_MCP_MOUNT_PATH = "/mcp/presentation"
# The combined server (`harness.public_mcp.combined`) that outside MCP
# clients call.
# Its MCP endpoint is the prefix itself, `/mcp/`, and it is mounted after the
# stylesheet mount above so the longer prefix matches first.
COMBINED_MCP_MOUNT_PATH = "/mcp"

# The Gemini thinking levels the orchestrator's reasoning effort can be set to.
type ThinkingLevelName = Literal["LOW", "MEDIUM", "HIGH"]

# The orchestrator runs at `LOW`: in an 18-turn eval per arm, `LOW` halved the
# median turn time (79.9 s to 38.0 s) with answer quality inside the spread
# between two default-level runs.
DEFAULT_ORCHESTRATOR_THINKING_LEVEL: ThinkingLevelName = "LOW"

# The Edit Card call (`harness.studio.edit.generative.GeminiEdit`) runs at `LOW`. Unset,
# `gemini-4-hydrogen` runs at `HIGH`, which is more than one constrained JSON
# patch needs.
DEFAULT_EDIT_THINKING_LEVEL: ThinkingLevelName = "LOW"

# The model that writes a session's title (`harness.agents.models.title.TitleWriter`).
# It is free on the Gemini API, up to 30 requests a minute per project, and
# answers in 1.1 s at the median.
DEFAULT_STUDIO_TITLE_MODEL = "gemma-4-31b-it"

# The model that writes the title when that one fails or its rate limit is
# spent. It answers in 0.5 s at the median, for about $0.10 per 1,000 titles.
DEFAULT_STUDIO_TITLE_FALLBACK_MODEL = "gemini-3.5-flash-lite"

# How a follow-up turn's orchestrator reads the earlier turns, the turn's
# history arm: `digest`, the conversation digest rendered afresh in each turn's
# opening, or `full`, the previous turn's orchestrator messages carried whole,
# so the follow-up's first request extends the previous turn's last one
# (`harness.turn.conversation.state.ConversationState.carried_opening`).
type StudioHistory = Literal["digest", "full"]
# `STUDIO_HISTORY` names one arm for every turn, or `split`, which gives each
# conversation the arm stored with it, assigned on its first turn under `split`
# (`harness.turn.conversation.usage.history_arm`).
type StudioHistorySetting = Literal["digest", "full", "split"]
DEFAULT_STUDIO_HISTORY: StudioHistorySetting = "split"
DEFAULT_STUDIO_HISTORY_FULL_SHARE = 0.5


class HistorySettings(BaseServiceSettings):
    """`STUDIO_HISTORY`, read case-insensitively; blank means the default and
    any other value is refused. `STUDIO_HISTORY_FULL_SHARE` is the share of
    conversations `split` assigns the `full` arm, from 0 to 1; blank means the
    default. A settings class of its own, read once at startup, where a bad
    value refuses it (`harness.server.create_app`), and handed to every turn's
    begin through `harness.studio.runner.StudioRunner.history`."""

    studio_history: StudioHistorySetting = DEFAULT_STUDIO_HISTORY
    studio_history_full_share: float = Field(
        default=DEFAULT_STUDIO_HISTORY_FULL_SHARE, ge=0, le=1, allow_inf_nan=False
    )

    @field_validator("studio_history", mode="before")
    @classmethod
    def _normalise(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower() or DEFAULT_STUDIO_HISTORY
        return value

    @field_validator("studio_history_full_share", mode="before")
    @classmethod
    def _blank_share(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return DEFAULT_STUDIO_HISTORY_FULL_SHARE
        return value


# `STUDIO_HISTORY=digest`, built without reading the environment. It is the
# history a turn begins under when its caller names none
# (`harness.turn.conversation.state.ConversationState.begin_turn`).
DIGEST_HISTORY = HistorySettings.model_construct(
    studio_history="digest", studio_history_full_share=DEFAULT_STUDIO_HISTORY_FULL_SHARE
)


# How long after its deadline `harness.studio.refresh` cancels a refresh, and how
# long the website waits for one. A refresh answers by its deadline plus the
# grace, so the largest deadline accepted is the caller's timeout less the grace.
LIVE_REFRESH_HARD_STOP_GRACE_S = 8.0
LIVE_REFRESH_CALLER_TIMEOUT_S = 60.0
LIVE_REFRESH_DEADLINE_MAX_S = LIVE_REFRESH_CALLER_TIMEOUT_S - LIVE_REFRESH_HARD_STOP_GRACE_S


def normalise_thinking_level(
    cls: type[BaseServiceSettings], value: object, info: ValidationInfo
) -> object:
    """The value a `mode="before"` validator on `cls`'s `ThinkingLevelName`
    field passes on: `low`, ` Low ` and `LOW` all name one level, and a blank
    value is the field's default."""
    if isinstance(value, str):
        return value.strip().upper() or cls.model_fields[info.field_name or ""].default
    return value


class Settings(BaseServiceSettings):
    """Config for the harness agentic-loop service.

    `dfo_apis_url` (`DFO_APIS_URL`) is the origin of dfo-apis, which the planner's
    stated-scope reader (`harness.wiring.build_stated_scope_reader`) and the live
    refresh (`harness.studio.refresh.build_live_refresh`) call. The stated-scope reader
    posts to `POST /api/search/stated-scope-read` with `datasets_first_party_principal`
    (`DATASETS_FIRST_PARTY_PRINCIPAL`, the variable presentation-mcp's setting of the
    same name reads); apis serves that route only with its v2 search mount on and admits
    only the publish principal.
    `database_url` and the `session_store_*` fields together select the
    harness's Postgres database (`harness.db.engine.build_database`), which
    holds the studio's conversations: no database when none of them is set
    (`harness.server.create_app` refuses to build the app then), an asyncpg
    SQLAlchemy URL when `database_url` is set, or an async engine built on
    the Cloud SQL Python Connector (PSC, IAM auth) when
    `session_store_instance_connection_name` is set. Setting both
    `database_url` and `session_store_instance_connection_name` is a
    validation error, and so is setting any one or two of
    `session_store_instance_connection_name`, `session_store_database` and
    `session_store_runtime_db_user` without the rest. The connector path
    needs all three or none. `session_store_pool_size` and
    `session_store_max_overflow` size the pooled connections
    `create_async_engine` opens for that engine. The defaults (2 and 0) sum
    to two per instance, and the lineage engine adds a fixed three. A rollout
    can leave an old revision still draining SSE streams running alongside
    the new one, so up to four instances hold connections at once, and four
    times (2 + 3) is 20, the number the infra repository's platform Postgres
    instance reserves for it.
    `session_store_connect_timeout_s` bounds one connector dial attempt,
    matching apis' `DATASET_STORE_CONNECT_TIMEOUT` default. Every one of
    these five `session_store_*` fields, and `database_url` itself,
    collapses a blank value to unset, like `studio_api_token` below.

    `mcp_api_token` and `mcp_auth_disabled` (`common.service.settings.BaseServiceSettings`)
    gate the combined server at `/mcp/` (`common.service.auth`).

    `mcp_call_timeout_s` and `mcp_list_timeout_s` feed
    `harness.agents.host.surface.studio_deadlines`, which turns them (plus
    `harness.pipeline.surface.capabilities.call_timeouts()`'s per-tool overrides)
    into the deadlines of every child call this service makes: the surface
    `harness.agents.host.surface.build_studio_surface` builds for the
    translator, the pipeline and the `execute` node, and the `McpResolver` and
    `McpExecutor` of `harness.studio.clients` (the served request path) alike.
    `mcp_call_timeout_s` bounds a tool call a capability row's own
    `call_timeout_s` does not override, and `mcp_list_timeout_s` bounds a
    `list_tools` read. Each must be a finite
    number greater than zero: a zero, negative or non-finite deadline has no
    sane meaning.

    `combined_mcp_requests_per_s` and `combined_mcp_burst` bound what outside
    clients can ask of the combined server at `/mcp/`
    (`harness.public_mcp.combined`).
    They size one token bucket per instance, refilled at
    `combined_mcp_requests_per_s` and holding at most `combined_mcp_burst`, that
    every tool call to `/mcp/` draws its tokens from
    (`harness.public_mcp.server.admission.AdmissionCost`). Initialize,
    `tools/list`, resource reads and pings do not draw on it. It is one bucket
    for every caller, a service-wide ceiling on spend.
    A holder of `MCP_API_TOKEN` can name any caller, so a bucket per caller
    would let one client pass the limit by changing a header. Every caller
    therefore shares, and can exhaust, one limit. A tool call over it refuses
    `rate_limited`. `search` spends a Gemini call in apis on every request,
    which is what the bucket protects. The
    defaults, 20 a second with a burst of 60, are the values production runs,
    where about one outside tool call in 900 refuses `rate_limited`, from this
    bucket or the in-flight cap. None of these limits applies
    to Studio's in-process calls.

    `combined_mcp_max_in_flight` caps the tool calls and resource reads the
    combined server runs at once, per instance. The token bucket limits how
    often calls start, and each call can run for up to 45 s
    (`common.service.call_limit.EXTERNAL_CALL_LIMIT_S`), so without this cap a burst
    of slow calls piles up on one instance, each holding an upstream
    connection. A call over the cap refuses `rate_limited` at
    once rather than queueing, since a queued call would spend its own 45 s
    waiting. The cap is per instance because nothing shares a count across
    instances, so n instances run up to n times it. The default, 16, sits far
    below the 160 requests Cloud Run sends an instance, and
    `COMBINED_MCP_MAX_IN_FLIGHT` sets it. Frame memory is bounded apart from it,
    by the frame row budget
    (`frame_rows_in_flight_max`), and most
    calls in flight wait on dfo-apis, so the cap bounds open upstream connections
    and the work queued on the event loop.

    `live_refresh_principal` (`LIVE_REFRESH_PRINCIPAL`) is the bearer
    `POST /api/studio/refresh` takes (`harness.studio.refresh`), and the principal
    this service presents to apis' frame refresh and render routes. Unset or
    blank, the route refuses every caller. It must differ from
    `studio_api_token`: the studio routes refuse it, so one value for both would
    close them.

    `live_refresh_deadline_s` is how long one refresh has before its replay
    starts no new mint, verb, or publish. The run is cancelled
    `LIVE_REFRESH_HARD_STOP_GRACE_S` (8 s) later and answers `pending`, so no
    request runs past 53 s at the default of 45. The website gives the call
    `LIVE_REFRESH_CALLER_TIMEOUT_S` (60 s), which leaves it 7 s to receive that
    answer. A value above `LIVE_REFRESH_DEADLINE_MAX_S` (52, the caller's timeout
    less the grace) is refused: its hard stop would fall after the website had
    given up, so the `pending` answer would reach nobody. A root mint needs about
    25 s of the deadline left to start (`data_mcp.upstream.deadline.EXTERNAL_CALL_BUDGET`),
    and the reads before the replay take a few seconds, so a value under 30 never
    mints a root and is refused.

    `live_refresh_requests_per_s`, `live_refresh_burst`, and
    `live_refresh_max_in_flight` are the refresh route's own token bucket and
    in-flight cap, per instance, apart from the combined server's, so neither
    kind of traffic uses up the other's allowance. A request over either answers
    `pending` with a wait. The burst of 20 is one live canvas, which holds at
    most 20 data cards and asks for all of them as it opens. The rate is 2 a
    second because the website asks about a card once in 300 s whatever the
    traffic, so only a `pending` poll repeats sooner. The cap is 8, half the
    combined server's default of 16, since a refresh that replays holds its slot for up
    to 53 s against a tool call's 45.

    The `turn_*`, `model_first_chunk_s` and `studio_fallback_model` fields
    bound one request (one POST
    to `/api/studio/turn` or `/api/studio/interrupt`) through
    `harness.turn.budget.TurnBudget`, which every orchestrator and planner
    model call reads (`harness.turn.budget.bounded_by`):

    - `turn_model_time_s` (90) meters model time: the seconds the request's
      model calls spend waiting on their streams, from the moment each request
      is sent, genai's own HTTP retries included, to each chunk in turn. The
      prefix cache's create does not count, and neither do the tools that
      run while a call waits at a response it has delivered. It ends 1 of 187
      simple and 3 of 182 plan requests measured on dev. It cuts a call that is
      still streaming.
    - `turn_model_calls_max` (30) counts model calls, a first-chunk retry not
      included. Dev's most in one request was 61, local runs' 29.
    - `turn_wall_s` (600) meters wall-clock time from the request's start, tool
      time included, below Cloud Run's 900 s request limit. It cuts only model
      calls and the discovery calls inside a planner entry, which may take
      what is left of it (`harness.plan.state.plan_slots.discovery_time_left`). Other tool
      calls keep their own timeouts, and the next model call finds the bound
      spent.
    - `model_first_chunk_s` (10) is how long a streamed call may wait for its
      first chunk, of any kind. Only the first call in a request to miss it,
      and only before any chunk reached the caller, is sent again, to
      `studio_fallback_model` when one is set and otherwise to the same model. 3.7%
      of 750 hydrogen orchestrator calls on prod waited longer than 10 s across
      14 days.
    - `studio_fallback_model` (`STUDIO_FALLBACK_MODEL`, `gemini-3.8-flash`) is
      the model that call is sent to. Every later call in the request goes to
      it too, and the next request starts on `model_name` again. Blank turns
      the fallback off.

    A spent budget, cap or wall bound ends the request with its sentence
    (`harness.cards.plan_card.sentence_tables.STOP_SENTENCES`) as the final message, with no further
    model call.
    `harness.turn.slots.budgets.BUDGETS` counts tool calls apart from these.
    The Edit Card's one model call (`harness.studio.edit.generative.GeminiEdit`) carries
    `turn_model_time_s` as its HTTP timeout.
    """

    # The model the orchestrator and the Edit Card call run on. It overrides
    # `common.service.settings.BaseServiceSettings.model_name`, which the MCP services
    # carry unused.
    model_name: str = "gemini-helium"
    database_url: str | None = None
    # Presence selects the Cloud SQL Connector path over `database_url`'s
    # plain-URL path (see the class docstring). `project:region:instance`.
    session_store_instance_connection_name: str | None = None
    # Required together with the connection name above; the connector path
    # needs all three of these fields or none of them.
    session_store_database: str | None = None
    session_store_runtime_db_user: str | None = None
    # Pooled connections `create_async_engine` opens for the connector-backed
    # engine (see the class docstring for the budget these defaults sum to).
    session_store_pool_size: int = 2
    session_store_max_overflow: int = 0
    # Bounds one Cloud SQL Connector dial attempt, matching apis'
    # DATASET_STORE_CONNECT_TIMEOUT default.
    session_store_connect_timeout_s: float = 30.0
    mcp_call_timeout_s: float = 60.0
    mcp_list_timeout_s: float = 15.0
    # The dev-time shared secret for the studio bearer check (`harness.studio.auth`).
    # Unset means any non-empty token is accepted (the token stays required
    # either way).
    studio_api_token: str | None = None
    # The orchestrator's reasoning effort (`ORCHESTRATOR_THINKING_LEVEL`),
    # read case-insensitively. Unset or blank means the default.
    orchestrator_thinking_level: ThinkingLevelName = DEFAULT_ORCHESTRATOR_THINKING_LEVEL
    # The Edit Card call's reasoning effort (`EDIT_THINKING_LEVEL`), read the
    # same way.
    edit_thinking_level: ThinkingLevelName = DEFAULT_EDIT_THINKING_LEVEL
    # Browser origins the server answers CORS preflights for, as a
    # comma-separated env value (a locally served page testing against the
    # real agent on another port). Empty sends no CORS headers: the deployed
    # service is reached same-origin through the website's proxy.
    studio_cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # How many of one plan's wave's tool calls the executor
    # (`harness.pipeline.execution.entry`) may hold in flight against the MCP
    # servers at once (`harness.graph.workflow.studio_graph(max_concurrent_steps=...)`);
    # a wave wider than this queues at the point of call.
    executor_max_concurrent_steps: int = Field(default=4, ge=1)
    # How long the stream that carried a card waits for the card's retrievals,
    # sent before the user approves it (`harness.pipeline.early_mint`), before it closes
    # (`EARLY_MINT_WAIT_S`).
    early_mint_wait_s: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    # Whether a search that settles one dataset starts its fetch before the model asks
    # (`harness.tools.early`) (`EARLY_LOAD`).
    early_load: bool = True
    # The origin of dfo-apis (`DFO_APIS_URL`).
    dfo_apis_url: str = "http://localhost:8083"
    v2_components_enabled: bool = False
    # The publish principal the stated-scope reader sends (`DATASETS_FIRST_PARTY_PRINCIPAL`).
    datasets_first_party_principal: str | None = None
    # The combined server's limits for outside callers; see the class docstring.
    combined_mcp_requests_per_s: float = Field(default=20.0, gt=0, allow_inf_nan=False)
    combined_mcp_burst: int = Field(default=60, ge=1)
    combined_mcp_max_in_flight: int = Field(default=16, ge=1)
    # The refresh route's credential, deadline, and limits; see the class docstring.
    live_refresh_principal: str | None = None
    live_refresh_deadline_s: float = Field(
        default=45.0, ge=30.0, le=LIVE_REFRESH_DEADLINE_MAX_S, allow_inf_nan=False
    )
    live_refresh_requests_per_s: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    live_refresh_burst: int = Field(default=20, ge=1)
    live_refresh_max_in_flight: int = Field(default=8, ge=1)
    # One request's model-call bounds; see the class docstring.
    turn_model_time_s: float = Field(default=90.0, gt=0, allow_inf_nan=False)
    turn_model_calls_max: int = Field(default=30, ge=1)
    turn_wall_s: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    model_first_chunk_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    studio_fallback_model: str | None = "gemini-3.8-flash"
    # The model that writes a session's title (`STUDIO_TITLE_MODEL`). Blank writes
    # none.
    studio_title_model: str | None = DEFAULT_STUDIO_TITLE_MODEL
    # The model asked when that one fails (`STUDIO_TITLE_FALLBACK_MODEL`). Blank
    # asks none.
    studio_title_fallback_model: str | None = DEFAULT_STUDIO_TITLE_FALLBACK_MODEL

    @field_validator(
        "mcp_call_timeout_s",
        "mcp_list_timeout_s",
        "session_store_connect_timeout_s",
    )
    @classmethod
    def _finite_positive_timeout(cls, value: float, info: ValidationInfo) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{info.field_name} must be a finite number greater than zero, got {value!r}. "
                "A zero, negative, or non-finite deadline has no sane meaning."
            )
        return value

    # A blank `STUDIO_API_TOKEN=` or `LIVE_REFRESH_PRINCIPAL=` in an env file
    # leaves the setting unset. A blank `STUDIO_FALLBACK_MODEL=`,
    # `STUDIO_TITLE_FALLBACK_MODEL=` or `STUDIO_TITLE_MODEL=` turns that fallback
    # or the titles off.
    _blank_token_is_unset = field_validator(
        "studio_api_token",
        "live_refresh_principal",
        "studio_fallback_model",
        "studio_title_model",
        "studio_title_fallback_model",
        mode="before",
    )(blank_is_unset)

    @field_validator("orchestrator_thinking_level", "edit_thinking_level", mode="before")
    @classmethod
    def _normalise_thinking_level(cls, value: object, info: ValidationInfo) -> object:
        return normalise_thinking_level(cls, value, info)

    # A blank `DATABASE_URL=` / `SESSION_STORE_*=` in an env file leaves
    # the field unset, matching `_blank_token_is_unset` above.
    _blank_session_backend_field_is_unset = field_validator(
        "database_url",
        "session_store_instance_connection_name",
        "session_store_database",
        "session_store_runtime_db_user",
        mode="before",
    )(blank_is_unset)

    @field_validator("studio_cors_origins", mode="before")
    @classmethod
    def _split_list(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def _refuse_one_value_for_both_studio_credentials(self) -> Settings:
        if (
            self.live_refresh_principal is not None
            and self.live_refresh_principal == self.studio_api_token
        ):
            raise ValueError(
                "LIVE_REFRESH_PRINCIPAL and STUDIO_API_TOKEN hold the same value. The "
                "studio routes refuse the live-refresh principal (harness.studio.auth), so "
                "they would refuse every caller: set two different secrets."
            )
        return self

    @model_validator(mode="after")
    def _validate_session_store_backend(self) -> Settings:
        if (
            self.database_url is not None
            and self.session_store_instance_connection_name is not None
        ):
            raise ValueError(
                "DATABASE_URL and SESSION_STORE_INSTANCE_CONNECTION_NAME are both set. "
                "They select two different databases "
                "(harness.db.engine.build_database) -- unset one of them."
            )
        # All three fields select the connector path or none of them do. A
        # partial combination (e.g. the database and user set without the
        # connection name) would leave `build_database` with no database and
        # `create_app` refusing, so it is refused here, naming the missing field.
        connector_fields = (
            (
                "SESSION_STORE_INSTANCE_CONNECTION_NAME",
                self.session_store_instance_connection_name,
            ),
            ("SESSION_STORE_DATABASE", self.session_store_database),
            ("SESSION_STORE_RUNTIME_DB_USER", self.session_store_runtime_db_user),
        )
        present = [name for name, value in connector_fields if value is not None]
        missing = [name for name, value in connector_fields if value is None]
        if present and missing:
            raise ValueError(
                f"{' and '.join(present)} set without {' and '.join(missing)}. The Cloud "
                "SQL Connector path needs all three or none."
            )
        return self
