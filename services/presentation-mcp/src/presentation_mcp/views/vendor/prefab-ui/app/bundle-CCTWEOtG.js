var e={"prefab_ui/__init__.py":`"""Prefab — the generative UI framework that even humans can use.

A JSON component format that renders to real interactive frontends.
Transport-agnostic: works with MCP servers, REST APIs, or any backend
that can return JSON.

**Usage:**

\`\`\`python
from prefab_ui.components import Column, Heading, Text
from prefab_ui.response import UIResponse

def show_user(name: str) -> UIResponse:
    return UIResponse(
        state={"name": name},
        view=Column(Heading("{{ name }}")),
    )
\`\`\`

Submodules:

- \`prefab_ui.components\` — UI components (Button, Grid, Card, etc.)
- \`prefab_ui.actions\` — state actions (SetState, AppendState, etc.)
- \`prefab_ui.css\` — CSS helpers (Responsive, Hover, Md, etc.)
- \`prefab_ui.response\` — UIResponse
- \`prefab_ui.define\` — Define (reusable component definitions)
- \`prefab_ui.use\` — Use (component instantiation)
"""

from __future__ import annotations

import importlib.metadata

from prefab_ui.app import PrefabApp

__all__ = ["PrefabApp"]

try:
    __version__ = importlib.metadata.version("prefab-ui")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0-dev"
`,"prefab_ui/app.py":`"""Application declarations for Prefab.

\`PrefabApp\` describes what to render and which state and assets to load.
\`AppTool\` describes an operation an MCP host can expose on a running app.

**Usage:**

\`\`\`python
from prefab_ui.app import AppTool, PrefabApp
from prefab_ui.components import Column, Heading, DataTable

app = PrefabApp(
    view=Column(Heading("Dashboard"), DataTable(data=users)),
    state={"users": users},
)

html = app.html()      # complete self-contained page
csp = app.csp()        # CSP domains for sandboxed delivery
\`\`\`
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, Literal

import pydantic_core
from pydantic import BaseModel, Field, PrivateAttr, model_validator

from prefab_ui.app_tools import AppTool
from prefab_ui.renderer import (
    RendererMode,
    _get_origin,
    get_renderer_csp,
    get_renderer_head,
)
from prefab_ui.rx import _sanitize_floats
from prefab_ui.themes import Theme

__all__ = ["AppTool", "PrefabApp", "ResolvedTool"]

PROTOCOL_VERSION = "0.3"

# ── Tool Resolver ─────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class ResolvedTool:
    """Enriched result from a tool resolver.

    \`name\` is the backend address, including routing prefixes. \`local_name\`
    is the registered name before routing, used by callable-backed AppTool
    definitions. \`description\` and \`input_schema\` come from that registration.
    These metadata fields are optional for ordinary CallTool resolution.
    \`unwrap_result\` controls extraction of wrapped backend return values.
    """

    name: str
    unwrap_result: bool = False
    local_name: str | None = None
    description: str | None = None
    input_schema: dict[str, Any] | None = None


_tool_resolver: ContextVar[Callable[[Any], ResolvedTool] | None] = ContextVar(
    "_tool_resolver", default=None
)


def get_tool_resolver() -> Callable[[Any], ResolvedTool] | None:
    """Return the active tool resolver, or \`None\`."""
    return _tool_resolver.get()


_PAGE_TEMPLATE = """\\
<!doctype html>
<html lang="en">
<head>
  <title>{title}</title>
{head}
</head>
<body>
  <div id="root" style="max-width:64rem;margin:0 auto;padding:2rem"></div>
  <script id="prefab:initial-data" type="application/json">{data}<\/script>
</body>
</html>"""


def _serialize_state(state: dict[str, Any]) -> dict[str, Any]:
    """Serialize state for the wire protocol."""
    return {
        key: _sanitize_floats(pydantic_core.to_jsonable_python(value))
        for key, value in state.items()
    }


def _theme_from_dict(theme: dict[str, Any]) -> Theme:
    mode = theme.get("mode")
    data: dict[str, Any] = {
        "light_css": theme["light"] if "light" in theme else theme.get("light_css", ""),
        "dark_css": theme["dark"] if "dark" in theme else theme.get("dark_css"),
        "css": theme.get("css", ""),
        "mode": _normalize_mode(mode),
    }
    return Theme.model_validate(data)


def _normalize_mode(value: Any) -> Literal["light", "dark"] | None:
    return value if value in ("light", "dark") else None


def _theme_css(theme: Theme | dict[str, Any] | None) -> str | None:
    if theme is None:
        return None
    return (
        _theme_from_dict(theme).to_css() if isinstance(theme, dict) else theme.to_css()
    )


def _theme_mode(
    theme: Theme | dict[str, Any] | None,
) -> Literal["light", "dark"] | None:
    if theme is None:
        return None
    return _theme_from_dict(theme).mode if isinstance(theme, dict) else theme.mode


class PrefabApp(BaseModel):
    """A complete Prefab application.

    Describes the view, initial state, reusable component definitions,
    and external assets.  Use \`html()\` to produce a self-contained
    HTML page, or \`to_json()\` for the wire-format envelope.

    Can be used as a context manager to build the component tree inline:

    \`\`\`python
    with PrefabApp(state={"count": 0}, css_class="p-6") as app:
        Heading("Dashboard")
        Slider(value=50, name="count")
    \`\`\`
    """

    title: str = Field(default="Prefab", description="HTML page title")
    view: Any | None = Field(default=None, description="Component tree to render")
    css_class: str | None = Field(
        default=None,
        description="Extra CSS/Tailwind classes merged onto the pf-app-root wrapper Div",
    )
    state: dict[str, Any] | None = Field(
        default=None,
        description="Initial client-side state",
    )
    app_tools: list[AppTool] | None = Field(
        default=None,
        description="App-provided tools exposed to an MCP Apps host",
    )
    defs: list[Any] | None = Field(
        default=None,
        description="Reusable component definitions (Define instances)",
    )
    stylesheets: list[str] | None = Field(
        default=None,
        description="External CSS URLs to load as <link> stylesheets",
    )
    css: list[str] | None = Field(
        default=None,
        description="Inline CSS strings to inject as <style> blocks",
    )
    mode: Literal["light", "dark"] | None = Field(
        default=None,
        description="Force light or dark mode in the renderer",
    )
    scripts: list[str] | None = Field(
        default=None,
        description="External JS URLs to load in <head>",
    )
    theme: Theme | None = Field(
        default=None,
        description="Theme object with CSS variable overrides",
    )
    connect_domains: list[str] | None = Field(
        default=None,
        description="Domains to allow in CSP connect-src (for Fetch actions)",
    )
    js_pipes: dict[str, str] | None = Field(
        default=None,
        description="Custom JS pipe functions: name → function expression",
    )
    js_actions: dict[str, str] | None = Field(
        default=None,
        description="Custom JS action handlers: name → function expression",
    )
    on_mount: Any | None = Field(
        default=None,
        description="Action(s) to execute when the app mounts",
    )
    key_bindings: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Keyboard shortcuts mapping key names to actions. "
            "Keys are DOM KeyboardEvent.key values, optionally prefixed "
            "with modifiers: Shift+, Ctrl+, Alt+, Meta+. "
            "Values are actions or lists of actions."
        ),
    )

    _context_root: Any = PrivateAttr(default=None)

    model_config = {"arbitrary_types_allowed": True}

    def __enter__(self) -> PrefabApp:
        if self.view is not None:
            raise RuntimeError(
                "Cannot use PrefabApp as a context manager when view= "
                "is already set. Use either \`with PrefabApp():\` or "
                "\`PrefabApp(view=...)\`, not both."
            )
        from prefab_ui.components.div import Div

        root = Div(defer=True)  # type: ignore[call-arg]
        self._context_root = root
        root.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._context_root is not None:
            self._context_root.__exit__(*args)
            self.view = self._context_root
            self._context_root = None

    @model_validator(mode="after")
    def _validate_state(self) -> PrefabApp:
        names = [tool.name for tool in self.app_tools or [] if tool.name is not None]
        if len(names) != len(set(names)):
            raise ValueError("App tool names must be unique")
        if self.state is not None:
            for key in self.state:
                if key.startswith("$"):
                    raise ValueError(f"State key {key!r} uses reserved prefix '$'")
        return self

    @classmethod
    def from_json(
        cls,
        wire: dict[str, Any],
        *,
        view: Any | None = None,
        state: dict[str, Any] | None = None,
        defs: list[Any] | dict[str, Any] | None = None,
        theme: Theme | dict[str, Any] | None = None,
        css: list[str] | None = None,
        stylesheets: list[str] | None = None,
        mode: Literal["light", "dark"] | None = None,
    ) -> PrefabApp:
        """Create a PrefabApp from a wire protocol dict.

        Explicit keyword arguments override values from the wire:

        \`\`\`python
        wire = await sandbox.run(code)
        app = PrefabApp.from_json(wire, state={"extra": "value"})
        \`\`\`
        """
        return cls.model_construct(
            app_tools=[AppTool.model_validate(tool) for tool in wire.get("tools", [])],
            view=view if view is not None else wire.get("view"),
            state=state if state is not None else wire.get("state"),
            defs=defs if defs is not None else wire.get("defs"),
            theme=theme if theme is not None else wire.get("theme"),
            css=css if css is not None else wire.get("css"),
            stylesheets=(
                stylesheets if stylesheets is not None else wire.get("stylesheets")
            ),
            mode=mode if mode is not None else _normalize_mode(wire.get("mode")),
        )

    def _wrap_view(self) -> dict[str, Any] | None:
        """Wrap the view in a \`Div\` with \`pf-app-root\` and serialize.

        Every PrefabApp view is wrapped in a root \`<div>\` that carries
        the \`pf-app-root\` CSS class plus any user-supplied \`css_class\`.
        Themes target \`.pf-app-root\` for default padding, background,
        and other app-level styling.

        If the view is already the bare \`Div\` created by \`__enter__\`,
        the class is stamped directly onto it (no extra nesting).
        Otherwise a new \`Div\` wrapper is created around the view.
        """
        if self.view is None:
            return None

        from prefab_ui.components.div import Div

        cls = f"pf-app-root {self.css_class}" if self.css_class else "pf-app-root"

        if isinstance(self.view, dict):
            # Pre-serialized dict — wrap in a serialized Div
            wrapper = Div(css_class=cls, on_mount=self.on_mount)
            wrapper_json = wrapper.to_json()
            wrapper_json["children"] = [self.view]
            return wrapper_json

        if (
            isinstance(self.view, Div)
            and not self.view.css_class
            and not self.view.style
        ):
            # Bare Div from context manager — stamp the class directly
            self.view.css_class = cls
            if self.on_mount is not None:
                self.view.on_mount = self.on_mount
            return self.view.to_json()

        # Wrap the user's view in a new Div
        return Div(
            children=[self.view], css_class=cls, on_mount=self.on_mount
        ).to_json()

    def to_json(
        self,
        *,
        tool_resolver: Callable[[Any], ResolvedTool] | None = None,
    ) -> dict[str, Any]:
        """Produce the Prefab wire format.

        Returns a dict with \`$prefab\`, \`view\`, \`defs\`, \`state\`, and \`tools\`
        as top-level keys (omitting any that are None).

        The view is always wrapped in a root \`Div\` carrying the
        \`pf-app-root\` CSS class.  This div is the theme's styling
        target — it provides default padding and can be customized via
        \`PrefabApp(css_class="...")\`:

        \`\`\`python
        # Center a narrow app
        PrefabApp(view=my_view, css_class="max-w-2xl mx-auto")
        \`\`\`

        Args:
            tool_resolver: Resolves callable tool references to
                \`ResolvedTool\` instances during serialization. Scoped to
                this call — safe for concurrent use with different resolvers.
        """
        token = _tool_resolver.set(tool_resolver) if tool_resolver is not None else None
        try:
            result: dict[str, Any] = {
                "$prefab": {"version": PROTOCOL_VERSION},
            }

            wrapped = self._wrap_view()
            if wrapped is not None:
                result["view"] = wrapped

            if self.defs:
                if isinstance(self.defs, dict):
                    result["defs"] = self.defs
                else:
                    result["defs"] = {d.name: d.to_json() for d in self.defs}

            if self.state is not None:
                result["state"] = _serialize_state(self.state)

            if self.app_tools:
                result["tools"] = [
                    tool.model_dump(by_alias=True, exclude_none=True)
                    for tool in self.app_tools
                ]
                names = [tool["name"] for tool in result["tools"]]
                if len(names) != len(set(names)):
                    raise ValueError("App tool names must be unique after resolution")

            css_parts: list[str] = []
            if self.theme is not None:
                if isinstance(self.theme, dict):
                    # Pre-compiled dict — emit mode separately, rest as css
                    theme_obj = _theme_from_dict(self.theme)
                    css_parts.append(theme_obj.to_css())
                    if theme_obj.mode is not None:
                        result["mode"] = theme_obj.mode
                else:
                    css_parts.append(self.theme.to_css())
                    if self.theme.mode is not None:
                        result["mode"] = self.theme.mode

            if self.css:
                css_parts.extend(self.css)

            css_parts = [s for s in css_parts if s.strip()]
            if css_parts:
                result["css"] = css_parts

            if self.mode is not None:
                result["mode"] = self.mode

            if self.stylesheets:
                result["stylesheets"] = list(self.stylesheets)

            if self.key_bindings:
                from prefab_ui.actions import Action

                serialized: dict[str, Any] = {}
                for key, action in self.key_bindings.items():
                    if isinstance(action, list):
                        serialized[key] = [
                            a.model_dump(by_alias=True, exclude_none=True)
                            if isinstance(a, Action)
                            else a
                            for a in action
                        ]
                    elif isinstance(action, Action):
                        serialized[key] = action.model_dump(
                            by_alias=True, exclude_none=True
                        )
                    else:
                        serialized[key] = action
                result["keyBindings"] = serialized

            return result
        finally:
            if token is not None:
                _tool_resolver.reset(token)

    def html(
        self,
        *,
        renderer_mode: RendererMode | None = None,
        cdn_version: str | None = None,
        pretty: bool = False,
        tool_resolver: Callable[[Any], ResolvedTool] | None = None,
    ) -> str:
        """Produce a complete, self-contained HTML page.

        The page includes the Prefab renderer (JS/CSS), any user-specified
        stylesheets and scripts, and the application data baked in as a
        JSON \`<script>\` tag.

        \`renderer_mode\` controls how the renderer is delivered: \`"cdn"\`
        (lightweight stub loading JS from jsDelivr, pinned to the installed
        version) or \`"bundled"\` (all JS/CSS inlined, no network needed).
        When \`None\`, the mode is resolved automatically.

        \`cdn_version\` overrides the version pinned in CDN URLs. Ignored
        in bundled mode.
        """
        head_parts = [get_renderer_head(mode=renderer_mode, cdn_version=cdn_version)]

        theme_css = _theme_css(self.theme)
        if theme_css:
            head_parts.append(f"  <style>{theme_css}</style>")

        mode_val = self.mode if self.mode is not None else _theme_mode(self.theme)
        if mode_val:
            head_parts.append(
                f'  <script>document.documentElement.classList.toggle("dark",{json.dumps(mode_val == "dark")});<\/script>'
            )

        if self.css:
            for entry in self.css:
                head_parts.append(f"  <style>{entry}</style>")

        if self.stylesheets:
            for url in self.stylesheets:
                head_parts.append(f'  <link rel="stylesheet" href="{url}">')

        if self.scripts:
            for url in self.scripts:
                head_parts.append(f'  <script src="{url}"><\/script>')

        if self.js_pipes or self.js_actions:
            handler_parts = []
            if self.js_pipes:
                pipe_entries = ",\\n    ".join(
                    f"{name}: {body}" for name, body in self.js_pipes.items()
                )
                handler_parts.append(f"  pipes: {{\\n    {pipe_entries}\\n  }}")
            if self.js_actions:
                action_entries = ",\\n    ".join(
                    f"{name}: {body}" for name, body in self.js_actions.items()
                )
                handler_parts.append(f"  actions: {{\\n    {action_entries}\\n  }}")
            obj = ",\\n".join(handler_parts)
            head_parts.append(
                f"  <script>\\nwindow.__prefab_handlers = {{\\n{obj}\\n}};\\n  <\/script>"
            )

        # Strip css/stylesheets/mode from embedded JSON — they're already in <head>
        wire = self.to_json(tool_resolver=tool_resolver)
        wire.pop("css", None)
        wire.pop("stylesheets", None)
        wire.pop("mode", None)

        if pretty:
            data_json = json.dumps(wire, indent=2)
        else:
            data_json = json.dumps(wire, separators=(",", ":"))
        # Escape </ to prevent premature closing of the script tag
        safe_json = data_json.replace("</", r"<\\/")

        return _PAGE_TEMPLATE.format(
            title=self.title,
            head="\\n".join(head_parts),
            data=safe_json,
        )

    def csp(
        self,
        *,
        renderer_mode: RendererMode | None = None,
    ) -> dict[str, list[str]]:
        """Compute CSP domains from the app's asset configuration.

        Merges the renderer's base CSP with origins extracted from
        \`stylesheets\`, \`scripts\`, and \`connect_domains\`.

        \`renderer_mode\` should match the mode passed to \`html()\` so
        the CSP allows the same resources the page actually loads.
        """
        result = get_renderer_csp(mode=renderer_mode)

        if self.connect_domains:
            result["connect_domains"] = list(self.connect_domains)

        if self.stylesheets:
            origins = sorted({_get_origin(url) for url in self.stylesheets})
            result["style_domains"] = origins

        if self.scripts:
            origins = sorted({_get_origin(url) for url in self.scripts})
            result["script_domains"] = origins

        return result
`,"prefab_ui/app_tools.py":`"""Declarative tools provided by a running Prefab browser app."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SerializeAsAny,
    TypeAdapter,
    field_validator,
    model_serializer,
)

from prefab_ui.actions.app_tool import InvokeAppTool
from prefab_ui.actions.base import Action
from prefab_ui.rx import _coerce_rx

if TYPE_CHECKING:
    from prefab_ui.app import ResolvedTool

ToolName = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_.-]+$")
]
_name_adapter = TypeAdapter(ToolName)
Actions = (
    dict[str, Any]
    | SerializeAsAny[Action]
    | list[dict[str, Any] | SerializeAsAny[Action]]
)


def _exposed_schema(schema: dict[str, Any], bind: dict[str, Any]) -> dict[str, Any]:
    """Project top-level backend parameters without changing shared schema data."""
    schema = deepcopy(schema)
    if schema.get("type") != "object":
        raise ValueError("App tool input_schema must describe an object")
    if not bind:
        return schema
    # Nested parameter schemas (including $defs/$ref) pass through unchanged.
    # Cross-parameter constraints cannot be projected by deleting properties.
    unsupported = {
        "$ref",
        "allOf",
        "anyOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "dependentRequired",
        "dependentSchemas",
        "dependencies",
        "minProperties",
        "maxProperties",
        "patternProperties",
        "propertyNames",
    }.intersection(schema)
    if unsupported:
        raise ValueError(
            "Cannot infer bound app tool inputs with top-level constraints "
            f"{sorted(unsupported)}; use a named AppTool with explicit schema/actions"
        )
    properties = schema.get("properties", {})
    unknown = bind.keys() - properties.keys()
    if unknown:
        raise ValueError(f"Unknown bound backend parameters: {sorted(unknown)}")
    schema["properties"] = {k: v for k, v in properties.items() if k not in bind}
    if "required" in schema:
        schema["required"] = [k for k in schema["required"] if k not in bind]
    # Even schemas accepting additional properties cannot accept bound inputs.
    # This also makes that restriction visible to hosts validating tool inputs.
    if schema.get("additionalProperties") is not False:
        schema["not"] = {"anyOf": [{"required": [key]} for key in bind]}
    return schema


class AppTool(BaseModel):
    """Define an app interaction callable by both the model and UI actions.

    Args:
        tool: Registered backend function, or a name for browser-only actions.
        name: Override the registered tool's local name.
        description: Override the description provided by the tool resolver.
        input_schema: Pydantic model or JSON Schema; inferred for backend tools.
        bind: Backend parameters supplied from live app state, hidden from callers.
        actions: Browser-only action or action list, with arguments in \`EVENT\`.
        on_success: Actions applying the backend response, available in \`RESULT\`.
        on_error: Actions handling a backend failure, available in \`ERROR\`.
        result: Explicit result object, evaluated after response actions finish.

    **Example:**

    \`\`\`python
    increment = AppTool("increment",
        actions=SetState("count", STATE.count + 1),
        result={"count": STATE.count})
    button = Button("Increment", on_click=increment.invoke())
    app = PrefabApp(view=button, state={"count": 0}, app_tools=[increment])
    \`\`\`

    Callable references resolve during \`PrefabApp.to_json(tool_resolver=...)\`.
    Construction never registers or executes a Python function. Only JSON
    Schema constraints run in the browser, not Python validators. Actions are
    sequential but not transactional: failures do not roll back earlier writes.
    """

    model_config = {"populate_by_name": True, "extra": "forbid"}

    name: ToolName | None = None
    description: str | None = None
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        alias="inputSchema",
    )
    bind: dict[str, Any] = Field(default_factory=dict)
    actions: Actions = Field(default_factory=list)
    on_success: Actions | None = Field(default=None, alias="onSuccess")
    on_error: Actions | None = Field(default=None, alias="onError")
    result: dict[str, Any]
    _tool_ref: Callable[..., Any] | None = PrivateAttr(default=None)

    def __init__(self, tool: str | Callable[..., Any] | None = None, **kwargs: Any):
        if isinstance(tool, str):
            if "name" in kwargs:
                raise ValueError("Supply a browser tool name only once")
            kwargs["name"] = tool
        elif tool is not None and not callable(tool):
            raise TypeError("AppTool expects a registered callable or tool name")
        super().__init__(**kwargs)
        if callable(tool):
            if "actions" in self.model_fields_set:
                raise ValueError("Callable AppTool generates its own actions")
            self._tool_ref = tool
        else:
            if self.name is None:
                raise ValueError("Browser AppTool requires a name")
            if self.on_success is not None or self.on_error is not None:
                raise ValueError("Put browser-only callbacks on the individual actions")

    def invoke(self, **arguments: Any) -> InvokeAppTool:
        """Build a local action invoking this definition with the given arguments.

        Include the definition in \`PrefabApp.app_tools\`. Arguments may use
        reactive expressions; they are evaluated when the UI interaction occurs.
        """
        return InvokeAppTool(self, arguments=arguments)

    def _resolve(self) -> ResolvedTool:
        from prefab_ui.app import get_tool_resolver

        resolver = get_tool_resolver()
        if resolver is None:
            raise ValueError(
                "Callable AppTool requires a tool_resolver during serialization"
            )
        return resolver(self._tool_ref)

    def _resolve_name(self) -> str:
        name = self.name
        if name is None and self._tool_ref is not None:
            name = self._resolve().local_name
        if name is None:
            raise ValueError(
                "AppTool resolver must supply local_name, or specify name="
            )
        return _name_adapter.validate_python(name)

    @field_validator("input_schema", mode="before")
    @classmethod
    def _input_schema(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, type) and issubclass(value, BaseModel):
            value = value.model_json_schema()
        if not isinstance(value, dict) or value.get("type") != "object":
            raise ValueError("input_schema must describe an object")
        return value

    @model_serializer(mode="wrap")
    def _serialize(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        on_success = data.pop("onSuccess", data.pop("on_success", None))
        on_error = data.pop("onError", data.pop("on_error", None))
        if self._tool_ref is not None:
            resolved = self._resolve()
            name = self.name if self.name is not None else resolved.local_name
            if name is None:
                raise ValueError(
                    "AppTool resolver must supply local_name, or specify name="
                )
            data["name"] = _name_adapter.validate_python(name)
            if (
                "description" not in self.model_fields_set
                and resolved.description is not None
            ):
                data["description"] = resolved.description
            schema = (
                self.input_schema
                if "input_schema" in self.model_fields_set
                else resolved.input_schema
            )
            if schema is None:
                raise ValueError(
                    "AppTool resolver must supply input_schema, or specify input_schema="
                )
            key = "inputSchema" if "inputSchema" in data else "input_schema"
            data[key] = _exposed_schema(schema, self.bind)
            # Forward the argument object itself: omitted optional parameters
            # stay absent, allowing the backend's defaults to take effect.
            action: dict[str, Any] = {
                "action": "toolCall",
                "tool": resolved.name,
                "arguments": "{{ $event }}",
            }
            if resolved.unwrap_result:
                action["unwrapResult"] = True
            if on_success is not None:
                action["onSuccess"] = on_success
            if on_error is not None:
                action["onError"] = on_error
            data["actions"] = action
        if not self.bind:
            data.pop("bind", None)
        return _coerce_rx(data)  # type: ignore[return-value]  # ty:ignore[invalid-return-type]
`,"prefab_ui/css.py":`"""CSS utilities for Tailwind class composition.

Helpers for building css_class values without repeating variant prefixes.

Pseudo-state helpers prefix each space-separated class:

\`\`\`python
from prefab_ui.css import Hover, FocusVisible

css_class=["p-4 border-0", Hover("bg-blue-500 scale-105")]
# → "p-4 border-0 hover:bg-blue-500 hover:scale-105"

css_class=["ring-0 border-0", FocusVisible("border-b border-border")]
# → "ring-0 border-0 focus-visible:border-b focus-visible:border-border"
\`\`\`

Responsive maps Tailwind breakpoints to values:

\`\`\`python
from prefab_ui.css import Responsive

Grid(columns=Responsive(default=1, md=2, lg=3))
Button("Go", css_class=Responsive(default="w-full", md="w-auto"))
\`\`\`
"""

from __future__ import annotations

from typing import Any

# ── Responsive ─────────────────────────────────────────────────────────

_BREAKPOINTS = ("default", "sm", "md", "lg", "xl", "2xl")

_BreakpointFormatter = Any  # Callable[[Any], str] — avoid import complexity


class Responsive:
    """Breakpoint-aware values for responsive layouts.

    Maps Tailwind breakpoints to values. At compile time, each entry is
    prefixed with its breakpoint (\`default\` emits unprefixed classes).

    **Usage:**

    \`\`\`python
    Grid(columns=Responsive(default=1, md=2, lg=3))
    Row(gap=Responsive(default=2, md=4))
    Button("Go", css_class=Responsive(default="w-full", md="w-auto"))
    \`\`\`
    """

    __slots__ = ("_values",)

    def __init__(self, **kwargs: Any) -> None:
        invalid = set(kwargs) - set(_BREAKPOINTS)
        if invalid:
            raise ValueError(
                f"Invalid breakpoint(s): {', '.join(sorted(invalid))}. "
                f"Valid breakpoints: {', '.join(_BREAKPOINTS)}"
            )
        if not kwargs:
            raise ValueError("Responsive() requires at least one breakpoint value")
        self._values: dict[str, Any] = kwargs

    def __repr__(self) -> str:
        inner = ", ".join(f"{k}={v!r}" for k, v in self._values.items())
        return f"Responsive({inner})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Responsive):
            return self._values == other._values
        return NotImplemented

    @property
    def values(self) -> dict[str, Any]:
        return dict(self._values)

    def compile_css(self, formatter: _BreakpointFormatter) -> str:
        """Compile to a space-separated Tailwind class string.

        The *formatter* is called once per breakpoint entry and should
        return one or more CSS utility classes for the given value.
        """
        parts: list[str] = []
        for bp in _BREAKPOINTS:
            if bp not in self._values:
                continue
            classes = formatter(self._values[bp])
            if not classes:
                continue
            if bp == "default":
                parts.append(classes)
            else:
                for cls in classes.split():
                    parts.append(f"{bp}:{cls}")
        return " ".join(parts)


# ── Variant helpers ───────────────────────────────────────────────────


def _prefixed(prefix: str, classes: str) -> str:
    """Prefix each space-separated class with a Tailwind variant."""
    return " ".join(f"{prefix}:{cls}" for cls in classes.split())


def Hover(classes: str) -> str:
    """Prefix classes with \`hover:\`.

    **Example:**

    \`\`\`python
    css_class=["p-4", Hover("bg-blue-500 scale-105")]
    # → "p-4 hover:bg-blue-500 hover:scale-105"
    \`\`\`
    """
    return _prefixed("hover", classes)


def Focus(classes: str) -> str:
    """Prefix classes with \`focus:\`."""
    return _prefixed("focus", classes)


def FocusVisible(classes: str) -> str:
    """Prefix classes with \`focus-visible:\`."""
    return _prefixed("focus-visible", classes)


def FocusWithin(classes: str) -> str:
    """Prefix classes with \`focus-within:\`."""
    return _prefixed("focus-within", classes)


def Active(classes: str) -> str:
    """Prefix classes with \`active:\`."""
    return _prefixed("active", classes)


def Disabled(classes: str) -> str:
    """Prefix classes with \`disabled:\`."""
    return _prefixed("disabled", classes)


# ── Breakpoint helpers ────────────────────────────────────────────────


def Sm(classes: str) -> str:
    """Prefix classes with \`sm:\` (≥640px)."""
    return _prefixed("sm", classes)


def Md(classes: str) -> str:
    """Prefix classes with \`md:\` (≥768px)."""
    return _prefixed("md", classes)


def Lg(classes: str) -> str:
    """Prefix classes with \`lg:\` (≥1024px)."""
    return _prefixed("lg", classes)


def Xl(classes: str) -> str:
    """Prefix classes with \`xl:\` (≥1280px)."""
    return _prefixed("xl", classes)


def Xxl(classes: str) -> str:
    """Prefix classes with \`2xl:\` (≥1536px)."""
    return _prefixed("2xl", classes)
`,"prefab_ui/define.py":`"""Define — named reusable component templates.

A \`Define\` captures a component subtree as a named template that can be
referenced with \`Use\`. Definitions live outside the
component tree and are passed to \`PrefabApp\`
via the \`defs\` parameter.

**Example:**

\`\`\`python
from prefab_ui.define import Define
from prefab_ui.use import Use
from prefab_ui.app import PrefabApp
from prefab_ui.components import Card, Column, Heading, Badge

with Define("user-card") as user_card:
    with Card():
        Heading("{{ name }}")
        Badge("{{ role }}")

with Column() as layout:
    Use("user-card", name="Alice", role="Engineer")
    Use("user-card", name="Bob", role="Designer")

PrefabApp(view=layout, defs=[user_card])
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent


class Define(ContainerComponent):
    """Create a named, reusable component template.

    Define captures children via the context manager but does **not**
    attach itself to any parent container. Pass Define instances to
    \`PrefabApp(defs=[...])\` to include them in the wire format.

    Args:
        name: Template name, referenced by \`Use\`.
    """

    type: Literal["Define"] = "Define"
    name: str = Field(description="Template name for $ref lookup")

    def model_post_init(self, __context: Any) -> None:
        # Skip auto-append — Define lives outside the component tree.
        pass

    def __init__(self, name: str, /, **kwargs: Any) -> None:
        kwargs["name"] = name
        super().__init__(**kwargs)

    def to_json(self) -> dict[str, Any]:
        """Return the template body, not a Define wrapper.

        Single child returns that child's JSON directly. Multiple
        children are wrapped in an implicit Column.
        """
        if len(self.children) == 1:
            return self.children[0].to_json()
        return {
            "type": "Column",
            "children": [c.to_json() for c in self.children],
        }
`,"prefab_ui/generative.py":`"""Generative UI — component introspection, sandbox execution, and guides.

Prefab-side business logic for generative UI features. This module
provides the functions and descriptions that MCP servers (like FastMCP's
\`GenerativeUI\` provider) wrap as tools and resources.

**Component introspection:**

\`\`\`python
from prefab_ui.generative import search_components

# Compact catalog
print(search_components())

# Detailed view for specific components
print(search_components("Chart", detail=True))
\`\`\`

**Sandbox execution:**

\`\`\`python
from prefab_ui.generative import execute
app = await execute('from prefab_ui.components import Text; Text("hi")')
\`\`\`

**Coding guides:**

\`\`\`python
from prefab_ui.generative import get_guide
print(get_guide("writing-prefab-python"))
\`\`\`
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from prefab_ui.app import PrefabApp
from prefab_ui.components.base import Component, ContainerComponent, StatefulMixin

RESOURCE_URI = "ui://prefab/generative.html"
MIME_TYPE = "text/html;profile=mcp-app"

_SKILLS_DIR = Path(__file__).parent / "skills"
if not _SKILLS_DIR.is_dir():
    _SKILLS_DIR = Path(__file__).parent.parent.parent / "skills"


__all__ = [
    "MIME_TYPE",
    "RESOURCE_URI",
    "describe_component",
    "execute",
    "get_all_components",
    "get_guide",
    "list_guides",
    "search_components",
]


# ---------------------------------------------------------------------------
# Component introspection
# ---------------------------------------------------------------------------


def get_all_components() -> dict[str, type[Component]]:
    """Discover all Prefab component classes from the public API."""
    import prefab_ui.components
    import prefab_ui.components.charts

    result: dict[str, type[Component]] = {}
    for module in (prefab_ui.components, prefab_ui.components.charts):
        names = getattr(module, "__all__", None) or [
            n for n in dir(module) if not n.startswith("_")
        ]
        for name in names:
            obj = getattr(module, name)
            if (
                isinstance(obj, type)
                and issubclass(obj, Component)
                and obj is not Component
            ):
                result[name] = obj
    return result


def _import_path(name: str, cls: type[Component]) -> str:
    """Resolve the shortest public import path for a component."""
    import prefab_ui.components
    import prefab_ui.components.charts

    for module in (prefab_ui.components, prefab_ui.components.charts):
        if getattr(module, name, None) is cls:
            return f"from {module.__name__} import {name}"
    return f"from {cls.__module__} import {name}"


def _first_doc_line(cls: type[Component]) -> str:
    """Extract the first line of a component's docstring."""
    doc = inspect.getdoc(cls)
    return (doc or "").split("\\n")[0].rstrip(".")


def _summarize_component(name: str, cls: type[Component]) -> str:
    """Compact summary: Name (tags) — description."""
    tags: list[str] = []
    if issubclass(cls, ContainerComponent):
        tags.append("container")
    if issubclass(cls, StatefulMixin):
        tags.append("stateful")
    tag_str = f" ({', '.join(tags)})" if tags else ""

    first_line = _first_doc_line(cls)
    desc = f" — {first_line}." if first_line else ""

    return f"{name}{tag_str}{desc}"


def describe_component(name: str, cls: type[Component]) -> str:
    """Full component description: tags and docstring."""
    parts = [name]

    tags: list[str] = []
    if issubclass(cls, ContainerComponent):
        tags.append("container")
    if issubclass(cls, StatefulMixin):
        tags.append("stateful")
    if tags:
        parts[0] += f" ({', '.join(tags)})"

    doc = inspect.getdoc(cls)
    if doc:
        parts.append(f"  {doc}")

    return "\\n".join(parts)


def _group_by_module(
    components: dict[str, type[Component]],
) -> dict[str, dict[str, type[Component]]]:
    """Group components by their import module."""
    groups: dict[str, dict[str, type[Component]]] = {}
    for name, cls in sorted(components.items()):
        path = _import_path(name, cls)
        module = path.split(" import ")[0].replace("from ", "")
        groups.setdefault(module, {})[name] = cls
    return groups


def _module_heading(module: str) -> str:
    """Convert a module path to a section heading."""
    return module.split(".")[-1].title()


_AUTO_DETAIL_THRESHOLD = 5
_DEFAULT_DETAIL_LIMIT = 8


def search_components(
    query: str = "",
    *,
    detail: bool | None = None,
    limit: int | None = None,
    components: dict[str, type[Component]] | None = None,
) -> str:
    """Search the Prefab component library.

    Use this tool to look up exact argument names, accepted values,
    and usage examples before writing component code. The skill
    covers patterns and layout; this tool has the API details.

    The query matches component names and descriptions.
    Space-separated terms match independently, so
    \`"Card Badge Metric"\` returns all three.

    When a query matches a small number of components, full details
    (docstrings, args, examples) are shown automatically. For broad
    searches, a compact listing is returned instead. Use \`detail\` to
    override this behavior.

    Args:
        query: Filter by component name or description.
            Space-separated terms are OR-matched.
        detail: Show full docstrings and args. Defaults to automatic
            (detailed for ≤5 matches, compact otherwise).
        limit: Max components to return in detail mode (default 8).
            No limit in compact mode.
    """
    if components is None:
        components = get_all_components()

    terms = query.lower().split()
    matches = {
        name: cls
        for name, cls in components.items()
        if not terms
        or any(t in name.lower() or t in _first_doc_line(cls).lower() for t in terms)
    }
    if not matches:
        return f"No components matching '{query}'. Try a broader search."

    # Resolve detail mode: auto-escalate for small result sets.
    use_detail = (
        detail if detail is not None else len(matches) <= _AUTO_DETAIL_THRESHOLD
    )

    # Apply limit in detail mode.
    if use_detail and limit is None:
        limit = _DEFAULT_DETAIL_LIMIT
    total = len(matches)
    if limit is not None and len(matches) > limit:
        matches = dict(sorted(matches.items())[:limit])

    header = (
        f"{total} components" if not terms else f"{total} components matching '{query}'"
    )
    if limit is not None and total > limit:
        header += f" (showing {limit})"

    groups = _group_by_module(matches)
    sections: list[str] = [header + ":"]

    for module, group in groups.items():
        heading = _module_heading(module)
        sections.append(f"\\n## {heading}")
        sections.append(f"Import: \`from {module} import <name>\`")

        if use_detail:
            entries = [describe_component(name, cls) for name, cls in group.items()]
            sections.append("\\n" + "\\n\\n".join(entries))
        else:
            lines = [_summarize_component(name, cls) for name, cls in group.items()]
            sections.append("\\n".join(lines))

    return "\\n".join(sections)


# ---------------------------------------------------------------------------
# Coding guides
# ---------------------------------------------------------------------------


def list_guides() -> list[str]:
    """Return available guide names.

    Guides are Prefab coding references that explain how to write
    effective Prefab code — the Python DSL, wire protocol, expressions,
    actions, and more.
    """
    if not _SKILLS_DIR.is_dir():
        return []
    return sorted(d.name for d in _SKILLS_DIR.iterdir() if (d / "SKILL.md").is_file())


def get_guide(name: str) -> str:
    """Load a Prefab coding guide by name.

    Returns the raw guide content (markdown with frontmatter) as a
    single string, with any reference files appended.
    Use \`list_guides()\` to see available names.
    """
    skill_dir = _SKILLS_DIR / name
    skill_file = skill_dir / "SKILL.md"
    if not skill_file.is_file():
        available = list_guides()
        raise ValueError(
            f"Guide {name!r} not found. Available: {', '.join(available) or '(none)'}"
        )

    parts = [skill_file.read_text(encoding="utf-8")]

    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        for ref_file in sorted(refs_dir.glob("*.md")):
            parts.append(ref_file.read_text(encoding="utf-8"))

    return "\\n\\n".join(parts)


# ---------------------------------------------------------------------------
# Sandbox execution
# ---------------------------------------------------------------------------


async def execute(
    code: str,
    *,
    data: dict[str, Any] | None = None,
    sandbox: Any | None = None,
) -> PrefabApp:
    """Execute Prefab Python code in a sandbox and render the result.

    The code runs in a Pyodide WASM sandbox with full Python support.
    Import everything you use. Use the \`components\` tool to look up
    available components and their import paths.

    Always use PrefabApp as the outermost context manager — this enables
    streaming so the UI renders progressively as code is written:

    \`\`\`python
    from prefab_ui.components import Column, Heading, Text, Row, Badge
    from prefab_ui.app import PrefabApp

    with PrefabApp() as app:
        with Column(gap=4):
            Heading("Dashboard")
            with Row(gap=2):
                Text("Revenue: $1.2M")
                Badge("On Track", variant="success")
    \`\`\`

    For interactive UIs, pass initial state as a dict and use \`.rx\`
    on stateful components for reactive bindings:

    \`\`\`python
    from prefab_ui.components import Column, Slider, Text
    from prefab_ui.app import PrefabApp

    with PrefabApp(state={"threshold": 50}) as app:
        with Column(gap=4):
            slider = Slider(value=50, min=0, max=100, name="threshold")
            Text(f"Threshold: {slider.rx}%")
    \`\`\`

    \`slider.rx\` produces \`{{ threshold }}\`, a template expression
    that resolves against client-side state. Use \`Rx("key")\` directly,
    or apply pipe filters: \`Rx("balance").currency()\` produces
    \`{{ balance | currency }}\`.

    Available pipes: upper, lower, currency, length, json, round(n),
    default(val), truncate(n).

    Charts live in \`prefab_ui.components.charts\`:

    \`\`\`python
    from prefab_ui.components.charts import BarChart, ChartSeries

    BarChart(
        data=[{"month": "Jan", "rev": 100}, {"month": "Feb", "rev": 200}],
        series=[ChartSeries(data_key="rev", label="Revenue")],
        x_axis="month",
    )
    \`\`\`

    Values passed via \`data\` are available as global variables in the
    code. Python features like loops, f-strings, and comprehensions all
    work.

    **Layout patterns:**

    - Card sub-components (CardHeader, CardContent, CardFooter) have
      built-in padding. Don't add extra padding to them. For a simple
      card without sub-components, use \`Card(css_class="p-6")\`.
    - Use \`Grid(columns=N, gap=4)\` for equal-width cards or panels.
      Grid handles sizing automatically — no flex classes needed.
      For unequal widths, pass a list: \`Grid(columns=[2, 1], gap=4)\`
      gives a 2:1 ratio.
    - Row is for inline elements (badges, icons + text, buttons).
      Prefer Grid when children should have equal or proportional
      widths. Row does not wrap by default.
    - Column and Row accept \`gap\` (Tailwind scale: 1-12),
      \`align\` (cross-axis), and \`justify\` (main-axis) as native
      props — prefer these over raw css_class for spacing.
    - Use \`css_class="overflow-hidden"\` on containers if chart
      or content edges should clip to the container boundary.

    Args:
        code: Python code that builds a Prefab component tree.
        data: Values injected as variables in the sandbox namespace.
        sandbox: A Sandbox instance. If not provided, a new one is
            created on each call.
    """
    if sandbox is None:
        from prefab_ui.sandbox import Sandbox

        sandbox = Sandbox()

    try:
        wire = await sandbox.run(code, data=data)
    except RuntimeError as exc:
        raise ValueError(f"Code execution failed: {exc}") from exc

    return PrefabApp.from_json(wire)
`,"prefab_ui/shortcuts.py":`"""Keyboard shortcuts dialog helper.

Builds a Dialog component displaying registered keyboard shortcuts
with Kbd key indicators. Pure Python composition — no renderer-side
logic needed.

\`\`\`python
from prefab_ui.shortcuts import KeyboardShortcutsDialog

KeyboardShortcutsDialog({
    "ArrowRight": "Next slide",
    "ArrowLeft": "Previous slide",
    "Shift+?": "Show shortcuts",
})
\`\`\`
"""

from __future__ import annotations

from prefab_ui.actions import SetState
from prefab_ui.components import (
    Column,
    Dialog,
    Kbd,
    Row,
    Text,
)

# Map DOM key names to display symbols
_KEY_SYMBOLS: dict[str, str] = {
    "ArrowRight": "→",
    "ArrowLeft": "←",
    "ArrowUp": "↑",
    "ArrowDown": "↓",
    "Enter": "↵",
    "Escape": "Esc",
    "Backspace": "⌫",
    "Delete": "Del",
    "Tab": "⇥",
    " ": "Space",
    "Meta": "⌘",
    "Control": "Ctrl",
    "Ctrl": "Ctrl",
    "Shift": "⇧",
    "Alt": "Alt",
}


def _format_key(key: str) -> str:
    """Format a key binding string for display."""
    parts = key.split("+")
    symbols = [_KEY_SYMBOLS.get(p, p) for p in parts]
    return " + ".join(symbols)


def KeyboardShortcutsDialog(
    shortcuts: dict[str, str],
    *,
    name: str = "_show_shortcuts",
    title: str = "Keyboard Shortcuts",
    trigger_label: str = "?",
    trigger_variant: str = "ghost",
    trigger_size: str = "sm",
) -> SetState:
    """Build a Dialog listing keyboard shortcuts with Kbd indicators.

    The dialog is bound to a state variable (default \`_show_shortcuts\`)
    so it can be opened programmatically. Returns a \`SetState\` action
    for use in \`key_bindings\`:

    \`\`\`python
    help_action = KeyboardShortcutsDialog({
        "ArrowRight": "Next slide",
        "Shift+?": "Show shortcuts",
    })

    PrefabApp(
        key_bindings={"Shift+?": help_action},
    )
    \`\`\`

    No initial state setup needed — the dialog defaults to closed.

    Args:
        shortcuts: Mapping of key binding strings to human-readable
            descriptions. Keys use the same format as \`key_bindings\`
            on \`PrefabApp\`.
        name: State key to bind the dialog open state to.
        title: Dialog title.
        trigger_label: Label for the trigger button.
        trigger_variant: Button variant for the trigger.
        trigger_size: Button size for the trigger.

    Returns:
        A \`SetState\` action that opens the dialog, for use in
        \`key_bindings\`.
    """
    from prefab_ui.components import Button

    with Dialog(title=title, name=name):
        Button(
            trigger_label,
            variant=trigger_variant,
            size=trigger_size,
        )
        with Column(gap=3):
            for key, description in shortcuts.items():
                with Row(
                    css_class="justify-between items-center",
                    gap=4,
                ):
                    Text(description)
                    Kbd(_format_key(key))

    return SetState(name, True)
`,"prefab_ui/use.py":`"""Use — reference a defined component template.

A \`Use\` node references a \`Define\` template by
name. On the wire it desugars to \`{"$ref": "name"}\`, with optional \`let\`
bindings for scoped overrides, \`cssClass\` for styling, and accessible names.

**Example:**

\`\`\`python
from prefab_ui.define import Define
from prefab_ui.use import Use
from prefab_ui.components import Card, Column, Heading, Badge

with Define("user-card") as user_card:
    with Card():
        Heading("{{ name }}")
        Badge("{{ role }}")

with Column() as layout:
    Use("user-card", name="Alice", role="Engineer")
    Use("user-card", name="Bob", role="Designer")
\`\`\`
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from prefab_ui.components.base import Component

# Component base fields that should NOT be treated as state overrides.
_BASE_FIELDS = frozenset(Component.model_fields) | {"ariaLabel", "ariaLabelledBy"}


class Use(Component):
    """Reference a defined component template by name.

    Kwargs that aren't base component fields (\`css_class\`, \`aria_label\`,
    \`aria_labelledby\`)
    become scoped \`let\` bindings on the \`$ref\` node.

    Args:
        name: The template name (must match a \`Define\` name).
        aria_label: Accessible name for this template instance's root; accepts Rx strings.
        aria_labelledby: DOM label IDs for this instance's root; accepts Rx strings.
        **kwargs: Scoped bindings and/or base component fields.

    **Example:**

    \`\`\`python
    Use("record-button", record_id=1042, aria_label="Open record 1042")
    \`\`\`
    """

    # Use has a type field for Pydantic, but to_json() never emits it.
    type: str = "Use"
    name: str = Field(description="Template name to reference")
    overrides: dict[str, Any] = Field(default_factory=dict)

    def __init__(self, name: str, /, **kwargs: Any) -> None:
        init_kwargs: dict[str, Any] = {}
        override_kwargs: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in _BASE_FIELDS:
                init_kwargs[k] = v
            else:
                override_kwargs[k] = v
        init_kwargs["name"] = name
        init_kwargs["overrides"] = override_kwargs
        super().__init__(**init_kwargs)

    def to_json(self) -> dict[str, Any]:
        """Desugar to \`$ref\` with scoped bindings, styling, and accessible names."""
        ref: dict[str, Any] = {"$ref": self.name}

        base = super().to_json()
        for key in ("ariaLabel", "ariaLabelledBy"):
            if key in base:
                ref[key] = base[key]

        if self.overrides:
            ref["let"] = self.overrides
        if self.css_class:
            ref["cssClass"] = self.css_class

        return ref
`,"prefab_ui/components/__init__.py":`"""Prefab component library.

**UI and layout components are importable from this package directly:**

\`\`\`python
from prefab_ui.components import Card, Badge, H1, Grid
\`\`\`

**Charts and control flow have dedicated submodules:**

\`\`\`python
from prefab_ui.components.charts import BarChart, ChartSeries
from prefab_ui.components.control_flow import ForEach, If, Else
\`\`\`
"""

from prefab_ui.components.alert import Alert, AlertDescription, AlertTitle
from prefab_ui.components.badge import Badge
from prefab_ui.components.base import (
    Component,
    ContainerComponent,
    StatefulMixin,
    defer,
    insert,
)
from prefab_ui.rx import ERROR, EVENT, INDEX, ITEM, RESULT, STATE, Rx, RxStr
from prefab_ui.components.button import Button
from prefab_ui.components.calendar import Calendar
from prefab_ui.components.button_group import ButtonGroup
from prefab_ui.components.card import (
    Card,
    CardContent,
    CardDescription,
    CardFooter,
    CardHeader,
    CardTitle,
)
from prefab_ui.components.checkbox import Checkbox
from prefab_ui.components.combobox import (
    Combobox,
    ComboboxGroup,
    ComboboxLabel,
    ComboboxOption,
    ComboboxSeparator,
)
from prefab_ui.components.carousel import Carousel
from prefab_ui.components.code import Code
from prefab_ui.components.column import Column
from prefab_ui.components.container import Container
from prefab_ui.components.control_flow import Elif, Else, ForEach, If
from prefab_ui.components.dashboard import Dashboard, DashboardItem
from prefab_ui.components.data_table import DataTable, DataTableColumn, ExpandableRow
from prefab_ui.components.date_picker import DatePicker
from prefab_ui.components.dialog import Dialog
from prefab_ui.components.div import Div, Link, Span
from prefab_ui.components.dot import Dot
from prefab_ui.components.drop_zone import DropZone
from prefab_ui.components.embed import Embed
from prefab_ui.components.accordion import Accordion, AccordionItem
from prefab_ui.components.audio import Audio
from prefab_ui.components.field import (
    ChoiceCard,
    Field,
    FieldContent,
    FieldDescription,
    FieldError,
    FieldTitle,
)
from prefab_ui.components.form import Form
from prefab_ui.components.grid import Grid, GridItem
from prefab_ui.components.heading import Heading
from prefab_ui.components.histogram import Histogram
from prefab_ui.components.hover_card import HoverCard
from prefab_ui.components.icon import Icon
from prefab_ui.components.image import Image
from prefab_ui.components.kbd import Kbd
from prefab_ui.components.input import Input
from prefab_ui.components.label import Label
from prefab_ui.components.markdown import Markdown
from prefab_ui.components.mermaid import Mermaid
from prefab_ui.components.metric import Metric
from prefab_ui.components.pages import Page, Pages
from prefab_ui.components.popover import Popover
from prefab_ui.components.progress import Progress
from prefab_ui.components.radio import Radio, RadioGroup
from prefab_ui.components.ring import Ring
from prefab_ui.components.row import Row
from prefab_ui.components.select import (
    Select,
    SelectGroup,
    SelectLabel,
    SelectOption,
    SelectSeparator,
)
from prefab_ui.components.separator import Separator
from prefab_ui.components.slot import Slot
from prefab_ui.components.slider import Slider
from prefab_ui.components.loader import Loader
from prefab_ui.components.svg import Svg
from prefab_ui.components.switch import Switch
from prefab_ui.components.tabs import Tab, Tabs
from prefab_ui.components.tooltip import Tooltip
from prefab_ui.components.table import (
    Table,
    TableBody,
    TableCaption,
    TableCell,
    TableFooter,
    TableHead,
    TableHeader,
    TableRow,
)
from prefab_ui.components.text import Text
from prefab_ui.components.textarea import Textarea
from prefab_ui.components.video import Video
from prefab_ui.components.typography import (
    H1,
    H2,
    H3,
    H4,
    BlockQuote,
    Large,
    Lead,
    Muted,
    P,
    Small,
)

__all__ = [
    "ERROR",
    "EVENT",
    "H1",
    "H2",
    "H3",
    "H4",
    "INDEX",
    "ITEM",
    "RESULT",
    "STATE",
    "Accordion",
    "AccordionItem",
    "Alert",
    "AlertDescription",
    "AlertTitle",
    "Audio",
    "Badge",
    "BlockQuote",
    "Button",
    "ButtonGroup",
    "Calendar",
    "Card",
    "CardContent",
    "CardDescription",
    "CardFooter",
    "CardHeader",
    "CardTitle",
    "Carousel",
    "Checkbox",
    "ChoiceCard",
    "Code",
    "Column",
    "Combobox",
    "ComboboxGroup",
    "ComboboxLabel",
    "ComboboxOption",
    "ComboboxSeparator",
    "Component",
    "Container",
    "ContainerComponent",
    "Dashboard",
    "DashboardItem",
    "DataTable",
    "DataTableColumn",
    "DatePicker",
    "Dialog",
    "Div",
    "Dot",
    "DropZone",
    "Elif",
    "Else",
    "Embed",
    "ExpandableRow",
    "Field",
    "FieldContent",
    "FieldDescription",
    "FieldError",
    "FieldTitle",
    "ForEach",
    "Form",
    "Grid",
    "GridItem",
    "Heading",
    "Histogram",
    "HoverCard",
    "Icon",
    "If",
    "Image",
    "Input",
    "Kbd",
    "Label",
    "Large",
    "Lead",
    "Link",
    "Loader",
    "Markdown",
    "Mermaid",
    "Metric",
    "Muted",
    "P",
    "Page",
    "Pages",
    "Popover",
    "Progress",
    "Radio",
    "RadioGroup",
    "Ring",
    "Row",
    "Rx",
    "RxStr",
    "Select",
    "SelectGroup",
    "SelectLabel",
    "SelectOption",
    "SelectSeparator",
    "Separator",
    "Slider",
    "Slot",
    "Small",
    "Span",
    "StatefulMixin",
    "Svg",
    "Switch",
    "Tab",
    "Table",
    "TableBody",
    "TableCaption",
    "TableCell",
    "TableFooter",
    "TableHead",
    "TableHeader",
    "TableRow",
    "Tabs",
    "Text",
    "Textarea",
    "Tooltip",
    "Video",
    "defer",
    "insert",
]
`,"prefab_ui/components/accordion.py":`"""Accordion component for collapsible content sections.

**Example:**

\`\`\`python
from prefab_ui.components import Accordion, AccordionItem, Text

with Accordion(default_open_items=0):
    with AccordionItem("Getting Started"):
        Text("Install with pip install fastmcp")
    with AccordionItem("Configuration"):
        Text("Edit config.toml to customize settings.")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import Rx, RxStr


class AccordionItem(ContainerComponent):
    """A single collapsible section within an Accordion.

    The \`title\` appears in the trigger; children are revealed on expand.

    Args:
        title: Accordion trigger label.
        value: Unique value identifying this item (defaults to title).

    **Example:**

    \`\`\`python
    with AccordionItem("Details"):
        Text("Hidden content revealed on click.")
    \`\`\`
    """

    type: Literal["AccordionItem"] = "AccordionItem"
    title: RxStr = Field(description="Accordion trigger label")
    value: str | None = Field(
        default=None,
        description="Unique value (defaults to title)",
    )

    @overload
    def __init__(self, title: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, title: str, **kwargs: Any) -> None: ...

    def __init__(self, title: str | None = None, **kwargs: Any) -> None:
        if title is not None and "title" not in kwargs:
            kwargs["title"] = title
        super().__init__(**kwargs)


class Accordion(ContainerComponent):
    """Accordion container — children must be \`AccordionItem\` components.

    Args:
        multiple: Allow multiple items to be open simultaneously.
        collapsible: Whether items can be fully collapsed (single mode only).
        default_open_items: Initially expanded item(s) by index or value/title.

    **Example:**

    \`\`\`python
    with Accordion(multiple=True, default_open_items=[0, 1]):
        with AccordionItem("Section 1"):
            Text("Content 1")
        with AccordionItem("Section 2"):
            Text("Content 2")
    \`\`\`
    """

    type: Literal["Accordion"] = "Accordion"
    multiple: bool = Field(
        default=False,
        description="Allow multiple items to be open simultaneously",
    )
    collapsible: bool = Field(
        default=True,
        description="Whether items can be fully collapsed (single mode)",
    )
    default_open_items: int | str | list[int | str] | None = Field(
        default=None,
        exclude=True,
        description=(
            "Initially expanded item(s). Pass an int for index-based "
            "selection, or a str to match by value/title."
        ),
    )
    default_values: list[RxStr] | None = Field(
        default=None,
        alias="defaultValues",
        description="Wire format for default_open_items (always an array).",
    )

    def _resolve_item(self, item: int | str) -> str | Rx:
        if isinstance(item, int):
            child = self.children[item]
            if not isinstance(child, AccordionItem):
                raise TypeError(
                    f"Child at index {item} is {type(child).__name__}, "
                    f"not AccordionItem"
                )
            return child.value or child.title
        return item

    def to_json(self) -> dict[str, Any]:
        if self.default_open_items is not None and self.default_values is None:
            items = (
                self.default_open_items
                if isinstance(self.default_open_items, list)
                else [self.default_open_items]
            )
            self.default_values = [self._resolve_item(i) for i in items]
        return super().to_json()
`,"prefab_ui/components/alert.py":`"""Alert components following shadcn/ui conventions.

Alerts display important messages to users.

**Example:**

\`\`\`python
from prefab_ui.components import Alert, AlertTitle, AlertDescription

# Default alert
with Alert():
    AlertTitle("Heads up!")
    AlertDescription("You can add components to your app using the CLI.")

# Destructive alert for errors
with Alert(variant="destructive"):
    AlertTitle("Error")
    AlertDescription("Your session has expired. Please log in again.")

# Simple alert without title
with Alert():
    AlertDescription("Your changes have been saved.")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import Component, ContainerComponent
from prefab_ui.rx import RxStr

AlertVariant = Literal["default", "destructive", "success", "warning", "info"] | RxStr


class Alert(ContainerComponent):
    """An alert container for important messages.

    Args:
        variant: Visual style — "default", "destructive", "success", "warning", or "info".
        icon: Lucide icon name in kebab-case (e.g. "circle-alert").

    **Example:**

    \`\`\`python
    with Alert():
        AlertTitle("Note")
        AlertDescription("This is an informational message.")

    with Alert(variant="destructive"):
        AlertTitle("Error")
        AlertDescription("Something went wrong.")
    \`\`\`
    """

    type: Literal["Alert"] = "Alert"
    variant: AlertVariant = Field(
        default="default",
        description="Visual variant: default, destructive, success, warning, info",
    )
    icon: str | None = Field(
        default=None,
        description="Lucide icon name (kebab-case, e.g. 'circle-alert')",
    )


class AlertTitle(Component):
    """Alert title text.

    Args:
        content: Title text.

    **Example:**

    \`\`\`python
    AlertTitle("Important!")
    AlertTitle("{{ alert_type }}")
    \`\`\`
    """

    type: Literal["AlertTitle"] = "AlertTitle"
    content: RxStr = Field(description="Title text")

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        """Accept content as positional or keyword argument."""
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)


class AlertDescription(Component):
    """Alert description text.

    Args:
        content: Description text.

    **Example:**

    \`\`\`python
    AlertDescription("Your changes have been saved successfully.")
    AlertDescription("{{ message }}")
    \`\`\`
    """

    type: Literal["AlertDescription"] = "AlertDescription"
    content: RxStr = Field(description="Description text")

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        """Accept content as positional or keyword argument."""
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)
`,"prefab_ui/components/audio.py":`"""Audio playback component."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Audio(Component):
    """HTML5 audio element.

    Args:
        src: Audio URL.
        controls: Show playback controls.
        autoplay: Auto-start playback.
        loop: Loop playback.
        muted: Mute audio.

    **Example:**

    \`\`\`python
    Audio(src="https://example.com/track.mp3")
    Audio(src="...", controls=True, loop=True)
    \`\`\`
    """

    type: Literal["Audio"] = "Audio"
    src: RxStr = Field(description="Audio URL")
    controls: bool = Field(default=True, description="Show playback controls")
    autoplay: bool = Field(default=False, description="Auto-start playback")
    loop: bool = Field(default=False, description="Loop playback")
    muted: bool = Field(default=False, description="Mute audio")

    def __init__(self, src: str | None = None, /, **kwargs: Any) -> None:
        if src is not None and "src" not in kwargs:
            kwargs["src"] = src
        super().__init__(**kwargs)
`,"prefab_ui/components/badge.py":`"""Badge component following shadcn/ui conventions.

Badges display short status indicators or labels.

**Example:**

\`\`\`python
from prefab_ui.components import Badge

Badge("New")
Badge("{{ status }}")
Badge("Error", variant="destructive")
Badge("Draft", variant="secondary")
Badge("Custom", variant="outline")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import RxStr

BadgeVariant = (
    Literal[
        "default",
        "secondary",
        "destructive",
        "success",
        "warning",
        "info",
        "outline",
        "ghost",
    ]
    | RxStr
)


class Badge(ContainerComponent):
    """A badge component for displaying status or labels.

    Args:
        label: Badge text
        variant: Visual style - "default", "secondary", "destructive", "outline",
            "ghost", "success", "warning", "info"
        css_class: Additional CSS classes to apply

    **Example:**

    \`\`\`python
    Badge("Active")
    Badge("{{ user.role }}")
    Badge("Error", variant="destructive")
    Badge("Draft", variant="secondary")
    Badge("Custom", variant="outline")
    Badge("Ghost", variant="ghost")
    \`\`\`
    """

    type: Literal["Badge"] = "Badge"
    label: RxStr | None = Field(default=None, description="Badge text")
    variant: BadgeVariant = Field(
        default="default",
        description="Visual variant: default, secondary, destructive, outline, ghost, success, warning, or info",
    )

    @overload
    def __init__(self, label: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, label: str, **kwargs: Any) -> None: ...

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        """Accept label as positional or keyword argument."""
        if label is not None:
            kwargs["label"] = label
        super().__init__(**kwargs)
`,"prefab_ui/components/base.py":`"""Base classes for MCP Apps UI components."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, Any, ClassVar, Literal, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    model_serializer,
    model_validator,
)
from typing_extensions import Self

from prefab_ui.css import Responsive
from prefab_ui.rx import Rx, RxStr, _coerce_rx, _generate_key, _sanitize_floats

_component_stack: ContextVar[list[ContainerComponent] | None] = ContextVar(
    "_component_stack", default=None
)
_defer_next_component: ContextVar[bool] = ContextVar(
    "_defer_next_component", default=False
)


@contextmanager
def defer() -> Generator[None, None, None]:
    """Create components without attaching them to the current parent.

    Components created inside a \`defer()\` block are **not** automatically
    appended as children to any enclosing context manager. Use
    \`insert()\` later to place them in the tree:

    \`\`\`python
    with Column() as outer:
        with defer():
            sidebar = Column()
            with sidebar:
                Text("child of sidebar, not outer")
        insert(sidebar)

    assert len(outer.children) == 2
    \`\`\`
    """
    saved = _component_stack.get()
    _component_stack.set(None)
    try:
        yield
    finally:
        _component_stack.set(saved)


def insert(component: Component) -> Component:
    """Insert a deferred component into the current parent context.

    Use this to place a component that was created outside the tree
    (either before any \`with\` block or inside a \`defer()\` block)
    as a child of the current container:

    \`\`\`python
    volume = Slider(value=75, defer=True)

    with Column():
        Text(f"{volume.rx.number()}%")
        insert(volume)  # volume becomes a child of Column here
    \`\`\`

    Raises \`RuntimeError\` if called outside a container context
    or if the component is already a child of another container.
    """
    stack = _component_stack.get() or []
    if not stack:
        raise RuntimeError(
            "insert() must be called inside a container context manager "
            "(e.g. inside a \`with Column():\` block)"
        )

    # Check if already attached to a parent
    for parent in stack:
        if any(c is component for c in parent.children):
            raise RuntimeError(
                "This component is already a child of a container. "
                "Use model_copy() to create an independent copy."
            )

    stack[-1].children.append(component)
    return component


# ── Gap / Align / Justify ──────────────────────────────────────────────


def _coerce_gap(v: Any) -> int | tuple[int | None, int | None] | Responsive | None:
    """Normalize gap values: None, int, (int,), (x, y), or Responsive."""
    if v is None or isinstance(v, Responsive):
        return v
    if isinstance(v, (list, tuple)):
        if len(v) == 1:
            return int(v[0])
        if len(v) == 2:
            x = int(v[0]) if v[0] is not None else None
            y = int(v[1]) if v[1] is not None else None
            return (x, y)
        raise ValueError("gap must have 1 or 2 values")
    return int(v)


Gap = Annotated[
    int | tuple[int | None, int | None] | Responsive | None,
    BeforeValidator(_coerce_gap),
]

Align = Literal["start", "center", "end", "stretch", "baseline"] | None

Justify = (
    Literal["start", "center", "end", "between", "around", "evenly", "stretch"] | None
)


# ── Layout class compilation ───────────────────────────────────────────


def _gap_classes(gap: int | tuple[int | None, int | None]) -> str:
    """Return Tailwind gap classes for a plain gap value."""
    if isinstance(gap, tuple):
        parts: list[str] = []
        x, y = gap
        if x is not None:
            parts.append(f"gap-x-{x}")
        if y is not None:
            parts.append(f"gap-y-{y}")
        return " ".join(parts)
    return f"gap-{gap}"


def _compile_layout_classes(
    *,
    gap: int | tuple[int | None, int | None] | Responsive | None = None,
    columns: int | dict[str, int] | Responsive | None = None,
    align: str | None = None,
    justify: str | None = None,
) -> str | None:
    """Compile layout kwargs to a Tailwind class string."""
    parts: list[str] = []

    # Gap
    if gap is not None:
        if isinstance(gap, Responsive):
            parts.append(gap.compile_css(_gap_classes))
        else:
            parts.append(_gap_classes(gap))

    # Columns
    if columns is not None:
        if isinstance(columns, Responsive):
            parts.append(columns.compile_css(lambda n: f"grid-cols-{n}"))
        elif isinstance(columns, dict):
            parts.append(Responsive(**columns).compile_css(lambda n: f"grid-cols-{n}"))
        else:
            parts.append(f"grid-cols-{columns}")

    if align is not None:
        parts.append(f"items-{align}")
    if justify is not None:
        parts.append(f"justify-{justify}")
    return " ".join(parts) if parts else None


def _merge_css_classes(*classes: str | None) -> str | None:
    """Merge multiple class strings, returning None if empty."""
    merged = " ".join(c for c in classes if c)
    return merged or None


def _coerce_css_class(v: Any) -> str | None:
    """Compile css_class to a flat string.

    Accepts a plain string, a Responsive object, or a list mixing both.
    """
    if v is None:
        return None
    if isinstance(v, list):
        parts: list[str] = []
        for item in v:
            if isinstance(item, Responsive):
                compiled = item.compile_css(lambda s: str(s))
                if compiled:
                    parts.append(compiled)
            elif item:
                parts.append(str(item))
        return " ".join(parts) or None
    if isinstance(v, Responsive):
        compiled = v.compile_css(lambda s: str(s))
        return compiled or None
    return str(v)


_VALID_STATE_KEY = re.compile(r"^[a-zA-Z_$][a-zA-Z0-9_.$]*$")


class StatefulMixin:
    """Mixin for components that support reactive state binding via \`.rx\`.

    Stateful components (Slider, Input, Checkbox, etc.) inherit from this
    mixin to gain the \`.rx\` property, which returns an \`Rx\` object
    serializing to \`{{ name }}\` for template expressions.

    Subclasses narrow the \`value\` type (e.g. \`bool\` for Checkbox,
    \`str | None\` for Tabs).
    """

    _auto_name: ClassVar[str | None]
    name: str | None
    value: Any

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

    def _validate_state_key_name(self) -> None:
        """Raise ValueError if name is not a valid expression identifier."""
        if self.name is None or "{{" in self.name:
            return
        if not _VALID_STATE_KEY.match(self.name):
            raise ValueError(
                f"Invalid state key name {self.name!r}: must be a valid identifier "
                f"(letters, digits, underscores — no hyphens). "
                f"'{{{{ {self.name} }}}}' would be parsed as arithmetic."
            )

    @property
    def rx(self) -> Rx:
        """Reactive reference to this component's state value.

        Returns an \`Rx\` object that serializes to \`{{ key }}\` and can
        be passed to any string-typed component field or used in f-strings.
        """
        if self.name is None:
            raise ValueError(
                f"{type(self).__name__}.rx requires a name — "
                f"set _auto_name on the class or pass name= explicitly"
            )
        return Rx(self.name)


class Component(BaseModel):
    """Base class for all UI components.

    Components serialize to JSON via \`to_json()\` for the React renderer.
    When created inside a \`ContainerComponent\` context manager, they
    automatically append themselves to the parent's children list.

    Args:
        aria_label: Accessible name, independent of visible text. Accepts an Rx string.
        aria_labelledby: ID(s) of elements providing the accessible name. Accepts an Rx string.

    Alternatively, pass \`parent=<container>\` to attach to a specific
    container without using a context manager:

    **Example:**

    \`\`\`python
    root = Column(gap=4)
    Heading("Sales Report", parent=root)
    Text("Q3 results", parent=root)
    \`\`\`
    """

    model_config = {"populate_by_name": True, "arbitrary_types_allowed": True}

    _auto_name: ClassVar[str | None] = None
    """Subclasses set this to a prefix string (e.g. \`"slider"\`) to opt in
    to automatic name generation.  When set, components without an explicit
    \`name\` receive a deterministic sequential key like \`slider-1\`."""

    id: str | None = Field(
        default=None,
        description="HTML id attribute for CSS targeting. Applied to the outermost element.",
    )

    aria_label: RxStr | None = Field(
        default=None,
        alias="ariaLabel",
        description="Accessible name, independent of visible text.",
    )
    aria_labelledby: RxStr | None = Field(
        default=None,
        alias="ariaLabelledBy",
        description="Space-separated IDs of elements providing the accessible name.",
    )

    css_class: Annotated[str | None, BeforeValidator(_coerce_css_class)] = Field(
        default=None,
        serialization_alias="cssClass",
        description="CSS/Tailwind classes for styling. Accepts a Responsive() for breakpoint-aware classes.",
    )

    on_mount: Any | None = Field(
        default=None,
        serialization_alias="onMount",
        description="Action(s) to execute when this component mounts.",
    )

    def __init__(self, /, **kwargs: Any) -> None:
        parent = kwargs.pop("parent", None)
        if parent is not None:
            if not isinstance(parent, ContainerComponent):
                raise TypeError(
                    f"parent must be a container component like Column or Row, "
                    f"got {type(parent).__name__}"
                )
            if kwargs.get("defer", False):
                raise ValueError(
                    "Cannot use parent= and defer=True together — "
                    "parent= attaches immediately, defer=True prevents attachment"
                )
        super().__init__(**kwargs)
        if parent is not None:
            # Undo stack auto-attach that model_post_init may have done
            stack = _component_stack.get() or []
            if stack:
                with contextlib.suppress(ValueError):
                    stack[-1].children.remove(self)
            parent.children.append(self)

    @model_validator(mode="before")
    @classmethod
    def _extract_defer(cls, data: Any) -> Any:
        """Extract the \`defer\` kwarg and unwrap Rx names before validation."""
        if isinstance(data, dict):
            if data.pop("defer", False):
                _defer_next_component.set(True)
            # Unwrap Rx name to bare key string for state path binding
            name = data.get("name")
            if isinstance(name, Rx):
                data["name"] = name.key
        return data

    @model_serializer(mode="wrap")
    def _serialize_rx(self, handler: Any) -> dict[str, Any]:
        """Resolve any Rx values to \`{{ }}\` strings at serialization time."""
        return _coerce_rx(handler(self))  # type: ignore[return-value]  # ty:ignore[invalid-return-type]

    def model_post_init(self, __context: Any) -> None:
        # Auto-generate name and validate for stateful components
        if isinstance(self, StatefulMixin):
            if self.name is None:
                object.__setattr__(
                    self, "name", _generate_key(cast(str, self._auto_name))
                )
            self._validate_state_key_name()

        # Skip auto-attach when defer=True was passed
        if _defer_next_component.get():
            _defer_next_component.set(False)
            return

        stack = _component_stack.get() or []
        if stack:
            stack[-1].children.append(self)

    def to_json(self) -> dict[str, Any]:
        """Serialize to JSON format for the React renderer.

        Produces a JSON object with \`type\` set to the class name plus
        props, with \`None\` values excluded. Children are serialized recursively.
        """
        data = self.model_dump(by_alias=True, exclude_none=True)
        return cast(dict[str, Any], _sanitize_floats(data))


class ContainerComponent(Component):
    """Component that can contain child components.

    Use as a context manager to build nested layouts:

    \`\`\`python
    with Column():
        Text("hello")
        Text("world")
    \`\`\`
    """

    children: list[Component] = Field(default_factory=list)
    let: dict[str, Any] | None = Field(
        default=None,
        description="Scoped bindings available to children. Values are template strings.",
    )

    def model_post_init(self, __context: Any) -> None:
        # When children= is passed explicitly, those children were already
        # auto-attached to the *outer* stack parent during their own __init__.
        # Remove them from that parent so they only belong to this component.
        stack = _component_stack.get() or []
        if stack and self.children:
            parent_children = stack[-1].children
            for child in self.children:
                with contextlib.suppress(ValueError):
                    parent_children.remove(child)
        super().model_post_init(__context)

    def __enter__(self) -> Self:
        stack = _component_stack.get() or []
        _component_stack.set([*stack, self])
        return self

    def __exit__(self, *args: Any) -> None:
        stack = _component_stack.get() or []
        _component_stack.set(stack[:-1])

    def to_json(self) -> dict[str, Any]:
        d = super().to_json()
        # model_dump includes children=[] (not None), so always replace with
        # recursive serialization or remove the key when empty.
        d.pop("children", None)
        if self.children:
            d["children"] = _serialize_children(self.children)
        return d


def _to_case(node: Component) -> dict[str, Any]:
    """Convert an If or Elif node to a Condition case entry."""
    condition = str(getattr(node, "condition", ""))
    stripped = condition.strip()
    if not (stripped.startswith("{{") and stripped.endswith("}}")):
        condition = f"{{{{ {condition} }}}}"
    case: dict[str, Any] = {"when": condition}
    children = getattr(node, "children", [])
    if children:
        case["children"] = _serialize_children(children)
    return case


def _serialize_children(children: list[Component]) -> list[dict[str, Any]]:
    """Serialize children, grouping If/Elif/Else chains into Condition nodes."""
    result: list[dict[str, Any]] = []
    i = 0
    while i < len(children):
        child = children[i]
        child_type = getattr(child, "type", None)

        if child_type == "If":
            cases: list[dict[str, Any]] = [_to_case(child)]
            else_children: list[dict[str, Any]] | None = None
            i += 1
            while i < len(children):
                t = getattr(children[i], "type", None)
                if t == "Elif":
                    cases.append(_to_case(children[i]))
                    i += 1
                elif t == "Else":
                    inner = getattr(children[i], "children", [])
                    else_children = _serialize_children(inner)
                    i += 1
                    break
                else:
                    break
            node: dict[str, Any] = {"type": "Condition", "cases": cases}
            if else_children:
                node["else"] = else_children
            result.append(node)

        elif child_type in ("Elif", "Else"):
            raise ValueError(
                f"{child_type} without preceding If — "
                f"Elif and Else must immediately follow an If or Elif"
            )

        else:
            result.append(child.to_json())
            i += 1

    return result
`,"prefab_ui/components/button.py":`"""Button component following shadcn/ui conventions.

Buttons support multiple variants and sizes, with automatic dark mode styling.

**Example:**

\`\`\`python
from prefab_ui.components import Button

Button("Click me")
Button("Save", variant="default")
Button("Delete", variant="destructive")
Button("Cancel", variant="outline")
Button("More options", variant="ghost")
Button("Learn more", variant="link")

# Sizes
Button("Small", size="sm")
Button("Large", size="lg")
Button("Icon", size="icon")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr

ButtonVariant = (
    Literal[
        "default",
        "destructive",
        "outline",
        "secondary",
        "ghost",
        "link",
        "success",
        "warning",
        "info",
    ]
    | RxStr
)
ButtonSize = Literal[
    "default", "xs", "sm", "lg", "icon", "icon-xs", "icon-sm", "icon-lg"
]
ButtonType = Literal["submit", "button", "reset"]


class Button(Component):
    """A button component with multiple variants and sizes.

    Args:
        aria_label: Accessible name independent of the visible label; accepts Rx strings.
        aria_labelledby: Space-separated DOM label IDs; takes precedence over aria_label.
        label: Button text
        variant: Visual style - "default", "destructive", "outline", "secondary", "ghost", "link", "success", "warning", "info"
        size: Button size - "default", "xs", "sm", "lg", "icon", "icon-xs", "icon-sm", "icon-lg"
        disabled: Whether the button is disabled
        css_class: Additional CSS classes to apply

    **Example:**

    \`\`\`python
    Button("Save Changes")
    Button("Delete", variant="destructive")
    Button("Cancel", variant="outline", size="sm")
    \`\`\`
    """

    type: Literal["Button"] = "Button"
    label: RxStr = Field(description="Button text")
    icon: str | None = Field(
        default=None,
        description="Lucide icon name (kebab-case, e.g. 'arrow-right')",
    )
    variant: ButtonVariant = Field(
        default="default",
        description="Visual variant: default, destructive, outline, secondary, ghost, link, success, warning, info",
    )
    size: ButtonSize = Field(
        default="default",
        description="Size: default, xs, sm, lg, icon, icon-xs, icon-sm, icon-lg",
    )
    button_type: ButtonType | None = Field(
        default=None,
        alias="buttonType",
        description=(
            "HTML button type: 'submit' (default in forms), 'button' "
            "(no form submit), or 'reset'. Use 'button' for cancel/close "
            "actions inside a Form."
        ),
    )
    disabled: bool | RxStr = Field(
        default=False, description="Whether the button is disabled"
    )
    on_click: Action | list[Action] | None = Field(
        default=None,
        alias="onClick",
        description="Action(s) to execute when clicked",
    )

    @overload
    def __init__(self, label: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, label: str, **kwargs: Any) -> None: ...

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        """Accept label as positional or keyword argument."""
        if label is not None:
            kwargs["label"] = label
        super().__init__(**kwargs)
`,"prefab_ui/components/button_group.py":`"""ButtonGroup component following shadcn/ui v4 conventions.

Groups buttons together with merged borders and adjusted corners.

**Example:**

\`\`\`python
from prefab_ui.components import Button, ButtonGroup

with ButtonGroup():
    Button("Previous")
    Button("Next")
\`\`\`
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent


class ButtonGroup(ContainerComponent):
    """A container that groups buttons with merged borders.

    Args:
        orientation: Layout direction - "horizontal" or "vertical"
        css_class: Additional CSS classes to apply

    **Example:**

    \`\`\`python
    from prefab_ui.components import Button, ButtonGroup

    with ButtonGroup():
        Button("Save")
        Button("Cancel", variant="outline")

    with ButtonGroup(orientation="vertical"):
        Button("Top")
        Button("Middle")
        Button("Bottom")
    \`\`\`
    """

    type: Literal["ButtonGroup"] = "ButtonGroup"
    orientation: Literal["horizontal", "vertical"] = Field(
        default="horizontal",
        description="Layout direction: horizontal or vertical",
    )
`,"prefab_ui/components/calendar.py":`"""Calendar component for date selection.

**Example:**

\`\`\`python
import datetime

from prefab_ui.components import Calendar, Text

cal = Calendar(value=datetime.date(2026, 5, 4))
Text(f"Selected: {cal.rx.date('long')}")

Calendar(mode="range", name="dateRange")
\`\`\`
"""

from __future__ import annotations

import datetime
import json as _json
from typing import Any, ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin
from prefab_ui.rx import Rx


def _date_to_iso(d: datetime.date) -> str:
    """Convert a date to an ISO string with noon UTC time."""
    return f"{d.isoformat()}T12:00:00.000Z"


class Calendar(StatefulMixin, Component):
    """Date picker calendar.

    Selected date(s) stored in state as ISO strings.

    Args:
        mode: Selection mode — "single", "multiple", or "range".
        value: Initial selected date(s); accepts a date, dict, or list of dates.
        name: State key for reactive binding (auto-generated if omitted).
        on_change: Action(s) fired when selection changes.

    **Example:**

    \`\`\`python
    Calendar(value=datetime.date(2026, 5, 4))
    Calendar(mode="range", name="dateRange")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "calendar"
    type: Literal["Calendar"] = "Calendar"
    mode: Literal["single", "multiple", "range"] = Field(
        default="single",
        description="Selection mode: single date, multiple dates, or date range",
    )
    value: (
        datetime.date
        | Rx
        | dict[str, datetime.date | Rx]
        | list[datetime.date | Rx]
        | str
        | None
    ) = Field(
        default=None,
        description="Initial selected date(s). Single: a date or Rx. Range: {'from': date, 'to': date}. Multiple: list of dates. Any position accepts an Rx for reactive binding.",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) when selection changes",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.value is not None and not isinstance(self.value, str):
            if isinstance(self.value, datetime.date):
                object.__setattr__(self, "value", _date_to_iso(self.value))
            elif isinstance(self.value, dict):
                object.__setattr__(
                    self,
                    "value",
                    _json.dumps(
                        {
                            k: _date_to_iso(v)
                            if isinstance(v, datetime.date)
                            else str(v)
                            for k, v in self.value.items()
                        }
                    ),
                )
            elif isinstance(self.value, (list, tuple)):
                iso = [
                    _date_to_iso(d) if isinstance(d, datetime.date) else str(d)
                    for d in self.value
                ]
                object.__setattr__(self, "value", _json.dumps(iso))
        super().model_post_init(__context)
`,"prefab_ui/components/card.py":`"""Card components following shadcn/ui conventions.

Cards provide a contained surface for grouping related content.

**Example:**

\`\`\`python
from prefab_ui.components import (
    Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter
)
from prefab_ui.components import Button, P

with Card():
    with CardHeader():
        CardTitle("Create project")
        CardDescription("Deploy your new project in one-click.")
    with CardContent():
        P("Your project will be created with default settings.")
    with CardFooter():
        Button("Cancel", variant="outline")
        Button("Deploy")

# Simple card
with Card(css_class="p-6"):
    H3("Quick Stats")
    P("{{ summary }}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import RxStr


class Card(ContainerComponent):
    """A card container with border and shadow.

    Two usage patterns:

    **Structured card** — use CardHeader, CardContent, CardFooter for
    cards with a title, body, and actions. Each sub-component has
    built-in padding; don't add extra padding to them:

    \`\`\`python
    with Card():
        with CardHeader():
            CardTitle("Create project")
            CardDescription("Deploy in one click.")
        with CardContent():
            Input(name="project_name", placeholder="Project name")
        with CardFooter():
            Button("Cancel", variant="outline")
            Button("Deploy")
    \`\`\`

    **Simple card** — for compact content (a single Metric, a short
    stat, etc.), skip the sub-components and add padding directly:

    \`\`\`python
    with Card(css_class="p-6"):
        Metric(label="Revenue", value="$1.2M", delta="+12%")
    \`\`\`

    Don't mix the patterns — a Card should use either sub-components
    or direct children with \`css_class="p-6"\`, not both.

    For equal-width cards, wrap them in a \`Grid\`:

    \`\`\`python
    with Grid(columns=3, gap=4):
        with Card(css_class="p-6"):
            Metric(...)
    \`\`\`
    """

    type: Literal["Card"] = "Card"


class CardHeader(ContainerComponent):
    """Card header section for title and description.

    **Example:**

    \`\`\`python
    with CardHeader():
        CardTitle("Account")
        CardDescription("Manage your account settings.")
    \`\`\`
    """

    type: Literal["CardHeader"] = "CardHeader"


class CardTitle(ContainerComponent):
    """Card title text.

    Can contain a string or child components.

    Args:
        content: Title text (alternative to children).

    **Example:**

    \`\`\`python
    CardTitle("Settings")
    CardTitle("{{ project_name }}")
    \`\`\`
    """

    type: Literal["CardTitle"] = "CardTitle"
    content: RxStr | None = Field(
        default=None,
        description="Title text (alternative to children)",
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str | None = None, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        """Accept content as positional or keyword argument."""
        if content is not None and "content" not in kwargs:
            kwargs["content"] = content
        super().__init__(**kwargs)


class CardDescription(ContainerComponent):
    """Card description text, typically below the title.

    Args:
        content: Description text (alternative to children).

    **Example:**

    \`\`\`python
    CardDescription("Make changes to your account here.")
    \`\`\`
    """

    type: Literal["CardDescription"] = "CardDescription"
    content: RxStr | None = Field(
        default=None,
        description="Description text (alternative to children)",
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str | None = None, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        """Accept content as positional or keyword argument."""
        if content is not None and "content" not in kwargs:
            kwargs["content"] = content
        super().__init__(**kwargs)


class CardContent(ContainerComponent):
    """Card content section for the main body.

    **Example:**

    \`\`\`python
    with CardContent():
        P("Your content here.")
    \`\`\`
    """

    type: Literal["CardContent"] = "CardContent"


class CardFooter(ContainerComponent):
    """Card footer section, typically for actions.

    **Example:**

    \`\`\`python
    with CardFooter():
        Button("Cancel", variant="outline")
        Button("Save")
    \`\`\`
    """

    type: Literal["CardFooter"] = "CardFooter"
`,"prefab_ui/components/carousel.py":`"""Carousel — scrollable container with auto-advance and navigation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent


class Carousel(ContainerComponent):
    """Scrollable container that cycles through children.

    Supports three modes depending on configuration:

    - **Carousel** (default): one item visible, user navigates with
      arrows/dots/swipe.
    - **Reel**: auto-advances on a timer. Set \`\`auto_advance\`\` and
      \`\`show_controls=False\`\`.
    - **Marquee**: continuous smooth scroll. Set \`\`continuous=True\`\`.

    Args:
        visible: How many slides are visible at once. Use a float for
            peek: \`\`1.3\`\` shows 1 full slide + 15% of prev/next peeking
            on each side. \`\`None\`\` = natural slide sizing (default for
            marquee when \`\`continuous=True\`\` and \`\`visible\`\` is omitted).
        gap: Pixels between slides.
        height: Fixed height in pixels. Auto-detected for vertical
            carousels from the first slide's content.
        direction: Scroll direction.
        loop: Whether to loop back to the start.
        auto_advance: Milliseconds between auto-advances. 0 = off.
        continuous: Smooth continuous scroll (marquee mode).
        speed: Scroll speed for continuous mode (1-10).
        effect: Visual transition effect.
        dim_inactive: Reduce opacity of non-active slides.
        show_controls: Show navigation arrows.
        controls_position: Position controls over slides, outside the viewport,
            or in the same gutter as pagination dots.
        show_dots: Show pagination dots.
        pause_on_hover: Pause auto-advance/continuous scroll on hover.
        align: Slide alignment within the viewport.
        slides_to_scroll: Number of slides to advance per step.
        drag: Allow drag/swipe to navigate.

    **Example:**

    \`\`\`python
    with Carousel(auto_advance=3000, loop=True):
        Card(children=[Heading("Slide 1")])
        Card(children=[Heading("Slide 2")])
        Card(children=[Heading("Slide 3")])
    \`\`\`
    """

    type: Literal["Carousel"] = "Carousel"
    visible: float | None = Field(
        default=1,
        description="Slides visible at once. Float for peek: 1.3 = 1 slide + 15% peek each side. None = natural sizing (default for marquee when visible is omitted).",
    )
    gap: int = Field(
        default=16,
        description="Pixels between slides",
    )
    height: int | None = Field(
        default=None,
        description="Fixed height in pixels. Auto-detected for vertical carousels.",
    )
    direction: Literal["left", "right", "up", "down"] = Field(
        default="left",
        description="Scroll direction",
    )
    loop: bool = Field(
        default=True,
        description="Loop back to start after reaching the end",
    )
    auto_advance: int = Field(
        default=0,
        alias="autoAdvance",
        description="Milliseconds between auto-advances. 0 = manual only.",
    )
    continuous: bool = Field(
        default=False,
        description="Smooth continuous scroll (marquee mode)",
    )
    speed: int = Field(
        default=2,
        description="Scroll speed for continuous mode (1-10)",
    )
    effect: Literal["slide", "fade"] = Field(
        default="slide",
        description="Transition effect: slide or fade",
    )
    dim_inactive: bool = Field(
        default=False,
        alias="dimInactive",
        description="Reduce opacity of non-active slides",
    )
    show_controls: bool = Field(
        default=True,
        alias="showControls",
        description="Show previous/next navigation arrows",
    )
    controls_position: Literal["overlay", "outside", "gutter"] = Field(
        default="outside",
        alias="controlsPosition",
        description="Position controls over slides (overlay), outside the viewport, or in the dots gutter",
    )
    show_dots: bool = Field(
        default=False,
        alias="showDots",
        description="Show pagination dots",
    )
    pause_on_hover: bool = Field(
        default=True,
        alias="pauseOnHover",
        description="Pause auto-advance or continuous scroll on hover",
    )
    align: Literal["start", "center", "end"] = Field(
        default="start",
        description="Slide alignment within the viewport",
    )
    slides_to_scroll: int = Field(
        default=1,
        alias="slidesToScroll",
        description="Number of slides to advance per step",
    )
    drag: bool = Field(
        default=True,
        description="Allow drag/swipe to navigate",
    )

    def __init__(self, **kwargs: Any) -> None:
        # Marquee defaults to natural sizing unless visible is explicitly set.
        if kwargs.get("continuous") and "visible" not in kwargs:
            kwargs["visible"] = None
        # Fade mode is single-slide only.
        if kwargs.get("effect") == "fade":
            kwargs["visible"] = 1
        super().__init__(**kwargs)

    def to_json(self) -> dict[str, Any]:
        data = super().to_json()
        # Keep explicit visible=None on the wire so the renderer can
        # differentiate it from an omitted value.
        if "visible" in self.model_fields_set and self.visible is None:
            data["visible"] = None
        return data
`,"prefab_ui/components/charts/__init__.py":`"""Chart components — BarChart, LineChart, AreaChart, PieChart, RadarChart, RadialChart, ScatterChart, WaterfallChart, Sparkline.

Built on Recharts + shadcn ChartContainer in the renderer.

**Example:**

\`\`\`python
from prefab_ui.components.charts import BarChart, ChartSeries

BarChart(
    data=[
        {"month": "Jan", "desktop": 186, "mobile": 80},
        {"month": "Feb", "desktop": 305, "mobile": 200},
    ],
    series=[
        ChartSeries(data_key="desktop", label="Desktop"),
        ChartSeries(data_key="mobile", label="Mobile"),
    ],
    x_axis="month",
)

from prefab_ui.components.charts import Sparkline

Sparkline(data=[10, 15, 8, 22, 18, 25, 20])
Sparkline(data=[10, 15, 8, 22], variant="success", fill=True)
\`\`\`
"""

from __future__ import annotations

from prefab_ui.components.charts._shared import ChartSeries, ChartValueFormat
from prefab_ui.components.charts.cartesian import (
    AreaChart,
    BarChart,
    LineChart,
    ScatterChart,
)
from prefab_ui.components.charts.radial import PieChart, RadarChart, RadialChart
from prefab_ui.components.charts.sparkline import (
    Sparkline,
    SparklineCurve,
    SparklineMode,
    SparklineVariant,
)
from prefab_ui.components.charts.waterfall import WaterfallChart

__all__ = [
    "AreaChart",
    "BarChart",
    "ChartSeries",
    "ChartValueFormat",
    "LineChart",
    "PieChart",
    "RadarChart",
    "RadialChart",
    "ScatterChart",
    "Sparkline",
    "SparklineCurve",
    "SparklineMode",
    "SparklineVariant",
    "WaterfallChart",
]
`,"prefab_ui/components/charts/_shared.py":`"""Shared helpers and types used across chart components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field

from prefab_ui.rx import Rx

ChartValueFormat = str


def _contains_reactive_value(value: object) -> bool:
    if isinstance(value, Rx):
        return True
    if isinstance(value, str):
        return "{{" in value and "}}" in value
    if isinstance(value, Mapping):
        return any(_contains_reactive_value(item) for item in value.values())
    if isinstance(value, Sequence):
        return any(_contains_reactive_value(item) for item in value)
    return False


def _is_reactive_chart_data(data: object) -> bool:
    return isinstance(data, (str, Rx)) or _contains_reactive_value(data)


class ChartSeries(BaseModel):
    """Series definition for cartesian charts (Bar, Line, Area).

    Args:
        data_key: Data field to plot.
        label: Display label (defaults to data_key).
        color: CSS color override.
    """

    model_config = {"populate_by_name": True}

    data_key: str = Field(alias="dataKey", description="Data field to plot")
    label: str | None = Field(
        default=None, description="Display label (defaults to dataKey)"
    )
    color: str | None = Field(default=None, description="CSS color override")
`,"prefab_ui/components/charts/cartesian.py":`"""Cartesian chart components — Bar, Line, Area, Scatter."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.components.charts._shared import (
    ChartSeries,
    ChartValueFormat,
    _is_reactive_chart_data,
)
from prefab_ui.rx import RxStr


class BarChart(Component):
    """Bar chart with one or more series.

    Each series is a \`ChartSeries(data_key=..., label=..., color=...)\`
    from \`prefab_ui.components.charts\`. The \`data_key\` selects which
    field in each data row to plot.

    Args:
        data: Row data or reactive interpolation reference.
        series: Series to render as bars.
        x_axis: Data key for x-axis labels.
        x_axis_label: Human-readable title for the category axis.
        y_axis_label: Human-readable value-axis title, hidden when \`show_y_axis=False\`.
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        stacked: Stack bars instead of grouping side-by-side.
        horizontal: Render as horizontal bar chart.
        bar_radius: Corner radius on bars.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data.
        show_grid: Show cartesian grid.
        show_y_axis: Show y-axis with tick labels.
        value_format: Pipe format for value-axis ticks and tooltip values.

    **Example:**

    \`\`\`python
    from prefab_ui.components.charts import BarChart, ChartSeries

    BarChart(
        data=[{"month": "Jan", "a": 10, "b": 20}],
        series=[ChartSeries(data_key="a"), ChartSeries(data_key="b")],
        x_axis="month",
        stacked=True,
        value_format="compact",
    )
    \`\`\`
    """

    type: Literal["BarChart"] = "BarChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    series: list[ChartSeries] = Field(description="Series to render as bars")
    x_axis: str | None = Field(
        default=None, alias="xAxis", description="Data key for x-axis labels"
    )
    x_axis_label: RxStr | None = Field(
        default=None,
        alias="xAxisLabel",
        description="Human-readable title for the category axis",
    )
    y_axis_label: RxStr | None = Field(
        default=None,
        alias="yAxisLabel",
        description="Human-readable title for the value axis",
    )
    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    stacked: bool = Field(default=False, description="Stack bars")
    horizontal: bool = Field(
        default=False, description="Render as horizontal bar chart"
    )
    bar_radius: int = Field(
        default=4, alias="barRadius", description="Corner radius on bars"
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    show_grid: bool = Field(
        default=True, alias="showGrid", description="Show cartesian grid"
    )
    show_y_axis: bool = Field(
        default=True, alias="showYAxis", description="Show y-axis with tick labels"
    )
    value_format: ChartValueFormat = Field(
        default="auto",
        alias="valueFormat",
        description=(
            "Value-axis tick and tooltip value format pipe, such as 'compact', "
            "'currency', or 'percent:1'"
        ),
    )

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and _is_reactive_chart_data(
            self.data
        ):
            self.animate = False
        super().model_post_init(__context)


class LineChart(Component):
    """Line chart with one or more series.

    Series are defined with \`ChartSeries\` from
    \`prefab_ui.components.charts\`.

    Args:
        data: Row data or reactive interpolation reference.
        series: Series to render as lines, or a sole \`{{ ... }}\` template
            (e.g. a visibility-filtered list from state).
        x_axis: Data key for x-axis labels.
        x_axis_label: Human-readable title for the category axis.
        y_axis_label: Human-readable value-axis title, hidden when \`show_y_axis=False\`.
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        curve: Line interpolation style ("linear", "smooth", or "step").
        show_dots: Show dots at data points.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data.
        show_grid: Show cartesian grid.
        show_y_axis: Show y-axis with tick labels.
        value_format: Pipe format for value-axis ticks and tooltip values.

    **Example:**

    \`\`\`python
    from prefab_ui.components.charts import LineChart, ChartSeries

    LineChart(
        data=[{"month": "Jan", "a": 10}],
        series=[ChartSeries(data_key="a")],
        x_axis="month",
        value_format="percent:1",
    )
    \`\`\`
    """

    type: Literal["LineChart"] = "LineChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    series: list[ChartSeries] | RxStr = Field(
        description="Series to render as lines, or \`{{ interpolation }}\` for a filtered list"
    )
    x_axis: str | None = Field(
        default=None, alias="xAxis", description="Data key for x-axis labels"
    )
    x_axis_label: RxStr | None = Field(
        default=None,
        alias="xAxisLabel",
        description="Human-readable title for the category axis",
    )
    y_axis_label: RxStr | None = Field(
        default=None,
        alias="yAxisLabel",
        description="Human-readable title for the value axis",
    )
    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    curve: Literal["linear", "smooth", "step"] = Field(
        default="linear", description="Line interpolation style"
    )
    show_dots: bool = Field(
        default=False, alias="showDots", description="Show dots at data points"
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    show_grid: bool = Field(
        default=True, alias="showGrid", description="Show cartesian grid"
    )
    show_y_axis: bool = Field(
        default=True, alias="showYAxis", description="Show y-axis with tick labels"
    )
    value_format: ChartValueFormat = Field(
        default="auto",
        alias="valueFormat",
        description=(
            "Value-axis tick and tooltip value format pipe, such as 'compact', "
            "'currency', or 'percent:1'"
        ),
    )

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and _is_reactive_chart_data(
            self.data
        ):
            self.animate = False
        super().model_post_init(__context)


class AreaChart(Component):
    """Area chart with one or more series.

    Series are defined with \`ChartSeries\` from
    \`prefab_ui.components.charts\`.

    Args:
        data: Row data or reactive interpolation reference.
        series: Series to render as areas.
        x_axis: Data key for x-axis labels.
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        stacked: Stack areas instead of overlaying.
        curve: Line interpolation style ("linear", "smooth", or "step").
        show_dots: Show dots at data points.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data.
        show_grid: Show cartesian grid.
        show_y_axis: Show y-axis with tick labels.
        value_format: Pipe format for value-axis ticks and tooltip values.

    **Example:**

    \`\`\`python
    from prefab_ui.components.charts import AreaChart, ChartSeries

    AreaChart(
        data=[{"month": "Jan", "a": 10, "b": 20}],
        series=[ChartSeries(data_key="a"), ChartSeries(data_key="b")],
        x_axis="month",
        stacked=True,
        value_format="currency",
    )
    \`\`\`
    """

    type: Literal["AreaChart"] = "AreaChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    series: list[ChartSeries] = Field(description="Series to render as areas")
    x_axis: str | None = Field(
        default=None, alias="xAxis", description="Data key for x-axis labels"
    )
    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    stacked: bool = Field(default=False, description="Stack areas")
    curve: Literal["linear", "smooth", "step"] = Field(
        default="linear", description="Line interpolation style"
    )
    show_dots: bool = Field(
        default=False, alias="showDots", description="Show dots at data points"
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    show_grid: bool = Field(
        default=True, alias="showGrid", description="Show cartesian grid"
    )
    show_y_axis: bool = Field(
        default=True, alias="showYAxis", description="Show y-axis with tick labels"
    )
    value_format: ChartValueFormat = Field(
        default="auto",
        alias="valueFormat",
        description=(
            "Value-axis tick and tooltip value format pipe, such as 'compact', "
            "'currency', or 'percent:1'"
        ),
    )

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and _is_reactive_chart_data(
            self.data
        ):
            self.animate = False
        super().model_post_init(__context)


class ScatterChart(Component):
    """Scatter (or bubble) chart plotting points from shared data.

    Each series references the same dataset and plots (x_axis, y_axis) pairs.
    Optionally set \`z_axis\` to size dots proportionally (bubble chart).

    Args:
        data: Row data or reactive interpolation reference.
        series: Series to render as scatter groups.
        x_axis: Data key for x-axis values.
        y_axis: Data key for y-axis values.
        z_axis: Data key for bubble size (optional).
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data.
        show_grid: Show cartesian grid.

    **Example:**

    \`\`\`python
    ScatterChart(
        data=[
            {"height": 170, "weight": 65, "age": 25},
            {"height": 180, "weight": 80, "age": 30},
        ],
        series=[ChartSeries(data_key="group1", label="Group 1")],
        x_axis="height",
        y_axis="weight",
        z_axis="age",
    )
    \`\`\`
    """

    type: Literal["ScatterChart"] = "ScatterChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    series: list[ChartSeries] = Field(description="Series to render as scatter groups")
    x_axis: str = Field(alias="xAxis", description="Data key for x-axis values")
    y_axis: str = Field(alias="yAxis", description="Data key for y-axis values")
    z_axis: str | None = Field(
        default=None,
        alias="zAxis",
        description="Data key for bubble size (optional)",
    )
    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    show_grid: bool = Field(
        default=True, alias="showGrid", description="Show cartesian grid"
    )

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and _is_reactive_chart_data(
            self.data
        ):
            self.animate = False
        super().model_post_init(__context)
`,"prefab_ui/components/charts/radial.py":`"""Radial chart components — Pie, Radar, Radial."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, StrictStr, model_validator
from typing_extensions import Self

from prefab_ui.components.base import Component
from prefab_ui.components.charts._shared import (
    ChartSeries,
    ChartValueFormat,
    _is_reactive_chart_data,
)
from prefab_ui.rx import Rx, RxStr


class PieChart(Component):
    """Pie or donut chart.

    Args:
        data: Row data or reactive interpolation reference.
        data_key: Numeric value field.
        name_key: Label field.
        aggregate_below: Group slices below this fraction of the original total into Other.
        aggregate_except: Keep these labels individually; group all others into Other. Accepts a reactive list reference.
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        inner_radius: Inner radius in pixels (> 0 for donut).
        show_label: Show labels on slices.
        padding_angle: Gap between slices in degrees.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data or selection.
        value_format: Pipe format for tooltip values.

    Aggregation requires finite non-negative numeric values and distinct value
    and label keys. The options are mutually exclusive. Zero-total cutoff data
    stays unchanged. Existing Other rows join any new Other bucket, preserving
    the first Other row's metadata.

    **Example:**

    \`\`\`python
    PieChart(
        data=[
            {"browser": "Chrome", "visitors": 275},
            {"browser": "Safari", "visitors": 200},
        ],
        data_key="visitors",
        name_key="browser",
        inner_radius=60,
        aggregate_below=0.2,
        value_format="compact",
    )
    \`\`\`
    """

    type: Literal["PieChart"] = "PieChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    data_key: str = Field(alias="dataKey", description="Numeric value field")
    name_key: str = Field(alias="nameKey", description="Label field")
    aggregate_below: float | None = Field(
        default=None,
        alias="aggregateBelow",
        ge=0,
        le=1,
        allow_inf_nan=False,
        strict=True,
        description="Group slices below this fraction of the original total into Other",
    )
    aggregate_except: list[StrictStr] | RxStr | None = Field(
        default=None,
        alias="aggregateExcept",
        description="Keep these labels individually and group other rows into Other",
    )

    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    inner_radius: int = Field(
        default=0, alias="innerRadius", description="Inner radius (>0 for donut)"
    )
    show_label: bool = Field(
        default=False, alias="showLabel", description="Show labels on slices"
    )
    padding_angle: int = Field(
        default=0, alias="paddingAngle", description="Gap between slices in degrees"
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    value_format: ChartValueFormat = Field(
        default="auto",
        alias="valueFormat",
        description="Tooltip value format pipe, such as 'currency' or 'percent:1'",
    )

    @model_validator(mode="after")
    def _validate_aggregation(self) -> Self:
        if self.aggregate_below is None and self.aggregate_except is None:
            return self
        if self.aggregate_below is not None and self.aggregate_except is not None:
            raise ValueError(
                "aggregate_below and aggregate_except are mutually exclusive"
            )
        if self.data_key == self.name_key:
            raise ValueError("Pie aggregation requires different data_key and name_key")
        if isinstance(self.data, list):
            total = 0.0
            reactive = False
            for row in self.data:
                value = row.get(self.data_key)
                if isinstance(value, Rx) or (
                    isinstance(value, str) and "{{" in value and "}}" in value
                ):
                    reactive = True
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        "Pie aggregation requires finite non-negative numeric values"
                    )
                try:
                    finite = math.isfinite(value)
                except OverflowError:
                    finite = False
                if not finite or value < 0:
                    raise ValueError(
                        "Pie aggregation requires finite non-negative numeric values"
                    )
                total += value
            if not reactive and not math.isfinite(total):
                raise ValueError("Pie aggregation requires a finite total")
        return self

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and (
            _is_reactive_chart_data(self.data)
            or _is_reactive_chart_data(self.aggregate_except)
        ):
            self.animate = False
        super().model_post_init(__context)


class RadarChart(Component):
    """Radar (spider) chart with one or more series plotted on radial axes.

    Args:
        data: Row data or reactive interpolation reference.
        series: Series to render as radar areas.
        axis_key: Data key for angular axis labels.
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        filled: Fill radar polygons (False for lines only).
        show_dots: Show dots at vertices.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data.
        show_grid: Show polar grid.

    **Example:**

    \`\`\`python
    RadarChart(
        data=[
            {"subject": "Math", "alice": 120, "bob": 98},
            {"subject": "English", "alice": 98, "bob": 130},
        ],
        series=[ChartSeries(data_key="alice"), ChartSeries(data_key="bob")],
        axis_key="subject",
    )
    \`\`\`
    """

    type: Literal["RadarChart"] = "RadarChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    series: list[ChartSeries] = Field(description="Series to render as radar areas")
    axis_key: str | None = Field(
        default=None, alias="axisKey", description="Data key for angular axis labels"
    )
    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    filled: bool = Field(
        default=True, description="Fill radar polygons (False for lines only)"
    )
    show_dots: bool = Field(
        default=False, alias="showDots", description="Show dots at vertices"
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    show_grid: bool = Field(
        default=True, alias="showGrid", description="Show polar grid"
    )

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and _is_reactive_chart_data(
            self.data
        ):
            self.animate = False
        super().model_post_init(__context)


class RadialChart(Component):
    """Radial bar chart — categorical data as concentric rings.

    Args:
        data: Row data or reactive interpolation reference.
        data_key: Numeric value field.
        name_key: Label field.
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        inner_radius: Inner radius in pixels.
        start_angle: Arc start angle in degrees.
        end_angle: Arc end angle in degrees.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data.
        value_format: Pipe format for tooltip values.

    **Example:**

    \`\`\`python
    RadialChart(
        data=[
            {"browser": "Chrome", "visitors": 275},
            {"browser": "Safari", "visitors": 200},
        ],
        data_key="visitors",
        name_key="browser",
        value_format="compact",
    )
    \`\`\`
    """

    type: Literal["RadialChart"] = "RadialChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    data_key: str = Field(alias="dataKey", description="Numeric value field")
    name_key: str = Field(alias="nameKey", description="Label field")
    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    inner_radius: int = Field(
        default=30, alias="innerRadius", description="Inner radius in pixels"
    )
    start_angle: int = Field(
        default=180, alias="startAngle", description="Arc start angle in degrees"
    )
    end_angle: int = Field(
        default=0, alias="endAngle", description="Arc end angle in degrees"
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    value_format: ChartValueFormat = Field(
        default="auto",
        alias="valueFormat",
        description="Tooltip value format pipe, such as 'currency' or 'percent:1'",
    )

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and _is_reactive_chart_data(
            self.data
        ):
            self.animate = False
        super().model_post_init(__context)
`,"prefab_ui/components/charts/sparkline.py":`"""Sparkline component."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr

SparklineVariant = (
    Literal["default", "success", "warning", "destructive", "info", "muted"] | RxStr
)
SparklineCurve = Literal["linear", "smooth", "step"]
SparklineMode = Literal["line", "bar"]


class Sparkline(Component):
    """Compact inline chart for showing trends at a glance.

    Takes a flat list of numbers and renders a tiny line (or area) chart
    with no axes, labels, or tooltips. Designed to sit inline next to text.

    Args:
        data: Flat list of numeric values or reactive interpolation reference.
        height: Chart height in pixels or a reactive expression (default 24px via CSS).
        variant: Visual variant ("default", "success", "warning", "destructive", "info", "muted").
        indicator_class: Tailwind classes for the line/fill (e.g. "stroke-blue-500").
        fill: Show area fill under the line.
        curve: Line interpolation ("linear", "smooth", or "step").
        stroke_width: Line thickness in pixels.
        mode: Chart mode ("line" or "bar").

    **Example:**

    \`\`\`python
    Sparkline(data=[10, 15, 8, 22, 18, 25, 20])
    Sparkline(data=[10, 15, 8, 22], variant="success", fill=True)
    Sparkline(data=[5, 12, 8, 3, 15], indicator_class="stroke-blue-500")
    Sparkline(data=[5, 12, 8, 3, 15], curve="smooth", css_class="w-24")
    \`\`\`
    """

    type: Literal["Sparkline"] = "Sparkline"
    data: list[int | float] | RxStr = Field(
        description="Flat list of numeric values or \`{{ interpolation }}\` reference",
    )
    height: int | RxStr | None = Field(
        default=None, description="Chart height in pixels (default 24px via CSS)"
    )
    variant: SparklineVariant = Field(
        default="default",
        description="Visual variant: default, success, warning, destructive, info, muted",
    )
    indicator_class: RxStr | None = Field(
        default=None,
        alias="indicatorClass",
        description="Tailwind classes for the line/fill (e.g. 'stroke-blue-500')",
    )
    fill: bool = Field(
        default=False,
        description="Show area fill under the line",
    )
    curve: SparklineCurve = Field(
        default="linear",
        description="Line interpolation: linear, smooth, or step",
    )
    stroke_width: float = Field(
        default=1.5,
        alias="strokeWidth",
        description="Line thickness in pixels",
    )
    mode: SparklineMode = Field(
        default="line",
        description="Chart mode: line or bar",
    )

    def to_json(self) -> dict[str, Any]:
        d = super().to_json()
        if self.variant == "default":
            d.pop("variant", None)
        if self.mode == "line":
            d.pop("mode", None)
        return d
`,"prefab_ui/components/charts/waterfall.py":`"""Waterfall chart component."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.components.charts._shared import (
    ChartValueFormat,
    _is_reactive_chart_data,
)
from prefab_ui.rx import RxStr


class WaterfallChart(Component):
    """Waterfall chart showing how sequential increases and decreases build to a total.

    Each row is either a delta (added to the running total) or a total
    (drawn from zero, resetting the running total for subsequent rows).
    Bars float between the running total before and after each row, colored
    by whether they increase, decrease, or represent a total.

    Args:
        data: Row data or reactive interpolation reference.
        data_key: Data key for each row's value. Positive values increase the running total, negative values decrease it.
        name_key: Data key for bar labels.
        total_key: Data key marking a row as a total (bool). Total bars are drawn from zero instead of stacking on the running total.
        height: Chart height in pixels, or a reactive expression resolving to pixels.
        increase_color: CSS color for increase bars.
        decrease_color: CSS color for decrease bars.
        total_color: CSS color for total bars.
        bar_radius: Corner radius on bars.
        show_connectors: Show dashed bridge lines connecting each bar's ending height to the next bar.
        show_legend: Show legend.
        show_tooltip: Show tooltip on hover.
        animate: Animate transitions. Defaults to \`False\` for reactive data.
        show_grid: Show cartesian grid.
        show_y_axis: Show y-axis with tick labels.
        value_format: Pipe format for value-axis ticks and tooltip values.

    **Example:**

    \`\`\`python
    from prefab_ui.components.charts import WaterfallChart

    WaterfallChart(
        data=[
            {"label": "Starting Cash", "value": 5000, "total": True},
            {"label": "Sales", "value": 3200},
            {"label": "Marketing", "value": -1200},
            {"label": "Payroll", "value": -2500},
            {"label": "Ending Cash", "value": 4500, "total": True},
        ],
        data_key="value",
        name_key="label",
        total_key="total",
    )
    \`\`\`
    """

    type: Literal["WaterfallChart"] = "WaterfallChart"
    data: list[dict[str, Any]] | RxStr = Field(
        description="Row data or \`{{ interpolation }}\` reference"
    )
    data_key: str = Field(
        alias="dataKey",
        description=(
            "Data key for each row's value (positive increases, negative "
            "decreases the running total)"
        ),
    )
    name_key: str = Field(alias="nameKey", description="Data key for bar labels")
    total_key: str | None = Field(
        default=None,
        alias="totalKey",
        description=(
            "Data key marking a row as a total, drawn from zero instead of "
            "stacking on the running total"
        ),
    )
    height: int | RxStr = Field(default=300, description="Chart height in pixels")
    increase_color: str | None = Field(
        default=None, alias="increaseColor", description="CSS color for increase bars"
    )
    decrease_color: str | None = Field(
        default=None, alias="decreaseColor", description="CSS color for decrease bars"
    )
    total_color: str | None = Field(
        default=None, alias="totalColor", description="CSS color for total bars"
    )
    bar_radius: int = Field(
        default=4, alias="barRadius", description="Corner radius on bars"
    )
    show_connectors: bool = Field(
        default=True,
        alias="showConnectors",
        description=(
            "Show dashed bridge lines connecting each bar's ending height "
            "to the next bar"
        ),
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    show_grid: bool = Field(
        default=True, alias="showGrid", description="Show cartesian grid"
    )
    show_y_axis: bool = Field(
        default=True, alias="showYAxis", description="Show y-axis with tick labels"
    )
    value_format: ChartValueFormat = Field(
        default="auto",
        alias="valueFormat",
        description=(
            "Value-axis tick and tooltip value format pipe, such as 'compact', "
            "'currency', or 'percent:1'"
        ),
    )

    def model_post_init(self, __context: Any) -> None:
        if "animate" not in self.model_fields_set and _is_reactive_chart_data(
            self.data
        ):
            self.animate = False
        super().model_post_init(__context)
`,"prefab_ui/components/checkbox.py":`"""Checkbox component for binary choices.

Checkboxes let users select one or more options from a set.

**Example:**

\`\`\`python
from prefab_ui.components import Checkbox, Label

Checkbox(value=True, label="Accept terms")
Checkbox(label="Subscribe to newsletter")

# Access reactive value
agree = Checkbox(label="I agree")
Text(f"Agreed: {agree.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin
from prefab_ui.rx import RxStr


class Checkbox(StatefulMixin, Component):
    """Checkbox input component.

    Args:
        label: Label text to display next to checkbox
        value: Whether checkbox is checked
        name: Form field name
        disabled: Whether checkbox is disabled
        required: Whether checkbox is required
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Checkbox(label="Remember me")
    Checkbox(value=True, label="Agreed")
    Checkbox(label="Enable {{ feature_name }}", value="{{ is_enabled }}")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "checkbox"
    type: Literal["Checkbox"] = "Checkbox"
    label: RxStr | None = Field(default=None, description="Label text")
    value: bool | RxStr = Field(
        default=False, description="Whether checkbox is checked"
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    disabled: bool = Field(default=False, description="Whether checkbox is disabled")
    required: bool = Field(default=False, description="Whether checkbox is required")
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) to execute when checked state changes",
    )

    @property
    def checked(self) -> bool | RxStr:
        """Alias for \`value\` — whether checkbox is checked."""
        return self.value
`,"prefab_ui/components/code.py":`"""Code block display component."""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Code(Component):
    """Code block with optional syntax highlighting.

    Args:
        content: Code content.
        language: Syntax highlighting language.

    **Example:**

    \`\`\`python
    Code("{{ source_code }}", language="python")
    \`\`\`
    """

    type: Literal["Code"] = "Code"
    content: RxStr = Field(description="Code content")
    language: str | None = Field(
        default=None, description="Syntax highlighting language"
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        """Accept content as positional or keyword argument."""
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)
`,"prefab_ui/components/column.py":`"""Column layout container."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import (
    Align,
    ContainerComponent,
    Gap,
    Justify,
    _compile_layout_classes,
    _merge_css_classes,
)


class Column(ContainerComponent):
    """Vertical flex container.

    Stacks children top-to-bottom. Use as a context manager to add
    children declaratively.

    Args:
        gap: Space between children (Tailwind scale, e.g. 2, 4, 6).
        align: Cross-axis alignment — start, center, end, stretch,
            or baseline.
        justify: Main-axis distribution — start, center, end, between,
            around, evenly, or stretch.
        css_class: Additional Tailwind classes (e.g. "p-6 max-w-2xl").

    **Example:**

    \`\`\`python
    with Column(gap=4):
        Heading("Title")
        Text("Body")

    with Column(gap=2, align="center", css_class="p-6"):
        Icon("check")
        Text("Confirmed")
    \`\`\`
    """

    type: Literal["Column"] = "Column"
    gap: Gap = Field(default=None, exclude=True)
    align: Align = Field(default=None, exclude=True)
    justify: Justify = Field(default=None, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        layout = _compile_layout_classes(
            gap=self.gap, align=self.align, justify=self.justify
        )
        self.css_class = _merge_css_classes(layout, self.css_class)
        super().model_post_init(__context)
`,"prefab_ui/components/combobox.py":`"""Combobox — searchable select dropdown.

A filterable dropdown for selecting from large option lists. Options are
defined as \`ComboboxOption\` children, similar to \`Select\`/\`SelectOption\`.

Supports grouping options with \`ComboboxGroup\` and \`ComboboxLabel\`,
and visual dividers with \`ComboboxSeparator\`.

**Example:**

\`\`\`python
from prefab_ui.components import Combobox, ComboboxOption

with Combobox(placeholder="Select a framework...", name="framework"):
    ComboboxOption("Next.js", value="nextjs")
    ComboboxOption("Remix", value="remix")
    ComboboxOption("Astro", value="astro")
    ComboboxOption("SvelteKit", value="sveltekit")

# Access reactive value
combo = Combobox(placeholder="Choose framework...")
Text(f"Selected: {combo.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, overload

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, ContainerComponent, StatefulMixin
from prefab_ui.rx import RxStr


class ComboboxOption(Component):
    """A single option within a Combobox.

    Args:
        label: Display label.
        value: Option value (defaults to lowercased label).
        disabled: Whether the option is disabled.

    **Example:**

    \`\`\`python
    ComboboxOption("Next.js", value="nextjs")
    \`\`\`
    """

    type: Literal["ComboboxOption"] = "ComboboxOption"
    value: RxStr = Field(description="Option value")
    label: RxStr = Field(description="Display label")
    disabled: bool = Field(default=False, description="Whether option is disabled")

    @overload
    def __init__(self, label: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, label: str, **kwargs: Any) -> None: ...

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        if label is not None and "label" not in kwargs:
            kwargs["label"] = label
        if "value" not in kwargs and label is not None:
            kwargs["value"] = label.lower().replace(" ", "-")
        super().__init__(**kwargs)


class ComboboxGroup(ContainerComponent):
    """A group container for related combobox options.

    Children should be \`ComboboxLabel\` and \`ComboboxOption\` components.

    **Example:**

    \`\`\`python
    with ComboboxGroup():
        ComboboxLabel("Planets")
        ComboboxOption("Earth", value="earth")
        ComboboxOption("Mars", value="mars")
    \`\`\`
    """

    type: Literal["ComboboxGroup"] = "ComboboxGroup"


class ComboboxLabel(Component):
    """A label/header for a \`ComboboxGroup\`.

    Args:
        label: Label text.

    **Example:**

    \`\`\`python
    ComboboxLabel("Planets")
    \`\`\`
    """

    type: Literal["ComboboxLabel"] = "ComboboxLabel"
    label: RxStr = Field(description="Label text")

    @overload
    def __init__(self, label: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, label: str, **kwargs: Any) -> None: ...

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        if label is not None and "label" not in kwargs:
            kwargs["label"] = label
        super().__init__(**kwargs)


class ComboboxSeparator(Component):
    """A visual divider between combobox options or groups.

    **Example:**

    \`\`\`python
    ComboboxOption("Earth", value="earth")
    ComboboxSeparator()
    ComboboxOption("Mars", value="mars")
    \`\`\`
    """

    type: Literal["ComboboxSeparator"] = "ComboboxSeparator"


class Combobox(StatefulMixin, ContainerComponent):
    """Searchable select dropdown.

    Children must be \`ComboboxOption\`, \`ComboboxGroup\`,
    \`ComboboxLabel\`, or \`ComboboxSeparator\` components.

    Args:
        placeholder: Placeholder text when no value selected
        search_placeholder: Placeholder text in the search input
        name: State key for the selected value
        disabled: Whether the combobox is disabled
        side: Which side to show the dropdown
        align: Alignment of the dropdown relative to the trigger
        invalid: Whether the combobox is in an error state

    **Example:**

    \`\`\`python
    with Combobox(placeholder="Pick a language...", name="lang"):
        ComboboxOption("Python", value="python")
        ComboboxOption("TypeScript", value="typescript")
        ComboboxOption("Rust", value="rust")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "combobox"
    type: Literal["Combobox"] = "Combobox"
    placeholder: RxStr | None = Field(
        default=None,
        description="Placeholder text shown when no value is selected",
    )
    value: str | None = Field(
        default=None,
        description="Initially selected option value",
    )
    search_placeholder: RxStr | None = Field(
        default=None,
        alias="searchPlaceholder",
        description="Placeholder text in the search input",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    disabled: bool = Field(default=False, description="Whether combobox is disabled")
    side: Literal["top", "right", "bottom", "left"] | None = Field(
        default=None, description="Which side to show the dropdown"
    )
    align: Literal["start", "center", "end"] | None = Field(
        default=None, description="Alignment of the dropdown relative to the trigger"
    )
    invalid: bool = Field(
        default=False, description="Whether the combobox is in an error state"
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) when the selected value changes",
    )
`,"prefab_ui/components/container.py":`"""Responsive container with sensible defaults."""

from __future__ import annotations

from typing import Literal

from prefab_ui.components.base import ContainerComponent


class Container(ContainerComponent):
    """A centered, max-width container with responsive padding.

    Wraps content in Tailwind's \`container\` with automatic horizontal
    centering and padding that scales with the viewport.

    **Example:**

    \`\`\`python
    with Container():
        H1("Dashboard")
        Grid(columns=3):
            ...
    \`\`\`
    """

    type: Literal["Container"] = "Container"
`,"prefab_ui/components/control_flow/__init__.py":`"""Control flow components for conditional and iterative rendering.

These components control *what* renders rather than *how* it looks.
\`ForEach\` repeats children over a list, while \`If\`/\`Elif\`/\`Else\`
express conditional branches that the renderer evaluates at display time.

**Example:**

\`\`\`python
from prefab_ui.components.control_flow import ForEach, If, Else

with ForEach("items"):
    with If("price > 100"):
        Badge("Premium")
    with Else():
        Badge("Standard")
\`\`\`
"""

from prefab_ui.components.control_flow.conditional import Elif, Else, If
from prefab_ui.components.control_flow.foreach import ForEach

__all__ = [
    "Elif",
    "Else",
    "ForEach",
    "If",
]
`,"prefab_ui/components/control_flow/conditional.py":`"""Conditional rendering components: If, Elif, Else.

These components express conditional logic in the Python DSL as natural
siblings, mirroring Python's own if/elif/else syntax:

\`\`\`python
with If("inventory == 0"):
    Alert("Out of stock", variant="destructive")
with Elif("inventory < 10"):
    Alert("Low stock")
with Else():
    Badge("In stock")
\`\`\`

During serialization, the parent container groups consecutive If/Elif/Else
siblings into a single \`Condition\` node in the wire format. These component
types never appear in the JSON directly.
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import Rx, RxStr


class If(ContainerComponent):
    """Conditional branch — renders children when the condition is truthy.

    Args:
        condition: Expression string evaluated against the current state.

    **Example:**

    \`\`\`python
    with If("count > 0"):
        Text("{{ count }} items")
    \`\`\`
    """

    type: Literal["If"] = "If"
    condition: RxStr = Field(description="Expression to evaluate")

    @overload
    def __init__(self, condition: str | Rx, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, condition: str | Rx, **kwargs: Any) -> None: ...

    def __init__(self, condition: str | Rx | None = None, **kwargs: Any) -> None:
        if condition is not None:
            kwargs["condition"] = condition
        super().__init__(**kwargs)


class Elif(ContainerComponent):
    """Alternate conditional branch — must follow an If or another Elif.

    Args:
        condition: Expression string evaluated against the current state.

    **Example:**

    \`\`\`python
    with Elif("count == 0"):
        Text("No items")
    \`\`\`
    """

    type: Literal["Elif"] = "Elif"
    condition: RxStr = Field(description="Expression to evaluate")

    @overload
    def __init__(self, condition: str | Rx, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, condition: str | Rx, **kwargs: Any) -> None: ...

    def __init__(self, condition: str | Rx | None = None, **kwargs: Any) -> None:
        if condition is not None:
            kwargs["condition"] = condition
        super().__init__(**kwargs)


class Else(ContainerComponent):
    """Default branch — renders when no preceding If/Elif matched.

    Takes no arguments beyond children. Must follow an \`If\` or \`Elif\`.

    **Example:**

    \`\`\`python
    with Else():
        Text("Fallback content")
    \`\`\`
    """

    type: Literal["Else"] = "Else"
`,"prefab_ui/components/control_flow/foreach.py":`"""ForEach control-flow component for iterating over lists.

Repeats its children once per item in a data list.  Inside the loop,
\`$item\` refers to the current element and \`$index\` to its position.
Use the context manager form to get a typed handle:

\`\`\`python
from prefab_ui.components.control_flow import ForEach
from prefab_ui.components import Card, CardTitle, Badge

with ForEach("users") as user:
    with Card():
        CardTitle(user.name)
        Badge(user.role)
\`\`\`

The \`user\` variable is an \`Rx("$item")\` reference — attribute access
chains into dot-path expressions like \`{{ $item.name }}\`.
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import INDEX, ITEM, LoopItem, Rx, _generate_key


class ForEach(ContainerComponent):
    """Repeat children for each item in a data list.

    The context manager form auto-captures \`$item\` and \`$index\` into
    scoped \`let\` bindings, so each loop level keeps its own references
    even when nested.

    The returned object supports both simple and destructured usage:

    - \`as item\` -- acts as an Rx for the current item
    - \`as (idx, item)\` -- tuple unpacking (index first, matching enumerate)

    Args:
        key: State path, reactive expression, or \`{{ template }}\` resolving to a list.

    **Example:**

    \`\`\`python
    with ForEach("groups") as (gi, group):
        with ForEach(f"groups.{gi}.todos") as (_, todo):
            Text(f"{todo.name} in {group.name}")

    with ForEach(STATE.items.selectattr("active")) as item:
        Text(item.name)
    \`\`\`
    """

    type: Literal["ForEach"] = "ForEach"
    key: str = Field(description="State path or expression resolving to a list")

    @overload
    def __init__(self, key: str | Rx, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, key: str | Rx, **kwargs: Any) -> None: ...

    def __init__(self, key: str | Rx | None = None, **kwargs: Any) -> None:
        """Accept key as positional or keyword argument."""
        if key is not None:
            kwargs["key"] = key.key if isinstance(key, Rx) else key
        super().__init__(**kwargs)

    def __enter__(self) -> LoopItem:  # type: ignore[override]  # ty:ignore[invalid-method-override]
        """Push onto the component stack and return a scoped loop binding.

        Auto-generates \`let\` bindings that capture \`$item\` and \`$index\`
        under unique names, so nested loops don't shadow each other.
        """
        super().__enter__()
        item_name = _generate_key("_loop")
        index_name = f"{item_name}_idx"
        auto_let: dict[str, Any] = {item_name: ITEM, index_name: INDEX}
        if self.let is not None:
            auto_let.update(self.let)
        object.__setattr__(self, "let", auto_let)
        return LoopItem(item_name, index_name)
`,"prefab_ui/components/dashboard.py":`"""Dashboard layout for explicit cell placement."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import (
    ContainerComponent,
    Gap,
    _compile_layout_classes,
    _merge_css_classes,
)


class Dashboard(ContainerComponent):
    """Explicit-placement grid for dashboard layouts.

    Unlike \`Grid\` (auto-flow), \`Dashboard\` places children at
    specific grid coordinates using \`DashboardItem\` wrappers.
    Positions are **1-indexed** (matching CSS Grid conventions).

    Args:
        columns: Number of grid columns.
        row_height: Height of each row. Integer for pixels, string for any CSS value.
        rows: Fixed number of rows. Omit for auto-expanding rows.
        gap: Gap between grid cells.

    **Example:**

    \`\`\`python
    with Dashboard(columns=12, row_height=120, gap=4):
        with DashboardItem(col=1, row=1, col_span=8, row_span=3):
            LineChart(...)
        with DashboardItem(col=9, row=1, col_span=4, row_span=1):
            Text("Revenue: $42M")
    \`\`\`
    """

    type: Literal["Dashboard"] = "Dashboard"
    columns: int = Field(default=12, description="Number of grid columns.")
    row_height: int | str = Field(
        default=120,
        alias="rowHeight",
        description="Height of each auto-generated row. Integer for pixels, string for any CSS value.",
    )
    rows: int | None = Field(
        default=None,
        description="Fixed number of rows. Omit for auto-expanding rows.",
    )
    gap: Gap = Field(default=None, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        layout = _compile_layout_classes(gap=self.gap)
        self.css_class = _merge_css_classes(layout, self.css_class)
        super().model_post_init(__context)


class DashboardItem(ContainerComponent):
    """A positioned cell within a \`Dashboard\`.

    Specifies where this item sits and how many columns/rows it spans.
    Positions are **1-indexed**.

    Args:
        col: Starting column (1-indexed).
        row: Starting row (1-indexed).
        col_span: Number of columns to span.
        row_span: Number of rows to span.
        z_index: CSS z-index for layering.

    **Example:**

    \`\`\`python
    DashboardItem(col=1, row=1, col_span=4, row_span=2)
    \`\`\`
    """

    type: Literal["DashboardItem"] = "DashboardItem"
    col: int = Field(default=1, description="Starting column (1-indexed).")
    row: int = Field(default=1, description="Starting row (1-indexed).")
    col_span: int = Field(
        default=1, alias="colSpan", description="Number of columns to span."
    )
    row_span: int = Field(
        default=1, alias="rowSpan", description="Number of rows to span."
    )
    z_index: int | None = Field(
        default=None, alias="zIndex", description="CSS z-index for layering."
    )
`,"prefab_ui/components/data_table.py":`"""DataTable — a high-level table with built-in sorting, filtering, pagination.

Built on @tanstack/react-table in the renderer.

**Example:**

\`\`\`python
from prefab_ui.components import DataTable, DataTableColumn

DataTable(
    columns=[
        DataTableColumn(key="name", header="Name", sortable=True),
        DataTableColumn(key="email", header="Email"),
        DataTableColumn(key="role", header="Role"),
    ],
    rows="{{ users }}",
    search=True,
    paginated=True,
)

# DataFrame support — auto-generates columns from df.columns
import pandas as pd
DataTable(rows=pd.DataFrame({"name": ["Alice"], "score": [90]}))
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, _merge_css_classes
from prefab_ui.rx import Rx, RxStr


def _serialize_cell_value(value: Any) -> Any:
    """Serialize a cell value, recursively calling to_json() for Component instances."""
    if isinstance(value, Component):
        return value.to_json()
    return value


class ExpandableRow:
    """A DataTable row that can expand to reveal detail content.

    Wraps a row data dict with a detail Component that renders in a
    full-width sub-row when the user clicks the expand toggle.

    Args:
        data: Column values for the row (same as a plain row dict).
        detail: Component tree shown when the row is expanded.

    **Example:**

    \`\`\`python
    from prefab_ui.components import DataTable, DataTableColumn, ExpandableRow, Text

    DataTable(
        columns=[
            DataTableColumn(key="time", header="Time", sortable=True),
            DataTableColumn(key="title", header="Title"),
        ],
        rows=[
            ExpandableRow(
                {"time": "9:00 AM", "title": "Opening Keynote"},
                detail=Text("This talk covers..."),
            ),
            {"time": "10:30 AM", "title": "Workshop"},
        ],
    )
    \`\`\`
    """

    __slots__ = ("data", "detail")

    def __init__(self, data: dict[str, Any], /, *, detail: Component) -> None:
        self.data = data
        self.detail = detail


DataTableAlign = Literal["left", "center", "right"]

_ALIGN_CSS: dict[str, str] = {
    "left": "text-left",
    "center": "text-center",
    "right": "text-right",
}


class DataTableColumn(BaseModel):
    """Column definition for DataTable."""

    model_config = {"populate_by_name": True}

    key: str = Field(description="Data key to display in this column")
    header: str = Field(description="Column header text")
    sortable: bool = Field(default=False, description="Enable sorting for this column")
    format: str | None = Field(
        default=None,
        description=(
            "Cell format: 'number', 'number:2' (decimals), 'currency', 'currency:EUR',"
            " 'percent', 'percent:1', 'date', 'date:long'"
        ),
    )
    width: str | None = Field(
        default=None,
        description="Column width as CSS value (e.g. '200px', '30%')",
    )
    min_width: str | None = Field(
        default=None,
        alias="minWidth",
        description="Minimum column width as CSS value",
    )
    max_width: str | None = Field(
        default=None,
        alias="maxWidth",
        description="Maximum column width as CSS value",
    )
    align: DataTableAlign | None = Field(
        default=None,
        exclude=True,
        description="Cell text alignment — resolves to cell_class",
    )
    header_class: str | None = Field(
        default=None,
        alias="headerClass",
        description="Tailwind classes for header cells",
    )
    cell_class: str | None = Field(
        default=None,
        alias="cellClass",
        description="Tailwind classes for data cells",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.align is not None:
            css = _ALIGN_CSS[self.align]
            self.cell_class = _merge_css_classes(self.cell_class, css)
            self.header_class = _merge_css_classes(self.header_class, css)


class DataTable(Component):
    """High-level data table with sorting, filtering, and pagination.

    Accepts flat \`columns\` and \`rows\` — the renderer handles the rest.
    Also accepts a pandas, polars, or any DataFrame-like object as \`rows\`.
    Columns are auto-generated from the DataFrame's column names if not provided.

    Rows can be plain dicts or \`ExpandableRow\` instances. Expandable rows
    show a toggle that reveals a full-width detail area with arbitrary content.

    Args:
        columns: Column definitions.
        rows: Row data as a list of dicts/ExpandableRows, a \`{{ template }}\` string, or a DataFrame.
        search: Show a search input above the table.
        search_placeholder: Placeholder text in the search input.
        paginated: Show pagination controls.
        page_size: Rows per page when paginated.
        on_row_click: Action(s) when a row is clicked. \`$event\` is the row dict;
            access row fields with \`$event.<field>\`. Clicking anywhere in the
            row fires the action.

    **Example:**

    \`\`\`python
    DataTable(
        columns=[
            DataTableColumn(key="name", header="Name", sortable=True),
            DataTableColumn(key="email", header="Email"),
        ],
        rows=[
            ExpandableRow(
                {"name": "Alice", "email": "alice@example.com"},
                detail=Column(Text("Senior engineer, joined 2020.")),
            ),
            {"name": "Bob", "email": "bob@example.com"},
        ],
        search=True,
        paginated=True,
    )
    \`\`\`
    """

    type: Literal["DataTable"] = "DataTable"

    @model_validator(mode="before")
    @classmethod
    def _coerce_dataframe(cls, data: Any) -> Any:
        if isinstance(data, dict):
            rows = data.get("rows")
        else:
            return data
        if rows is None or isinstance(rows, (str, Rx)):
            return data
        if hasattr(rows, "columns") and hasattr(rows, "to_dict"):
            if hasattr(rows, "to_dicts"):
                data["rows"] = rows.to_dicts()
            else:
                data["rows"] = rows.to_dict(orient="records")
            if not data.get("columns"):
                data["columns"] = [
                    {"key": str(col), "header": str(col)} for col in rows.columns
                ]
        return data

    columns: list[DataTableColumn] = Field(description="Column definitions")
    rows: list[dict[str, Any] | ExpandableRow] | str | Rx = Field(
        default_factory=list,
        description="Row data, \`{{ interpolation }}\` reference, or DataFrame",
    )
    search: bool = Field(default=False, description="Show search input")
    search_placeholder: RxStr | None = Field(
        default=None,
        alias="searchPlaceholder",
        description="Placeholder text in the search input",
    )
    paginated: bool = Field(default=False, description="Show pagination controls")
    page_size: int = Field(
        default=10, alias="pageSize", description="Rows per page when paginated"
    )
    on_row_click: Action | list[Action] | None = Field(
        default=None,
        alias="onRowClick",
        description=(
            "Action(s) when a row is clicked. $event is the row data dict; access"
            " row fields with $event.<field>. Clicking anywhere in the row fires"
            " the action."
        ),
    )

    def to_json(self) -> dict[str, Any]:
        d = super().to_json()
        if isinstance(self.rows, list):
            serialized: list[dict[str, Any]] = []
            for row in self.rows:
                if isinstance(row, ExpandableRow):
                    cells = {k: _serialize_cell_value(v) for k, v in row.data.items()}
                    cells["_detail"] = row.detail.to_json()
                    serialized.append(cells)
                else:
                    serialized.append(
                        {k: _serialize_cell_value(v) for k, v in row.items()}
                    )
            d["rows"] = serialized
        return d
`,"prefab_ui/components/date_picker.py":`"""DatePicker — popover with a calendar for selecting dates.

**Example:**

\`\`\`python
from prefab_ui.components import DatePicker

DatePicker(placeholder="Select deadline", name="deadline")

# Access reactive value
picker = DatePicker(placeholder="Choose date...")
Text(f"Date: {picker.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin
from prefab_ui.rx import RxStr


class DatePicker(StatefulMixin, Component):
    """Date picker with a popover calendar.

    A button trigger shows the selected date; clicking opens a calendar.

    Args:
        placeholder: Button text when no date is selected.
        value: Initially selected date as an ISO string.
        name: State key for reactive binding. Auto-generated if omitted.
        on_change: Action(s) fired when the date changes.

    **Example:**

    \`\`\`python
    DatePicker(placeholder="Pick a date", name="deadline")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "datepicker"
    type: Literal["DatePicker"] = "DatePicker"
    placeholder: RxStr = Field(
        default="Pick a date",
        description="Button text when no date is selected",
    )
    value: str | None = Field(
        default=None,
        description="Initially selected date (ISO string)",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) when date changes",
    )
`,"prefab_ui/components/dialog.py":`"""Dialog (modal) — overlay with a trigger and content.

The first child becomes the trigger; remaining children become the dialog body.

**Example:**

\`\`\`python
from prefab_ui.components import Dialog, Button, Text, Row
from prefab_ui.actions.mcp import CallTool

with Dialog(title="Confirm Delete", description="This action cannot be undone."):
    Button("Delete", variant="destructive")  # trigger
    Text("Are you sure you want to delete this item?")
    with Row(gap=2):
        Button("Cancel", variant="outline")
        Button("Confirm", on_click=CallTool("delete_item"))
\`\`\`
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import RxStr


class Dialog(ContainerComponent):
    """Modal dialog overlay.

    The first child is the trigger element (what the user clicks to
    open the dialog). All remaining children form the dialog body.

    Args:
        title: Header title displayed at the top of the dialog.
        description: Subtitle text below the title.

    **Example:**

    \`\`\`python
    with Dialog(title="Edit Profile", description="Update your info."):
        Button("Edit")
        with Column(gap=3):
            Input(name="displayName", placeholder="Display name")
            Button("Save", on_click=CallTool("update_profile"))
    \`\`\`
    """

    type: Literal["Dialog"] = "Dialog"
    title: RxStr | None = Field(default=None, description="Dialog header title")
    description: RxStr | None = Field(
        default=None, description="Dialog header description"
    )
    name: str | None = Field(
        default=None,
        description=(
            "State key to bind open/close state. When set, the dialog "
            "can be opened programmatically via SetState(name, True)."
        ),
    )
    dismissible: bool = Field(
        default=True,
        description=(
            "Whether the dialog can be closed by clicking outside "
            "or pressing Escape. When False, the user must use an "
            "explicit close action."
        ),
    )
`,"prefab_ui/components/div.py":`"""Generic div and span containers with no default styling."""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.components.typography import _text_init, _TextComponent
from prefab_ui.rx import RxStr


class Div(ContainerComponent):
    """A bare container with no default styling.

    The Python equivalent of \`<div className="...">\` in React.
    Use when you need a wrapper with custom Tailwind classes that
    Column/Row/Grid don't naturally express.

    Args:
        style: Inline CSS styles as a dict of property/value pairs.

    **Example:**

    \`\`\`python
    with Div(css_class="flex items-center gap-4 px-6 py-4"):
        Badge("deploy", variant="outline")
        P("Deployed v2.4.1")
    \`\`\`
    """

    type: Literal["Div"] = "Div"
    style: dict[str, str] | None = Field(
        default=None, description="Inline CSS styles as a dict of property/value pairs."
    )


class Span(_TextComponent):
    """An inline text element with text modifiers.

    Supports bold, italic, underline, strikethrough, uppercase, lowercase,
    \`code\` for inline code styling, plus arbitrary CSS via \`css_class\`
    or \`style\`.

    Args:
        content: Text content.
        bold: Render text in bold.
        italic: Render text in italic.
        underline: Render text with underline.
        strikethrough: Render text with strikethrough.
        uppercase: Transform text to uppercase.
        lowercase: Transform text to lowercase.
        code: Render as inline \`<code>\` with monospace font.
        style: Inline CSS styles as a dict of property/value pairs.

    **Example:**

    \`\`\`python
    Span("14m ago", css_class="text-sm text-muted-foreground")
    Span("important", bold=True, underline=True)
    Span("pip install prefab-ui", code=True)
    \`\`\`
    """

    type: Literal["Span"] = "Span"
    # Override _TextComponent.code: Span sends it to the renderer (changes <span> to <code>),
    # while other text components just get font-mono via CSS.
    # Keep the Pydantic field non-nullable; inline elements expose it on the wire.
    code: bool = Field(  # ty: ignore[invalid-mutable-override]
        default=False, description="Render as inline code with monospace font"
    )
    # Inline elements deliberately reject block-only text alignment.
    align: None = Field(default=None, exclude=True)  # ty: ignore[invalid-mutable-override]
    style: dict[str, str] | None = Field(
        default=None, description="Inline CSS styles as a dict of property/value pairs."
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class Link(_TextComponent):
    """An inline link that renders as an anchor tag.

    Use inside Text for inline links within prose.

    Args:
        content: Link text.
        href: URL to navigate to.
        target: Link target (\`'_blank'\` for new tab, \`'_self'\` for same tab).
        bold: Render link text in bold.
        italic: Render link text in italic.
        underline: Render link text with underline.
        code: Render as inline code with monospace font.
        style: Inline CSS styles as a dict of property/value pairs.

    **Example:**

    \`\`\`python
    Link("Prefab docs", href="https://prefab.prefect.io")
    Text("Visit ", Link("our docs", href="https://docs.example.com"), " for more.")
    \`\`\`
    """

    type: Literal["Link"] = "Link"
    href: RxStr = Field(description="URL to navigate to")
    target: str | None = Field(
        default="_blank",
        description="Link target: '_blank' (new tab), '_self' (same tab)",
    )
    # Keep the Pydantic field non-nullable; inline elements expose it on the wire.
    code: bool = Field(  # ty: ignore[invalid-mutable-override]
        default=False, description="Render as inline code with monospace font"
    )
    # Inline elements deliberately reject block-only text alignment.
    align: None = Field(default=None, exclude=True)  # ty: ignore[invalid-mutable-override]
    style: dict[str, str] | None = Field(
        default=None, description="Inline CSS styles as a dict of property/value pairs."
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)
`,"prefab_ui/components/dot.py":`"""Colored dot indicator component."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr

DotVariant = (
    Literal[
        "default",
        "secondary",
        "success",
        "warning",
        "destructive",
        "info",
        "muted",
    ]
    | RxStr
)

DotSize = Literal["sm", "default", "lg"]

DotShape = Literal["circle", "square", "rounded"]


class Dot(Component):
    """A colored dot indicator.

    Args:
        variant: Color variant (default, secondary, success, warning, destructive, info, muted).
        size: Dot size (sm, default, lg).
        shape: Dot shape (circle, square, rounded).

    **Example:**

    \`\`\`python
    Dot()
    Dot(variant="success")
    Dot(variant="warning", size="lg")
    Dot(shape="square", css_class="bg-purple-500")
    \`\`\`
    """

    type: Literal["Dot"] = "Dot"
    variant: DotVariant = Field(
        default="default",
        description=(
            "Visual variant: default, secondary, success, warning,"
            " destructive, info, muted"
        ),
    )
    size: DotSize = Field(
        default="default",
        description="Dot size: sm, default, lg",
    )
    shape: DotShape = Field(
        default="circle",
        description="Dot shape: circle, square, rounded",
    )
`,"prefab_ui/components/drop_zone.py":`"""DropZone component for drag-and-drop file uploads.

A styled drag-and-drop area where users can drop files or click to browse.
Reads selected files to base64 and fires \`onChange\` with structured file data.

**Example:**

\`\`\`python
from prefab_ui.components import DropZone
from prefab_ui.actions.mcp import CallTool

DropZone(
    label="Drop files here",
    accept="image/*",
    multiple=True,
    on_change=CallTool("process_images", arguments={"files": "{{ $event }}"}),
)

# Access reactive value
zone = DropZone(label="Drop files", accept="image/*")
Text(f"Files: {zone.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin
from prefab_ui.rx import RxStr


class DropZone(StatefulMixin, Component):
    """Drag-and-drop file upload area.

    Fires \`onChange\` with file data as \`$event\`:
    \`[{name, size, type, data}, ...]\` (always an array, even for single files).

    State value is always \`list[FileUpload]\`, defaulting to \`[]\`.
    When \`multiple=False\`, uploading a new file overwrites the previous one.
    When \`multiple=True\`, files accumulate.

    Args:
        label: Primary prompt text shown in the drop zone.
        description: Secondary text below the label (e.g. file type hints).
        accept: File type filter (e.g. \`"image/*"\`, \`".csv,.xlsx"\`).
        multiple: Allow dropping multiple files.
        max_size: Maximum file size in bytes per file.
        disabled: Whether the drop zone is disabled.
        name: State key for auto-state binding.
        on_change: Action(s) to execute when files are selected.
    """

    _auto_name: ClassVar[str | None] = "dropzone"
    type: Literal["DropZone"] = "DropZone"
    value: list[Any] | None = Field(
        default=None,
        description="Initial file data",
    )
    icon: str | None = Field(
        default=None,
        description="Lucide icon name (kebab-case, e.g. 'cloud-upload'). "
        "Defaults to an upload icon when not specified.",
    )
    label: RxStr | None = Field(
        default=None,
        description="Primary prompt text (e.g. 'Drop files here')",
    )
    description: RxStr | None = Field(
        default=None,
        description="Secondary helper text (e.g. 'PNG, JPG up to 10MB')",
    )
    accept: str | None = Field(
        default=None,
        description="File type filter (e.g. 'image/*', '.csv,.xlsx')",
    )
    multiple: bool = Field(
        default=False,
        description="Allow selecting multiple files",
    )
    max_size: int | None = Field(
        default=None,
        alias="maxSize",
        description="Maximum file size in bytes per file",
    )
    disabled: bool = Field(
        default=False,
        description="Whether the drop zone is disabled",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) to execute when files are selected",
    )
`,"prefab_ui/components/embed.py":`"""Embed external content via iframe."""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Any, Literal

from pydantic import Field, model_validator

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Embed(Component):
    """Embed external content in a sandboxed iframe.

    Accepts either a \`url\` (iframe src) or \`html\` (iframe srcdoc),
    but not both. Use \`url\` for YouTube, Google Maps, and other
    hosted content. Use \`html\` for custom HTML/JS like Three.js
    scenes or Canvas-based visualizations.

    Args:
        url: URL to embed (iframe src).
        html: Raw HTML to embed (iframe srcdoc).
        width: CSS width of the iframe.
        height: CSS height of the iframe.
        sandbox: Iframe sandbox attribute (e.g. \`'allow-scripts allow-same-origin'\`).
        allow: Iframe allow attribute (e.g. \`'fullscreen; autoplay'\`).

    **Example:**

    \`\`\`python
    Embed(url="https://www.youtube.com/embed/dQw4w9WgXcQ")
    Embed(html="<canvas id='c'></canvas><script>/*...*/<\/script>")
    \`\`\`
    """

    type: Literal["Embed"] = "Embed"
    url: RxStr | None = Field(default=None, description="URL to embed (iframe src)")
    html: str | None = Field(default=None, description="HTML to embed (iframe srcdoc)")
    width: str | None = Field(default=None, description="CSS width")
    height: str | None = Field(default=None, description="CSS height")
    sandbox: str | None = Field(
        default=None,
        description="Iframe sandbox attribute (e.g. 'allow-scripts allow-same-origin')",
    )
    allow: str | None = Field(
        default=None,
        description="Iframe allow attribute (e.g. 'fullscreen; autoplay')",
    )

    def __init__(self, url: str | None = None, /, **kwargs: Any) -> None:
        if url is not None and "url" not in kwargs:
            kwargs["url"] = url
        super().__init__(**kwargs)

    @model_validator(mode="after")
    def _exactly_one_source(self) -> Embed:
        if self.url is not None and self.html is not None:
            raise ValueError("Embed requires either 'url' or 'html', not both")
        if self.url is None and self.html is None:
            raise ValueError("Embed requires either 'url' or 'html'")
        return self

    @classmethod
    def from_iframe(cls, iframe_html: str, **kwargs: Any) -> Embed:
        """Create an Embed from a raw \`<iframe>\` HTML snippet.

        Parses the tag attributes and maps them to Embed fields:

        \`\`\`python
        Embed.from_iframe(
            '<iframe src="https://example.com" width="600" height="400"'
            ' allow="fullscreen"></iframe>'
        )
        \`\`\`

        Any \`**kwargs\` override the parsed attributes.
        """
        parsed_attrs: dict[str, str | None] = {}

        class _Parser(HTMLParser):
            def handle_starttag(
                self, tag: str, attrs: list[tuple[str, str | None]]
            ) -> None:
                if tag == "iframe":
                    parsed_attrs.update(attrs)

        _Parser().feed(iframe_html)

        if not parsed_attrs:
            raise ValueError("No <iframe> tag found in the provided HTML")

        embed_kwargs: dict[str, Any] = {}
        for iframe_attr, embed_field in (
            ("src", "url"),
            ("width", "width"),
            ("height", "height"),
            ("allow", "allow"),
            ("sandbox", "sandbox"),
        ):
            value = parsed_attrs.get(iframe_attr)
            if value is not None:
                # Bare numeric dimensions → CSS px
                if embed_field in ("width", "height") and value.isdigit():
                    value = f"{value}px"
                embed_kwargs[embed_field] = value

        embed_kwargs.update(kwargs)
        return cls(**embed_kwargs)
`,"prefab_ui/components/field.py":`"""Composable form field components.

Field groups a label, control, and error message into a single unit. Its
main job is validation styling — when \`invalid\` is set, all text inside
turns red automatically via CSS cascade.

ChoiceCard is a Field subclass that renders as a bordered, clickable card.
Clicking anywhere on the card toggles the wrapped control (Switch, Checkbox,
etc.).

**Form validation:**

\`\`\`python
with Field(invalid=Rx("!destination")):
    Label("Destination")
    Select(name="destination", placeholder="Choose a planet...")
    FieldError("Please select a destination.")
\`\`\`

**Choice card:**

\`\`\`python
with ChoiceCard():
    with FieldContent():
        FieldTitle("Share across devices")
        FieldDescription("Focus is shared across devices.")
    Switch()
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field as PydanticField

from prefab_ui.components.base import Component, ContainerComponent
from prefab_ui.rx import RxStr


class Field(ContainerComponent):
    """Composable form field wrapper.

    Groups a label, control, and error message. Propagates \`data-invalid\`
    to all children via CSS cascade so labels turn red, controls get error
    styling, and error messages appear — without wiring each individually.

    Args:
        invalid: Whether the field is in an error state. Accepts reactive
            expressions like \`Rx("!email")\`.
        disabled: Whether the field is dimmed and non-interactive.

    **Example:**

    \`\`\`python
    with Field(invalid=True):
        Label("Email")
        Input(name="email")
        FieldError("Email is required.")
    \`\`\`
    """

    type: Literal["Field"] = "Field"
    invalid: bool | RxStr = PydanticField(
        default=False, description="Whether the field is in an error state"
    )
    disabled: bool | RxStr = PydanticField(
        default=False, description="Whether the field is dimmed and non-interactive"
    )


class ChoiceCard(Field):
    """Bordered, clickable card for toggle controls.

    A Field subclass that renders as a bordered card with click-anywhere-
    to-toggle behavior. Use FieldContent to group the title and description,
    and place the toggle control (Switch, Checkbox) alongside it.

    Args:
        invalid: Whether the card is in an error state.
        disabled: Whether the card is dimmed and non-interactive.

    **Example:**

    \`\`\`python
    with ChoiceCard():
        with FieldContent():
            FieldTitle("Dark mode")
            FieldDescription("Use dark theme throughout the app.")
        Switch()
    \`\`\`
    """

    # Pydantic subclasses specialize the wire discriminator, not mutable state.
    type: Literal["ChoiceCard"] = "ChoiceCard"  # ty: ignore[invalid-attribute-override]


class FieldTitle(Component):
    """Field heading text.

    Args:
        content: Title text.

    **Example:**

    \`\`\`python
    FieldTitle("Share across devices")
    \`\`\`
    """

    type: Literal["FieldTitle"] = "FieldTitle"
    content: RxStr = PydanticField(description="Title text")

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)


class FieldDescription(Component):
    """Field description text.

    Args:
        content: Description text.

    **Example:**

    \`\`\`python
    FieldDescription("Focus is shared across devices.")
    \`\`\`
    """

    type: Literal["FieldDescription"] = "FieldDescription"
    content: RxStr = PydanticField(description="Description text")

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)


class FieldContent(ContainerComponent):
    """Container that groups title and description in choice card layouts.

    **Example:**

    \`\`\`python
    with FieldContent():
        FieldTitle("Dark mode")
        FieldDescription("Use dark theme throughout the app.")
    \`\`\`
    """

    type: Literal["FieldContent"] = "FieldContent"


class FieldError(Component):
    """Error message text for invalid fields.

    Args:
        content: Error message text.

    **Example:**

    \`\`\`python
    FieldError("Please select a destination.")
    \`\`\`
    """

    type: Literal["FieldError"] = "FieldError"
    content: RxStr = PydanticField(description="Error message text")

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)
`,"prefab_ui/components/form.py":`"""Form component with Pydantic model integration.

Forms group inputs with labels. The \`from_model()\` classmethod generates
a complete form from a Pydantic model's field definitions, using Pydantic
\`Field()\` metadata for labels, descriptions, constraints, and UI hints.

**Example:**

\`\`\`python
from pydantic import BaseModel, Field
from prefab_ui.components import Form

class UserProfile(BaseModel):
    name: str = Field(title="Full Name", min_length=1)
    email: str
    age: int = Field(ge=0, le=150)
    active: bool = True

Form.from_model(UserProfile, on_submit=CallTool("save_profile"))
\`\`\`
"""

from __future__ import annotations

import datetime
import types
from typing import Any, Literal, Union, get_args, get_origin, overload

import annotated_types
from pydantic import BaseModel, Field, SecretStr
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from prefab_ui.actions import Action
from prefab_ui.actions.mcp import CallTool
from prefab_ui.actions.ui import ShowToast
from prefab_ui.components.base import (
    ContainerComponent,
    _compile_layout_classes,
    _merge_css_classes,
    defer,
)


class Form(ContainerComponent):
    """Form container that groups labeled inputs.

    Use \`Form.from_model()\` to auto-generate a form from a Pydantic model,
    or build forms manually with context-manager syntax.

    Args:
        gap: Spacing between form children (Tailwind gap scale).
        on_submit: Action(s) to execute when the form is submitted.

    **Example:**

    \`\`\`python
    with Form():
        Label("Name")
        Input(name="name", placeholder="Your name")
        Button("Submit", on_click=CallTool("save"))
    \`\`\`
    """

    type: Literal["Form"] = "Form"
    gap: int = Field(default=4, exclude=True)
    on_submit: Action | list[Action] | None = Field(
        default=None,
        serialization_alias="onSubmit",
        description="Action(s) to execute when the form is submitted",
    )

    def model_post_init(self, __context: Any) -> None:
        layout = _compile_layout_classes(gap=self.gap)
        self.css_class = _merge_css_classes(layout, self.css_class)
        super().model_post_init(__context)

    @overload
    @classmethod
    def from_model(
        cls,
        model: type[BaseModel],
        *,
        fields_only: Literal[True],
        submit_label: str = "Submit",
        on_submit: Action | list[Action] | None = None,
        defaults: dict[str, Any] | None = None,
        css_class: str | None = None,
    ) -> list[Any]: ...

    @overload
    @classmethod
    def from_model(
        cls,
        model: type[BaseModel],
        *,
        fields_only: Literal[False] = ...,
        submit_label: str = "Submit",
        on_submit: Action | list[Action] | None = None,
        defaults: dict[str, Any] | None = None,
        css_class: str | None = None,
    ) -> Form: ...

    @classmethod
    def from_model(
        cls,
        model: type[BaseModel],
        *,
        fields_only: bool = False,
        submit_label: str = "Submit",
        on_submit: Action | list[Action] | None = None,
        defaults: dict[str, Any] | None = None,
        css_class: str | None = None,
    ) -> Form | list[Any]:
        """Generate a form from a Pydantic model.

        Introspects the model's fields and creates appropriate input
        components for each, using Pydantic \`Field()\` metadata:

        - \`title\` → label text (falls back to humanized field name)
        - \`description\` → placeholder / help text
        - \`min_length\` / \`max_length\` → HTML input constraints
        - \`ge\` / \`le\` / \`gt\` / \`lt\` → number min/max
        - \`json_schema_extra={"ui": {"type": "textarea"}}\` → textarea
        - \`SecretStr\` → password input
        - \`exclude=True\` → skip field

        Type mapping:

        - \`str\` → text input (email/password/tel/url detected by name)
        - \`int\` / \`float\` → number input
        - \`bool\` → checkbox
        - \`datetime.date\` → date input
        - \`datetime.time\` → time input
        - \`datetime.datetime\` → datetime-local input
        - \`Literal[...]\` → select dropdown
        - \`SecretStr\` → password input

        When \`on_submit\` is a single \`CallTool\` with no \`arguments\`,
        arguments are auto-filled from the model's fields under a \`data\`
        key. This enables the self-calling tool pattern:

        \`\`\`python
        Form.from_model(Contact, on_submit=CallTool("create_contact"))
        # auto-generates: arguments={"data": {"name": "{{ name }}", ...}}
        \`\`\`

        A default \`on_error\` toast is added if not already specified.

        When \`fields_only=True\`, only the field components (labeled
        inputs) are created — no \`Form\` wrapper and no submit button.
        The fields auto-parent to whatever context manager is active,
        letting you compose them into custom layouts:

        \`\`\`python
        with Form(on_submit=CallTool("save")):
            with CardContent():
                Form.from_model(Contact, fields_only=True)
            with CardFooter():
                Button("Submit")
        \`\`\`

        Args:
            model: Pydantic model class to generate from.
            fields_only: If True, generate only field components without
                a Form wrapper or submit button. Returns a list of the
                created components.
            submit_label: Text for the submit button.
            on_submit: Action(s) fired on submit. A \`CallTool\` with no
                arguments gets auto-filled from model fields.
            defaults: Runtime values keyed by field name. These override the
                model's class-level \`Field(default=...)\` for this render only,
                letting callers (e.g. LLM agents) pre-populate the form with
                context-specific values. Unknown keys raise \`ValueError\`.
            css_class: Additional CSS classes on the form container.
        """
        from prefab_ui.components.base import _component_stack
        from prefab_ui.components.button import Button

        if defaults:
            unknown = set(defaults) - set(model.model_fields)
            if unknown:
                raise ValueError(
                    f"defaults contains unknown field(s) for "
                    f"{model.__name__}: {sorted(unknown)}"
                )

        if fields_only:
            # Suppress auto-parenting during creation to avoid duplicates
            # (Labels/Inputs would otherwise auto-parent to both the
            # Column AND the outer context). Then manually add the
            # top-level field components to the active context.
            saved_stack = _component_stack.get()
            with defer():
                children: list[Any] = []
                for name, field_info in model.model_fields.items():
                    component = _field_to_component(name, field_info, defaults)
                    if component is not None:
                        children.append(component)

            if saved_stack:
                for child in children:
                    saved_stack[-1].children.append(child)

            return children

        on_submit = _maybe_enrich_tool_call(on_submit, model)

        # Form is created with the stack active so it auto-parents to any
        # outer context manager (e.g. \`with Card(): Form.from_model(...)\`).
        form = cls(on_submit=on_submit, css_class=css_class)

        # Suppress auto-parenting while building internal components so
        # they don't also get auto-added to the outer container.
        with defer():
            children = []

            for name, field_info in model.model_fields.items():
                component = _field_to_component(name, field_info, defaults)
                if component is not None:
                    children.append(component)

            if on_submit is not None:
                children.append(Button(submit_label))

        form.children = children
        return form


def _maybe_enrich_tool_call(
    on_submit: Action | list[Action] | None,
    model: type[BaseModel],
) -> Action | list[Action] | None:
    """Auto-fill CallTool arguments from model fields when empty.

    Only triggers when on_submit is a single CallTool with no arguments.
    Wraps field templates under a \`data\` key so the receiving tool gets
    \`data: Model\` as a single parameter.
    """
    if not isinstance(on_submit, CallTool):
        return on_submit
    if on_submit.arguments:
        return on_submit

    field_templates = {
        name: "{{ " + name + " }}"
        for name in model.model_fields
        if not (model.model_fields[name].exclude)
    }

    kwargs: dict[str, Any] = {
        "tool": on_submit._tool_ref or on_submit.tool,
        "arguments": {"data": field_templates},
    }
    if on_submit.on_success is not None:
        kwargs["on_success"] = on_submit.on_success
    if on_submit.on_error is not None:
        kwargs["on_error"] = on_submit.on_error
    else:
        kwargs["on_error"] = ShowToast("{{ $error }}", variant="error")

    return CallTool(**kwargs)


def _format_date_default(value: Any, kind: type) -> str | None:
    """Serialize a date/time/datetime default to the HTML input format."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if kind is datetime.datetime and isinstance(value, datetime.datetime):
        return value.strftime("%Y-%m-%dT%H:%M")
    if (
        kind is datetime.date
        and isinstance(value, datetime.date)
        and not isinstance(value, datetime.datetime)
    ):
        return value.isoformat()
    if kind is datetime.time and isinstance(value, datetime.time):
        return value.isoformat(timespec="minutes")
    return None


def _humanize(name: str) -> str:
    """Convert snake_case field name to Title Case label."""
    return name.replace("_", " ").title()


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Strip Optional/Union[X, None] wrapper, returning (inner_type, is_optional)."""
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return annotation, False


def _is_literal(annotation: Any) -> bool:
    return get_origin(annotation) is Literal


def _extract_constraints(field_info: FieldInfo) -> dict[str, Any]:
    """Extract numeric and string constraints from Pydantic field metadata."""
    constraints: dict[str, Any] = {}
    for meta in field_info.metadata:
        if isinstance(meta, annotated_types.MinLen):
            constraints["min_length"] = meta.min_length
        elif isinstance(meta, annotated_types.MaxLen):
            constraints["max_length"] = meta.max_length
        elif isinstance(meta, annotated_types.Ge):
            constraints["min"] = meta.ge
        elif isinstance(meta, annotated_types.Le):
            constraints["max"] = meta.le
        elif isinstance(meta, annotated_types.Gt):
            constraints["min"] = meta.gt
        elif isinstance(meta, annotated_types.Lt):
            constraints["max"] = meta.lt
        elif isinstance(meta, annotated_types.MultipleOf):
            constraints["step"] = meta.multiple_of
        elif hasattr(meta, "pattern") and not isinstance(meta, type):
            constraints["pattern"] = meta.pattern
    return constraints


def _get_ui_hints(field_info: FieldInfo) -> dict[str, Any]:
    """Extract UI hints from json_schema_extra."""
    extra = field_info.json_schema_extra
    if isinstance(extra, dict):
        ui = extra.get("ui")  # type: ignore[union-attr]
        if isinstance(ui, dict):
            return ui
    return {}


def _field_to_component(
    name: str,
    field_info: FieldInfo,
    defaults: dict[str, Any] | None = None,
) -> Any:
    """Map a single Pydantic field to the appropriate form component(s)."""
    from prefab_ui.components.checkbox import Checkbox
    from prefab_ui.components.column import Column
    from prefab_ui.components.input import Input
    from prefab_ui.components.label import Label
    from prefab_ui.components.select import Select, SelectOption
    from prefab_ui.components.textarea import Textarea

    annotation = field_info.annotation
    if annotation is None:
        return None

    if field_info.exclude:
        return None

    inner, is_optional = _unwrap_optional(annotation)
    required = not is_optional and field_info.is_required()

    label_text = field_info.title or _humanize(name)
    placeholder = field_info.description or label_text
    if defaults is not None and name in defaults:
        default = defaults[name]
    elif field_info.default is not PydanticUndefined:
        default = field_info.default
    else:
        default = None
    constraints = _extract_constraints(field_info)
    ui_hints = _get_ui_hints(field_info)

    # UI hint override: textarea
    if ui_hints.get("type") == "textarea":
        rows = ui_hints.get("rows")
        value = str(default) if isinstance(default, str) else None
        col = Column(gap=2)
        col.children = [
            Label(label_text, optional=not required),
            Textarea(
                name=name,
                placeholder=placeholder,
                value=value,
                rows=rows,
                required=required,
                min_length=constraints.get("min_length"),
                max_length=constraints.get("max_length"),
            ),
        ]
        return col

    # Literal → Select dropdown
    if _is_literal(inner):
        options = get_args(inner)
        select = Select(name=name, placeholder=placeholder, required=required)
        for opt in options:
            opt_str = str(opt)
            select.children.append(
                SelectOption(
                    value=opt_str,
                    label=_humanize(opt_str),
                    selected=default == opt,
                )
            )
        col = Column(gap=2)
        col.children = [Label(label_text, optional=not required), select]
        return col

    # bool → Checkbox
    if inner is bool:
        initial = bool(default) if default is not None else False
        return Checkbox(label=label_text, name=name, value=initial)

    # SecretStr → password input
    if inner is SecretStr:
        col = Column(gap=2)
        col.children = [
            Label(label_text, optional=not required),
            Input(
                input_type="password",
                name=name,
                placeholder=placeholder,
                required=required,
                min_length=constraints.get("min_length"),
                max_length=constraints.get("max_length"),
            ),
        ]
        return col

    # date/time types → specialized input
    if inner is datetime.date:
        value = _format_date_default(default, datetime.date)
        col = Column(gap=2)
        col.children = [
            Label(label_text, optional=not required),
            Input(input_type="date", name=name, value=value, required=required),
        ]
        return col

    if inner is datetime.time:
        value = _format_date_default(default, datetime.time)
        col = Column(gap=2)
        col.children = [
            Label(label_text, optional=not required),
            Input(input_type="time", name=name, value=value, required=required),
        ]
        return col

    if inner is datetime.datetime:
        value = _format_date_default(default, datetime.datetime)
        col = Column(gap=2)
        col.children = [
            Label(label_text, optional=not required),
            Input(
                input_type="datetime-local",
                name=name,
                value=value,
                required=required,
            ),
        ]
        return col

    # int / float → number input
    if inner in (int, float):
        value = str(default) if default is not None else None
        col = Column(gap=2)
        col.children = [
            Label(label_text, optional=not required),
            Input(
                input_type="number",
                name=name,
                placeholder=placeholder,
                value=value,
                required=required,
                min=constraints.get("min"),
                max=constraints.get("max"),
                step=constraints.get("step"),
            ),
        ]
        return col

    # Skip unsupported complex types (lists, dicts, nested models)
    origin = get_origin(inner)
    if origin in (list, dict, set, frozenset, tuple):
        return None
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        return None

    # str (default) → text input, detect email by field name
    input_type = "text"
    if "email" in name.lower():
        input_type = "email"
    elif "password" in name.lower():
        input_type = "password"
    elif "phone" in name.lower() or "tel" in name.lower():
        input_type = "tel"
    elif "url" in name.lower() or "website" in name.lower():
        input_type = "url"

    value = str(default) if isinstance(default, str) else None
    col = Column(gap=2)
    col.children = [
        Label(label_text, optional=not required),
        Input(
            input_type=input_type,
            name=name,
            placeholder=placeholder,
            value=value,
            required=required,
            min_length=constraints.get("min_length"),
            max_length=constraints.get("max_length"),
            pattern=constraints.get("pattern"),
        ),
    ]
    return col
`,"prefab_ui/components/grid.py":`"""Grid layout container and grid item wrapper."""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import (
    Align,
    ContainerComponent,
    Gap,
    Justify,
    Responsive,
    _compile_layout_classes,
    _merge_css_classes,
)


def _compile_column_template(columns: list[int | str]) -> str:
    """Compile a column list to a CSS grid-template-columns value.

    Integers become \`Nfr\` (fractional units); strings pass through as-is.

        [1, "auto", 1]  → "1fr auto 1fr"
        [2, 1]          → "2fr 1fr"
        ["200px", 1, 1] → "200px 1fr 1fr"
    """
    parts: list[str] = []
    for v in columns:
        if isinstance(v, int):
            parts.append(f"{v}fr")
        else:
            parts.append(v)
    return " ".join(parts)


class Grid(ContainerComponent):
    """Responsive CSS grid container.

    Args:
        columns: Number of columns (1-12), a list of column widths, a
            Responsive mapping, or a dict of breakpoint→column-count.
            Defaults to 3 equal columns. Pass a list for custom widths:

            \`\`\`python
            Grid(columns=[1, "auto", 1])  # 1fr auto 1fr
            \`\`\`

            In a list, integers become fractional units (\`1\` → \`1fr\`)
            and strings pass through (\`"auto"\`, \`"200px"\`).
        min_column_width: Minimum column width for auto-fill responsive
            grids (e.g. \`"16rem"\`). Mutually exclusive with *columns*.
        gap: Gap between children: int, (x, y) tuple, or Responsive.
        css_class: Additional CSS classes to apply.

    **Example:**

    \`\`\`python
    with Grid(columns=3):
        Card(...)
        Card(...)
        Card(...)

    # Custom widths: sidebar + content
    with Grid(columns=[1, 3]):
        Sidebar(...)
        MainContent(...)

    # Responsive: 1 col on mobile, 2 on md, 3 on lg
    with Grid(columns={"default": 1, "md": 2, "lg": 3}):
        Card(...)

    # Auto-fill: as many columns as fit, each ≥ 16rem
    with Grid(min_column_width="16rem"):
        Card(...)
    \`\`\`
    """

    type: Literal["Grid"] = "Grid"
    columns: int | list[int | str] | dict[str, int] | Responsive | None = Field(
        default=None,
        exclude=True,
    )
    column_template: str | None = Field(
        default=None,
        alias="columnTemplate",
        description="CSS grid-template-columns value for custom column widths.",
    )
    min_column_width: str | None = Field(default=None, alias="minColumnWidth")
    gap: Gap = Field(default=None, exclude=True)
    align: Align = Field(default=None, exclude=True)
    justify: Justify = Field(default=None, exclude=True)

    @overload
    def __init__(self, columns: int, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(
        self,
        *,
        columns: int | list[int | str] | dict[str, int] | Responsive,
        **kwargs: Any,
    ) -> None: ...

    @overload
    def __init__(self, *, min_column_width: str, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, **kwargs: Any) -> None: ...

    def __init__(
        self,
        columns: int | list[int | str] | dict[str, int] | Responsive | None = None,
        **kwargs: Any,
    ) -> None:
        if columns is not None:
            kwargs["columns"] = columns
        # Default to 3 columns when neither columns nor min_column_width given
        if columns is None and "min_column_width" not in kwargs:
            kwargs.setdefault("columns", 3)
        super().__init__(**kwargs)

    def model_post_init(self, __context: Any) -> None:
        # List columns → inline style via column_template (not a Tailwind class)
        columns_for_layout: int | dict[str, int] | Responsive | None
        if isinstance(self.columns, list):
            self.column_template = _compile_column_template(self.columns)
            columns_for_layout = None
        else:
            columns_for_layout = self.columns

        layout = _compile_layout_classes(
            gap=self.gap,
            columns=columns_for_layout,
            align=self.align,
            justify=self.justify,
        )
        self.css_class = _merge_css_classes(layout, self.css_class)
        super().model_post_init(__context)


class GridItem(ContainerComponent):
    """A child of \`Grid\` that spans multiple columns or rows.

    Use \`GridItem\` to control how much space a child occupies within
    a \`Grid\`.  Items without a \`GridItem\` wrapper span a single cell.
    Positioning is automatic (CSS auto-placement); use
    \`DashboardItem\` for explicit
    \`col\`/\`row\` coordinates instead.

    Args:
        col_span: Number of columns to span.
        row_span: Number of rows to span.

    **Example:**

    \`\`\`python
    with Grid(columns=4, gap=4):
        with GridItem(col_span=2):
            Card(...)        # spans 2 columns
        Card(...)            # spans 1 column
        with GridItem(col_span=2, row_span=2):
            BigChart(...)    # spans 2x2
    \`\`\`
    """

    type: Literal["GridItem"] = "GridItem"
    col_span: int = Field(
        default=1, alias="colSpan", description="Number of columns to span."
    )
    row_span: int = Field(
        default=1, alias="rowSpan", description="Number of rows to span."
    )
`,"prefab_ui/components/heading.py":`"""Heading display component."""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.typography import _text_init, _TextComponent


class Heading(_TextComponent):
    """Section heading (h1-h4).

    Renders as an HTML heading element. Level 1 is the largest (page
    title), level 4 is the smallest.

    Args:
        content: Heading text. Accepts template expressions.
        level: Heading level — 1 (h1, default), 2 (h2), 3 (h3), or 4 (h4).

    **Example:**

    \`\`\`python
    Heading("Dashboard")
    Heading("Details", level=2)
    Heading("{{ section_title }}", level=3)
    \`\`\`
    """

    type: Literal["Heading"] = "Heading"
    level: Literal[1, 2, 3, 4] = Field(
        default=1, description="Heading level (1=h1, 4=h4)"
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)
`,"prefab_ui/components/histogram.py":`"""Histogram component — auto-bins raw values and renders as a BarChart.

Binning happens in Python at construction time. The renderer receives a
standard BarChart payload with pre-computed bin labels and counts, so no
new React component or Zod schema is needed.

**Example:**

\`\`\`python
from prefab_ui.components import Histogram

Histogram(values=[1, 2, 2, 3, 3, 3, 4, 4, 5])

Histogram(
    values=[10.5, 20.3, 15.7, 30.1, 25.0],
    bins=5,
    color="#4f46e5",
)

Histogram(
    values=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    bin_edges=[0, 3, 7, 10],
)
\`\`\`
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.components.charts import ChartSeries


def _format_edge(value: float) -> str:
    """Format a bin edge as a human-readable string.

    Integers render without decimals; floats keep up to 2 decimal places.
    """
    if value == int(value) and math.isfinite(value):
        return str(int(value))
    return f"{value:.2g}"


def _compute_bins(
    values: list[int | float],
    bins: int,
    bin_edges: list[float] | None,
) -> list[dict[str, Any]]:
    """Compute histogram bin counts from raw values.

    Returns a list of \`{"bin": "lo-hi", "count": n}\` dicts suitable for
    BarChart data.
    """
    if not values:
        return []

    if bin_edges is not None:
        edges = sorted(bin_edges)
    else:
        lo = float(min(values))
        hi = float(max(values))
        if lo == hi:
            edges = [lo, hi + 1]
            bins = 1
        else:
            step = (hi - lo) / bins
            edges = [lo + i * step for i in range(bins)] + [hi]

    n_bins = len(edges) - 1
    counts = [0] * n_bins

    for v in values:
        for i in range(n_bins):
            lower = edges[i]
            upper = edges[i + 1]
            if i == n_bins - 1:
                if lower <= v <= upper:
                    counts[i] += 1
                    break
            else:
                if lower <= v < upper:
                    counts[i] += 1
                    break

    data: list[dict[str, Any]] = []
    for i in range(n_bins):
        label = f"{_format_edge(edges[i])}\\u2013{_format_edge(edges[i + 1])}"
        data.append({"bin": label, "count": counts[i]})

    return data


class Histogram(Component):
    """Histogram that auto-bins raw values and renders as a BarChart.

    The \`values\`, \`bins\`, and \`bin_edges\` fields are consumed during
    construction and excluded from the serialized output. The renderer
    receives a standard BarChart payload.

    Args:
        values: Raw numeric values to bin.
        bins: Number of equal-width bins (ignored when *bin_edges* is set).
        bin_edges: Explicit bin boundaries. Overrides *bins* when provided.
        height: Chart height in pixels.
        show_tooltip: Show tooltip on hover.
        show_legend: Show legend.
        show_grid: Show cartesian grid.
        color: Bar fill color (CSS color string).
        bar_radius: Corner radius on bars.

    **Example:**

    \`\`\`python
    Histogram(values=[1, 2, 2, 3, 3, 3, 4, 4, 5])
    \`\`\`
    """

    type: Literal["BarChart"] = "BarChart"

    values: list[int | float] = Field(exclude=True)
    bins: int = Field(default=10, exclude=True)
    bin_edges: list[float] | None = Field(default=None, exclude=True)

    data: list[dict[str, Any]] = Field(default_factory=list)
    series: list[ChartSeries] = Field(default_factory=list)
    x_axis: str | None = Field(default=None, alias="xAxis")

    height: int = Field(default=300, description="Chart height in pixels")
    show_tooltip: bool = Field(
        default=True, alias="showTooltip", description="Show tooltip on hover"
    )
    animate: bool = Field(
        default=True, description="Animate transitions when data changes"
    )
    show_legend: bool = Field(
        default=True, alias="showLegend", description="Show legend"
    )
    show_grid: bool = Field(
        default=True, alias="showGrid", description="Show cartesian grid"
    )
    color: str | None = Field(default=None, exclude=True)
    bar_radius: int = Field(
        default=4, alias="barRadius", description="Corner radius on bars"
    )

    def model_post_init(self, __context: Any) -> None:
        self.data = _compute_bins(self.values, self.bins, self.bin_edges)
        series_kwargs: dict[str, Any] = {"data_key": "count"}
        if self.color is not None:
            series_kwargs["color"] = self.color
        self.series = [ChartSeries(**series_kwargs)]
        self.x_axis = "bin"
        super().model_post_init(__context)
`,"prefab_ui/components/hover_card.py":`"""HoverCard — rich content panel that appears on hover.

The first child becomes the trigger; remaining children become the content.

**Example:**

\`\`\`python
from prefab_ui.components import HoverCard, Badge, Column, Text, Progress

with HoverCard(open_delay=0):
    Badge("In Orbit")          # trigger
    with Column(gap=2):        # content
        Text("heart-of-gold")
        Progress(value=100, indicator_class="bg-green-500")
\`\`\`
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent


class HoverCard(ContainerComponent):
    """Hover card with rich content.

    First child = trigger, remaining children = content.
    Appears on hover and auto-dismisses on mouse leave.

    Args:
        side: Which side to show the hover card (top, right, bottom, left).
        open_delay: Delay in milliseconds before opening.
        close_delay: Delay in milliseconds before closing.

    **Example:**

    \`\`\`python
    with HoverCard(open_delay=0):
        Badge("Healthy")
        with Column(gap=2):
            Text("weather-api")
            Muted("Uptime: 99.97%")
    \`\`\`
    """

    type: Literal["HoverCard"] = "HoverCard"
    side: Literal["top", "right", "bottom", "left"] | None = Field(
        default=None, description="Which side to show the hover card"
    )
    open_delay: int | None = Field(
        default=None,
        alias="openDelay",
        description="Delay in milliseconds before opening",
    )
    close_delay: int | None = Field(
        default=None,
        alias="closeDelay",
        description="Delay in milliseconds before closing",
    )
`,"prefab_ui/components/icon.py":`"""Icon component for rendering lucide icons by name.

Uses the lucide-react icon library. Pass any icon name in kebab-case.
Browse available icons at https://lucide.dev/icons.

**Example:**

\`\`\`python
from prefab_ui.components import Icon, Button

# Standalone icon
Icon("circle-alert")

# Inside a button (renders inline)
with Button():
    Icon("download")
    "Download file"
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Icon(Component):
    """Renders a lucide icon by name.

    Use the \`size\` prop for sizing — avoid css_class for width/height.
    Browse available icons at https://lucide.dev/icons.

    Args:
        name: Lucide icon name in kebab-case (e.g. "arrow-right",
            "circle-alert"). See https://lucide.dev/icons.
        size: Icon size — "sm" (16px), "default" (16px with standard
            spacing), or "lg" (24px).

    **Example:**

    \`\`\`python
    Icon("check")
    Icon("arrow-right", size="lg")
    \`\`\`
    """

    type: Literal["Icon"] = "Icon"
    name: RxStr = Field(description="Lucide icon name in kebab-case")
    size: Literal["sm", "default", "lg"] = Field(
        default="default",
        description="Icon size variant",
    )

    @overload
    def __init__(self, name: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, name: str, **kwargs: Any) -> None: ...

    def __init__(self, name: str | None = None, **kwargs: Any) -> None:
        if name is not None and "name" not in kwargs:
            kwargs["name"] = name
        super().__init__(**kwargs)
`,"prefab_ui/components/image.py":`"""Image display component."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Image(Component):
    """Image element.

    Args:
        src: Image URL.
        alt: Alt text for accessibility.
        width: CSS width (e.g. \`"200px"\`).
        height: CSS height (e.g. \`"auto"\`).

    **Example:**

    \`\`\`python
    Image(src="{{ avatar_url }}", alt="{{ name }}")
    \`\`\`
    """

    type: Literal["Image"] = "Image"
    src: RxStr = Field(description="Image URL")
    alt: RxStr = Field(default="", description="Alt text")
    width: str | None = Field(default=None, description="CSS width")
    height: str | None = Field(default=None, description="CSS height")
`,"prefab_ui/components/input.py":`"""Input component for text entry.

Text inputs with full form validation styling and dark mode support.

**Example:**

\`\`\`python
from prefab_ui.components import Input, Label

Input(placeholder="Enter your name")
Input(input_type="email", placeholder="you@example.com")
Input(input_type="password", placeholder="••••••••")

# Access reactive value
input_field = Input(placeholder="Type something...")
Text(f"Value: {input_field.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin
from prefab_ui.rx import RxStr

InputType = Literal[
    "text",
    "email",
    "password",
    "number",
    "tel",
    "url",
    "search",
    "date",
    "time",
    "datetime-local",
    "file",
]


class Input(StatefulMixin, Component):
    """Text input field component.

    Args:
        input_type: Input type (text, email, password, etc.)
        placeholder: Placeholder text
        value: Initial value
        name: Form field name
        disabled: Whether input is disabled
        required: Whether input is required
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Input(placeholder="Search...")
    Input(input_type="email", placeholder="Email", required=True)
    Input(input_type="password", value="{{ user_password }}")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "input"
    type: Literal["Input"] = "Input"
    input_type: InputType = Field(
        default="text",
        serialization_alias="inputType",
        description="Input type (text, email, password, etc.)",
    )
    placeholder: RxStr | None = Field(
        default=None,
        description="Placeholder text",
    )
    value: RxStr | None = Field(default=None, description="Input value")
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    disabled: bool = Field(default=False, description="Whether input is disabled")
    read_only: bool = Field(
        default=False,
        serialization_alias="readOnly",
        description="Whether input is read-only (visible and selectable but not editable)",
    )
    required: bool = Field(default=False, description="Whether input is required")
    min_length: int | None = Field(
        default=None,
        serialization_alias="minLength",
        description="Minimum character length",
    )
    max_length: int | None = Field(
        default=None,
        serialization_alias="maxLength",
        description="Maximum character length",
    )
    min: float | None = Field(
        default=None, description="Minimum value (for number inputs)"
    )
    max: float | None = Field(
        default=None, description="Maximum value (for number inputs)"
    )
    step: float | None = Field(
        default=None, description="Step increment (for number inputs)"
    )
    pattern: str | None = Field(
        default=None, description="Regex pattern for validation"
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        serialization_alias="onChange",
        description="Action(s) to execute when value changes",
    )
`,"prefab_ui/components/kbd.py":`"""Kbd — keyboard key indicator."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Kbd(Component):
    """Keyboard key indicator for displaying shortcuts.

    Renders as an inline \`<kbd>\` element with subtle styling.

    Args:
        label: The key label to display (e.g. "⌘", "K", "→", "Ctrl + B").

    **Example:**

    \`\`\`python
    from prefab_ui.components import Kbd, Row

    with Row(gap=1):
        Kbd("⌘")
        Kbd("K")
    \`\`\`
    """

    type: Literal["Kbd"] = "Kbd"
    label: str | RxStr = Field(description="Key label to display")

    def __init__(self, label: str | RxStr = "", **kwargs: Any) -> None:
        kwargs["label"] = label
        super().__init__(**kwargs)
`,"prefab_ui/components/label.py":`"""Label component for form fields.

Labels identify form inputs and provide accessible descriptions.

**Example:**

\`\`\`python
from prefab_ui.components import Label, Input

with Label("Email address"):
    Input(placeholder="you@example.com")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import RxStr


class Label(ContainerComponent):
    """Label element for form fields.

    Args:
        text: Label text (optional if using children)
        for_id: ID of the associated input element
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Label("Username")
    Label("Email", for_id="email-input")

    # With children
    with Label():
        Text("Password")
        Input(input_type="password")
    \`\`\`
    """

    type: Literal["Label"] = "Label"
    text: RxStr | None = Field(default=None, description="Label text")
    for_id: str | None = Field(
        default=None,
        alias="forId",
        description="ID of the associated form field",
    )
    optional: bool = Field(
        default=False,
        description="Whether to show an '(optional)' indicator after the label text",
    )

    @overload
    def __init__(self, text: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, text: str, **kwargs: Any) -> None: ...

    def __init__(self, text: str | None = None, **kwargs: Any) -> None:
        """Accept text as positional or keyword argument."""
        if text is not None:
            kwargs["text"] = text
        super().__init__(**kwargs)
`,"prefab_ui/components/loader.py":`"""Loader activity indicator.

Loaders communicate that something is happening — a request in flight,
content loading, or a background process running.

**Example:**

\`\`\`python
from prefab_ui.components import Loader

Loader()
Loader(variant="dots")
Loader(variant="pulse")
Loader(size="lg")
\`\`\`
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import Component


class Loader(Component):
    """Animated activity indicator.

    Three visual variants convey "something is happening":

    - \`"spin"\` — a rotating arc (default, classic loading spinner)
    - \`"dots"\` — three dots bouncing in sequence (typing / processing)
    - \`"pulse"\` — a pulsing dot (background activity / heartbeat)
    - \`"bars"\` — three vertical bars oscillating (equalizer / processing)
    - \`"ios"\` — segmented circle with chasing opacity (iOS-style)

    Args:
        variant: Animation style — "spin", "dots", "pulse", "bars", or "ios"
        size: Indicator size — "sm", "default", or "lg"

    **Example:**

    \`\`\`python
    Loader()
    Loader(variant="dots")
    Loader(variant="pulse", size="lg")
    Loader(variant="bars")
    Loader(variant="ios")
    \`\`\`
    """

    type: Literal["Loader"] = "Loader"
    variant: Literal["spin", "dots", "pulse", "bars", "ios"] = Field(
        default="spin",
        description="Animation style: spin (rotating arc), dots (bouncing dots), pulse (pulsing dot), bars (oscillating bars), or ios (segmented circle)",
    )
    size: Literal["sm", "default", "lg"] = Field(
        default="default",
        description="Indicator size variant",
    )
`,"prefab_ui/components/markdown.py":`"""Markdown display component."""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Markdown(Component):
    """Render markdown content with full formatting support.

    Supports headings, bold, italic, links, lists, code blocks, and
    template expressions. Useful for displaying rich text from state
    or LLM responses.

    Args:
        content: Markdown string. Supports \`{{ expr }}\` templates.

    **Example:**

    \`\`\`python
    Markdown("# Welcome\\\\n\\\\nHello, **{{ name }}**!")
    Markdown("{{ ai_response }}")
    \`\`\`
    """

    type: Literal["Markdown"] = "Markdown"
    content: RxStr = Field(description="Markdown content")

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)
`,"prefab_ui/components/mermaid.py":`"""Mermaid diagram component."""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Mermaid(Component):
    """Render a Mermaid diagram from a text definition.

    Supports flowcharts, sequence diagrams, state machines, ER diagrams,
    and all other Mermaid diagram types.

    Args:
        chart: Mermaid diagram definition string.

    **Example:**

    \`\`\`python
    Mermaid('''
        graph LR
            A[Start] --> B{Decision}
            B -->|Yes| C[OK]
            B -->|No| D[Cancel]
    ''')
    \`\`\`
    """

    type: Literal["Mermaid"] = "Mermaid"
    chart: RxStr = Field(description="Mermaid diagram definition")

    @overload
    def __init__(self, chart: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, chart: str, **kwargs: Any) -> None: ...

    def __init__(self, chart: str | None = None, **kwargs: Any) -> None:
        """Accept chart as positional or keyword argument."""
        if chart is not None:
            kwargs["chart"] = chart
        super().__init__(**kwargs)
`,"prefab_ui/components/metric.py":`"""Metric/KPI card component for displaying headline numbers with optional deltas.

**Example:**

\`\`\`python
from prefab_ui.components import Metric

Metric(label="Revenue", value="$42M")
Metric(label="Active Users", value=1842, delta="+23.4%", trend="up")
Metric(label="Costs", value="$1.2M", delta="-15%", trend="down", trend_sentiment="positive")
\`\`\`
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr

TrendDirection = Literal["up", "down", "neutral"]
TrendSentiment = Literal["positive", "negative", "neutral"]


class Metric(Component):
    """A metric/KPI display showing a headline number with optional change indicator.

    Args:
        label: The metric name (e.g. "Revenue", "Active Users").
        value: The headline number (e.g. "$42M", 1842, "99.9%").
        description: Optional description text shown below the value.
        delta: Optional change indicator (e.g. "+23.4%", -15, "+$2.3M").
        trend: Arrow direction — "up", "down", or "neutral". If None,
            inferred from delta (positive=up, negative=down, zero=neutral).
        trend_sentiment: Color control — "positive" (green), "negative" (red),
            or "neutral" (muted). If None, inferred: up=positive, down=negative.

    **Example:**

    \`\`\`python
    Metric(label="Revenue", value="$42M", delta="+12%")
    Metric(label="Costs", value="$1.2M", delta="-15%", trend="down", trend_sentiment="positive")
    \`\`\`
    """

    type: Literal["Metric"] = "Metric"
    label: RxStr = Field(description="The metric name")
    value: int | float | RxStr = Field(description="The headline number")
    description: RxStr | None = Field(
        default=None,
        description="Optional description text",
    )
    delta: int | float | RxStr | None = Field(
        default=None,
        description="Change indicator (e.g. '+23.4%', -15)",
    )
    trend: TrendDirection | None = Field(
        default=None,
        description="Arrow direction: 'up', 'down', or 'neutral'. Inferred from delta if None.",
    )
    trend_sentiment: TrendSentiment | None = Field(
        default=None,
        alias="trendSentiment",
        description="Color: 'positive' (green), 'negative' (red), 'neutral' (muted). Inferred from trend if None.",
    )
`,"prefab_ui/components/pages.py":`"""Pages component — multi-page layout driven by state.

Only the active page renders. Navigate by setting state.

**Example:**

\`\`\`python
from prefab_ui.components import Pages, Page, Text, Button
from prefab_ui.actions import SetState

with Pages(name="page", value="home"):
    with Page("Home"):
        Text("Welcome!")
        Button("Go to Settings", on_click=SetState("page", "settings"))
    with Page("Settings"):
        Text("Settings go here.")
        Button("Back", on_click=SetState("page", "home"))

# Access reactive value
pages = Pages()
Text(f"Current page: {pages.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent, StatefulMixin
from prefab_ui.rx import RxStr


class Page(ContainerComponent):
    """A single page within a Pages container.

    Args:
        title: Page identifier / label.
        value: Unique value for this page (defaults to title).

    **Example:**

    \`\`\`python
    with Page("Settings"):
        Text("Settings content.")
    \`\`\`
    """

    type: Literal["Page"] = "Page"
    title: str = Field(description="Page identifier / label")
    value: str | None = Field(
        default=None,
        description="Unique value for this page (defaults to title)",
    )

    @overload
    def __init__(self, title: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, title: str, **kwargs: Any) -> None: ...

    def __init__(self, title: str | None = None, **kwargs: Any) -> None:
        if title is not None and "title" not in kwargs:
            kwargs["title"] = title
        super().__init__(**kwargs)


class Pages(StatefulMixin, ContainerComponent):
    """Multi-page layout — only the active Page renders.

    Control which page shows via the state key matching \`name\`.

    Args:
        value: Initially active page value.
        name: State key for reactive binding. Auto-generated if omitted.

    **Example:**

    \`\`\`python
    with Pages(name="currentPage", value="home"):
        with Page("Home"):
            Text("Home content")
        with Page("Settings"):
            Text("Settings content")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "pages"
    type: Literal["Pages"] = "Pages"
    value: RxStr | None = Field(
        default=None,
        description="Initially active page value",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )

    @property
    def default_value(self) -> RxStr | None:
        """Alias for \`value\` — the initially active page."""
        return self.value
`,"prefab_ui/components/popover.py":`"""Popover — floating content panel triggered by a child element.

The first child becomes the trigger; remaining children become the content.

**Example:**

\`\`\`python
from prefab_ui.components import Popover, Button, Column, Label, Slider

with Popover(title="Settings"):
    Button("Open")          # trigger
    with Column(gap=3):     # content
        Label("Volume")
        Slider(name="volume")
\`\`\`
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import RxStr


class Popover(ContainerComponent):
    """Popover floating panel.

    First child = trigger, remaining children = content.

    Args:
        title: Optional popover header title.
        description: Optional popover description text.
        side: Which side to show the popover (top, right, bottom, left).

    **Example:**

    \`\`\`python
    with Popover(title="Options"):
        Button("Configure")
        with Column(gap=2):
            Label("Setting")
            Input(name="value")
    \`\`\`
    """

    type: Literal["Popover"] = "Popover"
    title: RxStr | None = Field(
        default=None, description="Optional popover header title"
    )
    description: RxStr | None = Field(
        default=None, description="Optional popover description"
    )
    side: Literal["top", "right", "bottom", "left"] | None = Field(
        default=None, description="Which side to show the popover"
    )
`,"prefab_ui/components/progress.py":`"""Progress bar component."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component, _merge_css_classes
from prefab_ui.rx import RxStr

ProgressVariant = (
    Literal["default", "success", "warning", "destructive", "info", "muted"] | RxStr
)

ProgressSize = Literal["sm", "default", "lg"]

ProgressOrientation = Literal["horizontal", "vertical"]


class Progress(Component):
    """A progress bar showing completion status.

    Args:
        value: Current progress value.
        min: Minimum value (default 0).
        max: Maximum value (default 100).
        variant: Visual variant (default, success, warning, destructive, info, muted).
        size: Bar thickness (sm, default, lg).
        target: Target marker position (renders a vertical line at this value).
        indicator_class: Tailwind classes for the indicator bar (e.g. \`"bg-green-500"\`).
        target_class: Tailwind classes for the target marker line.
        orientation: Layout direction (horizontal or vertical).
        gradient: Gradient fill — None inherits theme, True forces on, False forces off.

    **Example:**

    \`\`\`python
    Progress(value=75)
    Progress(value=3, max=10)
    Progress(value=80, variant="success")
    Progress(value=80, indicator_class="bg-green-500")
    Progress(value=60, orientation="vertical")
    \`\`\`
    """

    type: Literal["Progress"] = "Progress"
    value: float | RxStr = Field(
        default=0,
        description="Current progress value",
    )
    min: float | None = Field(default=None, description="Minimum value (default 0)")
    max: float | None = Field(default=None, description="Maximum value (default 100)")
    variant: ProgressVariant = Field(
        default="default",
        description="Visual variant: default, success, warning, destructive, info, muted",
    )
    size: ProgressSize = Field(
        default="default",
        description="Bar thickness: sm (4px), default (6px), lg (10px)",
    )
    target: float | RxStr | None = Field(
        default=None,
        description="Target marker position (renders a vertical line at this value)",
    )
    indicator_class: RxStr | None = Field(
        default=None,
        alias="indicatorClass",
        description="Tailwind classes for the indicator bar (e.g. 'bg-green-500')",
    )
    target_class: RxStr | None = Field(
        default=None,
        alias="targetClass",
        description="Tailwind classes for the target marker line",
    )
    orientation: ProgressOrientation = Field(
        default="horizontal",
        description="Layout direction: horizontal or vertical",
    )
    gradient: bool | None = Field(
        default=None,
        exclude=True,
        description="Gradient fill: None (inherit from theme), True (force on), False (force off)",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.indicator_class is not None or self.gradient is False:
            self.css_class = _merge_css_classes("pf-progress-flat", self.css_class)
        elif self.gradient is True:
            self.css_class = _merge_css_classes("pf-progress-gradient", self.css_class)
        super().model_post_init(__context)

    def to_json(self) -> dict[str, Any]:
        d = super().to_json()
        if self.orientation == "horizontal":
            d.pop("orientation", None)
        return d
`,"prefab_ui/components/radio.py":`"""Radio button components for mutually exclusive choices.

Radio buttons let users select exactly one option from a set.

**Example:**

\`\`\`python
from prefab_ui.components import RadioGroup, Radio

with RadioGroup(name="size"):
    Radio(option="sm", label="Small")
    Radio(option="md", label="Medium", value=True)
    Radio(option="lg", label="Large")

# Access reactive value
group = RadioGroup()
Text(f"Selected: {group.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field, model_validator

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, ContainerComponent, StatefulMixin
from prefab_ui.rx import RxStr


class RadioGroup(StatefulMixin, ContainerComponent):
    """Container for radio button options.

    Args:
        value: Initially selected radio option string
        name: State key and form field name shared by radios in the group
        aria_label: Accessible group name independent of visible text
        aria_labelledby: DOM label IDs that name the group; not a state key
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Label("Theme", id="theme-label")
    with RadioGroup(name="theme", value="light", aria_labelledby="theme-label"):
        Radio(option="light", label="Light")
        Radio(option="dark", label="Dark")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "radiogroup"
    type: Literal["RadioGroup"] = "RadioGroup"
    value: RxStr | None = Field(
        default=None,
        description="Initially selected radio option string",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) to execute when selection changes",
    )


class Radio(StatefulMixin, Component):
    """Radio button input component.

    Args:
        option: Option identifier for this radio within its group
        label: Visible text associated with this radio control
        aria_label: Accessible option name independent of visible text
        aria_labelledby: DOM label IDs that name this option
        value: Whether radio is initially selected
        name: Form field name (usually set by RadioGroup)
        disabled: Whether radio is disabled
        required: Whether radio is required
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Radio(option="yes", label="Yes")
    Radio(option="no", label="No", value=True)
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "radio"
    type: Literal["Radio"] = "Radio"
    option: RxStr = Field(description="Option identifier within the group")
    label: RxStr | None = Field(default=None, description="Label text")
    value: bool | RxStr = Field(default=False, description="Whether radio is selected")
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    disabled: bool = Field(default=False, description="Whether radio is disabled")
    required: bool = Field(default=False, description="Whether radio is required")

    @model_validator(mode="before")
    @classmethod
    def _default_option_from_label(cls, data: Any) -> Any:
        """Default \`option\` from \`label\` if not provided."""
        if isinstance(data, dict) and "option" not in data:
            label = data.get("label")
            if label is not None:
                data["option"] = label
        return data

    @property
    def checked(self) -> bool | RxStr:
        """Alias for \`value\` — whether radio is selected."""
        return self.value
`,"prefab_ui/components/ring.py":`"""Circular progress ring component."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent, _merge_css_classes
from prefab_ui.rx import RxStr

RingVariant = (
    Literal["default", "success", "warning", "destructive", "info", "muted"] | RxStr
)
RingSize = Literal["sm", "default", "lg"]


class Ring(ContainerComponent):
    """A circular progress indicator with an optional centered label.

    Renders an SVG ring that fills clockwise from 12 o'clock based on the
    current value within the min/max range. Accepts children for custom
    center content; when no children are present, \`label\` is shown.

    Args:
        value: Current value (number or template expression).
        min: Minimum value.
        max: Maximum value.
        label: Text displayed in the center of the ring.
        variant: Visual variant (default, success, warning, destructive, info, muted).
        size: Ring size (sm, default, lg).
        thickness: Stroke width of the ring in pixels.
        target: Target marker position (renders a tick mark on the ring).
        indicator_class: Tailwind classes for the filled arc.
        target_class: Tailwind classes for the target marker.
        gradient: Gradient stroke — None inherits theme, True forces on, False forces off.

    **Example:**

    \`\`\`python
    Ring(value=75, label="75%", variant="success")
    Ring(value=3, max=5, label="3/5", variant="info", size="lg")

    with Ring(value=75, variant="success", size="lg"):
        H1("75%")
    \`\`\`
    """

    type: Literal["Ring"] = "Ring"
    value: float | RxStr = Field(
        default=0,
        description="Current value (number or template expression)",
    )
    min: float = Field(default=0, description="Minimum value")
    max: float = Field(default=100, description="Maximum value")
    label: RxStr | None = Field(
        default=None,
        description="Text displayed in the center of the ring",
    )
    variant: RingVariant = Field(
        default="default",
        description="Visual variant: default, success, warning, destructive, info, muted",
    )
    size: RingSize = Field(
        default="default",
        description="Ring size: sm (64px), default (96px), lg (128px)",
    )
    thickness: float = Field(
        default=6,
        description="Stroke width of the ring in pixels",
    )
    target: float | RxStr | None = Field(
        default=None,
        description="Target marker position (renders a tick mark on the ring at this value)",
    )
    indicator_class: RxStr | None = Field(
        default=None,
        alias="indicatorClass",
        description="Tailwind classes for the filled arc (e.g. 'hover:drop-shadow-lg')",
    )
    target_class: RxStr | None = Field(
        default=None,
        alias="targetClass",
        description="Tailwind classes for the target marker",
    )
    gradient: bool | None = Field(
        default=None,
        exclude=True,
        description="Gradient stroke: None (inherit from theme), True (force on), False (force off)",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.gradient is False:
            self.css_class = _merge_css_classes("pf-ring-flat", self.css_class)
        elif self.gradient is True:
            self.css_class = _merge_css_classes("pf-ring-gradient", self.css_class)
        super().model_post_init(__context)
`,"prefab_ui/components/row.py":`"""Row layout container."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import (
    Align,
    ContainerComponent,
    Gap,
    Justify,
    _compile_layout_classes,
    _merge_css_classes,
)


class Row(ContainerComponent):
    """Horizontal flex container.

    Lays children out left-to-right. Best for inline elements like
    badges, icons next to text, or button groups. Children are not
    equal-width — they size to their content.

    For equal-width or proportional layouts (e.g. a row of cards),
    use \`Grid\` instead: \`Grid(columns=3, gap=4)\` gives
    three equal columns without any flex classes.

    Args:
        gap: Space between children (Tailwind scale, e.g. 2, 4, 6).
        align: Cross-axis alignment — start, center, end, stretch,
            or baseline.
        justify: Main-axis distribution — start, center, end, between,
            around, evenly, or stretch.
        css_class: Additional Tailwind classes.

    **Example:**

    \`\`\`python
    with Row(gap=2, align="center"):
        Dot(variant="success")
        Text("Online")

    with Row(gap=4, align="center", justify="between"):
        Text("Label")
        Badge("Status", variant="success")
    \`\`\`
    """

    type: Literal["Row"] = "Row"
    gap: Gap = Field(default=None, exclude=True)
    align: Align = Field(default=None, exclude=True)
    justify: Justify = Field(default=None, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        layout = _compile_layout_classes(
            gap=self.gap, align=self.align, justify=self.justify
        )
        self.css_class = _merge_css_classes(layout, self.css_class)
        super().model_post_init(__context)
`,"prefab_ui/components/select.py":`"""Select component for dropdown choices.

Select dropdowns let users pick from a list of options.

**Example:**

\`\`\`python
from prefab_ui.components import Select, SelectOption

with Select(placeholder="Choose size..."):
    SelectOption(value="sm", label="Small")
    SelectOption(value="md", label="Medium")
    SelectOption(value="lg", label="Large")

# Access reactive value
size_select = Select(placeholder="Pick size...")
Text(f"Selected: {size_select.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, overload

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, ContainerComponent, StatefulMixin
from prefab_ui.rx import RxStr

SelectSize = Literal["sm", "default"]
SelectSide = Literal["top", "right", "bottom", "left"]
SelectAlign = Literal["start", "center", "end"]


class Select(StatefulMixin, ContainerComponent):
    """Select dropdown container.

    Args:
        placeholder: Placeholder text when no option selected
        name: Form field name
        size: Select size ("sm" or "default")
        side: Which side of the trigger the dropdown appears on
        align: Alignment of the dropdown relative to the trigger
        disabled: Whether select is disabled
        required: Whether select is required
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    with Select(placeholder="Pick one...", name="choice"):
        SelectOption(value="a", label="Option A")
        SelectOption(value="b", label="Option B")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "select"
    type: Literal["Select"] = "Select"
    placeholder: RxStr | None = Field(
        default=None,
        description="Placeholder text",
    )
    value: str | None = Field(
        default=None,
        description="Initially selected option value",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    size: SelectSize = Field(default="default", description="Select size (sm, default)")
    side: SelectSide | None = Field(
        default=None,
        description="Which side of the trigger the dropdown appears on",
    )
    align: SelectAlign | None = Field(
        default=None,
        description="Alignment of the dropdown relative to the trigger",
    )
    disabled: bool = Field(default=False, description="Whether select is disabled")
    required: bool = Field(default=False, description="Whether select is required")
    invalid: bool = Field(
        default=False,
        description="Whether select shows error/invalid styling",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) to execute when selection changes",
    )


class SelectGroup(ContainerComponent):
    """Group of related select options with an optional label.

    Use inside a Select to visually group related options with a header.

    Args:
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    with Select(placeholder="Pick a food..."):
        with SelectGroup():
            SelectLabel("Fruits")
            SelectOption(value="apple", label="Apple")
            SelectOption(value="banana", label="Banana")
        with SelectGroup():
            SelectLabel("Vegetables")
            SelectOption(value="carrot", label="Carrot")
            SelectOption(value="broccoli", label="Broccoli")
    \`\`\`
    """

    type: Literal["SelectGroup"] = "SelectGroup"


class SelectLabel(Component):
    """Label for a group of select options.

    Renders a non-selectable header within a SelectGroup.

    Args:
        label: Display text for the group header
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    SelectLabel("Fruits")
    \`\`\`
    """

    type: Literal["SelectLabel"] = "SelectLabel"
    label: RxStr = Field(description="Group label text")

    @overload
    def __init__(self, label: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, label: str, **kwargs: Any) -> None: ...

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        """Accept label as positional or keyword argument."""
        if label is not None:
            kwargs["label"] = label
        super().__init__(**kwargs)


class SelectSeparator(Component):
    """Visual separator between items or groups in a Select dropdown.

    Renders a horizontal divider line in the dropdown menu to visually
    separate sections of options.

    Args:
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    with Select(placeholder="Pick one..."):
        SelectOption(value="a", label="Option A")
        SelectSeparator()
        SelectOption(value="b", label="Option B")
    \`\`\`
    """

    type: Literal["SelectSeparator"] = "SelectSeparator"


class SelectOption(Component):
    """Select dropdown option.

    Args:
        value: Option value
        label: Display text
        selected: Whether option is initially selected
        disabled: Whether option is disabled
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    SelectOption(value="yes", label="Yes")
    SelectOption(value="no", label="No", selected=True)
    \`\`\`
    """

    type: Literal["SelectOption"] = "SelectOption"
    value: RxStr = Field(description="Option value")
    label: RxStr = Field(description="Display text")
    selected: bool = Field(default=False, description="Whether option is selected")
    disabled: bool = Field(default=False, description="Whether option is disabled")

    @overload
    def __init__(self, label: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, label: str, **kwargs: Any) -> None: ...

    def __init__(self, label: str | None = None, **kwargs: Any) -> None:
        """Accept label as positional or keyword argument."""
        if label is not None:
            kwargs["label"] = label
        super().__init__(**kwargs)
`,"prefab_ui/components/separator.py":`"""Separator component for visual dividers.

Separators create visual divisions between content sections.

**Example:**

\`\`\`python
from prefab_ui.components import Separator

Separator()
Separator(orientation="vertical")
Separator(spacing=4)
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component, _merge_css_classes

SeparatorOrientation = Literal["horizontal", "vertical"]


class Separator(Component):
    """Visual divider component.

    Args:
        orientation: Separator direction (horizontal or vertical)
        spacing: Space around the separator (Tailwind spacing scale).
            Adds vertical margin for horizontal separators and horizontal
            margin for vertical separators.
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Separator()  # Horizontal by default
    Separator(orientation="vertical")
    Separator(spacing=4)  # Extra breathing room
    \`\`\`
    """

    type: Literal["Separator"] = "Separator"
    orientation: SeparatorOrientation = Field(
        default="horizontal", description="Separator orientation"
    )
    spacing: int | None = Field(
        default=None,
        exclude=True,
        description="Space around the separator (Tailwind spacing scale)",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.spacing is not None:
            direction = "mx" if self.orientation == "vertical" else "my"
            self.css_class = _merge_css_classes(
                f"{direction}-{self.spacing}", self.css_class
            )
        super().model_post_init(__context)
`,"prefab_ui/components/slider.py":`"""Slider component for range input.

Sliders let users select a numeric value from a range. Set \`range=True\`
for a two-thumb range slider that emits \`[min, max]\` values.

**Example:**

\`\`\`python
from prefab_ui.components import Slider

Slider(min=0, max=100, value=50)
Slider(min=0, max=10, step=0.5, value=5)
Slider(min=0, max=100, value=[20, 80], range=True)

# Styled slider with variant
Slider(min=0, max=100, value=75, variant="success")

# Vertical slider
Slider(min=0, max=100, value=50, orientation="vertical")

# Bar-style handle
Slider(min=0, max=100, value=50, handle_style="bar")

# Access reactive value
slider = Slider(min=0, max=100, value=50)
Text(f"Value: {slider.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin, _merge_css_classes
from prefab_ui.rx import RxStr

SliderVariant = (
    Literal["default", "success", "warning", "destructive", "info", "muted"] | RxStr
)

SliderSize = Literal["sm", "default", "lg"]

SliderHandleStyle = Literal["circle", "bar"]

SliderOrientation = Literal["horizontal", "vertical"]


class Slider(StatefulMixin, Component):
    """Range slider input component.

    When \`range=True\`, renders two thumbs for selecting a range. The
    \`value\` field accepts a \`[low, high]\` list and \`on_change\`
    emits the pair as \`[low, high]\`.

    Args:
        min: Minimum value
        max: Maximum value
        value: Initial value (number, or [low, high] list when range=True)
        step: Step increment
        range: Enable two-thumb range selection
        name: Form field name
        disabled: Whether slider is disabled
        variant: Visual variant for the filled track
        indicator_class: Custom CSS classes for the filled track
        orientation: Layout direction (horizontal or vertical)
        handle_style: Thumb shape (circle or bar)
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Slider(min=0, max=100, value=50)
    Slider(min=0, max=1, step=0.1, value=0.5)
    Slider(min=0, max=100, value=[20, 80], range=True)
    Slider(min=0, max=100, value=75, variant="success")
    Slider(min=0, max=100, value=50, orientation="vertical")
    Slider(min=0, max=100, value=50, handle_style="bar")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "slider"
    type: Literal["Slider"] = "Slider"
    min: float = Field(default=0, description="Minimum value")
    max: float = Field(default=100, description="Maximum value")
    value: float | list[float] | RxStr | None = Field(
        default=None,
        description="Initial value (number, or [low, high] list when range=True)",
    )
    step: float | None = Field(default=None, description="Step increment")
    range: bool = Field(default=False, description="Enable two-thumb range selection")
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    disabled: bool = Field(default=False, description="Whether slider is disabled")
    variant: SliderVariant = Field(
        default="default",
        description="Visual variant for the filled track: default, success, warning, destructive, info, muted",
    )
    size: SliderSize = Field(
        default="default",
        description="Track thickness: sm (4px), default (6px), lg (10px)",
    )
    indicator_class: RxStr | None = Field(
        default=None,
        alias="indicatorClass",
        description="Tailwind classes for the filled track (e.g. 'bg-green-500')",
    )
    orientation: SliderOrientation = Field(
        default="horizontal",
        description="Layout direction: horizontal or vertical",
    )
    handle_style: SliderHandleStyle = Field(
        default="circle",
        alias="handleStyle",
        description="Thumb shape: circle (default round) or bar (tall rounded rectangle)",
    )
    handle_class: RxStr | None = Field(
        default=None,
        alias="handleClass",
        description="Tailwind classes for the thumb (e.g. 'bg-blue-500')",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) to execute when value changes",
    )
    gradient: bool | None = Field(
        default=None,
        exclude=True,
        description="Gradient fill: None (inherit from theme), True (force on), False (force off)",
    )

    def model_post_init(self, __context: Any) -> None:
        if self.indicator_class is not None or self.gradient is False:
            self.css_class = _merge_css_classes("pf-slider-flat", self.css_class)
        elif self.gradient is True:
            self.css_class = _merge_css_classes("pf-slider-gradient", self.css_class)
        if self.step is not None and isinstance(self.value, (int, float)):
            self.value = self._snap(self.value)
        elif self.step is not None and isinstance(self.value, list):
            self.value = [self._snap(v) for v in self.value]
        super().model_post_init(__context)

    def _snap(self, v: float) -> float:
        assert self.step is not None
        snapped = round((v - self.min) / self.step) * self.step + self.min
        return max(self.min, min(self.max, snapped))

    def to_json(self) -> dict[str, Any]:
        d = super().to_json()
        if not self.range:
            d.pop("range", None)
        if self.variant == "default":
            d.pop("variant", None)
        if self.orientation == "horizontal":
            d.pop("orientation", None)
        if self.handle_style == "circle":
            d.pop("handleStyle", None)
        return d
`,"prefab_ui/components/slot.py":`"""Dynamic view slot — renders a component tree from state."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import ContainerComponent


class Slot(ContainerComponent):
    """Render a component tree stored in state.

    \`Slot\` is a named placeholder in your layout. When the state key
    contains a component tree, Slot renders it. When the state key is
    empty, Slot renders its children as fallback content.

    Args:
        name: State key containing the component tree to render.

    **Example:**

    \`\`\`python
    with Slot("detail_view"):
        Text("Select an item to see details")

    Button(
        "Load Details",
        on_click=CallTool(
            "get_detail",
            on_success=SetState("detail_view", RESULT),
        ),
    )
    \`\`\`
    """

    type: Literal["Slot"] = "Slot"
    name: str = Field(description="State key containing the component tree to render.")

    def __init__(self, name: str, **kwargs: Any) -> None:
        kwargs["name"] = name
        super().__init__(**kwargs)
`,"prefab_ui/components/svg.py":`"""Inline SVG component."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Svg(Component):
    """Inline SVG element.

    Content is sanitized in the renderer to strip scripts and event
    handlers, making it safe to render user- or LLM-generated SVG.

    Args:
        content: SVG markup string.
        width: CSS width (e.g. \`"100px"\`).
        height: CSS height (e.g. \`"100px"\`).

    **Example:**

    \`\`\`python
    Svg('<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="40"/></svg>')
    \`\`\`
    """

    type: Literal["Svg"] = "Svg"
    content: RxStr = Field(description="SVG markup")
    width: str | None = Field(default=None, description="CSS width")
    height: str | None = Field(default=None, description="CSS height")

    def __init__(self, content: str | None = None, /, **kwargs: Any) -> None:
        if content is not None and "content" not in kwargs:
            kwargs["content"] = content
        super().__init__(**kwargs)
`,"prefab_ui/components/switch.py":`"""Switch component for toggle controls.

Switches provide an alternative to checkboxes for on/off states.

**Example:**

\`\`\`python
from prefab_ui.components import Switch

Switch(label="Enable notifications", value=True)
Switch(label="Dark mode", size="sm")

# Access reactive value
toggle = Switch(label="Enable feature")
Text(f"Enabled: {toggle.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin
from prefab_ui.rx import RxStr

SwitchSize = Literal["sm", "default"]


class Switch(StatefulMixin, Component):
    """Toggle switch component.

    Args:
        label: Label text to display next to switch
        value: Whether switch is on
        size: Switch size ("sm" or "default")
        name: Form field name
        disabled: Whether switch is disabled
        required: Whether switch is required
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Switch(label="Enabled")
    Switch(value=True, label="Active", size="sm")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "switch"
    type: Literal["Switch"] = "Switch"
    label: RxStr | None = Field(default=None, description="Label text")
    value: bool | RxStr = Field(default=False, description="Whether switch is on")
    size: SwitchSize = Field(default="default", description="Switch size (sm, default)")
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    disabled: bool = Field(default=False, description="Whether switch is disabled")
    required: bool = Field(default=False, description="Whether switch is required")
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) to execute when toggled",
    )

    @property
    def checked(self) -> bool | RxStr:
        """Alias for \`value\` — whether switch is on."""
        return self.value
`,"prefab_ui/components/table.py":`"""Table components following shadcn/ui conventions.

Tables display structured data in rows and columns.

**Example:**

\`\`\`python
from prefab_ui.components import (
    Table, TableHeader, TableBody, TableRow, TableHead, TableCell, TableCaption
)

with Table():
    TableCaption("Recent orders")
    with TableHeader():
        with TableRow():
            TableHead("Order")
            TableHead("Status")
            TableHead("Amount")
    with TableBody():
        with TableRow():
            TableCell("ORD-001")
            TableCell("Shipped")
            TableCell("$250.00")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import Component, ContainerComponent
from prefab_ui.rx import RxStr


class Table(ContainerComponent):
    """Table container.

    Use TableHeader, TableBody, TableRow, TableHead, and TableCell to build
    structured table layouts.
    """

    type: Literal["Table"] = "Table"


class TableHeader(ContainerComponent):
    """Table header section containing header rows."""

    type: Literal["TableHeader"] = "TableHeader"


class TableBody(ContainerComponent):
    """Table body section containing data rows."""

    type: Literal["TableBody"] = "TableBody"


class TableFooter(ContainerComponent):
    """Table footer section."""

    type: Literal["TableFooter"] = "TableFooter"


class TableRow(ContainerComponent):
    """A single table row containing cells."""

    type: Literal["TableRow"] = "TableRow"


class TableHead(ContainerComponent):
    """A header cell within a TableRow.

    Args:
        content: Header text (alternative to children).

    **Example:**

    \`\`\`python
    TableHead("Name")
    \`\`\`
    """

    type: Literal["TableHead"] = "TableHead"
    content: RxStr | None = Field(
        default=None,
        description="Header text (alternative to children)",
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str | None = None, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None and "content" not in kwargs:
            kwargs["content"] = content
        super().__init__(**kwargs)


class TableCell(ContainerComponent):
    """A data cell within a TableRow.

    Can contain text or arbitrary child components.

    Args:
        content: Cell text (alternative to children).

    **Example:**

    \`\`\`python
    TableCell("$250.00")
    # or with children:
    with TableCell():
        Badge("Active", variant="success")
    \`\`\`
    """

    type: Literal["TableCell"] = "TableCell"
    content: RxStr | None = Field(
        default=None,
        description="Cell text (alternative to children)",
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str | None = None, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None and "content" not in kwargs:
            kwargs["content"] = content
        super().__init__(**kwargs)


class TableCaption(Component):
    """Table caption text.

    Args:
        content: Caption text.

    **Example:**

    \`\`\`python
    TableCaption("A list of recent invoices")
    \`\`\`
    """

    type: Literal["TableCaption"] = "TableCaption"
    content: RxStr = Field(description="Caption text")

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None and "content" not in kwargs:
            kwargs["content"] = content
        super().__init__(**kwargs)
`,"prefab_ui/components/tabs.py":`"""Tabs component for switching between panels of content.

**Example:**

\`\`\`python
from prefab_ui.components import Tabs, Tab, Text

with Tabs(value="general"):
    with Tab("General"):
        Text("General settings here.")
    with Tab("Advanced"):
        Text("Advanced settings here.")

# Access reactive value
tabs = Tabs()
Text(f"Active tab: {tabs.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal, overload

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import ContainerComponent, StatefulMixin
from prefab_ui.rx import RxStr

TabsVariant = Literal["default", "line"] | RxStr
TabsOrientation = Literal["horizontal", "vertical"]


class Tab(ContainerComponent):
    """A single tab panel within a Tabs container.

    The \`title\` appears in the tab trigger; children are the panel content.

    Args:
        title: Tab trigger label.
        value: Unique value for this tab (defaults to title).
        disabled: Disable this tab.

    **Example:**

    \`\`\`python
    with Tab("Settings"):
        Text("Content shown when this tab is active.")
    \`\`\`
    """

    type: Literal["Tab"] = "Tab"
    title: RxStr = Field(description="Tab trigger label")
    value: str | None = Field(
        default=None,
        description="Unique value for this tab (defaults to title)",
    )
    disabled: bool = Field(default=False, description="Disable this tab")

    @overload
    def __init__(self, title: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, title: str, **kwargs: Any) -> None: ...

    def __init__(self, title: str | None = None, **kwargs: Any) -> None:
        if title is not None and "title" not in kwargs:
            kwargs["title"] = title
        super().__init__(**kwargs)


class Tabs(StatefulMixin, ContainerComponent):
    """Tab container — children must be \`Tab\` components.

    Args:
        variant: Visual style — \`'default'\` (pill) or \`'line'\` (underline).
        value: Value of the initially active tab.
        name: State key for reactive binding. Auto-generated if omitted.
        orientation: Layout direction — \`'horizontal'\` or \`'vertical'\`.
        on_change: Action(s) fired after the active tab updates its named state.

    **Example:**

    \`\`\`python
    from prefab_ui.actions import SetState
    from prefab_ui.components import Tab, Tabs, Text

    with Tabs(name="section", value="general",
              on_change=SetState("last_section", "{{ section }}")):
        with Tab("General", value="general"):
            Text("General settings")
        with Tab("Advanced", value="advanced"):
            Text("Advanced settings")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "tabs"
    type: Literal["Tabs"] = "Tabs"
    variant: TabsVariant = Field(
        default="default",
        description="Visual style — 'default' (pill) or 'line' (underline)",
    )
    value: RxStr | None = Field(
        default=None,
        description="Value of the initially active tab",
    )
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    orientation: TabsOrientation = Field(
        default="horizontal",
        description="Layout direction — 'horizontal' (default) or 'vertical'",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        alias="onChange",
        description="Action(s) when the active tab changes",
    )

    @property
    def default_value(self) -> RxStr | None:
        """Alias for \`value\` — the initially active tab."""
        return self.value
`,"prefab_ui/components/text.py":`"""Text display component."""

from __future__ import annotations

import contextlib
from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.components.typography import _TextComponent
from prefab_ui.rx import Rx


class Text(_TextComponent):
    """Body text component with inline formatting support.

    Accepts a single string for plain text, or mixed positional args
    of strings and inline components (Span, Link) for rich text.

    Args:
        content: Text content (positional or keyword).
        bold: Render text in bold.
        italic: Render text in italic.
        underline: Render text with underline.
        strikethrough: Render text with strikethrough.
        uppercase: Transform text to uppercase.
        lowercase: Transform text to lowercase.
        code: Render text in monospace font.
        align: Horizontal text alignment.

    **Example:**

    \`\`\`python
    Text("Hello, {{ name }}!")

    Text("Click ", Span("here", bold=True), " to continue")
    \`\`\`
    """

    type: Literal["Text"] = "Text"
    children: list[Any] | None = Field(default=None, exclude=True)

    def __init__(self, *args: str | Component, **kwargs: Any) -> None:
        if (
            len(args) == 1
            and isinstance(args[0], (str, Rx))
            and "children" not in kwargs
        ):
            kwargs["content"] = args[0]
            super().__init__(**kwargs)
        elif args:
            from prefab_ui.components.base import _component_stack
            from prefab_ui.components.div import Span

            # Suppress the component stack while creating wrapper Spans
            # so they don't get captured by an enclosing container.
            saved_stack = _component_stack.get()
            _component_stack.set(None)
            try:
                children = []
                for arg in args:
                    if isinstance(arg, (str, Rx)):
                        children.append(Span(arg))
                    else:
                        # Remove from parent container since Text owns it now
                        if saved_stack:
                            parent = saved_stack[-1]
                            with contextlib.suppress(ValueError):
                                parent.children.remove(arg)
                        children.append(arg)
            finally:
                _component_stack.set(saved_stack)
            kwargs.setdefault("content", "")
            kwargs["children"] = children
            super().__init__(**kwargs)
        else:
            super().__init__(**kwargs)

    def to_json(self) -> dict[str, Any]:
        d = super().to_json()
        if self.children:
            d["children"] = [
                c.to_json() if hasattr(c, "to_json") else c for c in self.children
            ]
            d.pop("content", None)
        return d
`,"prefab_ui/components/textarea.py":`"""Textarea component for multi-line text entry.

Multi-line text inputs with auto-sizing and form validation styling.

**Example:**

\`\`\`python
from prefab_ui.components import Textarea, Label

Textarea(placeholder="Enter your message...")
Textarea(rows=5, placeholder="Feedback")

# Access reactive value
textarea = Textarea(placeholder="Your feedback...")
Text(f"Comment: {textarea.rx}")
\`\`\`
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from prefab_ui.actions import Action
from prefab_ui.components.base import Component, StatefulMixin
from prefab_ui.rx import RxStr


class Textarea(StatefulMixin, Component):
    """Multi-line text input component.

    Args:
        placeholder: Placeholder text
        value: Initial value
        name: Form field name
        rows: Number of visible text rows
        disabled: Whether textarea is disabled
        required: Whether textarea is required
        css_class: Additional CSS classes

    **Example:**

    \`\`\`python
    Textarea(placeholder="Write something...")
    Textarea(rows=10, value="{{ comment_text }}")
    \`\`\`
    """

    _auto_name: ClassVar[str | None] = "textarea"
    type: Literal["Textarea"] = "Textarea"
    placeholder: RxStr | None = Field(
        default=None,
        description="Placeholder text",
    )
    value: RxStr | None = Field(default=None, description="Textarea value")
    name: str | None = Field(
        default=None,
        description="State key for reactive binding. Auto-generated if omitted.",
    )
    rows: int | None = Field(default=None, description="Number of visible text rows")
    disabled: bool = Field(default=False, description="Whether textarea is disabled")
    required: bool = Field(default=False, description="Whether textarea is required")
    min_length: int | None = Field(
        default=None,
        serialization_alias="minLength",
        description="Minimum character length",
    )
    max_length: int | None = Field(
        default=None,
        serialization_alias="maxLength",
        description="Maximum character length",
    )
    on_change: Action | list[Action] | None = Field(
        default=None,
        serialization_alias="onChange",
        description="Action(s) to execute when value changes",
    )
`,"prefab_ui/components/tooltip.py":`"""Tooltip — hover text on any component.

**Example:**

\`\`\`python
from prefab_ui.components import Tooltip, Button

with Tooltip("Click to save your changes"):
    Button("Save")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import ContainerComponent
from prefab_ui.rx import RxStr


class Tooltip(ContainerComponent):
    """Tooltip that appears on hover over its child.

    Wrap any single component to show tooltip text on hover.

    Args:
        content: Tooltip text.
        side: Which side to show the tooltip (top, right, bottom, left).
        delay: Delay in milliseconds before showing the tooltip.

    **Example:**

    \`\`\`python
    with Tooltip("Saves the current document"):
        Button("Save")
    \`\`\`
    """

    type: Literal["Tooltip"] = "Tooltip"
    content: RxStr = Field(description="Tooltip text")
    side: Literal["top", "right", "bottom", "left"] | None = Field(
        default=None, description="Which side to show the tooltip"
    )
    delay: int | None = Field(
        default=None, description="Delay in milliseconds before showing the tooltip"
    )

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        if content is not None and "content" not in kwargs:
            kwargs["content"] = content
        super().__init__(**kwargs)
`,"prefab_ui/components/typography.py":`"""Typography components following shadcn/ui conventions.

These components provide semantic text styling with automatic dark mode support.
**Example:**

\`\`\`python
from prefab_ui.components import H1, H2, P, Muted, Lead

H1("Dashboard")
H2("User Profile")
P("Welcome to the application.")
Muted("Last updated 5 minutes ago")
Lead("A comprehensive guide to getting started.")
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal, overload

from pydantic import Field

from prefab_ui.components.base import Component, _merge_css_classes
from prefab_ui.rx import RxStr

TextAlign = Literal["left", "center", "right", "justify"] | None


class _TextComponent(Component):
    """Base class for text components that accept positional content.

    Args:
        content: Text content (positional or keyword).
        bold: Render text in bold.
        italic: Render text in italic.
        underline: Render text with underline.
        strikethrough: Render text with strikethrough.
        uppercase: Transform text to uppercase.
        lowercase: Transform text to lowercase.
        code: Render text in monospace font.
        align: Horizontal text alignment.
    """

    content: RxStr = Field(description="Text content")
    bold: bool | None = Field(default=None, exclude=True)
    italic: bool | None = Field(default=None, exclude=True)
    underline: bool | None = Field(default=None, exclude=True)
    strikethrough: bool | None = Field(default=None, exclude=True)
    uppercase: bool | None = Field(default=None, exclude=True)
    lowercase: bool | None = Field(default=None, exclude=True)
    code: bool | None = Field(default=None, exclude=True)
    align: TextAlign = Field(default=None, exclude=True)

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        """Accept content as positional or keyword argument."""
        if content is not None:
            kwargs["content"] = content
        super().__init__(**kwargs)

    def model_post_init(self, __context: Any) -> None:
        parts: list[str] = []
        if self.bold:
            parts.append("font-bold")
        if self.italic:
            parts.append("italic")
        if self.underline:
            parts.append("underline")
        if self.strikethrough:
            parts.append("line-through")
        if self.uppercase:
            parts.append("uppercase")
        if self.lowercase:
            parts.append("lowercase")
        if self.code:
            parts.append("font-mono")
        if self.align is not None:
            parts.append(f"text-{self.align}")
        if parts:
            self.css_class = _merge_css_classes(" ".join(parts), self.css_class)
        super().model_post_init(__context)


def _text_init(self: _TextComponent, content: str | None = None, **kwargs: Any) -> None:
    """Shared init implementation for text components."""
    if content is not None:
        kwargs["content"] = content
    Component.__init__(self, **kwargs)


class H1(_TextComponent):
    """Large page heading (h1).

    Args:
        content: Heading text.

    **Example:**

    \`\`\`python
    H1("Dashboard")
    H1("{{ title }}")  # With interpolation
    \`\`\`
    """

    type: Literal["H1"] = "H1"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class H2(_TextComponent):
    """Section heading (h2).

    Args:
        content: Heading text.

    **Example:**

    \`\`\`python
    H2("User Settings")
    H2("{{ section_name }}")
    \`\`\`
    """

    type: Literal["H2"] = "H2"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class H3(_TextComponent):
    """Subsection heading (h3).

    Args:
        content: Heading text.

    **Example:**

    \`\`\`python
    H3("Account Details")
    \`\`\`
    """

    type: Literal["H3"] = "H3"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class H4(_TextComponent):
    """Small heading (h4).

    Args:
        content: Heading text.

    **Example:**

    \`\`\`python
    H4("Additional Options")
    \`\`\`
    """

    type: Literal["H4"] = "H4"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class P(_TextComponent):
    """Paragraph text.

    Args:
        content: Paragraph text.

    **Example:**

    \`\`\`python
    P("Welcome to the application.")
    P("Hello, {{ name }}!")
    \`\`\`
    """

    type: Literal["P"] = "P"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class Lead(_TextComponent):
    """Lead paragraph with larger text for introductions.

    Args:
        content: Lead paragraph text.

    **Example:**

    \`\`\`python
    Lead("A comprehensive guide to building MCP applications.")
    \`\`\`
    """

    type: Literal["Lead"] = "Lead"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class Large(_TextComponent):
    """Large text for emphasis.

    Args:
        content: Text content.

    **Example:**

    \`\`\`python
    Large("Important information")
    \`\`\`
    """

    type: Literal["Large"] = "Large"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class Small(_TextComponent):
    """Small text for fine print or metadata.

    Args:
        content: Text content.

    **Example:**

    \`\`\`python
    Small("Terms and conditions apply")
    \`\`\`
    """

    type: Literal["Small"] = "Small"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class Muted(_TextComponent):
    """Muted/secondary text for less prominent information.

    Args:
        content: Text content.

    **Example:**

    \`\`\`python
    Muted("Last updated 5 minutes ago")
    Muted("{{ subtitle }}")
    \`\`\`
    """

    type: Literal["Muted"] = "Muted"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)


class BlockQuote(_TextComponent):
    """Block quotation.

    Args:
        content: Quotation text.

    **Example:**

    \`\`\`python
    BlockQuote("The best way to predict the future is to invent it.")
    \`\`\`
    """

    type: Literal["BlockQuote"] = "BlockQuote"

    @overload
    def __init__(self, content: str, /, **kwargs: Any) -> None: ...

    @overload
    def __init__(self, *, content: str, **kwargs: Any) -> None: ...

    def __init__(self, content: str | None = None, **kwargs: Any) -> None:
        _text_init(self, content, **kwargs)
`,"prefab_ui/components/video.py":`"""Video playback component."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.components.base import Component
from prefab_ui.rx import RxStr


class Video(Component):
    """HTML5 video element.

    Args:
        src: Video URL.
        poster: Poster image URL shown before playback.
        controls: Show playback controls (default True).
        autoplay: Auto-start playback.
        loop: Loop playback.
        muted: Mute audio.
        width: CSS width.
        height: CSS height.

    **Example:**

    \`\`\`python
    Video(src="https://example.com/video.mp4")
    Video(src="...", controls=True, autoplay=True, muted=True)
    \`\`\`
    """

    type: Literal["Video"] = "Video"
    src: RxStr = Field(description="Video URL")
    poster: RxStr | None = Field(default=None, description="Poster image URL")
    controls: bool = Field(default=True, description="Show playback controls")
    autoplay: bool = Field(default=False, description="Auto-start playback")
    loop: bool = Field(default=False, description="Loop playback")
    muted: bool = Field(default=False, description="Mute audio")
    width: str | None = Field(default=None, description="CSS width")
    height: str | None = Field(default=None, description="CSS height")

    def __init__(self, src: str | None = None, /, **kwargs: Any) -> None:
        if src is not None and "src" not in kwargs:
            kwargs["src"] = src
        super().__init__(**kwargs)
`,"prefab_ui/actions/__init__.py":`"""Declarative actions for interactive Prefab components.

Actions define what happens when a user interacts with a component (clicks a
button, changes a slider, etc.). They serialize to JSON and are executed by the
client-side renderer.

**Transport-agnostic actions** — work with any backend:

    Slider(on_change=SetState("brightness"))
    Button("Toggle", on_click=ToggleState("showDetails"))
    Button("Open", on_click=OpenLink("https://example.com"))

**MCP transport actions** — communicate with an MCP server:

    from prefab_ui.actions.mcp import CallTool, SendMessage

    Button("Refresh", on_click=CallTool("get_data"))
    Button("Ask AI", on_click=SendMessage("Summarize this"))

**Actions compose — pass a list for sequential execution:**

\`\`\`python
Button("Submit", on_click=[
    SetState("loading", True),
    CallTool("process", arguments={"query": "{{ query }}"}),
])
\`\`\`
"""

from __future__ import annotations

from prefab_ui.actions.app_tool import InvokeAppTool
from prefab_ui.actions.base import Action
from prefab_ui.actions.custom import CallHandler
from prefab_ui.actions.fetch import Fetch
from prefab_ui.actions.file import FileUpload, OpenFilePicker
from prefab_ui.actions.mcp import (
    CallTool,
    RequestDisplayMode,
    SendMessage,
    UpdateContext,
)
from prefab_ui.actions.navigation import OpenLink
from prefab_ui.actions.state import AppendState, PopState, SetState, ToggleState
from prefab_ui.actions.timing import SetInterval
from prefab_ui.actions.ui import CloseOverlay, ShowToast

__all__ = [
    "Action",
    "AppendState",
    "CallHandler",
    "CallTool",
    "CloseOverlay",
    "Fetch",
    "FileUpload",
    "InvokeAppTool",
    "OpenFilePicker",
    "OpenLink",
    "PopState",
    "RequestDisplayMode",
    "SendMessage",
    "SetInterval",
    "SetState",
    "ShowToast",
    "ToggleState",
    "UpdateContext",
]
`,"prefab_ui/actions/app_tool.py":`"""Local invocation of a declared app interaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, PrivateAttr, model_serializer

from prefab_ui.actions.base import Action
from prefab_ui.rx import _coerce_rx

if TYPE_CHECKING:
    from prefab_ui.app_tools import AppTool


class InvokeAppTool(Action):
    """Invoke an app tool locally, using the same dispatcher as the host.

    Prefer \`app_tool.invoke(amount=1)\` to retain the definition's identity
    until serialization. String names also support JSON-authored interactions.
    The definition must be included in \`PrefabApp.app_tools\`.
    """

    action: Literal["invokeAppTool"] = "invokeAppTool"
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    _definition: AppTool | None = PrivateAttr(default=None)

    def __init__(self, tool: str | AppTool, **kwargs: Any) -> None:
        kwargs["tool"] = tool if isinstance(tool, str) else ""
        super().__init__(**kwargs)
        if not isinstance(tool, str):
            self._definition = tool

    @model_serializer(mode="wrap")
    def _serialize_invocation(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if self._definition is not None:
            data["tool"] = self._definition._resolve_name()
        return _coerce_rx(data)  # type: ignore[return-value]  # ty:ignore[invalid-return-type]
`,"prefab_ui/actions/base.py":`"""Base class for all Prefab actions.

Every action type inherits from \`Action\`, which provides the
\`on_success\` and \`on_error\` lifecycle callbacks. These let you chain
reactions to action outcomes without writing custom logic:

    CallTool("save",
        on_success=ShowToast("Saved!"),
        on_error=ShowToast("Save failed", variant="error"),
    )

Callbacks can themselves have callbacks (recursive), and the renderer
enforces a depth limit to prevent infinite loops. When actions compose
as a list, the first error short-circuits the chain — the failing action's
\`on_error\` runs, then execution stops.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, SerializeAsAny, model_serializer

from prefab_ui.rx import _coerce_rx


class Action(BaseModel):
    """Base for all action types — provides lifecycle callbacks.

    Subclasses add an \`action\` literal discriminator and their own fields.
    The renderer serializes \`on_success\`/\`on_error\` recursively and
    dispatches them after the parent action completes.

    Uses \`SerializeAsAny\` so that Pydantic serializes callback values
    using the concrete runtime type (e.g. ShowToast) rather than the
    declared base type (Action), which would strip subclass fields.
    """

    model_config = {"populate_by_name": True}

    @model_serializer(mode="wrap")
    def _serialize_rx(self, handler: Any) -> dict[str, Any]:
        """Resolve any Rx values to \`{{ }}\` strings at serialization time."""
        return _coerce_rx(handler(self))  # type: ignore[return-value]  # ty:ignore[invalid-return-type]

    def __or__(self, other: Action) -> _ActionChain:
        """Chain this action with another action."""
        if not isinstance(other, Action):
            raise TypeError("Actions can only be chained with other actions")
        return _ActionChain([self, other])

    on_success: SerializeAsAny[Action] | list[SerializeAsAny[Action]] | None = Field(
        default=None,
        alias="onSuccess",
        description="Action(s) to run when this action succeeds",
    )
    on_error: SerializeAsAny[Action] | list[SerializeAsAny[Action]] | None = Field(
        default=None,
        alias="onError",
        description="Action(s) to run when this action fails",
    )


class _ActionChain(list[Action]):
    """List-like action chain supporting repeated \`\`|\`\` composition."""

    def __or__(self, other: Action) -> _ActionChain:
        if not isinstance(other, Action):
            raise TypeError("Actions can only be chained with other actions")
        return _ActionChain([*self, other])
`,"prefab_ui/actions/custom.py":`"""Custom JavaScript handler action."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.actions.base import Action


class CallHandler(Action):
    """Invoke a developer-registered JavaScript handler by name.

    The handler receives the current state snapshot plus the triggering
    event value, and returns state updates to merge.

    **Example:**

    \`\`\`python
    Slider(on_change=CallHandler("constrainBudget"))
    Button(on_click=CallHandler("refresh", arguments={"force": True}))
    \`\`\`
    """

    action: Literal["callHandler"] = "callHandler"
    handler: str = Field(description="Name of the registered handler function")
    arguments: dict[str, Any] | None = Field(
        default=None,
        description="Extra arguments passed to the handler",
    )

    def __init__(self, handler: str | None = None, **kwargs: Any) -> None:
        if handler is not None and "handler" not in kwargs:
            kwargs["handler"] = handler
        super().__init__(**kwargs)
`,"prefab_ui/actions/fetch.py":`"""Client-side HTTP fetch action.

Makes HTTP requests directly from the browser using \`fetch()\`. Use this
for REST API calls, loading external data, form submissions — anything
that talks HTTP without going through an MCP server.

**Example:**

\`\`\`python
from prefab_ui.components import Button
from prefab_ui.actions import Fetch, SetState, ShowToast
from prefab_ui.rx import RESULT

Button("Load Users", on_click=Fetch.get(
    "/api/users",
    on_success=SetState("users", RESULT),
    on_error=ShowToast("{{ $error }}", variant="error"),
))
\`\`\`
"""

from __future__ import annotations

from typing import Any, Literal
from urllib.parse import quote

from pydantic import Field

from prefab_ui.actions.base import Action
from prefab_ui.rx import RxStr

Method = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]


class Fetch(Action):
    """Make an HTTP request from the browser.

    The parsed response body is available as \`$result\` in \`on_success\`
    callbacks. JSON responses are parsed automatically; other content types
    return the raw text. Non-2xx responses trigger \`on_error\` with the
    status text as \`$error\`.
    """

    action: Literal["fetch"] = "fetch"
    url: RxStr = Field(description="URL to fetch. Supports \`{{ key }}\` interpolation.")
    method: Method = Field(default="GET", description="HTTP method.")
    headers: dict[str, str] | None = Field(
        default=None,
        description="Request headers.",
    )
    body: dict[str, Any] | str | None = Field(
        default=None,
        description="Request body. Dicts are JSON-serialized automatically.",
    )

    def __init__(self, url: RxStr, **kwargs: Any) -> None:
        kwargs["url"] = url
        super().__init__(**kwargs)

    @classmethod
    def get(
        cls,
        url: str,
        *,
        params: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Fetch:
        """GET request. \`params\` are appended as a query string.

        Values are kept raw so \`{{ key }}\` interpolation survives to the
        renderer. Only param *names* are percent-encoded.
        """
        if params:
            sep = "&" if "?" in url else "?"
            qs = "&".join(f"{quote(k, safe='')}={v}" for k, v in params.items())
            url = f"{url}{sep}{qs}"
        return cls(url, method="GET", **kwargs)

    @classmethod
    def post(
        cls, url: str, *, body: dict[str, Any] | str | None = None, **kwargs: Any
    ) -> Fetch:
        """POST request with an optional body."""
        return cls(url, method="POST", body=body, **kwargs)

    @classmethod
    def put(
        cls, url: str, *, body: dict[str, Any] | str | None = None, **kwargs: Any
    ) -> Fetch:
        """PUT request with an optional body."""
        return cls(url, method="PUT", body=body, **kwargs)

    @classmethod
    def patch(
        cls, url: str, *, body: dict[str, Any] | str | None = None, **kwargs: Any
    ) -> Fetch:
        """PATCH request with an optional body."""
        return cls(url, method="PATCH", body=body, **kwargs)

    @classmethod
    def delete(cls, url: str, **kwargs: Any) -> Fetch:
        """DELETE request."""
        return cls(url, method="DELETE", **kwargs)
`,"prefab_ui/actions/file.py":`"""File upload actions and data types.

Provides the \`OpenFilePicker\` action (triggers the browser file
picker from any clickable element) and the \`FileUpload\` data type
(describes the shape of uploaded file data in \`$event\`).

**Example:**

\`\`\`python
from prefab_ui.components import Button
from prefab_ui.actions import OpenFilePicker
from prefab_ui.actions.mcp import CallTool

Button("Upload CSV", on_click=OpenFilePicker(
    accept=".csv",
    on_success=CallTool("process_csv", arguments={"file": "{{ $event }}"}),
))
\`\`\`
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from prefab_ui.actions.base import Action


class FileUpload(BaseModel):
    """Data for a single uploaded file.

    Produced by \`DropZone\` and
    \`OpenFilePicker\` events. Both always produce \`list[FileUpload]\`
    as \`$event\`, even for single-file uploads:

    \`\`\`python
    from prefab_ui.actions import FileUpload

    @server.tool()
    def process_csv(files: list[FileUpload]):
        for f in files:
            contents = base64.b64decode(f.data)
            ...
    \`\`\`
    """

    name: str = Field(description="Original filename")
    size: int = Field(description="File size in bytes")
    type: str = Field(description="MIME type (e.g. 'image/png')")
    data: str = Field(description="Base64-encoded file content (no data: URL prefix)")


class OpenFilePicker(Action):
    """Open the browser file picker and read selected files to base64.

    Fires \`onSuccess\` with the file data as \`$event\`:
    \`[{name, size, type, data}, ...]\` (always an array, even for single files).

    Must execute before any async server actions in the action chain
    (CallTool, SendMessage) since those break the browser's
    user-activation window needed to open the file picker.

    Args:
        accept: File type filter (e.g. \`"image/*"\`, \`".csv,.xlsx"\`).
        multiple: Allow selecting multiple files.
        max_size: Maximum file size in bytes. Files exceeding this are
            rejected with an error toast.
    """

    action: Literal["openFilePicker"] = "openFilePicker"
    accept: str | None = Field(
        default=None,
        description="File type filter (e.g. 'image/*', '.csv,.xlsx')",
    )
    multiple: bool = Field(
        default=False,
        description="Allow selecting multiple files",
    )
    max_size: int | None = Field(
        default=None,
        alias="maxSize",
        description="Maximum file size in bytes",
    )
`,"prefab_ui/actions/mcp.py":`"""MCP transport actions.

These actions communicate with an MCP server via the MCP Apps protocol.
They're only meaningful when the renderer is connected to an MCP host.

For transport-agnostic actions (state, navigation, toasts), see the parent
module.
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any, Literal

from pydantic import Field, PrivateAttr, model_serializer

from prefab_ui.actions.base import Action
from prefab_ui.rx import RxStr, _coerce_rx


class CallTool(Action):
    """Call an MCP server tool via \`app.callServerTool()\`.

    The \`tool\` argument can be a string name or a callable reference
    to the tool function.  Callables are resolved at serialization time
    via the resolver passed to \`PrefabApp.to_json(tool_resolver=...)\`.

    The resolver may return a plain name string or a \`ResolvedTool\`
    carrying the name plus flags (e.g. \`unwrap_result\`) that the
    renderer can act on.

    The tool's return value is available as \`$result\` in \`on_success\`
    callbacks.
    """

    action: Literal["toolCall"] = "toolCall"
    tool: RxStr = Field(description="Name of the server tool to call")
    arguments: dict[str, Any] | RxStr = Field(
        default_factory=dict,
        description="Argument mapping or an expression resolving to an object.",
    )
    _tool_ref: Callable[..., Any] | None = PrivateAttr(default=None)

    def __init__(self, tool: str | Callable[..., Any], **kwargs: Any) -> None:
        if isinstance(tool, types.FunctionType):
            kwargs["tool"] = tool.__name__
            super().__init__(**kwargs)
            self._tool_ref = tool
        else:
            kwargs["tool"] = tool
            super().__init__(**kwargs)

    @model_serializer(mode="wrap")
    def _serialize_with_resolver(self, handler: Any) -> dict[str, Any]:
        from prefab_ui.app import get_tool_resolver

        data: dict[str, Any] = _coerce_rx(handler(self))  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        resolver = get_tool_resolver()
        if resolver is not None:
            ref = self._tool_ref if self._tool_ref is not None else self.tool
            resolved = resolver(ref)
            data["tool"] = resolved.name
            if resolved.unwrap_result:
                data["unwrapResult"] = True
        return {k: v for k, v in data.items() if v is not None}


class SendMessage(Action):
    """Send a message to the chat via \`app.sendMessage()\`."""

    action: Literal["sendMessage"] = "sendMessage"
    content: RxStr = Field(description="Message text to send")

    def __init__(self, content: str, **kwargs: Any) -> None:
        kwargs["content"] = content
        super().__init__(**kwargs)


class UpdateContext(Action):
    """Update model context without triggering a response."""

    action: Literal["updateContext"] = "updateContext"
    content: RxStr | None = Field(default=None, description="Text content to add")
    structured_content: dict[str, Any] | None = Field(
        default=None,
        alias="structuredContent",
        description="Structured content to add",
    )


class RequestDisplayMode(Action):
    """Request a display mode change via \`app.requestDisplayMode()\`.

    The host decides whether to honor the request — the actual mode may
    differ from what was asked for.
    """

    action: Literal["requestDisplayMode"] = "requestDisplayMode"
    mode: Literal["inline", "fullscreen", "pip"] = Field(
        description="Display mode to request: inline, fullscreen, or pip",
    )

    def __init__(self, mode: str, **kwargs: Any) -> None:
        kwargs["mode"] = mode
        super().__init__(**kwargs)
`,"prefab_ui/actions/navigation.py":`"""Navigation actions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.actions.base import Action
from prefab_ui.rx import RxStr


class OpenLink(Action):
    """Open a URL via the host."""

    action: Literal["openLink"] = "openLink"
    url: RxStr = Field(description="URL to open")

    def __init__(self, url: RxStr, **kwargs: Any) -> None:
        kwargs["url"] = url
        super().__init__(**kwargs)
`,"prefab_ui/actions/state.py":`"""Client-side state management actions."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import Field, field_validator

from prefab_ui.actions.base import Action
from prefab_ui.components.base import StatefulMixin
from prefab_ui.rx import Rx

_KEY_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

_KeyLike = str | Rx | StatefulMixin


def _resolve_key(key: _KeyLike) -> str:
    """Extract a string state key from a str, Rx, or stateful component."""
    if isinstance(key, StatefulMixin):
        return key.rx.key
    if isinstance(key, Rx):
        return key.key
    return key


def _validate_path(path: str) -> str:
    """Validate a state key or dot-path.

    Each segment must be either a valid identifier (\`[a-zA-Z_][a-zA-Z0-9_]*\`)
    or a pure integer (array index). Periods delimit segments.

    Paths containing \`{{ }}\` template expressions are passed through
    without validation — the renderer resolves them at runtime.
    """
    if "{{" in path:
        return path
    for segment in path.split("."):
        if segment.isdigit():
            continue
        if not _KEY_RE.match(segment):
            raise ValueError(
                f"Invalid path segment: {segment!r}. "
                "Segments must be identifiers ([a-zA-Z_][a-zA-Z0-9_]*) or integers."
            )
    return path


class SetState(Action):
    """Set a client-side state variable. No server round-trip.

    The \`key\` supports dot-paths for nested updates:

    \`\`\`python
    SetState("todos.0.done", True)   # deep-update into a list
    \`\`\`
    """

    action: Literal["setState"] = "setState"
    key: str = Field(description="State key or dot-path to set")
    value: Any = Field(description="Value to set.")

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        return _validate_path(v)

    def __init__(self, key: _KeyLike, value: Any, **kwargs: Any) -> None:
        kwargs["key"] = _resolve_key(key)
        kwargs["value"] = value
        super().__init__(**kwargs)


class ToggleState(Action):
    """Flip a boolean state variable. No server round-trip."""

    action: Literal["toggleState"] = "toggleState"
    key: str = Field(description="State key or dot-path to toggle")

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        return _validate_path(v)

    def __init__(self, key: _KeyLike, **kwargs: Any) -> None:
        kwargs["key"] = _resolve_key(key)
        super().__init__(**kwargs)


class AppendState(Action):
    """Append a value to a state array.

    Appends to the end by default. Pass \`index\` to insert at a specific
    position (supports negative indices, e.g. \`index=0\` to prepend).

    If the key doesn't exist yet, creates a new single-element array.
    """

    action: Literal["appendState"] = "appendState"
    key: str = Field(description="State key or dot-path to the array")
    value: Any = Field(description="Value to append.")
    index: int | str | None = Field(
        default=None,
        description="Insert position (int or template string). None to append at end.",
    )

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        return _validate_path(v)

    def __init__(
        self,
        key: _KeyLike,
        value: Any,
        *,
        index: int | str | Rx | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs["key"] = _resolve_key(key)
        kwargs["value"] = value
        kwargs["index"] = str(index) if isinstance(index, Rx) else index
        super().__init__(**kwargs)


class PopState(Action):
    """Remove an item by index from a state array.

    Supports negative indices (e.g. \`-1\` for the last element).
    """

    action: Literal["popState"] = "popState"
    key: str = Field(description="State key or dot-path to the array")
    index: int | str = Field(
        description="Index to remove (int or template string like \`{{ $index }}\`)."
    )

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        return _validate_path(v)

    def __init__(self, key: _KeyLike, index: int | str | Rx, **kwargs: Any) -> None:
        kwargs["key"] = _resolve_key(key)
        kwargs["index"] = str(index) if isinstance(index, Rx) else index
        super().__init__(**kwargs)
`,"prefab_ui/actions/timing.py":`"""Timing actions — periodic and delayed execution."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, SerializeAsAny

from prefab_ui.actions.base import Action
from prefab_ui.rx import RxStr


class SetInterval(Action):
    """Execute actions on a repeating schedule.

    Starts a client-side timer that fires \`on_tick\` every \`duration\`
    milliseconds.  The interval stops when \`while_\` evaluates to falsy
    or \`count\` ticks have elapsed — whichever comes first.  When it
    stops, \`on_complete\` fires.

    Use \`count=1\` for a one-shot delay:

    \`\`\`python
    SetInterval(3000, count=1, on_complete=ShowToast("Still there?"))
    \`\`\`
    """

    action: Literal["setInterval"] = "setInterval"
    duration: int | RxStr = Field(
        description="Interval between ticks, in milliseconds. Accepts Rx for reactive values.",
    )
    while_: RxStr | None = Field(
        default=None,
        alias="while",
        description=(
            "Condition expression re-evaluated each tick. "
            "When falsy, the interval stops."
        ),
    )
    count: int | None = Field(
        default=None,
        description="Maximum number of ticks. The interval stops after this many.",
    )
    on_tick: SerializeAsAny[Action] | list[SerializeAsAny[Action]] | None = Field(
        default=None,
        alias="onTick",
        description="Action(s) to run each tick. $event is the tick number (1, 2, …).",
    )
    on_complete: SerializeAsAny[Action] | list[SerializeAsAny[Action]] | None = Field(
        default=None,
        alias="onComplete",
        description="Action(s) to run when the interval finishes.",
    )

    def __init__(self, duration: int, **kwargs: Any) -> None:
        kwargs["duration"] = duration
        super().__init__(**kwargs)
`,"prefab_ui/actions/ui.py":`"""UI-focused client-side actions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from prefab_ui.actions.base import Action
from prefab_ui.rx import RxStr


class ShowToast(Action):
    """Display a toast notification. Client-side only, no server trip."""

    action: Literal["showToast"] = "showToast"
    message: RxStr = Field(description="Toast message text")
    description: RxStr | None = Field(
        default=None, description="Optional secondary text"
    )
    variant: Literal["default", "success", "error", "warning", "info"] | None = Field(
        default=None, description="Toast style variant"
    )
    duration: int | None = Field(
        default=None, description="Auto-dismiss duration in milliseconds"
    )

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs["message"] = message
        super().__init__(**kwargs)


class CloseOverlay(Action):
    """Close the nearest ancestor overlay (Dialog or Popover)."""

    action: Literal["closeOverlay"] = "closeOverlay"
`,"prefab_ui/renderer/__init__.py":`"""Renderer resource loader for Prefab.

CDN-first delivery: by default, returns a lightweight HTML stub that
loads the renderer from jsDelivr, pinned to the installed package
version.  Heavy dependencies (recharts, highlight.js, etc.) are
code-split as lazy chunks and only download when used.

For airgapped environments, pass \`\`mode="bundled"\`\` to get the
self-contained single-file HTML with all JS/CSS inlined.

Override the renderer URL entirely for local development::

    PREFAB_RENDERER_URL=http://localhost:4173 uv run python my_server.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

RendererMode = Literal["cdn", "bundled"]

_BUNDLED_HTML = Path(__file__).parent / "app.html"

PYODIDE_CDN_ORIGIN = "https://cdn.jsdelivr.net"

CDN_BASE = "https://cdn.jsdelivr.net/npm/@prefecthq/prefab-ui@{version}/dist/app"

_CDN_TEMPLATE = """\\
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Prefab</title>
  <link rel="stylesheet" crossorigin href="{base_url}/renderer.css">
</head>
<body>
  <div id="root"></div>
  <script type="module" crossorigin src="{base_url}/renderer.js"><\/script>
</body>
</html>
"""

_CDN_HEAD = """\\
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="stylesheet" crossorigin href="{base_url}/renderer.css">
  <script type="module" crossorigin src="{base_url}/renderer.js"><\/script>"""

_EXTERNAL_TEMPLATE = """\\
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Prefab</title>
  <link rel="stylesheet" crossorigin href="{base_url}/renderer.css">
</head>
<body>
  <div id="root"></div>
  <script type="module" crossorigin src="{base_url}/renderer.js"><\/script>
</body>
</html>
"""

_EXTERNAL_HEAD = """\\
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="stylesheet" crossorigin href="{base_url}/renderer.css">
  <script type="module" crossorigin src="{base_url}/renderer.js"><\/script>"""


def _get_version() -> str:
    """Return the installed prefab-ui version."""
    from prefab_ui import __version__

    return __version__


def _is_dev_version(version: str) -> bool:
    """Check if this is a local dev version with no CDN counterpart."""
    return "dev" in version or version in ("0.0.0",)


def _cdn_base_url(version: str) -> str:
    """Return the jsDelivr base URL for a specific version."""
    return CDN_BASE.format(version=version)


def _get_origin(url: str) -> str:
    """Extract the origin (scheme + host + port) from a URL."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        origin += f":{parsed.port}"
    return origin


def _resolve_mode(mode: RendererMode | None) -> RendererMode | str:
    """Resolve the renderer delivery mode.

    Returns \`\`"cdn"\`\`, \`\`"bundled"\`\`, or a URL string for dev overrides.

    Resolution order:
    1. Explicit \`\`mode\`\` argument
    2. \`\`PREFAB_RENDERER_URL\`\` env var → external URL (dev override)
    3. \`\`PREFAB_BUNDLED_RENDERER=1\`\` env var → bundled
    4. Dev version (\`\`0.0.0-dev\`\`) → bundled (no CDN version exists)
    5. Default → CDN
    """
    if mode is not None:
        return mode

    url_override = os.environ.get("PREFAB_RENDERER_URL")
    if url_override:
        return url_override.rstrip("/")

    if os.environ.get("PREFAB_BUNDLED_RENDERER"):
        return "bundled"

    if _is_dev_version(_get_version()):
        return "bundled"

    return "cdn"


def _get_bundled_html() -> str:
    """Return the bundled single-file HTML."""
    return _BUNDLED_HTML.read_text(encoding="utf-8")


def get_renderer_head(
    mode: RendererMode | None = None,
    *,
    cdn_version: str | None = None,
) -> str:
    """Return the renderer \`\`<head>\`\` content (JS, CSS, meta tags).

    For CDN mode, returns \`\`<link>\`\`/\`\`<script>\`\` tags pointing at
    jsDelivr.  For bundled mode, extracts everything between \`\`<head>\`\`
    and \`\`</head>\`\` from the self-contained HTML.  For external URL
    overrides, returns tags pointing at that URL.

    \`cdn_version\` overrides the version used in CDN URLs. When \`None\`,
    defaults to the installed version (or \`"latest"\` for dev builds).
    """
    resolved = _resolve_mode(mode)

    if resolved == "cdn":
        version = cdn_version or _get_version()
        if cdn_version is None and _is_dev_version(version):
            version = "latest"
        base_url = _cdn_base_url(version)
        return _CDN_HEAD.format(base_url=base_url)

    if resolved == "bundled":
        html = _get_bundled_html()
        head_start = html.index("<head>") + len("<head>")
        # The bundled JS contains HTML string literals (e.g. "<head></head><body>"),
        # so we must search for </head> *after* the first real <\/script> tag.
        # Vite escapes <\/script> inside inline scripts as <\\/script>, so the first
        # literal <\/script> in the file is always the actual closing tag.
        script_end = html.index("<\/script>")
        head_end = html.index("</head>", script_end)
        return html[head_start:head_end].rstrip()

    # External URL override
    return _EXTERNAL_HEAD.format(base_url=resolved)


def get_renderer_html(mode: RendererMode | None = None) -> str:
    """Return the renderer HTML.

    By default, returns a lightweight stub that loads the renderer from
    jsDelivr CDN, pinned to the installed package version.  Pass
    \`\`mode="bundled"\`\` for a self-contained single-file HTML.

    Set \`\`PREFAB_RENDERER_URL\`\` to load from a custom URL (e.g. local
    dev server).  Set \`\`PREFAB_BUNDLED_RENDERER=1\`\` to force bundled
    mode via environment.
    """
    resolved = _resolve_mode(mode)

    if resolved == "cdn":
        base_url = _cdn_base_url(_get_version())
        return _CDN_TEMPLATE.format(base_url=base_url)

    if resolved == "bundled":
        return _get_bundled_html()

    # External URL override
    return _EXTERNAL_TEMPLATE.format(base_url=resolved)


def get_renderer_csp(mode: RendererMode | None = None) -> dict[str, list[str]]:
    """Return CSP domains needed for the renderer to load.

    CDN mode requires the jsDelivr origin.  Bundled mode is fully
    self-contained (no external domains needed).  External URL mode
    returns that origin.
    """
    resolved = _resolve_mode(mode)

    if resolved == "cdn":
        return {"resource_domains": [PYODIDE_CDN_ORIGIN]}

    if resolved == "bundled":
        return {"resource_domains": []}

    # External URL override
    return {"resource_domains": [_get_origin(resolved)]}


def get_generative_renderer_html(mode: RendererMode | None = None) -> str:
    """Return the generative renderer HTML.

    Returns the same renderer as \`\`get_renderer_html()\`\`.  The renderer
    is generative-capable — it includes the Pyodide streaming bridge,
    but the generative code is inert unless the host sends
    \`\`ontoolinputpartial\`\`.  The CSP requirements differ — use
    \`\`get_generative_renderer_csp()\`\` for hosts that use generative
    features.
    """
    return get_renderer_html(mode)


def get_generative_renderer_csp(
    mode: RendererMode | None = None,
) -> dict[str, list[str]]:
    """Return CSP domains needed for the generative renderer.

    Includes the Pyodide CDN origin (jsdelivr) for both resource loading
    (script tags) and connect (fetch for WASM binary and packages), in
    addition to whatever the base renderer needs.
    """
    result = get_renderer_csp(mode)

    # Ensure Pyodide CDN is in resource_domains
    resource_domains = result.get("resource_domains", [])
    if PYODIDE_CDN_ORIGIN not in resource_domains:
        resource_domains = [*resource_domains, PYODIDE_CDN_ORIGIN]
    result["resource_domains"] = resource_domains

    result["connect_domains"] = [
        PYODIDE_CDN_ORIGIN,
        "https://pypi.org",
        "https://files.pythonhosted.org",
    ]

    return result
`,"prefab_ui/rx/__init__.py":`"""Reactive references for Prefab components.

The \`Rx\` class provides type-safe reactive references that serialize to
\`{{ }}\` template expressions. Components with state bindings expose an
\`.rx\` property returning an \`Rx\` object, which can be passed directly
to any string-typed component field or embedded in f-strings:

\`\`\`python
slider = Slider(min=0, max=100)

# Bare ref — Pydantic coerces Rx to str automatically
Metric(value=slider.rx)

# f-string — mixes reactive value with literal text
Text(f"Value: {slider.rx}")
\`\`\`

Rx objects support Python operators and pipe methods, each of which
returns a new Rx with the compiled \`{{ }}\` expression:

\`\`\`python
price = Rx("price")
quantity = Rx("quantity")

price * quantity              # {{ price * quantity }}
(price * quantity).currency() # {{ price * quantity | currency }}
quantity > 0                  # {{ quantity > 0 }}
\`\`\`
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, NamedTuple, Protocol, runtime_checkable

# ── Auto-name counter ────────────────────────────────────────────────

_counter: ContextVar[dict[str, int]] = ContextVar("_rx_counter")


def _generate_key(prefix: str) -> str:
    """Return a deterministic sequential key like \`slider_1\`."""
    counters = _counter.get(None)
    if counters is None:
        counters = {}
        _counter.set(counters)
    n = counters.get(prefix, 0) + 1
    counters[prefix] = n
    return f"{prefix}_{n}"


def reset_counter() -> None:
    """Reset the auto-name counter.  Call in test fixtures for isolation."""
    _counter.set({})


# ── Precedence levels (higher = tighter binding) ─────────────────────

_PREC_PIPE = 1
_PREC_TERNARY = 2
_PREC_OR = 3
_PREC_AND = 4
_PREC_NOT = 5
_PREC_COMP = 6
_PREC_ADD = 7
_PREC_MUL = 8
_PREC_UNARY = 9
_PREC_ATOM = 10


# ── Expression tree nodes ────────────────────────────────────────────


class _BinOp(NamedTuple):
    op: str  # "+", "-", "*", "/", "==", "!=", ">", ">=", "<", "<=", "&&", "||"
    left: object  # Rx or scalar
    right: object  # Rx or scalar


class _UnaryOp(NamedTuple):
    op: str  # "-", "+", "!"
    operand: Rx


class _Ternary(NamedTuple):
    cond: Rx
    if_true: object
    if_false: object


class _Pipe(NamedTuple):
    expr: Rx
    name: str
    arg: object  # None if no arg


class _DotPath(NamedTuple):
    expr: Rx
    attr: str


class _IndexPath(NamedTuple):
    expr: Rx
    index: object  # int, str, or Rx


_Node = _BinOp | _UnaryOp | _Ternary | _Pipe | _DotPath | _IndexPath

# Ops where RHS needs strict wrapping (parens at same precedence)
_STRICT_RHS_OPS = frozenset({"-", "/", "%", "&&", "||"})


@runtime_checkable
class _HasRx(Protocol):
    """Structural check for components with a .rx property (StatefulMixin)."""

    @property
    def rx(self) -> Rx: ...


# ── Resolution ───────────────────────────────────────────────────────


def _format_scalar(value: object) -> str:
    """Format a non-Rx Python value as an expression token.

    Strings → single-quoted, numbers → bare, bools → true/false, None → null.

    Strings containing \`\`{{ expr }}\`\` templates (e.g. from f-strings like
    \`\`f"{STATE.x}%"\`\`) are expanded into concatenation expressions so
    \`\`"{{ stats.cpu }}%"\`\` becomes \`\`stats.cpu + '%'\`\`.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if value is None:
        return "null"
    if isinstance(value, str):
        if "{{" in value:
            return _expand_template_string(value)
        return f"'{value}'"
    return str(value)


def _expand_template_string(s: str) -> str:
    """Convert a string with \`\`{{ }}\`\` markers into a concatenation expression.

    \`\`"{{ x }}%"\`\` → \`\`x + '%'\`\`
    \`\`"Hello {{ name }}, you have {{ count }} items"\`\`
    → \`\`'Hello ' + name + ', you have ' + count + ' items'\`\`
    """
    import re

    parts: list[str] = []
    last_end = 0
    for m in re.finditer(r"\\{\\{\\s*(.*?)\\s*\\}\\}", s):
        # Text before this template
        before = s[last_end : m.start()]
        if before:
            parts.append(f"'{before}'")
        # The expression inside {{ }}
        parts.append(m.group(1))
        last_end = m.end()
    # Text after the last template
    after = s[last_end:]
    if after:
        parts.append(f"'{after}'")

    return " + ".join(parts) if parts else "''"


def _resolve_operand(value: object, min_prec: int, *, strict: bool = False) -> str:
    """Resolve a child operand (Rx or scalar) for use in an expression.

    For Rx children: resolves the key, wraps in parens if the child's
    precedence is too low.  \`strict=True\` uses \`<=\` instead of \`<\`
    for non-commutative RHS (e.g. \`a - (b - c)\`).
    """
    if isinstance(value, Rx):
        key = value.key
        needs_parens = value.prec <= min_prec if strict else value.prec < min_prec
        return f"({key})" if needs_parens else key
    return _format_scalar(value)


def _resolve(raw: str | Callable[[], Rx] | _Node) -> str:
    """Walk an Rx's internal key to produce the expression string.

    Handles three cases:
    - \`str\`: leaf key, returned as-is
    - \`_Node\`: expression tree node, resolved recursively
    - \`callable\`: forward reference, invoked and unwrapped
    """
    if isinstance(raw, str):
        return raw

    # Check node types before callable — NamedTuples are callable.
    if isinstance(raw, _BinOp):
        op_prec = _OP_PREC[raw.op]
        strict = raw.op in _STRICT_RHS_OPS
        left = _resolve_operand(raw.left, op_prec, strict=False)
        right = _resolve_operand(raw.right, op_prec, strict=strict)
        return f"{left} {raw.op} {right}"

    if isinstance(raw, _UnaryOp):
        wrap_prec = _PREC_ATOM if raw.op == "!" else _PREC_UNARY
        operand = _resolve_operand(raw.operand, wrap_prec)
        return f"{raw.op}{operand}"

    if isinstance(raw, _Ternary):
        branch_prec = _PREC_TERNARY + 1
        cond = _resolve_operand(raw.cond, _PREC_TERNARY)
        if_true = _resolve_operand(raw.if_true, branch_prec)
        if_false = _resolve_operand(raw.if_false, branch_prec)
        return f"{cond} ? {if_true} : {if_false}"

    if isinstance(raw, _Pipe):
        inner_key = raw.expr.key
        if raw.arg is not None:
            return f"{inner_key} | {raw.name}:{_format_pipe_arg(raw.arg)}"
        return f"{inner_key} | {raw.name}"

    if isinstance(raw, _DotPath):
        return f"{raw.expr.key}.{raw.attr}"

    if isinstance(raw, _IndexPath):
        return f"{raw.expr.key}.{raw.index}"

    # Callable: forward references like Rx(lambda: component)
    if callable(raw):
        resolved = raw()
        if isinstance(resolved, Rx):
            return resolved.key
        if isinstance(resolved, _HasRx):
            return resolved.rx.key
        return str(resolved)

    return str(raw)  # pragma: no cover


# Operator → precedence mapping (used by _resolve for _BinOp)
_OP_PREC: dict[str, int] = {
    "+": _PREC_ADD,
    "-": _PREC_ADD,
    "*": _PREC_MUL,
    "/": _PREC_MUL,
    "%": _PREC_MUL,
    "==": _PREC_COMP,
    "!=": _PREC_COMP,
    ">": _PREC_COMP,
    ">=": _PREC_COMP,
    "<": _PREC_COMP,
    "<=": _PREC_COMP,
    "&&": _PREC_AND,
    "||": _PREC_OR,
}


def _format_pipe_arg(value: object) -> str:
    """Format a pipe argument (after the colon).

    Unlike expression tokens, pipe args are bare tokens — strings are
    NOT quoted unless they contain spaces (then use single quotes).
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    s = str(value)
    if " " in s:
        return f"'{s}'"
    return s


# ── Rx ────────────────────────────────────────────────────────────────


class Rx:
    """A reactive reference to a client-side state key.

    Serializes to \`{{ key }}\` via \`__str__\` / \`__format__\`.

    Supports Python operators that compile to template expressions:

    \`\`\`python
    count = Rx("count")
    count + 1              # → {{ count + 1 }}
    count > 0              # → {{ count > 0 }}
    (count > 0).then("yes", "no")  # → {{ count > 0 ? 'yes' : 'no' }}
    \`\`\`

    Pipe methods format values for display:

    \`\`\`python
    Rx("revenue").currency()       # → {{ revenue | currency }}
    Rx("name").upper().truncate(20) # → {{ name | upper | truncate:20 }}
    \`\`\`
    """

    __slots__ = ("_key", "_prec")

    def __init__(
        self, key: str | Callable[[], Rx] | _Node, _prec: int = _PREC_ATOM
    ) -> None:
        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_prec", _prec)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Rx objects are immutable")

    @property
    def key(self) -> str:
        """The resolved expression string (without \`{{ }}\` wrapper).

        Resolution walks the expression tree: leaf nodes return their key,
        operator nodes recurse into their children, and callable nodes
        (forward references) invoke the callable on access.
        """
        return _resolve(object.__getattribute__(self, "_key"))

    @classmethod
    def __get_pydantic_core_schema__(cls, source_type: Any, handler: Any) -> Any:
        from pydantic_core import core_schema

        return core_schema.no_info_plain_validator_function(
            cls._pydantic_validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: str(v),
                info_arg=False,
                return_schema=core_schema.str_schema(),
            ),
        )

    @classmethod
    def _pydantic_validate(cls, v: Any) -> Rx:
        if isinstance(v, cls):
            return v
        raise ValueError(f"Expected Rx, got {type(v)}")

    @property
    def prec(self) -> int:
        """Operator precedence level."""
        return object.__getattribute__(self, "_prec")

    def _wrap(self, min_prec: int) -> str:
        """Return key, wrapped in parens if precedence is too low."""
        if self.prec < min_prec:
            return f"({self.key})"
        return self.key

    # ── String conversion ────────────────────────────────────────────

    def __str__(self) -> str:
        return "{{ " + self.key + " }}"

    def __repr__(self) -> str:
        return f"Rx({self.key!r})"

    def __format__(self, format_spec: str) -> str:
        return str(self)

    # ── Dot-path access ──────────────────────────────────────────────

    def __getattr__(self, name: str) -> Rx:
        if name.startswith("_"):
            raise AttributeError(name)
        return Rx(_DotPath(self, name), _PREC_ATOM)

    # ── Index access ─────────────────────────────────────────────────

    def __getitem__(self, index: object) -> Rx:
        if isinstance(index, (int, str, Rx)):
            return Rx(_IndexPath(self, index), _PREC_ATOM)
        raise TypeError(
            f"Rx indices must be int, str, or Rx, not {type(index).__name__}"
        )

    def __iter__(self):
        raise TypeError(
            f"Rx({self.key!r}) is not iterable. "
            "Use str(rx) to get the template string, "
            "or rx[i] for index access."
        )

    # ── Arithmetic ───────────────────────────────────────────────────

    def __add__(self, other: object) -> Rx:
        return Rx(_BinOp("+", self, other), _PREC_ADD)

    def __radd__(self, other: object) -> Rx:
        return Rx(_BinOp("+", other, self), _PREC_ADD)

    def __sub__(self, other: object) -> Rx:
        return Rx(_BinOp("-", self, other), _PREC_ADD)

    def __rsub__(self, other: object) -> Rx:
        return Rx(_BinOp("-", other, self), _PREC_ADD)

    def __mul__(self, other: object) -> Rx:
        return Rx(_BinOp("*", self, other), _PREC_MUL)

    def __rmul__(self, other: object) -> Rx:
        return Rx(_BinOp("*", other, self), _PREC_MUL)

    def __truediv__(self, other: object) -> Rx:
        return Rx(_BinOp("/", self, other), _PREC_MUL)

    def __rtruediv__(self, other: object) -> Rx:
        return Rx(_BinOp("/", other, self), _PREC_MUL)

    def __mod__(self, other: object) -> Rx:
        return Rx(_BinOp("%", self, other), _PREC_MUL)

    def __rmod__(self, other: object) -> Rx:
        return Rx(_BinOp("%", other, self), _PREC_MUL)

    def __neg__(self) -> Rx:
        return Rx(_UnaryOp("-", self), _PREC_UNARY)

    def __pos__(self) -> Rx:
        return Rx(_UnaryOp("+", self), _PREC_UNARY)

    # ── Comparison ───────────────────────────────────────────────────

    def __eq__(self, other: object) -> Rx:  # type: ignore[override]  # ty:ignore[invalid-method-override]
        return Rx(_BinOp("==", self, other), _PREC_COMP)

    def __ne__(self, other: object) -> Rx:  # type: ignore[override]  # ty:ignore[invalid-method-override]
        return Rx(_BinOp("!=", self, other), _PREC_COMP)

    def __gt__(self, other: object) -> Rx:
        return Rx(_BinOp(">", self, other), _PREC_COMP)

    def __ge__(self, other: object) -> Rx:
        return Rx(_BinOp(">=", self, other), _PREC_COMP)

    def __lt__(self, other: object) -> Rx:
        return Rx(_BinOp("<", self, other), _PREC_COMP)

    def __le__(self, other: object) -> Rx:
        return Rx(_BinOp("<=", self, other), _PREC_COMP)

    # ── Logical ──────────────────────────────────────────────────────

    def __and__(self, other: object) -> Rx:
        return Rx(_BinOp("&&", self, other), _PREC_AND)

    def __rand__(self, other: object) -> Rx:
        return Rx(_BinOp("&&", other, self), _PREC_AND)

    def __or__(self, other: object) -> Rx:
        return Rx(_BinOp("||", self, other), _PREC_OR)

    def __ror__(self, other: object) -> Rx:
        return Rx(_BinOp("||", other, self), _PREC_OR)

    def __invert__(self) -> Rx:
        return Rx(_UnaryOp("!", self), _PREC_NOT)

    # ── Ternary ──────────────────────────────────────────────────────

    def then(self, if_true: object, if_false: object) -> Rx:
        """Ternary conditional: \`\`condition ? if_true : if_false\`\`."""
        return Rx(_Ternary(self, if_true, if_false), _PREC_TERNARY)

    # ── Pipes ────────────────────────────────────────────────────────

    def _pipe(self, name: str, arg: object = None) -> Rx:
        """Apply a pipe: \`key | name\` or \`key | name:arg\`."""
        return Rx(_Pipe(self, name, arg), _PREC_PIPE)

    # Number pipes
    def currency(self, code: str | None = None) -> Rx:
        return self._pipe("currency", code)

    def percent(self, decimals: int | None = None) -> Rx:
        return self._pipe("percent", decimals)

    def number(self, decimals: int | None = None) -> Rx:
        return self._pipe("number", decimals)

    def round(self, decimals: int = 0) -> Rx:
        return self._pipe("round", decimals)

    def compact(self, decimals: int | None = None) -> Rx:
        return self._pipe("compact", decimals)

    def abs(self) -> Rx:
        return self._pipe("abs")

    # Date pipes
    def date(self, format: str | None = None) -> Rx:
        return self._pipe("date", format)

    def time(self) -> Rx:
        return self._pipe("time")

    def datetime(self) -> Rx:
        return self._pipe("datetime")

    # String pipes
    def upper(self) -> Rx:
        return self._pipe("upper")

    def lower(self) -> Rx:
        return self._pipe("lower")

    def truncate(self, max_length: int) -> Rx:
        return self._pipe("truncate", max_length)

    def pluralize(self, word: str | None = None) -> Rx:
        return self._pipe("pluralize", word)

    # Array pipes
    def length(self) -> Rx:
        return self._pipe("length")

    def join(self, separator: str | None = None) -> Rx:
        return self._pipe("join", separator)

    def first(self) -> Rx:
        return self._pipe("first")

    def last(self) -> Rx:
        return self._pipe("last")

    def selectattr(self, attr: str) -> Rx:
        return self._pipe("selectattr", attr)

    def rejectattr(self, attr: str) -> Rx:
        return self._pipe("rejectattr", attr)

    # Default
    def default(self, value: object) -> Rx:
        return self._pipe("default", value)


class LoopItem(Rx):
    """Rx subclass returned by \`ForEach.__enter__\`.

    Acts as an Rx keyed to an auto-generated \`let\` binding for \`$item\`.
    Provides \`get_index()\` for the companion \`$index\` binding and
    supports tuple destructuring matching \`enumerate\` order:

    \`\`\`python
    with ForEach("items") as (i, item):
        Text(f"{i + 1}. {item.name}")
    \`\`\`
    """

    __slots__ = ("_index_rx",)

    def __init__(self, item_key: str, index_key: str) -> None:
        super().__init__(item_key)
        object.__setattr__(self, "_index_rx", Rx(index_key))

    def get_index(self) -> Rx:
        """Return an Rx reference to this loop's iteration index."""
        return object.__getattribute__(self, "_index_rx")

    def __iter__(self):
        """Support \`as (idx, item)\` destructuring (enumerate order)."""
        yield object.__getattribute__(self, "_index_rx")
        yield Rx(self.key)


def _coerce_rx(value: object) -> object:
    """Recursively convert Rx instances to their string form."""
    if isinstance(value, Rx):
        return str(value)
    if isinstance(value, dict):
        return {k: _coerce_rx(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_coerce_rx(v) for v in value]
    return value


def _sanitize_floats(value: object) -> object:
    """Replace non-finite floats (NaN, Inf, -Inf) with None for JSON safety."""
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {k: _sanitize_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_floats(v) for v in value]
    return value


# ── Public type alias ────────────────────────────────────────────────

RxStr = str | Rx
"""A string that also accepts an \`Rx\` reactive reference.

Use this as the type annotation for component/action fields whose value
can be either a literal string or a reactive reference:

\`\`\`python
class MyComponent(Component):
    label: RxStr = ""
\`\`\`
"""

# ── State proxy ──────────────────────────────────────────────────────


class _StateProxy:
    """Proxy that creates top-level \`Rx\` references via attribute access.

    \`STATE.groups\` is equivalent to \`Rx("groups")\`, providing a
    concise way to reference state keys without separate declarations:

    \`\`\`python
    from prefab_ui.rx import STATE

    STATE.groups          # Rx("groups")
    STATE.groups.name     # Rx("groups.name")  — chains via Rx.__getattr__
    \`\`\`
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> Rx:
        if name.startswith("_"):
            raise AttributeError(name)
        return Rx(name)

    def __repr__(self) -> str:
        return "STATE"


#: Proxy for accessing state keys as reactive references.
#: \`STATE.count\` is equivalent to \`Rx("count")\`.
STATE: _StateProxy = _StateProxy()


# ── Built-in reactive variables ──────────────────────────────────────

#: The current iteration item inside a \`ForEach\` loop.
#: Chains via dot-path: \`Item.title\` → \`{{ $item.title }}\`.
ITEM: Rx = Rx("$item")

#: The iteration index inside a \`ForEach\` loop.
INDEX: Rx = Rx("$index")

#: The event value in \`on_change\` / \`on_submit\` handlers.
EVENT: Rx = Rx("$event")

#: The error message in \`on_error\` handlers.
ERROR: Rx = Rx("$error")

#: The action result in \`on_success\` handlers.
RESULT: Rx = Rx("$result")
`,"prefab_ui/rx/mcp.py":`"""MCP-specific reactive references.

These references resolve to values injected by the MCP Apps host. They're
only meaningful when the renderer is connected to an MCP host — in
standalone mode they'll be undefined.
"""

from prefab_ui.rx import Rx

#: The MCP host context. Provides reactive access to host environment
#: state like display mode and theme:
#:
#: \`\`\`python
#: HOST.displayMode        # \`{{ $host.displayMode }}\`
#: HOST.theme              # \`{{ $host.theme }}\`
#: HOST.availableDisplayModes  # \`{{ $host.availableDisplayModes }}\`
#: \`\`\`
HOST: Rx = Rx("$host")
`,"prefab_ui/themes/__init__.py":`"""Theme configuration for Prefab applications.

Themes customize the visual appearance of Prefab UIs.  Each theme has
three CSS layers:

- \`light_css\` -- CSS declarations scoped to light mode (injected inside \`:root {}\`)
- \`dark_css\` -- CSS declarations scoped to dark mode (injected inside \`.dark {}\`)
- \`css\` -- arbitrary CSS injected as-is (for component class overrides, gradients, etc.)

The \`accent\` field accepts a Tailwind color name (\`"blue"\`, \`"amber-500"\`),
a CSS color string (\`"#3b82f6"\`), or an OKLCH hue number (0-360).

**Usage:**

\`\`\`python
from prefab_ui import PrefabApp
from prefab_ui.themes import Basic, Presentation, Theme

# Single-hue theme
app = PrefabApp(view=my_view, theme=Basic(accent="green"))

# Always-dark data dashboard theme
app = PrefabApp(view=my_view, theme=Presentation())

# Total-conversion novelty themes
app = PrefabApp(view=my_view, theme=Windows2000())

# Custom declarations
app = PrefabApp(
    view=my_view,
    theme=Theme(
        light_css="--primary: oklch(0.6 0.24 260);",
        dark_css="--primary: oklch(0.7 0.18 260);",
    ),
)
\`\`\`

If \`dark_css\` is omitted, the \`light_css\` values are used for both modes.

For backwards compatibility, \`light_css\` and \`dark_css\` also accept dicts
of CSS variable overrides (\`{"primary": "oklch(...)"}\`\`), which are
automatically converted to declaration strings.
"""

from prefab_ui.themes.base import Theme
from prefab_ui.themes.basic import Basic
from prefab_ui.themes.minimal import Minimal
from prefab_ui.themes.myspace import MySpace
from prefab_ui.themes.presentation import Presentation
from prefab_ui.themes.windows_2000 import Windows2000

__all__ = ["Basic", "Minimal", "MySpace", "Presentation", "Theme", "Windows2000"]
`,"prefab_ui/themes/base.py":`"""Base theme class and Tailwind color palette."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, field_validator

# fmt: off
_TAILWIND_COLORS: dict[str, str] = {
    "red-50": "#fef2f2", "red-100": "#fee2e2", "red-200": "#fecaca",
    "red-300": "#fca5a5", "red-400": "#f87171", "red-500": "#ef4444",
    "red-600": "#dc2626", "red-700": "#b91c1c", "red-800": "#991b1b",
    "red-900": "#7f1d1d", "red-950": "#450a0a",
    "orange-50": "#fff7ed", "orange-100": "#ffedd5", "orange-200": "#fed7aa",
    "orange-300": "#fdba74", "orange-400": "#fb923c", "orange-500": "#f97316",
    "orange-600": "#ea580c", "orange-700": "#c2410c", "orange-800": "#9a3412",
    "orange-900": "#7c2d12", "orange-950": "#431407",
    "amber-50": "#fffbeb", "amber-100": "#fef3c7", "amber-200": "#fde68a",
    "amber-300": "#fcd34d", "amber-400": "#fbbf24", "amber-500": "#f59e0b",
    "amber-600": "#d97706", "amber-700": "#b45309", "amber-800": "#92400e",
    "amber-900": "#78350f", "amber-950": "#451a03",
    "yellow-50": "#fefce8", "yellow-100": "#fef9c3", "yellow-200": "#fef08a",
    "yellow-300": "#fde047", "yellow-400": "#facc15", "yellow-500": "#eab308",
    "yellow-600": "#ca8a04", "yellow-700": "#a16207", "yellow-800": "#854d0e",
    "yellow-900": "#713f12", "yellow-950": "#422006",
    "lime-50": "#f7fee7", "lime-100": "#ecfccb", "lime-200": "#d9f99d",
    "lime-300": "#bef264", "lime-400": "#a3e635", "lime-500": "#84cc16",
    "lime-600": "#65a30d", "lime-700": "#4d7c0f", "lime-800": "#3f6212",
    "lime-900": "#365314", "lime-950": "#1a2e05",
    "green-50": "#f0fdf4", "green-100": "#dcfce7", "green-200": "#bbf7d0",
    "green-300": "#86efac", "green-400": "#4ade80", "green-500": "#22c55e",
    "green-600": "#16a34a", "green-700": "#15803d", "green-800": "#166534",
    "green-900": "#14532d", "green-950": "#052e16",
    "emerald-50": "#ecfdf5", "emerald-100": "#d1fae5", "emerald-200": "#a7f3d0",
    "emerald-300": "#6ee7b7", "emerald-400": "#34d399", "emerald-500": "#10b981",
    "emerald-600": "#059669", "emerald-700": "#047857", "emerald-800": "#065f46",
    "emerald-900": "#064e3b", "emerald-950": "#022c22",
    "teal-50": "#f0fdfa", "teal-100": "#ccfbf1", "teal-200": "#99f6e4",
    "teal-300": "#5eead4", "teal-400": "#2dd4bf", "teal-500": "#14b8a6",
    "teal-600": "#0d9488", "teal-700": "#0f766e", "teal-800": "#115e59",
    "teal-900": "#134e4a", "teal-950": "#042f2e",
    "cyan-50": "#ecfeff", "cyan-100": "#cffafe", "cyan-200": "#a5f3fc",
    "cyan-300": "#67e8f9", "cyan-400": "#22d3ee", "cyan-500": "#06b6d4",
    "cyan-600": "#0891b2", "cyan-700": "#0e7490", "cyan-800": "#155e75",
    "cyan-900": "#164e63", "cyan-950": "#083344",
    "sky-50": "#f0f9ff", "sky-100": "#e0f2fe", "sky-200": "#bae6fd",
    "sky-300": "#7dd3fc", "sky-400": "#38bdf8", "sky-500": "#0ea5e9",
    "sky-600": "#0284c7", "sky-700": "#0369a1", "sky-800": "#075985",
    "sky-900": "#0c4a6e", "sky-950": "#082f49",
    "blue-50": "#eff6ff", "blue-100": "#dbeafe", "blue-200": "#bfdbfe",
    "blue-300": "#93c5fd", "blue-400": "#60a5fa", "blue-500": "#3b82f6",
    "blue-600": "#2563eb", "blue-700": "#1d4ed8", "blue-800": "#1e40af",
    "blue-900": "#1e3a8a", "blue-950": "#172554",
    "indigo-50": "#eef2ff", "indigo-100": "#e0e7ff", "indigo-200": "#c7d2fe",
    "indigo-300": "#a5b4fc", "indigo-400": "#818cf8", "indigo-500": "#6366f1",
    "indigo-600": "#4f46e5", "indigo-700": "#4338ca", "indigo-800": "#3730a3",
    "indigo-900": "#312e81", "indigo-950": "#1e1b4b",
    "violet-50": "#f5f3ff", "violet-100": "#ede9fe", "violet-200": "#ddd6fe",
    "violet-300": "#c4b5fd", "violet-400": "#a78bfa", "violet-500": "#8b5cf6",
    "violet-600": "#7c3aed", "violet-700": "#6d28d9", "violet-800": "#5b21b6",
    "violet-900": "#4c1d95", "violet-950": "#2e1065",
    "purple-50": "#faf5ff", "purple-100": "#f3e8ff", "purple-200": "#e9d5ff",
    "purple-300": "#d8b4fe", "purple-400": "#c084fc", "purple-500": "#a855f7",
    "purple-600": "#9333ea", "purple-700": "#7e22ce", "purple-800": "#6b21a8",
    "purple-900": "#581c87", "purple-950": "#3b0764",
    "fuchsia-50": "#fdf4ff", "fuchsia-100": "#fae8ff", "fuchsia-200": "#f5d0fe",
    "fuchsia-300": "#f0abfc", "fuchsia-400": "#e879f9", "fuchsia-500": "#d946ef",
    "fuchsia-600": "#c026d3", "fuchsia-700": "#a21caf", "fuchsia-800": "#86198f",
    "fuchsia-900": "#701a75", "fuchsia-950": "#4a044e",
    "pink-50": "#fdf2f8", "pink-100": "#fce7f3", "pink-200": "#fbcfe8",
    "pink-300": "#f9a8d4", "pink-400": "#f472b6", "pink-500": "#ec4899",
    "pink-600": "#db2777", "pink-700": "#be185d", "pink-800": "#9d174d",
    "pink-900": "#831843", "pink-950": "#500724",
    "rose-50": "#fff1f2", "rose-100": "#ffe4e6", "rose-200": "#fecdd3",
    "rose-300": "#fda4af", "rose-400": "#fb7185", "rose-500": "#f43f5e",
    "rose-600": "#e11d48", "rose-700": "#be123c", "rose-800": "#9f1239",
    "rose-900": "#881337", "rose-950": "#4c0519",
}
# fmt: on


def _vars_to_css(d: dict[str, str]) -> str:
    """Convert \`{"primary": "oklch(...)"}\` to \`--primary: oklch(...);\`."""
    return " ".join(f"--{k}: {v};" for k, v in d.items())


_NO_GRADIENT_CSS = """
.pf-progress-variant-default,
.pf-progress-variant-success,
.pf-progress-variant-warning,
.pf-progress-variant-destructive,
.pf-progress-variant-info,
.pf-slider-variant-default,
.pf-slider-variant-success,
.pf-slider-variant-warning,
.pf-slider-variant-destructive,
.pf-slider-variant-info { background-image: none; }
.pf-ring-variant-default { stroke: var(--primary); }
.pf-ring-variant-success { stroke: var(--success); }
.pf-ring-variant-warning { stroke: var(--warning); }
.pf-ring-variant-destructive { stroke: var(--destructive); }
.pf-ring-variant-info { stroke: var(--info); }
"""


def _google_font_import(family: str) -> str:
    """Generate a Google Fonts \`@import\` for the given family name."""
    encoded = family.replace(" ", "+")
    return f"@import url('https://fonts.googleapis.com/css2?family={encoded}:wght@400;500;600;700&display=swap');\\n"


class Theme(BaseModel):
    """CSS theme with light/dark variable declarations and freeform CSS.

    \`light_css\` and \`dark_css\` contain CSS declarations (no selectors) that
    the renderer wraps in \`:root {}\` and \`.dark {}\` respectively.
    \`css\` is injected as-is for mode-agnostic rules like component class overrides.

    \`accent\` controls the theme's primary color.  It accepts three forms:

    - **numeric** (\`float\` or \`Accent\` enum): an OKLCH hue 0-360,
      injected as \`--accent-hue\` so CSS templates can reference it with
      \`var(--accent-hue)\`.
    - **string**: a literal CSS color (hex, oklch, etc.) or Tailwind color
      name (e.g. \`"amber-500"\`) applied directly to \`--primary\` and \`--ring\`.
    - **None**: no accent injection; templates using \`var(--accent-hue)\`
      fall back to the renderer's base theme colors.

    \`mode\` forces a specific color scheme regardless of OS preference.

    \`light_css\` and \`dark_css\` also accept dicts for backwards compatibility.
    """

    light_css: str = ""
    dark_css: str | None = None
    css: str = ""
    mode: Literal["light", "dark"] | None = None
    accent: float | str | None = None
    font: str | None = None
    font_mono: str | None = None
    gradient: bool = True

    @field_validator("accent", mode="before")
    @classmethod
    def _coerce_accent(cls, v: Any) -> float | str | None:
        """Resolve Tailwind color names like \`'amber-500'\` or \`'amber'\`."""
        if isinstance(v, str):
            key = v if "-" in v else f"{v}-500"
            if key in _TAILWIND_COLORS:
                return _TAILWIND_COLORS[key]
        return v

    @field_validator("light_css", "dark_css", mode="before")
    @classmethod
    def _coerce_dict(cls, v: dict[str, str] | str | None) -> str | None:
        if isinstance(v, dict):
            return _vars_to_css(v)
        return v

    def to_json(self) -> dict[str, str]:
        """Serialize to the protocol wire format.

        Returns \`{"light": "...", "dark": "...", "css": "..."}\` with
        dark falling back to light when not explicitly set.
        """
        light = self.light_css
        dark = self.dark_css if self.dark_css is not None else self.light_css

        if isinstance(self.accent, str):
            # String accent: override primary and ring directly.
            # Appended so they win over any OKLCH template declarations.
            color_vars = f" --primary: {self.accent}; --ring: {self.accent};"
            light = (light + color_vars).strip()
            dark = (dark + color_vars).strip()
        elif self.accent is not None:
            # Numeric accent: inject --accent-hue for OKLCH templates.
            hue_var = f"--accent-hue: {self.accent};"
            light = f"{hue_var} {light}".strip() if light else hue_var
            dark = f"{hue_var} {dark}".strip() if dark else hue_var

        css = self.css
        font_vars = ""
        if self.font is not None:
            font_vars += (
                f" --font-sans: '{self.font}', ui-sans-serif, system-ui, sans-serif;"
            )
            css = _google_font_import(self.font) + css
        if self.font_mono is not None:
            font_vars += f" --font-mono: '{self.font_mono}', ui-monospace, monospace;"
            css = _google_font_import(self.font_mono) + css
        if font_vars:
            light = (light + font_vars).strip()
            dark = (dark + font_vars).strip()

        if not self.gradient:
            css += _NO_GRADIENT_CSS

        result: dict[str, str] = {"light": light, "dark": dark, "css": css}
        if self.mode is not None:
            result["mode"] = self.mode
        return result

    def to_css(self) -> str:
        """Compile theme to a CSS string with standard :root / .dark selectors."""
        j = self.to_json()
        light = j.get("light", "")
        dark = j.get("dark", "")
        freeform = j.get("css", "")

        imports, rest = [], []
        for line in freeform.split("\\n"):
            (imports if line.strip().startswith("@import") else rest).append(line)
        freeform = "\\n".join(rest)

        result = "\\n".join(imports) + ("\\n" if imports else "")
        if light:
            result += f":root {{\\n  {light}\\n}}\\n"
        if dark:
            result += f".dark {{\\n  {dark}\\n}}\\n"
        if freeform.strip():
            result += freeform.strip() + "\\n"

        return result
`,"prefab_ui/themes/basic.py":`"""Basic single-hue theme."""

from __future__ import annotations

from typing import Any

from prefab_ui.themes.base import Theme

_BASIC_LIGHT_CSS = (
    "--primary: oklch(0.6 0.24 var(--accent-hue));"
    " --primary-foreground: oklch(0.985 0 0);"
    " --ring: oklch(0.6 0.24 var(--accent-hue));"
    " --chart-1: oklch(0.65 0.25 var(--accent-hue));"
    " --chart-2: oklch(0.65 0.25 calc(var(--accent-hue) + 72));"
    " --chart-3: oklch(0.65 0.25 calc(var(--accent-hue) + 144));"
    " --chart-4: oklch(0.65 0.25 calc(var(--accent-hue) + 216));"
    " --chart-5: oklch(0.65 0.25 calc(var(--accent-hue) + 288));"
)

_BASIC_DARK_CSS = (
    "--primary: oklch(0.7 0.18 var(--accent-hue));"
    " --primary-foreground: oklch(0.205 0 0);"
    " --ring: oklch(0.7 0.18 var(--accent-hue));"
    " --chart-1: oklch(0.72 0.22 var(--accent-hue));"
    " --chart-2: oklch(0.72 0.22 calc(var(--accent-hue) + 72));"
    " --chart-3: oklch(0.72 0.22 calc(var(--accent-hue) + 144));"
    " --chart-4: oklch(0.72 0.22 calc(var(--accent-hue) + 216));"
    " --chart-5: oklch(0.72 0.22 calc(var(--accent-hue) + 288));"
)


class Basic(Theme):
    """Color-scheme-aware theme driven by a single accent hue.

    Generates \`primary\`, \`ring\`, and five evenly-spaced chart colors
    using \`var(--accent-hue)\` so changing \`accent\` is all that is needed.
    Both light and dark modes are styled automatically.

    With \`accent=None\` (default), no color overrides are emitted and the
    renderer's neutral defaults are used.

    \`accent\` is an OKLCH hue (0-360), a CSS color string, or a Tailwind
    color name.  Use \`Accent\` constants for named hues:
    \`Basic(accent=Accent.GREEN)\`.
    """

    accent: float | str | None = None

    def to_json(self) -> dict[str, Any]:
        """Emit accent-driven CSS only when accent is set."""
        if self.accent is None:
            return Theme(
                mode=self.mode,
                css=self.css,
                font=self.font,
                font_mono=self.font_mono,
                gradient=self.gradient,
            ).to_json()
        return Theme(
            light_css=_BASIC_LIGHT_CSS,
            dark_css=_BASIC_DARK_CSS,
            accent=self.accent,
            mode=self.mode,
            css=self.css,
            font=self.font,
            font_mono=self.font_mono,
            gradient=self.gradient,
        ).to_json()
`,"prefab_ui/themes/minimal.py":`"""Minimal theme — strips all renderer defaults for full manual control."""

from __future__ import annotations

from prefab_ui.themes.base import Theme


class Minimal(Theme):
    """Strips the renderer's default padding, gaps, and gradients.

    Use this when you want a blank canvas and full control over every
    spacing and styling decision. All layout must be specified explicitly
    via component kwargs (\`gap\`, \`css_class\`, etc.).
    """

    light_css: str = "--card-padding-y: 0; --layout-gap: 0;"
    css: str = ".pf-app-root { padding: 0; }"
    gradient: bool = False
`,"prefab_ui/themes/myspace.py":`"""MySpace theme — black background, neon glow, Comic Neue, tasteful sparkles.

Inspired by Anders Swanson's (@dataders) MySpace mod of Prefab, built for his
dashboard bake-off: https://github.com/dataders/fusion_issue_analysis
"""

from __future__ import annotations

from typing import Literal

from prefab_ui.themes.base import Theme

# The 2003 profile palette: hot pink, cyan, lime, and a black ground to make
# them glow. Every color is a variable so charts and status states inherit it.
_MYSPACE_VARS = (
    "--radius: 0;"
    " --card-padding-y: 1rem;"
    " --layout-gap: 1rem;"
    " --background: #0a0a0a;"
    " --foreground: #39ff14;"
    " --card: rgba(10, 10, 10, 0.92);"
    " --card-foreground: #39ff14;"
    " --popover: #0a0a0a;"
    " --popover-foreground: #39ff14;"
    " --primary: #ff69b4;"
    " --primary-foreground: #0a0a0a;"
    " --secondary: #1a0a14;"
    " --secondary-foreground: #00ffff;"
    " --muted: #14141e;"
    " --muted-foreground: #00ffff;"
    " --accent: #ff1493;"
    " --accent-foreground: #0a0a0a;"
    " --border: #ff69b4;"
    " --input: #0a0a0a;"
    " --ring: #00ffff;"
    " --destructive: #ff2d55;"
    " --success: #39ff14;"
    " --warning: #ffff00;"
    " --info: #00ffff;"
    " --chart-1: #ff69b4;"
    " --chart-2: #00ffff;"
    " --chart-3: #39ff14;"
    " --chart-4: #ffff00;"
    " --chart-5: #ff1493;"
    # Glow recipes
    " --ms-glow-pink: 0 0 10px #ff69b4, 0 0 20px rgba(255, 20, 147, 0.5);"
    " --ms-glow-cyan: 0 0 10px #00ffff, 0 0 20px rgba(0, 255, 255, 0.4);"
    " --ms-glow-lime: 0 0 10px #39ff14, 0 0 20px rgba(57, 255, 20, 0.4);"
)

# A faint tiled star field. Inlined as a data URI so the theme stays
# self-contained — no network request, works offline and in shadow DOM.
_STAR_TILE = (
    "url(\\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg'"
    " width='72' height='72'%3E%3Ctext x='10' y='34' font-size='19'"
    " opacity='0.05'%3E%E2%AD%90%3C/text%3E%3C/svg%3E\\")"
)

_MYSPACE_CSS = f"""\\
.pf-app-root {{
  background-color: #0a0a0a;
  background-image: {_STAR_TILE};
  color: #39ff14;
  padding: 1.5rem;
}}

h1, h2, h3, h4,
.pf-card-title {{
  color: #ff69b4;
  text-shadow: var(--ms-glow-pink);
  font-weight: 700;
}}

/* Cards glow cyan by default. The .pf-neon-* utilities below recolor
   individual cards the way a 2003 profile alternated section colors. */
.pf-card {{
  background: rgba(10, 10, 10, 0.92);
  border: 2px solid #00ffff;
  box-shadow: var(--ms-glow-cyan);
  --tw-ring-shadow: 0 0 #0000;
}}
.pf-card-description {{
  color: #00ffff;
}}

.pf-button {{
  color: #0a0a0a;
  border: 2px solid #00ffff;
  font-weight: 700;
}}
.pf-button-variant-default {{
  background: linear-gradient(180deg, #ff69b4 0%, #ff1493 100%);
  box-shadow: var(--ms-glow-pink);
}}
.pf-button-variant-default:hover {{
  background: linear-gradient(180deg, #00ffff 0%, #00b8b8 100%);
  box-shadow: var(--ms-glow-cyan);
}}
.pf-button-variant-destructive {{
  background: linear-gradient(180deg, #ff2d55 0%, #b3122f 100%);
  border-color: #ff2d55;
  box-shadow: 0 0 10px #ff2d55;
}}
.pf-button-variant-secondary {{
  background: linear-gradient(180deg, #39ff14 0%, #1faa06 100%);
  border-color: #39ff14;
  box-shadow: var(--ms-glow-lime);
}}
.pf-button-variant-outline {{
  background: transparent;
  color: #00ffff;
  border-color: #00ffff;
  box-shadow: var(--ms-glow-cyan);
}}
.pf-button-variant-ghost,
.pf-button-variant-link {{
  background: none;
  border-color: transparent;
  box-shadow: none;
  color: #00ffff;
}}
.pf-button-variant-ghost:hover {{
  background: rgba(0, 255, 255, 0.12);
  border-color: #00ffff;
  box-shadow: var(--ms-glow-cyan);
}}
.pf-button-variant-link {{
  text-decoration: underline;
}}

.pf-input,
.pf-textarea,
.pf-select-trigger,
.pf-combobox-trigger,
.pf-native-select {{
  background: #0a0a0a;
  color: #39ff14;
  border: 2px solid #ff69b4;
  box-shadow: inset 0 0 8px rgba(255, 105, 180, 0.4);
}}
.pf-input:focus-visible,
.pf-textarea:focus-visible,
.pf-select-trigger:focus-visible {{
  border-color: #00ffff;
  box-shadow: var(--ms-glow-cyan);
  --tw-ring-shadow: 0 0 #0000;
}}

.pf-table-head {{
  color: #ff69b4;
  text-shadow: 0 0 6px #ff69b4;
  font-weight: 700;
  letter-spacing: 0.05em;
}}
.pf-table-cell {{
  color: #39ff14;
}}
.pf-table-row {{
  border-color: rgba(255, 105, 180, 0.35);
}}
.pf-table-row:hover {{
  background: rgba(255, 20, 147, 0.15);
}}

.pf-progress,
.pf-progress-track {{
  background: #0a0a0a;
  border: 1px solid #ff69b4;
}}
.pf-progress:not(.pf-progress-vertical),
.pf-progress-track {{
  height: 14px;
}}
.pf-progress-vertical {{
  width: 14px;
}}
/* Progress nests .pf-progress inside .pf-progress — flatten the inner one so
   the neon border is drawn once. */
.pf-progress .pf-progress,
.pf-progress .pf-progress-track {{
  border: none;
  height: 100%;
}}
.pf-progress-indicator {{
  box-shadow: 0 0 12px currentColor;
}}
.pf-progress-label,
.pf-progress-value {{
  color: #00ffff;
}}

.pf-slider-track {{
  background: #0a0a0a;
  border: 1px solid #ff69b4;
}}
.pf-slider-thumb {{
  background: #ff69b4;
  border: 2px solid #00ffff;
  box-shadow: var(--ms-glow-pink);
}}

.pf-badge {{
  background: rgba(255, 20, 147, 0.15);
  border: 1px solid #ff69b4;
  color: #ff69b4;
  box-shadow: 0 0 6px rgba(255, 105, 180, 0.6);
  font-weight: 700;
}}
.pf-badge-variant-success {{ color: #39ff14; border-color: #39ff14; background: rgba(57, 255, 20, 0.12); }}
.pf-badge-variant-warning {{ color: #ffff00; border-color: #ffff00; background: rgba(255, 255, 0, 0.12); }}
.pf-badge-variant-info {{ color: #00ffff; border-color: #00ffff; background: rgba(0, 255, 255, 0.12); }}

.pf-tabs-trigger {{
  color: #00ffff;
  border: 1px solid transparent;
}}
.pf-tabs-trigger[data-active] {{
  color: #ff69b4;
  border-color: #ff69b4;
  box-shadow: var(--ms-glow-pink);
}}

.pf-dialog-content,
.pf-alert-dialog-content,
.pf-popover-content,
.pf-dropdown-menu-content,
.pf-select-content,
.pf-combobox-content {{
  background: #0a0a0a;
  color: #39ff14;
  border: 2px solid #ff69b4;
  box-shadow: var(--ms-glow-pink);
}}
.pf-tooltip-content {{
  background: #0a0a0a;
  color: #00ffff;
  border: 1px solid #00ffff;
  box-shadow: var(--ms-glow-cyan);
}}

.pf-separator-horizontal {{
  background: linear-gradient(90deg, transparent, #ff69b4, #00ffff, transparent);
  height: 2px;
}}
.pf-separator-vertical {{
  background: linear-gradient(180deg, transparent, #ff69b4, #00ffff, transparent);
  width: 2px;
}}

.pf-alert {{
  background: rgba(10, 10, 10, 0.92);
  border: 2px dashed #ffff00;
  color: #39ff14;
}}

.pf-code,
.pf-kbd {{
  background: #000;
  color: #39ff14;
  border: 1px solid #39ff14;
  font-family: 'Courier New', monospace;
}}

/* Carousel(continuous=True) is the scrolling marquee — give it the
   cyan rails a 2003 profile banner had. */
.pf-carousel {{
  border-top: 2px solid #00ffff;
  border-bottom: 2px solid #00ffff;
  padding: 6px 0;
}}

/* ── Profile decor ────────────────────────────────────────────────────────
   Utility classes the theme brings with it, for the parts of a MySpace page
   that are content rather than styling. They compose onto ordinary Spans
   and Divs and only exist while this theme is applied. */

.pf-neon-pink {{ border-color: #ff69b4; box-shadow: var(--ms-glow-pink); }}
.pf-neon-cyan {{ border-color: #00ffff; box-shadow: var(--ms-glow-cyan); }}
.pf-neon-lime {{ border-color: #39ff14; box-shadow: var(--ms-glow-lime); }}
.pf-neon-yellow {{ border-color: #ffff00; box-shadow: 0 0 10px #ffff00; }}

/* The hit counter: sunken black LED digits. */
.pf-visitor-counter {{
  background: #000;
  border: 2px inset #808080;
  color: #39ff14;
  display: inline-block;
  font-family: 'Courier New', monospace;
  letter-spacing: 0.15em;
  padding: 4px 12px;
}}

.pf-construction {{
  border: 3px dashed #ffff00;
  background: repeating-linear-gradient(
    45deg,
    rgba(255, 255, 0, 0.06) 0 10px,
    rgba(0, 0, 0, 0.1) 10px 20px
  );
  padding: 0.75rem;
  text-align: center;
}}

/* Animations stay behind a reduced-motion guard. Blinking text at 1Hz is a
   genuine vestibular and photosensitivity risk, so viewers who have asked
   their OS for less motion get the styling without the movement. */
@media (prefers-reduced-motion: no-preference) {{
  @keyframes pf-blink {{ 0%, 49% {{ opacity: 1; }} 50%, 100% {{ opacity: 0; }} }}
  @keyframes pf-rainbow {{
    0% {{ color: #ff0000; }} 16% {{ color: #ff8800; }} 33% {{ color: #ffff00; }}
    50% {{ color: #39ff14; }} 66% {{ color: #00ffff; }} 83% {{ color: #ff69b4; }}
    100% {{ color: #ff0000; }}
  }}
  @keyframes pf-sparkle {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.5; transform: scale(1.3); }}
  }}
  .pf-blink {{ animation: pf-blink 1s step-end infinite; }}
  .pf-rainbow {{ animation: pf-rainbow 3s linear infinite; }}
  .pf-sparkle {{ animation: pf-sparkle 2s ease-in-out infinite; display: inline-block; }}
}}
.pf-rainbow {{ font-weight: 700; }}
"""


class MySpace(Theme):
    """Total-conversion theme that renders any app as a 2003 profile page.

    Black ground with a tiled star field, neon pink and cyan glow on every
    border, Comic Neue, and a lime-green body text that has no business being
    as readable as it is.  Charts run hot pink, cyan, lime, yellow, magenta.

    Every standard component is restyled, so an existing app converts by
    changing one line.  The theme also ships profile-decor utility classes
    that only exist while it is applied: \`pf-neon-pink\`, \`pf-neon-cyan\`,
    \`pf-neon-lime\`, \`pf-neon-yellow\`, \`pf-visitor-counter\`, \`pf-construction\`,
    \`pf-blink\`, \`pf-rainbow\`, and \`pf-sparkle\`.

    The three animated classes are wrapped in a \`prefers-reduced-motion\`
    guard, so they hold still for viewers who have asked their OS for less
    motion.  For a scrolling banner use \`Carousel(continuous=True)\`, which the
    theme styles with cyan rails.

    Inspired by Anders Swanson's (@dataders) MySpace mod of Prefab, built for
    his dashboard bake-off:
    https://github.com/dataders/fusion_issue_analysis

    **Example:**

    \`\`\`python
    from prefab_ui.app import PrefabApp
    from prefab_ui.components import Card, CardContent, Div, Metric, Span
    from prefab_ui.themes import MySpace

    with Div() as view:
        Span("You are visitor #13,337", css_class="pf-visitor-counter")
        with Card(css_class="pf-neon-pink"):
            with CardContent():
                Metric(label="Open Issues", value="1,284")

    PrefabApp(view=view, theme=MySpace())
    \`\`\`
    """

    mode: Literal["light", "dark"] | None = "dark"
    light_css: str = _MYSPACE_VARS
    dark_css: str | None = _MYSPACE_VARS
    css: str = _MYSPACE_CSS
    font: str | None = "Comic Neue"
`,"prefab_ui/themes/presentation.py":`"""Presentation (always-dark data dashboard) theme."""

from __future__ import annotations

from prefab_ui.themes.base import Theme

_PRESENTATION_VARS = (
    # Blue-tinted dark chrome (Tailwind Slate palette)
    "--card-padding-y: 2.5rem; --layout-gap: 1.5rem;"
    " --background: #0f1117;"
    " --foreground: #e2e8f0;"
    " --card: #1a1d2e;"
    " --card-foreground: #f1f5f9;"
    " --popover: #1a1d2e;"
    " --popover-foreground: #f1f5f9;"
    " --secondary: #252840;"
    " --secondary-foreground: #e2e8f0;"
    " --muted: #252840;"
    " --muted-foreground: #94a3b8;"
    " --accent: #2a2d3e;"
    " --accent-foreground: #e2e8f0;"
    " --destructive: #f472b6;"
    " --success: #34d399;"
    " --warning: #f59e0b;"
    " --info: #818cf8;"
    " --border: #1e2235;"
    " --input: #2a2d3e;"
    # Accent-driven primary (buttons, inputs, switches, focus rings)
    " --primary: oklch(0.7 0.18 var(--accent-hue, 275));"
    " --primary-foreground: oklch(0.205 0 0);"
    " --ring: oklch(0.7 0.18 var(--accent-hue, 275));"
    # Chart palette: accent + fixed emerald, amber, pink, sky
    " --chart-1: oklch(0.72 0.22 var(--accent-hue, 275));"
    " --chart-2: #34d399;"
    " --chart-3: #f59e0b;"
    " --chart-4: #f472b6;"
    " --chart-5: #38bdf8;"
)

_PRESENTATION_CSS = """\\
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* App root — centered with max-width for slide-like presentation */
.pf-app-root {
  padding: 2rem;
  max-width: 64rem;
  margin: 0 auto;
}

/* Font */
.pf-card, .pf-table {
  font-family: 'Inter', ui-sans-serif, system-ui, sans-serif;
}

/* Card — generous horizontal padding for slide-like presentation */
.pf-card-header,
.pf-card-content {
  padding-left: 2rem;
  padding-right: 2rem;
}

/* Progress/Slider — dark navy tracks */
.pf-progress,
.pf-progress-track {
  background: #252840;
}
.pf-slider-track {
  background: #252840;
}
.pf-progress-target {
  background: #f1f5f9;
  opacity: 0.5;
}

/* Badge — tinted backgrounds, consistent border-radius */
.pf-badge {
  border-radius: 6px;
  font-weight: 600;
  font-size: 0.9rem;
  padding: 0.2em 0.6em;
}
.pf-badge-variant-default {
  color: oklch(0.78 0.15 var(--accent-hue, 275));
  background: oklch(0.72 0.22 var(--accent-hue, 275) / 0.12);
}
.pf-badge-variant-warning {
  color: #fcd34d;
  background: rgba(245, 158, 11, 0.12);
}
.pf-badge-variant-destructive {
  color: #f9a8d4;
  background: rgba(244, 114, 182, 0.12);
}

/* Table cells — taller rows, tabular numerals, dimmer number color */
.pf-table-cell {
  padding: 0.85rem 0.75rem;
  font-size: 0.9rem;
  font-variant-numeric: tabular-nums;
  color: #cbd5e1;
}

/* Table rows — subtle borders, accent hover */
.pf-table-row {
  border-color: #1e2235;
}
.pf-table-row:hover {
  background: oklch(0.72 0.22 var(--accent-hue, 275) / 0.06);
}
"""


class Presentation(Theme):
    """Always-dark data-dense theme with gradient fills and Inter font.

    Uses a blue-tinted slate chrome optimized for data-heavy UIs.
    \`accent\` controls primary buttons, chart-1, progress/slider default
    fills, badge tints, and row hover.  Charts 2-5 (emerald, amber, pink,
    sky) are fixed for maximum contrast.

    With \`accent=None\` (default), accent-driven elements fall back to
    indigo (hue 275) via CSS fallbacks.
    """

    accent: float | str | None = None
    light_css: str = _PRESENTATION_VARS
    dark_css: str | None = _PRESENTATION_VARS
    css: str = _PRESENTATION_CSS
`,"prefab_ui/themes/windows_2000.py":`"""Windows 2000 theme — beveled gray chrome, VGA palette, square corners.

Inspired by Anders Swanson's (@dataders) Windows 2000 mod of Prefab, built
for his dashboard bake-off: https://github.com/dataders/fusion_issue_analysis
"""

from __future__ import annotations

from typing import Literal

from prefab_ui.themes.base import Theme

# Classic Win2K system colors. The bevel idiom is a two-step border: an outer
# highlight/shadow pair and an inner one, which is what gives controls their
# chiseled look. Expressed as inset box-shadows so they never affect layout.
_WIN2K_VARS = (
    "--radius: 0;"
    " --card-padding-y: 0.75rem;"
    " --layout-gap: 0.5rem;"
    # Desktop teal-blue, gray control face, black text
    " --background: #3a6ea5;"
    " --foreground: #000000;"
    " --card: #d4d0c8;"
    " --card-foreground: #000000;"
    " --popover: #d4d0c8;"
    " --popover-foreground: #000000;"
    # Selection navy — title bars, highlighted rows, focus
    " --primary: #0a246a;"
    " --primary-foreground: #ffffff;"
    " --secondary: #d4d0c8;"
    " --secondary-foreground: #000000;"
    " --muted: #d4d0c8;"
    " --muted-foreground: #404040;"
    " --accent: #0a246a;"
    " --accent-foreground: #ffffff;"
    " --border: #808080;"
    " --input: #ffffff;"
    " --ring: #0a246a;"
    # Status colors from the VGA 16
    " --destructive: #800000;"
    " --success: #008000;"
    " --warning: #808000;"
    " --info: #000080;"
    # Charts: navy, teal, maroon, olive, purple
    " --chart-1: #000080;"
    " --chart-2: #008080;"
    " --chart-3: #800000;"
    " --chart-4: #808000;"
    " --chart-5: #800080;"
    " --font-sans: Tahoma, 'MS Sans Serif', Verdana, Geneva, sans-serif;"
    # Bevel recipes, referenced throughout the CSS below
    " --w2k-raised: inset -1px -1px 0 0 #0a0a0a, inset 1px 1px 0 0 #ffffff,"
    " inset -2px -2px 0 0 #808080, inset 2px 2px 0 0 #dfdfdf;"
    " --w2k-sunken: inset 1px 1px 0 0 #808080, inset -1px -1px 0 0 #ffffff,"
    " inset 2px 2px 0 0 #0a0a0a, inset -2px -2px 0 0 #dfdfdf;"
    " --w2k-pressed: inset 1px 1px 0 0 #0a0a0a, inset -1px -1px 0 0 #ffffff,"
    " inset 2px 2px 0 0 #808080, inset -2px -2px 0 0 #dfdfdf;"
)

_WIN2K_CSS = """\\
/* Nothing in Windows 2000 has a rounded corner. \`--radius: 0\` handles most of
   it; this catches the utilities that hardcode a pill radius. Portal content
   (dialogs, tooltips, popovers) renders outside .pf-app-root, so match on the
   class prefix rather than descendants of the root. */
[class^="pf-"],
[class*=" pf-"] {
  border-radius: 0;
}

.pf-app-root {
  font-family: var(--font-sans);
  font-size: 12px;
  color: #000;
  padding: 0.75rem;
}

/* Cards read as raised panels. The ring utility would draw a rounded halo
   over the bevel, so drop it. */
.pf-card {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
  --tw-ring-shadow: 0 0 #0000;
  padding: 3px;
}
.pf-card-header,
.pf-card-content,
.pf-card-footer {
  padding-left: 0.75rem;
  padding-right: 0.75rem;
}
.pf-card-title {
  font-size: 12px;
  font-weight: 700;
}
.pf-card-description {
  font-size: 11px;
  color: #404040;
}

/* Buttons: raised until pressed, then the bevel inverts and the label
   nudges down and right — the detail that sells it. */
.pf-button {
  background: #d4d0c8;
  color: #000;
  border: none;
  box-shadow: var(--w2k-raised);
  font-size: 12px;
  font-weight: 400;
  min-height: 23px;
  padding: 0 12px;
  transition: none;
}
.pf-button:hover {
  background: #d4d0c8;
}
.pf-button:active:not(:disabled) {
  box-shadow: var(--w2k-pressed);
  padding-top: 2px;
  padding-left: 13px;
  padding-right: 11px;
}
.pf-button:focus-visible {
  outline: 1px dotted #000;
  outline-offset: -4px;
  --tw-ring-shadow: 0 0 #0000;
}
.pf-button-variant-default {
  background: #d4d0c8;
  color: #000;
  font-weight: 700;
}
.pf-button-variant-default:hover {
  background: #d4d0c8;
  color: #000;
}
.pf-button-variant-ghost:not(:hover),
.pf-button-variant-link {
  box-shadow: none;
  background: transparent;
}
.pf-button-variant-link {
  color: #0000ee;
  text-decoration: underline;
}

/* Text entry is sunken and white — the universal "you can type here" cue. */
.pf-input,
.pf-textarea,
.pf-select-trigger,
.pf-combobox-trigger,
.pf-native-select {
  background: #ffffff;
  color: #000;
  border: none;
  box-shadow: var(--w2k-sunken);
  font-size: 12px;
  padding-left: 4px;
  transition: none;
}
.pf-input:focus-visible,
.pf-textarea:focus-visible,
.pf-select-trigger:focus-visible,
.pf-combobox-trigger:focus-visible {
  box-shadow: var(--w2k-sunken);
  --tw-ring-shadow: 0 0 #0000;
}
.pf-checkbox,
.pf-radio-group-item {
  background: #ffffff;
  border: none;
  box-shadow: var(--w2k-sunken);
}
.pf-checkbox[data-checked],
.pf-checkbox[data-state="checked"] {
  background: #ffffff;
  color: #000;
}
.pf-switch {
  background: #ffffff;
  box-shadow: var(--w2k-sunken);
  border: none;
}
.pf-switch-thumb {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
}

/* Tables are list views: a sunken white well with raised column headers that
   look like the clickable sort buttons they are. */
.pf-table-container {
  background: #ffffff;
  box-shadow: var(--w2k-sunken);
  padding: 2px;
}
.pf-table {
  font-size: 12px;
}
.pf-table-head {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
  color: #000;
  font-size: 11px;
  font-weight: 400;
  text-transform: none;
  letter-spacing: normal;
  height: 22px;
}
.pf-table-cell {
  padding: 3px 6px;
  color: #000;
}
.pf-table-row {
  border-color: #d4d0c8;
}
.pf-table-row:hover {
  background: #0a246a;
  color: #ffffff;
}
.pf-table-row:hover .pf-table-cell {
  color: #ffffff;
}

/* Segmented progress — the chunky blue blocks marching across a sunken well.
   Progress nests .pf-progress inside .pf-progress, so the well is drawn on the
   outer element and the inner one is flattened out of the way. The variant
   class sits on the indicator itself, so the fill rules double up the class to
   outrank the flat-fill CSS that \`gradient=False\` emits. */
.pf-progress,
.pf-progress-track {
  background: #ffffff;
  box-shadow: var(--w2k-sunken);
  padding: 3px;
}
.pf-progress:not(.pf-progress-vertical),
.pf-progress-track {
  height: 20px;
}
.pf-progress-vertical {
  width: 20px;
  --w2k-progress-direction: to top;
}
.pf-progress .pf-progress,
.pf-progress .pf-progress-track {
  background: transparent;
  box-shadow: none;
  height: 100%;
  padding: 0;
}
.pf-progress-indicator.pf-progress-variant-default,
.pf-progress-indicator.pf-progress-variant-success,
.pf-progress-indicator.pf-progress-variant-warning,
.pf-progress-indicator.pf-progress-variant-destructive,
.pf-progress-indicator.pf-progress-variant-info,
.pf-progress-indicator.pf-progress-variant-muted {
  background-color: transparent;
  background-image: repeating-linear-gradient(
    var(--w2k-progress-direction, to right),
    currentColor 0 10px,
    transparent 10px 12px
  );
}
.pf-progress-indicator.pf-progress-variant-default { color: #0a246a; }
.pf-progress-indicator.pf-progress-variant-success { color: #008000; }
.pf-progress-indicator.pf-progress-variant-warning { color: #808000; }
.pf-progress-indicator.pf-progress-variant-destructive { color: #800000; }
.pf-progress-indicator.pf-progress-variant-info { color: #000080; }
.pf-progress-indicator.pf-progress-variant-muted { color: #808080; }
.pf-progress-label,
.pf-progress-value {
  font-size: 11px;
  color: #000;
}

.pf-slider-track {
  background: #ffffff;
  box-shadow: var(--w2k-sunken);
  height: 4px;
}
.pf-slider-range {
  background: #0a246a;
}
.pf-slider-thumb {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
  border: none;
  width: 11px;
  height: 21px;
}

/* Badges are tiny raised chips rather than pills. */
.pf-badge {
  background: #d4d0c8;
  color: #000;
  border: none;
  box-shadow: var(--w2k-raised);
  font-size: 11px;
  font-weight: 400;
  padding: 1px 7px;
}
.pf-badge-variant-default { color: #0a246a; font-weight: 700; }
.pf-badge-variant-success { color: #008000; }
.pf-badge-variant-warning { color: #808000; }
.pf-badge-variant-destructive { color: #800000; }
.pf-badge-variant-info { color: #000080; }

/* Notebook tabs — the active one sits proud of the strip. */
.pf-tabs-list {
  background: transparent;
  gap: 2px;
  padding: 0;
}
.pf-tabs-trigger {
  background: #d4d0c8;
  color: #000;
  box-shadow: var(--w2k-raised);
  font-size: 12px;
  padding: 3px 12px;
}
.pf-tabs-trigger[data-active] {
  background: #d4d0c8;
  font-weight: 700;
  padding-bottom: 5px;
}
.pf-tabs-content {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
  padding: 0.75rem;
}

/* Dialogs are windows: gray face, navy title bar via .pf-dialog-header. */
.pf-dialog-content,
.pf-alert-dialog-content,
.pf-popover-content,
.pf-hover-card-content,
.pf-dropdown-menu-content,
.pf-select-content,
.pf-combobox-content,
.pf-command-dialog {
  background: #d4d0c8;
  color: #000;
  border: none;
  box-shadow: var(--w2k-raised);
  padding: 3px;
  font-size: 12px;
}
.pf-dialog-header,
.pf-alert-dialog-header {
  background: linear-gradient(90deg, #0a246a 0%, #a6caf0 100%);
  color: #ffffff;
  padding: 3px 4px;
  margin: 0 0 6px;
}
.pf-dialog-title,
.pf-alert-dialog-title {
  color: #ffffff;
  font-size: 12px;
  font-weight: 700;
}
.pf-dropdown-menu-item:hover,
.pf-select-item[data-highlighted],
.pf-combobox-item[data-highlighted] {
  background: #0a246a;
  color: #ffffff;
}

/* The famous pale-yellow tooltip. */
.pf-tooltip-content {
  background: #ffffe1;
  color: #000;
  border: 1px solid #000;
  box-shadow: none;
  font-size: 11px;
  padding: 2px 4px;
}

/* Etched groove: a shadow line above a highlight line. */
.pf-separator-horizontal {
  background: transparent;
  border-top: 1px solid #808080;
  border-bottom: 1px solid #ffffff;
  height: 2px;
}
.pf-separator-vertical {
  background: transparent;
  border-left: 1px solid #808080;
  border-right: 1px solid #ffffff;
  width: 2px;
}

.pf-alert {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
  border: none;
  padding: 0.75rem;
}

.pf-code,
.pf-kbd {
  font-family: 'Courier New', monospace;
  background: #ffffff;
  box-shadow: var(--w2k-sunken);
  border: none;
  color: #000;
}

/* ── Window chrome ────────────────────────────────────────────────────────
   Utility classes the theme brings with it. They only exist while this theme
   is applied, and compose onto ordinary components: a Row for the title bar,
   Spans for the buttons, a Div for the inset well. */

.pf-window {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
  padding: 3px;
}
.pf-title-bar {
  align-items: center;
  background: linear-gradient(90deg, #0a246a 0%, #a6caf0 100%);
  color: #ffffff;
  display: flex;
  font-weight: 700;
  justify-content: space-between;
  min-height: 22px;
  padding: 3px 3px 3px 6px;
}
.pf-title-bar > * {
  color: #ffffff;
}
.pf-title-bar-button {
  background: #d4d0c8;
  box-shadow: var(--w2k-raised);
  color: #000;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 10px;
  font-weight: 700;
  height: 16px;
  min-width: 18px;
  margin-left: 2px;
}
.pf-menu-bar {
  background: #d4d0c8;
  display: flex;
  gap: 2px;
  padding: 2px 4px;
}
.pf-menu-bar > * {
  color: #000;
  font-size: 12px;
  padding: 2px 8px;
}
.pf-menu-bar > *:hover {
  background: #0a246a;
  color: #ffffff;
}
.pf-status-bar {
  background: #d4d0c8;
  display: flex;
  gap: 3px;
  padding: 2px;
}
.pf-status-segment {
  box-shadow: inset 1px 1px 0 0 #808080, inset -1px -1px 0 0 #ffffff;
  color: #000;
  flex: 1;
  font-size: 11px;
  padding: 2px 6px;
}
/* Sunken white well — wrap charts and lists in it the way Explorer does. */
.pf-inset {
  background: #ffffff;
  box-shadow: var(--w2k-sunken);
  padding: 6px;
}
"""


class Windows2000(Theme):
    """Total-conversion theme that renders any app as a Windows 2000 program.

    Beveled gray controls, square corners, Tahoma, sunken white text fields,
    list-view tables with raised column headers, segmented progress bars, and
    the pale-yellow tooltip.  Charts use the VGA palette (navy, teal, maroon,
    olive, purple).

    Every standard component is restyled, so an existing app converts by
    changing one line.  The theme also ships window-chrome utility classes
    that only exist while it is applied: \`pf-window\`, \`pf-title-bar\`,
    \`pf-title-bar-button\`, \`pf-menu-bar\`, \`pf-status-bar\`, \`pf-status-segment\`,
    and \`pf-inset\`.

    Inspired by Anders Swanson's (@dataders) Windows 2000 mod of Prefab, built
    for his dashboard bake-off:
    https://github.com/dataders/fusion_issue_analysis

    **Example:**

    \`\`\`python
    from prefab_ui.app import PrefabApp
    from prefab_ui.components import Card, CardContent, Div, Metric, Row, Span
    from prefab_ui.themes import Windows2000

    with Div(css_class="pf-window") as view:
        with Row(css_class="pf-title-bar"):
            Span("Issue Explorer")
            Span("X", css_class="pf-title-bar-button")
        with Card():
            with CardContent():
                Metric(label="Open Issues", value="1,284")

    PrefabApp(view=view, theme=Windows2000())
    \`\`\`
    """

    mode: Literal["light", "dark"] | None = "light"
    light_css: str = _WIN2K_VARS
    dark_css: str | None = _WIN2K_VARS
    css: str = _WIN2K_CSS
    gradient: bool = False
`};export{e as default};