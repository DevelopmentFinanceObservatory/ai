"""The website Studio card look, carried by every view's payload by URL.

Prefab's renderer takes its styling only from the payload's `css` and
`stylesheets`, and some hosts (ChatGPT) pass a tool result's
`structuredContent` to the model, so 7 KB of inline CSS would cost model
context on every view. `themed_app` therefore builds each `PrefabApp` with
`stylesheets=[theme_url(base_url)]` and no `css`: the payload names the theme
and the renderer's iframe fetches it. The theme's `@font-face` rules name the
Outfit and DM Mono files by URLs relative to the stylesheet, so the fonts load
from beside it.

presentation-mcp serves the CSS itself, at `/theme-<THEME_HASH>.css` beside
`/healthz` (`server.theme_css`). `THEME_HASH` is a short sha256 of
`THEME_CSS`, so a changed theme is a new URL and the current URL is cached
for a year. A view saved in an old chat still names an old hash. The route
answers it with the current CSS and `no-cache`. The route is open without
the MCP bearer token, since the iframe cannot send one. `base_url` is the
address at which the service's routes are reachable from a browser
(`Settings.presentation_public_url`). Its origin is the one origin in the
renderer's CSP (`renderer_csp`).

The renderer resource is `renderer_html(base_url)`: a page of about 500 bytes
that loads `renderer.js` and `renderer.css` from this service, at
`<base_url>/prefab-<version>/`, the files of Prefab's npm `dist/app/` vendored
in the package at the installed prefab-ui version (`views.assets`), plus the
inline hydration script in
`view_hydration.js`, which repairs each tool result the host sends, merges
the data it carries in its `_meta` into the view's state, and re-reads a
component whose result arrived with no view, or draws a notice. The re-read calls
the tool that reads a component on the surface the page was read from: this
server's own `describe_component` (`OWN_REREAD`), or `/mcp`'s `describe`
(`PUBLIC_REREAD`, `renderer_html(base_url, public=True)`), whose reply carries the
view's shell in `_meta` under `VIEW_SHELL_META_KEY`. Prefab's renderer can load
Pyodide from jsDelivr, but only for a partial tool input carrying a `code` argument,
which no DFO tool has, and the CSP admits no other origin.

Prefab's own CSS is Tailwind v4 in `@layer`s, so the unlayered `THEME_CSS`
wins over every layered rule. Its selectors stay on Prefab's theme tokens
(`:root`), Recharts' public `recharts-*` class names, and the `dfo-*` classes
`app_view` sets through `css_class`. The series palette is Python
(`SERIES_COLOURS`, `SERIES_COLOURS_LIGHT`): `app_view` writes the hex values
into each chart series and legend swatch. Views force light mode, so there is
no dark variant.

Colours, sizes and weights are the website's Default Studio theme and its
card and chart styles. The info icon and the DFO logo are the website's
`info.svg` and `logo.svg`, inlined as `data:` masks, which the MCP Apps default CSP admits under
`img-src`, so they cost no
request.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
from importlib.metadata import version
from importlib.resources import files
from string import Template
from typing import Any
from urllib.parse import urlsplit

from common.mcp.meta_keys import COMPONENT_META_KEY, VIEW_SHELL_META_KEY, VIEW_STATE_META_KEY
from prefab_ui.app import PrefabApp
from prefab_ui.components import Component

from presentation_mcp.views.assets import prefab_base

# The website's default series palette, in series order, and each colour's
# lighter half for the legend's checkered swatch.
SERIES_COLOURS = ("#6467de", "#f6935a", "#f46f58", "#bb6fdc", "#662d6e", "#463138")
SERIES_COLOURS_LIGHT = ("#8285e7", "#f9b170", "#f78f76", "#cf94e8", "#7f4487", "#5e474f")

_INFO_ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0.91 0.91 8.18 8.18">'
    '<g stroke="currentColor" stroke-linecap="square" stroke-linejoin="round">'
    '<path d="M5 6.69229L5 5"/><path d="M4.99414 3.41435L4.99414 3.46204"/>'
    '<circle cx="4.99924" cy="5" r="3.58713"/></g></svg>'
)

# Drawn by the theme's "Built with" mark and by `chart_image`'s footer.
DFO_LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 58 22">'
    '<path fill="currentColor" d="M.394 21.395V.413h8.841c6.572 0 11.375 4.125 11.375 10.49 '
    "0 6.337-4.803 10.492-11.316 10.492zM9.235 5.422H6.288v10.963h2.947c3.3 0 5.364-1.827 "
    '5.364-5.51 0-3.655-2.093-5.453-5.364-5.453"/>'
    '<path fill="currentColor" d="M20.362 21.395V.413h15.53v4.892h-9.636v3.742h9.195v4.892h'
    '-9.195v7.456z"/>'
    '<path fill="currentColor" d="M46.012 21.807c-6.571 0-11.434-4.685-11.434-10.933C34.578 '
    "4.627 39.382 0 45.953 0 52.525 0 57.33 4.627 57.33 10.904c0 6.247-4.804 10.903-11.317 "
    "10.903m-.059-5.186c3.301 0 5.364-2.24 5.364-5.747 0-3.477-2.092-5.687-5.364-5.687-3.3 "
    '0-5.363 2.21-5.363 5.687 0 3.507 2.063 5.747 5.363 5.747"/></svg>'
)


def _svg_url(svg: str) -> str:
    return f'url("data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}")'


# The Unicode ranges of the fonts' Latin and Latin Extended files, as
# Fontsource splits them, so a page downloads the Extended file only for a
# character in its range.
_LATIN = (
    "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,"
    "U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"
)
_LATIN_EXT = (
    "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,"
    "U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,"
    "U+2C60-2C7F,U+A720-A7FF"
)

# `(family, weight, file stem)` for each font face, its file under `fonts/` the
# stem with `-latin` or `-latin-ext` in its place. Outfit is one variable font
# covering every weight the theme sets.
_FACES = (
    ("Outfit", "100 900", "outfit-{subset}-wght-normal"),
    ("DM Mono", "400", "dm-mono-{subset}-400-normal"),
    ("DM Mono", "500", "dm-mono-{subset}-500-normal"),
)


def _font_faces() -> str:
    """An `@font-face` rule per face and subset, each naming its woff2 file
    relative to the stylesheet, which sits beside `fonts/`."""
    rules = []
    for family, weight, stem in _FACES:
        for subset, ranges in (("latin-ext", _LATIN_EXT), ("latin", _LATIN)):
            name = stem.format(subset=subset)
            rules.append(
                "@font-face {\n"
                f'  font-family: "{family}";\n'
                "  font-style: normal;\n"
                "  font-display: swap;\n"
                f"  font-weight: {weight};\n"
                f'  src: url("fonts/{name}.woff2") format("woff2");\n'
                f"  unicode-range: {ranges};\n"
                "}\n"
            )
    return "\n".join(rules)


THEME_CSS = Template("""
$font_faces
:root {
  --font-sans: "Outfit", system-ui, sans-serif;
  --font-mono: "DM Mono", ui-monospace, monospace;
  --background: #ffffff;
  --foreground: #484842;
  --dfo-line: #ececdb;
  --dfo-muted: #5e5e52;
  --dfo-caption: #abb4b7;
}

.recharts-cartesian-grid-vertical,
.recharts-cartesian-axis-line,
.recharts-cartesian-axis-tick-line {
  display: none;
}

/* Prefab's chart injects `[data-chart] .recharts-cartesian-grid
   line[stroke='#ccc']` into the body at render time, later in the document
   and more specific than any scoped selector here. */
.recharts-cartesian-grid-horizontal line {
  stroke: var(--dfo-line) !important;
}

/* A value with no value on either side is a zero-length subpath, which a
   round cap draws as a dot as wide as the line. */
.recharts-line-curve {
  stroke-linecap: round;
}

.recharts-cartesian-axis-tick-value {
  font-family: var(--font-sans);
  font-size: 8px;
  font-weight: 700;
  fill: var(--foreground);
}

/* The website's legend, above the plot. `app_view` sets each swatch's
   --series-dark and --series-light to its series' pair. */
.dfo-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}

.dfo-legend-item {
  display: flex;
  align-items: center;
  gap: 4px;
  font-family: var(--font-sans);
  font-size: 10px;
  font-weight: 400;
  line-height: 1.3;
  letter-spacing: -0.01em;
  color: var(--foreground);
}

.dfo-legend-swatch {
  flex-shrink: 0;
  width: 10px;
  height: 10px;
  border-radius: 2px;
  background-image: repeating-conic-gradient(
    var(--series-light) 0% 25%,
    var(--series-dark) 0% 50%
  );
  background-size: 6px 6px;
}

.dfo-card {
  gap: 16px;
  padding: 16px;
  background-color: var(--background);
  color: var(--foreground);
}

/* The title and, on a chart, the caption naming its metric and unit, held
   closer together than the card's 16px gap. */
.dfo-head {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.dfo-caption {
  font-family: var(--font-sans);
  font-size: 10px;
  font-weight: 400;
  line-height: 1.3;
  letter-spacing: -0.01em;
  color: var(--dfo-muted);
}

.dfo-title {
  font-family: var(--font-sans);
  font-size: 12px;
  font-weight: 300;
  line-height: 1.1;
  letter-spacing: -0.01em;
  color: var(--dfo-muted);
}

/* The footer row. The accordion's trigger is the source line, and
   "Built with" sits at the right end of that line, clear of the details
   that open below it. A footer without the accordion keeps the line's
   height, so the mark stays inside the card. */
.dfo-chrome {
  position: relative;
  min-height: calc(12px * 1.3);
}

.dfo-more .pf-accordion-trigger {
  align-items: center;
  justify-content: flex-start;
  gap: 4px;
  padding: 0 80px 0 0;
  font-family: var(--font-sans);
  font-size: 12px;
  font-weight: 300;
  line-height: 1.3;
  letter-spacing: -0.01em;
  color: var(--dfo-caption);
  cursor: help;
  background: none;
  transition: color 0.2s ease;
}

.dfo-more .pf-accordion-trigger:hover {
  color: var(--dfo-muted);
  background: none;
}

.dfo-more .pf-accordion-trigger::before {
  content: "";
  flex-shrink: 0;
  width: 10px;
  height: 10px;
  background-color: currentColor;
  -webkit-mask: $info_icon center / contain no-repeat;
  mask: $info_icon center / contain no-repeat;
}

/* Prefab's chevron; the info icon marks the line as the way in. */
.dfo-more .pf-accordion-trigger > svg {
  display: none;
}

.dfo-more .pf-accordion-content-inner {
  padding-top: 8px;
}

.dfo-built-with {
  position: absolute;
  top: calc((12px * 1.3 - 26px * 22 / 58) / 2);
  right: 0;
  display: flex;
  align-items: flex-end;
  gap: 4px;
  font-family: var(--font-sans);
  font-size: 8px;
  font-weight: 300;
  line-height: 1.1;
  letter-spacing: -0.01em;
  color: var(--dfo-caption);
  white-space: nowrap;
}

.dfo-built-with::after {
  content: "";
  flex-shrink: 0;
  width: 26px;
  aspect-ratio: 58 / 22;
  background-color: currentColor;
  -webkit-mask: $dfo_logo center / contain no-repeat;
  mask: $dfo_logo center / contain no-repeat;
}

/* The panel's lines are Prefab Muted/Small/Link components whose own text
   classes would beat inherited type, so the rule reaches each line. */
.dfo-details,
.dfo-details * {
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 400;
  line-height: 1.4;
  letter-spacing: -0.02em;
  color: var(--foreground);
  overflow-wrap: anywhere;
}

.dfo-stat-value,
.dfo-stat-unit {
  font-family: var(--font-sans);
  font-size: 28px;
  line-height: 0.95;
  letter-spacing: -0.05em;
}

.dfo-stat-value {
  font-weight: 800;
}

/* The website sets 200; the views keep the 300 they have drawn with. */
.dfo-stat-unit {
  font-weight: 300;
}

/* The space between amount and unit. Prefab trims a bound string, so the
   space cannot ride in the unit's text. */
.dfo-stat-unit::before {
  content: " ";
}
""").substitute(
    font_faces=_font_faces(), info_icon=_svg_url(_INFO_ICON), dfo_logo=_svg_url(DFO_LOGO)
)

THEME_HASH = hashlib.sha256(THEME_CSS.encode()).hexdigest()[:12]


def theme_url(base_url: str) -> str:
    """The URL the theme stylesheet is served from under `base_url`."""
    return f"{base_url.rstrip('/')}/theme-{THEME_HASH}.css"


def _origin(url: str) -> str:
    """`url`'s scheme, host and explicit port, as a CSP host source."""
    parts = urlsplit(url)
    host = f"[{parts.hostname}]" if ":" in (parts.hostname or "") else parts.hostname
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{host}{port}"


def renderer_csp(base_url: str) -> dict[str, list[str]]:
    """The renderer resource's CSP, keyed as `prefab_ui.renderer.get_renderer_csp`
    keys it: the origin of `base_url`, which serves the page's renderer files, the
    theme stylesheet, and its fonts. `fastmcp.apps.ResourceCSP` accepts the dict
    as keyword arguments.
    """
    return {"resource_domains": [_origin(base_url)]}


def themed_app(view: Component, *, base_url: str, state: dict[str, Any] | None = None) -> PrefabApp:
    """A light-mode `PrefabApp` of `view` naming the theme stylesheet under
    `base_url` by URL.

    Every view is built here, so none can reach a renderer without its styling.
    """
    return PrefabApp(
        view=view,
        state=state,
        stylesheets=[theme_url(base_url)],
        mode="light",
    )


# The placeholder in `view_hydration.js` that `_hydration_script` replaces with
# the script's config object.
_CONFIG_PLACEHOLDER = "__DFO_CONFIG__"

# The call the view's page reads a stored component with: the tool, the argument
# that takes the component id, and the arguments sent beside it and its revision. On
# this server it is `describe_component`, asking for no Markdown table; on `/mcp` it is
# `describe`, which takes the id as `ref` and lists `describe_component` under no
# name.
OWN_REREAD: dict[str, Any] = {
    "tool": "describe_component",
    "id": "component_id",
    "extra": {"include_projection": "none"},
}
PUBLIC_REREAD: dict[str, Any] = {"tool": "describe", "id": "ref", "extra": {}}

# How long the view waits for its own re-read before it draws the notice. The public server's
# `CallLimit` (`harness.public_mcp.server.admission`) stops every call from an outside client
# at `EXTERNAL_CALL_LIMIT_S`, 45 s (`common.service.call_limit`), so a reply comes before this
# or not at all.
_REREAD_DEADLINE_MS = 60_000

# What the view draws when the host's result has no view and no re-read can
# supply one. Every client also gets the result's text, which the model reads.
_HYDRATION_NOTICE = "This view could not load here."


def _hydration_source() -> str:
    """`view_hydration.js`, checked to hold one config placeholder and no `</script`."""
    source = (
        files("presentation_mcp").joinpath("views", "view_hydration.js").read_text(encoding="utf-8")
    )
    if source.count(_CONFIG_PLACEHOLDER) != 1 or "</script" in source.lower():
        raise ValueError("view_hydration.js must hold one config placeholder and no </script")
    return source


_HYDRATION_SOURCE = _hydration_source()


def _hydration_config(base_url: str, *, public: bool = False) -> dict[str, Any]:
    """The config `view_hydration.js` reads, its re-read the public surface's
    (`PUBLIC_REREAD`) when `public` is set, else this server's own (`OWN_REREAD`). Its
    notice shell names the stylesheet under `base_url`."""
    # `app_view` imports this module for `themed_app`.
    from presentation_mcp.views.app_view import (  # noqa: PLC0415 -- breaks an import cycle
        notice_view,
    )

    return {
        "viewStateKey": VIEW_STATE_META_KEY,
        "viewShellKey": VIEW_SHELL_META_KEY,
        "componentKey": COMPONENT_META_KEY,
        "reread": PUBLIC_REREAD if public else OWN_REREAD,
        "rereadDeadlineMs": _REREAD_DEADLINE_MS,
        "notice": notice_view(_HYDRATION_NOTICE, base_url=base_url),
    }


def _hydration_script(config: dict[str, Any]) -> str:
    """`view_hydration.js` as an inline `<script>` element, `config` filled in.

    The config is JSON with `<` escaped, so no value in it can close the element.
    """
    filled = json.dumps(config).replace("<", "\\u003c")
    return f"<script>\n{_HYDRATION_SOURCE.replace(_CONFIG_PLACEHOLDER, filled)}</script>\n"


def _with_hydration_script(page: str, script: str) -> str:
    """`page` with `script` ahead of its first script, or before `</head>`
    when that comes first, so the hydration listener is registered before any
    of Prefab's code runs.

    Prefab's bundled page, which the browser tests can load, inlines its renderer
    in a module script that itself contains `</head>`, so the first `</head>` can
    fall inside that script.
    """
    anchors = [index for index in (page.find("<script"), page.find("</head>")) if index >= 0]
    if not anchors:
        raise ValueError(
            "Prefab's renderer page has no <script or </head> to place the hydration script before"
        )
    at = min(anchors)
    return page[:at] + script + page[at:]


# Prefab's own external page (`prefab_ui.renderer`), its files under `{base}`.
_RENDERER_PAGE = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Prefab</title>
  <link rel="stylesheet" crossorigin href="{base}/renderer.css">
</head>
<body>
  <div id="root"></div>
  <script type="module" crossorigin src="{base}/renderer.js"></script>
</body>
</html>
"""


def renderer_page(base_url: str) -> str:
    """Prefab's renderer page loading `renderer.js` and `renderer.css` from the
    vendored files under `base_url` (`assets.prefab_base`), with no DFO script."""
    return _RENDERER_PAGE.format(base=prefab_base(base_url))


@functools.cache
def renderer_html(base_url: str, *, public: bool = False) -> str:
    """The renderer page, `renderer_page(base_url)`, with the hydration script
    ahead of Prefab's module script. The script's notice names the theme
    stylesheet under `base_url`, and its re-read calls `/mcp`'s `describe` when
    `public` is set, else this server's own `describe_component`."""
    script = _hydration_script(_hydration_config(base_url, public=public))
    return _with_hydration_script(renderer_page(base_url), script)


def renderer_uri(base_url: str) -> str:
    """The renderer resource's URI, named by a hash of Prefab's version,
    `renderer_csp(base_url)`, and both pages `renderer_html(base_url)` returns,
    this server's own and the public one, so a host that caches UI resources by URI
    fetches a changed page or CSP.
    """
    csp = json.dumps(renderer_csp(base_url), sort_keys=True)
    pages = f"{renderer_html(base_url)}\n{renderer_html(base_url, public=True)}"
    content = f"{version('prefab-ui')}\n{csp}\n{pages}".encode()
    return f"ui://presentation-mcp/renderer-{hashlib.sha256(content).hexdigest()[:8]}.html"
