"""The theme: the CSS and fonts every view payload carries, and the renderer resource."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Iterator
from importlib.resources import files
from typing import Any

import prefab_ui
import pytest
from fastmcp.apps import AppConfig, ResourceCSP, app_config_to_meta_dict
from prefab_ui.components import Text
from presentation_mcp.views import assets, theme
from presentation_mcp.views.app_view import app_shell

from ..support.stub_assembler import resolved_revision

BASE_URL = "https://example.test:8443/mcp/presentation"
SERIES_PALETTE = ["#6467de", "#f6935a", "#f46f58", "#bb6fdc", "#662d6e", "#463138"]
SERIES_PALETTE_LIGHT = ["#8285e7", "#f9b170", "#f78f76", "#cf94e8", "#7f4487", "#5e474f"]

CLASS_CONTRACT = {
    "dfo-card",
    "dfo-head",
    "dfo-title",
    "dfo-caption",
    "dfo-legend",
    "dfo-legend-item",
    "dfo-legend-swatch",
    "dfo-chrome",
    "dfo-more",
    "dfo-built-with",
    "dfo-details",
    "dfo-stat-value",
    "dfo-stat-unit",
}
MEMBERS = ("line_chart", "bar_chart", "table", "stat_card", "note_narration", "source_card")


def _css_classes(tree: Any) -> Iterator[str]:
    if isinstance(tree, dict):
        if "cssClass" in tree:
            yield from tree["cssClass"].split()
        for value in tree.values():
            yield from _css_classes(value)
    elif isinstance(tree, list):
        for item in tree:
            yield from _css_classes(item)


@pytest.fixture(scope="module")
def bundle() -> str:
    """Every vendored renderer file, joined."""
    app = files("presentation_mcp").joinpath("views", "vendor", "prefab-ui", "app")
    return "\n".join(app.joinpath(name).read_text() for name in sorted(assets.PREFAB_FILES))


@pytest.fixture(scope="module")
def css() -> str:
    return theme.THEME_CSS


def test_the_renderer_resource_loads_the_vendored_renderer_from_the_base_url() -> None:
    page = theme.renderer_html(BASE_URL)
    base = f"{BASE_URL}/prefab-{prefab_ui.__version__}"

    assert re.sub(r"<script>.*?</script>\n", "", page, flags=re.DOTALL) == theme.renderer_page(
        BASE_URL
    )
    assert "jsdelivr" not in page
    assert f'href="{base}/renderer.css"' in page
    assert f'src="{base}/renderer.js"' in page
    # An inlined bundle would be megabytes and a module script of its own.
    assert re.findall(r"<script type=\"module\"[^>]*>", page) == [
        f'<script type="module" crossorigin src="{base}/renderer.js">'
    ]
    assert len(page) < 16_000


def test_the_hydration_script_sits_in_the_head_ahead_of_prefabs_module_script() -> None:
    page = theme.renderer_html(BASE_URL)

    (script,) = re.findall(r"<script>(.*?)</script>", page, flags=re.DOTALL)
    assert page.index("<script>") < page.index("</head>") < page.index('<script type="module"')
    assert "__DFO_CONFIG__" not in script
    config = json.dumps(theme._hydration_config(BASE_URL))
    assert f"const DFO = {config};" in script


def test_the_hydration_script_ships_as_package_data() -> None:
    source = (
        files("presentation_mcp").joinpath("views", "view_hydration.js").read_text(encoding="utf-8")
    )
    page = theme.renderer_html(BASE_URL)

    head, tail = source.split("__DFO_CONFIG__")
    assert head in page
    assert tail in page


def test_the_theme_is_unlayered_so_it_beats_prefabs_tailwind_layers(css: str) -> None:
    assert "@layer" not in css


def test_the_vendored_renderer_is_the_installed_prefab_version() -> None:
    """A prefab-ui bump fails here until the npm files are vendored again
    (`views/vendor/README.md`)."""
    assert prefab_ui.__version__ == assets.PREFAB_VERSION


def test_every_chunk_a_vendored_renderer_file_imports_is_vendored() -> None:
    """The renderer loads its lazy chunks by relative URL, so a missing file is
    a view that cannot draw what that chunk holds. `./name.css` strings in the
    files are Tailwind's own source text, not requests."""
    app = files("presentation_mcp").joinpath("views", "vendor", "prefab-ui", "app")
    imported = {
        name
        for file in assets.PREFAB_FILES
        for name in re.findall(r"\./([A-Za-z0-9_-]+\.js)\b", app.joinpath(file).read_text())
    }

    assert {"renderer.js", "renderer.css"} <= assets.PREFAB_FILES
    assert any(name.startswith("charts-") for name in imported)
    assert imported <= assets.PREFAB_FILES


def test_the_theme_loads_outfit_and_dm_mono_from_the_vendored_fonts(css: str) -> None:
    faces = re.findall(r"@font-face \{(.*?)\}", css, flags=re.DOTALL)
    named = {
        (family, weight, name)
        for face in faces
        for family, weight, name in re.findall(
            r'font-family: "([^"]+)";.*font-weight: ([0-9 ]+);.*url\("fonts/([^"]+)"\)',
            face,
            flags=re.DOTALL,
        )
    }

    assert len(named) == len(faces) == 6
    assert {name for _, _, name in named} == assets.FONT_FILES
    assert {(family, weight) for family, weight, _ in named} == {
        ("Outfit", "100 900"),
        ("DM Mono", "400"),
        ("DM Mono", "500"),
    }
    assert '--font-sans: "Outfit", system-ui, sans-serif;' in css
    assert '--font-mono: "DM Mono", ui-monospace, monospace;' in css


def test_the_csp_admits_the_base_urls_origin_alone() -> None:
    meta = app_config_to_meta_dict(AppConfig(csp=ResourceCSP(**theme.renderer_csp(BASE_URL))))
    assert meta["csp"] == {"resourceDomains": ["https://example.test:8443"]}


@pytest.mark.parametrize(
    ("base_url", "origin"),
    [
        ("https://example.test:8443/mcp/presentation", "https://example.test:8443"),
        ("https://Example.Test/mcp/presentation", "https://example.test"),
        ("http://localhost:8080/mcp/presentation", "http://localhost:8080"),
        ("http://[::1]:8080/mcp/presentation", "http://[::1]:8080"),
    ],
)
def test_the_csp_theme_origin_is_the_scheme_host_and_explicit_port(
    base_url: str, origin: str
) -> None:
    assert theme.renderer_csp(base_url)["resource_domains"] == [origin]


def test_the_theme_url_is_the_base_url_and_the_content_hash() -> None:
    hashed = f"{BASE_URL}/theme-{theme.THEME_HASH}.css"
    assert theme.theme_url(BASE_URL) == hashed
    assert theme.theme_url(f"{BASE_URL}/") == hashed
    assert re.fullmatch(r"[0-9a-f]{12}", theme.THEME_HASH)
    assert hashlib.sha256(theme.THEME_CSS.encode()).hexdigest()[:12] == theme.THEME_HASH


def test_a_themed_app_names_the_theme_by_url_in_light_mode() -> None:
    payload = theme.themed_app(Text("x"), base_url=BASE_URL, state={"key": "value"}).to_json()

    assert payload["stylesheets"] == [theme.theme_url(BASE_URL)]
    assert "css" not in payload
    assert theme.THEME_CSS not in json.dumps(payload)
    assert payload["mode"] == "light"
    assert payload["state"] == {"key": "value"}


def test_the_series_palette_is_the_websites_default() -> None:
    assert list(theme.SERIES_COLOURS) == SERIES_PALETTE
    assert list(theme.SERIES_COLOURS_LIGHT) == SERIES_PALETTE_LIGHT


def test_the_css_defines_no_series_custom_properties(css: str) -> None:
    assert "--dfo-series" not in css


def test_the_icon_and_logo_are_inline_svg_masks(css: str) -> None:
    urls = re.findall(r'url\("data:image/svg\+xml;base64,([A-Za-z0-9+/=]+)"\)', css)
    svgs = {base64.b64decode(url).decode() for url in urls}
    assert svgs == {theme._INFO_ICON, theme.DFO_LOGO}
    assert all(svg.startswith("<svg ") and svg.endswith("</svg>") for svg in svgs)
    assert "http" not in css.replace("http://www.w3.org/2000/svg", "")


def test_every_prefab_and_recharts_class_the_theme_targets_is_in_the_vendored_renderer(
    bundle: str, css: str
) -> None:
    targeted = set(re.findall(r"\.((?:recharts|pf)-[a-z0-9-]+)", css))
    assert {"pf-accordion-trigger", "recharts-cartesian-axis-tick-value"} <= targeted
    missing = {name for name in targeted if not re.search(rf"{name}(?![a-z0-9-])", bundle)}
    assert missing == set()


def test_the_theme_styles_every_class_in_the_view_contract(css: str) -> None:
    assert set(re.findall(r"\.(dfo-[a-z-]+)", css)) == CLASS_CONTRACT


def test_the_views_set_exactly_the_contracts_classes() -> None:
    views = [app_shell(resolved_revision(member), base_url=BASE_URL) for member in MEMBERS]

    used = {name for name in _css_classes(views) if name.startswith("dfo-")}

    assert used == CLASS_CONTRACT


def test_the_uri_names_the_prefab_version_and_csp_by_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    uri = theme.renderer_uri(BASE_URL)
    assert re.fullmatch(r"ui://presentation-mcp/renderer-[0-9a-f]{8}\.html", uri)
    assert theme.renderer_uri(BASE_URL) == uri

    monkeypatch.setattr(theme, "version", lambda _name: "0.0.0")
    assert theme.renderer_uri(BASE_URL) != uri


@pytest.mark.parametrize("public", [False, True], ids=["own-page", "public-page"])
def test_the_uri_changes_with_either_page(monkeypatch: pytest.MonkeyPatch, public: bool) -> None:
    uri = theme.renderer_uri(BASE_URL)
    page = theme.renderer_html

    def changed(base_url: str, *, public: bool = False, changes: bool = public) -> str:
        return "<html>another page</html>" if public is changes else page(base_url, public=public)

    monkeypatch.setattr(theme, "renderer_html", changed)

    assert theme.renderer_uri(BASE_URL) != uri


def test_the_uri_changes_with_the_base_url() -> None:
    # The origin reaches the CSP, and the whole URL the page's notice, whose
    # stylesheet sits under it.
    uri = theme.renderer_uri(BASE_URL)

    assert theme.renderer_uri("https://other.example.test/mcp/presentation") != uri
    assert theme.renderer_uri("http://example.test:8443/mcp/presentation") != uri
    assert theme.renderer_uri("https://example.test:8443/elsewhere") != uri
