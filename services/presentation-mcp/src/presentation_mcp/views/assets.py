"""The renderer and font files a view's iframe loads from presentation-mcp.

`vendor/prefab-ui/app/` holds every `.js` and `.css` file of `dist/app/` in
the npm package `@prefecthq/prefab-ui` at the installed prefab-ui version:
`renderer.js`, `renderer.css`, and the lazy chunks `renderer.js` imports by
relative URL, such as `charts-*.js` for a chart. `vendor/fonts/` holds the
woff2 files `THEME_CSS` names in its `@font-face` rules: Outfit as one
variable font and DM Mono 400 and 500, each split into Latin and Latin
Extended. `vendor/README.md` says where each file comes from and how to
replace it.

The routes serve a file only when its name is in the allowlist built here from
the package's own files, so no request path reaches the filesystem. Each file
name is fixed for its content: Prefab's chunk names carry a content hash and the
directory carries the Prefab version, and a changed font takes a new file name,
so every response may be cached for a year.
"""

from __future__ import annotations

import functools
import json
from importlib.resources import files
from importlib.resources.abc import Traversable

_VENDOR = files("presentation_mcp").joinpath("views", "vendor")
_PREFAB = _VENDOR.joinpath("prefab-ui")
_PREFAB_APP = _PREFAB.joinpath("app")
_FONTS = _VENDOR.joinpath("fonts")

# The content type each served suffix is sent with. A module script loaded
# with `crossorigin` needs a JavaScript MIME type.
CONTENT_TYPES = {".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2"}

# A year, the longest `max-age` RFC 9111 recommends.
IMMUTABLE = "public, max-age=31536000, immutable"


def _vendored_prefab_version() -> str:
    """The version in the vendored npm package's `package.json`."""
    return json.loads(_PREFAB.joinpath("package.json").read_text(encoding="utf-8"))["version"]


PREFAB_VERSION = _vendored_prefab_version()


def _names(directory: Traversable, suffixes: tuple[str, ...]) -> frozenset[str]:
    """The names of the files in `directory` ending in one of `suffixes`."""
    names = frozenset(
        entry.name
        for entry in directory.iterdir()
        if entry.is_file() and entry.name.endswith(suffixes)
    )
    if not names:
        raise RuntimeError(f"no vendored files in {directory}")
    return names


PREFAB_FILES = _names(_PREFAB_APP, (".js", ".css"))
FONT_FILES = _names(_FONTS, (".woff2",))


def prefab_base(base_url: str) -> str:
    """The URL under `base_url` that Prefab's renderer files are served from."""
    return f"{base_url.rstrip('/')}/prefab-{PREFAB_VERSION}"


def content_type(name: str) -> str:
    """The content type of the served file `name`, by its suffix."""
    return CONTENT_TYPES[name[name.rindex(".") :]]


def prefab_file(version: str, name: str) -> bytes | None:
    """The bytes of Prefab's renderer file `name`, or `None` when `version` is
    not the vendored version or `name` is not a vendored file."""
    if version != PREFAB_VERSION or name not in PREFAB_FILES:
        return None
    return _read("prefab", name)


def font_file(name: str) -> bytes | None:
    """The bytes of the font file `name`, or `None` when it is not vendored."""
    if name not in FONT_FILES:
        return None
    return _read("fonts", name)


_DIRECTORIES = {"prefab": _PREFAB_APP, "fonts": _FONTS}


# Called only with allowlisted names, so the cache holds at most the vendored files.
@functools.cache
def _read(directory: str, name: str) -> bytes:
    return _DIRECTORIES[directory].joinpath(name).read_bytes()
