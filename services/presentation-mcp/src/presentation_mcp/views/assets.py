"""The renderer and font files a view's iframe loads. `vendor/README.md` says where each comes from
and how to replace it.

Only names in the allowlist built here are served, so no request path reaches the filesystem. A file
name is fixed for its content, so that responses may be cached for a year: a changed font must take
a new file name.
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

# A module script loaded with `crossorigin` must have a JavaScript MIME type.
CONTENT_TYPES = {".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2"}

# A year, the longest `max-age` RFC 9111 recommends.
IMMUTABLE = "public, max-age=31536000, immutable"


def _vendored_prefab_version() -> str:
    return json.loads(_PREFAB.joinpath("package.json").read_text(encoding="utf-8"))["version"]


PREFAB_VERSION = _vendored_prefab_version()


def _names(directory: Traversable, suffixes: tuple[str, ...]) -> frozenset[str]:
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
    return f"{base_url.rstrip('/')}/prefab-{PREFAB_VERSION}"


def content_type(name: str) -> str:
    return CONTENT_TYPES[name[name.rindex(".") :]]


def prefab_file(version: str, name: str) -> bytes | None:
    if version != PREFAB_VERSION or name not in PREFAB_FILES:
        return None
    return _read("prefab", name)


def font_file(name: str) -> bytes | None:
    if name not in FONT_FILES:
        return None
    return _read("fonts", name)


_DIRECTORIES = {"prefab": _PREFAB_APP, "fonts": _FONTS}


# Called only with allowlisted names, which bounds the cache.
@functools.cache
def _read(directory: str, name: str) -> bytes:
    return _DIRECTORIES[directory].joinpath(name).read_bytes()
