"""The write token of a content-keyed component create, and the `Idempotency-Key` of a
`/v2` one.

A content-keyed create derives its `cmw_` write token from the create it posts, so
the same create always sends the same token. dfo-apis replays a create whose token
and request it already stored (`replays()` in dfo-apis
`presentation/doors/components.py`), so two identical creates return one component
at revision 1. The token becomes the component's revise credential (dfo-apis
`write_component`), and anyone holding a component id can read its intent back, so
the hash is keyed: only this service, holding the key, can derive a component's
token.

The key is HMAC-SHA256 of `DFO_CALLER_PRINCIPAL` over a purpose label, so the
principal itself never keys a token. The message is canonical JSON of the key
version, the admitted release's `catalog_version`, the create's `composition_id`
and the posted intent. The release is in the message because dfo-apis replays
revision 1 as stored: a new release draws the same create again instead of
replaying a chart a faulty release drew.

A `/v2` create sends the same derivation of the body it posts as its `Idempotency-Key`,
whoever makes it. A Studio create's message also names its conversation and turn, so the
same chart asked for in a later turn is a component of its own. dfo-apis scopes that key to the caller and it grants nothing, so it needs
no secret: a process with no `DFO_CALLER_PRINCIPAL` derives it under an empty key.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from collections.abc import Mapping
from typing import Any

_KEY_LABEL = b"dfo-chart-write-token-v1"
_MESSAGE_VERSION = 1
# 16 bytes encode as 22 unpadded base64url characters, the length a random
# token has (`refusals.new_write_token`).
_TOKEN_BYTES = 16


def chart_key(secret: str) -> bytes:
    """The HMAC key content-keyed write tokens are derived under, from the
    `DFO_CALLER_PRINCIPAL` secret."""
    return hmac.new(secret.encode(), _KEY_LABEL, hashlib.sha256).digest()


def content_keyed_token(
    key: bytes,
    *,
    release: str,
    composition_id: str | None,
    intent: Mapping[str, Any],
    studio_turn: tuple[str | None, str | None] | None = None,
) -> str:
    """The `cmw_` write token for a create of `intent` under `release`.

    Args:
        key: The key `chart_key` derives.
        release: The `catalog_version` of the release this service admitted.
        composition_id: The create's `composition_id`, `None` when it sends none.
        intent: The intent the create posts.
        studio_turn: The conversation and turn a Studio create belongs to. `None`, as for
            every other create, leaves them out of the message.

    Returns:
        `cmw_` and the unpadded base64url of the first 16 bytes of
        HMAC-SHA256(`key`, the canonical JSON message).
    """
    stated: dict[str, Any] = {
        "v": _MESSAGE_VERSION,
        "release": release,
        "composition_id": composition_id,
        "intent": intent,
    }
    if studio_turn is not None:
        stated["studio_turn"] = studio_turn
    message = json.dumps(
        stated,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    digest = hmac.new(key, message, hashlib.sha256).digest()[:_TOKEN_BYTES]
    return "cmw_" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
