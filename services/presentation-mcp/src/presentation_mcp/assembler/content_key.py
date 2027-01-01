"""The `Idempotency-Key` of a `/v2` component create, an HMAC of what it posts.

The admitted release is in the message, so that a new release draws the same create again and does
not answer a chart a faulty release drew. A Studio create's conversation and turn are too, so that a
chart asked for in a later turn is another component.

dfo-apis scopes the key to the caller and it grants nothing, so a process with no
`DFO_CALLER_PRINCIPAL` may use an empty secret.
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
_TOKEN_BYTES = 16


def chart_key(secret: str) -> bytes:
    """The secret is hashed with a purpose label, so that the principal itself never keys one."""
    return hmac.new(secret.encode(), _KEY_LABEL, hashlib.sha256).digest()


def content_keyed_token(
    key: bytes,
    *,
    release: str,
    composition_id: str | None,
    intent: Mapping[str, Any],
    studio_turn: tuple[str | None, str | None] | None = None,
) -> str:
    """`studio_turn` is the conversation and turn, for a Studio create only."""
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
