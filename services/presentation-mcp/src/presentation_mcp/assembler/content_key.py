"""The `Idempotency-Key` of a `/v2` component create, derived from the create it posts.

The same create always sends the same key, so dfo-apis answers a repeat with the component
the first one stored. The key is HMAC-SHA256 under `DFO_CALLER_PRINCIPAL`, hashed with a
purpose label, so the principal itself never keys one. The message is canonical JSON of the
key version, the admitted release's `catalog_version`, the create's `composition_id` and the
posted body. The release is in the message because a new release draws the same create again
instead of answering a chart a faulty release drew.

A Studio create's message also names its conversation and turn, so the same chart asked for
in a later turn is a component of its own. dfo-apis scopes the key to the caller and it
grants nothing, so a process with no `DFO_CALLER_PRINCIPAL` derives it under an empty key.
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
# 16 bytes encode as 22 unpadded base64url characters.
_TOKEN_BYTES = 16


def chart_key(secret: str) -> bytes:
    """The HMAC key content-keyed tokens are derived under, from the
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
    """The `cmw_` key of a create of `intent` under `release`.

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
